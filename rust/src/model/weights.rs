//! Local, content-addressed loading. Never interpret an adjacent model config,
//! adapter manifest, model graph, plugin, or script.
use std::{
    fs::{File, OpenOptions},
    io::Read,
    path::Path,
};

use ndarray::{Array1, Array2};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use sha2::{Digest, Sha256};
use tokenizers::{Tokenizer, models::ModelWrapper};

use super::{VOCAB, WIDTH};
use crate::Checked;

const BASE_HASH: &str = "abb58eb73aece5163624090d5383c59cbcdb9e9539ec84cb864f74386c4b21d5";
const TOKEN_HASH: &str = "7d4046bf0505a327dd5a0abbb427ecd4fc82f99c2ceaa170bc61ecde12809b0c";
const ERROR: &str = "checkpoint";

pub(super) fn bounded_file(path: &Path, max_bytes: usize) -> Checked<(File, usize)> {
    // Reject non-files before opening (including a named pipe) and check the
    // actual handle too. Deployment directories must be administrator-owned.
    if !path.is_file() {
        return Err(ERROR);
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // A FIFO raced into the path between stat and open must not block a host.
        options.custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY);
    }
    let file = options.open(path).map_err(|_| ERROR)?;
    let meta = file.metadata().map_err(|_| ERROR)?;
    let bytes = usize::try_from(meta.len()).map_err(|_| ERROR)?;
    if !meta.is_file() || bytes == 0 || bytes > max_bytes {
        return Err(ERROR);
    }
    Ok((file, bytes))
}

pub(super) fn verified(path: &Path, max_bytes: usize, digest: &str) -> Checked<Vec<u8>> {
    let (file, bytes) = bounded_file(path, max_bytes)?;
    let mut data = Vec::new();
    data.try_reserve_exact(bytes.checked_add(1).ok_or(ERROR)?)
        .map_err(|_| ERROR)?;
    file.take(bytes as u64 + 1)
        .read_to_end(&mut data)
        .map_err(|_| ERROR)?;
    if data.len() != bytes || crate::hex(&Sha256::digest(&data)) != digest {
        return Err(ERROR);
    }
    Ok(data)
}

pub(super) fn small_tokenizer_bytes(base: &Path) -> Checked<Vec<u8>> {
    verified(&base.join("tokenizer.json"), 33_384_570, TOKEN_HASH)
}

pub(super) fn pinned_tokenizer(base: &Path, limit: usize, pin: &str) -> Checked<Tokenizer> {
    parse_tokenizer(verified(&base.join("tokenizer.json"), limit, pin)?)
}

pub(super) fn parse_tokenizer(data: Vec<u8>) -> Checked<Tokenizer> {
    let mut tokenizer = Tokenizer::from_bytes(data).map_err(|_| ERROR)?;
    // BPE otherwise retains pieces of earlier requests. Clone just once on
    // startup because Tokenizer exposes no mutable model accessor.
    let ModelWrapper::BPE(bpe) = tokenizer.get_model() else {
        return Err(ERROR);
    };
    let mut bpe = bpe.clone();
    bpe.resize_cache(0);
    tokenizer.with_model(bpe);
    if tokenizer.get_padding().is_some() || tokenizer.get_truncation().is_some() {
        return Err(ERROR);
    }
    Ok(tokenizer)
}

pub(super) fn adapter(root: &Path, pin: &str) -> Checked<Vec<u8>> {
    bounded_adapter(root, pin, 2 * 1024 * 1024)
}

pub(super) fn bounded_adapter(root: &Path, pin: &str, limit: usize) -> Checked<Vec<u8>> {
    if pin.len() != 64
        || !pin
            .as_bytes()
            .iter()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err("incompatible_adapter");
    }
    // Approved serializations can differ in header size. Verify the
    // entire file before interpreting any adapter metadata.
    verified(&root.join("adapter.safetensors"), limit, pin).map_err(|_| "incompatible_adapter")
}

pub(super) fn base(root: &Path) -> Checked<Vec<u8>> {
    verified(&root.join("model.safetensors"), 536_223_056, BASE_HASH).map_err(|_| "base_checkpoint")
}

/// Keep the large vocabulary table in BF16 and expand only the selected rows.
pub(super) fn embeddings(mut data: Vec<u8>, offset: usize) -> Vec<u8> {
    let size = 2 * WIDTH * VOCAB;
    data.copy_within(offset..offset + size, 0);
    data.truncate(size);
    data.shrink_to_fit();
    data
}

#[inline]
pub(super) fn bf16(pair: &[u8; 2]) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16)
}

pub(super) struct Weights<'a> {
    data: SafeTensors<'a>,
    dtype: Dtype,
}

impl<'a> Weights<'a> {
    pub(super) fn new(bytes: &'a [u8], dtype: Dtype, count: usize) -> Checked<Self> {
        let data = SafeTensors::deserialize(bytes).map_err(|_| ERROR)?;
        if data.len() != count {
            return Err(ERROR);
        }
        Ok(Self { data, dtype })
    }

    fn tensor(&self, name: &str, shape: &[usize]) -> Checked<TensorView<'a>> {
        let tensor = self.data.tensor(name).map_err(|_| ERROR)?;
        if tensor.dtype() != self.dtype || tensor.shape() != shape {
            return Err(ERROR);
        }
        Ok(tensor)
    }

    pub(super) fn embedding_offset(&self, bytes: &[u8]) -> Checked<usize> {
        self.offset(bytes, "model.embed_tokens.weight", &[VOCAB, WIDTH])
    }

    pub(super) fn offset(&self, bytes: &[u8], key: &str, shape: &[usize]) -> Checked<usize> {
        let tensor = self.tensor(key, shape)?;
        let offset = (tensor.data().as_ptr() as usize)
            .checked_sub(bytes.as_ptr() as usize)
            .ok_or(ERROR)?;
        if offset
            .checked_add(tensor.data().len())
            .is_none_or(|end| end > bytes.len())
        {
            return Err(ERROR);
        }
        Ok(offset)
    }

    fn floats(&self, name: &str, shape: &[usize]) -> Checked<Vec<f32>> {
        let tensor = self.tensor(name, shape)?;
        let values: Vec<f32> = match self.dtype {
            Dtype::BF16 => tensor.data().as_chunks::<2>().0.iter().map(bf16).collect(),
            Dtype::F32 => tensor
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            _ => return Err(ERROR),
        };
        if !values.iter().all(|x| x.is_finite()) {
            return Err(ERROR);
        }
        Ok(values)
    }

    pub(super) fn matrix(&self, name: &str, rows: usize, cols: usize) -> Checked<Array2<f32>> {
        Array2::from_shape_vec((rows, cols), self.floats(name, &[rows, cols])?).map_err(|_| ERROR)
    }

    pub(super) fn vector(&self, name: &str, size: usize) -> Checked<Array1<f32>> {
        Ok(Array1::from_vec(self.floats(name, &[size])?))
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    #[test]
    fn reject_wrong_size_digest_and_directory() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let len = source.metadata().unwrap().len() as usize;
        let correct = crate::hex(&Sha256::digest(std::fs::read(&source).unwrap()));
        assert!(verified(&source, len + 8, &correct).is_ok());
        assert_eq!(verified(&source, len - 1, &correct), Err(ERROR));
        assert_eq!(verified(&source, len, crate::ADAPTER_SHA256), Err(ERROR));
        assert_eq!(
            verified(source.parent().unwrap(), 0, TOKEN_HASH),
            Err(ERROR)
        );
    }

    // Build the 24 inference tensors without a base model or external files.
    // The first data value is a LoRA weight, so replacing it with NaN
    // exercises the per-architecture checks before any base can be opened.
    fn fixture(
        graph: crate::Architecture,
        edit: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>, &mut usize),
    ) -> Vec<u8> {
        use crate::Architecture::*;
        let (width, first) = match graph {
            Gemma3Small => (640, 15),
            Gemma4E2b => (1536, 32),
            MultilingualBert => (768, 9),
        };
        let mut size = 0usize;
        let mut header = serde_json::Map::new();
        let mut add = |key: String, shape: &[usize]| {
            let start = size;
            size += 4 * shape.iter().product::<usize>();
            let entry =
                serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[start,size]});
            assert!(header.insert(key, entry).is_none());
        };
        for layer in first..first + 3 {
            let context = if layer == 34 { 4096 } else { 2048 };
            let (prefix, parts) = match graph {
                Gemma3Small => (
                    format!("layers.{layer}.self_attn"),
                    [("q_proj", width, 1024), ("v_proj", width, 256)],
                ),
                Gemma4E2b => (
                    format!("layers.{layer}.self_attn"),
                    [("q_proj", width, context), ("o_proj", context, width)],
                ),
                MultilingualBert => (
                    format!("encoder.layer.{layer}.attention.self"),
                    [("query", width, width), ("value", width, width)],
                ),
            };
            for (name, input, output) in parts {
                let key = format!("encoder.base_model.model.{prefix}.{name}");
                add(format!("{key}.lora_A.default.weight"), &[8, input]);
                add(format!("{key}.lora_B.default.weight"), &[output, 8]);
            }
        }
        for suffix in ["", "_reverse"] {
            for (kind, input) in [("ih", 160), ("hh", 96)] {
                add(format!("context.bias_{kind}_l0{suffix}"), &[288]);
                add(format!("context.weight_{kind}_l0{suffix}"), &[288, input]);
            }
        }
        add("head.1.weight".into(), &[31, 192]);
        add("head.1.bias".into(), &[31]);
        add("project.1.weight".into(), &[160, width * 2 + 5]);
        add("project.1.bias".into(), &[160]);
        assert_eq!(header.len(), 24);
        edit(&mut header, &mut size);
        let mut data = serde_json::to_vec(&header).unwrap();
        data.resize(data.len().next_multiple_of(8), b' ');
        let mut bytes = (data.len() as u64).to_le_bytes().to_vec();
        bytes.extend(data);
        bytes.resize(bytes.len() + size, 0);
        // Keep metadata mutations structurally valid. A layout or dtype
        // error must reach the graph checks, not just the file parser.
        SafeTensors::deserialize(&bytes).unwrap();
        bytes
    }

    pub(in crate::model) fn zero_classifier(width: usize) -> Checked<crate::model::Classifier> {
        let bytes = fixture(crate::Architecture::MultilingualBert, |header, size| {
            let weight = header.get_mut("project.1.weight").unwrap();
            weight["shape"][1] = (2 * width + 5).into();
            let end =
                weight["data_offsets"][0].as_u64().unwrap() as usize + 4 * 160 * (2 * width + 5);
            weight["data_offsets"][1] = end.into();
            *size = end + 4 * 160;
            header.get_mut("project.1.bias").unwrap()["data_offsets"] =
                serde_json::json!([end, *size]);
        });
        let weights = Weights::new(&bytes, Dtype::F32, 24)?;
        crate::model::Classifier::load(&weights, width)
    }

    #[test]
    fn each_graph_rejects_nonfinite_and_foreign_adapters_before_the_base() {
        use crate::Architecture::*;
        let graphs = [Gemma3Small, Gemma4E2b, MultilingualBert];
        let dir = tmp_dir();
        let path = dir.join("adapter.safetensors");
        let check = |graph, pin: &str| {
            super::super::Tagger::for_architecture(graph, &dir.join("missing"), &dir, pin).err()
        };
        for graph in graphs {
            let mut data = fixture(graph, |_, _| {});
            let pin = crate::hex(&Sha256::digest(&data));
            std::fs::write(&path, &data).unwrap();
            assert_eq!(check(graph, &pin), Some("base_checkpoint"));
            for other in graphs.into_iter().filter(|v| *v != graph) {
                assert_eq!(check(other, &pin), Some("incompatible_adapter"));
            }
            let offset = 8 + u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
            data[offset..offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
            let changed = crate::hex(&Sha256::digest(&data));
            std::fs::write(&path, &data).unwrap();
            assert_eq!(check(graph, &changed), Some("incompatible_adapter"));
            assert_eq!(check(graph, &pin), Some("incompatible_adapter"));
        }
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn public_loader_checks_pinned_graph_and_base_files() {
        use crate::Architecture::*;
        use crate::{Anonymizer, LoadError};
        let dir = tmp_dir();
        let path = dir.join("adapter.safetensors");
        let tokenizer = dir.join("tokenizer.json");
        let weights = dir.join("model.safetensors");
        std::fs::write(&tokenizer, b"{").unwrap();
        std::fs::write(&weights, b"truncated").unwrap();

        for graph in [Gemma3Small, Gemma4E2b, MultilingualBert] {
            let load = |data: &[u8]| {
                // A reviewed pin alone cannot establish graph compatibility.
                let pin = crate::hex(&Sha256::digest(data));
                std::fs::write(&path, data).unwrap();
                Anonymizer::load_for(graph, &dir, &dir, &pin)
                    .err()
                    .map(|LoadError(reason)| reason)
            };
            let reject = |data: &[u8]| {
                assert_eq!(load(data), Some("incompatible_adapter"));
            };
            let mut valid = fixture(graph, |_, _| {});
            assert_eq!(load(&valid), Some("base_checkpoint"));

            // Enlarge a valid SafeTensors header. Corrupt bytes would be
            // rejected even if the architecture's size cap were removed.
            let limit = if graph == Gemma4E2b { 4 } else { 2 } * 1024 * 1024;
            let header = u64::from_le_bytes(valid[..8].try_into().unwrap()) as usize;
            for length in [limit, limit + 1, limit + 8] {
                let extra = length - valid.len();
                let mut padded = Vec::with_capacity(length);
                padded.extend_from_slice(&((header + extra) as u64).to_le_bytes());
                padded.extend_from_slice(&valid[8..8 + header]);
                padded.resize(8 + header + extra, b' ');
                padded.extend_from_slice(&valid[8 + header..]);
                assert_eq!(padded.len(), length);
                safetensors::SafeTensors::deserialize(&padded).unwrap();
                if length == limit {
                    assert_eq!(load(&padded), Some("base_checkpoint"));
                } else {
                    reject(&padded);
                }
            }
            reject(&valid[..valid.len() - 1]);
            reject(b"corrupt");
            let last = valid.len() - 4;
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                valid[last..].copy_from_slice(&value.to_le_bytes());
                reject(&valid);
            }
            reject(&fixture(graph, |header, size| {
                header.insert(
                    "unexpected".into(),
                    serde_json::json!({
                        "dtype":"F32","shape":[1],"data_offsets":[*size,*size+4]
                    }),
                );
                *size += 4;
            }));
            reject(&fixture(graph, |header, size| {
                let bias = header.get_mut("project.1.bias").unwrap();
                *size -= 160 * 2;
                bias["dtype"] = "BF16".into();
                bias["data_offsets"][1] = (*size).into();
            }));
            // Exercise the final adapted layer, including E2B's global block.
            let key = match graph {
                Gemma3Small => "layers.17.self_attn.v_proj",
                Gemma4E2b => "layers.34.self_attn.o_proj",
                MultilingualBert => "encoder.layer.11.attention.self.value",
            };
            let key = format!("encoder.base_model.model.{key}.lora_A.default.weight");
            for name in [&key[..], "head.1.weight"] {
                reject(&fixture(graph, |header, _| {
                    let weight = header.remove(name).unwrap();
                    header.insert("incorrect.weight".into(), weight);
                }));
                reject(&fixture(graph, |header, _| {
                    let shape = header.get_mut(name).unwrap()["shape"]
                        .as_array_mut()
                        .unwrap();
                    shape.reverse();
                }));
                reject(&fixture(graph, |header, _| {
                    header.get_mut(name).unwrap()["dtype"] = "I32".into();
                }));
            }
        }
        for file in [path, tokenizer, weights] {
            std::fs::remove_file(file).unwrap();
        }
        std::fs::remove_dir(dir).unwrap();
    }

    fn tmp_dir() -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("anonymini-{:x}", getrandom::u64().unwrap()));
        std::fs::create_dir(&path).unwrap();
        path
    }

    #[cfg(unix)]
    #[test]
    fn named_pipe_is_rejected_without_reading() {
        let dir = tmp_dir();
        let pipe = dir.join("pipe");
        assert!(
            std::process::Command::new("mkfifo")
                .arg(&pipe)
                .status()
                .unwrap()
                .success()
        );
        assert_eq!(verified(&pipe, 200, BASE_HASH), Err(ERROR));
        std::fs::remove_file(pipe).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    #[ignore = "requires the default adapter"]
    fn trusted_serialization_can_have_a_different_header_size() {
        let source = std::env::var_os("ANONYMINI_ADAPTER").unwrap();
        let mut bytes = adapter(Path::new(&source), crate::ADAPTER_SHA256).unwrap();
        let old = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        bytes[..8].copy_from_slice(&(old + 8).to_le_bytes());
        bytes.splice(8 + old as usize..8 + old as usize, [b' '; 8]);
        let pin = crate::hex(&Sha256::digest(&bytes));
        let dir = tmp_dir();
        let file = dir.join("adapter.safetensors");
        std::fs::write(&file, bytes).unwrap();
        assert!(adapter(&dir, crate::ADAPTER_SHA256).is_err());
        let checked = adapter(&dir, &pin).unwrap();
        std::fs::remove_file(file).unwrap();
        std::fs::remove_dir(dir).unwrap();
        let params = Weights::new(&checked, Dtype::F32, 24).unwrap();
        assert!(super::super::Classifier::load(&params, super::super::WIDTH).is_ok());
        for layer in 0..super::super::LAYERS {
            assert!(super::super::gemma::Updates::load(&params, layer).is_ok());
        }
        let mut broken = checked;
        let key = b"self_attn.v_proj.lora_A.default.weight";
        let pos = broken.windows(key.len()).position(|w| w == key).unwrap();
        broken[pos] = b'x';
        let wrong = crate::hex(&Sha256::digest(&broken));
        let dir = tmp_dir();
        let path = dir.join("adapter.safetensors");
        std::fs::write(&path, &broken).unwrap();
        assert!(matches!(
            super::super::Tagger::load(&dir, &dir, &wrong),
            Err("incompatible_adapter")
        ));
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }
}
