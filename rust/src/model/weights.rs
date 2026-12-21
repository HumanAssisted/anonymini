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

pub(super) fn tokenizer(base: &Path) -> Checked<Tokenizer> {
    pinned_tokenizer(base, 33_384_570, TOKEN_HASH)
}

pub(super) fn pinned_tokenizer(base: &Path, limit: usize, pin: &str) -> Checked<Tokenizer> {
    let data = verified(&base.join("tokenizer.json"), limit, pin)?;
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
mod tests {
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
