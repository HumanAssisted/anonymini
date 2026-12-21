//! Load the pinned E2B file in one pass. Only the text projection weights
//! stay resident. Hash the exact bytes that enter RAM or the row digests.
//! Never map a mutable file into an inference process.
use super::{LAYERS, PLE, SHARED, VOCAB, WIDTH, head, weights};
use crate::Checked;
use ndarray::{Array1, Array2};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::File,
    io::{BufRead, BufReader, Read},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

const SIZE: u64 = 10_246_621_918;
const HEADER_LEN: usize = 263_952;
const HEADER: &str = "12740d6fe7a66b316040fa4d77471a8e1809498a71992b3364a6d5417d10662e";
const BASE: &str = "2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550";
const ERROR: &str = "base_checkpoint";
const CHUNK: usize = 1024 * 1024;
const LIMIT: usize = 2 * 12_288 * WIDTH;

fn allocate(n: usize) -> Checked<Vec<u8>> {
    let mut data = Vec::new();
    data.try_reserve_exact(n).map_err(|_| ERROR)?;
    data.resize(n, 0);
    Ok(data)
}

struct Stream<R> {
    source: R,
    sha: Sha256,
}
impl<R: Read> Stream<R> {
    fn read(&mut self, dst: &mut [u8]) -> Checked<()> {
        self.source.read_exact(dst).map_err(|_| ERROR)?;
        self.sha.update(&*dst);
        Ok(())
    }
    fn discard(&mut self, mut bytes: usize) -> Checked<()> {
        let mut buf = allocate(CHUNK.min(bytes))?;
        while bytes > 0 {
            let n = bytes.min(CHUNK);
            self.read(&mut buf[..n])?;
            bytes -= n;
        }
        Ok(())
    }
    fn header(&mut self) -> Checked<Vec<(String, Entry)>> {
        let mut size = [0; 8];
        self.read(&mut size)?;
        if u64::from_le_bytes(size) != HEADER_LEN as u64 {
            return Err(ERROR);
        }
        let mut data = allocate(HEADER_LEN)?;
        self.read(&mut data)?;
        // No shape, name, offset or length from disk controls allocation
        // until the entire fixed header has been authenticated.
        if crate::hex(&Sha256::digest(&data)) != HEADER {
            return Err(ERROR);
        }
        let object: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&data).map_err(|_| ERROR)?;
        let mut entries = Vec::new();
        for (name, raw) in object {
            if let Some(key) = name.strip_prefix("model.language_model.") {
                let entry: Entry = serde_json::from_value(raw).map_err(|_| ERROR)?;
                entries.push((key.to_owned(), entry));
            }
        }
        if entries.len() != 600 {
            return Err(ERROR);
        }
        entries.sort_by_key(|(_, v)| v.data_offsets[0]);
        Ok(entries)
    }
}

#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}
impl Entry {
    fn bytes(&self) -> Checked<usize> {
        let n = self
            .shape
            .iter()
            .try_fold(2usize, |n, x| n.checked_mul(*x))
            .ok_or(ERROR)?;
        if self.dtype != "BF16"
            || n == 0
            || self.data_offsets[1].checked_sub(self.data_offsets[0]) != Some(n)
        {
            return Err(ERROR);
        }
        Ok(n)
    }
}

struct Table {
    start: u64,
    width: usize,
    pins: Vec<[u8; 32]>,
}
impl Table {
    fn consume<R: Read>(
        stream: &mut Stream<R>,
        start: u64,
        width: usize,
        rows: usize,
    ) -> Checked<Self> {
        let mut buf = allocate(2 * width)?;
        let mut pins = Vec::new();
        pins.try_reserve_exact(rows).map_err(|_| ERROR)?;
        for _ in 0..rows {
            stream.read(&mut buf)?;
            pins.push(Sha256::digest(&buf).into());
        }
        Ok(Self { start, width, pins })
    }

    fn gather(&self, file: &File, ids: &[u32], scale: f32) -> Checked<Array2<f32>> {
        let mut buf = allocate(2 * self.width)?;
        let mut values = Array2::zeros((ids.len(), self.width));
        // Authenticate each distinct row once per request. Sorting the
        // reads keeps disk offsets increasing. Scatter back to the exact
        // token positions, without caching any data across requests.
        let mut positions: Vec<_> = (0..ids.len()).collect();
        positions.sort_unstable_by_key(|&i| ids[i]);
        let output = values.as_slice_mut().ok_or(ERROR)?;
        for group in positions.chunk_by(|&a, &b| ids[a] == ids[b]) {
            let id = ids[group[0]];
            let pin = self.pins.get(id as usize).ok_or(ERROR)?;
            let offset = self.start + u64::from(id) * buf.len() as u64;
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                file.read_exact_at(&mut buf, offset).map_err(|_| ERROR)?;
            }
            #[cfg(not(unix))]
            {
                use std::io::{Seek, SeekFrom};
                let mut cursor = file;
                cursor.seek(SeekFrom::Start(offset)).map_err(|_| ERROR)?;
                cursor.read_exact(&mut buf).map_err(|_| ERROR)?;
            }
            let actual: [u8; 32] = Sha256::digest(&buf).into();
            if &actual != pin {
                return Err(ERROR);
            }
            let start = group[0] * self.width;
            let range = start..start + self.width;
            for (v, pair) in output[range.clone()].iter_mut().zip(buf.as_chunks::<2>().0) {
                *v = weights::bf16(pair) * scale;
            }
            for &repeat in &group[1..] {
                output.copy_within(range.clone(), repeat * self.width);
            }
        }
        Ok(values)
    }
}

pub(super) struct Lookup {
    file: File,
    tokens: Table,
    layers: Table,
    failed: AtomicBool,
}
impl Lookup {
    pub(super) fn failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    pub(super) fn gather(&self, ids: &[u32]) -> Checked<(Array2<f32>, Array2<f32>)> {
        if self.failed() {
            return Err(ERROR);
        }
        let pair = self
            .tokens
            .gather(&self.file, ids, (WIDTH as f32).sqrt())
            .and_then(|x| {
                let y = self.layers.gather(&self.file, ids, (PLE as f32).sqrt())?;
                Ok((x, y))
            });
        if pair.is_err() {
            self.failed.store(true, Ordering::Release);
        }
        pair
    }
}

struct Tensor {
    shape: Vec<usize>,
    data: Vec<u8>,
}
pub(super) struct Pool(HashMap<String, Tensor>);

// Shared layers consume keys and values from earlier blocks. Check
// every redundant tensor's identity and dimensions against the pinned
// layout, then hash it without keeping a second copy in memory.
fn unused_projections() -> HashMap<String, Vec<usize>> {
    let mut unused = HashMap::new();
    for i in SHARED..LAYERS {
        let prefix = format!("layers.{i}.self_attn");
        for key in ["k_proj", "v_proj"] {
            unused.insert(format!("{prefix}.{key}.weight"), vec![head(i), WIDTH]);
        }
        unused.insert(format!("{prefix}.k_norm.weight"), vec![head(i)]);
    }
    unused
}

/// The integrity pass touches the entire checkpoint, including the unused
/// vision and audio weights. Hint on this descriptor only. Linux before
/// 6.3 can ignore NOREUSE. Some filesystems and sandboxes reject advice.
/// Such failures may affect performance. Actual reads and verification
/// still fail closed. Never evict another process's shared cache pages.
fn sequential_scan(file: &File, enabled: bool) {
    #[cfg(target_os = "macos")]
    let _ = rustix::fs::fcntl_nocache(file, enabled);
    #[cfg(target_os = "linux")]
    {
        use rustix::fs::{Advice, fadvise};
        let _ = fadvise(
            file,
            0,
            None,
            if enabled {
                Advice::NoReuse
            } else {
                Advice::Normal
            },
        );
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let _ = (file, enabled);
}

impl Pool {
    pub(super) fn load(path: &Path) -> Checked<(Lookup, Self)> {
        let size = usize::try_from(SIZE).map_err(|_| ERROR)?;
        let (file, n) = weights::bounded_file(path, size)?;
        if n != size {
            return Err(ERROR);
        }
        sequential_scan(&file, true);
        let mut reader = Stream {
            source: BufReader::with_capacity(CHUNK, file),
            sha: Sha256::new(),
        };
        let entries = reader.header()?;
        let payload = size - HEADER_LEN - 8;
        let mut position = 0;
        let (mut tokens, mut layers) = (None, None);
        let mut tensors = HashMap::new();
        let mut unused = unused_projections();
        for (name, tensor) in entries {
            let [a, b] = tensor.data_offsets;
            let bytes = tensor.bytes()?;
            if a < position || b > payload {
                return Err(ERROR);
            }
            if a > position {
                reader.discard(a - position)?;
            }
            let offset = (8 + HEADER_LEN + a) as u64;
            match name.as_str() {
                "embed_tokens.weight" if tensor.shape == [VOCAB, WIDTH] => {
                    tokens = Some(Table::consume(&mut reader, offset, WIDTH, VOCAB)?);
                }
                "embed_tokens_per_layer.weight" if tensor.shape == [VOCAB, LAYERS * PLE] => {
                    layers = Some(Table::consume(&mut reader, offset, LAYERS * PLE, VOCAB)?);
                }
                _ if unused.contains_key(&name) => {
                    if unused.remove(&name).as_ref() != Some(&tensor.shape) {
                        return Err(ERROR);
                    }
                    reader.discard(bytes)?;
                }
                _ => {
                    if bytes > LIMIT {
                        return Err(ERROR);
                    }
                    let mut data = allocate(bytes)?;
                    reader.read(&mut data)?;
                    tensors.insert(
                        name,
                        Tensor {
                            shape: tensor.shape,
                            data,
                        },
                    );
                }
            }
            position = b;
        }
        reader.discard(payload - position)?;
        if !unused.is_empty()
            || crate::hex(&reader.sha.finalize()) != BASE
            || !reader.source.fill_buf().map_err(|_| ERROR)?.is_empty()
        {
            return Err(ERROR);
        }
        sequential_scan(reader.source.get_ref(), false);
        let lookup = Lookup {
            file: reader.source.into_inner(),
            tokens: tokens.ok_or(ERROR)?,
            layers: layers.ok_or(ERROR)?,
            failed: AtomicBool::new(false),
        };
        Ok((lookup, Self(tensors)))
    }

    pub(super) fn take(&mut self, key: &str, shape: &[usize]) -> Checked<Vec<u8>> {
        let tensor = self.0.remove(key).ok_or(ERROR)?;
        if tensor.shape != shape {
            return Err(ERROR);
        }
        Ok(tensor.data)
    }
    pub(super) fn vector(&mut self, key: &str, n: usize) -> Checked<Array1<f32>> {
        let data = self.take(key, &[n])?;
        let vector = Array1::from_iter(data.as_chunks::<2>().0.iter().map(weights::bf16));
        if !vector.iter().all(|v| v.is_finite()) {
            return Err(ERROR);
        }
        Ok(vector)
    }
    pub(super) fn finish(self) -> Checked<()> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(ERROR)
        }
    }
}

#[cfg(test)]
pub(super) fn fixture(width: usize) -> Lookup {
    use std::io::Write;
    let path =
        std::env::temp_dir().join(format!("anonymini-input-{:x}", getrandom::u64().unwrap()));
    let rows = 5;
    let bytes: Vec<u8> = (0..rows * (width + LAYERS * PLE))
        .flat_map(|i| {
            let value = ((i * 7 % 31) as f32 - 15.) / 128.;
            ((value.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect();
    File::create_new(&path).unwrap().write_all(&bytes).unwrap();
    let file = File::open(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let mut reader = Stream {
        source: file,
        sha: Sha256::new(),
    };
    let tokens = Table::consume(&mut reader, 0, width, rows).unwrap();
    let layers =
        Table::consume(&mut reader, (2 * width * rows) as u64, LAYERS * PLE, rows).unwrap();
    Lookup {
        file: reader.source,
        tokens,
        layers,
        failed: AtomicBool::new(false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, Seek, SeekFrom, Write};

    #[test]
    fn cache_hints_never_replace_file_verification() {
        let lookup = fixture(32);
        sequential_scan(&lookup.file, true);
        sequential_scan(&lookup.file, false);
        assert!(lookup.gather(&[0]).is_ok());
        #[cfg(target_os = "linux")]
        {
            // fadvise on a pipe returns ESPIPE.
            let (read, _) = std::io::pipe().unwrap();
            let fd: std::os::fd::OwnedFd = read.into();
            let stream = File::from(fd);
            assert!(rustix::fs::fadvise(&stream, 0, None, rustix::fs::Advice::NoReuse).is_err());
            sequential_scan(&stream, true);
            sequential_scan(&stream, false);
        }
    }

    #[test]
    fn only_the_exact_authenticated_header_is_interpreted() {
        for n in [u64::MAX, 0, HEADER_LEN as u64] {
            let mut bytes = n.to_le_bytes().to_vec();
            if n == HEADER_LEN as u64 {
                bytes.resize(HEADER_LEN + 8, b' ');
            }
            let mut reader = Stream {
                source: Cursor::new(bytes),
                sha: Sha256::new(),
            };
            assert!(matches!(reader.header(), Err(ERROR)));
        }
    }

    #[test]
    fn redundant_projections_are_only_in_the_shared_tail() {
        let unused = unused_projections();
        assert_eq!(unused.len(), 60);
        assert_eq!(unused["layers.15.self_attn.k_proj.weight"], [256, 1536]);
        assert_eq!(unused["layers.34.self_attn.v_proj.weight"], [512, 1536]);
        assert!(!unused.contains_key("layers.14.self_attn.k_proj.weight"));
        assert!(!unused.contains_key("layers.23.self_attn.q_proj.weight"));
        let bad = Tensor {
            shape: vec![1],
            data: vec![128, 127],
        };
        let mut pool = Pool(HashMap::from([("gain".into(), bad)]));
        assert_eq!(pool.vector("gain", 1), Err(ERROR));
    }

    #[test]
    fn mutated_rows_fail_even_on_the_same_open_file() {
        let path =
            std::env::temp_dir().join(format!("anonymini-table-{:x}", getrandom::u64().unwrap()));
        let mut writer = File::create_new(&path).unwrap();
        let data = [128, 63, 0, 64, 64, 64, 128, 64];
        writer.write_all(&data).unwrap();
        let mut reader = Stream {
            source: File::open(&path).unwrap(),
            sha: Sha256::new(),
        };
        let tokens = Table::consume(&mut reader, 0, 1, 2).unwrap();
        let layers = Table::consume(&mut reader, 4, 1, 2).unwrap();
        let lookup = Lookup {
            file: reader.source,
            tokens,
            layers,
            failed: AtomicBool::new(false),
        };
        assert_eq!(
            lookup.tokens.gather(&lookup.file, &[1, 0, 1], 1.).unwrap(),
            ndarray::array![[2.], [1.], [2.]]
        );
        assert!(lookup.layers.gather(&lookup.file, &[2], 1.).is_err());
        assert!(lookup.gather(&[0, 1]).is_ok());
        assert!(!lookup.failed());
        writer.seek(SeekFrom::Start(4)).unwrap();
        writer.write_all(&[0, 0]).unwrap();
        assert_eq!(lookup.gather(&[0]), Err(ERROR));
        assert!(lookup.failed());
        writer.seek(SeekFrom::Start(4)).unwrap();
        writer.write_all(&data[4..]).unwrap();
        assert_eq!(lookup.gather(&[0]), Err(ERROR));
        writer.set_len(2).unwrap();
        assert!(lookup.tokens.gather(&lookup.file, &[1], 1.).is_err());
        drop((writer, lookup));
        std::fs::remove_file(path).unwrap();
    }
}
