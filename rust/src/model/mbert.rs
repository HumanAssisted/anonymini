//! Multilingual BERT cased. Bidirectional attention sees exactly one paragraph.
//! The pinned WordPiece tokenizer, 12 encoder layers and BIO head are sufficient.
//! No pooler, vocabulary prediction head, scripts, or generic execution graph.
use std::{ops::Range, path::Path};

use ndarray::{Array1, Array2, ArrayViewMut2, Axis, Slice, linalg::general_mat_mul};
use safetensors::Dtype;
use tokenizers::{Tokenizer, models::ModelWrapper};

use super::{
    valid_partition,
    weights::{self, Weights},
};
use crate::{Checked, schema::MAX_TOKENS};

pub(super) const WIDTH: usize = 768;
const VOCAB: usize = 119_547;
const LAYERS: usize = 12;
const ADAPTED: usize = 9;
const TAP: usize = 7;
const HIDDEN: usize = 3072;
const HEAD: usize = 64;
const RANK: usize = 8;
const MAX_POSITION: usize = 512;
const _: () = assert!(MAX_TOKENS <= MAX_POSITION);
const BASE: &str = "876f584f15ebf14887dec17539c114bb99a032e96b9e72507a51c41e205337fc";
const TOKENIZER: &str = "f4a4d5bf7301717e261fafbe26e1eb967f6ba4cb3ae0ab7a29f4642ec229f386";
type Matrix = Array2<f32>;

pub(super) fn tokenizer(base: &Path) -> Checked<Tokenizer> {
    let raw = weights::verified(&base.join("tokenizer.json"), 1_961_828, TOKENIZER)?;
    let tokenizer = Tokenizer::from_bytes(raw).map_err(|_| "base_checkpoint")?;
    if !matches!(tokenizer.get_model(), ModelWrapper::WordPiece(_))
        || tokenizer.get_padding().is_some()
        || tokenizer.get_truncation().is_some()
        || tokenizer.get_vocab_size(true) != VOCAB
        || ["[PAD]", "[UNK]", "[CLS]", "[SEP]"].map(|s| tokenizer.token_to_id(s))
            != [Some(0), Some(100), Some(101), Some(102)]
    {
        return Err("base_checkpoint");
    }
    Ok(tokenizer)
}

pub(super) fn valid_ids(ids: &[u32]) -> bool {
    ids.len() >= 3
        && ids.len() <= MAX_TOKENS
        && ids[1..ids.len() - 1]
            .iter()
            .all(|&id| !matches!(id, 0 | 101 | 102))
        && ids.first() == Some(&101)
        && ids.last() == Some(&102)
        && ids.iter().all(|&id| (id as usize) < VOCAB)
}

struct LowRank {
    down: Matrix,
    up: Matrix,
}

impl LowRank {
    fn load(adapter: &Weights<'_>, index: usize, part: &str) -> Checked<Self> {
        let key = format!("encoder.base_model.model.encoder.layer.{index}.attention.self.{part}");
        Ok(Self {
            down: adapter.matrix(&format!("{key}.lora_A.default.weight"), RANK, WIDTH)?,
            up: adapter.matrix(&format!("{key}.lora_B.default.weight"), WIDTH, RANK)?,
        })
    }
    fn add(&self, x: &Matrix, out: &mut Matrix) {
        let reduced = x.dot(&self.down.t());
        general_mat_mul(2.0, &reduced, &self.up.t(), 1.0, out);
    }
}

pub(super) struct Updates {
    query: LowRank,
    value: LowRank,
}
impl Updates {
    pub(super) fn load(adapter: &Weights<'_>) -> Checked<Vec<Self>> {
        (ADAPTED..LAYERS)
            .map(|i| {
                Ok(Self {
                    query: LowRank::load(adapter, i, "query")?,
                    value: LowRank::load(adapter, i, "value")?,
                })
            })
            .collect()
    }
}

struct Norm {
    weight: Array1<f32>,
    bias: Array1<f32>,
}
impl Norm {
    fn load(base: &Weights<'_>, prefix: &str) -> Checked<Self> {
        Ok(Self {
            weight: base.vector(&format!("{prefix}.LayerNorm.gamma"), WIDTH)?,
            bias: base.vector(&format!("{prefix}.LayerNorm.beta"), WIDTH)?,
        })
    }
    fn apply(&self, x: &mut Matrix) {
        for mut row in x.outer_iter_mut() {
            // Keep reduction error small across the twelve residual blocks.
            let mean = row.iter().copied().map(f64::from).sum::<f64>() / WIDTH as f64;
            row -= mean as f32;
            let variance = row.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / WIDTH as f64;
            row *= (variance + 1e-12).sqrt().recip() as f32;
            row *= &self.weight;
            row += &self.bias;
        }
    }
}

struct Linear {
    weight: Matrix,
    bias: Array1<f32>,
}
impl Linear {
    fn load(base: &Weights<'_>, prefix: &str, out: usize, input: usize) -> Checked<Self> {
        Ok(Self {
            weight: base.matrix(&format!("{prefix}.weight"), out, input)?,
            bias: base.vector(&format!("{prefix}.bias"), out)?,
        })
    }
    fn forward(&self, x: &Matrix, y: &mut Matrix) {
        general_mat_mul(1.0, x, &self.weight.t(), 0.0, y);
        *y += &self.bias;
    }
}

// Activations are bounded by MAX_TOKENS, reused across layers, and
// dropped before another request can enter the encoder.
struct Workspace {
    query: Matrix,
    key: Matrix,
    value: Matrix,
    out: Matrix,
    intermediate: Matrix,
    scores: Matrix,
}
impl Workspace {
    fn new(rows: usize) -> Self {
        let hidden = || Matrix::zeros((rows, WIDTH));
        Self {
            query: hidden(),
            key: hidden(),
            value: hidden(),
            out: hidden(),
            intermediate: Matrix::zeros((rows, HIDDEN)),
            scores: Matrix::zeros((rows, rows)),
        }
    }
}

struct Block {
    query: Linear,
    key: Linear,
    value: Linear,
    attention: Linear,
    first: Norm,
    up: Linear,
    down: Linear,
    last: Norm,
    update: Option<Updates>,
}

fn softmax(scores: &mut ArrayViewMut2<'_, f32>) {
    for mut row in scores.outer_iter_mut() {
        let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        row.mapv_inplace(|x| ((x - peak) * 0.125).exp());
        let sum = row.sum();
        row /= sum;
    }
}

fn attend(
    query: &mut Matrix,
    key: &Matrix,
    value: &Matrix,
    paragraphs: &[Range<usize>],
    scratch: &mut Matrix,
) {
    for p in paragraphs {
        let size = Slice::from(0..p.len());
        let mut scores = scratch.slice_axis_mut(Axis(0), size);
        scores.slice_axis_inplace(Axis(1), size);
        let rows = Slice::from(p.clone());
        let mut q = query.slice_axis_mut(Axis(0), rows);
        let k = key.slice_axis(Axis(0), rows);
        let v = value.slice_axis(Axis(0), rows);
        for start in (0..WIDTH).step_by(HEAD) {
            let cols = Slice::from(start..start + HEAD);
            let mut out = q.slice_axis_mut(Axis(1), cols);
            let keys = k.slice_axis(Axis(1), cols);
            let values = v.slice_axis(Axis(1), cols);
            general_mat_mul(1.0, &out, &keys.t(), 0.0, &mut scores);
            softmax(&mut scores);
            general_mat_mul(1.0, &scores, &values, 0.0, &mut out);
        }
    }
}

impl Block {
    fn load(base: &Weights<'_>, index: usize, update: Option<Updates>) -> Checked<Self> {
        let prefix = format!("bert.encoder.layer.{index}");
        let projection = |name: &str| {
            Linear::load(
                base,
                &format!("{prefix}.attention.self.{name}"),
                WIDTH,
                WIDTH,
            )
        };
        Ok(Self {
            query: projection("query")?,
            key: projection("key")?,
            value: projection("value")?,
            attention: Linear::load(
                base,
                &format!("{prefix}.attention.output.dense"),
                WIDTH,
                WIDTH,
            )?,
            first: Norm::load(base, &format!("{prefix}.attention.output"))?,
            up: Linear::load(base, &format!("{prefix}.intermediate.dense"), HIDDEN, WIDTH)?,
            down: Linear::load(base, &format!("{prefix}.output.dense"), WIDTH, HIDDEN)?,
            last: Norm::load(base, &format!("{prefix}.output"))?,
            update,
        })
    }
    fn forward(&self, state: &mut Matrix, paragraphs: &[Range<usize>], work: &mut Workspace) {
        let Workspace {
            query,
            key,
            value,
            out,
            intermediate,
            scores,
        } = work;
        self.query.forward(state, query);
        self.key.forward(state, key);
        self.value.forward(state, value);
        if let Some(delta) = &self.update {
            delta.query.add(state, query);
            delta.value.add(state, value);
        }
        attend(query, key, value, paragraphs, scores);
        self.attention.forward(query, out);
        *state += &*out;
        self.first.apply(state);
        self.up.forward(state, intermediate);
        intermediate
            .mapv_inplace(|x| 0.5 * x * (1.0 + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2)));
        self.down.forward(intermediate, out);
        *state += &*out;
        self.last.apply(state);
    }
}

pub(super) struct Model {
    words: Vec<u8>,
    positions: Matrix,
    token_type: Array1<f32>,
    norm: Norm,
    blocks: Vec<Block>,
}

impl Model {
    pub(super) fn load(root: &Path, updates: Vec<Updates>) -> Checked<Self> {
        if updates.len() != LAYERS - ADAPTED {
            return Err("incompatible_adapter");
        }
        let mut bytes = weights::verified(&root.join("model.safetensors"), 714_290_682, BASE)?;
        let base = Weights::new(&bytes, Dtype::F32, 206)?;
        let offset = base.offset(
            &bytes,
            "bert.embeddings.word_embeddings.weight",
            &[VOCAB, WIDTH],
        )?;
        let positions = base.matrix(
            "bert.embeddings.position_embeddings.weight",
            MAX_POSITION,
            WIDTH,
        )?;
        let token_type = base
            .matrix("bert.embeddings.token_type_embeddings.weight", 2, WIDTH)?
            .row(0)
            .to_owned();
        let norm = Norm::load(&base, "bert.embeddings")?;
        let mut updates = updates.into_iter();
        let mut blocks = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            blocks.push(Block::load(
                &base,
                i,
                if i < ADAPTED { None } else { updates.next() },
            )?);
        }
        drop(base);
        // Keep the verified word table in place, avoiding a second full copy.
        let size = 4 * VOCAB * WIDTH;
        bytes.copy_within(offset..offset + size, 0);
        bytes.truncate(size);
        bytes.shrink_to_fit();
        Ok(Self {
            words: bytes,
            positions,
            token_type,
            norm,
            blocks,
        })
    }

    pub(super) fn forward(
        &self,
        ids: &[u32],
        paragraphs: &[Range<usize>],
    ) -> Checked<(Matrix, Matrix)> {
        if ids.len() > MAX_TOKENS
            || !valid_partition(ids.len(), paragraphs)
            || paragraphs.iter().any(|p| !valid_ids(&ids[p.clone()]))
        {
            return Err("alignment");
        }
        let mut state = Matrix::zeros((ids.len(), WIDTH));
        for p in paragraphs {
            for (position, index) in p.clone().enumerate() {
                let start = ids[index] as usize * WIDTH * 4;
                let mut row = state.row_mut(index);
                for (target, bytes) in row
                    .iter_mut()
                    .zip(self.words[start..start + 4 * WIDTH].as_chunks::<4>().0)
                {
                    *target = f32::from_le_bytes(*bytes);
                }
                row += &self.token_type;
                row += &self.positions.row(position);
            }
        }
        self.norm.apply(&mut state);
        let mut mid = None;
        let mut work = Workspace::new(ids.len());
        for (index, block) in self.blocks.iter().enumerate() {
            block.forward(&mut state, paragraphs, &mut work);
            if index + 1 == TAP {
                mid = Some(state.clone());
            }
        }
        Ok((mid.ok_or("model")?, state))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bidirectional_attention_is_limited_to_one_paragraph_and_head() {
        let mut q = Matrix::zeros((4, WIDTH));
        let k = q.clone();
        let mut v = q.clone();
        v[[1, HEAD]] = 4.0;
        v[[2, 0]] = 16.0;
        let mut scratch = Matrix::from_elem((4, 4), f32::NAN);
        attend(&mut q, &k, &v, &[0..2, 2..4], &mut scratch);
        assert_eq!(q[[0, HEAD]], 2.);
        assert_eq!(q[[0, 0]], 0.);
        assert_eq!(q[[1, 0]], 0.);
        assert_eq!(q[[2, 0]], 8.);
        assert_eq!(q[[3, 0]], 8.);
        assert_eq!(q[[3, HEAD]], 0.);
    }

    #[test]
    fn wordpiece_boundaries_and_vocabulary() {
        assert!(valid_ids(&[101, 100, 119_546, 102]));
        for ids in [
            &[101, 119_547, 102][..],
            &[2, 71, 102],
            &[101, 71],
            &[101, 102],
            &[101, 71, 0],
            &[101, 0, 102],
            &[101, 101, 102],
            &[101, 102, 102],
        ] {
            assert!(!valid_ids(ids));
        }
    }
}
