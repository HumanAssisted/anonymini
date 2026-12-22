//! Gemma 4 E2B-it, pinned text decoder only. Unlike the smaller Gemma
//! graph this uses unit attention scaling, direct norm gains, per-layer
//! inputs and independent local and global KV banks within a single view.
mod storage;

use super::{
    VOCAB,
    gemma::{Norm, Rotary, causal_softmax},
    valid_partition,
    weights::{self, Weights},
};
use crate::{Checked, schema::MAX_TOKENS};
use ndarray::{Array2, ArrayView2, Axis, Slice, linalg::general_mat_mul};
use std::{ops::Range, path::Path};
use storage::{Lookup, Pool};
use tokenizers::{Tokenizer, processors::template::TemplateProcessing};

pub(super) const WIDTH: usize = 1536;
const LAYERS: usize = 35;
const TAP: usize = 19;
const SHARED: usize = 15;
const PLE: usize = 256;
const HEADS: usize = 8;
const RANK: usize = 8;
const ADAPTED: usize = 32;
const TOKENIZER: &str = "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f";
const _: () = assert!(MAX_TOKENS <= 512);
type Matrix = Array2<f32>;

pub(super) fn tokenizer(base: &Path) -> Checked<Tokenizer> {
    let mut tokenizer = weights::pinned_tokenizer(base, 32_169_626, TOKENIZER)?;
    if tokenizer.get_vocab_size(true) != VOCAB
        || tokenizer.token_to_id("<bos>") != Some(2)
        || tokenizer.token_to_id("<pad>") != Some(0)
    {
        return Err("base_checkpoint");
    }
    // The E2B tokenizer on disk does not add BOS on its own.
    let processing = TemplateProcessing::builder()
        .try_single("<bos> $A")
        .map_err(|_| "base_checkpoint")?
        .special_tokens(vec![("<bos>", 2)])
        .build()
        .map_err(|_| "base_checkpoint")?;
    tokenizer.with_post_processor(Some(processing));
    Ok(tokenizer)
}

fn global(i: usize) -> bool {
    i % 5 == 4
}
fn head(i: usize) -> usize {
    if global(i) { 512 } else { 256 }
}

struct LowRank {
    a: Matrix,
    b: Matrix,
}
impl LowRank {
    fn load(
        params: &Weights<'_>,
        i: usize,
        name: &str,
        input: usize,
        output: usize,
    ) -> Checked<Self> {
        let key = format!("encoder.base_model.model.layers.{i}.self_attn.{name}_proj");
        Ok(Self {
            a: params.matrix(&format!("{key}.lora_A.default.weight"), RANK, input)?,
            b: params.matrix(&format!("{key}.lora_B.default.weight"), output, RANK)?,
        })
    }
    fn add(&self, x: &Matrix, y: &mut Matrix) {
        let low = x.dot(&self.a.t());
        general_mat_mul(2., &low, &self.b.t(), 1., y);
    }
}

pub(super) struct Updates(Vec<(LowRank, LowRank)>);
impl Updates {
    pub(super) fn load(params: &Weights<'_>) -> Checked<Self> {
        let mut values = Vec::new();
        for i in ADAPTED..LAYERS {
            let q = LowRank::load(params, i, "q", WIDTH, HEADS * head(i))?;
            let o = LowRank::load(params, i, "o", HEADS * head(i), WIDTH)?;
            values.push((q, o));
        }
        Ok(Self(values))
    }
}

/// Expand each BF16 projection in output-row tiles. Scratch storage is
/// bounded independently of the decoder width and is never shared by views.
struct Linear {
    bytes: Vec<u8>,
    input: usize,
    output: usize,
    update: Option<LowRank>,
}
const TILE: usize = 1536 * 1024;
// Even the widest down-projection needs at least one complete input row.
const _: () = assert!(TILE >= 12_288);

impl Linear {
    fn load(pool: &mut Pool, name: &str, input: usize, output: usize) -> Checked<Self> {
        Ok(Self {
            bytes: pool.take(&format!("{name}.weight"), &[output, input])?,
            input,
            output,
            update: None,
        })
    }

    fn apply(&self, x: &Matrix, scratch: &mut [f32]) -> Matrix {
        let mut y = Matrix::zeros((x.nrows(), self.output));
        debug_assert_eq!(x.ncols(), self.input);
        debug_assert!(scratch.len() >= self.input);
        let block = (scratch.len() / self.input).min(self.output);
        for (chunk, mut target) in self
            .bytes
            .chunks(2 * block * self.input)
            .zip(y.axis_chunks_iter_mut(Axis(1), block))
        {
            let dst = &mut scratch[..chunk.len() / 2];
            for (v, b) in dst.iter_mut().zip(chunk.as_chunks::<2>().0) {
                *v = weights::bf16(b);
            }
            let matrix = ArrayView2::from_shape((target.ncols(), self.input), &*dst)
                .expect("verified projection tile");
            general_mat_mul(1., x, &matrix.t(), 0., &mut target);
        }
        if let Some(update) = &self.update {
            update.add(x, &mut y);
        }
        y
    }
}

struct Projections {
    key: Linear,
    value: Linear,
    key_norm: Norm,
    value_norm: Norm,
}
struct Keys {
    key: Matrix,
    value: Matrix,
}
struct Block {
    query: Linear,
    query_norm: Norm,
    projections: Option<Projections>,
    output: Linear,
    input: Norm,
    post_attention: Norm,
    pre_ff: Norm,
    post_ff: Norm,
    gate: Linear,
    up: Linear,
    down: Linear,
    ple_gate: Linear,
    ple_out: Linear,
    ple_norm: Norm,
    scalar: f32,
}

fn norm(pool: &mut Pool, name: &str, n: usize) -> Checked<Norm> {
    Ok(Norm::direct(pool.vector(&format!("{name}.weight"), n)?))
}

impl Block {
    fn load(pool: &mut Pool, index: usize, update: Option<(LowRank, LowRank)>) -> Checked<Self> {
        let p = format!("layers.{index}");
        let h = head(index);
        let ff = if index < SHARED { 6144 } else { 12288 };
        let attention = format!("{p}.self_attn");
        let mut query = Linear::load(pool, &format!("{attention}.q_proj"), WIDTH, h * HEADS)?;
        let mut output = Linear::load(pool, &format!("{attention}.o_proj"), h * HEADS, WIDTH)?;
        if update.is_some() != (index >= ADAPTED) {
            return Err("incompatible_adapter");
        }
        if let Some((q, o)) = update {
            query.update = Some(q);
            output.update = Some(o);
        }
        let projections = if index < SHARED {
            Some(Projections {
                key: Linear::load(pool, &format!("{attention}.k_proj"), WIDTH, h)?,
                value: Linear::load(pool, &format!("{attention}.v_proj"), WIDTH, h)?,
                key_norm: norm(pool, &format!("{attention}.k_norm"), h)?,
                value_norm: Norm::direct(ndarray::Array1::ones(h)),
            })
        } else {
            None
        };
        Ok(Self {
            query,
            output,
            projections,
            query_norm: norm(pool, &format!("{attention}.q_norm"), h)?,
            input: norm(pool, &format!("{p}.input_layernorm"), WIDTH)?,
            post_attention: norm(pool, &format!("{p}.post_attention_layernorm"), WIDTH)?,
            pre_ff: norm(pool, &format!("{p}.pre_feedforward_layernorm"), WIDTH)?,
            post_ff: norm(pool, &format!("{p}.post_feedforward_layernorm"), WIDTH)?,
            gate: Linear::load(pool, &format!("{p}.mlp.gate_proj"), WIDTH, ff)?,
            up: Linear::load(pool, &format!("{p}.mlp.up_proj"), WIDTH, ff)?,
            down: Linear::load(pool, &format!("{p}.mlp.down_proj"), ff, WIDTH)?,
            ple_gate: Linear::load(pool, &format!("{p}.per_layer_input_gate"), WIDTH, PLE)?,
            ple_out: Linear::load(pool, &format!("{p}.per_layer_projection"), PLE, WIDTH)?,
            ple_norm: norm(pool, &format!("{p}.post_per_layer_input_norm"), WIDTH)?,
            scalar: pool.vector(&format!("{p}.layer_scalar"), 1)?[0],
        })
    }

    fn attend(
        &self,
        state: &Matrix,
        rotary: &Rotary,
        cache: &mut Option<Keys>,
        paragraphs: &[Range<usize>],
        scratch: &mut [f32],
    ) -> Checked<Matrix> {
        let mut x = state.clone();
        self.input.apply(&mut x);
        let mut q = self.query.apply(&x, scratch);
        self.query_norm.apply(&mut q);
        if let Some(kv) = &self.projections {
            let mut key = kv.key.apply(&x, scratch);
            kv.key_norm.apply(&mut key);
            let mut value = kv.value.apply(&x, scratch);
            kv.value_norm.apply(&mut value);
            for rows in paragraphs {
                rotary.apply(key.slice_axis_mut(Axis(0), Slice::from(rows.clone())));
            }
            *cache = Some(Keys { key, value });
        }
        let keys = cache.as_ref().ok_or("model")?;
        let h = keys.key.ncols();
        if h * HEADS != q.ncols() {
            return Err("model");
        }
        for rows in paragraphs {
            let section = Slice::from(rows.clone());
            let mut query = q.slice_axis_mut(Axis(0), section);
            rotary.apply(query.view_mut());
            let k = keys.key.slice_axis(Axis(0), section);
            let v = keys.value.slice_axis(Axis(0), section);
            for mut block in query.axis_chunks_iter_mut(Axis(1), h) {
                let mut scores = block.dot(&k.t());
                causal_softmax(&mut scores, 1.);
                general_mat_mul(1., &scores, &v, 0., &mut block);
            }
        }
        let mut out = self.output.apply(&q, scratch);
        self.post_attention.apply(&mut out);
        Ok(out)
    }

    fn feed_forward(&self, state: &mut Matrix, identity: ArrayView2<'_, f32>, scratch: &mut [f32]) {
        let mut x = state.clone();
        self.pre_ff.apply(&mut x);
        let mut gate = self.gate.apply(&x, scratch);
        let value = self.up.apply(&x, scratch);
        activate(&mut gate, value.view());
        let mut y = self.down.apply(&gate, scratch);
        self.post_ff.apply(&mut y);
        *state += &y;
        let mut features = self.ple_gate.apply(state, scratch);
        activate(&mut features, identity);
        let mut output = self.ple_out.apply(&features, scratch);
        self.ple_norm.apply(&mut output);
        *state += &output;
        *state *= self.scalar;
    }
}

fn activate(gate: &mut Matrix, values: ArrayView2<'_, f32>) {
    for (item, other) in gate.iter_mut().zip(values.iter()) {
        let v = *item;
        let inner = 0.797_884_6 * (v + 0.044_715 * v * v * v);
        *item = 0.5 * v * (1. + inner.tanh()) * other;
    }
}

pub(super) struct Model {
    lookup: Lookup,
    input: Linear,
    input_norm: Norm,
    norm: Norm,
    blocks: Vec<Block>,
    local: Rotary,
    global: Rotary,
}

impl Model {
    pub(super) fn failed(&self) -> bool {
        self.lookup.failed()
    }

    pub(super) fn load(base: &Path, updates: Updates) -> Checked<Self> {
        let (lookup, mut pool) = Pool::load(&base.join("model.safetensors"))?;
        let mut blocks = Vec::with_capacity(LAYERS);
        let mut adapters = updates.0.into_iter();
        for i in 0..LAYERS {
            let update = if i < ADAPTED { None } else { adapters.next() };
            blocks.push(Block::load(&mut pool, i, update)?);
        }
        let model = Self {
            lookup,
            blocks,
            input: Linear::load(&mut pool, "per_layer_model_projection", WIDTH, PLE * LAYERS)?,
            input_norm: norm(&mut pool, "per_layer_projection_norm", PLE)?,
            norm: norm(&mut pool, "norm", WIDTH)?,
            local: Rotary::partial(10_000., 256, 128),
            global: Rotary::partial(1_000_000., 512, 64),
        };
        pool.finish()?;
        Ok(model)
    }

    pub(super) fn forward(
        &self,
        ids: &[u32],
        paragraphs: &[Range<usize>],
    ) -> Checked<(Matrix, Matrix)> {
        if ids.len() > MAX_TOKENS
            || !valid_partition(ids.len(), paragraphs)
            || ids.iter().any(|&id| id as usize >= VOCAB)
        {
            return Err("model");
        }
        let mut scratch = vec![0.; TILE];
        let (mut state, items) = self.lookup.gather(ids)?;
        let mut layers = self.input.apply(&state, &mut scratch);
        layers *= (WIDTH as f32).sqrt().recip();
        self.input_norm.apply(&mut layers);
        layers += &items;
        layers *= std::f32::consts::FRAC_1_SQRT_2;
        drop(items);
        let (mut local, mut full) = (None, None);
        let mut mid = None;
        for (i, block) in self.blocks.iter().enumerate() {
            // Last local and full keys were produced in layers 13 and 14.
            // Keep them only inside this call. Each paragraph starts at zero.
            let (rope, cache) = if global(i) {
                (&self.global, &mut full)
            } else {
                (&self.local, &mut local)
            };
            let out = block.attend(&state, rope, cache, paragraphs, &mut scratch)?;
            state += &out;
            let identity = layers.slice_axis(Axis(1), Slice::from(i * PLE..(i + 1) * PLE));
            block.feed_forward(&mut state, identity, &mut scratch);
            if i + 1 == TAP {
                mid = Some(state.clone());
            }
        }
        self.norm.apply(&mut state);
        Ok((mid.ok_or("model")?, state))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_gaps_or_shared_positions_across_paragraphs() {
        assert!(valid_partition(4, &[0..1, 1..4]));
        assert!(!valid_partition(4, &[]));
        assert!(!valid_partition(0, &[]));
        for ranges in [
            [0..1, 2..4],
            [0..2, 1..4],
            [0..0, 0..4],
            [0..1, 1..5],
            [1..2, 2..4],
            [0..1, 1..3],
        ] {
            assert!(!valid_partition(4, &ranges));
        }
    }

    #[test]
    fn partial_rotary_uses_full_head_as_denominator() {
        let r = Rotary::partial(1_000_000., 512, 64);
        let mut x = Matrix::zeros((2, 1024));
        x.slice_axis_mut(Axis(1), Slice::from(..256)).fill(1.);
        x.slice_axis_mut(Axis(1), Slice::from(512..768)).fill(1.);
        r.apply(x.view_mut());
        for j in [0, 512] {
            assert_eq!(x[[0, j]], 1.);
            assert_eq!(x[[1, j + 64]], 1.);
            assert_eq!(x[[1, j + 320]], 0.);
            let angle = 1_000_000f32.powf(-32. / 256.);
            assert!((x[[1, j + 288]] - angle.sin()).abs() < 1e-6);
        }
    }

    #[test]
    fn tiled_projection_has_a_partial_last_tile_and_rank_update() {
        let _run = crate::MODEL_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = (1..=15)
            .flat_map(|v| ((v as f32).to_bits() >> 16).to_le_bytes()[..2].to_vec())
            .collect();
        let linear = Linear {
            bytes,
            input: 3,
            output: 5,
            update: Some(LowRank {
                a: Matrix::ones((8, 3)),
                b: Matrix::ones((5, 8)),
            }),
        };
        let x = ndarray::array![[1., 0., 0.], [0., 2., 0.]];
        let out = linear.apply(&x, &mut [0.; 6]);
        assert_eq!(
            out,
            ndarray::array![[17., 20., 23., 26., 29.], [36., 42., 48., 54., 60.]]
        );
    }

    // Exercise the actual 35-layer loop with tiny hidden and attention
    // dimensions. There is no model download in this test.
    const D: usize = 4;

    fn projection(input: usize, output: usize) -> Linear {
        let bytes = (0..input * output)
            .flat_map(|i| {
                let v = ((i * 5 % 19) as f32 - 9.) / 64.;
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        Linear {
            bytes,
            input,
            output,
            update: None,
        }
    }

    fn unit(n: usize) -> Norm {
        Norm::direct(ndarray::Array1::ones(n))
    }

    fn miniature(i: usize) -> Block {
        let h = if global(i) { 8 } else { 4 };
        let mut query = projection(D, HEADS * h);
        let mut output = projection(HEADS * h, D);
        if i >= ADAPTED {
            query.update = Some(LowRank {
                a: Matrix::from_shape_fn((RANK, D), |(r, c)| {
                    ((r + 2 * c) % 5) as f32 * 0.03 - 0.04
                }),
                b: Matrix::from_shape_fn((HEADS * h, RANK), |(r, c)| {
                    ((r + c) % 7) as f32 * 0.04 - 0.09
                }),
            });
            output.update = Some(LowRank {
                a: Matrix::from_shape_fn((RANK, HEADS * h), |(r, c)| {
                    ((r * 3 + c) % 7) as f32 * 0.03 - 0.06
                }),
                b: Matrix::from_shape_fn((D, RANK), |(r, c)| {
                    ((r + c * 5) % 9) as f32 * 0.02 - 0.055
                }),
            });
        }
        Block {
            query,
            query_norm: unit(h),
            projections: (i < SHARED).then(|| Projections {
                key: projection(D, h),
                value: projection(D, h),
                key_norm: unit(h),
                value_norm: unit(h),
            }),
            output,
            input: unit(D),
            post_attention: unit(D),
            pre_ff: unit(D),
            post_ff: unit(D),
            gate: projection(D, 2 * D),
            up: projection(D, 2 * D),
            down: projection(2 * D, D),
            ple_gate: projection(D, PLE),
            ple_out: projection(PLE, D),
            ple_norm: unit(D),
            scalar: 0.97,
        }
    }

    fn tiny_encoder() -> Model {
        Model {
            lookup: storage::fixture(D),
            input: projection(D, LAYERS * PLE),
            input_norm: unit(PLE),
            norm: unit(D),
            blocks: (0..LAYERS).map(miniature).collect(),
            local: Rotary::partial(10000., 4, 2),
            global: Rotary::partial(1000000., 8, 1),
        }
    }

    #[test]
    fn failed_lookup_precedes_worker_contention() -> Checked<()> {
        use crate::model::{Encoder, Tagger};
        use crate::{Anonymizer, Gate, Outcome, SlotStatus, Turn, View};
        let _run = crate::MODEL_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let worker = Anonymizer {
            policy: crate::policy::policy()?,
            slot: Gate::new(),
            model: Tagger {
                tokenizer: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
                classifier: weights::tests::zero_classifier(D)?,
                encoder: Encoder::E2b(Box::new(tiny_encoder())),
            },
        };
        let view = View {
            language: "en".into(),
            view: "private".into(),
            turns: vec![Turn {
                speaker: "A".into(),
                text: "Send the receipt.".into(),
            }],
        };
        assert_eq!(worker.status(), SlotStatus::Ready);
        let busy = worker.slot.reserve()?;
        assert_eq!(worker.status(), SlotStatus::Busy);
        let Encoder::E2b(encoder) = &worker.model.encoder else {
            return Err("fixture");
        };
        // The tiny authenticated table has rows 0..5. A real lookup error
        // permanently retires this worker, even while unwinding a request.
        assert!(encoder.lookup.gather(&[5]).is_err());
        assert_eq!(worker.status(), SlotStatus::Unavailable);
        assert!(matches!(
            worker.review(&view),
            Outcome::Abstain {
                reason: "base_checkpoint"
            }
        ));
        drop(busy);
        assert_eq!(worker.status(), SlotStatus::Unavailable);
        assert!(matches!(
            worker.review(&view),
            Outcome::Abstain {
                reason: "base_checkpoint"
            }
        ));
        Ok(())
    }

    #[test]
    fn shared_keys_and_per_layer_inputs_preserve_paragraph_isolation() -> Checked<()> {
        let _run = crate::MODEL_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let mut model = tiny_encoder();
        let ids = [2, 3, 2, 4, 1, 2];
        let sections = [0..2, 2..6];
        let (mid, last) = model.forward(&ids, &sections)?;
        for rows in sections.clone() {
            let group = &ids[rows.clone()];
            let range = 0..group.len();
            let (a, b) = model.forward(group, std::slice::from_ref(&range))?;
            for (packed, single) in [(&mid, a), (&last, b)] {
                let slice = packed.slice_axis(Axis(0), Slice::from(rows.clone()));
                let error = (&slice - &single).mapv(f32::abs);
                assert!(
                    error.iter().all(|&x| x < 0.0005),
                    "packed and serial differ: {error:?}"
                );
            }
        }
        // Changing the other paragraph and the last token cannot affect
        // the first three predictions in paragraph two.
        let (_, changed) = model.forward(&[4, 0, 2, 4, 1, 3], &sections)?;
        for i in 2..5 {
            assert_eq!(last.row(i), changed.row(i));
        }
        assert_ne!(last.row(5), changed.row(5));
        model.blocks[LAYERS - 1].scalar = -0.97;
        let (tap, inverted) = model.forward(&ids, &sections)?;
        assert_eq!(mid, tap);
        assert_eq!(inverted, -&last);
        model.blocks[LAYERS - 1].scalar = 0.97;
        model.blocks[LAYERS - 1].ple_out.bytes.fill(0);
        let (tap, no_ple) = model.forward(&ids, &sections)?;
        assert_eq!(mid, tap);
        assert_ne!(no_ple, last);
        // Exercise both the local and global attention shapes independently.
        assert!(!global(ADAPTED));
        assert!(global(LAYERS - 1));
        for index in ADAPTED..LAYERS {
            for disable_query in [true, false] {
                let block = &mut model.blocks[index];
                let delta = if disable_query {
                    block.query.update.take()
                } else {
                    block.output.update.take()
                };
                assert!(delta.is_some());
                let (tap, partial) = model.forward(&ids, &sections)?;
                assert_eq!(mid, tap);
                assert!((&partial - &no_ple).iter().any(|v| v.abs() > 1e-6));
                let block = &mut model.blocks[index];
                if disable_query {
                    block.query.update = delta;
                } else {
                    block.output.update = delta;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn unscaled_attention_is_causal() {
        let mut scores = ndarray::array![[1., 8.], [0., 2.]];
        causal_softmax(&mut scores, 1.);
        assert_eq!(scores[[0, 1]], 0.);
        assert!((scores[[1, 1]] - 0.880797).abs() < 1e-6);
    }
}
