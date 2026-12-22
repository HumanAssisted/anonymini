//! The pinned 18-layer Gemma 3 text encoder. Unpadded sequences, no
//! sampling, KV cache, vocabulary projection or logits over source tokens.
use super::{WIDTH, weights::Weights};
use crate::{Checked, schema::MAX_TOKENS};
use ndarray::{Array1, Array2, ArrayViewMut2, Axis, Slice, linalg::general_mat_mul};
use std::ops::Range;

const _: () = assert!(MAX_TOKENS <= 512);
const HEADS: usize = 4;
const HEAD: usize = 256;
const HIDDEN: usize = 2048;
const RANK: usize = 8;

type Matrix = Array2<f32>;

type LowRank = (Matrix, Matrix);

pub(super) struct Updates {
    query: Option<LowRank>,
    value: Option<LowRank>,
}

impl Updates {
    // Validate every adapter projection before opening the larger base file.
    pub(super) fn load(adapter: &Weights<'_>, index: usize) -> Checked<Self> {
        let read = |part: &str, out: usize| -> Checked<Option<LowRank>> {
            if index < 15 {
                return Ok(None);
            }
            let key = format!("encoder.base_model.model.layers.{index}.self_attn.{part}_proj");
            Ok(Some((
                adapter.matrix(&format!("{key}.lora_A.default.weight"), RANK, WIDTH)?,
                adapter.matrix(&format!("{key}.lora_B.default.weight"), out, RANK)?,
            )))
        };
        Ok(Self {
            query: read("q", HEADS * HEAD)?,
            value: read("v", HEAD)?,
        })
    }
}

struct Linear {
    weight: Matrix,
    lora: Option<LowRank>,
}

impl Linear {
    fn load(
        base: &Weights<'_>,
        i: usize,
        part: &str,
        out: usize,
        lora: Option<LowRank>,
    ) -> Checked<Self> {
        let key = format!("model.layers.{i}.self_attn.{part}_proj.weight");
        Ok(Self {
            weight: base.matrix(&key, out, WIDTH)?,
            lora,
        })
    }

    fn forward(&self, input: &Matrix, output: &mut Matrix) {
        general_mat_mul(1.0, input, &self.weight.t(), 0.0, output);
        if let Some((a, b)) = &self.lora {
            let low = input.dot(&a.t());
            general_mat_mul(2.0, &low, &b.t(), 1.0, output);
        }
    }
}

pub(super) struct Norm(Array1<f32>);

impl Norm {
    pub(super) fn load(base: &Weights<'_>, key: &str, size: usize) -> Checked<Self> {
        Ok(Self(base.vector(key, size)? + 1.0))
    }

    // Gemma 4 stores the RMS gain directly. Gemma 3 adds one in load().
    pub(super) fn direct(gain: Array1<f32>) -> Self {
        Self(gain)
    }

    pub(super) fn apply(&self, x: &mut Matrix) {
        let gain = self.0.as_slice().expect("contiguous norm");
        debug_assert!(!gain.is_empty() && x.ncols().is_multiple_of(gain.len()));
        for row in x
            .as_slice_mut()
            .expect("contiguous activations")
            .chunks_exact_mut(gain.len())
        {
            let square = row.iter().map(|v| v * v).sum::<f32>();
            let inv = (square / gain.len() as f32 + 1e-6).sqrt().recip();
            for (v, &g) in row.iter_mut().zip(gain) {
                *v = *v * inv * g;
            }
        }
    }
}

pub(super) struct Rotary {
    cos: Matrix,
    sin: Matrix,
}

impl Rotary {
    pub(super) fn new(theta: f32) -> Self {
        Self::partial(theta, HEAD, HEAD / 2)
    }

    pub(super) fn partial(theta: f32, head: usize, angles: usize) -> Self {
        let freq = Array1::from_shape_fn(head / 2, |j| {
            if j < angles {
                theta.powf(j as f32 / (head / 2) as f32).recip()
            } else {
                0.0
            }
        });
        let angle = Matrix::from_shape_fn((MAX_TOKENS, head / 2), |(i, j)| i as f32 * freq[j]);
        Self {
            cos: angle.mapv(f32::cos),
            sin: angle.mapv(f32::sin),
        }
    }

    pub(super) fn apply(&self, mut x: ArrayViewMut2<'_, f32>) {
        let half = self.cos.ncols();
        debug_assert!(half > 0 && x.ncols().is_multiple_of(2 * half));
        debug_assert!(x.nrows() <= self.cos.nrows());
        for (i, mut row) in x.outer_iter_mut().enumerate() {
            let sin = self.sin.row(i);
            let cos = self.cos.row(i);
            for head in row
                .as_slice_mut()
                .expect("contiguous head")
                .chunks_exact_mut(2 * half)
            {
                let (left, right) = head.split_at_mut(half);
                for j in 0..half {
                    let (a, b) = (left[j], right[j]);
                    left[j] = a * cos[j] - b * sin[j];
                    right[j] = b * cos[j] + a * sin[j];
                }
            }
        }
    }
}

/// Reuse projections through the 18 layers of one packed call. Never put
/// scratch activations or attention scores in the persistent model.
pub(super) struct Workspace {
    x: Matrix,
    query: Matrix,
    key: Matrix,
    value: Matrix,
    gate: Matrix,
    up: Matrix,
    out: Matrix,
}

impl Workspace {
    pub(super) fn new(rows: usize) -> Self {
        let matrix = |cols| Matrix::zeros((rows, cols));
        Self {
            x: matrix(WIDTH),
            query: matrix(HEADS * HEAD),
            key: matrix(HEAD),
            value: matrix(HEAD),
            gate: matrix(HIDDEN),
            up: matrix(HIDDEN),
            out: matrix(WIDTH),
        }
    }
}

pub(super) struct Block {
    input: Norm,
    query: Linear,
    key: Linear,
    value: Linear,
    q_norm: Norm,
    k_norm: Norm,
    output: Matrix,
    post_attention: Norm,
    pre_mlp: Norm,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    post_mlp: Norm,
}

impl Block {
    pub(super) fn load(base: &Weights<'_>, updates: Updates, i: usize) -> Checked<Self> {
        let tensor = |part: &str| format!("model.layers.{i}.{part}.weight");
        let norm = |part: &str| Norm::load(base, &tensor(part), WIDTH);
        Ok(Self {
            input: norm("input_layernorm")?,
            query: Linear::load(base, i, "q", HEADS * HEAD, updates.query)?,
            key: Linear::load(base, i, "k", HEAD, None)?,
            value: Linear::load(base, i, "v", HEAD, updates.value)?,
            q_norm: Norm::load(base, &tensor("self_attn.q_norm"), HEAD)?,
            k_norm: Norm::load(base, &tensor("self_attn.k_norm"), HEAD)?,
            output: base.matrix(&tensor("self_attn.o_proj"), WIDTH, HEADS * HEAD)?,
            post_attention: norm("post_attention_layernorm")?,
            pre_mlp: norm("pre_feedforward_layernorm")?,
            gate: base.matrix(&tensor("mlp.gate_proj"), HIDDEN, WIDTH)?,
            up: base.matrix(&tensor("mlp.up_proj"), HIDDEN, WIDTH)?,
            down: base.matrix(&tensor("mlp.down_proj"), WIDTH, HIDDEN)?,
            post_mlp: norm("post_feedforward_layernorm")?,
        })
    }

    fn attend(&self, work: &mut Workspace, rotary: &Rotary, paragraphs: &[Range<usize>]) {
        let Workspace {
            x,
            query,
            key,
            value,
            out,
            ..
        } = work;
        self.query.forward(x, query);
        self.key.forward(x, key);
        self.value.forward(x, value);
        self.q_norm.apply(query);
        self.k_norm.apply(key);
        // Only the pointwise operations and linear projections share a
        // matrix. Each paragraph starts at position zero and can attend
        // only to its own prefix (the 512-token window exceeds the cap).
        for rows in paragraphs {
            let region = Slice::from(rows.clone());
            let mut q = query.slice_axis_mut(Axis(0), region);
            let mut k = key.slice_axis_mut(Axis(0), region);
            let v = value.slice_axis(Axis(0), region);
            rotary.apply(q.view_mut());
            rotary.apply(k.view_mut());
            for h in 0..HEADS {
                let mut head = q.slice_axis_mut(Axis(1), Slice::from(h * HEAD..(h + 1) * HEAD));
                let mut scores = head.dot(&k.t());
                causal_softmax(&mut scores, 1.0 / 16.0);
                general_mat_mul(1.0, &scores, &v, 0.0, &mut head);
            }
        }
        general_mat_mul(1.0, query, &self.output.t(), 0.0, out);
    }

    pub(super) fn forward(
        &self,
        state: &mut Matrix,
        rotary: &Rotary,
        paragraphs: &[Range<usize>],
        work: &mut Workspace,
    ) {
        work.x.assign(state);
        self.input.apply(&mut work.x);
        self.attend(work, rotary, paragraphs);
        self.post_attention.apply(&mut work.out);
        *state += &work.out;
        work.x.assign(state);
        self.pre_mlp.apply(&mut work.x);
        general_mat_mul(1.0, &work.x, &self.gate.t(), 0.0, &mut work.gate);
        general_mat_mul(1.0, &work.x, &self.up.t(), 0.0, &mut work.up);
        for (g, u) in work.gate.iter_mut().zip(work.up.iter()) {
            let v = *g;
            let inner = 0.797_884_6 * (v + 0.044_715 * v * v * v);
            *g = 0.5 * v * (1.0 + inner.tanh()) * u;
        }
        general_mat_mul(1.0, &work.gate, &self.down.t(), 0.0, &mut work.out);
        self.post_mlp.apply(&mut work.out);
        *state += &work.out;
    }
}

pub(super) fn causal_softmax(scores: &mut Matrix, scale: f32) {
    for (i, mut row) in scores.outer_iter_mut().enumerate() {
        let (prefix, future) = row
            .as_slice_mut()
            .expect("contiguous scores")
            .split_at_mut(i + 1);
        future.fill(0.0);
        let max = prefix.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0;
        for value in prefix.iter_mut() {
            *value = ((*value - max) * scale).exp();
            total += *value;
        }
        for value in prefix {
            *value /= total;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn matrix(rows: usize, cols: usize, seed: usize) -> Matrix {
        Matrix::from_shape_fn((rows, cols), |(r, c)| {
            (((r * 13 + c * 7 + r * c + seed) % 43) as f32 - 21.) / 512.
        })
    }

    fn layer_with(q: bool, v: bool) -> Block {
        let linear = |out, seed, update: bool| Linear {
            weight: matrix(out, WIDTH, seed),
            lora: update.then(|| (matrix(RANK, WIDTH, seed + 1), matrix(out, RANK, seed + 2))),
        };
        let norm = |size| Norm::direct(Array1::ones(size));
        Block {
            input: norm(WIDTH),
            query: linear(HEADS * HEAD, 1usize, q),
            key: linear(HEAD, 5, false),
            value: linear(HEAD, 9, v),
            q_norm: norm(HEAD),
            k_norm: norm(HEAD),
            output: matrix(WIDTH, HEADS * HEAD, 12),
            post_attention: norm(WIDTH),
            pre_mlp: norm(WIDTH),
            gate: matrix(HIDDEN, WIDTH, 15),
            up: matrix(HIDDEN, WIDTH, 19),
            down: matrix(WIDTH, HIDDEN, 21),
            post_mlp: norm(WIDTH),
        }
    }

    #[test]
    fn full_stack_preserves_tap_and_uses_every_late_projection() -> Checked<()> {
        use crate::model::{LAYERS, Small, TAP};
        let _run = crate::MODEL_TEST.lock().unwrap_or_else(|e| e.into_inner());
        // Share four fixture blocks across all 18 layer positions. This
        // exercises the real stack without allocating 18 sets of weights.
        let model = Small {
            embedding: matrix(6, WIDTH, 25)
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect(),
            local: Rotary::new(10000.),
            global: Rotary::new(1000000.),
            norm: Norm::direct(Array1::ones(WIDTH)),
            blocks: Vec::new(),
        };
        let base = layer_with(false, false);
        let adapted = layer_with(true, true);
        let ids = [2, 1, 2, 3, 4];
        let parts = [0..2, 2..5];
        let run = |replacement: Option<(usize, &Block)>| {
            model.forward_layers(
                &ids,
                &parts,
                (0..LAYERS).map(|i| match replacement {
                    Some((index, layer)) if index == i => layer,
                    _ if i < 15 => &base,
                    _ => &adapted,
                }),
            )
        };
        assert_eq!((TAP, LAYERS), (10, 18));
        let (mid, last) = run(None)?;
        let (early, normalized) =
            model.forward_layers(&ids, &parts, std::iter::repeat_n(&base, TAP))?;
        assert_eq!(early, mid);
        let mut expected = mid.clone();
        model.norm.apply(&mut expected);
        assert_eq!(normalized, expected);
        // Independently step the tail, with a global rotary at 11 and 17.
        let mut expected = mid.clone();
        let mut work = Workspace::new(ids.len());
        for index in 10..18 {
            let block = if index < 15 { &base } else { &adapted };
            let rotation = if matches!(index, 11 | 17) {
                &model.global
            } else {
                &model.local
            };
            block.forward(&mut expected, rotation, &parts, &mut work);
        }
        model.norm.apply(&mut expected);
        assert_eq!(last, expected);
        for q in [false, true] {
            let partial = layer_with(q, !q);
            for index in 15..18 {
                let (tap, changed) = run(Some((index, &partial)))?;
                assert_eq!(tap, mid);
                assert!((&changed - &last).iter().any(|v| v.abs() > 1e-6));
            }
        }
        Ok(())
    }

    #[test]
    fn four_heads_reset_positions_and_isolate_paragraphs() {
        let _run = crate::MODEL_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let mut layer = layer_with(true, true);
        let input = matrix(7, WIDTH, 26);
        let sections = [0..3, 3..7];
        for theta in [10_000., 1_000_000.] {
            let rotary = Rotary::new(theta);
            let run = |mut state: Matrix, ranges: &[Range<usize>]| {
                let mut scratch = Workspace::new(state.nrows());
                layer.forward(&mut state, &rotary, ranges, &mut scratch);
                state
            };
            let packed = run(input.clone(), &sections);
            for part in sections.clone() {
                let slice = Slice::from(part.clone());
                let range = 0..part.len();
                let one = run(
                    input.slice_axis(Axis(0), slice).to_owned(),
                    std::slice::from_ref(&range),
                );
                let rows = packed.slice_axis(Axis(0), slice);
                assert!((&rows - &one).iter().all(|x| x.abs() < 0.0005));
            }
            // A single sequence must produce different results after the
            // boundary, otherwise the isolation check could pass vacuously.
            let combined = 0..input.nrows();
            let joined = run(input.clone(), std::slice::from_ref(&combined));
            assert!((&packed - &joined).iter().any(|x| x.abs() > 0.001));
            for (disable_query, disable_value) in [(true, true), (true, false), (false, true)] {
                let query = disable_query.then(|| layer.query.lora.take().unwrap());
                let value = disable_value.then(|| layer.value.lora.take().unwrap());
                let mut base = input.clone();
                layer.forward(
                    &mut base,
                    &rotary,
                    &sections,
                    &mut Workspace::new(input.nrows()),
                );
                assert!((&packed - &base).iter().any(|x| x.abs() > 0.0001));
                if let Some(update) = query {
                    layer.query.lora = Some(update);
                }
                if let Some(update) = value {
                    layer.value.lora = Some(update);
                }
            }
        }
    }

    #[test]
    fn attention_cannot_read_the_future() {
        let mut scores = ndarray::array![[1., 100., 200.], [7., 7., 100.], [0., 0., 0.]];
        causal_softmax(&mut scores, 1.0 / 16.0);
        assert_eq!(scores.row(0).to_vec(), vec![1., 0., 0.]);
        assert_eq!(scores.row(1).to_vec(), vec![0.5, 0.5, 0.]);
        assert!((scores.row(2).sum() - 1.0).abs() < 1e-6);
    }
}
