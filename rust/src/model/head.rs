//! The trained projection, bidirectional PyTorch-order GRU, and BIO head.
use ndarray::{
    Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1, Axis, Slice, linalg::general_mat_vec_mul,
};

use super::{Word, weights::Weights};
use crate::{Checked, schema::KINDS};

const PROJECTED: usize = 160;
const STATE: usize = 96;
const LABELS: usize = 1 + 2 * KINDS.len();
type Matrix = Array2<f32>;

struct Gru {
    input: Matrix,
    recurrent: Matrix,
    input_bias: Array1<f32>,
    recurrent_bias: Array1<f32>,
    reverse: bool,
}

impl Gru {
    fn load(adapter: &Weights<'_>, reverse: bool) -> Checked<Self> {
        let key = |part: &str| {
            let suffix = if reverse { "_reverse" } else { "" };
            format!("context.{part}_l0{suffix}")
        };
        Ok(Self {
            input: adapter.matrix(&key("weight_ih"), 3 * STATE, PROJECTED)?,
            recurrent: adapter.matrix(&key("weight_hh"), 3 * STATE, STATE)?,
            input_bias: adapter.vector(&key("bias_ih"), 3 * STATE)?,
            recurrent_bias: adapter.vector(&key("bias_hh"), 3 * STATE)?,
            reverse,
        })
    }

    fn forward(&self, input: &Matrix, output: &mut Matrix) {
        let mut x = input.dot(&self.input.t());
        x += &self.input_bias;
        let mut h = Array1::<f32>::zeros(STATE);
        let mut recurrent = Array1::zeros(3 * STATE);
        let offset = if self.reverse { STATE } else { 0 };
        for step in 0..x.nrows() {
            let i = if self.reverse {
                x.nrows() - step - 1
            } else {
                step
            };
            recurrent.assign(&self.recurrent_bias);
            general_mat_vec_mul(1.0, &self.recurrent, &h, 1.0, &mut recurrent);
            let row = x.row(i);
            for j in 0..STATE {
                let r = sigmoid(row[j] + recurrent[j]);
                let z = sigmoid(row[j + STATE] + recurrent[j + STATE]);
                let n = (row[j + 2 * STATE] + r * recurrent[j + 2 * STATE]).tanh();
                h[j] = n + z * (h[j] - n);
                output[[i, offset + j]] = h[j];
            }
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    (1.0 + (-x).exp()).recip()
}

pub(super) struct Classifier {
    project: Matrix,
    bias: Array1<f32>,
    forward: Gru,
    reverse: Gru,
    head: Matrix,
    head_bias: Array1<f32>,
}

fn normalized(x: ArrayView1<'_, f32>, mut dest: ArrayViewMut1<'_, f32>) {
    let width = x.len();
    let mean = x.sum() / width as f32;
    let variance = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
    let inv = (variance + 1e-5).sqrt().recip();
    for (d, v) in dest.iter_mut().zip(x.iter()) {
        *d = (v - mean) * inv;
    }
}

impl Classifier {
    pub(super) fn load(adapter: &Weights<'_>, width: usize) -> Checked<Self> {
        Ok(Self {
            project: adapter.matrix("project.1.weight", PROJECTED, width * 2 + 5)?,
            bias: adapter.vector("project.1.bias", PROJECTED)?,
            forward: Gru::load(adapter, false)?,
            reverse: Gru::load(adapter, true)?,
            head: adapter.matrix("head.1.weight", LABELS, STATE * 2)?,
            head_bias: adapter.vector("head.1.bias", LABELS)?,
        })
    }

    // A fresh GRU state for each paragraph, even in a packed encoder call.
    pub(super) fn logits(
        &self,
        mid: ArrayView2<'_, f32>,
        last: ArrayView2<'_, f32>,
        words: &[Word],
    ) -> Checked<Matrix> {
        let width = mid.ncols();
        if width != last.ncols()
            || 2 * width + 5 != self.project.ncols()
            || mid.nrows() != last.nrows()
            || words.iter().any(|word| word.column >= mid.nrows())
        {
            return Err("model");
        }
        let mut input = Matrix::zeros((words.len(), width * 2 + 5));
        for (mut row, word) in input.outer_iter_mut().zip(words) {
            normalized(
                mid.row(word.column),
                row.slice_axis_mut(Axis(0), Slice::from(..width)),
            );
            normalized(
                last.row(word.column),
                row.slice_axis_mut(Axis(0), Slice::from(width..2 * width)),
            );
            for (i, flag) in word.shape.iter().enumerate() {
                row[2 * width + i] = u8::from(*flag) as f32;
            }
        }
        let mut projected = input.dot(&self.project.t());
        projected += &self.bias;
        projected
            .mapv_inplace(|x| 0.5 * x * (1.0 + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2)));
        let mut context = Matrix::zeros((words.len(), 2 * STATE));
        self.forward.forward(&projected, &mut context);
        self.reverse.forward(&projected, &mut context);
        let mut logits = context.dot(&self.head.t());
        logits += &self.head_bias;
        if !logits.iter().all(|x| x.is_finite()) {
            return Err("model");
        }
        Ok(logits)
    }
}
