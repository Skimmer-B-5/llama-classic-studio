//! Pure-Rust `f32` neural primitives with analytic gradients, LayerNorm, AdamW,
//! global L2 gradient norm clipping, and deterministic `.charnet` serde serialization.

use serde::{Deserialize, Serialize};

const SQRT_2_OVER_PI: f32 = 0.797_884_56;

/// Deterministic SplitMix64 PRNG so Brain 1 needs zero external RNG crates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) / ((1u32 << 24) as f32)
    }

    /// Box-Muller standard normal sample.
    pub fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f32::consts::TAU * u2;
        r * theta.cos()
    }
}

/// Dense Linear layer with embedded AdamW moments & gradient buffers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Linear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    #[serde(skip, default)]
    pub gw: Vec<f32>,
    #[serde(skip, default)]
    pub gb: Vec<f32>,
    pub mw: Vec<f32>,
    pub vw: Vec<f32>,
    pub mb: Vec<f32>,
    pub vb: Vec<f32>,
}

impl Linear {
    /// Initializes with Xavier/He scale (`gain = sqrt(2)` for GELU, `1.0` for linear/tanh).
    pub fn new(in_dim: usize, out_dim: usize, gain: f32, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let std = gain / (in_dim.max(1) as f32).sqrt();
        let w_len = out_dim * in_dim;
        let mut w = Vec::with_capacity(w_len);
        for _ in 0..w_len {
            w.push(rng.next_normal() * std);
        }
        Self {
            in_dim,
            out_dim,
            w,
            b: vec![0.0; out_dim],
            gw: vec![0.0; w_len],
            gb: vec![0.0; out_dim],
            mw: vec![0.0; w_len],
            vw: vec![0.0; w_len],
            mb: vec![0.0; out_dim],
            vb: vec![0.0; out_dim],
        }
    }

    fn ensure_grad_and_opt_buffers(&mut self) {
        let w_len = self.w.len();
        let b_len = self.b.len();
        if self.gw.len() != w_len {
            self.gw.resize(w_len, 0.0);
        }
        if self.gb.len() != b_len {
            self.gb.resize(b_len, 0.0);
        }
        if self.mw.len() != w_len {
            self.mw.resize(w_len, 0.0);
        }
        if self.vw.len() != w_len {
            self.vw.resize(w_len, 0.0);
        }
        if self.mb.len() != b_len {
            self.mb.resize(b_len, 0.0);
        }
        if self.vb.len() != b_len {
            self.vb.resize(b_len, 0.0);
        }
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.in_dim);
        let mut out = Vec::with_capacity(self.out_dim);
        for o in 0..self.out_dim {
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut sum = self.b[o];
            for (w_oi, xi) in row.iter().zip(x.iter()) {
                sum += w_oi * xi;
            }
            out.push(sum);
        }
        out
    }

    /// Accumulates gradients into `self.gw` and `self.gb`, and returns `d_x`.
    pub fn backward(&mut self, x: &[f32], d_out: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(d_out.len(), self.out_dim);
        self.ensure_grad_and_opt_buffers();
        let mut d_x = vec![0.0_f32; self.in_dim];
        for o in 0..self.out_dim {
            let go = d_out[o];
            self.gb[o] += go;
            let base = o * self.in_dim;
            let row = &self.w[base..base + self.in_dim];
            let gw_row = &mut self.gw[base..base + self.in_dim];
            for i in 0..self.in_dim {
                gw_row[i] += go * x[i];
                d_x[i] += go * row[i];
            }
        }
        d_x
    }

    pub fn zero_grad(&mut self) {
        self.ensure_grad_and_opt_buffers();
        self.gw.fill(0.0);
        self.gb.fill(0.0);
    }

    pub fn grad_sq_norm(&mut self) -> f32 {
        self.ensure_grad_and_opt_buffers();
        let sw: f32 = self.gw.iter().map(|&g| if g.is_finite() { g * g } else { 0.0 }).sum();
        let sb: f32 = self.gb.iter().map(|&g| if g.is_finite() { g * g } else { 0.0 }).sum();
        sw + sb
    }

    pub fn apply_adamw_scaled(&mut self, lr: f32, wd: f32, step: u64, grad_scale: f32) {
        self.ensure_grad_and_opt_buffers();
        let b1 = 0.9_f32;
        let b2 = 0.999_f32;
        let eps = 1e-8_f32;
        let t = step.max(1) as i32;
        let b1_corr = (1.0 - b1.powi(t)).max(1e-8);
        let b2_corr = (1.0 - b2.powi(t)).max(1e-8);

        for i in 0..self.w.len() {
            let g = if self.gw[i].is_finite() {
                self.gw[i] * grad_scale
            } else {
                0.0
            };
            self.mw[i] = b1 * self.mw[i] + (1.0 - b1) * g;
            self.vw[i] = b2 * self.vw[i] + (1.0 - b2) * g * g;
            let mh = self.mw[i] / b1_corr;
            let vh = self.vw[i] / b2_corr;
            self.w[i] -= lr * (wd * self.w[i] + mh / (vh.sqrt() + eps));
            self.gw[i] = 0.0;
        }
        for i in 0..self.b.len() {
            let g = if self.gb[i].is_finite() {
                self.gb[i] * grad_scale
            } else {
                0.0
            };
            self.mb[i] = b1 * self.mb[i] + (1.0 - b1) * g;
            self.vb[i] = b2 * self.vb[i] + (1.0 - b2) * g * g;
            let mh = self.mb[i] / b1_corr;
            let vh = self.vb[i] / b2_corr;
            self.b[i] -= lr * mh / (vh.sqrt() + eps);
            self.gb[i] = 0.0;
        }
    }

    #[allow(dead_code)]
    pub fn adamw_step(&mut self, lr: f32, wd: f32, step: u64, clip_norm: f32) {
        let gnorm = self.grad_sq_norm().sqrt();
        let scale = if clip_norm > 0.0 && gnorm > clip_norm {
            clip_norm / (gnorm + 1e-6)
        } else {
            1.0
        };
        self.apply_adamw_scaled(lr, wd, step, scale);
    }
}

/// 1D LayerNorm with embedded AdamW moments.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerNorm {
    pub dim: usize,
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
    pub eps: f32,
    #[serde(skip, default)]
    pub g_gamma: Vec<f32>,
    #[serde(skip, default)]
    pub g_beta: Vec<f32>,
    pub m_gamma: Vec<f32>,
    pub v_gamma: Vec<f32>,
    pub m_beta: Vec<f32>,
    pub v_beta: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct LayerNormCache {
    pub x_hat: Vec<f32>,
    pub inv_std: f32,
}

impl LayerNorm {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            gamma: vec![1.0; dim],
            beta: vec![0.0; dim],
            eps: 1e-5,
            g_gamma: vec![0.0; dim],
            g_beta: vec![0.0; dim],
            m_gamma: vec![0.0; dim],
            v_gamma: vec![0.0; dim],
            m_beta: vec![0.0; dim],
            v_beta: vec![0.0; dim],
        }
    }

    fn ensure_buffers(&mut self) {
        let d = self.dim;
        if self.g_gamma.len() != d {
            self.g_gamma.resize(d, 0.0);
        }
        if self.g_beta.len() != d {
            self.g_beta.resize(d, 0.0);
        }
        if self.m_gamma.len() != d {
            self.m_gamma.resize(d, 0.0);
        }
        if self.v_gamma.len() != d {
            self.v_gamma.resize(d, 0.0);
        }
        if self.m_beta.len() != d {
            self.m_beta.resize(d, 0.0);
        }
        if self.v_beta.len() != d {
            self.v_beta.resize(d, 0.0);
        }
    }

    pub fn forward(&self, x: &[f32]) -> (Vec<f32>, LayerNormCache) {
        debug_assert_eq!(x.len(), self.dim);
        let n = self.dim.max(1) as f32;
        let mean = x.iter().sum::<f32>() / n;
        let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv_std = 1.0 / (var + self.eps).sqrt();

        let mut x_hat = Vec::with_capacity(self.dim);
        let mut out = Vec::with_capacity(self.dim);
        for i in 0..self.dim {
            let h = (x[i] - mean) * inv_std;
            x_hat.push(h);
            out.push(self.gamma[i] * h + self.beta[i]);
        }
        (out, LayerNormCache { x_hat, inv_std })
    }

    pub fn backward(&mut self, cache: &LayerNormCache, d_out: &[f32]) -> Vec<f32> {
        self.ensure_buffers();
        let n = self.dim.max(1) as f32;
        let mut d_xhat = vec![0.0_f32; self.dim];
        let mut sum_dxhat = 0.0_f32;
        let mut sum_dxhat_xhat = 0.0_f32;
        for i in 0..self.dim {
            self.g_gamma[i] += d_out[i] * cache.x_hat[i];
            self.g_beta[i] += d_out[i];
            let dx = d_out[i] * self.gamma[i];
            d_xhat[i] = dx;
            sum_dxhat += dx;
            sum_dxhat_xhat += dx * cache.x_hat[i];
        }
        let mut d_x = Vec::with_capacity(self.dim);
        for i in 0..self.dim {
            let v = (d_xhat[i] - sum_dxhat / n - cache.x_hat[i] * (sum_dxhat_xhat / n))
                * cache.inv_std;
            d_x.push(v);
        }
        d_x
    }

    pub fn zero_grad(&mut self) {
        self.ensure_buffers();
        self.g_gamma.fill(0.0);
        self.g_beta.fill(0.0);
    }

    pub fn grad_sq_norm(&mut self) -> f32 {
        self.ensure_buffers();
        let sg: f32 = self.g_gamma.iter().map(|&g| if g.is_finite() { g * g } else { 0.0 }).sum();
        let sb: f32 = self.g_beta.iter().map(|&g| if g.is_finite() { g * g } else { 0.0 }).sum();
        sg + sb
    }

    pub fn apply_adamw_scaled(&mut self, lr: f32, step: u64, grad_scale: f32) {
        self.ensure_buffers();
        let b1 = 0.9_f32;
        let b2 = 0.999_f32;
        let eps = 1e-8_f32;
        let t = step.max(1) as i32;
        let b1_corr = (1.0 - b1.powi(t)).max(1e-8);
        let b2_corr = (1.0 - b2.powi(t)).max(1e-8);

        for i in 0..self.dim {
            let gg = if self.g_gamma[i].is_finite() {
                self.g_gamma[i] * grad_scale
            } else {
                0.0
            };
            self.m_gamma[i] = b1 * self.m_gamma[i] + (1.0 - b1) * gg;
            self.v_gamma[i] = b2 * self.v_gamma[i] + (1.0 - b2) * gg * gg;
            let mh = self.m_gamma[i] / b1_corr;
            let vh = self.v_gamma[i] / b2_corr;
            self.gamma[i] -= lr * mh / (vh.sqrt() + eps);
            self.g_gamma[i] = 0.0;

            let gb = if self.g_beta[i].is_finite() {
                self.g_beta[i] * grad_scale
            } else {
                0.0
            };
            self.m_beta[i] = b1 * self.m_beta[i] + (1.0 - b1) * gb;
            self.v_beta[i] = b2 * self.v_beta[i] + (1.0 - b2) * gb * gb;
            let mbh = self.m_beta[i] / b1_corr;
            let vbh = self.v_beta[i] / b2_corr;
            self.beta[i] -= lr * mbh / (vbh.sqrt() + eps);
            self.g_beta[i] = 0.0;
        }
    }
}

/// Applies global L2 norm clipping (`clip_norm`, e.g., `1.0`) across all `Linear` and `LayerNorm`
/// layers of a network and runs one synchronized AdamW update step.
pub fn adamw_step_group(
    linears: &mut [&mut Linear],
    norms: &mut [&mut LayerNorm],
    lr: f32,
    wd: f32,
    step: u64,
    clip_norm: f32,
) {
    let mut sq_norm = 0.0_f32;
    for l in linears.iter_mut() {
        sq_norm += l.grad_sq_norm();
    }
    for n in norms.iter_mut() {
        sq_norm += n.grad_sq_norm();
    }
    let norm = sq_norm.sqrt();
    let scale = if clip_norm > 0.0 && norm > clip_norm {
        clip_norm / (norm + 1e-6)
    } else {
        1.0
    };
    for l in linears.iter_mut() {
        l.apply_adamw_scaled(lr, wd, step, scale);
    }
    for n in norms.iter_mut() {
        n.apply_adamw_scaled(lr, step, scale);
    }
}

#[inline]
pub fn gelu_scalar(x: f32) -> f32 {
    let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

#[inline]
pub fn gelu_grad_scalar(x: f32) -> f32 {
    let x2 = x * x;
    let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x2);
    let t = inner.tanh();
    let sech2 = 1.0 - t * t;
    let d_inner = SQRT_2_OVER_PI * (1.0 + 3.0 * 0.044715 * x2);
    0.5 * (1.0 + t) + 0.5 * x * sech2 * d_inner
}

pub fn gelu(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| gelu_scalar(v)).collect()
}

pub fn gelu_grad(pre_act: &[f32], d_out: &[f32]) -> Vec<f32> {
    pre_act
        .iter()
        .zip(d_out.iter())
        .map(|(&x, &g)| g * gelu_grad_scalar(x))
        .collect()
}

pub fn tanh(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v.tanh()).collect()
}

pub fn tanh_grad(post_tanh: &[f32], d_out: &[f32]) -> Vec<f32> {
    post_tanh
        .iter()
        .zip(d_out.iter())
        .map(|(&y, &g)| g * (1.0 - y * y))
        .collect()
}

pub fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&v| (v - max_l).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
    for v in exps.iter_mut() {
        *v /= sum;
    }
    exps
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

pub fn l2_normalize(v: &mut [f32]) {
    let sq: f32 = v.iter().map(|x| x * x).sum();
    if sq > 1e-12 {
        let inv = 1.0 / sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0_f32;
    let mut na = 0.0_f32;
    let mut nb = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na <= 1e-12 || nb <= 1e-12 {
        0.0
    } else {
        (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nn_finite_difference_gradient_check() {
        let mut lin = Linear::new(6, 4, 1.0, 42);
        let mut ln = LayerNorm::new(4);
        let x = [0.3_f32, -0.7, 1.1, -0.2, 0.5, -0.9];
        let target = [0.4_f32, -0.3, 0.8, -0.1];

        lin.zero_grad();
        ln.zero_grad();
        let h = lin.forward(&x);
        let (ln_out, cache) = ln.forward(&h);
        let act = gelu(&ln_out);
        let d_act: Vec<f32> = act.iter().zip(target.iter()).map(|(a, t)| 2.0 * (a - t)).collect();
        let d_ln_out = gelu_grad(&ln_out, &d_act);
        let d_h = ln.backward(&cache, &d_ln_out);
        let d_x = lin.backward(&x, &d_h);

        let eps = 1e-3_f32;
        for wi in 0..lin.w.len() {
            let mut lp = lin.clone();
            lp.w[wi] += eps;
            let ap = gelu(&ln.forward(&lp.forward(&x)).0);
            let loss_p: f32 = ap.iter().zip(target.iter()).map(|(a, t)| (a - t).powi(2)).sum();

            let mut lm = lin.clone();
            lm.w[wi] -= eps;
            let am = gelu(&ln.forward(&lm.forward(&x)).0);
            let loss_m: f32 = am.iter().zip(target.iter()).map(|(a, t)| (a - t).powi(2)).sum();

            let num = (loss_p - loss_m) / (2.0 * eps);
            assert!(
                (num - lin.gw[wi]).abs() < 5e-3,
                "Linear weight grad mismatch at {wi}: num={num} analytic={}",
                lin.gw[wi]
            );
        }

        for gi in 0..ln.dim {
            let mut np = ln.clone();
            np.gamma[gi] += eps;
            let ap = gelu(&np.forward(&h).0);
            let loss_p: f32 = ap.iter().zip(target.iter()).map(|(a, t)| (a - t).powi(2)).sum();

            let mut nm = ln.clone();
            nm.gamma[gi] -= eps;
            let am = gelu(&nm.forward(&h).0);
            let loss_m: f32 = am.iter().zip(target.iter()).map(|(a, t)| (a - t).powi(2)).sum();

            let num = (loss_p - loss_m) / (2.0 * eps);
            assert!(
                (num - ln.g_gamma[gi]).abs() < 5e-3,
                "LayerNorm gamma grad mismatch at {gi}: num={num} analytic={}",
                ln.g_gamma[gi]
            );
        }

        assert_eq!(d_x.len(), x.len());
    }
}
