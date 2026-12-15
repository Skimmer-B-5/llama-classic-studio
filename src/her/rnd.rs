//! Random Network Distillation (RND) — Artificial Dopamine & Habituation (CPU).
//!
//! `target_net`: frozen random MLP `64 -> 64 -> 32`.
//! `predictor_net`: trainable MLP `64 -> 64 -> 32` taking 1 online AdamW step per call
//! so repeated themes naturally lose novelty and drop dopamine.

use crate::her::embedder::PROJ_DIM;
use crate::her::nn::{adamw_step_group, gelu, gelu_grad, LayerNorm, Linear};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RndCuriosity {
    pub target_l1: Linear,
    pub target_l2: Linear,

    pub pred_l1: Linear,
    pub pred_ln1: LayerNorm,
    pub pred_l2: Linear,

    pub ema_mean: f32,
    pub ema_var: f32,
    pub steps: u64,
}

impl RndCuriosity {
    pub fn new(seed: u64) -> Self {
        Self {
            target_l1: Linear::new(PROJ_DIM, 64, 1.414, seed ^ 0x1010_A11C),
            target_l2: Linear::new(64, 32, 1.0, seed ^ 0x2020_BEEF),
            pred_l1: Linear::new(PROJ_DIM, 64, 1.414, seed ^ 0x3030_CAFE),
            pred_ln1: LayerNorm::new(64),
            pred_l2: Linear::new(64, 32, 1.0, seed ^ 0x4040_DEAD),
            ema_mean: 0.0,
            ema_var: 0.05,
            steps: 0,
        }
    }

    fn fixed_proj(proj_emb: &[f32]) -> [f32; PROJ_DIM] {
        let mut out = [0.0_f32; PROJ_DIM];
        let n = proj_emb.len().min(PROJ_DIM);
        out[..n].copy_from_slice(&proj_emb[..n]);
        out
    }

    fn forward_target(&self, x: &[f32; PROJ_DIM]) -> Vec<f32> {
        let h = gelu(&self.target_l1.forward(x));
        self.target_l2.forward(&h)
    }

    /// Evaluates current prediction MSE without mutating predictor (useful for diagnostics).
    #[allow(dead_code)]
    pub fn peek_raw_mse(&self, proj_emb: &[f32]) -> f32 {
        let x = Self::fixed_proj(proj_emb);
        let t = self.forward_target(&x);
        let h1 = self.pred_l1.forward(&x);
        let (ln1, _) = self.pred_ln1.forward(&h1);
        let a1 = gelu(&ln1);
        let p = self.pred_l2.forward(&a1);
        let mut sq = 0.0_f32;
        for i in 0..p.len() {
            let d = p[i] - t[i];
            sq += d * d;
        }
        sq / (p.len().max(1) as f32)
    }

    /// Computes novelty score `R_novelty in [0, 1]` using EMA mean/variance normalization
    /// and immediately performs 1 AdamW step on `predictor_net` toward `target_net`.
    pub fn score_and_habituate(&mut self, proj_emb: &[f32]) -> f32 {
        let x = Self::fixed_proj(proj_emb);
        let target_out = self.forward_target(&x);

        let h1 = self.pred_l1.forward(&x);
        let (ln1_out, ln1_cache) = self.pred_ln1.forward(&h1);
        let a1 = gelu(&ln1_out);
        let pred_out = self.pred_l2.forward(&a1);

        let dim_f = pred_out.len().max(1) as f32;
        let mut sum_sq = 0.0_f32;
        let mut d_pred = vec![0.0_f32; pred_out.len()];
        for i in 0..pred_out.len() {
            let diff = pred_out[i] - target_out[i];
            sum_sq += diff * diff;
            d_pred[i] = 2.0 * diff / dim_f;
        }
        let raw_mse = sum_sq / dim_f;

        // Track slow running EMA of raw MSE as baseline scale so repeated stimuli
        // smoothly habituate monotonically while unseen stimuli spike toward 1.0.
        if self.steps == 0 {
            self.ema_mean = raw_mse.max(1e-4);
            self.ema_var = (raw_mse * 0.25).max(1e-4);
        } else {
            let alpha = 0.02_f32;
            let diff = raw_mse - self.ema_mean;
            self.ema_mean = (self.ema_mean + alpha * diff).max(1e-5);
            self.ema_var = ((1.0 - alpha) * self.ema_var + alpha * diff * diff).max(1e-6);
        }
        self.steps = self.steps.saturating_add(1);

        let scale = (self.ema_mean + 0.5 * self.ema_var.sqrt()).max(1e-4);
        let novelty = (raw_mse / (scale + raw_mse * 0.35)).tanh().clamp(0.0, 1.0);

        // 1 online AdamW step on predictor_net (target_net remains frozen)
        self.pred_l1.zero_grad();
        self.pred_ln1.zero_grad();
        self.pred_l2.zero_grad();

        let d_a1 = self.pred_l2.backward(&a1, &d_pred);
        let d_ln1 = gelu_grad(&ln1_out, &d_a1);
        let d_h1 = self.pred_ln1.backward(&ln1_cache, &d_ln1);
        let _ = self.pred_l1.backward(&x, &d_h1);

        adamw_step_group(
            &mut [&mut self.pred_l1, &mut self.pred_l2],
            &mut [&mut self.pred_ln1],
            1.8e-3,
            1e-4,
            self.steps,
            1.0,
        );

        novelty
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::her::nn::l2_normalize;

    #[test]
    fn rnd_novelty_drops_monotonically_on_repeated_embedding() {
        let mut rnd = RndCuriosity::new(1337);
        let mut emb = vec![0.0_f32; PROJ_DIM];
        for (i, v) in emb.iter_mut().enumerate() {
            *v = ((i as f32) * 0.41).cos();
        }
        l2_normalize(&mut emb);

        let mut scores = Vec::with_capacity(10);
        for _ in 0..10 {
            scores.push(rnd.score_and_habituate(&emb));
        }
        for w in scores.windows(2) {
            assert!(
                w[1] < w[0],
                "Expected RND novelty to decrease strictly monotonically over 10 identical calls: {:?}",
                scores
            );
        }
        assert!(scores[9] < scores[0] * 0.75);
    }
}
