//! Bradley-Terry Pairwise Taste & Reward Network $R_\theta(s, a)$.
//!
//! Input: `[state_vec (136) || projected_action_emb (64)] = 200` floats.
//! Architecture: `200 -> 128 (LayerNorm + GELU) -> 64 (LayerNorm + GELU) -> 1` scalar score.

use crate::her::embedder::PROJ_DIM;
use crate::her::nn::{adamw_step_group, gelu, gelu_grad, sigmoid, LayerNorm, Linear};
use serde::{Deserialize, Serialize};

pub const STATE_DIM: usize = 136;
pub const REWARD_IN_DIM: usize = STATE_DIM + PROJ_DIM; // 200

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RewardNetwork {
    pub l1: Linear,
    pub ln1: LayerNorm,
    pub l2: Linear,
    pub ln2: LayerNorm,
    pub out_head: Linear,
    pub opt_step: u64,
}

impl RewardNetwork {
    pub fn new(seed: u64) -> Self {
        Self {
            l1: Linear::new(REWARD_IN_DIM, 128, 1.414, seed ^ 0xA001),
            ln1: LayerNorm::new(128),
            l2: Linear::new(128, 64, 1.414, seed ^ 0xB002),
            ln2: LayerNorm::new(64),
            out_head: Linear::new(64, 1, 0.5, seed ^ 0xC003),
            opt_step: 0,
        }
    }

    fn concat_input(state_vec: &[f32], proj_action: &[f32]) -> [f32; REWARD_IN_DIM] {
        let mut x = [0.0_f32; REWARD_IN_DIM];
        let sn = state_vec.len().min(STATE_DIM);
        x[..sn].copy_from_slice(&state_vec[..sn]);
        let an = proj_action.len().min(PROJ_DIM);
        x[STATE_DIM..STATE_DIM + an].copy_from_slice(&proj_action[..an]);
        x
    }

    fn forward_with_cache(
        &self,
        x: &[f32; REWARD_IN_DIM],
    ) -> (
        f32,
        Vec<f32>,
        crate::her::nn::LayerNormCache,
        Vec<f32>,
        Vec<f32>,
        crate::her::nn::LayerNormCache,
        Vec<f32>,
    ) {
        let h1 = self.l1.forward(x);
        let (ln1_out, ln1_cache) = self.ln1.forward(&h1);
        let a1 = gelu(&ln1_out);

        let h2 = self.l2.forward(&a1);
        let (ln2_out, ln2_cache) = self.ln2.forward(&h2);
        let a2 = gelu(&ln2_out);

        let r = self.out_head.forward(&a2)[0];
        (r, ln1_out, ln1_cache, a1, ln2_out, ln2_cache, a2)
    }

    pub fn score(&self, state_vec: &[f32], proj_action: &[f32]) -> f32 {
        let x = Self::concat_input(state_vec, proj_action);
        self.forward_with_cache(&x).0
    }

    fn accumulate_scalar_grad(&mut self, state_vec: &[f32], proj_action: &[f32], d_r: f32) -> f32 {
        let x = Self::concat_input(state_vec, proj_action);
        let (r, ln1_out, ln1_cache, a1, ln2_out, ln2_cache, a2) = self.forward_with_cache(&x);

        let d_a2 = self.out_head.backward(&a2, &[d_r]);
        let d_ln2 = gelu_grad(&ln2_out, &d_a2);
        let d_h2 = self.ln2.backward(&ln2_cache, &d_ln2);
        let d_a1 = self.l2.backward(&a1, &d_h2);
        let d_ln1 = gelu_grad(&ln1_out, &d_a1);
        let d_h1 = self.ln1.backward(&ln1_cache, &d_ln1);
        let _ = self.l1.backward(&x, &d_h1);
        r
    }

    fn zero_all(&mut self) {
        self.l1.zero_grad();
        self.ln1.zero_grad();
        self.l2.zero_grad();
        self.ln2.zero_grad();
        self.out_head.zero_grad();
    }

    fn step_adamw(&mut self, lr: f32) {
        self.opt_step = self.opt_step.saturating_add(1);
        let step = self.opt_step;
        adamw_step_group(
            &mut [&mut self.l1, &mut self.l2, &mut self.out_head],
            &mut [&mut self.ln1, &mut self.ln2],
            lr,
            1e-4,
            step,
            1.0,
        );
    }

    /// Exact pairwise Bradley-Terry update:
    /// `p = sigmoid(r+ - r-)`, `L = -ln(max(p, 1e-7))`,
    /// `dL/dr+ = -(1 - p)`, `dL/dr- = +(1 - p)`. Returns pairwise loss.
    pub fn train_pair(
        &mut self,
        state_vec: &[f32],
        a_win_proj: &[f32],
        a_lose_proj: &[f32],
        lr: f32,
    ) -> f32 {
        self.zero_all();
        let r_plus = self.score(state_vec, a_win_proj);
        let r_minus = self.score(state_vec, a_lose_proj);
        let p = sigmoid(r_plus - r_minus);
        let loss = -(p.max(1e-7)).ln();
        let om_p = 1.0 - p;

        let _ = self.accumulate_scalar_grad(state_vec, a_win_proj, -om_p);
        let _ = self.accumulate_scalar_grad(state_vec, a_lose_proj, om_p);
        self.step_adamw(lr);
        loss
    }

    /// Accumulates gradients across all `(winner, loser_i)` pairs and takes one clipped AdamW step.
    /// Returns mean Bradley-Terry loss before the step.
    pub fn train_ranking_group(
        &mut self,
        state_vec: &[f32],
        winner_proj: &[f32],
        losers_proj: &[Vec<f32>],
        lr: f32,
    ) -> f32 {
        if losers_proj.is_empty() {
            return 0.0;
        }
        if losers_proj.len() == 1 {
            return self.train_pair(state_vec, winner_proj, &losers_proj[0], lr);
        }
        self.zero_all();
        let r_plus = self.score(state_vec, winner_proj);
        let inv = 1.0 / (losers_proj.len() as f32);
        let mut total_loss = 0.0_f32;
        let mut total_win_grad = 0.0_f32;

        for lose in losers_proj {
            let r_minus = self.score(state_vec, lose);
            let p = sigmoid(r_plus - r_minus);
            total_loss += -(p.max(1e-7)).ln();
            let om_p = (1.0 - p) * inv;
            total_win_grad -= om_p;
            let _ = self.accumulate_scalar_grad(state_vec, lose, om_p);
        }
        let _ = self.accumulate_scalar_grad(state_vec, winner_proj, total_win_grad);
        self.step_adamw(lr);
        total_loss * inv
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::her::nn::l2_normalize;

    #[test]
    fn bradley_terry_loss_decreases_monotonically_across_20_pairs() {
        let mut rnet = RewardNetwork::new(777);
        let mut state = vec![0.0_f32; STATE_DIM];
        state[0] = 1.0;

        let mut win = vec![0.0_f32; PROJ_DIM];
        let mut lose = vec![0.0_f32; PROJ_DIM];
        win[2] = 1.0;
        lose[2] = -0.8;
        lose[5] = 0.6;
        l2_normalize(&mut win);
        l2_normalize(&mut lose);

        let mut losses = Vec::with_capacity(20);
        for _ in 0..20 {
            losses.push(rnet.train_pair(&state, &win, &lose, 3e-3));
        }

        for w in losses.windows(2) {
            assert!(
                w[1] <= w[0] + 1e-5,
                "Expected Bradley-Terry loss to decrease across 20 pairs: {:?}",
                losses
            );
        }
        assert!(losses[19] < losses[0] * 0.5);
        assert!(
            rnet.score(&state, &win) > rnet.score(&state, &lose),
            "RewardNet must score winner > loser"
        );
    }
}
