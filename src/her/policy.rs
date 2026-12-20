//! Instinct Policy $\pi_\phi(a \mid s)$ + Critic $V_\psi(s)$ (`136 -> 128 -> 64 -> {6, 2, 1}`).
//!
//! Includes composite A2C update with KL regularization toward uniform prior ($\beta_{KL} = 0.04$)
//! and entropy bonus ($\beta_{ent} = 0.02$) so personas never collapse into single-action spam.

use crate::her::drives::{gauges_to_6dims, DriveGauge};
use crate::her::embedder::PROJ_DIM;
use crate::her::nn::{
    adamw_step_group, cosine_similarity, gelu, gelu_grad, l2_normalize, softmax, tanh, tanh_grad,
    LayerNorm, Linear, SplitMix64,
};
use crate::her::reward_net::STATE_DIM;
use serde::{Deserialize, Serialize};

pub const NUM_ACTIONS: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(usize)]
pub enum MacroDrive {
    BrowseNew = 0,
    DeepenPointer = 1,
    WriteArtifact = 2,
    SelfReflect = 3,
    ContactUser = 4,
    Rest = 5,
}

impl MacroDrive {
    pub const ALL: [MacroDrive; NUM_ACTIONS] = [
        Self::BrowseNew,
        Self::DeepenPointer,
        Self::WriteArtifact,
        Self::SelfReflect,
        Self::ContactUser,
        Self::Rest,
    ];

    pub fn from_index(i: usize) -> Self {
        match i {
            0 => Self::BrowseNew,
            1 => Self::DeepenPointer,
            2 => Self::WriteArtifact,
            3 => Self::SelfReflect,
            4 => Self::ContactUser,
            _ => Self::Rest,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::BrowseNew => "BrowseNew",
            Self::DeepenPointer => "DeepenPointer",
            Self::WriteArtifact => "WriteArtifact",
            Self::SelfReflect => "SelfReflect",
            Self::ContactUser => "ContactUser",
            Self::Rest => "Rest",
        }
    }
}

/// CPU Effort Thermostat governing how much test-time inference a user turn warrants:
/// - `Snap`: casual banter, low urgency -> 1 fast streaming pass, no tools
/// - `Deliberate`: nuanced reflection, opinion tension, or skepticism -> 3-draft R_theta gate + Hostile Auditor
/// - `Investigate`: factual dispute, technical claim, active hypothesis clash, or lookup -> up to 3 tool hops + Hostile Auditor
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum EffortTier {
    Snap,
    #[default]
    Deliberate,
    Investigate,
}

impl EffortTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::Snap => "Snap",
            Self::Deliberate => "Deliberate",
            Self::Investigate => "Investigate",
        }
    }
}

/// Fast-path single-pass live chat router: NEVER auto-fires multi-hop `Investigate` loops
/// on normal conversational messages. Triggers live lookup only on explicit URLs, explicit
/// search cues, or when the user enables the manual live lookup toggle.
pub fn choose_live_chat_effort(
    has_explicit_url: bool,
    has_explicit_lookup_cue: bool,
    manual_lookup_enabled: bool,
) -> EffortTier {
    if has_explicit_url || has_explicit_lookup_cue || manual_lookup_enabled {
        EffortTier::Investigate
    } else {
        EffortTier::Snap
    }
}

/// Pure-CPU classifier routing every turn before `llama.cpp` allocates tokens.
#[allow(dead_code)]
pub fn choose_effort_tier(
    state_vec: &[f32; STATE_DIM],
    user_msg: &str,
    dominant_drive: Option<&DriveGauge>,
    top_opinion_conflict: f32,
    has_explicit_claim: bool,
) -> EffortTier {
    let trimmed = user_msg.trim();
    let lower = trimmed.to_ascii_lowercase();
    let word_count = trimmed.split_whitespace().count();

    let has_url = lower.contains("http://") || lower.contains("https://") || lower.contains("doi:");
    let factual_dispute_markers = [
        "prove it",
        "prove that",
        "cite ",
        "source?",
        "citation",
        "evidence",
        "incorrect",
        "wrong about",
        "fact check",
        "calculate",
        "compute",
        "how many",
        "percentage",
        "dataset",
        "table",
        "verify",
        "check this",
        "look up",
        "arxiv",
        "study shows",
    ]
    .iter()
    .any(|k| lower.contains(k));
    let has_numbers_and_question =
        trimmed.contains('?') && trimmed.chars().filter(|c| c.is_ascii_digit()).count() >= 2;

    if has_url
        || has_explicit_claim
        || factual_dispute_markers
        || has_numbers_and_question
        || top_opinion_conflict >= 0.65
    {
        return EffortTier::Investigate;
    }

    let drive_excess = dominant_drive
        .map(|d| (d.value - d.threshold).max(0.0))
        .unwrap_or(0.0);
    let gauge_peak = state_vec[128..134]
        .iter()
        .copied()
        .fold(0.0_f32, f32::max);

    let casual_greeting = [
        "hi",
        "hey",
        "hello",
        "morning",
        "evening",
        "night",
        "coffee",
        "tea",
        "how's it going",
        "what's up",
        "sup",
        "ok",
        "okay",
        "thanks",
        "thank you",
    ]
    .iter()
    .any(|g| lower == *g || (word_count <= 5 && lower.starts_with(g)));

    if (casual_greeting || (word_count <= 7 && !trimmed.contains('?')))
        && top_opinion_conflict < 0.30
        && drive_excess < 0.15
        && gauge_peak < 0.72
    {
        return EffortTier::Snap;
    }

    EffortTier::Deliberate
}

/// Builds the exact 136-dim state vector:
/// `main_spine_proj (64) || mean_recent_5_actions_proj (64) || drive_gauges (6) || [boredom_ratio, hours_since_user_clamped] (2)`.
pub fn build_state_vec(
    main_spine_proj: &[f32],
    recent_5_proj: &[Vec<f32>],
    gauges: &[DriveGauge],
    boredom_ratio: f32,
    hours_since_user: f32,
) -> [f32; STATE_DIM] {
    let mut s = [0.0_f32; STATE_DIM];
    let sn = main_spine_proj.len().min(PROJ_DIM);
    s[0..sn].copy_from_slice(&main_spine_proj[..sn]);

    if !recent_5_proj.is_empty() {
        let mut mean = [0.0_f32; PROJ_DIM];
        let count = recent_5_proj.len().min(5);
        for v in recent_5_proj.iter().take(count) {
            for (dst, &src) in mean.iter_mut().zip(v.iter().take(PROJ_DIM)) {
                *dst += src;
            }
        }
        let inv = 1.0 / (count as f32);
        for m in mean.iter_mut() {
            *m *= inv;
        }
        l2_normalize(&mut mean);
        s[64..128].copy_from_slice(&mean);
    }

    let g6 = gauges_to_6dims(gauges);
    s[128..134].copy_from_slice(&g6);
    s[134] = boredom_ratio.clamp(0.0, 1.0);
    s[135] = (hours_since_user / 24.0).clamp(0.0, 1.0);
    s
}

#[derive(Debug, Clone)]
pub struct PolicyForward {
    pub probs: [f32; NUM_ACTIONS],
    pub drift: [f32; 2], // [focus_vs_wander, intensity] in [-1, 1]
    pub value: f32,
}

#[derive(Debug, Clone)]
pub struct SampledMove {
    pub drive: MacroDrive,
    pub drift: [f32; 2],
}

/// Computes repetition penalty `[0, 1]` against last 5 executed projected embeddings.
pub fn compute_repetition_penalty(action_proj: &[f32], recent_5_proj: &[Vec<f32>]) -> f32 {
    if recent_5_proj.is_empty() {
        return 0.0;
    }
    let max_cos = recent_5_proj
        .iter()
        .take(5)
        .map(|prev| cosine_similarity(action_proj, prev))
        .fold(0.0_f32, f32::max);
    if max_cos > 0.82 {
        (0.45 + 0.55 * ((max_cos - 0.82) / 0.14).clamp(0.0, 1.0)).clamp(0.0, 1.0)
    } else if max_cos > 0.55 {
        ((max_cos - 0.55) / 0.27 * 0.25).clamp(0.0, 0.25)
    } else {
        0.0
    }
}

/// Composite RL reward specified in Step 2.6:
/// `0.55 * tanh(R_theta(s, a)) + 0.30 * R_novelty - 0.35 * R_repetition` (+ optional user bonus).
pub fn composite_policy_reward(
    r_theta: f32,
    r_novelty: f32,
    r_repetition: f32,
    human_bonus: Option<f32>,
) -> f32 {
    0.55 * r_theta.tanh()
        + 0.30 * r_novelty.clamp(0.0, 1.0)
        - 0.35 * r_repetition.clamp(0.0, 1.0)
        + human_bonus.unwrap_or(0.0) * 0.35
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstinctPolicy {
    pub trunk_l1: Linear,
    pub trunk_ln1: LayerNorm,
    pub trunk_l2: Linear,
    pub trunk_ln2: LayerNorm,

    pub actor_head: Linear,
    pub drift_head: Linear,
    pub critic_head: Linear,

    pub opt_step: u64,
}

impl InstinctPolicy {
    pub fn new(seed: u64) -> Self {
        Self {
            trunk_l1: Linear::new(STATE_DIM, 128, 1.414, seed ^ 0x5101),
            trunk_ln1: LayerNorm::new(128),
            trunk_l2: Linear::new(128, 64, 1.414, seed ^ 0x5202),
            trunk_ln2: LayerNorm::new(64),
            actor_head: Linear::new(64, NUM_ACTIONS, 0.25, seed ^ 0x5303),
            drift_head: Linear::new(64, 2, 0.25, seed ^ 0x5404),
            critic_head: Linear::new(64, 1, 0.5, seed ^ 0x5505),
            opt_step: 0,
        }
    }

    fn forward_with_cache(
        &self,
        s: &[f32; STATE_DIM],
    ) -> (
        PolicyForward,
        Vec<f32>,
        crate::her::nn::LayerNormCache,
        Vec<f32>,
        Vec<f32>,
        crate::her::nn::LayerNormCache,
        Vec<f32>,
        Vec<f32>,
    ) {
        let h1 = self.trunk_l1.forward(s);
        let (ln1_out, ln1_cache) = self.trunk_ln1.forward(&h1);
        let a1 = gelu(&ln1_out);

        let h2 = self.trunk_l2.forward(&a1);
        let (ln2_out, ln2_cache) = self.trunk_ln2.forward(&h2);
        let trunk_feat = gelu(&ln2_out);

        let logits = self.actor_head.forward(&trunk_feat);
        let probs_vec = softmax(&logits);
        let drift_vec = tanh(&self.drift_head.forward(&trunk_feat));
        let value = self.critic_head.forward(&trunk_feat)[0];

        let mut probs = [0.0_f32; NUM_ACTIONS];
        probs.copy_from_slice(&probs_vec);
        let out = PolicyForward {
            probs,
            drift: [drift_vec[0], drift_vec[1]],
            value,
        };
        (
            out,
            ln1_out,
            ln1_cache,
            a1,
            ln2_out,
            ln2_cache,
            trunk_feat,
            drift_vec,
        )
    }

    pub fn forward(&self, s: &[f32; STATE_DIM]) -> PolicyForward {
        self.forward_with_cache(s).0
    }

    pub fn sample(&self, s: &[f32; STATE_DIM], rng: &mut SplitMix64) -> SampledMove {
        let out = self.forward(s);
        let u = rng.next_f32();
        let mut acc = 0.0_f32;
        let mut chosen = NUM_ACTIONS - 1;
        for (i, &p) in out.probs.iter().enumerate() {
            acc += p;
            if u <= acc {
                chosen = i;
                break;
            }
        }
        SampledMove {
            drive: MacroDrive::from_index(chosen),
            drift: out.drift,
        }
    }

    /// Anti-caricature A2C update with KL regularization toward uniform prior (`beta_kl = 0.04`)
    /// and entropy bonus (`beta_ent = 0.02`).
    pub fn update_a2c(
        &mut self,
        state_vec: &[f32; STATE_DIM],
        action_id: usize,
        composite_reward: f32,
        drift_target: Option<[f32; 2]>,
        lr: f32,
    ) {
        self.trunk_l1.zero_grad();
        self.trunk_ln1.zero_grad();
        self.trunk_l2.zero_grad();
        self.trunk_ln2.zero_grad();
        self.actor_head.zero_grad();
        self.drift_head.zero_grad();
        self.critic_head.zero_grad();

        let act = action_id.min(NUM_ACTIONS - 1);
        let (out, ln1_out, ln1_cache, a1, ln2_out, ln2_cache, trunk_feat, drift_vec) =
            self.forward_with_cache(state_vec);

        let advantage = (composite_reward - out.value).clamp(-3.0, 3.0);
        let beta_kl = 0.04_f32;
        let beta_ent = 0.02_f32;
        let uniform = 1.0_f32 / (NUM_ACTIONS as f32);

        // Entropy H(p) = -sum_j p_j ln p_j
        let neg_entropy = out
            .probs
            .iter()
            .map(|&p| if p > 1e-8 { -p * p.ln() } else { 0.0 })
            .sum::<f32>();

        // KL(u || p) = sum_j (1/K) ln((1/K)/p_j) -> d/dz_k = p_k - 1/K (exact pull toward uniform!)
        // Wait: verify sign: minimizing beta_kl * sum_j u_j (-ln p_j):
        // d(-u_k ln p_k)/dz_k = -sum_j u_j (ind_{j=k} - p_k) = p_k - u_k!
        // When p_k > u_k, dL/dz_k > 0 => z_k decreases => pulls down overly dominant probs!
        // Total gradient on logits z_k:
        // pg: -advantage * (1_{k==act} - p_k)
        // kl: beta_kl * (p_k - uniform)
        // ent: -beta_ent * dH/dz_k = beta_ent * p_k * (ln(p_k) + H(p))
        let mut d_logits = [0.0_f32; NUM_ACTIONS];
        for k in 0..NUM_ACTIONS {
            let pk = out.probs[k].max(1e-8);
            let ind = if k == act { 1.0 } else { 0.0 };
            let g_pg = -advantage * (ind - pk);
            let g_kl = beta_kl * (pk - uniform);
            let g_ent = beta_ent * pk * (pk.ln() + neg_entropy);
            d_logits[k] = g_pg + g_kl + g_ent;
        }

        let d_trunk_act = self.actor_head.backward(&trunk_feat, &d_logits);

        let d_trunk_drift = if let Some(tgt) = drift_target {
            let d_post = [
                0.25 * (drift_vec[0] - tgt[0]),
                0.25 * (drift_vec[1] - tgt[1]),
            ];
            let d_pre = tanh_grad(&drift_vec, &d_post);
            self.drift_head.backward(&trunk_feat, &d_pre)
        } else {
            vec![0.0_f32; 64]
        };

        let val_err = (out.value - composite_reward).clamp(-2.0, 2.0);
        let _d_trunk_crit = self.critic_head.backward(&trunk_feat, &[val_err]);

        let mut d_trunk = vec![0.0_f32; 64];
        for i in 0..64 {
            d_trunk[i] = d_trunk_act[i] + d_trunk_drift[i];
        }

        let d_ln2 = gelu_grad(&ln2_out, &d_trunk);
        let d_h2 = self.trunk_ln2.backward(&ln2_cache, &d_ln2);
        let d_a1 = self.trunk_l2.backward(&a1, &d_h2);
        let d_ln1 = gelu_grad(&ln1_out, &d_a1);
        let d_h1 = self.trunk_ln1.backward(&ln1_cache, &d_ln1);
        let _ = self.trunk_l1.backward(state_vec, &d_h1);

        self.opt_step = self.opt_step.saturating_add(1);
        let step = self.opt_step;
        adamw_step_group(
            &mut [
                &mut self.trunk_l1,
                &mut self.trunk_l2,
                &mut self.actor_head,
                &mut self.drift_head,
            ],
            &mut [&mut self.trunk_ln1, &mut self.trunk_ln2],
            lr,
            1e-4,
            step,
            1.0,
        );
        // Slow two-timescale critic update keeps baseline V(s) smooth without overshooting actor advantage
        self.critic_head.adamw_step(lr * 0.05, 1e-4, step, 1.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a2c_shifts_probability_toward_rewarded_action_without_collapsing_to_one() {
        let mut spine = vec![0.0_f32; PROJ_DIM];
        spine[0] = 1.0;
        let s = build_state_vec(&spine, &[], &[], 0.2, 0.1);

        let mut pol = InstinctPolicy::new(999);
        let target = MacroDrive::WriteArtifact as usize;
        let init_prob = pol.forward(&s).probs[target];

        for _ in 0..25 {
            pol.update_a2c(&s, target, 1.5, None, 5e-3);
        }
        let after = pol.forward(&s);
        assert!(
            after.probs[target] > init_prob + 0.15,
            "Rewarded action probability should increase strongly: init={init_prob} after={}",
            after.probs[target]
        );
        // KL regularization + entropy bonus prevent 100% single-action collapse
        assert!(
            after.probs[target] < 0.995,
            "KL regularization should prevent complete single-action collapse: {}",
            after.probs[target]
        );
        assert!(
            after.probs.iter().all(|&p| p > 1e-4),
            "All actions must retain non-zero probability mass: {:?}",
            after.probs
        );
    }

    #[test]
    fn effort_thermostat_routes_snap_deliberate_investigate() {
        let s = build_state_vec(&[0.1; PROJ_DIM], &[], &[], 0.1, 0.2);
        assert_eq!(
            choose_effort_tier(&s, "hey, coffee yet?", None, 0.0, false),
            EffortTier::Snap
        );
        assert_eq!(
            choose_effort_tier(
                &s,
                "I'm not sure your approach to trust actually feels consistent to me.",
                None,
                0.4,
                false
            ),
            EffortTier::Deliberate
        );
        assert_eq!(
            choose_effort_tier(
                &s,
                "Can you verify the 1981 UK M3 inflation numbers or cite the Treasury table?",
                None,
                0.2,
                true
            ),
            EffortTier::Investigate
        );
        assert_eq!(
            choose_effort_tier(&s, "Wait", None, 0.72, false),
            EffortTier::Investigate
        );
    }

    #[test]
    fn live_chat_routing_stays_single_pass_unless_explicit_lookup() {
        assert_eq!(choose_live_chat_effort(false, false, false), EffortTier::Snap);
        assert_eq!(choose_live_chat_effort(true, false, false), EffortTier::Investigate);
        assert_eq!(choose_live_chat_effort(false, true, false), EffortTier::Investigate);
        assert_eq!(choose_live_chat_effort(false, false, true), EffortTier::Investigate);
    }
}
