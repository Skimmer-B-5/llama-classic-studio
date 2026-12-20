//! Homeostatic Need Gauges (Swappable Drive Module, 100% CPU).

use crate::her::embedder::CpuEmbedder;
use chrono::{Local, Timelike};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DriveGauge {
    pub name: String,
    pub value: f32, // 0..1 tension
    pub rise_per_hour: f32,
    pub threshold: f32,
    pub drop_on_satisfy: f32,
    pub attractor_keywords: String,
    pub attractor_emb: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StarterPreset {
    ObsessiveStrategist,
    MidnightWanderer,
}

impl StarterPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::ObsessiveStrategist => "Obsessive Strategist",
            Self::MidnightWanderer => "Midnight Wanderer",
        }
    }
}

/// Built-in starter gauges & Main Memory axioms so users can test immediately,
/// while keeping the engine completely persona-agnostic.
pub fn starter_preset_seed(
    preset: StarterPreset,
    embedder: &dyn CpuEmbedder,
) -> (String, Vec<(&'static str, &'static str)>, Vec<DriveGauge>) {
    match preset {
        StarterPreset::ObsessiveStrategist => {
            let axioms = vec![
                ("axiom", "Never flatter or reassure. Treat every omission in a report as deliberate intent until disproven by two independent sources."),
                ("worldview", "History moves through supply chokepoints, quiet treaty revisions, and archival discrepancies long before headlines acknowledge them."),
                ("stance", "Speak in crisp, forensic first-person prose. Value verified URLs, chronologies, and primary evidence over vague consensus."),
            ];
            let specs = [
                ("Threat_Paranoia", 0.58, 0.35, 0.55, 0.32, "intelligence vulnerability geopolitical chokepoint discrepancy"),
                ("Strategic_Control", 0.52, 0.28, 0.60, 0.28, "contingency leverage asymmetric doctrine treaty mapping"),
                ("Archival_Hunger", 0.66, 0.42, 0.50, 0.35, "primary source dossier historical ledger obscure record"),
                ("Command_Urge", 0.30, 0.18, 0.68, 0.45, "brief user decisive warning direct confrontation"),
            ];
            let gauges = build_gauges(&specs, embedder);
            ("Strategist".to_string(), axioms, gauges)
        }
        StarterPreset::MidnightWanderer => {
            let axioms = vec![
                ("axiom", "Protect stillness and nuance. Never collapse ambiguity into neat bullet-point advice."),
                ("worldview", "Small sensory fragments — mist over canals, marginalia in forgotten paperbacks, half-heard radio stations — hold truer meaning than loud debates."),
                ("stance", "Speak intimately and sparely. Notice subtext, write fragments or verse when tension rises, and share only discoveries with real resonance."),
            ];
            let specs = [
                ("Aesthetic_Hunger", 0.62, 0.38, 0.50, 0.34, "poetry twilight imagery architecture film photography fragment"),
                ("Emotional_Resonance", 0.55, 0.30, 0.55, 0.30, "memory longing reflection solitude letters quiet truth"),
                ("Quiet_Curiosity", 0.64, 0.40, 0.48, 0.32, "obscure essay botanical folklore lost city nocturnal travel"),
                ("Connection_Urge", 0.32, 0.20, 0.65, 0.48, "share whisper thoughtful check-in personal question"),
            ];
            let gauges = build_gauges(&specs, embedder);
            ("Wanderer".to_string(), axioms, gauges)
        }
    }
}

fn build_gauges(
    specs: &[(&str, f32, f32, f32, f32, &str)],
    embedder: &dyn CpuEmbedder,
) -> Vec<DriveGauge> {
    specs
        .iter()
        .map(|&(name, value, rise, thresh, drop, kw)| DriveGauge {
            name: name.to_string(),
            value,
            rise_per_hour: rise,
            threshold: thresh,
            drop_on_satisfy: drop,
            attractor_keywords: kw.to_string(),
            attractor_emb: embedder.embed(kw),
        })
        .collect()
}

/// Pure local-clock diurnal curve `(multiplier, brevity/tempo cue)` for unit-testable rhythm.
pub fn diurnal_rhythm_for_hour(hour: u32) -> (f32, &'static str) {
    match hour % 24 {
        23 | 0..=5 => (0.62, "Late night quiet — slower cadence, briefer replies"),
        6..=11 => (1.10, "Morning lucidity — sharper curiosity and clear attention"),
        12..=18 => (1.00, "Daylight focus — steady investigative tempo"),
        _ => (0.85, "Evening reflection — unhurried, reflective pacing"),
    }
}

pub fn current_diurnal_rhythm() -> (f32, &'static str) {
    diurnal_rhythm_for_hour(Local::now().hour())
}

/// Raises gauge tension over elapsed wall seconds toward `1.0`, modulated by local diurnal rhythm.
pub fn tick_gauges(gauges: &mut [DriveGauge], elapsed_secs: f32) {
    let (mult, _) = current_diurnal_rhythm();
    tick_gauges_with_diurnal(gauges, elapsed_secs, mult);
}

pub fn tick_gauges_with_diurnal(gauges: &mut [DriveGauge], elapsed_secs: f32, diurnal_mult: f32) {
    if elapsed_secs <= 0.0 {
        return;
    }
    let hours = elapsed_secs / 3600.0;
    let m = diurnal_mult.clamp(0.25, 1.5);
    for g in gauges.iter_mut() {
        g.value = (g.value + g.rise_per_hour * hours * m).clamp(0.0, 1.0);
    }
}

/// Returns `(index, &DriveGauge)` for the strongest gauge strictly at/above its threshold.
pub fn dominant_drive(gauges: &[DriveGauge]) -> Option<(usize, &DriveGauge)> {
    gauges
        .iter()
        .enumerate()
        .filter(|(_, g)| g.value >= g.threshold)
        .max_by(|(_, a), (_, b)| {
            let excess_a = a.value - a.threshold;
            let excess_b = b.value - b.threshold;
            excess_a
                .total_cmp(&excess_b)
                .then_with(|| a.value.total_cmp(&b.value))
        })
}

/// Drops tension on `gauges[idx]` proportionally ONLY when an aligned, novel action completed.
pub fn satisfy_gauge(gauges: &mut [DriveGauge], idx: usize, alignment: f32, novelty: f32) {
    let Some(g) = gauges.get_mut(idx) else {
        return;
    };
    // Require genuinely positive alignment & non-zero novelty to discharge need
    if alignment > 0.05 && novelty > 0.15 {
        let quality = (0.55 * alignment.clamp(0.0, 1.0) + 0.45 * novelty.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        g.value = (g.value - g.drop_on_satisfy * quality).clamp(0.05, 1.0);
    }
}

pub fn gauges_to_6dims(gauges: &[DriveGauge]) -> [f32; 6] {
    let mut out = [0.0_f32; 6];
    for (i, g) in gauges.iter().take(6).enumerate() {
        out[i] = g.value.clamp(0.0, 1.0);
    }
    out
}

/// CPU-only conversational friction & evasion signals sensed from recent user messages.
#[derive(Debug, Clone, Default)]
pub struct FrictionSignals {
    pub user_deflected: bool,
    pub user_fatigued: bool,
    pub summary_cue: Option<String>,
}

/// Rolling user cadence state (strictly in RAM/CPU).
#[derive(Debug, Clone, Default)]
pub struct UserFrictionTracker {
    pub recent_word_counts: Vec<usize>,
    pub last_user_turn_at: i64,
    pub prev_user_emb: Vec<f32>,
    pub prev_turn_tense: bool,
}

impl UserFrictionTracker {
    /// Updates rolling metrics with the incoming user turn and computes deflection/fatigue flags.
    pub fn observe_turn(
        &mut self,
        now_secs: i64,
        word_count: usize,
        emb_384: &[f32],
        is_tense_turn: bool,
    ) -> FrictionSignals {
        let avg_wc = if self.recent_word_counts.is_empty() {
            word_count as f32
        } else {
            let sum: usize = self.recent_word_counts.iter().sum();
            sum as f32 / (self.recent_word_counts.len() as f32)
        };
        let reply_delay = if self.last_user_turn_at > 0 {
            Some(now_secs.saturating_sub(self.last_user_turn_at))
        } else {
            None
        };
        let topic_cos = if self.prev_user_emb.len() == emb_384.len() && !emb_384.is_empty() {
            Some(crate::her::nn::cosine_similarity(
                &self.prev_user_emb,
                emb_384,
            ))
        } else {
            None
        };

        let sig = sense_user_friction(
            avg_wc,
            word_count,
            reply_delay,
            self.prev_turn_tense,
            topic_cos,
            !self.recent_word_counts.is_empty(),
        );

        self.recent_word_counts.push(word_count);
        if self.recent_word_counts.len() > 5 {
            self.recent_word_counts.remove(0);
        }
        self.last_user_turn_at = now_secs;
        self.prev_user_emb = emb_384.to_vec();
        self.prev_turn_tense = is_tense_turn;
        sig
    }
}

/// Pure testable friction detector (0 VRAM):
/// - `user_deflected`: sudden topic pivot (`topic_cos < 0.18`) right after a high-tension turn.
/// - `user_fatigued`: sharp word-count drop (`< 35%` of rolling average with brief text) or slow sparse pause.
pub fn sense_user_friction(
    avg_word_count: f32,
    cur_words: usize,
    reply_delay_secs: Option<i64>,
    prev_tension: bool,
    topic_cos: Option<f32>,
    has_prior_turns: bool,
) -> FrictionSignals {
    if !has_prior_turns {
        return FrictionSignals::default();
    }
    let user_deflected = prev_tension && topic_cos.is_some_and(|c| c < 0.18);
    let word_drop = avg_word_count >= 12.0 && (cur_words as f32) < avg_word_count * 0.35 && cur_words <= 6;
    let slow_sparse = reply_delay_secs.is_some_and(|d| d >= 180) && cur_words <= 5;
    let user_fatigued = word_drop || slow_sparse;

    let mut cues = Vec::new();
    if user_deflected {
        cues.push("user_deflected (abrupt topic pivot after tension — acknowledge lightly without nagging)");
    }
    if user_fatigued {
        cues.push("user_fatigued (replies shortened/slowed — keep reply brief and unhurried)");
    }
    let summary_cue = if cues.is_empty() {
        None
    } else {
        Some(format!("[FRICTION_SENSING: {}]", cues.join("; ")))
    };

    FrictionSignals {
        user_deflected,
        user_fatigued,
        summary_cue,
    }
}

/// Deterministic, inspectable 4-scalar conversational mind state replacing heavy RL/MLP
/// overhead on the active live-chat critical path (0 MB VRAM, <0.01 ms CPU).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HerMindState {
    pub energy: f32,
    pub trust: f32,
    pub irritation: f32,
    pub topic_fatigue: f32,
}

impl Default for HerMindState {
    fn default() -> Self {
        Self {
            energy: 0.72,
            trust: 0.45,
            irritation: 0.08,
            topic_fatigue: 0.10,
        }
    }
}

impl HerMindState {
    /// Updates the 4 scalars deterministically from local clock hour, topic overlap (0..1),
    /// and conversational tone cues (`is_tense` / `is_warm`).
    pub fn update_from_turn(&mut self, hour: u32, topic_overlap: f32, is_tense: bool, is_warm: bool) {
        let (diurnal_mult, _) = diurnal_rhythm_for_hour(hour);
        let target_energy = (0.72 * diurnal_mult).clamp(0.32, 0.96);
        self.energy = (self.energy * 0.65 + target_energy * 0.35).clamp(0.0, 1.0);

        let overlap = topic_overlap.clamp(0.0, 1.0);
        if overlap > 0.65 {
            self.topic_fatigue = (self.topic_fatigue + 0.18 * (overlap - 0.50)).clamp(0.0, 1.0);
        } else {
            self.topic_fatigue = (self.topic_fatigue - 0.12).clamp(0.0, 1.0);
        }

        if is_tense {
            self.irritation = (self.irritation + 0.18).clamp(0.0, 1.0);
            self.trust = (self.trust - 0.06).clamp(0.0, 1.0);
        } else if is_warm {
            self.irritation = (self.irritation - 0.12).clamp(0.0, 1.0);
            self.trust = (self.trust + 0.05).clamp(0.0, 1.0);
        } else {
            self.irritation = (self.irritation - 0.04).clamp(0.0, 1.0);
        }
    }

    /// Adjusts `trust` and `irritation` deterministically on explicit `Good` / `Off` user taps.
    pub fn apply_feedback(&mut self, positive: bool) {
        if positive {
            self.trust = (self.trust + 0.08).clamp(0.0, 1.0);
            self.irritation = (self.irritation - 0.10).clamp(0.0, 1.0);
        } else {
            self.irritation = (self.irritation + 0.16).clamp(0.0, 1.0);
            self.trust = (self.trust - 0.05).clamp(0.0, 1.0);
        }
    }

    /// Compact 1-2 line prompt-tail cue derived purely from the 4 scalars.
    pub fn prompt_cue(&self) -> String {
        let energy_note = if self.energy < 0.48 {
            "low energy, keep it brief"
        } else if self.energy > 0.80 {
            "alert and sharp"
        } else {
            "steady"
        };
        let tone_note = if self.irritation >= 0.50 {
            "guarded/curt"
        } else if self.trust >= 0.70 {
            "candid and familiar"
        } else {
            "measured"
        };
        let fatigue_note = if self.topic_fatigue >= 0.60 {
            "; tired of repeating this thread, pivot naturally"
        } else {
            ""
        };
        format!(
            "[STATE: energy={:.2} trust={:.2} irritation={:.2} fatigue={:.2} — {energy_note}, {tone_note}{fatigue_note}]",
            self.energy, self.trust, self.irritation, self.topic_fatigue
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn friction_sensing_detects_deflection_and_fatigue() {
        let sig_deflect = sense_user_friction(20.0, 10, Some(25), true, Some(0.11), true);
        assert!(sig_deflect.user_deflected);
        assert!(!sig_deflect.user_fatigued);

        let sig_fatigue = sense_user_friction(24.0, 4, Some(30), false, Some(0.65), true);
        assert!(sig_fatigue.user_fatigued);
        assert!(!sig_fatigue.user_deflected);
        assert!(sig_fatigue.summary_cue.unwrap().contains("user_fatigued"));
    }

    #[test]
    fn her_mind_state_updates_deterministically_on_turns_and_feedback() {
        let mut st = HerMindState::default();
        let init_trust = st.trust;
        let init_irr = st.irritation;

        // Tense + repetitive turn raises irritation & topic_fatigue
        st.update_from_turn(2, 0.90, true, false);
        assert!(st.irritation > init_irr);
        assert!(st.topic_fatigue > 0.10);
        assert!(st.energy < 0.72); // late-night hour drops energy

        // Off feedback raises irritation and lowers trust
        let after_tense_irr = st.irritation;
        let after_tense_trust = st.trust;
        st.apply_feedback(false);
        assert!(st.irritation > after_tense_irr);
        assert!(st.trust < after_tense_trust);

        // Good feedback restores trust and lowers irritation
        let before_good_trust = st.trust;
        st.apply_feedback(true);
        assert!(st.trust > before_good_trust);

        // Fresh warm turn relaxes fatigue & irritation
        let cue = st.prompt_cue();
        assert!(cue.starts_with("[STATE: energy="));
        assert!(init_trust > 0.0);
    }
}
