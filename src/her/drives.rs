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
