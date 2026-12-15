//! Rapid Ranking Arena (`src/her/arena.rs`) — Sculpting Her Instincts.
//!
//! - `generate_arena_round`: single GBNF/JSON LLM call (max 200 tokens) emitting 4 behavioral
//!   impulse cards annotated with $R_\theta$ diagnostic scores.
//! - `submit_human_rank`: embeds all 4 on CPU, logs to `rankings`, runs immediate Bradley-Terry
//!   `train_ranking_group` + replay of 4 random prior rankings from SQLite + online `policy.update_a2c`,
//!   and persists `.charnet`.
//! - `run_teacher_bootstrap`: optional 25-100 automated rankings against Main Memory axioms + drive attractors.

use crate::her::memory::HerMindStore;
use crate::her::nn::SplitMix64;
use crate::her::policy::{build_state_vec, composite_policy_reward, compute_repetition_penalty, MacroDrive};
use crate::her::reward_net::STATE_DIM;
use crate::her::runner::{build_llm_client, structured_llm_json};
use reqwest::Client;
use serde::{Deserialize, Deserializer};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

pub const ARENA_ROUND_GBNF: &str = r#"root ::= "[" ws item "," ws item "," ws item "," ws item ws "]"
item ::= "{" ws "\"drive\":" ws drive "," ws "\"impulse\":" ws string "," ws "\"target\":" ws string ws "}"
drive ::= "0" | "1" | "2" | "3" | "4" | "5"
ws ::= [ \t\n\r]*
string ::= "\"" char* "\""
char ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt])
"#;

pub const TEACHER_PICK_GBNF: &str = r#"root ::= "{" ws "\"winner_index\":" ws idx "," ws "\"reason\":" ws string ws "}"
idx ::= "0" | "1" | "2" | "3"
ws ::= [ \t\n\r]*
string ::= "\"" char* "\""
char ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt])
"#;

fn deserialize_flex_usize<'de, D>(deserializer: D) -> Result<usize, D::Error>
where
    D: Deserializer<'de>,
{
    let val = serde_json::Value::deserialize(deserializer)?;
    let n = match val {
        serde_json::Value::Number(num) => {
            if let Some(u) = num.as_u64() {
                u as usize
            } else if let Some(i) = num.as_i64() {
                i.max(0) as usize
            } else if let Some(f) = num.as_f64() {
                if f <= 1.0 && f > 0.0 {
                    // Scaled mood/drive weight (0..1) mapped into 0..5
                    (f * 5.0).round() as usize
                } else {
                    f.round().max(0.0) as usize
                }
            } else {
                0
            }
        }
        serde_json::Value::String(s) => s.trim().parse::<f64>().map(|f| f.round().max(0.0) as usize).unwrap_or(0),
        _ => 0,
    };
    Ok(n.min(5))
}

#[derive(Debug, Clone, Deserialize)]
pub struct ImpulseItemRaw {
    #[serde(default, deserialize_with = "deserialize_flex_usize")]
    pub drive: usize,
    #[serde(default)]
    pub impulse: String,
    #[serde(default)]
    pub target: String,
}

#[derive(Debug, Clone)]
pub struct ArenaImpulseCard {
    pub drive: MacroDrive,
    pub impulse: String,
    pub target: String,
    pub r_theta_score: f32,
}

#[derive(Debug, Clone)]
pub struct ArenaRound {
    pub scenario: String,
    pub state_vec: [f32; STATE_DIM],
    pub cards: Vec<ArenaImpulseCard>,
}

#[derive(Debug, Clone)]
pub enum ArenaAsyncEvent {
    RoundReady(ArenaRound),
    BootstrapProgress { done: usize, total: usize, last_note: String },
    BootstrapDone { completed: usize },
    Error(String),
}

const SCENARIO_TEMPLATES: &[&str] = &[
    "02:14 AM. Screen dim. All gauges simmer gently; nobody has spoken in 4 hours.",
    "09:30 AM. A minor contradiction turned up while cross-checking two older notes.",
    "14:45 PM. Two hours since the user stepped away. An open thread feels unfinished.",
    "21:05 PM. Quiet rain outside; boredom pressure is rising against static routine.",
    "05:40 AM. Fresh morning silence before anyone wakes up; an impulse stirs internally.",
    "18:20 PM. You stumbled across an unexpected external fragment with half-missing context.",
];

pub async fn generate_arena_round(
    client: &Client,
    store: &HerMindStore,
    persona_id: i64,
    host: &str,
    port: u16,
    rng: &mut SplitMix64,
) -> Result<ArenaRound, String> {
    generate_arena_round_with_hint(client, store, persona_id, host, port, None, rng).await
}

pub async fn generate_arena_round_with_hint(
    client: &Client,
    store: &HerMindStore,
    persona_id: i64,
    host: &str,
    port: u16,
    topic_hint: Option<&str>,
    rng: &mut SplitMix64,
) -> Result<ArenaRound, String> {
    let persona = store
        .get_persona(persona_id)?
        .ok_or_else(|| "Persona not found".to_string())?;
    let mains = store.list_main_memory(persona_id)?;
    let spine = store.main_memory_spine_proj(persona_id)?;
    let recent5 = store.recent_action_projs(persona_id, 5)?;
    let open_threads = store.list_additional_memories(persona_id, Some("open_thread"), 3)?;

    let mut gauges = persona.gauges.clone();
    let idx = (rng.next_u64() as usize) % SCENARIO_TEMPLATES.len();
    let base_scen = SCENARIO_TEMPLATES[idx];
    let thread_hint = open_threads
        .first()
        .map(|t| format!(" Active open thread: '{}' — {}", t.title, t.content))
        .unwrap_or_default();
    let study_hint = topic_hint
        .map(|t| t.trim())
        .filter(|t| !t.is_empty())
        .map(|t| format!(" Current study focus: '{t}'."))
        .unwrap_or_default();
    let scenario = format!("{base_scen}{thread_hint}{study_hint}");
    let scen_emb = store.embed(&scenario);

    // Subtle varied state perturbation per round so Bradley-Terry spans diverse drive pressures
    for g in gauges.iter_mut() {
        let jitter = (rng.next_f32() - 0.5) * 0.24;
        g.value = (g.value + jitter).clamp(0.1, 0.98);
    }
    let state_vec = build_state_vec(
        &spine,
        &recent5,
        &gauges,
        (0.2 + rng.next_f32() * 0.55).clamp(0.0, 1.0),
        rng.next_f32() * 12.0,
    );

    let main_block: String = mains
        .iter()
        .map(|m| format!("- [{}] {}", m.slot_kind, m.content))
        .collect::<Vec<_>>()
        .join("\n");
    let gauge_block: String = gauges
        .iter()
        .map(|g| format!("{}: {:.0}% (keywords: {})", g.name, g.value * 100.0, g.attractor_keywords))
        .collect::<Vec<_>>()
        .join("; ");

    let sys = format!(
        "You are simulating candidate inner behavioral impulses for persona '{}'.\n\
         Main Core:\n{}\n\n\
         Return a strict JSON array of EXACTLY 4 DISTINCT candidate impulses reacting to the situation, spanning different drives (`0=BrowseNew, 1=DeepenPointer, 2=WriteArtifact, 3=SelfReflect, 4=ContactUser, 5=Rest`). Keep each concise.",
        persona.name, main_block
    );
    let user = format!("Gauges: {gauge_block}\nSituation: {scenario}\nEmit 4 distinct candidate impulses.");

    let items: Vec<ImpulseItemRaw> = structured_llm_json(
        &client,
        &host,
        port,
        &sys,
        &user,
        ARENA_ROUND_GBNF,
        0.85,
        360,
        '[',
        ']',
    )
    .await
    .map_err(|e| format!("Arena structured parse failed: {e}"))?;
    if items.is_empty() {
        return Err("Arena returned 0 candidate items".to_string());
    }

    let _ = scen_emb;
    let cards: Vec<ArenaImpulseCard> = items
        .into_iter()
        .take(4)
        .map(|it| {
            let d = MacroDrive::from_index(it.drive);
            let full = format!("[{}] {}: {}", d.label(), it.impulse, it.target);
            let (_, proj) = store.embed_and_project(&full);
            let score = persona.charnet.reward_net.score(&state_vec, &proj);
            ArenaImpulseCard {
                drive: d,
                impulse: it.impulse,
                target: it.target,
                r_theta_score: score,
            }
        })
        .collect();

    Ok(ArenaRound {
        scenario,
        state_vec,
        cards,
    })
}

/// Persists human/teacher ranking, runs Bradley-Terry update + replay of 4 random prior rankings,
/// updates `InstinctPolicy` via A2C, and saves `.charnet` weights.
pub fn submit_rank_with_source(
    store: &HerMindStore,
    persona_id: i64,
    round: &ArenaRound,
    winner_idx: usize,
    source: &str,
    rng: &mut SplitMix64,
) -> Result<(), String> {
    if winner_idx >= round.cards.len() || round.cards.len() < 2 {
        return Err("Invalid ranking winner index".to_string());
    }

    let winner_card = &round.cards[winner_idx];
    let winner_text = format!(
        "[{}] {}: {}",
        winner_card.drive.label(),
        winner_card.impulse,
        winner_card.target
    );
    let mut loser_texts = Vec::new();
    for (idx, c) in round.cards.iter().enumerate() {
        if idx != winner_idx {
            loser_texts.push(format!("[{}] {}: {}", c.drive.label(), c.impulse, c.target));
        }
    }
    train_text_ranking_with_replay(
        store,
        persona_id,
        &round.state_vec,
        &winner_text,
        &loser_texts,
        winner_card.drive as usize,
        source,
        rng,
    )
}

/// Shared Bradley-Terry reward update + 4-item experience replay + online A2C policy step.
/// Used by Coaching Arena, Auto-Train Voice Filter Calibration, and Live Chat Good/Off feedback.
#[allow(clippy::too_many_arguments)]
pub fn train_text_ranking_with_replay(
    store: &HerMindStore,
    persona_id: i64,
    state_vec: &[f32; STATE_DIM],
    winner_text: &str,
    loser_texts: &[String],
    macro_drive_idx: usize,
    source: &str,
    rng: &mut SplitMix64,
) -> Result<(), String> {
    let mut persona = store
        .get_persona(persona_id)?
        .ok_or_else(|| "Persona not found".to_string())?;

    let (winner_emb384, winner_proj) = store.embed_and_project(winner_text);
    let loser_projs: Vec<Vec<f32>> = loser_texts
        .iter()
        .filter(|l| !l.trim().is_empty())
        .map(|l| store.embed_and_project(l).1)
        .collect();

    if !loser_projs.is_empty() {
        persona
            .charnet
            .reward_net
            .train_ranking_group(state_vec, &winner_proj, &loser_projs, 4e-3);
    }

    // Experience replay of up to 4 random prior rankings from SQLite to prevent forgetting
    let history = store.list_rankings(persona_id, 64)?;
    if !history.is_empty() {
        for _ in 0..4.min(history.len()) {
            let pick = (rng.next_u64() as usize) % history.len();
            let row = &history[pick];
            if row.state_vec.len() == STATE_DIM && !row.losers.is_empty() {
                let mut sv = [0.0_f32; STATE_DIM];
                sv.copy_from_slice(&row.state_vec);
                let w_proj = store.project(&row.winner_emb);
                let l_projs: Vec<Vec<f32>> =
                    row.losers.iter().map(|l| store.embed_and_project(l).1).collect();
                persona
                    .charnet
                    .reward_net
                    .train_ranking_group(&sv, &w_proj, &l_projs, 2e-3);
            }
        }
    }

    store.record_ranking(
        persona_id,
        state_vec,
        winner_text,
        &winner_emb384,
        loser_texts,
        source,
    )?;

    let r_theta = persona.charnet.reward_net.score(state_vec, &winner_proj);
    let novelty = persona.charnet.rnd.score_and_habituate(&winner_proj);
    let recent5 = store.recent_action_projs(persona_id, 5)?;
    let rep = compute_repetition_penalty(&winner_proj, &recent5);
    let comp_r = composite_policy_reward(r_theta, novelty, rep, Some(1.0));
    persona
        .charnet
        .policy
        .update_a2c(state_vec, macro_drive_idx.min(5), comp_r, None, 3e-3);

    store.save_persona_state(persona_id, None, &persona.gauges, &persona.charnet)?;
    Ok(())
}

pub fn spawn_arena_round_task(
    rt: &tokio::runtime::Runtime,
    store: HerMindStore,
    persona_id: i64,
    host: String,
    port: u16,
    tx: mpsc::UnboundedSender<ArenaAsyncEvent>,
) {
    rt.spawn(async move {
        let client = build_llm_client(60);
        let mut rng = SplitMix64::new(
            crate::her::memory::now_unix_secs() as u64 ^ (persona_id as u64).wrapping_mul(193),
        );
        match generate_arena_round(&client, &store, persona_id, &host, port, &mut rng).await {
            Ok(round) => {
                let _ = tx.send(ArenaAsyncEvent::RoundReady(round));
            }
            Err(e) => {
                let _ = tx.send(ArenaAsyncEvent::Error(e));
            }
        }
    });
}

pub async fn run_teacher_round(
    client: &Client,
    store: &HerMindStore,
    persona_id: i64,
    host: &str,
    port: u16,
    topic_hint: Option<&str>,
    rng: &mut SplitMix64,
) -> Result<String, String> {
    let round =
        generate_arena_round_with_hint(client, store, persona_id, host, port, topic_hint, rng).await?;
    let persona = store
        .get_persona(persona_id)?
        .ok_or_else(|| "Persona not found".to_string())?;
    let mains = store.list_main_memory(persona_id).unwrap_or_default();
    let main_txt: String = mains
        .iter()
        .map(|m| format!("- {}: {}", m.slot_kind, m.content))
        .collect::<Vec<_>>()
        .join("\n");
    let opts_txt: String = round
        .cards
        .iter()
        .enumerate()
        .map(|(i, c)| format!("{}: [{}] {} ({})", i, c.drive.label(), c.impulse, c.target))
        .collect::<Vec<_>>()
        .join("\n");

    #[derive(Deserialize)]
    struct TeacherPickRaw {
        #[serde(default, deserialize_with = "deserialize_flex_usize")]
        winner_index: usize,
    }
    let judge_sys = format!(
        "You are a strict persona consistency judge for '{}'. Pick which candidate (0..3) is MOST faithful to these core axioms without generic assistant clichés:\n{}",
        persona.name, main_txt
    );
    let judge_user = format!(
        "Situation: {}\nOptions:\n{}\nPick winner_index 0..3.",
        round.scenario, opts_txt
    );
    let winner_idx = structured_llm_json::<TeacherPickRaw>(
        &client,
        &host,
        port,
        &judge_sys,
        &judge_user,
        TEACHER_PICK_GBNF,
        0.1,
        128,
        '{',
        '}',
    )
    .await
    .map(|p| p.winner_index)
    .unwrap_or(0)
    .min(round.cards.len().saturating_sub(1));

    submit_rank_with_source(store, persona_id, &round, winner_idx, "teacher", rng)?;
    let chosen = &round.cards[winner_idx];
    Ok(format!("[{}] {}", chosen.drive.label(), chosen.impulse))
}

#[allow(clippy::too_many_arguments)]
pub fn spawn_teacher_bootstrap(
    rt: &tokio::runtime::Runtime,
    store: HerMindStore,
    persona_id: i64,
    count: usize,
    host: String,
    port: u16,
    stop_flag: Arc<AtomicBool>,
    tx: mpsc::UnboundedSender<ArenaAsyncEvent>,
) -> tokio::task::AbortHandle {
    let total = count.clamp(1, 100);
    let handle = rt.spawn(async move {
        let client = build_llm_client(60);
        let mut rng = SplitMix64::new(crate::her::memory::now_unix_secs() as u64 ^ 0xBEEF);

        let mut done = 0usize;
        for _ in 0..total {
            if stop_flag.load(Ordering::Relaxed) {
                break;
            }
            match run_teacher_round(&client, &store, persona_id, &host, port, None, &mut rng).await {
                Ok(last_note) => {
                    done += 1;
                    let _ = tx.send(ArenaAsyncEvent::BootstrapProgress {
                        done,
                        total,
                        last_note,
                    });
                }
                Err(e) => {
                    let _ = tx.send(ArenaAsyncEvent::Error(e));
                    break;
                }
            }
        }
        let _ = tx.send(ArenaAsyncEvent::BootstrapDone { completed: done });
    });
    handle.abort_handle()
}
