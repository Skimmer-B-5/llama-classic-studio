//! Custom Person Forge (`src/her/forge.rs`) — Turning a Name or Features Into a Complete Persona & Training Plan.
//!
//! Workflow:
//! 1. User supplies a Person Name (e.g. "Mahatma Gandhi", "Nikola Tesla") and/or Personality Features.
//! 2. Pre-grounds brief biographical/web context when reachable (best-effort, non-blocking on failure).
//! 3. Asks the loaded local LLM (`structured_llm_json`, safe for thinking models) what this person
//!    is genuinely fond of, their worldview axioms, exact speaking cadence rules, custom obsession drives,
//!    concrete research search queries, and calibration questions.
//! 4. Creates the isolated persona in `HerMindStore` with locked Core Rules (`main_memory`), custom
//!    `DriveGauge`s, initial `"Fond of"` / test-question `open_thread`s, and Web Cache bio links,
//!    and hands the tailored study topics straight into Auto-Train.

use crate::her::drives::DriveGauge;
use crate::her::memory::{HerMindStore, PersonaRow};
use crate::her::runner::{build_llm_client, structured_llm_json};
use crate::her::web;
use serde::Deserialize;

#[derive(Debug, Clone)]
pub struct ForgeRequest {
    pub person_name: String,
    pub features: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ForgedDriveSpec {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub keywords: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct PersonaBlueprint {
    #[serde(default)]
    pub display_name: String,
    #[serde(default)]
    pub core_axioms: Vec<String>,
    #[serde(default)]
    pub voice_rules: Vec<String>,
    #[serde(default)]
    pub blind_spots: Vec<String>,
    #[serde(default)]
    pub fond_of_topics: Vec<String>,
    #[serde(default)]
    pub search_queries: Vec<String>,
    #[serde(default)]
    pub sample_questions: Vec<String>,
    #[serde(default)]
    pub drives: Vec<ForgedDriveSpec>,
}

#[derive(Debug, Clone)]
pub struct ForgedPersonaOutcome {
    pub persona: PersonaRow,
    pub blueprint: PersonaBlueprint,
    pub pre_grounded_sources: usize,
    pub summary: String,
}

pub const PERSON_BLUEPRINT_GBNF: &str = r#"root ::= "{" ws "\"display_name\":" ws string "," ws "\"core_axioms\":" ws strlist "," ws "\"voice_rules\":" ws strlist "," ws "\"blind_spots\":" ws strlist "," ws "\"fond_of_topics\":" ws strlist "," ws "\"search_queries\":" ws strlist "," ws "\"sample_questions\":" ws strlist "," ws "\"drives\":" ws drivelist ws "}"
strlist ::= "[" ws string ("," ws string)* ws "]"
drivelist ::= "[" ws drive ("," ws drive)* ws "]"
drive ::= "{" ws "\"name\":" ws string "," ws "\"keywords\":" ws string ws "}"
ws ::= [ \t\n\r]*
string ::= "\"" char* "\""
char ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt])
"#;

fn clean_nonempty(items: Vec<String>, limit: usize) -> Vec<String> {
    let mut out = Vec::new();
    for s in items {
        let t = s.trim();
        if !t.is_empty() && !out.iter().any(|x: &String| x.eq_ignore_ascii_case(t)) {
            out.push(t.to_string());
            if out.len() >= limit {
                break;
            }
        }
    }
    out
}

fn sanitize_drive_name(raw: &str, idx: usize) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c
            } else if c == ' ' || c == '-' || c == '_' {
                '_'
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('_').to_string();
    if trimmed.is_empty() {
        format!("Inner_Drive_{}", idx + 1)
    } else {
        trimmed.chars().take(28).collect()
    }
}

pub fn materialize_blueprint_into_store(
    store: &HerMindStore,
    req: &ForgeRequest,
    mut bp: PersonaBlueprint,
    pre_hits: &[web::SearchResult],
) -> Result<ForgedPersonaOutcome, String> {
    if bp.display_name.trim().is_empty() {
        bp.display_name = if !req.person_name.trim().is_empty() {
            req.person_name.trim().to_string()
        } else {
            "Custom Persona".to_string()
        };
    }

    bp.core_axioms = clean_nonempty(bp.core_axioms, 5);
    bp.voice_rules = clean_nonempty(bp.voice_rules, 4);
    bp.blind_spots = clean_nonempty(bp.blind_spots, 3);
    bp.fond_of_topics = clean_nonempty(bp.fond_of_topics, 6);
    bp.search_queries = clean_nonempty(bp.search_queries, 6);
    bp.sample_questions = clean_nonempty(bp.sample_questions, 5);

    if bp.core_axioms.is_empty() {
        let feat = if req.features.trim().is_empty() {
            format!("Embody {} authentically from inside their real temperament and perspective.", bp.display_name)
        } else {
            req.features.trim().to_string()
        };
        bp.core_axioms.push(feat);
    }
    if bp.voice_rules.is_empty() {
        bp.voice_rules.push(format!(
            "Speak naturally in first person strictly as {}. Never break character or use generic AI assistant disclaimers.",
            bp.display_name
        ));
    }
    if bp.fond_of_topics.is_empty() {
        bp.fond_of_topics.push(format!("{} life philosophy and favorite pursuits", bp.display_name));
    }
    if bp.search_queries.is_empty() {
        bp.search_queries.push(format!("{} biography speeches writings beliefs", bp.display_name));
    }

    // Build custom DriveGauges specific to this person
    let mut gauges: Vec<DriveGauge> = Vec::new();
    for (i, d) in bp.drives.iter().take(5).enumerate() {
        let name = sanitize_drive_name(&d.name, i);
        let kw = if d.keywords.trim().is_empty() {
            bp.fond_of_topics.join(" ")
        } else {
            d.keywords.trim().to_string()
        };
        gauges.push(DriveGauge {
            name,
            value: 0.48 + (i as f32 * 0.05).min(0.25),
            rise_per_hour: 0.30,
            threshold: 0.55,
            drop_on_satisfy: 0.30,
            attractor_keywords: kw,
            attractor_emb: Vec::new(),
        });
    }
    if gauges.is_empty() {
        for (i, topic) in bp.fond_of_topics.iter().take(4).enumerate() {
            gauges.push(DriveGauge {
                name: sanitize_drive_name(&format!("Devotion_{}", i + 1), i),
                value: 0.50,
                rise_per_hour: 0.32,
                threshold: 0.55,
                drop_on_satisfy: 0.30,
                attractor_keywords: topic.clone(),
                attractor_emb: Vec::new(),
            });
        }
    }

    let mut main_entries: Vec<(String, String)> = Vec::new();
    for ax in &bp.core_axioms {
        main_entries.push(("axiom".to_string(), ax.clone()));
    }
    for vr in &bp.voice_rules {
        main_entries.push(("stance".to_string(), vr.clone()));
    }
    for bs in &bp.blind_spots {
        main_entries.push(("blind_spot".to_string(), bs.clone()));
    }
    if !req.features.trim().is_empty() {
        main_entries.push((
            "worldview".to_string(),
            format!("Defining characteristics: {}", req.features.trim()),
        ));
    }

    let persona = store.create_persona(&bp.display_name, gauges, &main_entries, None)?;

    // Seed initial Notes Cache with what this person is fond of + calibration dialogue questions
    let fond_body = format!(
        "Subjects and pursuits {} feels drawn to:\n- {}",
        persona.name,
        bp.fond_of_topics.join("\n- ")
    );
    let _ = store.add_additional_memory(
        persona.id,
        "note",
        &format!("What {} is fond of", persona.name),
        &fond_body,
        false,
        0.92,
    );
    for q in &bp.sample_questions {
        let _ = store.add_additional_memory(
            persona.id,
            "open_thread",
            q,
            &format!("Question to answer cleanly in {}'s authentic voice: {q}", persona.name),
            false,
            0.85,
        );
    }

    // Seed initial Web Cache bio anchors if pre-grounding succeeded
    let mut grounded = 0usize;
    for h in pre_hits.iter().take(3) {
        let emb = store.embed(&format!("{} {}", h.title, h.snippet));
        if store
            .upsert_address(
                persona.id,
                &h.url,
                &h.title,
                if h.snippet.trim().is_empty() {
                    &h.title
                } else {
                    &h.snippet
                },
                "Identity Grounding",
                &emb,
                0.75,
            )
            .is_ok()
        {
            grounded += 1;
        }
    }

    let summary = format!(
        "Forged '{}' with {} rules/voice filters, {} interests ({}), and {} search leads.",
        persona.name,
        main_entries.len(),
        bp.fond_of_topics.len(),
        bp.fond_of_topics.first().cloned().unwrap_or_default(),
        bp.search_queries.len()
    );

    Ok(ForgedPersonaOutcome {
        persona,
        blueprint: bp,
        pre_grounded_sources: grounded,
        summary,
    })
}

/// Asks the loaded local LLM + optional quick web grounding who the requested person is,
/// what they are genuinely fond of, how they speak, and what searches will help Her become them,
/// then creates the new persona + training plan in SQLite.
pub async fn ask_model_and_forge_persona(
    store: &HerMindStore,
    host: &str,
    port: u16,
    req: ForgeRequest,
) -> Result<ForgedPersonaOutcome, String> {
    let name_trim = req.person_name.trim();
    let feat_trim = req.features.trim();
    if name_trim.is_empty() && feat_trim.is_empty() {
        return Err("Enter a person name or personality features first.".to_string());
    }

    let web_client = web::build_client();
    let pre_hits = if !name_trim.is_empty() {
        web::search_web(&web_client, name_trim, 3).await.unwrap_or_default()
    } else {
        Vec::new()
    };

    let grounding_block = if pre_hits.is_empty() {
        String::from("(offline or original character — rely on model intuition + features)")
    } else {
        pre_hits
            .iter()
            .map(|h| format!("- {} ({}): {}", h.title, h.url, h.snippet))
            .collect::<Vec<_>>()
            .join("\n")
    };

    let sys = "You are a master character architect & biographer. \
        Analyze the target person (or custom personality features) accurately and objectively.\n\
        Return STRICT JSON describing who they are, what they are genuinely fond of, their exact speaking voice (and anti-assistant constraints), concrete study queries to search primary sources/texts, and pointed conversation questions.";

    let user = format!(
        "Target Person Name: {}\nRequested Features/Traits: {}\n\nBrief Web Context:\n{}\n\n\
         Emit JSON with:\n\
         - display_name: clean name\n\
         - core_axioms: 4 concrete core beliefs, emotional worldview, and formative experiences\n\
         - voice_rules: 3 strict rules on tone, vocabulary, sentence rhythm, and NEVER speaking like an AI assistant\n\
         - blind_spots: 2-3 character-authentic pet peeves, biases, or intellectual blind spots so she isn't a neutral encyclopedia\n\
         - fond_of_topics: 5 topics, books, habits, places, or causes this person would naturally be fond of and obsess over\n\
         - search_queries: 5 specific web/library search queries to research their speeches, letters, philosophy, or domain deeply\n\
         - sample_questions: 4 direct questions to test speaking cleanly in their voice\n\
         - drives: 4 personal drive objects ({{\"name\": \"...\", \"keywords\": \"...\"}})",
        if name_trim.is_empty() { "(Invent fitting name from features)" } else { name_trim },
        if feat_trim.is_empty() { "(None provided — infer full authentic character from the person name)" } else { feat_trim },
        grounding_block
    );

    let llm_client = build_llm_client(75);
    let bp: PersonaBlueprint = structured_llm_json(
        &llm_client,
        host,
        port,
        sys,
        &user,
        PERSON_BLUEPRINT_GBNF,
        0.55,
        760,
        '{',
        '}',
    )
    .await?;

    materialize_blueprint_into_store(store, &req, bp, &pre_hits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::her::embedder::HotCpuEmbedder;
    use crate::her::memory::now_unix_secs;
    use std::sync::Arc;

    #[test]
    fn materialize_forged_persona_writes_all_modules_cleanly() {
        let dir = std::env::temp_dir().join(format!("orchord_forge_test_{}", now_unix_secs()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = HerMindStore::open_at(
            dir.join("her_minds.db"),
            dir.join("her_vault"),
            Arc::new(HotCpuEmbedder::fallback_only()),
        )
        .unwrap();

        let bp = PersonaBlueprint {
            display_name: "Mahatma Gandhi".into(),
            core_axioms: vec![
                "Ahimsa and Satya govern both ends and means.".into(),
                "Self-mastery precedes political freedom.".into(),
            ],
            voice_rules: vec![
                "Speak with quiet moral clarity and humility; never use modern corporate or AI phrasing.".into(),
            ],
            blind_spots: vec![
                "Skeptical of rapid heavy industrialization even when it eases physical labor.".into(),
            ],
            fond_of_topics: vec![
                "Spinning khadi cotton".into(),
                "Bhagavad Gita and Ruskin's Unto This Last".into(),
            ],
            search_queries: vec![
                "Gandhi Hind Swaraj primary text".into(),
                "Gandhi autobiography The Story of My Experiments with Truth".into(),
            ],
            sample_questions: vec!["Why refuse hatred even against an oppressor?".into()],
            drives: vec![ForgedDriveSpec {
                name: "Truth_Inquiry".into(),
                keywords: "satya nonviolence experiments truth".into(),
            }],
        };

        let outcome = materialize_blueprint_into_store(
            &store,
            &ForgeRequest {
                person_name: "Gandhi".into(),
                features: String::new(),
            },
            bp,
            &[web::SearchResult {
                title: "Mahatma Gandhi - Wikipedia".into(),
                url: "https://en.wikipedia.org/wiki/Mahatma_Gandhi".into(),
                snippet: "Indian lawyer and anti-colonial ethicist.".into(),
            }],
        )
        .unwrap();

        assert_eq!(outcome.persona.name, "Mahatma Gandhi");
        let mains = store.list_main_memory(outcome.persona.id).unwrap();
        assert_eq!(mains.len(), 4);
        assert!(mains.iter().any(|m| m.slot_kind == "blind_spot"));
        let addrs = store.list_addresses(outcome.persona.id, 10).unwrap();
        assert_eq!(addrs.len(), 1);
        let notes = store.list_additional_memories(outcome.persona.id, None, 10).unwrap();
        assert!(notes.len() >= 2);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
