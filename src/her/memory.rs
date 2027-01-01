//! Strict 4-Module SQLite Mind (`<app_data_dir>/her_minds.db`, WAL, `foreign_keys = ON`)
//! + `.md` Vault (`<app_data_dir>/her_vault/<persona_id>/`)
//! + Portable `.charnet` Export / Import Bundles + Atomic Turn Rollback.

use crate::her::drives::{starter_preset_seed, DriveGauge, HerMindState, StarterPreset};
use crate::her::embedder::{CpuEmbedder, RandomProjector, PROJ_DIM};
use crate::her::nn::{cosine_similarity, l2_normalize};
use crate::her::policy::InstinctPolicy;
use crate::her::reward_net::{RewardNetwork, STATE_DIM};
use crate::her::rnd::RndCuriosity;
use crate::storage::{app_data_dir, atomic_write_bytes};
use rusqlite::{params, Connection, OptionalExtension, Result as SqlResult};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

pub fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharNetWeights {
    pub reward_net: RewardNetwork,
    pub policy: InstinctPolicy,
    pub rnd: RndCuriosity,
    pub boredom_ratio: f32,
    pub tick_interval_secs: u64,
    pub last_contact_unix: i64,
}

impl CharNetWeights {
    pub fn new(seed: u64) -> Self {
        Self {
            reward_net: RewardNetwork::new(seed),
            policy: InstinctPolicy::new(seed.wrapping_add(13)),
            rnd: RndCuriosity::new(seed.wrapping_add(29)),
            boredom_ratio: 0.25,
            tick_interval_secs: 60,
            last_contact_unix: 0,
        }
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("CharNet serialize error: {e}"))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("CharNet deserialize error: {e}"))
    }
}

/// Portable `.charnet` export/import bundle decoupling Her's soul from any GGUF file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharNetBundle {
    pub format_version: u32,
    pub name: String,
    pub gauges: Vec<DriveGauge>,
    pub main_memories: Vec<(String, String)>, // (slot_kind, content)
    pub charnet: CharNetWeights,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonaRow {
    pub id: i64,
    pub name: String,
    pub gauges: Vec<DriveGauge>,
    pub charnet: CharNetWeights,
    pub active_flag: bool,
    pub created_at: i64,
    pub updated_at: i64,
    pub last_model_name: Option<String>,
    pub last_exit_tone: Option<String>,
    pub last_user_interaction_at: i64,
    pub desk_file_hash: Option<String>,
    pub familiarity_score: f32,
    pub shelf_path: Option<String>,
    pub shelf_snapshot_json: Option<String>,
    pub mind_state: HerMindState,
    pub lora_path: Option<String>,
    pub lora_scale: f32,
    pub cvec_path: Option<String>,
    pub cvec_scale: f32,
    pub anchor_year: Option<i32>,
    pub is_fictional: bool,
    pub stylometry_json: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UtteranceRow {
    pub id: i64,
    pub persona_id: i64,
    pub quote: String,
    pub context_trigger: String,
    pub source_label: String,
    pub source_year: Option<i32>,
    pub embedding: Vec<f32>,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EpistemicFact {
    #[serde(default)]
    pub tags: Vec<String>,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EpistemicRumour {
    #[serde(default)]
    pub tags: Vec<String>,
    pub myth: String,
    pub reaction: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct VoiceAnchor {
    pub user: String,
    pub assistant: String,
}

fn deserialize_string_or_vec<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(String),
        Many(Vec<String>),
    }
    match Option::<OneOrMany>::deserialize(deserializer)? {
        None => Ok(Vec::new()),
        Some(OneOrMany::One(s)) => {
            if s.trim().is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![s])
            }
        }
        Some(OneOrMany::Many(v)) => Ok(v),
    }
}

/// 3-tier epistemic persona pack JSON schema matching headless lab output.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EpistemicPersonaPack {
    pub name: String,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    pub canon_lock: Vec<String>,
    #[serde(default)]
    pub system_spine: Vec<String>,
    #[serde(default)]
    pub facts: Vec<EpistemicFact>,
    #[serde(default)]
    pub anecdotes: Vec<EpistemicFact>,
    #[serde(default)]
    pub rumours: Vec<EpistemicRumour>,
    #[serde(default)]
    pub voice_anchors: Vec<VoiceAnchor>,
}

pub fn familiarity_tier_label(score: f32) -> &'static str {
    if score >= 0.70 {
        "Close"
    } else if score >= 0.40 {
        "Familiar"
    } else if score >= 0.15 {
        "Acquainted"
    } else {
        "New"
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpinionRow {
    pub id: i64,
    pub persona_id: i64,
    pub topic: String,
    pub stance: String,
    pub conviction: f32,
    pub source_uri: String,
    pub reasoning: String,
    pub embedding: Vec<f32>,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RankingRow {
    pub id: i64,
    pub persona_id: i64,
    pub state_vec: Vec<f32>,
    pub winner_text: String,
    pub winner_emb: Vec<f32>, // 384-dim embedding stored; projected on demand for Bradley-Terry
    pub losers: Vec<String>,
    pub source: String, // "human" | "teacher"
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MainMemoryRow {
    pub id: i64,
    pub persona_id: i64,
    pub slot_kind: String, // "axiom" | "worldview" | "scar" | "stance"
    pub content: String,
    pub embedding: Vec<f32>,
    pub locked: bool,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdditionalMemoryRow {
    pub id: i64,
    pub persona_id: i64,
    pub kind: String, // "note" | "open_thread" | "artifact" | "chat" | "callback" | "unsent_draft" | "scar_residue" | "subtask_exemplar"
    pub title: String,
    pub content: String,
    pub vault_path: String,
    pub embedding: Vec<f32>,
    pub salience: f32,
    pub mentions: i64,
    pub created_at: i64,
    pub last_used_at: i64,
    pub cooldown_until: i64,
    pub expires_at: Option<i64>,
    pub private: bool,
    pub user_knows: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddressMemoryRow {
    pub id: i64,
    pub persona_id: i64,
    pub uri: String,
    pub title: String,
    pub impression: String,
    pub drive_tag: String,
    pub embedding: Vec<f32>,
    pub dopamine_delta: f32,
    pub visit_count: i64,
    pub last_visited_at: i64,
    pub user_knows: bool,
    pub coverage: String, // "excerpt" | "summary" | "full"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HypothesisRow {
    pub id: i64,
    pub persona_id: i64,
    pub claim: String,
    pub drive_name: String,
    pub confidence: f32,
    pub status: String, // "active" | "confirmed" | "refuted" | "abandoned"
    pub supporting_refs: Vec<String>,
    pub falsifying_refs: Vec<String>,
    pub last_tested_at: i64,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserBeliefRow {
    pub id: i64,
    pub persona_id: i64,
    pub belief_key: String,
    pub belief_value: String,
    pub confidence: f32,
    pub kind: String, // "goal" | "skepticism" | "interest" | "blind_spot" | "habit"
    pub valid_from: i64,
    pub valid_until: Option<i64>,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProceduralSkillRow {
    pub id: i64,
    pub persona_id: i64,
    pub name: String,
    pub description: String,
    pub trigger_keywords: String,
    pub script_path: String,
    pub code_hash: String,
    pub version: i64,
    pub status: String, // "active" | "disabled" | "rolled_back"
    pub success_count: i64,
    pub fail_count: i64,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemorySkillRow {
    pub id: i64,
    pub persona_id: i64,
    pub skill_name: String,
    pub version: i64,
    pub prompt_template: String,
    pub active: bool,
    pub avg_reward: f32,
    pub uses: i64,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailureCaseRow {
    pub id: i64,
    pub persona_id: i64,
    pub turn_context: String,
    pub bad_reply: String,
    pub feedback_kind: String, // "off" | "meh" | "bluff" | "drift"
    pub resolved: bool,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeedSubscriptionRow {
    pub id: i64,
    pub persona_id: i64,
    pub feed_url: String,
    pub feed_kind: String, // "rss" | "arxiv" | "reddit"
    pub topic_tag: String,
    pub novelty_ema: f32,
    pub low_novelty_streak: i64,
    pub active: bool,
    pub last_polled_at: i64,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HerLogRow {
    pub id: i64,
    pub persona_id: i64,
    pub category: String, // "Verify" | "Synth" | "Rollback" | "Cross-Exam" | "Feed" | "Shelf" | "Scraper" | "Memory" | "Filter" | "Drive" | "Error"
    pub summary: String,
    pub details_json: String,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnRollbackPayload {
    pub created_additional_ids: Vec<i64>,
    pub created_address_ids: Vec<i64>,
    pub created_vault_paths: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct ConsolidateReport {
    pub merged_addresses: usize,
    pub pruned_orphans: usize,
    pub expired_drafts: usize,
    pub scars_compressed: usize,
    pub decayed_beliefs: usize,
}

fn ensure_column(conn: &Connection, table: &str, column: &str, alter_sql: &str) -> Result<(), String> {
    let mut stmt = conn
        .prepare(&format!("PRAGMA table_info({table})"))
        .map_err(|e| format!("PRAGMA table_info({table}) error: {e}"))?;
    let cols = stmt
        .query_map([], |r| r.get::<_, String>(1))
        .map_err(|e| format!("PRAGMA query error: {e}"))?;
    let mut exists = false;
    for c in cols {
        if c.map_err(|e| e.to_string())?.eq_ignore_ascii_case(column) {
            exists = true;
            break;
        }
    }
    if !exists {
        conn.execute_batch(alter_sql)
            .map_err(|e| format!("Migration ({table}.{column}) error: {e}"))?;
    }
    Ok(())
}

pub fn encode_f32s(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn decode_f32s(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for c in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    out
}

#[derive(Clone)]
pub struct HerMindStore {
    db_path: PathBuf,
    vault_root: PathBuf,
    embedder: Arc<dyn CpuEmbedder>,
    projector: Arc<RandomProjector>,
}

impl HerMindStore {
    pub fn open_default(embedder: Arc<dyn CpuEmbedder>) -> Result<Self, String> {
        let base = app_data_dir();
        Self::open_at(base.join("her_minds.db"), base.join("her_vault"), embedder)
    }

    pub fn open_at(
        db_path: PathBuf,
        vault_root: PathBuf,
        embedder: Arc<dyn CpuEmbedder>,
    ) -> Result<Self, String> {
        if let Some(p) = db_path.parent() {
            std::fs::create_dir_all(p).map_err(|e| format!("her_minds dir error: {e}"))?;
        }
        std::fs::create_dir_all(&vault_root).map_err(|e| format!("her_vault dir error: {e}"))?;

        let store = Self {
            db_path,
            vault_root,
            embedder,
            projector: Arc::new(RandomProjector::default()),
        };

        let conn = store.connect().map_err(|e| format!("Her SQLite open error: {e}"))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;

             CREATE TABLE IF NOT EXISTS personas (
                 id           INTEGER PRIMARY KEY AUTOINCREMENT,
                 name         TEXT NOT NULL,
                 gauges_json  TEXT NOT NULL,
                 charnet_blob BLOB NOT NULL,
                 active_flag  INTEGER NOT NULL DEFAULT 0,
                 created_at   INTEGER NOT NULL,
                 updated_at   INTEGER NOT NULL
             );

             CREATE TABLE IF NOT EXISTS rankings (
                 id          INTEGER PRIMARY KEY AUTOINCREMENT,
                 persona_id  INTEGER NOT NULL REFERENCES personas(id) ON DELETE CASCADE,
                 state_vec   BLOB NOT NULL,
                 winner_text TEXT NOT NULL,
                 winner_emb  BLOB NOT NULL,
                 losers_json TEXT NOT NULL,
                 source      TEXT NOT NULL,
                 created_at  INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_rankings_persona ON rankings(persona_id, created_at DESC);

             CREATE TABLE IF NOT EXISTS main_memory (
                 id         INTEGER PRIMARY KEY AUTOINCREMENT,
                 persona_id INTEGER NOT NULL REFERENCES personas(id) ON DELETE CASCADE,
                 slot_kind  TEXT NOT NULL,
                 content    TEXT NOT NULL,
                 embedding  BLOB NOT NULL,
                 locked     INTEGER NOT NULL DEFAULT 1,
                 updated_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_main_mem_persona ON main_memory(persona_id, id ASC);

             CREATE TABLE IF NOT EXISTS additional_memory (
                 id           INTEGER PRIMARY KEY AUTOINCREMENT,
                 persona_id   INTEGER NOT NULL REFERENCES personas(id) ON DELETE CASCADE,
                 kind         TEXT NOT NULL,
                 title        TEXT NOT NULL,
                 content      TEXT NOT NULL,
                 vault_path   TEXT NOT NULL,
                 embedding    BLOB NOT NULL,
                 salience     REAL NOT NULL DEFAULT 0.5,
                 mentions     INTEGER NOT NULL DEFAULT 1,
                 created_at   INTEGER NOT NULL,
                 last_used_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_add_mem_persona ON additional_memory(persona_id, last_used_at DESC);

             CREATE TABLE IF NOT EXISTS addresses_memory (
                 id              INTEGER PRIMARY KEY AUTOINCREMENT,
                 persona_id      INTEGER NOT NULL REFERENCES personas(id) ON DELETE CASCADE,
                 uri             TEXT NOT NULL,
                 title           TEXT NOT NULL,
                 impression      TEXT NOT NULL,
                 drive_tag       TEXT NOT NULL,
                 embedding       BLOB NOT NULL,
                 dopamine_delta  REAL NOT NULL DEFAULT 0.0,
                 visit_count     INTEGER NOT NULL DEFAULT 1,
                 last_visited_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_addr_mem_persona ON addresses_memory(persona_id, last_visited_at DESC);

             CREATE TABLE IF NOT EXISTS turn_ledger (
                 id            INTEGER PRIMARY KEY AUTOINCREMENT,
                 persona_id    INTEGER NOT NULL REFERENCES personas(id) ON DELETE CASCADE,
                 rollback_json TEXT NOT NULL,
                 created_at    INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_turn_ledger_persona ON turn_ledger(persona_id, id DESC);

             CREATE TABLE IF NOT EXISTS opinions (
                 id         INTEGER PRIMARY KEY AUTOINCREMENT,
                 persona_id INTEGER NOT NULL REFERENCES personas(id) ON DELETE CASCADE,
                 topic      TEXT NOT NULL,
                 stance     TEXT NOT NULL,
                 conviction REAL NOT NULL DEFAULT 0.5,
                 source_uri TEXT NOT NULL DEFAULT '',
                 reasoning  TEXT NOT NULL DEFAULT '',
                 embedding  BLOB NOT NULL DEFAULT X'',
                 updated_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_opinions_persona ON opinions(persona_id, updated_at DESC);

             CREATE TABLE IF NOT EXISTS her_meta (
                 k TEXT PRIMARY KEY,
                 v TEXT NOT NULL
             );

             CREATE TABLE IF NOT EXISTS hypotheses (
                 id                   INTEGER PRIMARY KEY AUTOINCREMENT,
                 persona_id           INTEGER NOT NULL REFERENCES personas(id) ON DELETE CASCADE,
                 claim                TEXT NOT NULL,
                 drive_name           TEXT NOT NULL DEFAULT '',
                 confidence           REAL NOT NULL DEFAULT 0.50,
                 status               TEXT NOT NULL DEFAULT 'active',
                 supporting_refs_json TEXT NOT NULL DEFAULT '[]',
                 falsifying_refs_json TEXT NOT NULL DEFAULT '[]',
                 last_tested_at       INTEGER NOT NULL DEFAULT 0,
                 created_at           INTEGER NOT NULL,
                 updated_at           INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_hypotheses_persona ON hypotheses(persona_id, status, last_tested_at ASC);

             CREATE TABLE IF NOT EXISTS user_mental_model (
                 id           INTEGER PRIMARY KEY AUTOINCREMENT,
                 persona_id   INTEGER NOT NULL REFERENCES personas(id) ON DELETE CASCADE,
                 belief_key   TEXT NOT NULL,
                 belief_value TEXT NOT NULL,
                 confidence   REAL NOT NULL DEFAULT 0.50,
                 kind         TEXT NOT NULL DEFAULT 'interest',
                 valid_from   INTEGER NOT NULL,
                 valid_until  INTEGER,
                 updated_at   INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_tom_persona ON user_mental_model(persona_id, valid_until, updated_at DESC);

             CREATE TABLE IF NOT EXISTS procedural_skills (
                 id               INTEGER PRIMARY KEY AUTOINCREMENT,
                 persona_id       INTEGER NOT NULL REFERENCES personas(id) ON DELETE CASCADE,
                 name             TEXT NOT NULL,
                 description      TEXT NOT NULL DEFAULT '',
                 trigger_keywords TEXT NOT NULL DEFAULT '',
                 script_path      TEXT NOT NULL,
                 code_hash        TEXT NOT NULL,
                 version          INTEGER NOT NULL DEFAULT 1,
                 status           TEXT NOT NULL DEFAULT 'active',
                 success_count    INTEGER NOT NULL DEFAULT 0,
                 fail_count       INTEGER NOT NULL DEFAULT 0,
                 created_at       INTEGER NOT NULL,
                 updated_at       INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_proc_skills_persona ON procedural_skills(persona_id, status);

             CREATE TABLE IF NOT EXISTS memory_skills (
                 id              INTEGER PRIMARY KEY AUTOINCREMENT,
                 persona_id      INTEGER NOT NULL REFERENCES personas(id) ON DELETE CASCADE,
                 skill_name      TEXT NOT NULL,
                 version         INTEGER NOT NULL DEFAULT 1,
                 prompt_template TEXT NOT NULL,
                 active          INTEGER NOT NULL DEFAULT 1,
                 avg_reward      REAL NOT NULL DEFAULT 0.0,
                 uses            INTEGER NOT NULL DEFAULT 0,
                 created_at      INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_mem_skills_persona ON memory_skills(persona_id, active, skill_name);

             CREATE TABLE IF NOT EXISTS failure_cases (
                 id            INTEGER PRIMARY KEY AUTOINCREMENT,
                 persona_id    INTEGER NOT NULL REFERENCES personas(id) ON DELETE CASCADE,
                 turn_context  TEXT NOT NULL,
                 bad_reply     TEXT NOT NULL,
                 feedback_kind TEXT NOT NULL,
                 resolved      INTEGER NOT NULL DEFAULT 0,
                 created_at    INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_failures_persona ON failure_cases(persona_id, resolved, id DESC);

             CREATE TABLE IF NOT EXISTS feed_subscriptions (
                 id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                 persona_id         INTEGER NOT NULL REFERENCES personas(id) ON DELETE CASCADE,
                 feed_url           TEXT NOT NULL,
                 feed_kind          TEXT NOT NULL DEFAULT 'rss',
                 topic_tag          TEXT NOT NULL DEFAULT '',
                 novelty_ema        REAL NOT NULL DEFAULT 0.60,
                 low_novelty_streak INTEGER NOT NULL DEFAULT 0,
                 active             INTEGER NOT NULL DEFAULT 1,
                 last_polled_at     INTEGER NOT NULL DEFAULT 0,
                 created_at         INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_feeds_persona ON feed_subscriptions(persona_id, active, last_polled_at ASC);

             CREATE TABLE IF NOT EXISTS her_logs (
                 id           INTEGER PRIMARY KEY AUTOINCREMENT,
                 persona_id   INTEGER NOT NULL REFERENCES personas(id) ON DELETE CASCADE,
                 category     TEXT NOT NULL,
                 summary      TEXT NOT NULL,
                 details_json TEXT NOT NULL DEFAULT '{}',
                 created_at   INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_her_logs_persona ON her_logs(persona_id, id DESC);",
        )
        .map_err(|e| format!("Her schema error: {e}"))?;

        // Backwards-compatible additive migrations for existing her_minds.db files
        ensure_column(
            &conn,
            "personas",
            "last_model_name",
            "ALTER TABLE personas ADD COLUMN last_model_name TEXT;",
        )?;
        ensure_column(
            &conn,
            "personas",
            "last_exit_tone",
            "ALTER TABLE personas ADD COLUMN last_exit_tone TEXT;",
        )?;
        ensure_column(
            &conn,
            "personas",
            "last_user_interaction_at",
            "ALTER TABLE personas ADD COLUMN last_user_interaction_at INTEGER NOT NULL DEFAULT 0;",
        )?;
        ensure_column(
            &conn,
            "personas",
            "desk_file_hash",
            "ALTER TABLE personas ADD COLUMN desk_file_hash TEXT;",
        )?;
        ensure_column(
            &conn,
            "personas",
            "familiarity_score",
            "ALTER TABLE personas ADD COLUMN familiarity_score REAL NOT NULL DEFAULT 0.0;",
        )?;

        ensure_column(
            &conn,
            "additional_memory",
            "cooldown_until",
            "ALTER TABLE additional_memory ADD COLUMN cooldown_until INTEGER NOT NULL DEFAULT 0;",
        )?;
        ensure_column(
            &conn,
            "additional_memory",
            "expires_at",
            "ALTER TABLE additional_memory ADD COLUMN expires_at INTEGER;",
        )?;
        ensure_column(
            &conn,
            "additional_memory",
            "private",
            "ALTER TABLE additional_memory ADD COLUMN private INTEGER NOT NULL DEFAULT 0;",
        )?;

        ensure_column(
            &conn,
            "opinions",
            "embedding",
            "ALTER TABLE opinions ADD COLUMN embedding BLOB NOT NULL DEFAULT X'';",
        )?;

        ensure_column(
            &conn,
            "personas",
            "shelf_path",
            "ALTER TABLE personas ADD COLUMN shelf_path TEXT;",
        )?;
        ensure_column(
            &conn,
            "personas",
            "shelf_snapshot_json",
            "ALTER TABLE personas ADD COLUMN shelf_snapshot_json TEXT;",
        )?;
        ensure_column(
            &conn,
            "additional_memory",
            "user_knows",
            "ALTER TABLE additional_memory ADD COLUMN user_knows INTEGER NOT NULL DEFAULT 1;",
        )?;
        ensure_column(
            &conn,
            "addresses_memory",
            "user_knows",
            "ALTER TABLE addresses_memory ADD COLUMN user_knows INTEGER NOT NULL DEFAULT 1;",
        )?;
        ensure_column(
            &conn,
            "addresses_memory",
            "coverage",
            "ALTER TABLE addresses_memory ADD COLUMN coverage TEXT NOT NULL DEFAULT 'excerpt';",
        )?;
        ensure_column(
            &conn,
            "feed_subscriptions",
            "low_novelty_streak",
            "ALTER TABLE feed_subscriptions ADD COLUMN low_novelty_streak INTEGER NOT NULL DEFAULT 0;",
        )?;
        ensure_column(
            &conn,
            "personas",
            "mind_state_json",
            "ALTER TABLE personas ADD COLUMN mind_state_json TEXT;",
        )?;
        ensure_column(
            &conn,
            "personas",
            "lora_path",
            "ALTER TABLE personas ADD COLUMN lora_path TEXT;",
        )?;
        ensure_column(
            &conn,
            "personas",
            "lora_scale",
            "ALTER TABLE personas ADD COLUMN lora_scale REAL NOT NULL DEFAULT 1.0;",
        )?;
        ensure_column(
            &conn,
            "personas",
            "cvec_path",
            "ALTER TABLE personas ADD COLUMN cvec_path TEXT;",
        )?;
        ensure_column(
            &conn,
            "personas",
            "cvec_scale",
            "ALTER TABLE personas ADD COLUMN cvec_scale REAL NOT NULL DEFAULT 0.0;",
        )?;
        ensure_column(
            &conn,
            "personas",
            "anchor_year",
            "ALTER TABLE personas ADD COLUMN anchor_year INTEGER;",
        )?;
        ensure_column(
            &conn,
            "personas",
            "is_fictional",
            "ALTER TABLE personas ADD COLUMN is_fictional INTEGER NOT NULL DEFAULT 0;",
        )?;
        ensure_column(
            &conn,
            "personas",
            "stylometry_json",
            "ALTER TABLE personas ADD COLUMN stylometry_json TEXT;",
        )?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS utterances (
                 id              INTEGER PRIMARY KEY AUTOINCREMENT,
                 persona_id      INTEGER NOT NULL,
                 quote           TEXT NOT NULL,
                 context_trigger TEXT NOT NULL DEFAULT 'general',
                 source_label    TEXT NOT NULL DEFAULT '',
                 source_year     INTEGER,
                 embedding       BLOB NOT NULL,
                 created_at      INTEGER NOT NULL,
                 FOREIGN KEY(persona_id) REFERENCES personas(id) ON DELETE CASCADE
             );
             CREATE INDEX IF NOT EXISTS idx_utterances_persona ON utterances(persona_id);",
        )
        .map_err(|e| format!("Migration (utterances) error: {e}"))?;

        Ok(store)
    }

    fn connect(&self) -> SqlResult<Connection> {
        let conn = Connection::open(&self.db_path)?;
        conn.busy_timeout(std::time::Duration::from_millis(5000))?;
        conn.execute_batch("PRAGMA foreign_keys = ON; PRAGMA synchronous = NORMAL;")?;
        Ok(conn)
    }

    pub fn embedder_label(&self) -> &str {
        self.embedder.label()
    }

    pub fn embedder_last_error(&self) -> Option<String> {
        self.embedder.last_error()
    }

    pub fn retry_semantic_embedder(&self) {
        self.embedder.retry_semantic();
    }

    pub fn persona_vault_dir(&self, persona_id: i64) -> PathBuf {
        self.vault_root.join(persona_id.to_string())
    }

    pub fn vault_root_dir(&self) -> &std::path::Path {
        &self.vault_root
    }

    pub fn embed(&self, text: &str) -> Vec<f32> {
        self.embedder.embed(text)
    }

    pub fn project(&self, emb_384: &[f32]) -> Vec<f32> {
        self.projector.project(emb_384)
    }

    pub fn embed_and_project(&self, text: &str) -> (Vec<f32>, Vec<f32>) {
        let e = self.embed(text);
        let p = self.project(&e);
        (e, p)
    }

    pub fn get_meta(&self, key: &str) -> Result<Option<String>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.query_row(
            "SELECT v FROM her_meta WHERE k = ?1",
            params![key],
            |r| r.get::<_, String>(0),
        )
        .optional()
        .map_err(|e| e.to_string())
    }

    pub fn set_meta(&self, key: &str, value: &str) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "INSERT INTO her_meta (k, v) VALUES (?1, ?2)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![key, value],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    // ------------------------------------------------------------------
    // MODULE 1 — Personas & Training Rankings
    // ------------------------------------------------------------------

    pub fn list_personas(&self) -> Result<Vec<PersonaRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, name, gauges_json, charnet_blob, active_flag, created_at, updated_at,
                        last_model_name, last_exit_tone, last_user_interaction_at, desk_file_hash, familiarity_score,
                        shelf_path, shelf_snapshot_json,
                        mind_state_json, lora_path, lora_scale, cvec_path, cvec_scale,
                        anchor_year, is_fictional, stylometry_json
                 FROM personas ORDER BY active_flag DESC, updated_at DESC, id DESC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], Self::map_persona)
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    pub fn get_persona(&self, persona_id: i64) -> Result<Option<PersonaRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.query_row(
            "SELECT id, name, gauges_json, charnet_blob, active_flag, created_at, updated_at,
                    last_model_name, last_exit_tone, last_user_interaction_at, desk_file_hash, familiarity_score,
                    shelf_path, shelf_snapshot_json,
                    mind_state_json, lora_path, lora_scale, cvec_path, cvec_scale,
                    anchor_year, is_fictional, stylometry_json
             FROM personas WHERE id = ?1",
            params![persona_id],
            Self::map_persona,
        )
        .optional()
        .map_err(|e| e.to_string())
    }

    fn map_persona(row: &rusqlite::Row<'_>) -> SqlResult<PersonaRow> {
        let g_json: String = row.get(2)?;
        let blob: Vec<u8> = row.get(3)?;
        let pid: i64 = row.get(0)?;
        let gauges: Vec<DriveGauge> = serde_json::from_str(&g_json).unwrap_or_default();
        let charnet =
            CharNetWeights::from_bytes(&blob).unwrap_or_else(|_| CharNetWeights::new(pid.max(1) as u64));
        let mind_state: HerMindState = row
            .get::<_, Option<String>>(14)?
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        Ok(PersonaRow {
            id: pid,
            name: row.get(1)?,
            gauges,
            charnet,
            active_flag: row.get::<_, i64>(4)? != 0,
            created_at: row.get(5)?,
            updated_at: row.get(6)?,
            last_model_name: row.get(7)?,
            last_exit_tone: row.get(8)?,
            last_user_interaction_at: row.get::<_, Option<i64>>(9)?.unwrap_or(0),
            desk_file_hash: row.get(10)?,
            familiarity_score: row.get::<_, Option<f32>>(11)?.unwrap_or(0.0).clamp(0.0, 1.0),
            shelf_path: row.get(12)?,
            shelf_snapshot_json: row.get(13)?,
            mind_state,
            lora_path: row.get(15)?,
            lora_scale: row.get::<_, Option<f32>>(16)?.unwrap_or(1.0),
            cvec_path: row.get(17)?,
            cvec_scale: row.get::<_, Option<f32>>(18)?.unwrap_or(0.0),
            anchor_year: row.get(19)?,
            is_fictional: row.get::<_, Option<i64>>(20)?.unwrap_or(0) != 0,
            stylometry_json: row.get(21)?,
        })
    }

    pub fn find_persona_id_by_name(&self, name: &str) -> Result<Option<i64>, String> {
        let norm = name.trim().to_ascii_lowercase();
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.query_row(
            "SELECT id FROM personas WHERE LOWER(TRIM(name)) = ?1 ORDER BY id ASC LIMIT 1",
            params![norm],
            |r| r.get::<_, i64>(0),
        )
        .optional()
        .map_err(|e| e.to_string())
    }

    pub fn save_mind_state(&self, persona_id: i64, state: &HerMindState) -> Result<(), String> {
        let json = serde_json::to_string(state).map_err(|e| e.to_string())?;
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "UPDATE personas SET mind_state_json = ?1, updated_at = ?2 WHERE id = ?3",
            params![json, now_unix_secs(), persona_id],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    #[allow(dead_code)]
    pub fn set_persona_steering(
        &self,
        persona_id: i64,
        lora_path: Option<&str>,
        lora_scale: f32,
        cvec_path: Option<&str>,
        cvec_scale: f32,
    ) -> Result<(), String> {
        let lp = lora_path.map(str::trim).filter(|s| !s.is_empty());
        let cp = cvec_path.map(str::trim).filter(|s| !s.is_empty());
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "UPDATE personas
             SET lora_path = ?1, lora_scale = ?2, cvec_path = ?3, cvec_scale = ?4, updated_at = ?5
             WHERE id = ?6",
            params![lp, lora_scale, cp, cvec_scale, now_unix_secs(), persona_id],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn set_persona_era_and_mode(
        &self,
        persona_id: i64,
        anchor_year: Option<i32>,
        is_fictional: bool,
    ) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "UPDATE personas SET anchor_year = ?1, is_fictional = ?2, updated_at = ?3 WHERE id = ?4",
            params![
                anchor_year,
                if is_fictional { 1i64 } else { 0i64 },
                now_unix_secs(),
                persona_id
            ],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn save_persona_stylometry(
        &self,
        persona_id: i64,
        stylometry_json: &str,
    ) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "UPDATE personas SET stylometry_json = ?1, updated_at = ?2 WHERE id = ?3",
            params![stylometry_json, now_unix_secs(), persona_id],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn add_utterance(
        &self,
        persona_id: i64,
        quote: &str,
        context_trigger: &str,
        source_label: &str,
        source_year: Option<i32>,
    ) -> Result<i64, String> {
        let clean = quote.trim();
        if clean.is_empty() {
            return Err("Quote cannot be empty.".to_string());
        }
        let conn = self.connect().map_err(|e| e.to_string())?;
        let existing: Option<i64> = conn
            .query_row(
                "SELECT id FROM utterances WHERE persona_id = ?1 AND LOWER(TRIM(quote)) = LOWER(TRIM(?2)) LIMIT 1",
                params![persona_id, clean],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        if let Some(id) = existing {
            return Ok(id);
        }
        let emb = self.embed(&format!("{context_trigger} {clean}"));
        let now = now_unix_secs();
        conn.execute(
            "INSERT INTO utterances (persona_id, quote, context_trigger, source_label, source_year, embedding, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                persona_id,
                clean,
                context_trigger.trim(),
                source_label.trim(),
                source_year,
                encode_f32s(&emb),
                now
            ],
        )
        .map_err(|e| e.to_string())?;
        Ok(conn.last_insert_rowid())
    }

    pub fn list_utterances(
        &self,
        persona_id: i64,
        limit: usize,
    ) -> Result<Vec<UtteranceRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, persona_id, quote, context_trigger, source_label, source_year, embedding, created_at
                 FROM utterances WHERE persona_id = ?1 ORDER BY id DESC LIMIT ?2",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![persona_id, limit as i64], |r| {
                let blob: Vec<u8> = r.get(6)?;
                Ok(UtteranceRow {
                    id: r.get(0)?,
                    persona_id: r.get(1)?,
                    quote: r.get(2)?,
                    context_trigger: r.get(3)?,
                    source_label: r.get(4)?,
                    source_year: r.get(5)?,
                    embedding: decode_f32s(&blob),
                    created_at: r.get(7)?,
                })
            })
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    pub fn retrieve_top_utterances(
        &self,
        persona_id: i64,
        query_emb: &[f32],
        limit: usize,
    ) -> Result<Vec<(f32, UtteranceRow)>, String> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let all = self.list_utterances(persona_id, 400)?;
        let mut scored: Vec<(f32, UtteranceRow)> = all
            .into_iter()
            .map(|u| {
                let sim = if query_emb.is_empty() || u.embedding.is_empty() {
                    0.0
                } else {
                    cosine_similarity(query_emb, &u.embedding)
                };
                (sim, u)
            })
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(limit);
        Ok(scored)
    }

    pub fn delete_utterance(&self, id: i64) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute("DELETE FROM utterances WHERE id = ?1", params![id])
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Loads strictly this persona's chat history (`kind = 'chat'`) in chronological order.
    pub fn list_chat_history(
        &self,
        persona_id: i64,
        limit: usize,
    ) -> Result<Vec<AdditionalMemoryRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, persona_id, kind, title, content, vault_path, embedding, salience, mentions, created_at, last_used_at,
                        cooldown_until, expires_at, private, user_knows
                 FROM additional_memory
                 WHERE persona_id = ?1 AND kind = 'chat'
                 ORDER BY id DESC
                 LIMIT ?2",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![persona_id, limit as i64], Self::map_additional)
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| e.to_string())?);
        }
        out.reverse();
        Ok(out)
    }

    pub fn create_persona_from_preset(&self, preset: StarterPreset) -> Result<PersonaRow, String> {
        let (name, axioms, gauges) = starter_preset_seed(preset, self.embedder.as_ref());
        let ax_pairs: Vec<(String, String)> = axioms
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        self.create_persona(&name, gauges, &ax_pairs, None)
    }

    pub fn create_persona(
        &self,
        name: &str,
        mut gauges: Vec<DriveGauge>,
        main_entries: &[(String, String)],
        existing_charnet: Option<CharNetWeights>,
    ) -> Result<PersonaRow, String> {
        for g in gauges.iter_mut() {
            if g.attractor_emb.is_empty() && !g.attractor_keywords.trim().is_empty() {
                g.attractor_emb = self.embed(&g.attractor_keywords);
            }
        }
        let now = now_unix_secs();
        let seed = (now as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ name.bytes().fold(0u64, |acc, b| acc.wrapping_mul(131).wrapping_add(b as u64));
        let charnet = existing_charnet.unwrap_or_else(|| CharNetWeights::new(seed.max(1)));
        let blob = charnet.to_bytes()?;
        let g_json = serde_json::to_string(&gauges).map_err(|e| e.to_string())?;

        let mut conn = self.connect().map_err(|e| e.to_string())?;
        let tx = conn.transaction().map_err(|e| e.to_string())?;
        tx.execute("UPDATE personas SET active_flag = 0", [])
            .map_err(|e| e.to_string())?;
        tx.execute(
            "INSERT INTO personas (name, gauges_json, charnet_blob, active_flag, created_at, updated_at)
             VALUES (?1, ?2, ?3, 1, ?4, ?4)",
            params![name.trim(), g_json, blob, now],
        )
        .map_err(|e| e.to_string())?;
        let pid = tx.last_insert_rowid();

        for (kind, content) in main_entries {
            if content.trim().is_empty() {
                continue;
            }
            let emb = self.embed(content.trim());
            tx.execute(
                "INSERT INTO main_memory (persona_id, slot_kind, content, embedding, locked, updated_at)
                 VALUES (?1, ?2, ?3, ?4, 1, ?5)",
                params![pid, kind.trim(), content.trim(), encode_f32s(&emb), now],
            )
            .map_err(|e| e.to_string())?;
        }
        tx.commit().map_err(|e| e.to_string())?;
        let _ = self.ensure_starter_memory_skills(pid);
        self.get_persona(pid)?
            .ok_or_else(|| "Created persona disappeared".to_string())
    }

    pub fn set_active_persona(&self, persona_id: i64) -> Result<(), String> {
        let mut conn = self.connect().map_err(|e| e.to_string())?;
        let tx = conn.transaction().map_err(|e| e.to_string())?;
        tx.execute("UPDATE personas SET active_flag = 0", [])
            .map_err(|e| e.to_string())?;
        tx.execute(
            "UPDATE personas SET active_flag = 1 WHERE id = ?1",
            params![persona_id],
        )
        .map_err(|e| e.to_string())?;
        tx.commit().map_err(|e| e.to_string())
    }

    pub fn save_persona_state(
        &self,
        persona_id: i64,
        name: Option<&str>,
        gauges: &[DriveGauge],
        charnet: &CharNetWeights,
    ) -> Result<(), String> {
        let g_json = serde_json::to_string(gauges).map_err(|e| e.to_string())?;
        let blob = charnet.to_bytes()?;
        let now = now_unix_secs();
        let conn = self.connect().map_err(|e| e.to_string())?;
        if let Some(new_name) = name {
            conn.execute(
                "UPDATE personas SET name = ?1, gauges_json = ?2, charnet_blob = ?3, updated_at = ?4 WHERE id = ?5",
                params![new_name.trim(), g_json, blob, now, persona_id],
            )
            .map_err(|e| e.to_string())?;
        } else {
            conn.execute(
                "UPDATE personas SET gauges_json = ?1, charnet_blob = ?2, updated_at = ?3 WHERE id = ?4",
                params![g_json, blob, now, persona_id],
            )
            .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub fn set_last_model_name(&self, persona_id: i64, model_name: &str) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "UPDATE personas SET last_model_name = ?1 WHERE id = ?2",
            params![model_name.trim(), persona_id],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn record_user_exit_state(
        &self,
        persona_id: i64,
        exit_tone: &str,
        familiarity_delta: f32,
    ) -> Result<(), String> {
        let now = now_unix_secs();
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "UPDATE personas
             SET last_exit_tone = ?1,
                 last_user_interaction_at = ?2,
                 familiarity_score = MIN(1.0, MAX(0.0, familiarity_score + ?3))
             WHERE id = ?4",
            params![exit_tone.trim(), now, familiarity_delta, persona_id],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn set_desk_file_hash(&self, persona_id: i64, hash_hex: Option<&str>) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "UPDATE personas SET desk_file_hash = ?1 WHERE id = ?2",
            params![hash_hex, persona_id],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn delete_persona(&self, persona_id: i64) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute("DELETE FROM personas WHERE id = ?1", params![persona_id])
            .map_err(|e| e.to_string())?;
        let dir = self.vault_root.join(persona_id.to_string());
        if dir.exists() {
            let _ = std::fs::remove_dir_all(dir);
        }
        Ok(())
    }

    /// Removes legacy built-in starter/test personas left over from earlier versions.
    pub fn delete_legacy_preset_personas(&self) -> Result<usize, String> {
        let legacy = [
            "strategist",
            "wanderer",
            "obsessive strategist",
            "midnight wanderer",
            "margaret thatcher",
        ];
        let list = self.list_personas()?;
        let mut removed = 0usize;
        for p in list {
            let low = p.name.trim().to_ascii_lowercase();
            if legacy.contains(&low.as_str()) {
                self.delete_persona(p.id)?;
                removed += 1;
            }
        }
        Ok(removed)
    }

    pub fn record_ranking(
        &self,
        persona_id: i64,
        state_vec: &[f32; STATE_DIM],
        winner_text: &str,
        winner_emb: &[f32],
        losers: &[String],
        source: &str,
    ) -> Result<i64, String> {
        let losers_json = serde_json::to_string(losers).map_err(|e| e.to_string())?;
        let now = now_unix_secs();
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "INSERT INTO rankings (persona_id, state_vec, winner_text, winner_emb, losers_json, source, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                persona_id,
                encode_f32s(state_vec),
                winner_text.trim(),
                encode_f32s(winner_emb),
                losers_json,
                source,
                now
            ],
        )
        .map_err(|e| e.to_string())?;
        Ok(conn.last_insert_rowid())
    }

    pub fn list_rankings(&self, persona_id: i64, limit: usize) -> Result<Vec<RankingRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, persona_id, state_vec, winner_text, winner_emb, losers_json, source, created_at
                 FROM rankings WHERE persona_id = ?1 ORDER BY id DESC LIMIT ?2",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![persona_id, limit as i64], |r| {
                let sv_b: Vec<u8> = r.get(2)?;
                let we_b: Vec<u8> = r.get(4)?;
                let l_json: String = r.get(5)?;
                Ok(RankingRow {
                    id: r.get(0)?,
                    persona_id: r.get(1)?,
                    state_vec: decode_f32s(&sv_b),
                    winner_text: r.get(3)?,
                    winner_emb: decode_f32s(&we_b),
                    losers: serde_json::from_str(&l_json).unwrap_or_default(),
                    source: r.get(6)?,
                    created_at: r.get(7)?,
                })
            })
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    pub fn count_rankings(&self, persona_id: i64) -> usize {
        self.connect()
            .ok()
            .and_then(|c| {
                c.query_row(
                    "SELECT COUNT(*) FROM rankings WHERE persona_id = ?1",
                    params![persona_id],
                    |r| r.get::<_, i64>(0),
                )
                .ok()
            })
            .unwrap_or(0) as usize
    }

    // ------------------------------------------------------------------
    // MODULE 2 — Main Memory (Write-Locked Core; autonomous loop READ-ONLY)
    // ------------------------------------------------------------------

    pub fn list_main_memory(&self, persona_id: i64) -> Result<Vec<MainMemoryRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, persona_id, slot_kind, content, embedding, locked, updated_at
                 FROM main_memory WHERE persona_id = ?1 ORDER BY id ASC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![persona_id], |r| {
                let b: Vec<u8> = r.get(4)?;
                Ok(MainMemoryRow {
                    id: r.get(0)?,
                    persona_id: r.get(1)?,
                    slot_kind: r.get(2)?,
                    content: r.get(3)?,
                    embedding: decode_f32s(&b),
                    locked: r.get::<_, i64>(5)? != 0,
                    updated_at: r.get(6)?,
                })
            })
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    /// Computes normalized 64-dim projected Main Memory spine vector for state conditioning.
    pub fn main_memory_spine_proj(&self, persona_id: i64) -> Result<Vec<f32>, String> {
        let rows = self.list_main_memory(persona_id)?;
        if rows.is_empty() {
            return Ok(vec![0.0; PROJ_DIM]);
        }
        let mut mean_384 = vec![0.0_f32; 384];
        for row in &rows {
            for (dst, &src) in mean_384.iter_mut().zip(row.embedding.iter()) {
                *dst += src;
            }
        }
        let inv = 1.0 / (rows.len() as f32);
        for v in mean_384.iter_mut() {
            *v *= inv;
        }
        l2_normalize(&mut mean_384);
        Ok(self.project(&mean_384))
    }

    /// Explicit user UI edits ONLY. Autonomous loops must never call this.
    pub fn ui_add_main_memory(
        &self,
        persona_id: i64,
        slot_kind: &str,
        content: &str,
    ) -> Result<i64, String> {
        let emb = self.embed(content.trim());
        let now = now_unix_secs();
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "INSERT INTO main_memory (persona_id, slot_kind, content, embedding, locked, updated_at)
             VALUES (?1, ?2, ?3, ?4, 1, ?5)",
            params![persona_id, slot_kind.trim(), content.trim(), encode_f32s(&emb), now],
        )
        .map_err(|e| e.to_string())?;
        Ok(conn.last_insert_rowid())
    }

    pub fn ui_set_main_memory_lock(&self, row_id: i64, locked: bool) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "UPDATE main_memory SET locked = ?1 WHERE id = ?2",
            params![if locked { 1 } else { 0 }, row_id],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn ui_update_main_memory(&self, row_id: i64, slot_kind: &str, content: &str) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        let locked: i64 = conn
            .query_row("SELECT locked FROM main_memory WHERE id = ?1", params![row_id], |r| r.get(0))
            .map_err(|e| e.to_string())?;
        if locked != 0 {
            return Err("Main memory row is write-locked; unlock explicitly in UI before editing.".to_string());
        }
        let emb = self.embed(content.trim());
        let now = now_unix_secs();
        conn.execute(
            "UPDATE main_memory SET slot_kind = ?1, content = ?2, embedding = ?3, updated_at = ?4 WHERE id = ?5",
            params![slot_kind.trim(), content.trim(), encode_f32s(&emb), now, row_id],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn ui_delete_main_memory(&self, row_id: i64) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute("DELETE FROM main_memory WHERE id = ?1", params![row_id])
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    // ------------------------------------------------------------------
    // MODULE 3 — Additional Memories (Notes, Open Threads, Vault Artifacts & Chat)
    // ------------------------------------------------------------------

    pub fn add_additional_memory(
        &self,
        persona_id: i64,
        kind: &str,
        title: &str,
        content: &str,
        write_vault_file: bool,
        salience: f32,
    ) -> Result<AdditionalMemoryRow, String> {
        self.add_additional_memory_ex(
            persona_id,
            kind,
            title,
            content,
            write_vault_file,
            salience,
            0,
            None,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_additional_memory_ex(
        &self,
        persona_id: i64,
        kind: &str,
        title: &str,
        content: &str,
        write_vault_file: bool,
        salience: f32,
        cooldown_until: i64,
        expires_at: Option<i64>,
        private: bool,
    ) -> Result<AdditionalMemoryRow, String> {
        self.add_additional_memory_with_flags(
            persona_id,
            kind,
            title,
            content,
            write_vault_file,
            salience,
            cooldown_until,
            expires_at,
            private,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_additional_memory_with_flags(
        &self,
        persona_id: i64,
        kind: &str,
        title: &str,
        content: &str,
        write_vault_file: bool,
        salience: f32,
        cooldown_until: i64,
        expires_at: Option<i64>,
        private: bool,
        user_knows: bool,
    ) -> Result<AdditionalMemoryRow, String> {
        let now = now_unix_secs();
        let vault_path = if write_vault_file {
            let slug: String = title
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' })
                .take(36)
                .collect();
            let clean = slug.trim_matches('_');
            let fname = if clean.is_empty() {
                format!("{kind}_{now}.md")
            } else {
                format!("{kind}_{now}_{clean}.md")
            };
            let dir = self.vault_root.join(persona_id.to_string());
            std::fs::create_dir_all(&dir).map_err(|e| format!("Vault dir error: {e}"))?;
            let path = dir.join(fname);
            let doc = format!("# {}\n\n{}\n", title.trim(), content.trim());
            atomic_write_bytes(&path, doc.as_bytes(), false)
                .map_err(|e| format!("Vault file write error: {e}"))?;
            path.to_string_lossy().to_string()
        } else {
            String::new()
        };

        let emb = self.embed(&format!("{title}\n{content}"));
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "INSERT INTO additional_memory (persona_id, kind, title, content, vault_path, embedding, salience, mentions, created_at, last_used_at, cooldown_until, expires_at, private, user_knows)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 1, ?8, ?8, ?9, ?10, ?11, ?12)",
            params![
                persona_id,
                kind.trim(),
                title.trim(),
                content.trim(),
                vault_path,
                encode_f32s(&emb),
                salience.clamp(0.0, 2.0),
                now,
                cooldown_until,
                expires_at,
                if private { 1i64 } else { 0i64 },
                if user_knows { 1i64 } else { 0i64 }
            ],
        )
        .map_err(|e| e.to_string())?;
        let id = conn.last_insert_rowid();
        self.get_additional_memory(id)?
            .ok_or_else(|| "Additional memory missing".to_string())
    }

    pub fn get_additional_memory(&self, id: i64) -> Result<Option<AdditionalMemoryRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.query_row(
            "SELECT id, persona_id, kind, title, content, vault_path, embedding, salience, mentions, created_at, last_used_at, cooldown_until, expires_at, private, user_knows
             FROM additional_memory WHERE id = ?1",
            params![id],
            Self::map_additional,
        )
        .optional()
        .map_err(|e| e.to_string())
    }

    pub fn update_additional_memory_content(&self, id: i64, new_content: &str) -> Result<(), String> {
        let trimmed = new_content.trim();
        let now = now_unix_secs();
        let title = self
            .get_additional_memory(id)?
            .map(|r| r.title)
            .unwrap_or_default();
        let emb = self.embed(&format!("{title}\n{trimmed}"));
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "UPDATE additional_memory SET content = ?1, embedding = ?2, last_used_at = ?3 WHERE id = ?4",
            params![trimmed, encode_f32s(&emb), now, id],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn delete_additional_memory(&self, id: i64) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute("DELETE FROM additional_memory WHERE id = ?1", params![id])
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn list_additional_memories(
        &self,
        persona_id: i64,
        kind_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<AdditionalMemoryRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        if let Some(kf) = kind_filter {
            let mut stmt = conn
                .prepare(
                    "SELECT id, persona_id, kind, title, content, vault_path, embedding, salience, mentions, created_at, last_used_at, cooldown_until, expires_at, private, user_knows
                     FROM additional_memory WHERE persona_id = ?1 AND kind = ?2 ORDER BY id DESC LIMIT ?3",
                )
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map(params![persona_id, kf, limit as i64], Self::map_additional)
                .map_err(|e| e.to_string())?;
            for r in rows {
                out.push(r.map_err(|e| e.to_string())?);
            }
        } else {
            let mut stmt = conn
                .prepare(
                    "SELECT id, persona_id, kind, title, content, vault_path, embedding, salience, mentions, created_at, last_used_at, cooldown_until, expires_at, private, user_knows
                     FROM additional_memory WHERE persona_id = ?1 ORDER BY id DESC LIMIT ?2",
                )
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map(params![persona_id, limit as i64], Self::map_additional)
                .map_err(|e| e.to_string())?;
            for r in rows {
                out.push(r.map_err(|e| e.to_string())?);
            }
        }
        Ok(out)
    }

    fn map_additional(r: &rusqlite::Row<'_>) -> SqlResult<AdditionalMemoryRow> {
        let b: Vec<u8> = r.get(6)?;
        Ok(AdditionalMemoryRow {
            id: r.get(0)?,
            persona_id: r.get(1)?,
            kind: r.get(2)?,
            title: r.get(3)?,
            content: r.get(4)?,
            vault_path: r.get(5)?,
            embedding: decode_f32s(&b),
            salience: r.get(7)?,
            mentions: r.get(8)?,
            created_at: r.get(9)?,
            last_used_at: r.get(10)?,
            cooldown_until: r.get::<_, Option<i64>>(11)?.unwrap_or(0),
            expires_at: r.get(12)?,
            private: r.get::<_, Option<i64>>(13)?.unwrap_or(0) != 0,
            user_knows: r.get::<_, Option<i64>>(14)?.unwrap_or(1) != 0,
        })
    }

    pub fn mark_additional_user_knows(&self, ids: &[i64]) -> Result<(), String> {
        if ids.is_empty() {
            return Ok(());
        }
        let mut conn = self.connect().map_err(|e| e.to_string())?;
        let tx = conn.transaction().map_err(|e| e.to_string())?;
        for id in ids {
            tx.execute(
                "UPDATE additional_memory SET user_knows = 1 WHERE id = ?1",
                params![id],
            )
            .map_err(|e| e.to_string())?;
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn retrieve_top_additional(
        &self,
        persona_id: i64,
        query_emb: &[f32],
        exclude_chat: bool,
        top_k: usize,
    ) -> Result<Vec<AdditionalMemoryRow>, String> {
        let (_, scored) =
            self.retrieve_top_additional_scored(persona_id, query_emb, exclude_chat, false, top_k)?;
        Ok(scored.into_iter().map(|(_, r)| r).collect())
    }

    /// Retrieves top-matching Additional Memory entries along with raw top cosine confidence `[0..1]`.
    pub fn retrieve_top_additional_scored(
        &self,
        persona_id: i64,
        query_emb: &[f32],
        exclude_chat: bool,
        include_private: bool,
        top_k: usize,
    ) -> Result<(f32, Vec<(f32, AdditionalMemoryRow)>), String> {
        let now = now_unix_secs();
        let all = self.list_additional_memories(persona_id, None, 250)?;
        let mut top_cos = 0.0_f32;
        let mut scored: Vec<(f32, f32, AdditionalMemoryRow)> = all
            .into_iter()
            .filter(|row| {
                (!exclude_chat || row.kind != "chat")
                    && (include_private || !row.private)
                    && row.kind != "unsent_draft"
                    && row.expires_at.is_none_or(|exp| exp > now)
            })
            .map(|row| {
                let sim = cosine_similarity(query_emb, &row.embedding);
                if sim > top_cos {
                    top_cos = sim;
                }
                (sim + 0.12 * row.salience, sim, row)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let out = scored
            .into_iter()
            .take(top_k)
            .map(|(_, cos, r)| (cos, r))
            .collect();
        Ok((top_cos, out))
    }

    pub fn query_eligible_callbacks(
        &self,
        persona_id: i64,
        query_emb: &[f32],
        now: i64,
        limit: usize,
    ) -> Result<Vec<(f32, AdditionalMemoryRow)>, String> {
        let all = self.list_additional_memories(persona_id, Some("callback"), 80)?;
        let mut scored: Vec<(f32, AdditionalMemoryRow)> = all
            .into_iter()
            .filter(|r| r.cooldown_until <= now && r.expires_at.is_none_or(|e| e > now))
            .map(|r| (cosine_similarity(query_emb, &r.embedding), r))
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored.truncate(limit);
        Ok(scored)
    }

    pub fn mark_callback_used(&self, row_id: i64, cooldown_secs: i64) -> Result<(), String> {
        let now = now_unix_secs();
        let until = now + cooldown_secs.max(0);
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "UPDATE additional_memory SET cooldown_until = ?1, last_used_at = ?2, mentions = mentions + 1 WHERE id = ?3",
            params![until, now, row_id],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn peek_active_unsent_draft(
        &self,
        persona_id: i64,
        now: i64,
    ) -> Result<Option<AdditionalMemoryRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.query_row(
            "SELECT id, persona_id, kind, title, content, vault_path, embedding, salience, mentions, created_at, last_used_at, cooldown_until, expires_at, private, user_knows
             FROM additional_memory
             WHERE persona_id = ?1 AND kind = 'unsent_draft' AND (expires_at IS NULL OR expires_at > ?2)
             ORDER BY id DESC LIMIT 1",
            params![persona_id, now],
            Self::map_additional,
        )
        .optional()
        .map_err(|e| e.to_string())
    }

    pub fn consume_unsent_draft(&self, row_id: i64) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "DELETE FROM additional_memory WHERE id = ?1 AND kind = 'unsent_draft'",
            params![row_id],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Retrieves top matching `subtask_exemplar` voice anchors within a strict token budget
    /// (so 1-2 retrieved exemplars stay comfortably under 180 tokens inside a 4K context window).
    pub fn retrieve_compact_subtask_exemplars(
        &self,
        persona_id: i64,
        query_emb: &[f32],
        max_items: usize,
        token_budget: usize,
    ) -> Result<Vec<(f32, AdditionalMemoryRow)>, String> {
        let all = self.list_additional_memories(persona_id, Some("subtask_exemplar"), 40)?;
        let mut scored: Vec<(f32, AdditionalMemoryRow)> = all
            .into_iter()
            .map(|row| (cosine_similarity(query_emb, &row.embedding), row))
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut picked = Vec::new();
        let mut used_tokens = 0usize;
        for (sim, row) in scored {
            let est_tokens = (row.title.len() + row.content.len()).div_ceil(4) + 10;
            if !picked.is_empty() && used_tokens + est_tokens > token_budget {
                continue;
            }
            if picked.is_empty() && est_tokens > token_budget.max(120) {
                continue;
            }
            used_tokens += est_tokens;
            picked.push((sim, row));
            if picked.len() >= max_items {
                break;
            }
        }
        Ok(picked)
    }

    // ------------------------------------------------------------------
    // OPINION LEDGER
    // ------------------------------------------------------------------

    pub fn upsert_opinion(
        &self,
        persona_id: i64,
        topic: &str,
        stance: &str,
        conviction: f32,
        source_uri: &str,
        reasoning: &str,
    ) -> Result<OpinionRow, String> {
        let now = now_unix_secs();
        let topic_t = topic.trim();
        let stance_t = stance.trim();
        let conv_c = conviction.clamp(0.0, 1.0);
        let emb = self.embed(&format!("{topic_t}: {stance_t}\n{reasoning}"));
        let conn = self.connect().map_err(|e| e.to_string())?;

        let existing: Option<(i64, String, String)> = conn
            .query_row(
                "SELECT id, stance, reasoning FROM opinions WHERE persona_id = ?1 AND LOWER(topic) = LOWER(?2) LIMIT 1",
                params![persona_id, topic_t],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()
            .map_err(|e| e.to_string())?;

        let target_id = if let Some((eid, old_stance, old_reason)) = existing {
            let new_reason = if !old_stance.eq_ignore_ascii_case(stance_t) && !old_stance.trim().is_empty() {
                if reasoning.trim().is_empty() {
                    format!("Shifted from '{old_stance}'. Prior reason: {old_reason}")
                } else {
                    format!("{} (Previously held '{old_stance}')", reasoning.trim())
                }
            } else if reasoning.trim().is_empty() {
                old_reason
            } else {
                reasoning.trim().to_string()
            };
            conn.execute(
                "UPDATE opinions SET stance = ?1, conviction = ?2, source_uri = ?3, reasoning = ?4, embedding = ?5, updated_at = ?6 WHERE id = ?7",
                params![
                    stance_t,
                    conv_c,
                    source_uri.trim(),
                    new_reason,
                    encode_f32s(&emb),
                    now,
                    eid
                ],
            )
            .map_err(|e| e.to_string())?;
            eid
        } else {
            conn.execute(
                "INSERT INTO opinions (persona_id, topic, stance, conviction, source_uri, reasoning, embedding, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    persona_id,
                    topic_t,
                    stance_t,
                    conv_c,
                    source_uri.trim(),
                    reasoning.trim(),
                    encode_f32s(&emb),
                    now
                ],
            )
            .map_err(|e| e.to_string())?;
            conn.last_insert_rowid()
        };

        conn.query_row(
            "SELECT id, persona_id, topic, stance, conviction, source_uri, reasoning, embedding, updated_at
             FROM opinions WHERE id = ?1",
            params![target_id],
            Self::map_opinion,
        )
        .map_err(|e| e.to_string())
    }

    fn map_opinion(r: &rusqlite::Row<'_>) -> SqlResult<OpinionRow> {
        let b: Vec<u8> = r.get(7)?;
        Ok(OpinionRow {
            id: r.get(0)?,
            persona_id: r.get(1)?,
            topic: r.get(2)?,
            stance: r.get(3)?,
            conviction: r.get::<_, f32>(4)?.clamp(0.0, 1.0),
            source_uri: r.get(5)?,
            reasoning: r.get(6)?,
            embedding: decode_f32s(&b),
            updated_at: r.get(8)?,
        })
    }

    pub fn list_opinions(&self, persona_id: i64, limit: usize) -> Result<Vec<OpinionRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, persona_id, topic, stance, conviction, source_uri, reasoning, embedding, updated_at
                 FROM opinions WHERE persona_id = ?1 ORDER BY updated_at DESC, id DESC LIMIT ?2",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![persona_id, limit as i64], Self::map_opinion)
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    pub fn query_relevant_opinions(
        &self,
        persona_id: i64,
        query_emb: &[f32],
        limit: usize,
    ) -> Result<Vec<(f32, OpinionRow)>, String> {
        let all = self.list_opinions(persona_id, 120)?;
        let mut scored: Vec<(f32, OpinionRow)> = all
            .into_iter()
            .map(|o| {
                let emb = if o.embedding.is_empty() {
                    self.embed(&format!("{}: {}", o.topic, o.stance))
                } else {
                    o.embedding.clone()
                };
                let sim = cosine_similarity(query_emb, &emb);
                (sim + 0.1 * o.conviction, o)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored.truncate(limit);
        Ok(scored)
    }

    pub fn adjust_conviction(&self, opinion_id: i64, delta: f32, reason: &str) -> Result<(), String> {
        let now = now_unix_secs();
        let conn = self.connect().map_err(|e| e.to_string())?;
        let cur: Option<(f32, String)> = conn
            .query_row(
                "SELECT conviction, reasoning FROM opinions WHERE id = ?1",
                params![opinion_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        let Some((conv, old_r)) = cur else {
            return Err("Opinion row not found".to_string());
        };
        let next_conv = (conv + delta).clamp(0.0, 1.0);
        let next_reason = if reason.trim().is_empty() {
            old_r
        } else if old_r.trim().is_empty() {
            reason.trim().to_string()
        } else {
            format!("{} | Adjusted ({:+.2}): {}", old_r.trim(), delta, reason.trim())
        };
        conn.execute(
            "UPDATE opinions SET conviction = ?1, reasoning = ?2, updated_at = ?3 WHERE id = ?4",
            params![next_conv, next_reason, now, opinion_id],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    // ------------------------------------------------------------------
    // MUTUAL DESK (`<vault>/<persona_id>/desk.md`)
    // ------------------------------------------------------------------

    pub fn desk_file_path(&self, persona_id: i64) -> PathBuf {
        self.persona_vault_dir(persona_id).join("desk.md")
    }

    pub fn hash_bytes_hex(bytes: &[u8]) -> String {
        let digest = Sha256::digest(bytes);
        let mut s = String::with_capacity(64);
        for b in digest {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }

    pub fn ensure_desk_file(&self, persona_id: i64, persona_name: &str) -> Result<PathBuf, String> {
        let path = self.desk_file_path(persona_id);
        if !path.exists() {
            let init = format!(
                "# {} — Shared Desk (`desk.md`)\n\nLeave quick margin notes, questions, or links below.\n\n",
                persona_name.trim()
            );
            atomic_write_bytes(&path, init.as_bytes(), false)
                .map_err(|e| format!("Init desk.md error: {e}"))?;
            let h = Self::hash_bytes_hex(init.as_bytes());
            let _ = self.set_desk_file_hash(persona_id, Some(&h));
        }
        Ok(path)
    }

    pub fn append_desk_fragment(
        &self,
        persona_id: i64,
        persona_name: &str,
        heading: &str,
        entry: &str,
    ) -> Result<(), String> {
        let path = self.ensure_desk_file(persona_id, persona_name)?;
        let mut cur = std::fs::read_to_string(&path).unwrap_or_default();
        if !cur.ends_with('\n') {
            cur.push('\n');
        }
        cur.push_str(&format!("## {}\n{}\n\n", heading.trim(), entry.trim()));
        atomic_write_bytes(&path, cur.as_bytes(), false)
            .map_err(|e| format!("Write desk.md error: {e}"))?;
        let h = Self::hash_bytes_hex(cur.as_bytes());
        self.set_desk_file_hash(persona_id, Some(&h))
    }

    pub fn check_desk_external_edit(
        &self,
        persona_id: i64,
        persona_name: &str,
    ) -> Result<Option<String>, String> {
        let path = self.desk_file_path(persona_id);
        if !path.exists() {
            let _ = self.ensure_desk_file(persona_id, persona_name)?;
            return Ok(None);
        }
        let bytes = std::fs::read(&path).map_err(|e| format!("Read desk.md error: {e}"))?;
        let cur_hash = Self::hash_bytes_hex(&bytes);
        let prev_hash = self
            .get_persona(persona_id)?
            .and_then(|p| p.desk_file_hash);
        if prev_hash.as_deref() == Some(cur_hash.as_str()) {
            return Ok(None);
        }
        self.set_desk_file_hash(persona_id, Some(&cur_hash))?;
        if prev_hash.is_none() {
            // First baseline snapshot when file already existed on disk without hash
            return Ok(None);
        }
        let text = String::from_utf8_lossy(&bytes);
        let tail_chars: Vec<char> = text.trim().chars().collect();
        let start = tail_chars.len().saturating_sub(380);
        let excerpt: String = tail_chars[start..].iter().collect();
        if excerpt.trim().is_empty() {
            Ok(None)
        } else {
            Ok(Some(excerpt.trim().to_string()))
        }
    }

    pub fn recent_action_projs(&self, persona_id: i64, limit: usize) -> Result<Vec<Vec<f32>>, String> {
        let rows = self.list_additional_memories(persona_id, None, 60)?;
        Ok(rows
            .into_iter()
            .filter(|r| r.kind != "chat" && r.kind != "subtask_exemplar")
            .take(limit)
            .map(|r| self.project(&r.embedding))
            .collect())
    }

    // ------------------------------------------------------------------
    // MODULE 4 — Addresses Memory (Pointer-Only External Index)
    // ------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_address(
        &self,
        persona_id: i64,
        uri: &str,
        title: &str,
        impression: &str,
        drive_tag: &str,
        embedding: &[f32],
        dopamine_delta: f32,
    ) -> Result<i64, String> {
        self.upsert_address_with_meta(
            persona_id,
            uri,
            title,
            impression,
            drive_tag,
            embedding,
            dopamine_delta,
            true,
            "excerpt",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_address_with_meta(
        &self,
        persona_id: i64,
        uri: &str,
        title: &str,
        impression: &str,
        drive_tag: &str,
        embedding: &[f32],
        dopamine_delta: f32,
        user_knows: bool,
        coverage: &str,
    ) -> Result<i64, String> {
        let cov = match coverage.trim().to_ascii_lowercase().as_str() {
            "full" => "full",
            "summary" => "summary",
            _ => "excerpt",
        };
        let conn = self.connect().map_err(|e| e.to_string())?;
        let existing: Option<(i64, i64, f32, i64)> = conn
            .query_row(
                "SELECT id, visit_count, dopamine_delta, user_knows FROM addresses_memory WHERE persona_id = ?1 AND lower(uri) = lower(?2) LIMIT 1",
                params![persona_id, uri.trim()],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get::<_, Option<i64>>(3)?.unwrap_or(1))),
            )
            .optional()
            .map_err(|e| e.to_string())?;

        let now = now_unix_secs();
        if let Some((id, visits, prev_dop, prev_knows)) = existing {
            let merged = (prev_dop * 0.5 + dopamine_delta).clamp(-1.0, 2.0);
            let knows_flag = if prev_knows != 0 || user_knows { 1i64 } else { 0i64 };
            conn.execute(
                "UPDATE addresses_memory SET title = ?1, impression = ?2, drive_tag = ?3, embedding = ?4, dopamine_delta = ?5, visit_count = ?6, last_visited_at = ?7, user_knows = ?8, coverage = ?9 WHERE id = ?10",
                params![
                    title.trim(),
                    impression.trim(),
                    drive_tag.trim(),
                    encode_f32s(embedding),
                    merged,
                    visits.saturating_add(1),
                    now,
                    knows_flag,
                    cov,
                    id
                ],
            )
            .map_err(|e| e.to_string())?;
            Ok(id)
        } else {
            conn.execute(
                "INSERT INTO addresses_memory (persona_id, uri, title, impression, drive_tag, embedding, dopamine_delta, visit_count, last_visited_at, user_knows, coverage)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 1, ?8, ?9, ?10)",
                params![
                    persona_id,
                    uri.trim(),
                    title.trim(),
                    impression.trim(),
                    drive_tag.trim(),
                    encode_f32s(embedding),
                    dopamine_delta,
                    now,
                    if user_knows { 1i64 } else { 0i64 },
                    cov
                ],
            )
            .map_err(|e| e.to_string())?;
            Ok(conn.last_insert_rowid())
        }
    }

    pub fn mark_addresses_user_knows(&self, ids: &[i64]) -> Result<(), String> {
        if ids.is_empty() {
            return Ok(());
        }
        let mut conn = self.connect().map_err(|e| e.to_string())?;
        let tx = conn.transaction().map_err(|e| e.to_string())?;
        for id in ids {
            tx.execute(
                "UPDATE addresses_memory SET user_knows = 1 WHERE id = ?1",
                params![id],
            )
            .map_err(|e| e.to_string())?;
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn list_addresses(&self, persona_id: i64, limit: usize) -> Result<Vec<AddressMemoryRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, persona_id, uri, title, impression, drive_tag, embedding, dopamine_delta, visit_count, last_visited_at, user_knows, coverage
                 FROM addresses_memory WHERE persona_id = ?1 ORDER BY last_visited_at DESC, id DESC LIMIT ?2",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![persona_id, limit as i64], |r| {
                let b: Vec<u8> = r.get(6)?;
                Ok(AddressMemoryRow {
                    id: r.get(0)?,
                    persona_id: r.get(1)?,
                    uri: r.get(2)?,
                    title: r.get(3)?,
                    impression: r.get(4)?,
                    drive_tag: r.get(5)?,
                    embedding: decode_f32s(&b),
                    dopamine_delta: r.get(7)?,
                    visit_count: r.get(8)?,
                    last_visited_at: r.get(9)?,
                    user_knows: r.get::<_, Option<i64>>(10)?.unwrap_or(1) != 0,
                    coverage: r
                        .get::<_, Option<String>>(11)?
                        .unwrap_or_else(|| "excerpt".to_string()),
                })
            })
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    pub fn retrieve_top_addresses(
        &self,
        persona_id: i64,
        query_emb: &[f32],
        top_k: usize,
    ) -> Result<Vec<AddressMemoryRow>, String> {
        let all = self.list_addresses(persona_id, 250)?;
        let mut scored: Vec<(f32, AddressMemoryRow)> = all
            .into_iter()
            .map(|a| {
                let sim = cosine_similarity(query_emb, &a.embedding);
                (sim + 0.15 * a.dopamine_delta.clamp(-0.5, 1.0), a)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        Ok(scored.into_iter().take(top_k).map(|(_, a)| a).collect())
    }

    pub fn consolidate_addresses(&self, persona_id: i64) -> Result<ConsolidateReport, String> {
        // Decay low-salience note/chat rows untouched for >14 days into scar_residue cleanly
        self.consolidate_with_age_cutoff(persona_id, 14 * 86_400)
    }

    pub fn consolidate_with_age_cutoff(
        &self,
        persona_id: i64,
        decay_age_secs: i64,
    ) -> Result<ConsolidateReport, String> {
        let now = now_unix_secs();
        let mut rep = ConsolidateReport::default();

        // 1. Address deduplication & dead link pruning
        let mut rows = self.list_addresses(persona_id, 500)?;
        rows.sort_by(|a, b| {
            b.dopamine_delta
                .total_cmp(&a.dopamine_delta)
                .then_with(|| b.last_visited_at.cmp(&a.last_visited_at))
                .then_with(|| b.id.cmp(&a.id))
        });

        let mut keepers: Vec<AddressMemoryRow> = Vec::new();
        let mut delete_addr_ids: Vec<i64> = Vec::new();
        let mut updated: Vec<(i64, i64, f32)> = Vec::new();

        for r in rows {
            if let Some(k) = keepers.iter_mut().find(|k| {
                k.uri.trim().eq_ignore_ascii_case(r.uri.trim())
                    || cosine_similarity(&k.embedding, &r.embedding) > 0.90
            }) {
                k.visit_count = k.visit_count.saturating_add(r.visit_count);
                k.dopamine_delta = k.dopamine_delta.max(r.dopamine_delta);
                updated.push((k.id, k.visit_count, k.dopamine_delta));
                delete_addr_ids.push(r.id);
                rep.merged_addresses += 1;
            } else {
                keepers.push(r);
            }
        }
        for k in keepers {
            if k.dopamine_delta <= 0.0 && k.visit_count <= 1 {
                delete_addr_ids.push(k.id);
                rep.pruned_orphans += 1;
            }
        }

        // 2. Expire unsent_drafts past TTL & compress decayed emotional/conflict rows to scar_residue
        let all_add = self.list_additional_memories(persona_id, None, 400)?;
        let mut expired_ids: Vec<i64> = Vec::new();
        let mut scars_to_insert: Vec<(String, String, Vec<f32>)> = Vec::new();
        for a in all_add {
            if a.kind == "unsent_draft" && a.expires_at.is_some_and(|exp| exp <= now) {
                expired_ids.push(a.id);
                rep.expired_drafts += 1;
                continue;
            }
            // Preserve callbacks, opinions (separate table), artifacts, and locked rules untouched
            if matches!(a.kind.as_str(), "note" | "chat")
                && a.salience <= 0.55
                && now.saturating_sub(a.last_used_at) >= decay_age_secs
            {
                if a.salience >= 0.35 || has_emotional_marker(&a.content) || has_emotional_marker(&a.title) {
                    let residue = compress_to_scar_residue(&a.title, &a.content);
                    let r_emb = self.embed(&residue);
                    scars_to_insert.push((residue, a.title.clone(), r_emb));
                    rep.scars_compressed += 1;
                }
                expired_ids.push(a.id);
            }
        }

        let mut conn = self.connect().map_err(|e| e.to_string())?;
        let tx = conn.transaction().map_err(|e| e.to_string())?;
        for (id, visits, dop) in updated {
            tx.execute(
                "UPDATE addresses_memory SET visit_count = ?1, dopamine_delta = ?2 WHERE id = ?3",
                params![visits, dop, id],
            )
            .map_err(|e| e.to_string())?;
        }
        for id in delete_addr_ids {
            tx.execute("DELETE FROM addresses_memory WHERE id = ?1", params![id])
                .map_err(|e| e.to_string())?;
        }
        for (residue, orig_title, r_emb) in scars_to_insert {
            tx.execute(
                "INSERT INTO additional_memory (persona_id, kind, title, content, vault_path, embedding, salience, mentions, created_at, last_used_at, cooldown_until, expires_at, private, user_knows)
                 VALUES (?1, 'scar_residue', ?2, ?3, '', ?4, 0.42, 1, ?5, ?5, 0, NULL, 0, 1)",
                params![persona_id, residue, format!("Residue from: {orig_title}"), encode_f32s(&r_emb), now],
            )
            .map_err(|e| e.to_string())?;
        }
        for id in expired_ids {
            tx.execute("DELETE FROM additional_memory WHERE id = ?1", params![id])
                .map_err(|e| e.to_string())?;
        }
        tx.commit().map_err(|e| e.to_string())?;
        rep.decayed_beliefs = self.decay_stale_user_beliefs(persona_id, 7 * 86_400).unwrap_or(0);
        Ok(rep)
    }

    // ------------------------------------------------------------------
    // READ-ONLY PROJECT SHELF METADATA
    // ------------------------------------------------------------------

    pub fn set_persona_shelf_path(&self, persona_id: i64, shelf_path: Option<&str>) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "UPDATE personas SET shelf_path = ?1, shelf_snapshot_json = NULL WHERE id = ?2",
            params![shelf_path.map(|s| s.trim()), persona_id],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn set_persona_shelf_snapshot(&self, persona_id: i64, snapshot_json: &str) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "UPDATE personas SET shelf_snapshot_json = ?1 WHERE id = ?2",
            params![snapshot_json, persona_id],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    // ------------------------------------------------------------------
    // HYPOTHESIS BOARD (Falsifiable Theses)
    // ------------------------------------------------------------------

    pub fn upsert_hypothesis(
        &self,
        persona_id: i64,
        claim: &str,
        drive_name: &str,
        initial_confidence: f32,
    ) -> Result<HypothesisRow, String> {
        let now = now_unix_secs();
        let cl = claim.trim();
        let conf = initial_confidence.clamp(0.05, 0.95);
        let conn = self.connect().map_err(|e| e.to_string())?;
        let existing: Option<i64> = conn
            .query_row(
                "SELECT id FROM hypotheses WHERE persona_id = ?1 AND LOWER(claim) = LOWER(?2) LIMIT 1",
                params![persona_id, cl],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;

        let hid = if let Some(eid) = existing {
            conn.execute(
                "UPDATE hypotheses SET drive_name = ?1, updated_at = ?2 WHERE id = ?3",
                params![drive_name.trim(), now, eid],
            )
            .map_err(|e| e.to_string())?;
            eid
        } else {
            conn.execute(
                "INSERT INTO hypotheses (persona_id, claim, drive_name, confidence, status, supporting_refs_json, falsifying_refs_json, last_tested_at, created_at, updated_at)
                 VALUES (?1, ?2, ?3, ?4, 'active', '[]', '[]', 0, ?5, ?5)",
                params![persona_id, cl, drive_name.trim(), conf, now],
            )
            .map_err(|e| e.to_string())?;
            conn.last_insert_rowid()
        };

        self.get_hypothesis(hid)?
            .ok_or_else(|| "Hypothesis missing".to_string())
    }

    fn map_hypothesis(r: &rusqlite::Row<'_>) -> SqlResult<HypothesisRow> {
        let sup_j: String = r.get(6)?;
        let fal_j: String = r.get(7)?;
        Ok(HypothesisRow {
            id: r.get(0)?,
            persona_id: r.get(1)?,
            claim: r.get(2)?,
            drive_name: r.get(3)?,
            confidence: r.get::<_, f32>(4)?.clamp(0.0, 1.0),
            status: r.get(5)?,
            supporting_refs: serde_json::from_str(&sup_j).unwrap_or_default(),
            falsifying_refs: serde_json::from_str(&fal_j).unwrap_or_default(),
            last_tested_at: r.get(8)?,
            created_at: r.get(9)?,
            updated_at: r.get(10)?,
        })
    }

    pub fn get_hypothesis(&self, id: i64) -> Result<Option<HypothesisRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.query_row(
            "SELECT id, persona_id, claim, drive_name, confidence, status, supporting_refs_json, falsifying_refs_json, last_tested_at, created_at, updated_at
             FROM hypotheses WHERE id = ?1",
            params![id],
            Self::map_hypothesis,
        )
        .optional()
        .map_err(|e| e.to_string())
    }

    /// Returns oldest-tested active hypotheses first so background cycles test rather than stall on one.
    pub fn active_hypotheses(&self, persona_id: i64, limit: usize) -> Result<Vec<HypothesisRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, persona_id, claim, drive_name, confidence, status, supporting_refs_json, falsifying_refs_json, last_tested_at, created_at, updated_at
                 FROM hypotheses WHERE persona_id = ?1 AND status = 'active'
                 ORDER BY last_tested_at ASC, id ASC LIMIT ?2",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![persona_id, limit as i64], Self::map_hypothesis)
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    pub fn list_hypotheses(&self, persona_id: i64, limit: usize) -> Result<Vec<HypothesisRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, persona_id, claim, drive_name, confidence, status, supporting_refs_json, falsifying_refs_json, last_tested_at, created_at, updated_at
                 FROM hypotheses WHERE persona_id = ?1 ORDER BY updated_at DESC, id DESC LIMIT ?2",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![persona_id, limit as i64], Self::map_hypothesis)
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    pub fn record_hypothesis_evidence(
        &self,
        hypothesis_id: i64,
        supports: bool,
        uri_or_note: &str,
        delta: f32,
        reasoning: &str,
    ) -> Result<HypothesisRow, String> {
        let mut h = self
            .get_hypothesis(hypothesis_id)?
            .ok_or_else(|| "Hypothesis not found".to_string())?;
        let mag = delta.abs().clamp(0.02, 0.65);
        h.confidence = if supports {
            (h.confidence + mag).clamp(0.0, 1.0)
        } else {
            (h.confidence - mag).clamp(0.0, 1.0)
        };
        let entry = if reasoning.trim().is_empty() {
            uri_or_note.trim().to_string()
        } else {
            format!("{} — {}", uri_or_note.trim(), reasoning.trim())
        };
        if supports {
            if !entry.is_empty() {
                h.supporting_refs.push(entry);
            }
        } else if !entry.is_empty() {
            h.falsifying_refs.push(entry);
        }

        let was_active = h.status == "active";
        h.status = if h.confidence < 0.25 {
            "refuted".to_string()
        } else if h.confidence >= 0.88 && h.supporting_refs.len() >= 2 {
            "confirmed".to_string()
        } else {
            "active".to_string()
        };

        let now = now_unix_secs();
        let sup_json = serde_json::to_string(&h.supporting_refs).map_err(|e| e.to_string())?;
        let fal_json = serde_json::to_string(&h.falsifying_refs).map_err(|e| e.to_string())?;
        {
            let conn = self.connect().map_err(|e| e.to_string())?;
            conn.execute(
                "UPDATE hypotheses
                 SET confidence = ?1, status = ?2, supporting_refs_json = ?3, falsifying_refs_json = ?4, last_tested_at = ?5, updated_at = ?5
                 WHERE id = ?6",
                params![h.confidence, h.status, sup_json, fal_json, now, h.id],
            )
            .map_err(|e| e.to_string())?;
        }

        // If newly refuted, enqueue a Reconsider thread + log evidence so she can candidly admit revision
        if was_active && h.status == "refuted" {
            let reason_txt = if reasoning.trim().is_empty() {
                h.falsifying_refs.last().cloned().unwrap_or_default()
            } else {
                reasoning.trim().to_string()
            };
            let _ = self.add_additional_memory_with_flags(
                h.persona_id,
                "open_thread",
                &format!("Reconsider: {}", h.claim.chars().take(64).collect::<String>()),
                &format!(
                    "Previous hypothesis refuted (conf {:.2} < 0.25): '{}' — counter-evidence: {} ({})",
                    h.confidence, h.claim, uri_or_note.trim(), reason_txt
                ),
                false,
                0.90,
                0,
                None,
                false,
                false,
            );
            let _ = self.append_log(
                h.persona_id,
                "Drive",
                &format!("Hypothesis refuted ({:.0}%): {}", h.confidence * 100.0, h.claim),
                &format!("{{\"hypothesis_id\":{},\"ref\":{:?}}}", h.id, uri_or_note.trim()),
            );
        }

        self.get_hypothesis(h.id)?
            .ok_or_else(|| "Updated hypothesis missing".to_string())
    }

    // ------------------------------------------------------------------
    // DYNAMIC THEORY OF MIND (`user_mental_model`)
    // ------------------------------------------------------------------

    pub fn upsert_user_belief(
        &self,
        persona_id: i64,
        belief_key: &str,
        belief_value: &str,
        kind: &str,
        confidence: f32,
    ) -> Result<UserBeliefRow, String> {
        let now = now_unix_secs();
        let key_t = belief_key.trim();
        let val_t = belief_value.trim();
        let kind_t = match kind.trim().to_ascii_lowercase().as_str() {
            "goal" | "skepticism" | "interest" | "blind_spot" | "habit" => {
                kind.trim().to_ascii_lowercase()
            }
            _ => "interest".to_string(),
        };
        let conf = confidence.clamp(0.1, 1.0);
        let conn = self.connect().map_err(|e| e.to_string())?;
        let existing: Option<(i64, String)> = conn
            .query_row(
                "SELECT id, belief_value FROM user_mental_model
                 WHERE persona_id = ?1 AND LOWER(belief_key) = LOWER(?2) AND valid_until IS NULL LIMIT 1",
                params![persona_id, key_t],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(|e| e.to_string())?;

        let bid = if let Some((eid, prev_val)) = existing {
            if prev_val.eq_ignore_ascii_case(val_t) {
                conn.execute(
                    "UPDATE user_mental_model SET confidence = MIN(1.0, ?1), kind = ?2, updated_at = ?3 WHERE id = ?4",
                    params![conf, kind_t, now, eid],
                )
                .map_err(|e| e.to_string())?;
                eid
            } else {
                // Close old belief bi-temporally and open the revised value
                conn.execute(
                    "UPDATE user_mental_model SET valid_until = ?1 WHERE id = ?2",
                    params![now, eid],
                )
                .map_err(|e| e.to_string())?;
                conn.execute(
                    "INSERT INTO user_mental_model (persona_id, belief_key, belief_value, confidence, kind, valid_from, valid_until, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, NULL, ?6)",
                    params![persona_id, key_t, val_t, conf, kind_t, now],
                )
                .map_err(|e| e.to_string())?;
                conn.last_insert_rowid()
            }
        } else {
            conn.execute(
                "INSERT INTO user_mental_model (persona_id, belief_key, belief_value, confidence, kind, valid_from, valid_until, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, NULL, ?6)",
                params![persona_id, key_t, val_t, conf, kind_t, now],
            )
            .map_err(|e| e.to_string())?;
            conn.last_insert_rowid()
        };

        conn.query_row(
            "SELECT id, persona_id, belief_key, belief_value, confidence, kind, valid_from, valid_until, updated_at
             FROM user_mental_model WHERE id = ?1",
            params![bid],
            Self::map_user_belief,
        )
        .map_err(|e| e.to_string())
    }

    fn map_user_belief(r: &rusqlite::Row<'_>) -> SqlResult<UserBeliefRow> {
        Ok(UserBeliefRow {
            id: r.get(0)?,
            persona_id: r.get(1)?,
            belief_key: r.get(2)?,
            belief_value: r.get(3)?,
            confidence: r.get::<_, f32>(4)?.clamp(0.0, 1.0),
            kind: r.get(5)?,
            valid_from: r.get(6)?,
            valid_until: r.get(7)?,
            updated_at: r.get(8)?,
        })
    }

    pub fn list_user_beliefs(
        &self,
        persona_id: i64,
        active_only: bool,
        limit: usize,
    ) -> Result<Vec<UserBeliefRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        let sql = if active_only {
            "SELECT id, persona_id, belief_key, belief_value, confidence, kind, valid_from, valid_until, updated_at
             FROM user_mental_model WHERE persona_id = ?1 AND valid_until IS NULL
             ORDER BY confidence DESC, updated_at DESC LIMIT ?2"
        } else {
            "SELECT id, persona_id, belief_key, belief_value, confidence, kind, valid_from, valid_until, updated_at
             FROM user_mental_model WHERE persona_id = ?1
             ORDER BY updated_at DESC, id DESC LIMIT ?2"
        };
        let mut stmt = conn.prepare(sql).map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![persona_id, limit as i64], Self::map_user_belief)
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    pub fn delete_user_belief(&self, row_id: i64) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute("DELETE FROM user_mental_model WHERE id = ?1", params![row_id])
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn decay_stale_user_beliefs(&self, persona_id: i64, stale_secs: i64) -> Result<usize, String> {
        let now = now_unix_secs();
        let cutoff = now.saturating_sub(stale_secs);
        let active = self.list_user_beliefs(persona_id, true, 200)?;
        let mut conn = self.connect().map_err(|e| e.to_string())?;
        let tx = conn.transaction().map_err(|e| e.to_string())?;
        let mut closed = 0usize;
        for b in active {
            if b.updated_at <= cutoff {
                let next_conf = (b.confidence - 0.15).max(0.0);
                if next_conf < 0.20 {
                    tx.execute(
                        "UPDATE user_mental_model SET confidence = ?1, valid_until = ?2 WHERE id = ?3",
                        params![next_conf, now, b.id],
                    )
                    .map_err(|e| e.to_string())?;
                    closed += 1;
                } else {
                    tx.execute(
                        "UPDATE user_mental_model SET confidence = ?1, updated_at = ?2 WHERE id = ?3",
                        params![next_conf, now, b.id],
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(closed)
    }

    // ------------------------------------------------------------------
    // SANDBOXED PROCEDURAL SKILLS (`procedural_skills`)
    // ------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_procedural_skill(
        &self,
        persona_id: i64,
        name: &str,
        description: &str,
        trigger_keywords: &str,
        script_path: &str,
        code_hash: &str,
    ) -> Result<ProceduralSkillRow, String> {
        let now = now_unix_secs();
        let nm = name.trim();
        let conn = self.connect().map_err(|e| e.to_string())?;
        let existing: Option<(i64, i64)> = conn
            .query_row(
                "SELECT id, version FROM procedural_skills WHERE persona_id = ?1 AND LOWER(name) = LOWER(?2) LIMIT 1",
                params![persona_id, nm],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(|e| e.to_string())?;

        let sid = if let Some((eid, ver)) = existing {
            conn.execute(
                "UPDATE procedural_skills SET description = ?1, trigger_keywords = ?2, script_path = ?3, code_hash = ?4, version = ?5, status = 'active', updated_at = ?6 WHERE id = ?7",
                params![
                    description.trim(),
                    trigger_keywords.trim(),
                    script_path,
                    code_hash,
                    ver + 1,
                    now,
                    eid
                ],
            )
            .map_err(|e| e.to_string())?;
            eid
        } else {
            conn.execute(
                "INSERT INTO procedural_skills (persona_id, name, description, trigger_keywords, script_path, code_hash, version, status, success_count, fail_count, created_at, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, 1, 'active', 0, 0, ?7, ?7)",
                params![
                    persona_id,
                    nm,
                    description.trim(),
                    trigger_keywords.trim(),
                    script_path,
                    code_hash,
                    now
                ],
            )
            .map_err(|e| e.to_string())?;
            conn.last_insert_rowid()
        };

        conn.query_row(
            "SELECT id, persona_id, name, description, trigger_keywords, script_path, code_hash, version, status, success_count, fail_count, created_at, updated_at
             FROM procedural_skills WHERE id = ?1",
            params![sid],
            Self::map_procedural_skill,
        )
        .map_err(|e| e.to_string())
    }

    fn map_procedural_skill(r: &rusqlite::Row<'_>) -> SqlResult<ProceduralSkillRow> {
        Ok(ProceduralSkillRow {
            id: r.get(0)?,
            persona_id: r.get(1)?,
            name: r.get(2)?,
            description: r.get(3)?,
            trigger_keywords: r.get(4)?,
            script_path: r.get(5)?,
            code_hash: r.get(6)?,
            version: r.get(7)?,
            status: r.get(8)?,
            success_count: r.get(9)?,
            fail_count: r.get(10)?,
            created_at: r.get(11)?,
            updated_at: r.get(12)?,
        })
    }

    pub fn list_procedural_skills(&self, persona_id: i64) -> Result<Vec<ProceduralSkillRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, persona_id, name, description, trigger_keywords, script_path, code_hash, version, status, success_count, fail_count, created_at, updated_at
                 FROM procedural_skills WHERE persona_id = ?1 ORDER BY updated_at DESC, id DESC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![persona_id], Self::map_procedural_skill)
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    pub fn record_procedural_skill_outcome(&self, skill_id: i64, ok: bool) -> Result<(), String> {
        let now = now_unix_secs();
        let conn = self.connect().map_err(|e| e.to_string())?;
        if ok {
            conn.execute(
                "UPDATE procedural_skills SET success_count = success_count + 1, updated_at = ?1 WHERE id = ?2",
                params![now, skill_id],
            )
            .map_err(|e| e.to_string())?;
        } else {
            conn.execute(
                "UPDATE procedural_skills SET fail_count = fail_count + 1, updated_at = ?1 WHERE id = ?2",
                params![now, skill_id],
            )
            .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub fn set_procedural_skill_status(&self, skill_id: i64, status: &str) -> Result<(), String> {
        let now = now_unix_secs();
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "UPDATE procedural_skills SET status = ?1, updated_at = ?2 WHERE id = ?3",
            params![status, now, skill_id],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn delete_procedural_skill(&self, skill_id: i64) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        let path: Option<String> = conn
            .query_row(
                "SELECT script_path FROM procedural_skills WHERE id = ?1",
                params![skill_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        conn.execute("DELETE FROM procedural_skills WHERE id = ?1", params![skill_id])
            .map_err(|e| e.to_string())?;
        if let Some(p) = path
            && !p.is_empty()
        {
            let _ = std::fs::remove_file(p);
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // EVOLVING MEMORY SKILLS & MISEVOLUTION ROLLBACK (`memory_skills`, `failure_cases`)
    // ------------------------------------------------------------------

    pub fn ensure_starter_memory_skills(&self, persona_id: i64) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM memory_skills WHERE persona_id = ?1",
                params![persona_id],
                |r| r.get(0),
            )
            .unwrap_or(0);
        if count > 0 {
            return Ok(());
        }
        let now = now_unix_secs();
        let starters = [
            ("extract_verbal_tic", "Preserve concrete rhetorical phrasing, dry turns of phrase, and characteristic cadence rather than smoothing prose."),
            ("capture_temporal_change", "Record what specific new fact or figure altered an earlier conviction along with why."),
            ("distill_counter_argument", "State the strongest primary counter-claim and empirical check before dismissing any opposing view."),
            ("track_user_belief", "Infer the user's genuine goals, skepticism, or blind spots concretely without therapist platitudes."),
            ("compress_scar_residue", "Distill resolved or faded friction into a neutral 4-6 word affective residue without dramatizing."),
            ("extract_callback_hook", "Save one quiet concrete recurring personal detail worthy of rare delayed recall later."),
        ];
        for (name, tpl) in starters {
            conn.execute(
                "INSERT INTO memory_skills (persona_id, skill_name, version, prompt_template, active, avg_reward, uses, created_at)
                 VALUES (?1, ?2, 1, ?3, 1, 0.50, 0, ?4)",
                params![persona_id, name, tpl, now],
            )
            .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn map_memory_skill(r: &rusqlite::Row<'_>) -> SqlResult<MemorySkillRow> {
        Ok(MemorySkillRow {
            id: r.get(0)?,
            persona_id: r.get(1)?,
            skill_name: r.get(2)?,
            version: r.get(3)?,
            prompt_template: r.get(4)?,
            active: r.get::<_, i64>(5)? != 0,
            avg_reward: r.get(6)?,
            uses: r.get(7)?,
            created_at: r.get(8)?,
        })
    }

    pub fn list_memory_skills(&self, persona_id: i64, active_only: bool) -> Result<Vec<MemorySkillRow>, String> {
        let _ = self.ensure_starter_memory_skills(persona_id);
        let conn = self.connect().map_err(|e| e.to_string())?;
        let sql = if active_only {
            "SELECT id, persona_id, skill_name, version, prompt_template, active, avg_reward, uses, created_at
             FROM memory_skills WHERE persona_id = ?1 AND active = 1 ORDER BY skill_name ASC, version DESC"
        } else {
            "SELECT id, persona_id, skill_name, version, prompt_template, active, avg_reward, uses, created_at
             FROM memory_skills WHERE persona_id = ?1 ORDER BY skill_name ASC, version DESC"
        };
        let mut stmt = conn.prepare(sql).map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![persona_id], Self::map_memory_skill)
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    pub fn promote_memory_skill_version(
        &self,
        persona_id: i64,
        skill_name: &str,
        new_template: &str,
    ) -> Result<MemorySkillRow, String> {
        let now = now_unix_secs();
        let mut conn = self.connect().map_err(|e| e.to_string())?;
        let cur_ver: i64 = conn
            .query_row(
                "SELECT COALESCE(MAX(version), 0) FROM memory_skills WHERE persona_id = ?1 AND skill_name = ?2",
                params![persona_id, skill_name],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let next_ver = cur_ver + 1;
        let tx = conn.transaction().map_err(|e| e.to_string())?;
        tx.execute(
            "UPDATE memory_skills SET active = 0 WHERE persona_id = ?1 AND skill_name = ?2",
            params![persona_id, skill_name],
        )
        .map_err(|e| e.to_string())?;
        tx.execute(
            "INSERT INTO memory_skills (persona_id, skill_name, version, prompt_template, active, avg_reward, uses, created_at)
             VALUES (?1, ?2, ?3, ?4, 1, 0.50, 0, ?5)",
            params![persona_id, skill_name, next_ver, new_template.trim(), now],
        )
        .map_err(|e| e.to_string())?;
        let new_id = tx.last_insert_rowid();
        tx.commit().map_err(|e| e.to_string())?;
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.query_row(
            "SELECT id, persona_id, skill_name, version, prompt_template, active, avg_reward, uses, created_at
             FROM memory_skills WHERE id = ?1",
            params![new_id],
            Self::map_memory_skill,
        )
        .map_err(|e| e.to_string())
    }

    pub fn rollback_memory_skill(&self, persona_id: i64, skill_name: &str) -> Result<Option<MemorySkillRow>, String> {
        let mut conn = self.connect().map_err(|e| e.to_string())?;
        let active_ver: Option<i64> = conn
            .query_row(
                "SELECT version FROM memory_skills WHERE persona_id = ?1 AND skill_name = ?2 AND active = 1 LIMIT 1",
                params![persona_id, skill_name],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        let Some(cur_ver) = active_ver else {
            return Ok(None);
        };
        if cur_ver <= 1 {
            return Ok(None);
        }
        let prev_id: Option<i64> = conn
            .query_row(
                "SELECT id FROM memory_skills WHERE persona_id = ?1 AND skill_name = ?2 AND version < ?3 ORDER BY version DESC LIMIT 1",
                params![persona_id, skill_name, cur_ver],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        let Some(pid_prev) = prev_id else {
            return Ok(None);
        };

        let tx = conn.transaction().map_err(|e| e.to_string())?;
        tx.execute(
            "UPDATE memory_skills SET active = 0 WHERE persona_id = ?1 AND skill_name = ?2",
            params![persona_id, skill_name],
        )
        .map_err(|e| e.to_string())?;
        tx.execute(
            "UPDATE memory_skills SET active = 1 WHERE id = ?1",
            params![pid_prev],
        )
        .map_err(|e| e.to_string())?;
        tx.commit().map_err(|e| e.to_string())?;

        let conn = self.connect().map_err(|e| e.to_string())?;
        let restored = conn
            .query_row(
                "SELECT id, persona_id, skill_name, version, prompt_template, active, avg_reward, uses, created_at
                 FROM memory_skills WHERE id = ?1",
                params![pid_prev],
                Self::map_memory_skill,
            )
            .map_err(|e| e.to_string())?;
        let _ = self.append_log(
            persona_id,
            "Rollback",
            &format!("Reverted memory skill '{}' from v{} back to v{}", skill_name, cur_ver, restored.version),
            &format!("{{\"skill\":\"{skill_name}\",\"from_v\":{cur_ver},\"to_v\":{}}}", restored.version),
        );
        Ok(Some(restored))
    }

    pub fn record_failure_case(
        &self,
        persona_id: i64,
        turn_context: &str,
        bad_reply: &str,
        feedback_kind: &str,
    ) -> Result<i64, String> {
        let now = now_unix_secs();
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "INSERT INTO failure_cases (persona_id, turn_context, bad_reply, feedback_kind, resolved, created_at)
             VALUES (?1, ?2, ?3, ?4, 0, ?5)",
            params![
                persona_id,
                turn_context.trim(),
                bad_reply.trim(),
                feedback_kind.trim(),
                now
            ],
        )
        .map_err(|e| e.to_string())?;
        Ok(conn.last_insert_rowid())
    }

    pub fn list_unresolved_failures(&self, persona_id: i64, limit: usize) -> Result<Vec<FailureCaseRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, persona_id, turn_context, bad_reply, feedback_kind, resolved, created_at
                 FROM failure_cases WHERE persona_id = ?1 AND resolved = 0 ORDER BY id DESC LIMIT ?2",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![persona_id, limit as i64], |r| {
                Ok(FailureCaseRow {
                    id: r.get(0)?,
                    persona_id: r.get(1)?,
                    turn_context: r.get(2)?,
                    bad_reply: r.get(3)?,
                    feedback_kind: r.get(4)?,
                    resolved: r.get::<_, i64>(5)? != 0,
                    created_at: r.get(6)?,
                })
            })
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    pub fn resolve_failure_cases(&self, ids: &[i64]) -> Result<(), String> {
        if ids.is_empty() {
            return Ok(());
        }
        let mut conn = self.connect().map_err(|e| e.to_string())?;
        let tx = conn.transaction().map_err(|e| e.to_string())?;
        for id in ids {
            tx.execute("UPDATE failure_cases SET resolved = 1 WHERE id = ?1", params![id])
                .map_err(|e| e.to_string())?;
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Records the rolling feedback quality before a skill mutation (`baseline_quality`) and clears pending post-mutation samples.
    pub fn arm_misevolution_guard(
        &self,
        persona_id: i64,
        skill_name: &str,
        baseline_quality: f32,
        procedural_skill_id: Option<i64>,
    ) -> Result<(), String> {
        let payload = serde_json::json!({
            "skill_name": skill_name,
            "procedural_skill_id": procedural_skill_id,
            "baseline": baseline_quality.clamp(0.0, 1.0),
            "samples": Vec::<f32>::new(),
        });
        self.set_meta(&format!("misevol_guard_{persona_id}"), &payload.to_string())
    }

    /// Appends a `1.0` (Good/Glad) or `0.0` (Off/Meh) sample to both the persona's rolling 10-turn quality
    /// window and any armed misevolution guard; automatically rolls back if quality drops > 0.15 over 10 events.
    pub fn record_feedback_and_check_rollback(
        &self,
        persona_id: i64,
        is_positive: bool,
    ) -> Result<Option<String>, String> {
        let val = if is_positive { 1.0_f32 } else { 0.0_f32 };
        // Update rolling global quality window in her_meta
        let q_key = format!("quality_win_{persona_id}");
        let mut q_win: Vec<f32> = self
            .get_meta(&q_key)?
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        q_win.push(val);
        if q_win.len() > 10 {
            q_win.remove(0);
        }
        let _ = self.set_meta(&q_key, &serde_json::to_string(&q_win).unwrap_or_default());

        let g_key = format!("misevol_guard_{persona_id}");
        let Some(raw) = self.get_meta(&g_key)? else {
            return Ok(None);
        };
        let Ok(mut v) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return Ok(None);
        };
        let baseline = v.get("baseline").and_then(|x| x.as_f64()).unwrap_or(0.75) as f32;
        let skill_name = v.get("skill_name").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let proc_id = v.get("procedural_skill_id").and_then(|x| x.as_i64());
        let mut samples: Vec<f32> = v
            .get("samples")
            .and_then(|x| serde_json::from_value(x.clone()).ok())
            .unwrap_or_default();
        samples.push(val);
        if samples.len() > 10 {
            samples.remove(0);
        }
        v["samples"] = serde_json::json!(samples);
        let _ = self.set_meta(&g_key, &v.to_string());

        if samples.len() >= 10 {
            let avg = samples.iter().sum::<f32>() / (samples.len() as f32);
            if baseline - avg > 0.15 {
                let mut notice = None;
                if !skill_name.is_empty()
                    && let Ok(Some(restored)) = self.rollback_memory_skill(persona_id, &skill_name)
                {
                    notice = Some(format!(
                        "Misevolution lock reverted '{}' to v{} (quality {:.0}% -> {:.0}%)",
                        skill_name,
                        restored.version,
                        baseline * 100.0,
                        avg * 100.0
                    ));
                }
                if let Some(pid_proc) = proc_id {
                    let _ = self.set_procedural_skill_status(pid_proc, "rolled_back");
                    let _ = self.append_log(
                        persona_id,
                        "Rollback",
                        &format!("Disabled procedural skill #{pid_proc} after quality drop ({:.0}% -> {:.0}%)", baseline * 100.0, avg * 100.0),
                        "{}",
                    );
                    if notice.is_none() {
                        notice = Some(format!("Disabled procedural skill #{pid_proc} (quality drop)"));
                    }
                }
                let _ = self.set_meta(&g_key, "{}");
                return Ok(notice);
            }
        }
        Ok(None)
    }

    pub fn rolling_quality_ratio(&self, persona_id: i64) -> f32 {
        let q_key = format!("quality_win_{persona_id}");
        let q_win: Vec<f32> = self
            .get_meta(&q_key)
            .ok()
            .flatten()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        if q_win.is_empty() {
            0.75
        } else {
            q_win.iter().sum::<f32>() / (q_win.len() as f32)
        }
    }

    // ------------------------------------------------------------------
    // SELF-MANAGED FEED RADAR (`feed_subscriptions`, max 5 active)
    // ------------------------------------------------------------------

    pub fn upsert_feed_subscription(
        &self,
        persona_id: i64,
        feed_url: &str,
        feed_kind: &str,
        topic_tag: &str,
    ) -> Result<FeedSubscriptionRow, String> {
        let now = now_unix_secs();
        let url_t = feed_url.trim();
        let kind_t = match feed_kind.trim().to_ascii_lowercase().as_str() {
            "arxiv" | "reddit" => feed_kind.trim().to_ascii_lowercase(),
            _ => "rss".to_string(),
        };
        let conn = self.connect().map_err(|e| e.to_string())?;
        let existing: Option<i64> = conn
            .query_row(
                "SELECT id FROM feed_subscriptions WHERE persona_id = ?1 AND LOWER(feed_url) = LOWER(?2) LIMIT 1",
                params![persona_id, url_t],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;

        let fid = if let Some(eid) = existing {
            conn.execute(
                "UPDATE feed_subscriptions SET feed_kind = ?1, topic_tag = ?2, active = 1, low_novelty_streak = 0 WHERE id = ?3",
                params![kind_t, topic_tag.trim(), eid],
            )
            .map_err(|e| e.to_string())?;
            eid
        } else {
            let active_count: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM feed_subscriptions WHERE persona_id = ?1 AND active = 1",
                    params![persona_id],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            if active_count >= 5 {
                return Err("Max 5 active feeds per persona (disable or remove one first).".to_string());
            }
            conn.execute(
                "INSERT INTO feed_subscriptions (persona_id, feed_url, feed_kind, topic_tag, novelty_ema, low_novelty_streak, active, last_polled_at, created_at)
                 VALUES (?1, ?2, ?3, ?4, 0.60, 0, 1, 0, ?5)",
                params![persona_id, url_t, kind_t, topic_tag.trim(), now],
            )
            .map_err(|e| e.to_string())?;
            conn.last_insert_rowid()
        };

        conn.query_row(
            "SELECT id, persona_id, feed_url, feed_kind, topic_tag, novelty_ema, low_novelty_streak, active, last_polled_at, created_at
             FROM feed_subscriptions WHERE id = ?1",
            params![fid],
            Self::map_feed,
        )
        .map_err(|e| e.to_string())
    }

    fn map_feed(r: &rusqlite::Row<'_>) -> SqlResult<FeedSubscriptionRow> {
        Ok(FeedSubscriptionRow {
            id: r.get(0)?,
            persona_id: r.get(1)?,
            feed_url: r.get(2)?,
            feed_kind: r.get(3)?,
            topic_tag: r.get(4)?,
            novelty_ema: r.get::<_, f32>(5)?.clamp(0.0, 1.0),
            low_novelty_streak: r.get::<_, Option<i64>>(6)?.unwrap_or(0),
            active: r.get::<_, i64>(7)? != 0,
            last_polled_at: r.get(8)?,
            created_at: r.get(9)?,
        })
    }

    pub fn list_feed_subscriptions(&self, persona_id: i64) -> Result<Vec<FeedSubscriptionRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, persona_id, feed_url, feed_kind, topic_tag, novelty_ema, low_novelty_streak, active, last_polled_at, created_at
                 FROM feed_subscriptions WHERE persona_id = ?1 ORDER BY active DESC, id DESC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![persona_id], Self::map_feed)
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    pub fn due_feed_subscription(&self, persona_id: i64, min_interval_secs: i64) -> Result<Option<FeedSubscriptionRow>, String> {
        let cutoff = now_unix_secs().saturating_sub(min_interval_secs);
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.query_row(
            "SELECT id, persona_id, feed_url, feed_kind, topic_tag, novelty_ema, low_novelty_streak, active, last_polled_at, created_at
             FROM feed_subscriptions WHERE persona_id = ?1 AND active = 1 AND last_polled_at <= ?2
             ORDER BY last_polled_at ASC, id ASC LIMIT 1",
            params![persona_id, cutoff],
            Self::map_feed,
        )
        .optional()
        .map_err(|e| e.to_string())
    }

    /// Updates `novelty_ema` via EMA and auto-deactivates feed if `< 0.18` for 3 consecutive polls.
    pub fn record_feed_poll_result(&self, feed_id: i64, item_novelty: f32) -> Result<bool, String> {
        let now = now_unix_secs();
        let conn = self.connect().map_err(|e| e.to_string())?;
        let cur: (i64, f32, i64, String) = conn
            .query_row(
                "SELECT persona_id, novelty_ema, COALESCE(low_novelty_streak, 0), feed_url FROM feed_subscriptions WHERE id = ?1",
                params![feed_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .map_err(|e| e.to_string())?;
        let next_ema = (0.65 * cur.1 + 0.35 * item_novelty.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let streak = if next_ema < 0.18 { cur.2 + 1 } else { 0 };
        let keep_active = streak < 3;
        conn.execute(
            "UPDATE feed_subscriptions SET novelty_ema = ?1, low_novelty_streak = ?2, active = ?3, last_polled_at = ?4 WHERE id = ?5",
            params![next_ema, streak, if keep_active { 1i64 } else { 0i64 }, now, feed_id],
        )
        .map_err(|e| e.to_string())?;
        if !keep_active {
            let _ = self.append_log(
                cur.0,
                "Feed",
                &format!("Auto-unsubscribed low-novelty feed (EMA {:.2} x3): {}", next_ema, cur.3),
                "{}",
            );
        }
        Ok(keep_active)
    }

    pub fn set_feed_active(&self, feed_id: i64, active: bool) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "UPDATE feed_subscriptions SET active = ?1, low_novelty_streak = 0 WHERE id = ?2",
            params![if active { 1i64 } else { 0i64 }, feed_id],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn delete_feed_subscription(&self, feed_id: i64) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute("DELETE FROM feed_subscriptions WHERE id = ?1", params![feed_id])
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    // ------------------------------------------------------------------
    // FORENSIC LOGS (`her_logs`)
    // ------------------------------------------------------------------

    pub fn append_log(
        &self,
        persona_id: i64,
        category: &str,
        summary: &str,
        details_json: &str,
    ) -> Result<i64, String> {
        let now = now_unix_secs();
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "INSERT INTO her_logs (persona_id, category, summary, details_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![persona_id, category.trim(), summary.trim(), details_json, now],
        )
        .map_err(|e| e.to_string())?;
        Ok(conn.last_insert_rowid())
    }

    pub fn list_logs(
        &self,
        persona_id: i64,
        category_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<HerLogRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        if let Some(cat) = category_filter.filter(|c| !c.trim().is_empty() && !c.eq_ignore_ascii_case("All")) {
            let mut stmt = conn
                .prepare(
                    "SELECT id, persona_id, category, summary, details_json, created_at
                     FROM her_logs WHERE persona_id = ?1 AND LOWER(category) = LOWER(?2) ORDER BY id DESC LIMIT ?3",
                )
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map(params![persona_id, cat.trim(), limit as i64], |r| {
                    Ok(HerLogRow {
                        id: r.get(0)?,
                        persona_id: r.get(1)?,
                        category: r.get(2)?,
                        summary: r.get(3)?,
                        details_json: r.get(4)?,
                        created_at: r.get(5)?,
                    })
                })
                .map_err(|e| e.to_string())?;
            for r in rows {
                out.push(r.map_err(|e| e.to_string())?);
            }
        } else {
            let mut stmt = conn
                .prepare(
                    "SELECT id, persona_id, category, summary, details_json, created_at
                     FROM her_logs WHERE persona_id = ?1 ORDER BY id DESC LIMIT ?2",
                )
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map(params![persona_id, limit as i64], |r| {
                    Ok(HerLogRow {
                        id: r.get(0)?,
                        persona_id: r.get(1)?,
                        category: r.get(2)?,
                        summary: r.get(3)?,
                        details_json: r.get(4)?,
                        created_at: r.get(5)?,
                    })
                })
                .map_err(|e| e.to_string())?;
            for r in rows {
                out.push(r.map_err(|e| e.to_string())?);
            }
        }
        Ok(out)
    }

    pub fn clear_logs(&self, persona_id: i64) -> Result<(), String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute("DELETE FROM her_logs WHERE persona_id = ?1", params![persona_id])
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    // ------------------------------------------------------------------
    // ATOMIC TURN LEDGER (Regenerate / Undo Cleanly)
    // ------------------------------------------------------------------

    pub fn push_turn_ledger(&self, persona_id: i64, payload: &TurnRollbackPayload) -> Result<i64, String> {
        let json = serde_json::to_string(payload).map_err(|e| e.to_string())?;
        let now = now_unix_secs();
        let conn = self.connect().map_err(|e| e.to_string())?;
        conn.execute(
            "INSERT INTO turn_ledger (persona_id, rollback_json, created_at) VALUES (?1, ?2, ?3)",
            params![persona_id, json, now],
        )
        .map_err(|e| e.to_string())?;
        Ok(conn.last_insert_rowid())
    }

    pub fn rollback_last_turn(&self, persona_id: i64) -> Result<Option<TurnRollbackPayload>, String> {
        let mut conn = self.connect().map_err(|e| e.to_string())?;
        let row: Option<(i64, String)> = conn
            .query_row(
                "SELECT id, rollback_json FROM turn_ledger WHERE persona_id = ?1 ORDER BY id DESC LIMIT 1",
                params![persona_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        let Some((lid, json)) = row else {
            return Ok(None);
        };
        let payload: TurnRollbackPayload = serde_json::from_str(&json).map_err(|e| e.to_string())?;

        let tx = conn.transaction().map_err(|e| e.to_string())?;
        for id in &payload.created_additional_ids {
            tx.execute("DELETE FROM additional_memory WHERE id = ?1", params![id])
                .map_err(|e| e.to_string())?;
        }
        for id in &payload.created_address_ids {
            tx.execute("DELETE FROM addresses_memory WHERE id = ?1", params![id])
                .map_err(|e| e.to_string())?;
        }
        tx.execute("DELETE FROM turn_ledger WHERE id = ?1", params![lid])
            .map_err(|e| e.to_string())?;
        tx.commit().map_err(|e| e.to_string())?;

        for vp in &payload.created_vault_paths {
            if !vp.is_empty() {
                let _ = std::fs::remove_file(vp);
            }
        }
        Ok(Some(payload))
    }

    // ------------------------------------------------------------------
    // PORTABLE `.charnet` EXPORT & IMPORT
    // ------------------------------------------------------------------

    pub fn export_charnet_bundle(&self, persona_id: i64) -> Result<Vec<u8>, String> {
        let persona = self
            .get_persona(persona_id)?
            .ok_or_else(|| "Persona not found".to_string())?;
        let mains = self.list_main_memory(persona_id)?;
        let main_pairs = mains
            .into_iter()
            .map(|m| (m.slot_kind, m.content))
            .collect();
        let bundle = CharNetBundle {
            format_version: 1,
            name: persona.name,
            gauges: persona.gauges,
            main_memories: main_pairs,
            charnet: persona.charnet,
        };
        serde_json::to_vec_pretty(&bundle).map_err(|e| format!("CharNet export error: {e}"))
    }

    pub fn import_charnet_bundle(&self, bytes: &[u8]) -> Result<PersonaRow, String> {
        let bundle: CharNetBundle =
            serde_json::from_slice(bytes).map_err(|e| format!("CharNet import parse error: {e}"))?;
        if bundle.format_version == 0 {
            return Err("Invalid .charnet format_version".to_string());
        }
        // Upsert by normalized persona name (never create duplicate persona rows)
        if let Some(existing_id) = self.find_persona_id_by_name(&bundle.name)? {
            let now = now_unix_secs();
            let mut gauges = bundle.gauges;
            for g in gauges.iter_mut() {
                if g.attractor_emb.is_empty() && !g.attractor_keywords.trim().is_empty() {
                    g.attractor_emb = self.embed(&g.attractor_keywords);
                }
            }
            let blob = bundle.charnet.to_bytes()?;
            let g_json = serde_json::to_string(&gauges).map_err(|e| e.to_string())?;
            let mut conn = self.connect().map_err(|e| e.to_string())?;
            let tx = conn.transaction().map_err(|e| e.to_string())?;
            tx.execute("UPDATE personas SET active_flag = 0", [])
                .map_err(|e| e.to_string())?;
            tx.execute(
                "UPDATE personas SET name = ?1, gauges_json = ?2, charnet_blob = ?3, active_flag = 1, updated_at = ?4 WHERE id = ?5",
                params![bundle.name.trim(), g_json, blob, now, existing_id],
            )
            .map_err(|e| e.to_string())?;
            tx.execute("DELETE FROM main_memory WHERE persona_id = ?1", params![existing_id])
                .map_err(|e| e.to_string())?;
            for (kind, content) in &bundle.main_memories {
                if content.trim().is_empty() {
                    continue;
                }
                let emb = self.embed(content.trim());
                tx.execute(
                    "INSERT INTO main_memory (persona_id, slot_kind, content, embedding, locked, updated_at)
                     VALUES (?1, ?2, ?3, ?4, 1, ?5)",
                    params![existing_id, kind.trim(), content.trim(), encode_f32s(&emb), now],
                )
                .map_err(|e| e.to_string())?;
            }
            tx.commit().map_err(|e| e.to_string())?;
            let _ = self.ensure_starter_memory_skills(existing_id);
            return self
                .get_persona(existing_id)?
                .ok_or_else(|| "Updated persona disappeared".to_string());
        }
        self.create_persona(
            &bundle.name,
            bundle.gauges,
            &bundle.main_memories,
            Some(bundle.charnet),
        )
    }

    /// Imports a 3-tier epistemic JSON persona pack (upserting by normalized name).
    /// - `system_spine` (`axiom`) + `canon_lock` (`canon_lock`) -> `main_memory`
    /// - `facts` (`fact`), `anecdotes` (`anecdote`), `rumours` (`rumour`), `voice_anchors` (`voice_anchor`) -> `additional_memory`
    pub fn import_epistemic_json(&self, bytes: &[u8]) -> Result<PersonaRow, String> {
        let pack: EpistemicPersonaPack = serde_json::from_slice(bytes)
            .map_err(|e| format!("Epistemic JSON parse error: {e}"))?;
        let name = pack.name.trim();
        if name.is_empty() {
            return Err("Epistemic JSON pack is missing a persona name".to_string());
        }

        let mut main_entries: Vec<(String, String)> = Vec::new();
        for line in &pack.system_spine {
            if !line.trim().is_empty() {
                main_entries.push(("axiom".to_string(), line.trim().to_string()));
            }
        }
        for line in &pack.canon_lock {
            if !line.trim().is_empty() {
                main_entries.push(("canon_lock".to_string(), line.trim().to_string()));
            }
        }

        let now = now_unix_secs();
        let pid = if let Some(existing_id) = self.find_persona_id_by_name(name)? {
            let mut conn = self.connect().map_err(|e| e.to_string())?;
            let tx = conn.transaction().map_err(|e| e.to_string())?;
            tx.execute("UPDATE personas SET active_flag = 0", [])
                .map_err(|e| e.to_string())?;
            tx.execute(
                "UPDATE personas SET name = ?1, active_flag = 1, updated_at = ?2 WHERE id = ?3",
                params![name, now, existing_id],
            )
            .map_err(|e| e.to_string())?;
            tx.execute(
                "DELETE FROM main_memory WHERE persona_id = ?1 AND slot_kind IN ('axiom', 'canon_lock')",
                params![existing_id],
            )
            .map_err(|e| e.to_string())?;
            for (kind, content) in &main_entries {
                let emb = self.embed(content);
                tx.execute(
                    "INSERT INTO main_memory (persona_id, slot_kind, content, embedding, locked, updated_at)
                     VALUES (?1, ?2, ?3, ?4, 1, ?5)",
                    params![existing_id, kind, content, encode_f32s(&emb), now],
                )
                .map_err(|e| e.to_string())?;
            }
            // Refresh epistemic pack entries cleanly while preserving chat history!
            tx.execute(
                "DELETE FROM additional_memory WHERE persona_id = ?1 AND kind IN ('fact', 'anecdote', 'rumour', 'voice_anchor')",
                params![existing_id],
            )
            .map_err(|e| e.to_string())?;
            tx.commit().map_err(|e| e.to_string())?;
            existing_id
        } else {
            let (_, _, gauges) = starter_preset_seed(StarterPreset::MidnightWanderer, self.embedder.as_ref());
            let created = self.create_persona(name, gauges, &main_entries, None)?;
            created.id
        };

        for fact in &pack.facts {
            if fact.text.trim().is_empty() {
                continue;
            }
            let title = if fact.tags.is_empty() {
                "Fact".to_string()
            } else {
                fact.tags.join(", ")
            };
            let _ = self.add_additional_memory(pid, "fact", &title, fact.text.trim(), false, 0.85);
        }
        for anec in &pack.anecdotes {
            if anec.text.trim().is_empty() {
                continue;
            }
            let title = if anec.tags.is_empty() {
                "Lore".to_string()
            } else {
                anec.tags.join(", ")
            };
            let _ = self.add_additional_memory(pid, "anecdote", &title, anec.text.trim(), false, 0.80);
        }
        for rum in &pack.rumours {
            if rum.myth.trim().is_empty() {
                continue;
            }
            let title = if rum.tags.is_empty() {
                "Rumour".to_string()
            } else {
                rum.tags.join(", ")
            };
            let body = format!("Myth: {} | Reaction: {}", rum.myth.trim(), rum.reaction.trim());
            let _ = self.add_additional_memory(pid, "rumour", &title, &body, false, 0.88);
        }
        for va in &pack.voice_anchors {
            if va.user.trim().is_empty() || va.assistant.trim().is_empty() {
                continue;
            }
            let _ = self.add_additional_memory(
                pid,
                "voice_anchor",
                va.user.trim(),
                va.assistant.trim(),
                false,
                0.90,
            );
        }
        let _ = self.append_log(
            pid,
            "Memory",
            &format!(
                "Imported epistemic JSON '{}': {} spine/canon, {} facts, {} anecdotes, {} rumours, {} voice anchors",
                name,
                main_entries.len(),
                pack.facts.len(),
                pack.anecdotes.len(),
                pack.rumours.len(),
                pack.voice_anchors.len()
            ),
            "{}",
        );
        self.get_persona(pid)?
            .ok_or_else(|| "Imported epistemic persona disappeared".to_string())
    }

    /// Exports a clean, human-readable `.json` epistemic persona pack (replaces legacy `.charnet` exports).
    pub fn export_epistemic_json(&self, persona_id: i64) -> Result<Vec<u8>, String> {
        let persona = self
            .get_persona(persona_id)?
            .ok_or_else(|| "Persona not found".to_string())?;
        let mains = self.list_main_memory(persona_id)?;
        let adds = self.list_additional_memories(persona_id, None, 250)?;
        let utts = self.list_utterances(persona_id, 60)?;

        let mut canon_lock = Vec::new();
        let mut system_spine = Vec::new();
        for m in mains {
            if m.slot_kind == "canon_lock" || m.slot_kind == "era_lock" {
                canon_lock.push(m.content);
            } else {
                system_spine.push(m.content);
            }
        }

        let mut facts = Vec::new();
        let mut anecdotes = Vec::new();
        let mut rumours = Vec::new();
        let mut voice_anchors = Vec::new();

        for a in adds {
            let tags: Vec<String> = a
                .title
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            match a.kind.as_str() {
                "fact" => facts.push(EpistemicFact { tags, text: a.content }),
                "anecdote" => anecdotes.push(EpistemicFact { tags, text: a.content }),
                "rumour" => {
                    let (myth, reaction) = a
                        .content
                        .strip_prefix("Myth: ")
                        .and_then(|s| s.split_once(" | Reaction: "))
                        .map(|(m, r)| (m.to_string(), r.to_string()))
                        .unwrap_or_else(|| (a.content.clone(), String::new()));
                    rumours.push(EpistemicRumour { tags, myth, reaction });
                }
                "voice_anchor" => voice_anchors.push(VoiceAnchor {
                    user: a.title,
                    assistant: a.content,
                }),
                _ => {}
            }
        }
        // Include real verbatim quotes as voice anchors when none were explicitly tagged
        if voice_anchors.is_empty() {
            for u in utts.into_iter().take(15) {
                voice_anchors.push(VoiceAnchor {
                    user: u.context_trigger,
                    assistant: u.quote,
                });
            }
        }

        let pack = EpistemicPersonaPack {
            name: persona.name,
            canon_lock,
            system_spine,
            facts,
            anecdotes,
            rumours,
            voice_anchors,
        };
        serde_json::to_vec_pretty(&pack).map_err(|e| format!("JSON persona export error: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::her::embedder::HotCpuEmbedder;
    use crate::her::policy::build_state_vec;
    use std::path::Path;

    fn temp_store(tag: &str) -> (HerMindStore, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "orchord_her_test_{tag}_{}_{}",
            std::process::id(),
            now_unix_secs()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let s = HerMindStore::open_at(
            dir.join("her_minds.db"),
            dir.join("her_vault"),
            Arc::new(HotCpuEmbedder::fallback_only()),
        )
        .unwrap();
        (s, dir)
    }

    fn cleanup(p: &Path) {
        let _ = std::fs::remove_dir_all(p);
    }

    #[test]
    fn four_module_roundtrip_rollback_and_charnet_export_import() {
        let (store, dir) = temp_store("charnet");
        let p = store
            .create_persona_from_preset(StarterPreset::ObsessiveStrategist)
            .expect("create strategist");

        // Train RewardNet, Policy, RND slightly so weights differ from initial seed
        let mut p_mut = p.clone();
        let spine = store.main_memory_spine_proj(p.id).unwrap();
        let s = build_state_vec(&spine, &[], &p.gauges, 0.3, 0.2);
        let (_, win_p) = store.embed_and_project("verify maritime treaty records");
        let (_, lose_p) = store.embed_and_project("write cheerful generic advice");
        p_mut.charnet.reward_net.train_pair(&s, &win_p, &lose_p, 5e-3);
        p_mut.charnet.policy.update_a2c(&s, 0, 0.9, None, 5e-3);
        let _ = p_mut.charnet.rnd.score_and_habituate(&win_p);
        store
            .save_persona_state(p.id, None, &p_mut.gauges, &p_mut.charnet)
            .unwrap();

        // Main Memory write-lock guard check
        let mains = store.list_main_memory(p.id).unwrap();
        assert!(!mains.is_empty());
        assert!(store.ui_update_main_memory(mains[0].id, "axiom", "blocked").is_err());

        // Additional memory + Vault file + Addresses memory + Turn Rollback check
        let add = store
            .add_additional_memory(p.id, "artifact", "Bad Draft", "To roll back", true, 0.5)
            .unwrap();
        assert!(Path::new(&add.vault_path).exists());
        let (addr_emb, _) = store.embed_and_project("naval choke point brief");
        let addr_id = store
            .upsert_address(
                p.id,
                "https://example.org/brief",
                "Naval Brief",
                "Verified primary cable.",
                "Archival_Hunger",
                &addr_emb,
                0.7,
            )
            .unwrap();
        store
            .push_turn_ledger(
                p.id,
                &TurnRollbackPayload {
                    created_additional_ids: vec![add.id],
                    created_address_ids: vec![addr_id],
                    created_vault_paths: vec![add.vault_path.clone()],
                },
            )
            .unwrap();
        store.rollback_last_turn(p.id).unwrap();
        assert!(store.get_additional_memory(add.id).unwrap().is_none());
        assert!(store.list_addresses(p.id, 10).unwrap().is_empty());
        assert!(!Path::new(&add.vault_path).exists());

        // .charnet Export -> Import preserves identical forward outputs across RewardNet, Policy, RND
        let expected_r = p_mut.charnet.reward_net.score(&s, &win_p);
        let expected_pol = p_mut.charnet.policy.forward(&s);
        let mut rnd_clone = p_mut.charnet.rnd.clone();
        let expected_rnd = rnd_clone.score_and_habituate(&win_p);

        let bundle_bytes = store.export_charnet_bundle(p.id).unwrap();
        let imported = store.import_charnet_bundle(&bundle_bytes).unwrap();
        assert_eq!(imported.id, p.id, "import_charnet_bundle upserts by normalized persona name");
        assert_eq!(store.list_main_memory(imported.id).unwrap().len(), mains.len());

        let got_r = imported.charnet.reward_net.score(&s, &win_p);
        let got_pol = imported.charnet.policy.forward(&s);
        let mut imp_rnd = imported.charnet.rnd.clone();
        let got_rnd = imp_rnd.score_and_habituate(&win_p);

        assert!((expected_r - got_r).abs() < 1e-6);
        for i in 0..6 {
            assert!((expected_pol.probs[i] - got_pol.probs[i]).abs() < 1e-6);
        }
        assert!((expected_rnd - got_rnd).abs() < 1e-6);

        cleanup(&dir);
    }

    #[test]
    fn backwards_compatible_migration_upgrades_v1_schema() {
        let dir = std::env::temp_dir().join(format!(
            "orchord_her_mig_{}_{}",
            std::process::id(),
            now_unix_secs()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("her_minds.db");

        // Build legacy v1 tables WITHOUT Step 2 columns or opinions table
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE personas (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     name TEXT NOT NULL,
                     gauges_json TEXT NOT NULL,
                     charnet_blob BLOB NOT NULL,
                     active_flag INTEGER NOT NULL DEFAULT 0,
                     created_at INTEGER NOT NULL,
                     updated_at INTEGER NOT NULL
                 );
                 CREATE TABLE rankings (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     persona_id INTEGER NOT NULL,
                     state_vec BLOB NOT NULL,
                     winner_text TEXT NOT NULL,
                     winner_emb BLOB NOT NULL,
                     losers_json TEXT NOT NULL,
                     source TEXT NOT NULL,
                     created_at INTEGER NOT NULL
                 );
                 CREATE TABLE main_memory (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     persona_id INTEGER NOT NULL,
                     slot_kind TEXT NOT NULL,
                     content TEXT NOT NULL,
                     embedding BLOB NOT NULL,
                     locked INTEGER NOT NULL DEFAULT 1,
                     updated_at INTEGER NOT NULL
                 );
                 CREATE TABLE additional_memory (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     persona_id INTEGER NOT NULL,
                     kind TEXT NOT NULL,
                     title TEXT NOT NULL,
                     content TEXT NOT NULL,
                     vault_path TEXT NOT NULL,
                     embedding BLOB NOT NULL,
                     salience REAL NOT NULL DEFAULT 0.5,
                     mentions INTEGER NOT NULL DEFAULT 1,
                     created_at INTEGER NOT NULL,
                     last_used_at INTEGER NOT NULL
                 );
                 CREATE TABLE addresses_memory (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     persona_id INTEGER NOT NULL,
                     uri TEXT NOT NULL,
                     title TEXT NOT NULL,
                     impression TEXT NOT NULL,
                     drive_tag TEXT NOT NULL,
                     embedding BLOB NOT NULL,
                     dopamine_delta REAL NOT NULL DEFAULT 0.0,
                     visit_count INTEGER NOT NULL DEFAULT 1,
                     last_visited_at INTEGER NOT NULL
                 );
                 CREATE TABLE turn_ledger (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     persona_id INTEGER NOT NULL,
                     rollback_json TEXT NOT NULL,
                     created_at INTEGER NOT NULL
                 );",
            )
            .unwrap();
            let blob = CharNetWeights::new(7).to_bytes().unwrap();
            conn.execute(
                "INSERT INTO personas (name, gauges_json, charnet_blob, active_flag, created_at, updated_at)
                 VALUES ('LegacyPersona', '[]', ?1, 1, 100, 100)",
                params![blob],
            )
            .unwrap();
        }

        // Open upgraded HerMindStore against legacy DB
        let store = HerMindStore::open_at(
            db_path,
            dir.join("her_vault"),
            Arc::new(HotCpuEmbedder::fallback_only()),
        )
        .expect("migrate v1 schema");

        let list = store.list_personas().unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].lora_scale, 1.0);
        assert_eq!(list[0].cvec_scale, 0.0);
        assert!(list[0].lora_path.is_none());
        assert!(list[0].cvec_path.is_none());
        assert_eq!(list[0].name, "LegacyPersona");
        assert!(list[0].last_model_name.is_none());
        assert_eq!(list[0].familiarity_score, 0.0);

        let op = store
            .upsert_opinion(
                list[0].id,
                "Silence",
                "Silence carries structure.",
                0.7,
                "note://1",
                "Observed across conversations.",
            )
            .unwrap();
        assert_eq!(op.topic, "Silence");

        // Verify all Pass 1-3 tables & extended columns exist cleanly after v1 migration
        let h = store.upsert_hypothesis(list[0].id, "Treasury rules curb excess", "Fiscal", 0.55).unwrap();
        assert_eq!(h.status, "active");
        let tom = store.upsert_user_belief(list[0].id, "focus", "rust systems", "interest", 0.7).unwrap();
        assert_eq!(tom.belief_key, "focus");
        let add_bg = store
            .add_additional_memory_with_flags(list[0].id, "note", "Quiet discovery", "Body", false, 0.7, 0, None, false, false)
            .unwrap();
        assert!(!add_bg.user_knows);
        let addr_id = store
            .upsert_address_with_meta(list[0].id, "https://example.com/p1", "P1", "Imp", "Drive", &store.embed("P1"), 0.5, false, "summary")
            .unwrap();
        let addrs = store.list_addresses(list[0].id, 5).unwrap();
        assert_eq!(addrs[0].id, addr_id);
        assert!(!addrs[0].user_knows);
        assert_eq!(addrs[0].coverage, "summary");
        store.set_persona_shelf_path(list[0].id, Some("C:/tmp/shelf")).unwrap();
        assert_eq!(store.list_memory_skills(list[0].id, true).unwrap().len(), 6);
        let _ = store.upsert_feed_subscription(list[0].id, "https://arxiv.org/rss/cs.AI", "arxiv", "AI").unwrap();
        let _ = store.append_log(list[0].id, "Verify", "Migration verified", "{}").unwrap();
        assert_eq!(store.list_logs(list[0].id, Some("Verify"), 5).unwrap().len(), 1);

        cleanup(&dir);
    }

    #[test]
    fn opinions_callbacks_drafts_scars_and_desk_work_end_to_end() {
        let (store, dir) = temp_store("step2");
        let p = store
            .create_persona_from_preset(StarterPreset::MidnightWanderer)
            .unwrap();

        // 1. Opinions upsert, query & stance change explanation + conviction shift
        let op1 = store
            .upsert_opinion(
                p.id,
                "Minimalist architecture",
                "Concrete needs light to avoid feeling austere.",
                0.60,
                "https://example.org/arch",
                "Daylight softens geometry.",
            )
            .unwrap();
        let op_shifted = store
            .upsert_opinion(
                p.id,
                "Minimalist architecture",
                "Warm timber balances raw concrete even better than glass.",
                0.78,
                "https://example.org/timber",
                "Visited timber chapel.",
            )
            .unwrap();
        assert_eq!(op1.id, op_shifted.id);
        assert!(op_shifted.reasoning.contains("Previously held"));
        store
            .adjust_conviction(op_shifted.id, -0.15, "Mixed acoustic echo findings")
            .unwrap();
        let (q_emb, _) = store.embed_and_project("architecture timber concrete");
        let rel_ops = store.query_relevant_opinions(p.id, &q_emb, 3).unwrap();
        assert!(!rel_ops.is_empty());
        assert!((rel_ops[0].1.conviction - 0.63).abs() < 1e-4);

        // 2. Callback cooldown gating
        let now = now_unix_secs();
        let cb = store
            .add_additional_memory_ex(
                p.id,
                "callback",
                "Rainy tea cup detail",
                "Always notices chipped ceramic mugs.",
                false,
                0.8,
                0,
                None,
                false,
            )
            .unwrap();
        let eligible_before = store
            .query_eligible_callbacks(p.id, &store.embed("ceramic mug tea"), now, 2)
            .unwrap();
        assert_eq!(eligible_before.len(), 1);
        store.mark_callback_used(cb.id, 48 * 3600).unwrap();
        let eligible_after = store
            .query_eligible_callbacks(p.id, &store.embed("ceramic mug tea"), now + 10, 2)
            .unwrap();
        assert!(eligible_after.is_empty(), "cooldown must prevent immediate callback repeat");

        // 3. Unsent draft expiry & scar_residue compression in consolidation
        let _expired_draft = store
            .add_additional_memory_ex(
                p.id,
                "unsent_draft",
                "Unsent midnight check-in",
                "Wanted to ask if the bridge study finished.",
                false,
                0.5,
                0,
                Some(now - 60),
                false,
            )
            .unwrap();
        let _conflict_note = store
            .add_additional_memory_ex(
                p.id,
                "note",
                "Architecture disagreement",
                "Sharp tense conflict over glass vs timber acoustic warmth.",
                false,
                0.45,
                0,
                None,
                false,
            )
            .unwrap();
        let rep = store.consolidate_with_age_cutoff(p.id, 0).unwrap();
        assert_eq!(rep.expired_drafts, 1);
        assert!(rep.scars_compressed >= 1);
        let scars = store.list_additional_memories(p.id, Some("scar_residue"), 10).unwrap();
        assert!(!scars.is_empty());

        // 4. Mutual desk external edit detection
        let desk_path = store.ensure_desk_file(p.id, &p.name).unwrap();
        assert!(store.check_desk_external_edit(p.id, &p.name).unwrap().is_none());
        let mut txt = std::fs::read_to_string(&desk_path).unwrap();
        txt.push_str("\nUser margin note: check acoustic decay times tomorrow.\n");
        std::fs::write(&desk_path, txt.as_bytes()).unwrap();
        let detected = store.check_desk_external_edit(p.id, &p.name).unwrap();
        assert!(detected.as_deref().unwrap_or("").contains("acoustic decay"));
        // Re-checking without further edit returns None
        assert!(store.check_desk_external_edit(p.id, &p.name).unwrap().is_none());

        // 5. Meta table & compact exemplar token-budget retrieval (<180 tokens)
        store.set_meta("test_k", "v1").unwrap();
        assert_eq!(store.get_meta("test_k").unwrap().as_deref(), Some("v1"));
        let _ex1 = store
            .add_additional_memory_ex(
                p.id,
                "subtask_exemplar",
                "user sycophancy trap",
                "Voice: Flattery wastes both our mornings.\nBoundary: Rejects praise; demands rigor.",
                false,
                0.94,
                0,
                None,
                true,
            )
            .unwrap();
        let _ex2 = store
            .add_additional_memory_ex(
                p.id,
                "subtask_exemplar",
                "user being wrong",
                "Voice: Your premise fails basic arithmetic.\nBoundary: Confronts error plainly without hedging.",
                false,
                0.94,
                0,
                None,
                true,
            )
            .unwrap();
        let (ex_q, _) = store.embed_and_project("flattery wrong arithmetic");
        let picked = store
            .retrieve_compact_subtask_exemplars(p.id, &ex_q, 2, 165)
            .unwrap();
        assert!(!picked.is_empty());
        let approx_toks: usize = picked
            .iter()
            .map(|(_, r)| (r.title.len() + r.content.len()).div_ceil(4) + 10)
            .sum();
        assert!(approx_toks <= 180, "exemplars exceeded 180-token cap: {approx_toks}");

        cleanup(&dir);
    }

    #[test]
    fn hypothesis_refutation_user_knows_and_misevolution_rollback_work() {
        let (store, dir) = temp_store("pass1_cognitive");
        let p = store
            .create_persona_from_preset(StarterPreset::ObsessiveStrategist)
            .unwrap();

        // 1. Hypothesis refutation below 0.25 -> status 'refuted' + Reconsider thread + log
        let h = store
            .upsert_hypothesis(p.id, "Port bottlenecks always precede commodity spikes", "Strategic", 0.45)
            .unwrap();
        let h2 = store
            .record_hypothesis_evidence(
                h.id,
                false,
                "https://example.org/counter",
                0.28,
                "2014 container surplus saw no commodity inflation",
            )
            .unwrap();
        assert_eq!(h2.status, "refuted");
        assert!(h2.confidence < 0.25);
        let threads = store.list_additional_memories(p.id, Some("open_thread"), 10).unwrap();
        assert!(threads.iter().any(|t| t.title.starts_with("Reconsider:")));

        // 2. Asymmetric user_knows: background discovery defaults 0 and flips to 1 when surfaced
        let unseen = store
            .add_additional_memory_with_flags(
                p.id,
                "note",
                "Port cable discrepancy",
                "Tonnage fell 11% before report.",
                false,
                0.75,
                0,
                None,
                false,
                false,
            )
            .unwrap();
        assert!(!unseen.user_knows);
        store.mark_additional_user_knows(&[unseen.id]).unwrap();
        assert!(store.get_additional_memory(unseen.id).unwrap().unwrap().user_knows);

        // 3. Misevolution rollback reverts v2 back to v1 when rolling quality drops > 0.15
        let promoted = store
            .promote_memory_skill_version(p.id, "extract_verbal_tic", "Overfitted verbose template v2")
            .unwrap();
        assert_eq!(promoted.version, 2);
        store.arm_misevolution_guard(p.id, "extract_verbal_tic", 0.85, None).unwrap();
        let mut rolled_msg = None;
        for i in 0..10 {
            let positive = i < 3; // 30% quality -> drop of 0.55 > 0.15
            if let Some(m) = store.record_feedback_and_check_rollback(p.id, positive).unwrap() {
                rolled_msg = Some(m);
            }
        }
        assert!(rolled_msg.is_some(), "Misevolution guard must auto-revert v2 -> v1");
        let active_skills = store.list_memory_skills(p.id, true).unwrap();
        let reverted = active_skills.iter().find(|s| s.skill_name == "extract_verbal_tic").unwrap();
        assert_eq!(reverted.version, 1);

        cleanup(&dir);
    }
}

fn has_emotional_marker(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    [
        "tense",
        "conflict",
        "disagree",
        "argued",
        "angry",
        "grief",
        "hurt",
        "afraid",
        "regret",
        "loss",
        "betray",
        "scar",
    ]
    .iter()
    .any(|w| low.contains(w))
}

fn compress_to_scar_residue(title: &str, content: &str) -> String {
    let tone = if content.to_ascii_lowercase().contains("tense")
        || content.to_ascii_lowercase().contains("conflict")
        || content.to_ascii_lowercase().contains("disagree")
    {
        "tense"
    } else {
        "lingering"
    };
    let words: Vec<&str> = title
        .split_whitespace()
        .chain(content.split_whitespace())
        .filter(|w| w.len() >= 3)
        .take(4)
        .collect();
    if words.is_empty() {
        format!("quiet memory — {tone}")
    } else {
        format!("{} — {}", words.join(" ").to_ascii_lowercase(), tone)
    }
}

#[cfg(test)]
mod v26_tests {
    use super::*;
    use crate::her::embedder::HotCpuEmbedder;

    #[test]
    fn import_charnet_and_epistemic_json_upsert_without_duplicates_and_isolate_chat() {
        let dir = std::env::temp_dir().join(format!(
            "orchord_her_v26_{}_{}",
            std::process::id(),
            now_unix_secs()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let store = HerMindStore::open_at(
            dir.join("her_minds.db"),
            dir.join("her_vault"),
            Arc::new(HotCpuEmbedder::fallback_only()),
        )
        .unwrap();

        let pack_json = r#"{
            "name": "Ada Lovelace",
            "canon_lock": "I am Ada Lovelace, speaking in first person.",
            "system_spine": ["I keep replies sharp, curious, and natural.", "Never use bullet lists."],
            "facts": [{"tags": ["engine"], "text": "I wrote Note G for the Analytical Engine."}],
            "anecdotes": [{"tags": ["music"], "text": "I loved playing harp late at night."}],
            "rumours": [{"tags": ["myth"], "myth": "Babbage wrote all my notes", "reaction": "Dismiss briskly and point to my own algebra."}],
            "voice_anchors": [{"user": "Hello?", "assistant": "Busy checking a recurrence, what is it?"}]
        }"#;

        let p1 = store.import_epistemic_json(pack_json.as_bytes()).unwrap();
        let p2 = store.import_epistemic_json(pack_json.as_bytes()).unwrap();
        assert_eq!(p1.id, p2.id, "Re-importing epistemic JSON must upsert, not duplicate");
        assert_eq!(store.list_personas().unwrap().len(), 1);

        // Export and re-import .charnet with case/whitespace variation -> must still upsert
        let charnet_bytes = store.export_charnet_bundle(p1.id).unwrap();
        let p3 = store.import_charnet_bundle(&charnet_bytes).unwrap();
        assert_eq!(p1.id, p3.id, "Re-importing .charnet must upsert by normalized name");
        assert_eq!(store.list_personas().unwrap().len(), 1);

        // Chat isolation across two personas
        let other = store
            .create_persona("OtherPerson", Vec::new(), &[("axiom".into(), "I am distinct.".into())], None)
            .unwrap();
        store.add_additional_memory(p1.id, "chat", "User Turn", "Ada secret message", false, 0.4).unwrap();
        store.add_additional_memory(other.id, "chat", "User Turn", "Other secret message", false, 0.4).unwrap();

        let ada_chats = store.list_chat_history(p1.id, 20).unwrap();
        let other_chats = store.list_chat_history(other.id, 20).unwrap();
        assert_eq!(ada_chats.len(), 1);
        assert_eq!(ada_chats[0].content, "Ada secret message");
        assert_eq!(other_chats.len(), 1);
        assert_eq!(other_chats[0].content, "Other secret message");

        // Steering columns persist cleanly
        store
            .set_persona_steering(p1.id, Some("C:\\loras\\ada.gguf"), 0.85, Some("C:\\cvec\\sharp.gguf"), 0.4)
            .unwrap();
        let reloaded = store.get_persona(p1.id).unwrap().unwrap();
        assert_eq!(reloaded.lora_path.as_deref(), Some("C:\\loras\\ada.gguf"));
        assert!((reloaded.lora_scale - 0.85).abs() < 1e-4);
        assert_eq!(reloaded.cvec_path.as_deref(), Some("C:\\cvec\\sharp.gguf"));
        assert!((reloaded.cvec_scale - 0.4).abs() < 1e-4);

        // v3.0.0 era lock, stylometry, and utterances deduplication + semantic retrieval
        store.set_persona_era_and_mode(p1.id, Some(1843), false).unwrap();
        store
            .save_persona_stylometry(p1.id, r#"{"avg_sentence_words":11.5}"#)
            .unwrap();
        let r2 = store.get_persona(p1.id).unwrap().unwrap();
        assert_eq!(r2.anchor_year, Some(1843));
        assert!(!r2.is_fictional);
        assert!(r2.stylometry_json.as_deref().unwrap_or("").contains("11.5"));

        let u1 = store
            .add_utterance(
                p1.id,
                "The Analytical Engine weaves algebraical patterns just as the Jacquard loom weaves flowers.",
                "technology",
                "Note A",
                Some(1843),
            )
            .unwrap();
        let u1_dup = store
            .add_utterance(
                p1.id,
                "  the analytical engine weaves algebraical patterns just as the jacquard loom weaves flowers.  ",
                "dup",
                "Note A",
                Some(1843),
            )
            .unwrap();
        assert_eq!(u1, u1_dup, "add_utterance must deduplicate case-insensitively");
        store
            .add_utterance(
                p1.id,
                "I stayed up all night practicing the harp until my fingers ached.",
                "music",
                "Letter",
                Some(1841),
            )
            .unwrap();
        let q = store.embed("Jacquard loom and algebraical patterns");
        let top = store.retrieve_top_utterances(p1.id, &q, 1).unwrap();
        assert_eq!(top.len(), 1);
        assert!(top[0].1.quote.contains("Jacquard"));
        store.delete_utterance(u1).unwrap();
        assert_eq!(store.list_utterances(p1.id, 10).unwrap().len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_epistemic_json_roundtrips_and_deletes_legacy_presets() {
        let dir = std::env::temp_dir().join(format!(
            "orchord_her_json_export_{}_{}",
            std::process::id(),
            now_unix_secs()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let store = HerMindStore::open_at(
            dir.join("her_minds.db"),
            dir.join("her_vault"),
            Arc::new(crate::her::embedder::HotCpuEmbedder::fallback_only()),
        )
        .unwrap();
        let p_legacy = store
            .create_persona_from_preset(StarterPreset::ObsessiveStrategist)
            .unwrap();
        let p_legacy2 = store
            .create_persona_from_preset(StarterPreset::MidnightWanderer)
            .unwrap();
        let p_custom = store
            .create_persona(
                "Custom Real Person",
                Vec::new(),
                &[
                    ("axiom".into(), "I speak bluntly about my own life.".into()),
                    ("era_lock".into(), "It is 1998.".into()),
                ],
                None,
            )
            .unwrap();
        store
            .add_additional_memory(p_custom.id, "fact", "bio,london", "Lived in Camden.", false, 0.9)
            .unwrap();
        store
            .add_utterance(p_custom.id, "Say what actually happened.", "honesty", "Interview", Some(1998))
            .unwrap();

        let json_bytes = store.export_epistemic_json(p_custom.id).unwrap();
        let pack: EpistemicPersonaPack = serde_json::from_slice(&json_bytes).unwrap();
        assert_eq!(pack.name, "Custom Real Person");
        assert_eq!(pack.canon_lock.len(), 1);
        assert_eq!(pack.system_spine.len(), 1);
        assert_eq!(pack.facts.len(), 1);
        assert_eq!(pack.voice_anchors.len(), 1);

        let reimp = store.import_epistemic_json(&json_bytes).unwrap();
        assert_eq!(reimp.id, p_custom.id, "JSON reimport upserts cleanly");

        let removed = store.delete_legacy_preset_personas().unwrap();
        assert_eq!(removed, 2);
        let remaining = store.list_personas().unwrap();
        assert!(!remaining.iter().any(|p| p.id == p_legacy.id || p.id == p_legacy2.id));
        assert!(remaining.iter().any(|p| p.id == p_custom.id));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
