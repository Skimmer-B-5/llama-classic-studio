//! Strict 4-Module SQLite Mind (`<app_data_dir>/her_minds.db`, WAL, `foreign_keys = ON`)
//! + `.md` Vault (`<app_data_dir>/her_vault/<persona_id>/`)
//! + Portable `.charnet` Export / Import Bundles + Atomic Turn Rollback.

use crate::her::drives::{starter_preset_seed, DriveGauge, StarterPreset};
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
    pub kind: String, // "note" | "open_thread" | "artifact" | "chat" | "callback" | "unsent_draft" | "scar_residue"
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
             );",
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

        Ok(store)
    }

    fn connect(&self) -> SqlResult<Connection> {
        let conn = Connection::open(&self.db_path)?;
        conn.busy_timeout(std::time::Duration::from_millis(5000))?;
        conn.execute_batch("PRAGMA foreign_keys = ON;")?;
        Ok(conn)
    }

    pub fn embedder_label(&self) -> &str {
        self.embedder.label()
    }

    pub fn persona_vault_dir(&self, persona_id: i64) -> PathBuf {
        self.vault_root.join(persona_id.to_string())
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
                        last_model_name, last_exit_tone, last_user_interaction_at, desk_file_hash, familiarity_score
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
                    last_model_name, last_exit_tone, last_user_interaction_at, desk_file_hash, familiarity_score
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
        })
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
            "INSERT INTO additional_memory (persona_id, kind, title, content, vault_path, embedding, salience, mentions, created_at, last_used_at, cooldown_until, expires_at, private)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 1, ?8, ?8, ?9, ?10, ?11)",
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
                if private { 1i64 } else { 0i64 }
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
            "SELECT id, persona_id, kind, title, content, vault_path, embedding, salience, mentions, created_at, last_used_at, cooldown_until, expires_at, private
             FROM additional_memory WHERE id = ?1",
            params![id],
            Self::map_additional,
        )
        .optional()
        .map_err(|e| e.to_string())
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
                    "SELECT id, persona_id, kind, title, content, vault_path, embedding, salience, mentions, created_at, last_used_at, cooldown_until, expires_at, private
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
                    "SELECT id, persona_id, kind, title, content, vault_path, embedding, salience, mentions, created_at, last_used_at, cooldown_until, expires_at, private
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
        })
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
            "SELECT id, persona_id, kind, title, content, vault_path, embedding, salience, mentions, created_at, last_used_at, cooldown_until, expires_at, private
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
        let conn = self.connect().map_err(|e| e.to_string())?;
        let existing: Option<(i64, i64, f32)> = conn
            .query_row(
                "SELECT id, visit_count, dopamine_delta FROM addresses_memory WHERE persona_id = ?1 AND lower(uri) = lower(?2) LIMIT 1",
                params![persona_id, uri.trim()],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()
            .map_err(|e| e.to_string())?;

        let now = now_unix_secs();
        if let Some((id, visits, prev_dop)) = existing {
            let merged = (prev_dop * 0.5 + dopamine_delta).clamp(-1.0, 2.0);
            conn.execute(
                "UPDATE addresses_memory SET title = ?1, impression = ?2, drive_tag = ?3, embedding = ?4, dopamine_delta = ?5, visit_count = ?6, last_visited_at = ?7 WHERE id = ?8",
                params![
                    title.trim(),
                    impression.trim(),
                    drive_tag.trim(),
                    encode_f32s(embedding),
                    merged,
                    visits.saturating_add(1),
                    now,
                    id
                ],
            )
            .map_err(|e| e.to_string())?;
            Ok(id)
        } else {
            conn.execute(
                "INSERT INTO addresses_memory (persona_id, uri, title, impression, drive_tag, embedding, dopamine_delta, visit_count, last_visited_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 1, ?8)",
                params![
                    persona_id,
                    uri.trim(),
                    title.trim(),
                    impression.trim(),
                    drive_tag.trim(),
                    encode_f32s(embedding),
                    dopamine_delta,
                    now
                ],
            )
            .map_err(|e| e.to_string())?;
            Ok(conn.last_insert_rowid())
        }
    }

    pub fn list_addresses(&self, persona_id: i64, limit: usize) -> Result<Vec<AddressMemoryRow>, String> {
        let conn = self.connect().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, persona_id, uri, title, impression, drive_tag, embedding, dopamine_delta, visit_count, last_visited_at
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
                "INSERT INTO additional_memory (persona_id, kind, title, content, vault_path, embedding, salience, mentions, created_at, last_used_at, cooldown_until, expires_at, private)
                 VALUES (?1, 'scar_residue', ?2, ?3, '', ?4, 0.42, 1, ?5, ?5, 0, NULL, 0)",
                params![persona_id, residue, format!("Residue from: {orig_title}"), encode_f32s(&r_emb), now],
            )
            .map_err(|e| e.to_string())?;
        }
        for id in expired_ids {
            tx.execute("DELETE FROM additional_memory WHERE id = ?1", params![id])
                .map_err(|e| e.to_string())?;
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(rep)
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
        self.create_persona(
            &bundle.name,
            bundle.gauges,
            &bundle.main_memories,
            Some(bundle.charnet),
        )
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
        assert_ne!(imported.id, p.id);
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
