use crate::types::{ChatSession, ConversationSummaryRecord};
use rusqlite::{params, Connection};
use std::collections::{HashMap, HashSet};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchHitKind {
    Message,
    Summary,
}

#[derive(Debug, Clone)]
pub struct SearchHit {
    pub kind: SearchHitKind,
    pub chat_id: String,
    pub chat_title: String,
    pub msg_id: Option<u64>,
    pub summary_id: Option<String>,
    pub snippet: String,
}

pub struct FtsIndex {
    conn: Connection,
    chat_stamps: HashMap<String, i64>,
    summary_stamps: HashMap<String, i64>,
}

impl FtsIndex {
    pub fn open_default() -> Result<Self, String> {
        let path = crate::storage::app_data_dir().join("search_fts.db");
        Self::open_path(&path)
    }

    pub fn open_path(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let conn = Connection::open(path).map_err(|e| e.to_string())?;
        Self::init_conn(conn)
    }

    pub fn open_in_memory() -> Result<Self, String> {
        let conn = Connection::open_in_memory().map_err(|e| e.to_string())?;
        Self::init_conn(conn)
    }

    fn init_conn(conn: Connection) -> Result<Self, String> {
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             CREATE VIRTUAL TABLE IF NOT EXISTS fts_docs USING fts5(
                 doc_id UNINDEXED,
                 kind UNINDEXED,
                 chat_id UNINDEXED,
                 chat_title,
                 msg_id UNINDEXED,
                 summary_id UNINDEXED,
                 body,
                 tokenize='unicode61'
             );
             CREATE TABLE IF NOT EXISTS fts_meta (
                 doc_key TEXT PRIMARY KEY,
                 stamp INTEGER NOT NULL
             );",
        )
        .map_err(|e| e.to_string())?;

        let mut chat_stamps = HashMap::new();
        let mut summary_stamps = HashMap::new();
        {
            let mut stmt = conn
                .prepare("SELECT doc_key, stamp FROM fts_meta")
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
                })
                .map_err(|e| e.to_string())?;
            for row in rows.flatten() {
                if let Some(cid) = row.0.strip_prefix("chat:") {
                    chat_stamps.insert(cid.to_string(), row.1);
                } else if let Some(sid) = row.0.strip_prefix("summary:") {
                    summary_stamps.insert(sid.to_string(), row.1);
                }
            }
        }

        Ok(Self {
            conn,
            chat_stamps,
            summary_stamps,
        })
    }

    pub fn sync_chats(&mut self, chats: &[ChatSession]) -> Result<(), String> {
        let live_ids: HashSet<&str> = chats.iter().map(|c| c.id.as_str()).collect();
        let stale_ids: Vec<String> = self
            .chat_stamps
            .keys()
            .filter(|id| !live_ids.contains(id.as_str()))
            .cloned()
            .collect();

        let mut dirty_chats = Vec::new();
        for chat in chats {
            let stamp = compute_chat_stamp(chat);
            if self.chat_stamps.get(&chat.id).copied() != Some(stamp) {
                dirty_chats.push((chat, stamp));
            }
        }

        if stale_ids.is_empty() && dirty_chats.is_empty() {
            return Ok(());
        }

        let tx = self.conn.unchecked_transaction().map_err(|e| e.to_string())?;
        for cid in &stale_ids {
            tx.execute(
                "DELETE FROM fts_docs WHERE kind = 'msg' AND chat_id = ?1",
                params![cid],
            )
            .map_err(|e| e.to_string())?;
            let key = format!("chat:{cid}");
            tx.execute("DELETE FROM fts_meta WHERE doc_key = ?1", params![key])
                .map_err(|e| e.to_string())?;
            self.chat_stamps.remove(cid);
        }

        for (chat, stamp) in dirty_chats {
            tx.execute(
                "DELETE FROM fts_docs WHERE kind = 'msg' AND chat_id = ?1",
                params![chat.id],
            )
            .map_err(|e| e.to_string())?;

            {
                let mut ins = tx
                    .prepare_cached(
                        "INSERT INTO fts_docs (doc_id, kind, chat_id, chat_title, msg_id, summary_id, body)
                         VALUES (?1, 'msg', ?2, ?3, ?4, '', ?5)",
                    )
                    .map_err(|e| e.to_string())?;
                for msg in &chat.messages {
                    if let Some(ver) = msg.current()
                        && !ver.content.trim().is_empty()
                    {
                        let doc_id = format!("m:{}:{}", chat.id, msg.id);
                        ins.execute(params![
                            doc_id,
                            chat.id,
                            chat.title,
                            msg.id as i64,
                            ver.content
                        ])
                        .map_err(|e| e.to_string())?;
                    }
                }
            }

            let key = format!("chat:{}", chat.id);
            tx.execute(
                "INSERT INTO fts_meta (doc_key, stamp) VALUES (?1, ?2)
                 ON CONFLICT(doc_key) DO UPDATE SET stamp = excluded.stamp",
                params![key, stamp],
            )
            .map_err(|e| e.to_string())?;
            self.chat_stamps.insert(chat.id.clone(), stamp);
        }

        tx.commit().map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn sync_summaries(
        &mut self,
        summaries: &HashMap<String, ConversationSummaryRecord>,
        chats: &[ChatSession],
    ) -> Result<(), String> {
        let title_by_id: HashMap<&str, &str> = chats
            .iter()
            .map(|c| (c.id.as_str(), c.title.as_str()))
            .collect();

        let stale_ids: Vec<String> = self
            .summary_stamps
            .keys()
            .filter(|sid| !summaries.contains_key(*sid))
            .cloned()
            .collect();

        let mut dirty = Vec::new();
        for (sid, rec) in summaries {
            let stamp = rec.updated_at ^ (rec.content.len() as i64);
            if self.summary_stamps.get(sid).copied() != Some(stamp) {
                dirty.push((rec, stamp));
            }
        }

        if stale_ids.is_empty() && dirty.is_empty() {
            return Ok(());
        }

        let tx = self.conn.unchecked_transaction().map_err(|e| e.to_string())?;
        for sid in &stale_ids {
            tx.execute(
                "DELETE FROM fts_docs WHERE kind = 'summary' AND summary_id = ?1",
                params![sid],
            )
            .map_err(|e| e.to_string())?;
            let key = format!("summary:{sid}");
            tx.execute("DELETE FROM fts_meta WHERE doc_key = ?1", params![key])
                .map_err(|e| e.to_string())?;
            self.summary_stamps.remove(sid);
        }

        for (rec, stamp) in dirty {
            tx.execute(
                "DELETE FROM fts_docs WHERE kind = 'summary' AND summary_id = ?1",
                params![rec.summary_id],
            )
            .map_err(|e| e.to_string())?;
            let chat_title = title_by_id
                .get(rec.source_chat_id.as_str())
                .copied()
                .unwrap_or("Story Summary");
            if !rec.content.trim().is_empty() {
                let doc_id = format!("s:{}", rec.summary_id);
                tx.execute(
                    "INSERT INTO fts_docs (doc_id, kind, chat_id, chat_title, msg_id, summary_id, body)
                     VALUES (?1, 'summary', ?2, ?3, 0, ?4, ?5)",
                    params![
                        doc_id,
                        rec.source_chat_id,
                        chat_title,
                        rec.summary_id,
                        rec.content
                    ],
                )
                .map_err(|e| e.to_string())?;
            }
            let key = format!("summary:{}", rec.summary_id);
            tx.execute(
                "INSERT INTO fts_meta (doc_key, stamp) VALUES (?1, ?2)
                 ON CONFLICT(doc_key) DO UPDATE SET stamp = excluded.stamp",
                params![key, stamp],
            )
            .map_err(|e| e.to_string())?;
            self.summary_stamps.insert(rec.summary_id.clone(), stamp);
        }

        tx.commit().map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn search(&self, query: &str, limit: usize) -> Vec<SearchHit> {
        let Some(fts_query) = build_fts_query(query) else {
            return Vec::new();
        };
        let Ok(mut stmt) = self.conn.prepare(
            "SELECT kind, chat_id, chat_title, msg_id, summary_id,
                    snippet(fts_docs, 6, '[', ']', '...', 16)
             FROM fts_docs
             WHERE fts_docs MATCH ?1
             ORDER BY bm25(fts_docs)
             LIMIT ?2",
        ) else {
            return Vec::new();
        };
        let Ok(rows) = stmt.query_map(params![fts_query, limit as i64], |row| {
            let kind_str: String = row.get(0)?;
            let kind = if kind_str == "summary" {
                SearchHitKind::Summary
            } else {
                SearchHitKind::Message
            };
            let msg_id_raw: i64 = row.get(3)?;
            let summary_id_raw: String = row.get(4)?;
            Ok(SearchHit {
                kind,
                chat_id: row.get(1)?,
                chat_title: row.get(2)?,
                msg_id: (kind == SearchHitKind::Message && msg_id_raw > 0)
                    .then_some(msg_id_raw as u64),
                summary_id: (kind == SearchHitKind::Summary && !summary_id_raw.is_empty())
                    .then_some(summary_id_raw),
                snippet: row.get(5)?,
            })
        }) else {
            return Vec::new();
        };
        rows.flatten().collect()
    }
}

fn compute_chat_stamp(chat: &ChatSession) -> i64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    chat.title.hash(&mut h);
    chat.messages.len().hash(&mut h);
    for m in &chat.messages {
        m.id.hash(&mut h);
        m.selected_version.hash(&mut h);
        if let Some(v) = m.current() {
            v.content.len().hash(&mut h);
            v.created_at.hash(&mut h);
        }
    }
    h.finish() as i64
}

fn build_fts_query(raw: &str) -> Option<String> {
    let terms: Vec<String> = raw
        .split_whitespace()
        .map(|w| w.replace('"', "").trim().to_string())
        .filter(|w| !w.is_empty())
        .map(|w| format!("\"{w}\"*"))
        .collect();
    if terms.is_empty() {
        None
    } else {
        Some(terms.join(" AND "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ChatMessage, MessageVersion, Role, SummaryMode};

    #[test]
    fn fts_incremental_sync_and_search_messages_and_summaries() {
        let mut idx = FtsIndex::open_in_memory().expect("in-memory fts5");
        let mut chat = ChatSession::default();
        chat.id = "c1".into();
        chat.title = "Lantern Harbor".into();
        chat.messages.push(ChatMessage {
            id: 10,
            role: Role::User,
            versions: vec![MessageVersion {
                content: "Check the brass astrolabe near the northern seawall.".into(),
                reasoning: None,
                attachments: Vec::new(),
                tokens_per_sec: None,
                ttft_secs: None,
                gen_secs: None,
                stop_reason: None,
                created_at: 100,
            }],
            selected_version: 0,
        });
        let chats = vec![chat];
        idx.sync_chats(&chats).expect("sync chats");

        let mut summaries = HashMap::new();
        summaries.insert(
            "s1".to_string(),
            ConversationSummaryRecord {
                summary_id: "s1".into(),
                source_chat_id: "c1".into(),
                content: "Elena stowed the astrolabe inside the oak locker.".into(),
                version: 1,
                mode: SummaryMode::Balanced,
                target_summary_tokens: None,
                original_token_count: 200,
                summary_token_count: 50,
                tokenizer_source: "fallback".into(),
                created_at: 200,
                updated_at: 200,
                destination_chat_ids: Vec::new(),
                intermediate_chunk_summaries: Vec::new(),
                synthesis_passes: 1,
                completed: true,
                last_error: None,
            },
        );
        idx.sync_summaries(&summaries, &chats).expect("sync summaries");

        let hits = idx.search("astrolabe", 10);
        assert_eq!(hits.len(), 2);
        assert!(hits.iter().any(|h| h.kind == SearchHitKind::Message && h.msg_id == Some(10)));
        assert!(hits.iter().any(|h| h.kind == SearchHitKind::Summary && h.summary_id.as_deref() == Some("s1")));
    }
}
