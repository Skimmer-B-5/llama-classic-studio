use crate::theme;
use crate::types::{ChatSession, Role};
use chrono::Timelike;
use egui::{vec2, Align, Frame, Layout, RichText, ScrollArea, Stroke, Ui};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;

const MAX_TRACKED_WORDS: usize = 400;
const PRUNE_THRESHOLD_WORDS: usize = 650;
const MAX_TRACKED_PHRASES: usize = 220;
const PRUNE_THRESHOLD_PHRASES: usize = 360;
const STATS_EXTRACT_VERSION: u8 = 2;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PhraseCluster {
    pub display: String,
    pub total: u64,
    pub variants: BTreeMap<String, u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelUsageEntry {
    pub name: String,
    pub loads: u64,
    pub messages: u64,
    pub last_used_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct UserStatsMemory {
    pub total_active_secs: u64,
    pub session_count: u64,
    pub total_user_messages: u64,
    pub total_assistant_messages: u64,
    pub total_user_words: u64,
    pub total_assistant_words: u64,
    pub total_user_chars: u64,
    pub total_assistant_chars: u64,
    pub longest_user_msg_words: u64,
    pub longest_ai_msg_words: u64,
    pub user_questions_asked: u64,
    pub total_tokens_generated: u64,
    pub fastest_ai_tps: f32,
    pub tps_sum: f64,
    pub tps_samples: u64,
    pub total_summaries_created: u64,
    pub total_downloads_completed: u64,
    pub word_counts: HashMap<String, u64>,
    pub user_word_counts: HashMap<String, u64>,
    pub ai_word_counts: HashMap<String, u64>,
    pub user_phrase_buckets: HashMap<String, PhraseCluster>,
    pub ai_phrase_buckets: HashMap<String, PhraseCluster>,
    pub detected_speaker_names: HashSet<String>,
    pub stats_extract_version: u8,
    pub theme_counts: BTreeMap<String, u64>,
    pub activity_counts: BTreeMap<String, u64>,
    pub model_usage: BTreeMap<String, ModelUsageEntry>,
    pub hour_buckets: Vec<u64>,
    pub seeded_from_archive: bool,
    pub last_updated_at: i64,
}

impl Default for UserStatsMemory {
    fn default() -> Self {
        Self {
            total_active_secs: 0,
            session_count: 1,
            total_user_messages: 0,
            total_assistant_messages: 0,
            total_user_words: 0,
            total_assistant_words: 0,
            total_user_chars: 0,
            total_assistant_chars: 0,
            longest_user_msg_words: 0,
            longest_ai_msg_words: 0,
            user_questions_asked: 0,
            total_tokens_generated: 0,
            fastest_ai_tps: 0.0,
            tps_sum: 0.0,
            tps_samples: 0,
            total_summaries_created: 0,
            total_downloads_completed: 0,
            word_counts: HashMap::new(),
            user_word_counts: HashMap::new(),
            ai_word_counts: HashMap::new(),
            user_phrase_buckets: HashMap::new(),
            ai_phrase_buckets: HashMap::new(),
            detected_speaker_names: HashSet::new(),
            // Keep 0 in Default so serde(default) detects legacy v0/v1 JSON files and upgrades cleanly.
            stats_extract_version: 0,
            theme_counts: BTreeMap::new(),
            activity_counts: BTreeMap::new(),
            model_usage: BTreeMap::new(),
            hour_buckets: vec![0; 24],
            seeded_from_archive: false,
            last_updated_at: chrono::Utc::now().timestamp_millis(),
        }
    }
}

pub enum StatsAction {
    None,
    ResetStats,
}

fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "the"
            | "and"
            | "that"
            | "with"
            | "this"
            | "you"
            | "your"
            | "was"
            | "for"
            | "are"
            | "from"
            | "not"
            | "but"
            | "what"
            | "she"
            | "her"
            | "his"
            | "him"
            | "they"
            | "them"
            | "have"
            | "has"
            | "had"
            | "will"
            | "would"
            | "could"
            | "should"
            | "there"
            | "their"
            | "about"
            | "into"
            | "just"
            | "like"
            | "then"
            | "than"
            | "when"
            | "where"
            | "which"
            | "who"
            | "how"
            | "why"
            | "can"
            | "all"
            | "out"
            | "one"
            | "two"
            | "more"
            | "some"
            | "very"
            | "here"
            | "been"
            | "were"
            | "did"
            | "does"
            | "doing"
            | "said"
            | "says"
            | "over"
            | "only"
            | "also"
            | "back"
            | "down"
            | "near"
            | "upon"
            | "under"
            | "above"
            | "below"
            | "between"
            | "against"
            | "every"
            | "other"
            | "being"
            | "these"
            | "those"
            | "make"
            | "made"
            | "want"
            | "need"
            | "know"
            | "well"
            | "even"
            | "its"
            | "our"
            | "too"
            | "much"
            | "still"
            | "such"
            | "take"
            | "look"
            | "through"
            | "while"
            | "because"
            | "before"
            | "after"
            | "around"
            | "again"
            | "thing"
            | "things"
            | "really"
            | "going"
            | "let"
            | "get"
            | "got"
            | "don"
            | "didn"
            | "isn"
            | "wasn"
            | "aren"
            | "can't"
            | "won't"
            | "don't"
            | "doesn't"
            | "didn't"
            | "isn't"
            | "wasn't"
            | "weren't"
            | "aren't"
            | "couldn't"
            | "wouldn't"
            | "shouldn't"
            | "haven't"
            | "hasn't"
            | "hadn't"
            | "she's"
            | "he's"
            | "we're"
            | "they're"
            | "you've"
            | "i've"
            | "we've"
            | "they've"
            | "i'll"
            | "you'll"
            | "she'll"
            | "he'll"
            | "i'd"
            | "you'd"
            | "she'd"
            | "he'd"
            | "there's"
            | "here's"
            | "what's"
            | "who's"
            | "i'm"
            | "you're"
            | "it's"
            | "that's"
            | "now"
    )
}

fn classify_theme_keywords(lower: &str) -> Vec<&'static str> {
    let mut hits = Vec::new();
    let rules: [(&str, &[&str]); 8] = [
        (
            "Roleplay & Story",
            &[
                "roleplay", "whisper", "glances", "walks", "tavern", "castle", "kingdom",
                "princess", "knight", "magic", "sword", "chapter", "character", "narrate",
                "scene", "dialogue", "she ", "he ", "eyes", "smiled", "blushed", "kissed",
            ],
        ),
        (
            "Coding & Technical",
            &[
                "rust", "python", "cargo", "function", "struct", "error", "compile", "bug",
                "api", "json", "http", "sql", "async", "thread", "server", "debug", "git",
                "widget", "egui", "javascript", "typescript",
            ],
        ),
        (
            "Worldbuilding & Lore",
            &[
                "lore", "history", "empire", "prophecy", "chronicle", "realm", "guild",
                "magic system", "map", "faction", "artifact", "ritual", "galaxy", "planet",
            ],
        ),
        (
            "Romance & Relationships",
            &[
                "love", "kiss", "heart", "embrace", "confess", "couple", "promise",
                "feelings", "hold", "gentle", "date", "affection", "husband", "wife",
            ],
        ),
        (
            "Mystery & Suspense",
            &[
                "clue", "secret", "murder", "detect", "hidden", "locked", "spy",
                "betrayal", "conspiracy", "shadow", "evidence", "investigate",
            ],
        ),
        (
            "Action & Adventure",
            &[
                "battle", "attack", "escape", "chase", "blade", "explosion", "dragon",
                "quest", "mission", "shield", "ambush", "storm",
            ],
        ),
        (
            "Writing & Editing",
            &[
                "rewrite", "summary", "summarize", "essay", "tone", "prose", "draft",
                "paragraph", "style", "edit", "outline", "poem",
            ],
        ),
        (
            "Casual Q&A & Learning",
            &[
                "explain", "what is", "how do", "help me", "recommend", "idea", "think",
                "compare", "reason", "guide", "tutorial",
            ],
        ),
    ];

    for (theme_name, keywords) in rules {
        let mut count = 0u64;
        for kw in keywords {
            if lower.contains(kw) {
                count += 1;
            }
        }
        if count > 0 {
            hits.push(theme_name);
        }
    }
    if hits.is_empty() {
        hits.push("Casual Q&A & Learning");
    }
    hits
}

fn strip_speaker_prefix_line<'a>(
    line: &'a str,
    detected_speakers: &mut HashSet<String>,
) -> &'a str {
    let trimmed = line.trim_start();
    // Examine a short prefix at the start of the line for roleplay/dialogue labels like `Ram:` or `Geetanjali:`
    let bytes = trimmed.as_bytes();
    let max_scan = bytes.len().min(36);
    let mut colon_pos = None;
    for (idx, &b) in bytes[..max_scan].iter().enumerate() {
        if b == b':' {
            // Skip URL schemes (`http://`) and numeric timestamps (`12:30`)
            let next_b = bytes.get(idx + 1).copied();
            let prev_b = idx.checked_sub(1).and_then(|p| bytes.get(p)).copied();
            if next_b == Some(b'/')
                || (prev_b.is_some_and(|c| c.is_ascii_digit())
                    && next_b.is_some_and(|c| c.is_ascii_digit()))
            {
                break;
            }
            colon_pos = Some(idx);
            break;
        }
        if matches!(b, b'.' | b'!' | b'?' | b';' | b',' | b'\n') {
            break;
        }
    }

    let Some(cpos) = colon_pos else {
        return line;
    };
    let raw_label = trimmed[..cpos]
        .trim_matches(|c: char| {
            c.is_whitespace() || matches!(c, '*' | '_' | '[' | ']' | '"' | '\'' | '`' | '-' | '>')
        });
    if raw_label.is_empty() || raw_label.len() > 28 {
        return line;
    }

    let words: Vec<&str> = raw_label
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_ascii_alphabetic() && c != '\''))
        .filter(|w| !w.is_empty())
        .collect();
    if words.is_empty() || words.len() > 2 {
        return line;
    }
    if !words
        .iter()
        .all(|w| w.chars().all(|c| c.is_ascii_alphabetic() || c == '\''))
    {
        return line;
    }

    // Ignore structural document headers while recording character/speaker names for filtering.
    let first_lower = words[0].to_ascii_lowercase();
    let is_structural_label = matches!(
        first_lower.as_str(),
        "note" | "notes" | "warning" | "tip" | "summary" | "scene" | "setting" | "chapter" | "step" | "error"
    );
    if !is_structural_label {
        for w in &words {
            let lw = w.trim_matches('\'').to_ascii_lowercase();
            if lw.len() >= 2 && !is_stopword(&lw) {
                detected_speakers.insert(lw);
            }
        }
    }
    trimmed[cpos + 1..].trim_start()
}

fn clean_text_and_collect_speakers(
    text: &str,
    detected_speakers: &mut HashSet<String>,
) -> String {
    let mut out = String::with_capacity(text.len());
    for (idx, line) in text.lines().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(strip_speaker_prefix_line(line, detected_speakers));
    }
    out
}

fn is_phrase_glue(w: &str) -> bool {
    matches!(
        w,
        "the" | "and" | "or" | "of" | "in" | "on" | "at" | "to" | "by" | "for" | "with" | "from"
            | "into" | "onto" | "a" | "an" | "her" | "his" | "my" | "your" | "our" | "their"
    )
}

fn simple_stem(word: &str) -> String {
    let w = word.trim_matches('\'').to_ascii_lowercase();
    if w.len() <= 3 {
        return w;
    }
    let mut s = if let Some(stem) = w.strip_suffix("ies")
        && stem.len() >= 2
    {
        format!("{stem}y")
    } else if let Some(stem) = w.strip_suffix("ied")
        && stem.len() >= 2
    {
        format!("{stem}y")
    } else if let Some(stem) = w.strip_suffix("ing")
        && stem.len() >= 3
    {
        let b = stem.as_bytes();
        if b.len() >= 2 && b[b.len() - 1] == b[b.len() - 2] {
            stem[..stem.len() - 1].to_string()
        } else {
            stem.to_string()
        }
    } else if let Some(stem) = w.strip_suffix("ed")
        && stem.len() >= 3
    {
        let b = stem.as_bytes();
        if b.len() >= 2 && b[b.len() - 1] == b[b.len() - 2] {
            stem[..stem.len() - 1].to_string()
        } else {
            stem.to_string()
        }
    } else if let Some(stem) = w.strip_suffix("es")
        && stem.len() >= 3
    {
        stem.to_string()
    } else if w.ends_with('s') && !w.ends_with("ss") && w.len() > 3 {
        w[..w.len() - 1].to_string()
    } else {
        w
    };
    if s.ends_with("ly") && s.len() > 4 {
        s.truncate(s.len() - 2);
    }
    s
}

fn push_phrase_hit(
    buckets: &mut HashMap<String, PhraseCluster>,
    surface: String,
    canon: String,
) {
    let entry = buckets.entry(canon).or_insert_with(|| PhraseCluster {
        display: surface.clone(),
        total: 0,
        variants: BTreeMap::new(),
    });
    entry.total += 1;
    *entry.variants.entry(surface).or_insert(0) += 1;
    if entry.variants.len() > 6 {
        let mut pairs: Vec<(String, u64)> =
            entry.variants.iter().map(|(k, v)| (k.clone(), *v)).collect();
        pairs.sort_by_key(|a| std::cmp::Reverse(a.1));
        pairs.truncate(4);
        entry.variants = pairs.into_iter().collect();
    }
    if let Some((best, _)) = entry
        .variants
        .iter()
        .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.len().cmp(&a.0.len())))
    {
        entry.display = best.clone();
    }
}

fn count_raw_words_and_extract(
    text: &str,
    map: &mut HashMap<String, u64>,
    phrase_buckets: Option<&mut HashMap<String, PhraseCluster>>,
    detected_speakers: &mut HashSet<String>,
) -> u64 {
    let cleaned = clean_text_and_collect_speakers(text, detected_speakers);
    let mut word_total = 0u64;
    let mut clause_tokens: Vec<String> = Vec::new();
    let mut phrases_out = phrase_buckets;

    let flush_clause = |tokens: &mut Vec<String>,
                        buckets_opt: &mut Option<&mut HashMap<String, PhraseCluster>>,
                        speakers: &HashSet<String>| {
        if tokens.len() < 2 {
            tokens.clear();
            return;
        }
        let Some(buckets) = buckets_opt.as_deref_mut() else {
            tokens.clear();
            return;
        };
        let is_content = |w: &str| w.len() >= 3 && !is_stopword(w) && !speakers.contains(w);
        for i in 0..tokens.len() {
            if i + 1 < tokens.len() {
                let (w0, w1) = (&tokens[i], &tokens[i + 1]);
                if is_content(w0) && is_content(w1) && w0 != w1 {
                    let surface = format!("{w0} {w1}");
                    let canon = format!("{} {}", simple_stem(w0), simple_stem(w1));
                    push_phrase_hit(buckets, surface, canon);
                }
            }
            if i + 2 < tokens.len() {
                let (w0, w1, w2) = (&tokens[i], &tokens[i + 1], &tokens[i + 2]);
                let mid_ok = is_content(w1) || (is_phrase_glue(w1) && !speakers.contains(w1));
                if is_content(w0) && mid_ok && is_content(w2) && w0 != w2 {
                    let surface = format!("{w0} {w1} {w2}");
                    let mid_canon = if is_phrase_glue(w1) {
                        w1.clone()
                    } else {
                        simple_stem(w1)
                    };
                    let canon = format!("{} {} {}", simple_stem(w0), mid_canon, simple_stem(w2));
                    push_phrase_hit(buckets, surface, canon);
                }
            }
        }
        tokens.clear();
    };

    let mut word_buf = String::new();
    for ch in cleaned.chars() {
        if ch.is_ascii_alphabetic() || ch == '\'' {
            word_buf.push(ch.to_ascii_lowercase());
        } else {
            if !word_buf.is_empty() {
                let clean = word_buf.trim_matches('\'').to_string();
                if !clean.is_empty() {
                    word_total += 1;
                    if clean.len() >= 3
                        && !is_stopword(&clean)
                        && !detected_speakers.contains(&clean)
                    {
                        *map.entry(clean.clone()).or_insert(0) += 1;
                    }
                    clause_tokens.push(clean);
                }
                word_buf.clear();
            }
            if matches!(
                ch,
                '\n' | '.' | '!' | '?' | ';' | ':' | ',' | '(' | ')' | '"' | '“' | '”' | '[' | ']' | '—' | '/' | '|'
            ) {
                flush_clause(&mut clause_tokens, &mut phrases_out, detected_speakers);
            }
        }
    }
    if !word_buf.is_empty() {
        let clean = word_buf.trim_matches('\'').to_string();
        if !clean.is_empty() {
            word_total += 1;
            if clean.len() >= 3
                && !is_stopword(&clean)
                && !detected_speakers.contains(&clean)
            {
                *map.entry(clean.clone()).or_insert(0) += 1;
            }
            clause_tokens.push(clean);
        }
    }
    flush_clause(&mut clause_tokens, &mut phrases_out, detected_speakers);
    word_total
}

fn prune_phrase_map(map: &mut HashMap<String, PhraseCluster>) {
    if map.len() > PRUNE_THRESHOLD_PHRASES {
        let mut pairs: Vec<(String, PhraseCluster)> = map.drain().collect();
        pairs.sort_by_key(|a| std::cmp::Reverse(a.1.total));
        pairs.truncate(MAX_TRACKED_PHRASES);
        *map = pairs.into_iter().collect();
    }
}

fn prune_word_map(map: &mut HashMap<String, u64>) {
    if map.len() > PRUNE_THRESHOLD_WORDS {
        let mut pairs: Vec<(String, u64)> = map.drain().collect();
        pairs.sort_by_key(|a| std::cmp::Reverse(a.1));
        pairs.truncate(MAX_TRACKED_WORDS);
        *map = pairs.into_iter().collect();
    }
}

impl UserStatsMemory {
    pub fn ensure_buckets(&mut self) {
        if self.hour_buckets.len() != 24 {
            self.hour_buckets.resize(24, 0);
        }
        if self.user_word_counts.is_empty() && !self.word_counts.is_empty() {
            self.user_word_counts = self.word_counts.clone();
        }
    }

    pub fn prune_detected_speakers(&mut self) {
        for sp in &self.detected_speaker_names {
            self.word_counts.remove(sp);
            self.user_word_counts.remove(sp);
            self.ai_word_counts.remove(sp);
        }
        let sp_ref = &self.detected_speaker_names;
        self.user_phrase_buckets.retain(|_, v| {
            !v.display
                .split_whitespace()
                .any(|w| sp_ref.contains(w))
        });
        self.ai_phrase_buckets.retain(|_, v| {
            !v.display
                .split_whitespace()
                .any(|w| sp_ref.contains(w))
        });
    }

    pub fn backfill_split_from_chats_if_needed(&mut self, chats: &[ChatSession]) {
        self.ensure_buckets();
        let needs_upgrade = self.stats_extract_version < STATS_EXTRACT_VERSION;
        let needs_split = self.total_user_words == 0 && self.total_assistant_words == 0;
        if (!needs_split && !needs_upgrade) || chats.is_empty() {
            self.prune_detected_speakers();
            return;
        }

        // Rebuild text-derived counters cleanly (preserving session hours, model loads, TPS, summaries, downloads)
        self.user_word_counts.clear();
        self.ai_word_counts.clear();
        self.word_counts.clear();
        self.user_phrase_buckets.clear();
        self.ai_phrase_buckets.clear();
        self.detected_speaker_names.clear();
        self.total_user_words = 0;
        self.total_assistant_words = 0;
        self.total_user_chars = 0;
        self.total_assistant_chars = 0;
        self.longest_user_msg_words = 0;
        self.longest_ai_msg_words = 0;
        self.user_questions_asked = 0;
        if needs_split {
            self.tps_sum = 0.0;
            self.tps_samples = 0;
            self.fastest_ai_tps = 0.0;
        }

        for chat in chats {
            for msg in &chat.messages {
                let Some(ver) = msg.current() else {
                    continue;
                };
                match msg.role {
                    Role::User => {
                        let wc = count_raw_words_and_extract(
                            &ver.content,
                            &mut self.user_word_counts,
                            Some(&mut self.user_phrase_buckets),
                            &mut self.detected_speaker_names,
                        );
                        self.total_user_words += wc;
                        self.total_user_chars += ver.content.chars().count() as u64;
                        self.longest_user_msg_words = self.longest_user_msg_words.max(wc);
                        if ver.content.contains('?') {
                            self.user_questions_asked += 1;
                        }
                    }
                    Role::Assistant => {
                        let wc = count_raw_words_and_extract(
                            &ver.content,
                            &mut self.ai_word_counts,
                            Some(&mut self.ai_phrase_buckets),
                            &mut self.detected_speaker_names,
                        );
                        self.total_assistant_words += wc;
                        self.total_assistant_chars += ver.content.chars().count() as u64;
                        self.longest_ai_msg_words = self.longest_ai_msg_words.max(wc);
                        if needs_split && let Some(tps) = ver.tokens_per_sec {
                            self.observe_generation_speed(Some(tps));
                        }
                    }
                    Role::System => {}
                }
            }
        }
        self.prune_detected_speakers();
        prune_word_map(&mut self.user_word_counts);
        prune_word_map(&mut self.ai_word_counts);
        prune_phrase_map(&mut self.user_phrase_buckets);
        prune_phrase_map(&mut self.ai_phrase_buckets);
        self.stats_extract_version = STATS_EXTRACT_VERSION;
        if !self.user_word_counts.is_empty() {
            self.word_counts = self.user_word_counts.clone();
        }
    }

    pub fn mark_current_extract_version(&mut self) {
        self.stats_extract_version = STATS_EXTRACT_VERSION;
    }

    pub fn load_from(base: &Path) -> Self {
        let path = crate::storage::user_stats_path_in(base);
        let mut s: Self = crate::storage::load_json_with_bak_fallback(&path).unwrap_or_default();
        s.ensure_buckets();
        s
    }

    pub fn save_to(&self, base: &Path) {
        let _ = fs::create_dir_all(base);
        let path = crate::storage::user_stats_path_in(base);
        let _ = crate::storage::atomic_write_json_pretty(&path, self);
    }

    pub fn load() -> Self {
        Self::load_from(&crate::storage::app_data_dir())
    }

    pub fn save(&self) {
        self.save_to(&crate::storage::app_data_dir());
    }

    pub fn seed_from_chats_once(&mut self, chats: &[ChatSession], summary_count: usize) {
        if self.seeded_from_archive {
            self.backfill_split_from_chats_if_needed(chats);
            return;
        }
        self.seeded_from_archive = true;
        self.total_summaries_created = self.total_summaries_created.max(summary_count as u64);
        for chat in chats {
            let is_cont = chat.continuation_of.is_some();
            if !chat.last_model_path.is_empty() {
                let name = Path::new(&chat.last_model_path)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("Local Model");
                let entry = self
                    .model_usage
                    .entry(name.to_string())
                    .or_insert_with(|| ModelUsageEntry {
                        name: name.to_string(),
                        loads: 1,
                        messages: 0,
                        last_used_at: chat.created_at,
                    });
                entry.messages = entry.messages.saturating_add(chat.messages.len() as u64);
            }
            for msg in &chat.messages {
                if let Some(ver) = msg.current() {
                    let hour = chrono::DateTime::from_timestamp_millis(ver.created_at)
                        .map(|d| d.with_timezone(&chrono::Local).hour())
                        .unwrap_or(12);
                    self.observe_message_at(&ver.content, msg.role, &chat.title, is_cont, hour);
                    if msg.role == Role::Assistant {
                        self.observe_generation_speed(ver.tokens_per_sec);
                    }
                }
            }
        }
        self.last_updated_at = chrono::Utc::now().timestamp_millis();
    }

    pub fn observe_message(
        &mut self,
        text: &str,
        role: Role,
        chat_title: &str,
        is_continuation: bool,
    ) {
        let hour = chrono::Local::now().hour();
        self.observe_message_at(text, role, chat_title, is_continuation, hour);
    }

    pub fn observe_generation_speed(&mut self, tps: Option<f32>) {
        if let Some(val) = tps
            && val.is_finite()
            && val > 0.0
        {
            if val > self.fastest_ai_tps {
                self.fastest_ai_tps = val;
            }
            self.tps_sum += val as f64;
            self.tps_samples += 1;
        }
    }

    pub fn observe_message_at(
        &mut self,
        text: &str,
        role: Role,
        chat_title: &str,
        is_continuation: bool,
        local_hour: u32,
    ) {
        self.ensure_buckets();
        let char_len = text.chars().count() as u64;
        let est_tok = (char_len + 3) / 4;
        let h_idx = (local_hour as usize).min(23);

        match role {
            Role::User => {
                self.total_user_messages += 1;
                self.total_user_chars += char_len;
                self.hour_buckets[h_idx] += 1;
                let wc = count_raw_words_and_extract(
                    text,
                    &mut self.user_word_counts,
                    Some(&mut self.user_phrase_buckets),
                    &mut self.detected_speaker_names,
                );
                self.total_user_words += wc;
                self.longest_user_msg_words = self.longest_user_msg_words.max(wc);
                if text.contains('?') {
                    self.user_questions_asked += 1;
                }
                self.prune_detected_speakers();
                prune_word_map(&mut self.user_word_counts);
                prune_phrase_map(&mut self.user_phrase_buckets);
                self.word_counts = self.user_word_counts.clone();

                let combined_lower = format!("{} {}", chat_title, text).to_ascii_lowercase();
                let themes = classify_theme_keywords(&combined_lower);
                for t in &themes {
                    *self.theme_counts.entry((*t).to_string()).or_insert(0) += 1;
                }

                let activity = if is_continuation {
                    "Story Continuation & Long RP"
                } else if themes.contains(&"Coding & Technical") {
                    "Coding & Debugging"
                } else if themes.contains(&"Roleplay & Story")
                    || themes.contains(&"Romance & Relationships")
                    || wc >= 28
                {
                    "Long-form Roleplay & Storytelling"
                } else {
                    "Quick Chat & Brainstorming"
                };
                *self.activity_counts.entry(activity.to_string()).or_insert(0) += 1;
            }
            Role::Assistant => {
                self.total_assistant_messages += 1;
                self.total_assistant_chars += char_len;
                self.total_tokens_generated += est_tok;
                let wc = count_raw_words_and_extract(
                    text,
                    &mut self.ai_word_counts,
                    Some(&mut self.ai_phrase_buckets),
                    &mut self.detected_speaker_names,
                );
                self.total_assistant_words += wc;
                self.longest_ai_msg_words = self.longest_ai_msg_words.max(wc);
                self.prune_detected_speakers();
                prune_word_map(&mut self.ai_word_counts);
                prune_phrase_map(&mut self.ai_phrase_buckets);
            }
            Role::System => {}
        }
        self.stats_extract_version = STATS_EXTRACT_VERSION;

        self.last_updated_at = chrono::Utc::now().timestamp_millis();
    }

    pub fn observe_model_load(&mut self, display_name: &str) {
        if display_name.trim().is_empty() {
            return;
        }
        let now = chrono::Utc::now().timestamp_millis();
        let entry = self
            .model_usage
            .entry(display_name.to_string())
            .or_insert_with(|| ModelUsageEntry {
                name: display_name.to_string(),
                loads: 0,
                messages: 0,
                last_used_at: now,
            });
        entry.loads += 1;
        entry.last_used_at = now;
        *self
            .activity_counts
            .entry("Model Testing & Tuning".to_string())
            .or_insert(0) += 1;
        self.last_updated_at = now;
    }

    pub fn observe_summary_created(&mut self) {
        self.total_summaries_created += 1;
        *self
            .activity_counts
            .entry("Story Continuation & Long RP".to_string())
            .or_insert(0) += 2;
        self.last_updated_at = chrono::Utc::now().timestamp_millis();
    }

    pub fn observe_download_completed(&mut self) {
        self.total_downloads_completed += 1;
        *self
            .activity_counts
            .entry("Model Discovery & Downloads".to_string())
            .or_insert(0) += 2;
        self.last_updated_at = chrono::Utc::now().timestamp_millis();
    }

    pub fn tick_active_seconds(&mut self, delta_secs: u64) {
        if delta_secs > 0 {
            self.total_active_secs = self.total_active_secs.saturating_add(delta_secs);
            self.last_updated_at = chrono::Utc::now().timestamp_millis();
        }
    }

    pub fn top_user_words(&self, limit: usize) -> Vec<(&str, u64)> {
        let src = if !self.user_word_counts.is_empty() {
            &self.user_word_counts
        } else {
            &self.word_counts
        };
        let mut items: Vec<(&str, u64)> = src
            .iter()
            .filter(|(k, _)| !self.detected_speaker_names.contains(k.as_str()))
            .map(|(k, v)| (k.as_str(), *v))
            .collect();
        items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        items.truncate(limit);
        items
    }

    pub fn top_ai_words(&self, limit: usize) -> Vec<(&str, u64)> {
        let mut items: Vec<(&str, u64)> = self
            .ai_word_counts
            .iter()
            .filter(|(k, _)| !self.detected_speaker_names.contains(k.as_str()))
            .map(|(k, v)| (k.as_str(), *v))
            .collect();
        items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        items.truncate(limit);
        items
    }

    fn collect_top_phrases(
        buckets: &HashMap<String, PhraseCluster>,
        limit: usize,
    ) -> Vec<(String, u64, Vec<String>)> {
        let mut items: Vec<&PhraseCluster> = buckets.values().collect();
        items.sort_by(|a, b| {
            b.total
                .cmp(&a.total)
                .then_with(|| b.variants.len().cmp(&a.variants.len()))
                .then_with(|| b.display.len().cmp(&a.display.len()))
        });
        let mut chosen: Vec<(String, u64, Vec<String>)> = Vec::new();
        for c in items {
            let shadowed = chosen.iter().any(|(parent, pcnt, _)| {
                *pcnt == c.total && parent.split_whitespace().count() > 2 && parent.contains(&c.display)
            });
            if shadowed {
                continue;
            }
            let mut vars: Vec<(&String, &u64)> = c
                .variants
                .iter()
                .filter(|(v, _)| *v != &c.display)
                .collect();
            vars.sort_by_key(|a| std::cmp::Reverse(*a.1));
            let similar: Vec<String> = vars.into_iter().take(2).map(|(k, _)| k.clone()).collect();
            chosen.push((c.display.clone(), c.total, similar));
            if chosen.len() >= limit {
                break;
            }
        }
        chosen
    }

    pub fn top_user_phrases(&self, limit: usize) -> Vec<(String, u64, Vec<String>)> {
        Self::collect_top_phrases(&self.user_phrase_buckets, limit)
    }

    pub fn top_ai_phrases(&self, limit: usize) -> Vec<(String, u64, Vec<String>)> {
        Self::collect_top_phrases(&self.ai_phrase_buckets, limit)
    }

    pub fn top_combined_phrases(&self, limit: usize) -> Vec<(String, u64, Vec<String>)> {
        let mut merged: HashMap<String, PhraseCluster> = self.user_phrase_buckets.clone();
        for (canon, c) in &self.ai_phrase_buckets {
            let entry = merged.entry(canon.clone()).or_default();
            entry.total = entry.total.saturating_add(c.total);
            for (v, &cnt) in &c.variants {
                *entry.variants.entry(v.clone()).or_insert(0) += cnt;
            }
            if let Some((best, _)) = entry
                .variants
                .iter()
                .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.len().cmp(&a.0.len())))
            {
                entry.display = best.clone();
            }
        }
        Self::collect_top_phrases(&merged, limit)
    }

    #[allow(dead_code)]
    pub fn top_words(&self, limit: usize) -> Vec<(&str, u64)> {
        self.top_user_words(limit)
    }

    pub fn avg_ai_tps(&self) -> Option<f32> {
        (self.tps_samples > 0).then(|| (self.tps_sum / self.tps_samples as f64) as f32)
    }

    pub fn top_themes(&self) -> Vec<(&str, u64)> {
        let mut items: Vec<(&str, u64)> =
            self.theme_counts.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        items.sort_by(|a, b| b.1.cmp(&a.1));
        items
    }

    pub fn top_activities(&self) -> Vec<(&str, u64)> {
        let mut items: Vec<(&str, u64)> = self
            .activity_counts
            .iter()
            .map(|(k, v)| (k.as_str(), *v))
            .collect();
        items.sort_by(|a, b| b.1.cmp(&a.1));
        items
    }

    #[allow(dead_code)]
    pub fn most_common_word(&self) -> Option<(&str, u64)> {
        self.top_words(1).into_iter().next()
    }

    pub fn most_common_theme(&self) -> Option<(&str, u64)> {
        self.top_themes().into_iter().next()
    }

    pub fn favourite_thing_to_do(&self) -> String {
        if let Some((act, _)) = self.top_activities().into_iter().next() {
            return act.to_string();
        }
        if let Some((theme, _)) = self.most_common_theme() {
            return theme.to_string();
        }
        "Exploring Local Models".to_string()
    }

    pub fn peak_hour_label(&self) -> String {
        let mut best_h = 0usize;
        let mut best_cnt = 0u64;
        for (h, &cnt) in self.hour_buckets.iter().enumerate() {
            if cnt > best_cnt {
                best_cnt = cnt;
                best_h = h;
            }
        }
        if best_cnt == 0 {
            return "No messages yet".to_string();
        }
        let period = match best_h {
            5..=11 => "Morning",
            12..=16 => "Afternoon",
            17..=21 => "Evening",
            _ => "Night",
        };
        let hour12 = match best_h % 12 {
            0 => 12,
            n => n,
        };
        let ampm = if best_h < 12 { "AM" } else { "PM" };
        format!("{period} (~{hour12}:00 {ampm})")
    }

    pub fn formatted_hours_spent(&self) -> String {
        let hrs = self.total_active_secs as f64 / 3600.0;
        if hrs >= 1.0 {
            let h = self.total_active_secs / 3600;
            let m = (self.total_active_secs % 3600) / 60;
            format!("{hrs:.1} hrs ({h}h {m}m)")
        } else {
            let mins = self.total_active_secs / 60;
            let secs = self.total_active_secs % 60;
            if mins > 0 {
                format!("{mins}m {secs}s")
            } else {
                format!("{secs}s")
            }
        }
    }
}

pub fn render_stats_page(
    ui: &mut Ui,
    stats: &UserStatsMemory,
    chats: &[ChatSession],
    confirm_reset: &mut bool,
) -> StatsAction {
    let mut action = StatsAction::None;

    ScrollArea::vertical()
        .id_salt("stats_page_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let avail_w = ui.available_width().max(260.0);

            // Header Row
            ui.horizontal_wrapped(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new("Stats & Memory")
                            .font(theme::display_font(22.0))
                            .color(theme::p().heading_fg),
                    );
                    ui.label(
                        RichText::new("Local activity metrics across your prompts, model replies, and story sessions")
                            .size(12.0)
                            .color(theme::p().text_muted),
                    );
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if *confirm_reset {
                        if theme::outline_button_sized(ui, "Cancel", [76.0, 28.0]).clicked() {
                            *confirm_reset = false;
                        }
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Confirm Reset")
                                        .size(12.0)
                                        .color(theme::p().text_on_danger),
                                )
                                .fill(theme::p().accent_red)
                                .corner_radius(4),
                            )
                            .clicked()
                        {
                            *confirm_reset = false;
                            action = StatsAction::ResetStats;
                        }
                    } else if theme::outline_button_sized(ui, "Reset Stats", [98.0, 28.0]).clicked()
                    {
                        *confirm_reset = true;
                    }
                });
            });

            ui.add_space(16.0);

            // Derive archive fun facts from live chats alongside passive counters
            let mut longest_chat_title = String::new();
            let mut longest_chat_turns = 0usize;
            let mut branched_count = 0usize;
            let mut continuation_count = 0usize;
            let mut quote_turns = 0usize;
            let mut non_empty_turns = 0usize;
            for c in chats {
                if c.messages.len() > longest_chat_turns {
                    longest_chat_turns = c.messages.len();
                    longest_chat_title = c.title.clone();
                }
                if c.branched_from.is_some() {
                    branched_count += 1;
                }
                if c.continuation_of.is_some() {
                    continuation_count += 1;
                }
                for m in &c.messages {
                    if let Some(v) = m.current()
                        && !v.content.trim().is_empty()
                    {
                        non_empty_turns += 1;
                        if v.content.contains('"') || v.content.contains('\u{201C}') {
                            quote_turns += 1;
                        }
                    }
                }
            }

            let cols = if avail_w >= 860.0 {
                4
            } else if avail_w >= 500.0 {
                2
            } else {
                1
            };
            let gap = 12.0;
            let card_w = ((avail_w - gap * (cols as f32 - 1.0)) / cols as f32).max(160.0);

            let total_words = stats.total_user_words + stats.total_assistant_words;
            let word_split_val = format!(
                "{} / {}",
                stats.total_user_words, stats.total_assistant_words
            );
            let verbosity_ratio = if stats.total_user_messages > 0 && stats.total_assistant_messages > 0 {
                let u_avg = stats.total_user_words as f64 / stats.total_user_messages as f64;
                let a_avg = stats.total_assistant_words as f64 / stats.total_assistant_messages as f64;
                if u_avg > 0.1 {
                    format!("AI writes {:.1}x per turn", a_avg / u_avg)
                } else {
                    format!("{total_words} words total")
                }
            } else {
                "You vs AI words".to_string()
            };

            let theme_total: u64 = stats.theme_counts.values().sum();
            let top_theme = stats
                .most_common_theme()
                .map(|(t, c)| {
                    let pct = if theme_total > 0 {
                        (c as f32 * 100.0 / theme_total as f32).round() as u32
                    } else {
                        0
                    };
                    (t.to_string(), format!("{pct}% of turns"))
                })
                .unwrap_or_else(|| ("—".to_string(), "No conversations tracked".to_string()));
            let fav_thing = (
                stats.favourite_thing_to_do(),
                format!("Peak: {}", stats.peak_hour_label()),
            );
            let time_spent = (
                stats.formatted_hours_spent(),
                format!("Across {} sessions", stats.session_count.max(1)),
            );

            // Top 4 KPI Cards (unslop: quiet surface, primary figure color, single accent on primary metric)
            let cards = [
                ("Hours Spent", time_spent.0, time_spent.1, true),
                ("Words (You / AI)", word_split_val, verbosity_ratio, false),
                ("Primary Theme", top_theme.0, top_theme.1, false),
                ("Favourite Workflow", fav_thing.0, fav_thing.1, false),
            ];

            for chunk in cards.chunks(cols) {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    for (label, value, sub, is_primary) in chunk {
                        Frame::new()
                            .fill(theme::p().bg_panel)
                            .stroke(Stroke::new(1.0, theme::p().border))
                            .corner_radius(8.0)
                            .inner_margin(16.0)
                            .show(ui, |ui| {
                                let inner = (card_w - 32.0).max(80.0);
                                ui.set_width(inner);
                                ui.set_max_width(inner);
                                ui.vertical(|ui| {
                                    ui.set_max_width(inner);
                                    ui.label(
                                        RichText::new(*label)
                                            .size(12.0)
                                            .color(theme::p().text_muted),
                                    );
                                    ui.add_space(4.0);
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(value)
                                                .font(theme::stats_font(18.0))
                                                .strong()
                                                .color(if *is_primary {
                                                    theme::p().accent_blue_pill_fg
                                                } else {
                                                    theme::p().heading_fg
                                                }),
                                        )
                                        .wrap(),
                                    );
                                    ui.add_space(4.0);
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(sub)
                                                .font(theme::stats_font(11.5))
                                                .color(theme::p().text_secondary),
                                        )
                                        .wrap(),
                                    );
                                });
                            });
                    }
                });
                ui.add_space(12.0);
            }

            // Separate User vs AI Panels
            let two_col = avail_w >= 720.0;
            let col_w = if two_col {
                ((avail_w - 12.0) * 0.5).max(240.0)
            } else {
                avail_w
            };

            let render_role_panel = |ui: &mut Ui, w: f32, is_ai: bool| {
                let title = if is_ai { "AI Replies" } else { "Your Prompts" };
                let msgs = if is_ai {
                    stats.total_assistant_messages
                } else {
                    stats.total_user_messages
                };
                let words = if is_ai {
                    stats.total_assistant_words
                } else {
                    stats.total_user_words
                };
                let chars = if is_ai {
                    stats.total_assistant_chars
                } else {
                    stats.total_user_chars
                };
                let longest = if is_ai {
                    stats.longest_ai_msg_words
                } else {
                    stats.longest_user_msg_words
                };
                let avg_words = if msgs > 0 {
                    format!("{:.1}", words as f64 / msgs as f64)
                } else {
                    "0.0".to_string()
                };
                let top_words = if is_ai {
                    stats.top_ai_words(4)
                } else {
                    stats.top_user_words(4)
                };
                let top_phrases = if is_ai {
                    stats.top_ai_phrases(4)
                } else {
                    stats.top_user_phrases(4)
                };
                let bar_color = if is_ai {
                    theme::p().accent_blue_pill_fg
                } else {
                    theme::p().text_secondary
                };

                Frame::new()
                    .fill(theme::p().bg_panel)
                    .stroke(Stroke::new(1.0, theme::p().border))
                    .corner_radius(8.0)
                    .inner_margin(16.0)
                    .show(ui, |ui| {
                        let inner = (w - 32.0).max(120.0);
                        ui.allocate_ui_with_layout(
                            vec2(inner, 0.0),
                            Layout::top_down(Align::LEFT),
                            |ui| {
                                ui.set_width(inner);
                                ui.set_max_width(inner);
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(title)
                                            .size(14.0)
                                            .strong()
                                            .color(theme::p().heading_fg),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(
                                            RichText::new(format!("{msgs} turns"))
                                                .font(theme::stats_font(12.0))
                                                .color(theme::p().text_muted),
                                        );
                                    });
                                });
                                ui.add_space(8.0);

                                let mut rows = vec![
                                    ("Total Words", format!("{words}")),
                                    ("Characters Written", format!("{chars}")),
                                    ("Avg Words / Turn", avg_words),
                                    ("Longest Turn", format!("{longest} words")),
                                ];
                                if is_ai {
                                    rows.push((
                                        "Est. Tokens Generated",
                                        format!("{}", stats.total_tokens_generated),
                                    ));
                                    let speed_str = match (stats.avg_ai_tps(), stats.fastest_ai_tps > 0.0) {
                                        (Some(avg), true) => format!(
                                            "{avg:.1} avg · {:.1} peak tok/s",
                                            stats.fastest_ai_tps
                                        ),
                                        (Some(avg), false) => format!("{avg:.1} avg tok/s"),
                                        (None, true) => format!("{:.1} peak tok/s", stats.fastest_ai_tps),
                                        (None, false) => "—".to_string(),
                                    };
                                    rows.push(("Generation Speed", speed_str));
                                } else {
                                    let q_pct = if msgs > 0 {
                                        (stats.user_questions_asked as f64 * 100.0 / msgs as f64)
                                            .round() as u32
                                    } else {
                                        0
                                    };
                                    rows.push((
                                        "Questions Asked",
                                        format!("{} ({q_pct}%)", stats.user_questions_asked),
                                    ));
                                    rows.push((
                                        "Summaries / Downloads",
                                        format!(
                                            "{} / {}",
                                            stats.total_summaries_created,
                                            stats.total_downloads_completed
                                        ),
                                    ));
                                }

                                for (k, v) in rows {
                                    ui.horizontal(|ui| {
                                        ui.set_width(inner);
                                        ui.label(
                                            RichText::new(k)
                                                .size(12.0)
                                                .color(theme::p().text_secondary),
                                        );
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            ui.label(
                                                RichText::new(v)
                                                    .font(theme::stats_font(12.0))
                                                    .color(theme::p().text_primary),
                                            );
                                        });
                                    });
                                    ui.add_space(2.0);
                                }

                                ui.add_space(6.0);
                                ui.separator();
                                ui.add_space(6.0);
                                ui.label(
                                    RichText::new(if is_ai {
                                        "AI Phrases & Similar Expressions"
                                    } else {
                                        "Your Common Phrases & Similar Variants"
                                    })
                                    .size(13.0)
                                    .strong()
                                    .color(theme::p().text_primary),
                                );
                                ui.add_space(4.0);
                                if top_phrases.is_empty() {
                                    ui.label(
                                        RichText::new("No recurring phrases detected yet")
                                            .size(12.0)
                                            .color(theme::p().text_muted),
                                    );
                                } else {
                                    let max_p = top_phrases[0].1.max(1) as f32;
                                    for (phrase, cnt, similar) in top_phrases {
                                        ui.horizontal(|ui| {
                                            ui.set_width(inner);
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(format!("\"{phrase}\""))
                                                        .size(12.0)
                                                        .color(theme::p().text_primary),
                                                )
                                                .truncate(),
                                            );
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                ui.label(
                                                    RichText::new(format!("{cnt}x"))
                                                        .font(theme::stats_font(12.0))
                                                        .color(theme::p().text_muted),
                                                );
                                            });
                                        });
                                        if !similar.is_empty() {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(format!(
                                                        "similar: {}",
                                                        similar.join(", ")
                                                    ))
                                                    .size(10.5)
                                                    .color(theme::p().text_muted),
                                                )
                                                .truncate(),
                                            );
                                        }
                                        let pct = (cnt as f32 / max_p).clamp(0.05, 1.0);
                                        let (bar_rect, _) = ui.allocate_exact_size(
                                            vec2(inner, 4.0),
                                            egui::Sense::hover(),
                                        );
                                        ui.painter().rect_filled(bar_rect, 2.0, theme::p().bg_input);
                                        ui.painter().rect_filled(
                                            egui::Rect::from_min_size(
                                                bar_rect.min,
                                                vec2(bar_rect.width() * pct, bar_rect.height()),
                                            ),
                                            2.0,
                                            bar_color,
                                        );
                                        ui.add_space(3.0);
                                    }
                                }

                                ui.add_space(6.0);
                                ui.separator();
                                ui.add_space(6.0);
                                ui.label(
                                    RichText::new(if is_ai {
                                        "Most Frequent AI Words (excluding speaker labels)"
                                    } else {
                                        "Your Most Frequent Words (excluding speaker labels)"
                                    })
                                    .size(13.0)
                                    .strong()
                                    .color(theme::p().text_primary),
                                );
                                ui.add_space(4.0);
                                if top_words.is_empty() {
                                    ui.label(
                                        RichText::new("No messages recorded yet")
                                            .size(12.0)
                                            .color(theme::p().text_muted),
                                    );
                                } else {
                                    let max_cnt = top_words[0].1.max(1) as f32;
                                    for (word, cnt) in top_words {
                                        ui.horizontal(|ui| {
                                            ui.set_width(inner);
                                            ui.label(
                                                RichText::new(word)
                                                    .size(12.0)
                                                    .color(theme::p().text_primary),
                                            );
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                ui.label(
                                                    RichText::new(format!("{cnt}"))
                                                        .font(theme::stats_font(12.0))
                                                        .color(theme::p().text_muted),
                                                );
                                            });
                                        });
                                        let pct = (cnt as f32 / max_cnt).clamp(0.04, 1.0);
                                        let (bar_rect, _) = ui.allocate_exact_size(
                                            vec2(inner, 4.0),
                                            egui::Sense::hover(),
                                        );
                                        ui.painter().rect_filled(bar_rect, 2.0, theme::p().bg_input);
                                        ui.painter().rect_filled(
                                            egui::Rect::from_min_size(
                                                bar_rect.min,
                                                vec2(bar_rect.width() * pct, bar_rect.height()),
                                            ),
                                            2.0,
                                            bar_color,
                                        );
                                        ui.add_space(3.0);
                                    }
                                }
                            },
                        );
                    });
            };

            if two_col {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = 12.0;
                    render_role_panel(ui, col_w, false);
                    render_role_panel(ui, col_w, true);
                });
            } else {
                render_role_panel(ui, col_w, false);
                ui.add_space(12.0);
                render_role_panel(ui, col_w, true);
            }

            ui.add_space(12.0);

            // Fun Facts About Your Chats
            let pages_written = (total_words as f64 / 275.0).max(0.0);
            let longest_story_val = if longest_chat_turns > 0 {
                format!("{longest_chat_turns} turns")
            } else {
                "—".to_string()
            };
            let longest_story_sub = if longest_chat_title.is_empty() {
                "Start a chat to track".to_string()
            } else {
                longest_chat_title.chars().take(42).collect::<String>()
            };
            let dialogue_pct = if non_empty_turns > 0 {
                (quote_turns as f64 * 100.0 / non_empty_turns as f64).round() as u32
            } else {
                0
            };
            let early_or_owl = {
                let night: u64 = stats.hour_buckets[22..=23].iter().sum::<u64>()
                    + stats.hour_buckets[0..=4].iter().sum::<u64>();
                let morning: u64 = stats.hour_buckets[5..=11].iter().sum();
                let afternoon: u64 = stats.hour_buckets[12..=16].iter().sum();
                let evening: u64 = stats.hour_buckets[17..=21].iter().sum();
                let total_h = night + morning + afternoon + evening;
                if total_h == 0 {
                    ("Balanced Schedule".to_string(), "No timestamps yet".to_string())
                } else if night >= morning && night >= afternoon && night >= evening {
                    (
                        "Night Owl".to_string(),
                        format!("{}% of prompts after 10 PM", night * 100 / total_h),
                    )
                } else if evening >= morning && evening >= afternoon {
                    (
                        "Evening Writer".to_string(),
                        format!("{}% of prompts 5–9 PM", evening * 100 / total_h),
                    )
                } else if morning >= afternoon {
                    (
                        "Early Bird".to_string(),
                        format!("{}% of prompts before noon", morning * 100 / total_h),
                    )
                } else {
                    (
                        "Afternoon Thinker".to_string(),
                        format!("{}% of prompts 12–4 PM", afternoon * 100 / total_h),
                    )
                }
            };
            let signature_user = stats
                .top_user_phrases(1)
                .into_iter()
                .next()
                .map(|(p, c, _)| format!("\"{p}\" ({c}x)"))
                .or_else(|| {
                    stats
                        .top_user_words(1)
                        .into_iter()
                        .next()
                        .map(|(w, c)| format!("\"{w}\" ({c}x)"))
                })
                .unwrap_or_else(|| "—".to_string());
            let signature_ai = stats
                .top_ai_phrases(1)
                .into_iter()
                .next()
                .map(|(p, c, _)| format!("\"{p}\" ({c}x)"))
                .or_else(|| {
                    stats
                        .top_ai_words(1)
                        .into_iter()
                        .next()
                        .map(|(w, c)| format!("\"{w}\" ({c}x)"))
                })
                .unwrap_or_else(|| "—".to_string());

            Frame::new()
                .fill(theme::p().bg_panel)
                .stroke(Stroke::new(1.0, theme::p().border))
                .corner_radius(8.0)
                .inner_margin(16.0)
                .show(ui, |ui| {
                    let inner = (avail_w - 32.0).max(160.0);
                    ui.set_width(inner);
                    ui.label(
                        RichText::new("Fun Facts About Your Chats")
                            .size(14.0)
                            .strong()
                            .color(theme::p().heading_fg),
                    );
                    ui.add_space(8.0);
                    let fcols = if inner >= 720.0 { 3 } else if inner >= 440.0 { 2 } else { 1 };
                    let fgap = 12.0;
                    let fc_w = ((inner - fgap * (fcols as f32 - 1.0)) / fcols as f32).max(140.0);
                    let facts = [
                        (
                            "Paperback Volume",
                            format!("~{pages_written:.1} pages"),
                            format!("{total_words} total words across all turns"),
                        ),
                        (
                            "Longest Conversation",
                            longest_story_val,
                            longest_story_sub,
                        ),
                        (
                            "Peak Cadence",
                            early_or_owl.0,
                            early_or_owl.1,
                        ),
                        (
                            "Signature Phrases",
                            format!("You {signature_user}"),
                            format!("AI {signature_ai}"),
                        ),
                        (
                            "Dialogue Density",
                            format!("{dialogue_pct}% quoted"),
                            format!("{quote_turns} of {non_empty_turns} turns include dialogue"),
                        ),
                        (
                            "Story Forking & Continuations",
                            format!("{} timelines", chats.len()),
                            format!("{branched_count} branches · {continuation_count} continuations"),
                        ),
                    ];
                    for chunk in facts.chunks(fcols) {
                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = fgap;
                            for (flabel, fval, fsub) in chunk {
                                Frame::new()
                                    .fill(theme::p().bg_input)
                                    .stroke(Stroke::new(1.0, theme::p().border_subtle))
                                    .corner_radius(4.0)
                                    .inner_margin(12.0)
                                    .show(ui, |ui| {
                                        let fin = (fc_w - 24.0).max(100.0);
                                        ui.set_width(fin);
                                        ui.set_max_width(fin);
                                        ui.vertical(|ui| {
                                            ui.set_max_width(fin);
                                            ui.label(
                                                RichText::new(*flabel)
                                                    .size(11.5)
                                                    .color(theme::p().text_muted),
                                            );
                                            ui.add_space(4.0);
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(fval)
                                                        .font(theme::stats_font(14.5))
                                                        .strong()
                                                        .color(theme::p().text_primary),
                                                )
                                                .wrap(),
                                            );
                                            ui.add_space(4.0);
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(fsub)
                                                        .size(11.5)
                                                        .color(theme::p().text_secondary),
                                                )
                                                .wrap(),
                                            );
                                        });
                                    });
                            }
                        });
                        ui.add_space(8.0);
                    }
                });

            ui.add_space(12.0);

            // Themes, Activities & Models
            let render_themes_and_models = |ui: &mut Ui, w: f32| {
                Frame::new()
                    .fill(theme::p().bg_panel)
                    .stroke(Stroke::new(1.0, theme::p().border))
                    .corner_radius(8.0)
                    .inner_margin(16.0)
                    .show(ui, |ui| {
                        let inner = (w - 32.0).max(120.0);
                        ui.allocate_ui_with_layout(
                            vec2(inner, 0.0),
                            Layout::top_down(Align::LEFT),
                            |ui| {
                                ui.set_width(inner);
                                ui.set_max_width(inner);

                                ui.label(
                                    RichText::new("Common Themes & Interests")
                                        .size(14.0)
                                        .strong()
                                        .color(theme::p().heading_fg),
                                );
                                ui.add_space(8.0);
                                let themes = stats.top_themes();
                                if themes.is_empty() {
                                    ui.label(
                                        RichText::new("Themes populate automatically as conversations grow")
                                            .size(12.0)
                                            .color(theme::p().text_muted),
                                    );
                                } else {
                                    let max_t = themes[0].1.max(1) as f32;
                                    for (idx_t, (name, cnt)) in themes.into_iter().take(6).enumerate() {
                                        ui.horizontal(|ui| {
                                            ui.set_width(inner);
                                            ui.label(
                                                RichText::new(name)
                                                    .size(12.0)
                                                    .color(theme::p().text_primary),
                                            );
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                ui.label(
                                                    RichText::new(format!("{cnt}"))
                                                        .font(theme::stats_font(12.0))
                                                        .color(theme::p().text_muted),
                                                );
                                            });
                                        });
                                        let pct = (cnt as f32 / max_t).clamp(0.04, 1.0);
                                        let (bar_rect, _) = ui.allocate_exact_size(
                                            vec2(inner, 4.0),
                                            egui::Sense::hover(),
                                        );
                                        ui.painter().rect_filled(bar_rect, 2.0, theme::p().bg_input);
                                        ui.painter().rect_filled(
                                            egui::Rect::from_min_size(
                                                bar_rect.min,
                                                vec2(bar_rect.width() * pct, bar_rect.height()),
                                            ),
                                            2.0,
                                            if idx_t == 0 {
                                                theme::p().accent_blue_pill_fg
                                            } else {
                                                theme::p().text_muted
                                            },
                                        );
                                        ui.add_space(4.0);
                                    }
                                }

                                ui.add_space(8.0);
                                ui.separator();
                                ui.add_space(8.0);
                                ui.label(
                                    RichText::new("Top Shared Phrases Across Conversations")
                                        .size(13.0)
                                        .strong()
                                        .color(theme::p().text_primary),
                                );
                                ui.add_space(6.0);
                                let combined_phrases = stats.top_combined_phrases(5);
                                if combined_phrases.is_empty() {
                                    ui.label(
                                        RichText::new("No recurring phrases clustered yet")
                                            .size(12.0)
                                            .color(theme::p().text_muted),
                                    );
                                } else {
                                    for (phrase, cnt, similar) in combined_phrases {
                                        let sim_str = if similar.is_empty() {
                                            String::new()
                                        } else {
                                            format!("  ·  similar: {}", similar.join(", "))
                                        };
                                        ui.horizontal(|ui| {
                                            ui.set_width(inner);
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(format!("\"{phrase}\"{sim_str}"))
                                                        .size(12.0)
                                                        .color(theme::p().text_primary),
                                                )
                                                .truncate(),
                                            );
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                ui.label(
                                                    RichText::new(format!("{cnt}x"))
                                                        .font(theme::stats_font(11.5))
                                                        .color(theme::p().text_muted),
                                                );
                                            });
                                        });
                                        ui.add_space(2.0);
                                    }
                                }

                                ui.add_space(8.0);
                                ui.separator();
                                ui.add_space(8.0);
                                ui.label(
                                    RichText::new("Models Used")
                                        .size(13.0)
                                        .strong()
                                        .color(theme::p().text_primary),
                                );
                                ui.add_space(4.0);
                                let mut models: Vec<&ModelUsageEntry> =
                                    stats.model_usage.values().collect();
                                models.sort_by(|a, b| {
                                    b.loads.cmp(&a.loads).then_with(|| b.messages.cmp(&a.messages))
                                });
                                if models.is_empty() {
                                    ui.label(
                                        RichText::new("No model loads recorded yet")
                                            .size(12.0)
                                            .color(theme::p().text_muted),
                                    );
                                } else {
                                    for m in models.into_iter().take(6) {
                                        ui.horizontal(|ui| {
                                            ui.set_width(inner);
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(&m.name)
                                                        .size(12.0)
                                                        .color(theme::p().text_primary),
                                                )
                                                .truncate(),
                                            );
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                ui.label(
                                                    RichText::new(format!("{} loads", m.loads))
                                                        .font(theme::stats_font(11.5))
                                                        .color(theme::p().text_muted),
                                                );
                                            });
                                        });
                                    }
                                }
                            },
                        );
                    });
            };

            render_themes_and_models(ui, avail_w);
        });

    action
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ChatMessage, MessageVersion};

    #[test]
    fn stats_memory_tracks_words_themes_hours_and_persists() {
        let mut stats = UserStatsMemory::default();
        stats.observe_message_at(
            "Elena whispers near the tavern lantern while drawing her silver sword.",
            Role::User,
            "Moonlit Tavern",
            true,
            22,
        );
        stats.observe_message_at(
            "The magic sword gleams inside the tavern by the tavern table.",
            Role::User,
            "Moonlit Tavern",
            true,
            22,
        );
        stats.observe_message_at(
            "Lantern light flickered along the oak floorboards and flickered near the tide.",
            Role::Assistant,
            "Moonlit Tavern",
            true,
            22,
        );
        stats.observe_generation_speed(Some(42.5));
        stats.observe_model_load("llama-3.2-3b-q4");
        stats.observe_summary_created();
        stats.tick_active_seconds(5400);

        assert_eq!(stats.most_common_word().map(|(w, c)| (w, c)), Some(("tavern", 3)));
        assert_eq!(
            stats.top_ai_words(1).into_iter().next(),
            Some(("flickered", 2))
        );
        assert!(stats.total_user_words >= 20);
        assert!(stats.total_assistant_words >= 10);
        assert_eq!(stats.avg_ai_tps(), Some(42.5));
        assert_eq!(
            stats.most_common_theme().map(|(t, _)| t),
            Some("Roleplay & Story")
        );
        assert_eq!(stats.favourite_thing_to_do(), "Story Continuation & Long RP");
        assert!(stats.formatted_hours_spent().contains("1.5 hrs"));
        assert!(stats.peak_hour_label().contains("10:00 PM"));

        let dir = std::env::temp_dir().join(format!(
            "lcs_stats_test_{}",
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(1)
        ));
        let _ = fs::remove_dir_all(&dir);
        stats.save_to(&dir);
        let reloaded = UserStatsMemory::load_from(&dir);
        assert_eq!(reloaded.total_active_secs, 5400);
        assert_eq!(reloaded.total_summaries_created, 1);
        assert_eq!(reloaded.word_counts.get("tavern").copied(), Some(3));

        // Ensure archive seeding works cleanly once
        let mut archive_stats = UserStatsMemory::default();
        let mut chat = ChatSession::default();
        chat.title = "Rust Backend".into();
        chat.messages.push(ChatMessage {
            id: 1,
            role: Role::User,
            versions: vec![MessageVersion {
                content: "Debug the rust cargo compile error in async server.".into(),
                reasoning: None,
                attachments: Vec::new(),
                tokens_per_sec: None,
                ttft_secs: None,
                gen_secs: None,
                stop_reason: None,
                created_at: 1733400000000,
            }],
            selected_version: 0,
        });
        archive_stats.seed_from_chats_once(&[chat], 2);
        assert_eq!(
            archive_stats.most_common_theme().map(|(t, _)| t),
            Some("Coding & Technical")
        );
        assert_eq!(archive_stats.total_summaries_created, 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stats_filter_speaker_prefixes_and_cluster_similar_phrases() {
        let mut stats = UserStatsMemory::default();
        stats.observe_message_at(
            "Ram: I opened the heavy oak door cautiously.\nRam: She whispered softly near the hearth.",
            Role::User,
            "Evening",
            false,
            20,
        );
        stats.observe_message_at(
            "Geetanjali: She whispers softly beside the heavy oak door tonight.\nRam: Listening closely in silence.",
            Role::Assistant,
            "Evening",
            false,
            20,
        );

        let user_words: Vec<&str> = stats.top_user_words(10).into_iter().map(|(w, _)| w).collect();
        let ai_words: Vec<&str> = stats.top_ai_words(10).into_iter().map(|(w, _)| w).collect();
        assert!(!user_words.contains(&"ram"), "speaker 'ram' leaked into user words: {user_words:?}");
        assert!(!ai_words.contains(&"ram"), "speaker 'ram' leaked into ai words: {ai_words:?}");
        assert!(
            !ai_words.contains(&"geetanjali"),
            "speaker 'geetanjali' leaked into ai words: {ai_words:?}"
        );

        let combined = stats.top_combined_phrases(10);
        let heavy_hit = combined
            .iter()
            .find(|(p, _, _)| p.contains("heavy oak door"))
            .map(|(_, c, _)| *c);
        assert_eq!(heavy_hit, Some(2), "expected 'heavy oak door' combined phrase count 2, got {combined:?}");

        let whisper_cluster = combined
            .iter()
            .find(|(p, _, sim)| {
                p.contains("softly") && (p.contains("whisper") || sim.iter().any(|s| s.contains("whisper")))
            });
        assert!(
            whisper_cluster.is_some(),
            "expected 'whispered softly' & 'whispers softly' clustered, got {combined:?}"
        );
        assert_eq!(whisper_cluster.unwrap().1, 2);

        // Verify legacy v0 stats cleanly rebuild phrases & purge speaker names while preserving active hours
        let mut legacy = UserStatsMemory::default();
        legacy.stats_extract_version = 0;
        legacy.seeded_from_archive = true;
        legacy.total_active_secs = 7200;
        legacy.total_user_words = 100;
        legacy.user_word_counts.insert("ram".into(), 99);
        let mut chat = ChatSession::default();
        chat.messages.push(ChatMessage {
            id: 1,
            role: Role::User,
            versions: vec![MessageVersion {
                content: "Ram: stepped onto the wooden dock.\nGeetanjali: stepped onto the wooden dock.".into(),
                reasoning: None,
                attachments: Vec::new(),
                tokens_per_sec: None,
                ttft_secs: None,
                gen_secs: None,
                stop_reason: None,
                created_at: 1733400000000,
            }],
            selected_version: 0,
        });
        legacy.backfill_split_from_chats_if_needed(&[chat]);
        assert_eq!(legacy.total_active_secs, 7200);
        assert!(!legacy.user_word_counts.contains_key("ram"));
        assert!(!legacy.user_word_counts.contains_key("geetanjali"));
        assert!(legacy.top_user_phrases(5).iter().any(|(p, _, _)| p.contains("wooden dock")));
    }
}
