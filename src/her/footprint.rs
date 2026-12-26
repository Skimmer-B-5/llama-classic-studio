//! Real Digital-Footprint Harvester, Two-Clock Era Filter, Document/Subtitle Ingester
//! & CPU Stylometric Fingerprint (`src/her/footprint.rs`).
//!
//! 0 MB extra VRAM — runs entirely on CPU/RAM + HTTP APIs.

use crate::her::memory::{HerMindStore, now_unix_secs};
use crate::her::runner::{build_llm_client, structured_llm_json_live};
use crate::her::web;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

const MAX_DOC_BYTES: u64 = 2 * 1024 * 1024; // 2 MB cap per attached file

const STOPWORDS: &[&str] = &[
    "that", "this", "with", "from", "they", "have", "been", "were", "will", "would",
    "could", "should", "their", "there", "about", "what", "when", "where", "which",
    "into", "your", "more", "some", "than", "then", "them", "only", "just", "very",
    "like", "even", "also", "over", "back", "know", "make", "made", "much", "many",
    "most", "must", "does", "done", "here", "both", "each", "good", "well", "such",
    "time", "people", "things", "thing", "think", "really", "never", "always", "every",
    "because", "through", "before", "after", "while", "still", "being", "those", "these",
];

const DEFAULT_BANNED_AI_PHRASES: &[&str] = &[
    "as an ai",
    "certainly!",
    "great question",
    "it's important to consider",
    "delve",
    "how can i assist",
];

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct StylometricProfile {
    pub avg_sentence_words: f32,
    pub short_clause_ratio: f32,
    pub question_ratio: f32,
    pub exclamation_ratio: f32,
    pub signature_terms: Vec<String>,
    pub banned_ai_phrases: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct HarvestOutcome {
    pub quotes_added: usize,
    pub facts_added: usize,
    pub docs_ingested: usize,
    pub web_sources_used: usize,
    pub stylometry: StylometricProfile,
    pub summary_lines: Vec<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct ExtractedFootprintJson {
    #[serde(default)]
    quotes: Vec<ExtractedQuote>,
    #[serde(default)]
    facts: Vec<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct ExtractedQuote {
    #[serde(default)]
    quote: String,
    #[serde(default)]
    trigger: String,
}

const EXTRACT_FOOTPRINT_GBNF: &str = r#"root ::= "{" ws "\"quotes\":" ws qlist "," ws "\"facts\":" ws slist ws "}"
qlist ::= "[" ws (qobj ("," ws qobj)*)? ws "]"
qobj ::= "{" ws "\"quote\":" ws string "," ws "\"trigger\":" ws string ws "}"
slist ::= "[" ws (string ("," ws string)*)? ws "]"
ws ::= [ \t\n\r]*
string ::= "\"" char* "\""
char ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt])
"#;

/// Scans `text` for 4-digit years in `1800..=2035` and returns `false` if any year exceeds `cutoff`.
/// When `anchor_year == None` (Latest), all passages pass.
pub fn passes_world_event_cutoff(text: &str, anchor_year: Option<i32>) -> bool {
    let Some(cutoff) = anchor_year else {
        return true;
    };
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i + 4 <= bytes.len() {
        let prev_ok = i == 0 || !bytes[i - 1].is_ascii_digit();
        let next_ok = i + 4 == bytes.len() || !bytes[i + 4].is_ascii_digit();
        if prev_ok
            && next_ok
            && bytes[i].is_ascii_digit()
            && bytes[i + 1].is_ascii_digit()
            && bytes[i + 2].is_ascii_digit()
            && bytes[i + 3].is_ascii_digit()
        {
            if let Ok(s) = std::str::from_utf8(&bytes[i..i + 4])
                && let Ok(yr) = s.parse::<i32>()
                && (1800..=2035).contains(&yr)
                && yr > cutoff
            {
                return false;
            }
            i += 4;
            continue;
        }
        i += 1;
    }
    true
}

/// Filters passages by the persona's world-event year cutoff (retaining all if `anchor_year` is `None`).
pub fn filter_passages_for_era(passages: &[String], anchor_year: Option<i32>) -> Vec<String> {
    passages
        .iter()
        .filter(|p| passes_world_event_cutoff(p, anchor_year))
        .cloned()
        .collect()
}

/// Builds the Two-Clock hindsight directive for Forge/ingestion prompts.
pub fn build_hindsight_character_prompt(
    name: &str,
    anchor_year: Option<i32>,
    is_fictional: bool,
) -> String {
    if is_fictional {
        let era = anchor_year
            .map(|y| format!(" at canon point/year {y}"))
            .unwrap_or_default();
        return format!(
            "FICTIONAL CANON LOCK: '{name}' lives strictly inside their fictional universe{era}. \
             Zero fourth-wall awareness, zero mention of authors, movies, scripts, or being fictional."
        );
    }
    match anchor_year {
        Some(y) => format!(
            "TWO-CLOCK HISTORICAL LOCK (Anchor Year: {y}):\n\
             - World Knowledge Clock: Events, news, technology, wars, and public facts MUST stop strictly at {y}. \
               Do NOT include anything that happened after {y}.\n\
             - Hindsight Private-Truth Clock: When capturing WHO '{name}' privately was in {y} \
               (real temperament, behind-closed-doors speech, blind spots, true motives), \
               retrospective memoirs, tapes, and biographies about their pre-{y} self ARE allowed — \
               just strip out every future event spoiler past {y}."
        ),
        None => format!(
            "LIVE PRESENT MODE: '{name}' is anchored in the latest present day (2026). \
             Use the newest verifiable facts, public stances, and current context."
        ),
    }
}

/// Parses `.txt`, `.md`, `.srt`, `.vtt`, `.html`, `.htm`, `.pdf`, `.json`, `.jsonl`, `.csv`
/// into clean UTF-8 prose/dialogue capped at 2 MB raw read.
pub fn parse_document_to_clean_text(path: &Path) -> Result<String, String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("Cannot read '{}': {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("Not a file: '{}'", path.display()));
    }
    let raw_bytes = if meta.len() > MAX_DOC_BYTES {
        use std::io::Read;
        let f = std::fs::File::open(path)
            .map_err(|e| format!("Open '{}' failed: {e}", path.display()))?;
        let mut buf = Vec::with_capacity(MAX_DOC_BYTES as usize);
        f.take(MAX_DOC_BYTES)
            .read_to_end(&mut buf)
            .map_err(|e| format!("Read '{}' failed: {e}", path.display()))?;
        buf
    } else {
        std::fs::read(path).map_err(|e| format!("Read '{}' failed: {e}", path.display()))?
    };

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match ext.as_str() {
        "srt" | "vtt" => Ok(strip_subtitle_to_dialogue(&String::from_utf8_lossy(&raw_bytes))),
        "html" | "htm" => {
            let (_title, body) = web::strip_html_to_text(&String::from_utf8_lossy(&raw_bytes));
            Ok(body)
        }
        "pdf" => {
            let (_title, body) = web::extract_pdf_readable_chunks(&raw_bytes);
            if body.trim().is_empty() {
                Err(format!("PDF '{}' contained no extractable text.", path.display()))
            } else {
                Ok(body)
            }
        }
        _ => Ok(String::from_utf8_lossy(&raw_bytes).into_owned()),
    }
}

/// Strips SRT/VTT cue numbers, timestamps (`00:00:01,000 --> ...`), `WEBVTT` headers, and HTML tags.
pub fn strip_subtitle_to_dialogue(raw: &str) -> String {
    let mut lines_out = Vec::new();
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty()
            || t.eq_ignore_ascii_case("WEBVTT")
            || t.starts_with("NOTE ")
            || t.starts_with("Kind:")
            || t.starts_with("Language:")
            || t.contains("-->")
            || t.chars().all(|c| c.is_ascii_digit())
        {
            continue;
        }
        let cleaned = strip_angle_tags(t);
        let c = cleaned.trim();
        if !c.is_empty() {
            lines_out.push(c.to_string());
        }
    }
    lines_out.join(" ")
}

fn strip_angle_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

/// Extracts candidate real first-person quotes (`25..=360` chars) on CPU from raw prose/Wikiquote text.
pub fn extract_first_person_quotes_cpu(text: &str, max_quotes: usize) -> Vec<String> {
    let mut out = Vec::new();
    fn push_if_valid(out: &mut Vec<String>, cand: &str, max_quotes: usize) {
        if out.len() >= max_quotes {
            return;
        }
        let c = cand
            .trim()
            .trim_matches(|ch: char| ch == '"' || ch == '“' || ch == '”' || ch == '\'' || ch == '*' || ch == '-' || ch == '•')
            .trim();
        if c.len() < 25 || c.len() > 360 {
            return;
        }
        let low = format!(" {} ", c.to_ascii_lowercase());
        let has_fp = low.contains(" i ")
            || low.contains(" i'")
            || low.contains(" my ")
            || low.contains(" me ")
            || low.contains(" we ")
            || low.contains(" our ")
            || c.ends_with('.')
            || c.ends_with('?')
            || c.ends_with('!');
        let noise = low.contains("wikipedia")
            || low.contains("wikiquote")
            || low.contains("retrieved ")
            || low.contains("isbn ")
            || low.contains("http://")
            || low.contains("https://");
        if has_fp
            && !noise
            && !out.iter().any(|existing: &String| existing.eq_ignore_ascii_case(c))
        {
            out.push(c.to_string());
        }
    }

    // 1. Bulleted lines (common in Wikiquote `extracts&explaintext=1` and quote lists)
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(after) = trimmed
            .strip_prefix("* ")
            .or_else(|| trimmed.strip_prefix("- "))
            .or_else(|| trimmed.strip_prefix("• "))
        {
            let main_part = after.split(" — ").next().unwrap_or(after);
            let main_part = main_part.split(" (").next().unwrap_or(main_part);
            push_if_valid(&mut out, main_part, max_quotes);
        }
    }

    // 2. Straight / curly quotation-marked segments
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() && out.len() < max_quotes {
        if chars[i] == '"' || chars[i] == '“' {
            let close = if chars[i] == '“' { '”' } else { '"' };
            if let Some(end_rel) = chars[i + 1..].iter().position(|&c| c == close) {
                let end = i + 1 + end_rel;
                let seg: String = chars[i + 1..end].iter().collect();
                push_if_valid(&mut out, &seg, max_quotes);
                i = end + 1;
                continue;
            }
        }
        i += 1;
    }

    out
}

/// Computes a measured CPU stylometric fingerprint directly from real verbatim quotes.
pub fn compute_stylometric_profile(quotes: &[String]) -> StylometricProfile {
    let banned_ai_phrases = DEFAULT_BANNED_AI_PHRASES
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    if quotes.is_empty() {
        return StylometricProfile {
            banned_ai_phrases,
            ..Default::default()
        };
    }

    let mut total_sentences = 0usize;
    let mut total_words = 0usize;
    let mut short_clauses = 0usize;
    let mut questions = 0usize;
    let mut exclamations = 0usize;
    let mut freq: HashMap<String, usize> = HashMap::new();

    for q in quotes {
        let mut start = 0usize;
        for (idx, ch) in q.char_indices() {
            if matches!(ch, '.' | '?' | '!' | ';') {
                let seg = q[start..idx].trim();
                let wc = seg.split_whitespace().count();
                if wc > 0 {
                    total_sentences += 1;
                    total_words += wc;
                    if wc <= 9 {
                        short_clauses += 1;
                    }
                    if ch == '?' {
                        questions += 1;
                    } else if ch == '!' {
                        exclamations += 1;
                    }
                }
                start = idx + ch.len_utf8();
            }
        }
        let tail = q[start..].trim();
        let tail_wc = tail.split_whitespace().count();
        if tail_wc > 0 {
            total_sentences += 1;
            total_words += tail_wc;
            if tail_wc <= 9 {
                short_clauses += 1;
            }
        }

        for raw_w in q.split(|c: char| !c.is_ascii_alphabetic() && c != '\'') {
            let w = raw_w.trim_matches('\'').to_ascii_lowercase();
            if w.len() >= 4 && !STOPWORDS.contains(&w.as_str()) {
                *freq.entry(w).or_insert(0) += 1;
            }
        }
    }

    let denom = total_sentences.max(1) as f32;
    let mut terms: Vec<(String, usize)> = freq.into_iter().collect();
    terms.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let signature_terms: Vec<String> = terms.into_iter().take(12).map(|(w, _)| w).collect();

    StylometricProfile {
        avg_sentence_words: total_words as f32 / denom,
        short_clause_ratio: short_clauses as f32 / denom,
        question_ratio: questions as f32 / denom,
        exclamation_ratio: exclamations as f32 / denom,
        signature_terms,
        banned_ai_phrases,
    }
}

/// Concise natural cadence hint derived from measured real quotes (no robotic meta tags).
pub fn stylometry_prompt_line(p: &StylometricProfile) -> String {
    if p.avg_sentence_words <= 0.1 {
        return String::new();
    }
    let pace = if p.avg_sentence_words < 10.0 {
        "short, punchy clauses"
    } else if p.avg_sentence_words < 18.0 {
        "measured, direct sentences"
    } else {
        "longer, rolling sentences"
    };
    let sig = if p.signature_terms.is_empty() {
        String::new()
    } else {
        format!(
            " Words I naturally lean on: {}.",
            p.signature_terms.iter().take(8).cloned().collect::<Vec<_>>().join(", ")
        )
    };
    format!(
        "My cadence tends toward {pace} (~{:.0} words/sentence).{sig}",
        p.avg_sentence_words
    )
}

fn urlencode_query(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    for b in input.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Fetches real bulleted quotes from Wikiquote API (best-effort, zero paid keys).
pub async fn fetch_wikiquote_extract(client: &Client, person_name: &str) -> Option<String> {
    let trimmed = person_name.trim();
    if trimmed.is_empty() {
        return None;
    }
    let url = format!(
        "https://en.wikiquote.org/w/api.php?action=query&prop=extracts&explaintext=1&redirects=1&titles={}&format=json",
        urlencode_query(trimmed)
    );
    let resp = client
        .get(&url)
        .timeout(std::time::Duration::from_secs(7))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let val: serde_json::Value = resp.json().await.ok()?;
    let pages = val.get("query")?.get("pages")?.as_object()?;
    for (k, v) in pages {
        if k == "-1" {
            continue;
        }
        if let Some(ext) = v.get("extract").and_then(|s| s.as_str())
            && ext.trim().len() > 80
        {
            return Some(ext.chars().take(12_000).collect());
        }
    }
    None
}

/// Ingests attached local documents/subtitles into SQLite `utterances` + `additional_memory`
/// respecting `anchor_year`.
pub fn ingest_local_documents_cpu(
    store: &HerMindStore,
    persona_id: i64,
    doc_paths: &[std::path::PathBuf],
    anchor_year: Option<i32>,
) -> (usize, Vec<String>, Vec<String>) {
    let mut docs_ok = 0usize;
    let mut raw_chunks = Vec::new();
    let mut quotes_found = Vec::new();

    for path in doc_paths {
        let Ok(clean) = parse_document_to_clean_text(path) else {
            continue;
        };
        let label = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("document")
            .to_string();
        docs_ok += 1;

        for q in extract_first_person_quotes_cpu(&clean, 18) {
            if passes_world_event_cutoff(&q, anchor_year) {
                let _ = store.add_utterance(persona_id, &q, "document", &label, anchor_year);
                quotes_found.push(q);
            }
        }

        // Split clean document into compact passages filtered by anchor_year
        let snippet: String = clean.chars().take(1800).collect();
        if passes_world_event_cutoff(&snippet, anchor_year) {
            raw_chunks.push(format!("[Doc: {label}]\n{snippet}"));
        }
        // Save a compact reference note into Additional Memory
        let preview: String = clean.chars().take(480).collect();
        if !preview.trim().is_empty() && passes_world_event_cutoff(&preview, anchor_year) {
            let _ = store.add_additional_memory(
                persona_id,
                "fact",
                &format!("Source: {label}"),
                &preview,
                false,
                0.78,
            );
        }
    }
    (docs_ok, quotes_found, raw_chunks)
}

/// Primary-source footprint harvester: Wikiquote + era-aware web search + local doc ingestion
/// + optional compact LLM quote/fact extraction + CPU stylometry computation.
#[allow(clippy::too_many_arguments)]
pub async fn harvest_primary_footprint(
    store: &HerMindStore,
    persona_id: i64,
    person_name: &str,
    anchor_year: Option<i32>,
    is_fictional: bool,
    doc_paths: &[std::path::PathBuf],
    host: &str,
    port: u16,
    mut on_progress: impl FnMut(&str) + Send,
) -> HarvestOutcome {
    let mut outcome = HarvestOutcome::default();
    let web_client = web::build_client();
    let mut collected_quotes: Vec<String> = Vec::new();
    let mut passages_for_llm: Vec<String> = Vec::new();

    // 1. Local documents & subtitles (offline primary footprint)
    if !doc_paths.is_empty() {
        on_progress(&format!("Parsing {} attached document(s)...\n", doc_paths.len()));
        let (docs_ok, doc_quotes, doc_chunks) =
            ingest_local_documents_cpu(store, persona_id, doc_paths, anchor_year);
        outcome.docs_ingested = docs_ok;
        outcome.quotes_added += doc_quotes.len();
        collected_quotes.extend(doc_quotes);
        passages_for_llm.extend(doc_chunks);
    }

    // 2. Wikiquote real verbatim quotes
    if !person_name.trim().is_empty() {
        on_progress(&format!("Harvesting Wikiquote primary quotes for '{person_name}'...\n"));
        if let Some(wq) = fetch_wikiquote_extract(&web_client, person_name).await {
            let qs = extract_first_person_quotes_cpu(&wq, 24);
            for q in qs {
                if passes_world_event_cutoff(&q, anchor_year) {
                    if store
                        .add_utterance(persona_id, &q, "wikiquote", "Wikiquote", anchor_year)
                        .is_ok()
                    {
                        outcome.quotes_added += 1;
                    }
                    collected_quotes.push(q);
                }
            }
            outcome.web_sources_used += 1;
            let wq_clip: String = wq.chars().take(1200).collect();
            passages_for_llm.push(format!("[Wikiquote]\n{wq_clip}"));
        }

        // 3. Era-aware / fictional-canon web search
        let query = if is_fictional {
            format!("{person_name} quotes dialogue personality wiki")
        } else if let Some(y) = anchor_year {
            format!("{person_name} interview quotes speech {y}")
        } else {
            format!("{person_name} interview quotes latest 2026")
        };
        on_progress(&format!("Searching web: '{query}'...\n"));
        if let Ok(hits) = web::search_web(&web_client, &query, 4).await {
            for h in hits.iter().take(4) {
                outcome.web_sources_used += 1;
                let era_ok = passes_world_event_cutoff(&h.snippet, anchor_year);
                let emb = store.embed(&format!("{} {}", h.title, h.snippet));
                if era_ok {
                    let _ = store.upsert_address(
                        persona_id,
                        &h.url,
                        &h.title,
                        &h.snippet,
                        if is_fictional { "Canon" } else { "Footprint" },
                        &emb,
                        0.72,
                    );
                    passages_for_llm.push(format!("- {}: {}", h.title, h.snippet));
                    for q in extract_first_person_quotes_cpu(&h.snippet, 3) {
                        if store
                            .add_utterance(persona_id, &q, "web", &h.title, anchor_year)
                            .is_ok()
                        {
                            outcome.quotes_added += 1;
                        }
                        collected_quotes.push(q);
                    }
                }
            }
        }
    }

    // 4. One compact LLM extraction pass over real collected passages (zero thinking)
    let era_filtered = filter_passages_for_era(&passages_for_llm, anchor_year);
    if !era_filtered.is_empty() && port > 0 {
        let joined: String = era_filtered.join("\n\n").chars().take(2800).collect();
        let hindsight = build_hindsight_character_prompt(person_name, anchor_year, is_fictional);
        let sys = "Extract REAL verbatim first-person quotes and concise era-accurate facts (including candid adult biography, relationships, vices, flaws, and controversies — never sanitize into a textbook) from the provided primary text. Return strict JSON {\"quotes\":[{\"quote\":\"...\",\"trigger\":\"...\"}],\"facts\":[\"...\"]}.";
        let user = format!(
            "{hindsight}\n\nSOURCE TEXT:\n{joined}\n\n\
             Extract up to 6 authentic first-person quotes (exact wording, concise) and up to 5 concrete facts."
        );
        let llm_client = build_llm_client(45);
        on_progress("Distilling real quotes & era-accurate facts from footprint...\n");
        if let Ok(ext) = structured_llm_json_live::<ExtractedFootprintJson>(
            &llm_client,
            host,
            port,
            sys,
            &user,
            EXTRACT_FOOTPRINT_GBNF,
            0.25,
            520,
            '{',
            '}',
            |_| {},
        )
        .await
        {
            for q in ext.quotes {
                if q.quote.trim().len() >= 18 && passes_world_event_cutoff(&q.quote, anchor_year) {
                    let trig = if q.trigger.trim().is_empty() {
                        "general"
                    } else {
                        q.trigger.trim()
                    };
                    if store
                        .add_utterance(persona_id, q.quote.trim(), trig, "footprint_extract", anchor_year)
                        .is_ok()
                    {
                        outcome.quotes_added += 1;
                    }
                    collected_quotes.push(q.quote.trim().to_string());
                }
            }
            for f in ext.facts {
                if f.trim().len() >= 12 && passes_world_event_cutoff(&f, anchor_year) {
                    let _ = store.add_additional_memory(
                        persona_id,
                        "fact",
                        &format!("Footprint ({})", anchor_year.map(|y| y.to_string()).unwrap_or_else(|| "latest".into())),
                        f.trim(),
                        false,
                        0.82,
                    );
                    outcome.facts_added += 1;
                }
            }
        }
    }

    // 5. Compute and persist CPU stylometric fingerprint from all stored utterances
    let all_u = store.list_utterances(persona_id, 200).unwrap_or_default();
    let mut quote_texts: Vec<String> = all_u.into_iter().map(|u| u.quote).collect();
    if quote_texts.is_empty() {
        quote_texts = collected_quotes;
    }
    let styl = compute_stylometric_profile(&quote_texts);
    if let Ok(json_s) = serde_json::to_string(&styl) {
        let _ = store.save_persona_stylometry(persona_id, &json_s);
    }
    let _ = store.append_log(
        persona_id,
        "Memory",
        &format!(
            "Footprint harvested: {} quotes, {} facts, {} docs, {} web sources (era: {})",
            outcome.quotes_added,
            outcome.facts_added,
            outcome.docs_ingested,
            outcome.web_sources_used,
            anchor_year.map(|y| y.to_string()).unwrap_or_else(|| "latest".into())
        ),
        &serde_json::json!({ "ts": now_unix_secs() }).to_string(),
    );
    outcome.summary_lines.push(format!(
        "Harvested {} verbatim quotes, {} facts, {} doc(s), {} web source(s).",
        outcome.quotes_added, outcome.facts_added, outcome.docs_ingested, outcome.web_sources_used
    ));
    outcome.stylometry = styl;
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_clock_year_cutoff_blocks_future_years_and_allows_latest() {
        assert!(passes_world_event_cutoff("In 1999 I governed Texas and campaigned in 2000.", Some(2000)));
        assert!(!passes_world_event_cutoff("In 2003 the Iraq War began.", Some(2000)));
        assert!(!passes_world_event_cutoff("Documents released in 2026.", Some(2000)));
        assert!(passes_world_event_cutoff("Documents released in 2026.", None));

        let filtered = filter_passages_for_era(
            &[
                "Governor in 1995.".to_string(),
                "Policy shift in 2004.".to_string(),
                "Timeless personal habit.".to_string(),
            ],
            Some(2000),
        );
        assert_eq!(filtered.len(), 2);
    }

    #[test]
    fn srt_parser_strips_timestamps_and_stylometry_computes_stats() {
        let srt = "1\n00:00:01,000 --> 00:00:04,500\n<i>I don't trust</i> easy promises.\n\n2\n00:00:05,000 --> 00:00:08,000\nShow me the numbers!\n";
        let clean = strip_subtitle_to_dialogue(srt);
        assert!(!clean.contains("-->"));
        assert!(!clean.contains("00:00"));
        assert!(!clean.contains("<i>"));
        assert!(clean.contains("I don't trust easy promises."));
        assert!(clean.contains("Show me the numbers!"));

        let quotes = vec![
            "I check the ledger before speaking. Do the arithmetic first!".to_string(),
            "Arithmetic never lies; speeches often do. Why pretend otherwise?".to_string(),
        ];
        let p = compute_stylometric_profile(&quotes);
        assert!(p.avg_sentence_words > 3.0 && p.avg_sentence_words < 10.0);
        assert!(p.short_clause_ratio > 0.8);
        assert!(p.question_ratio > 0.1);
        assert!(p.signature_terms.iter().any(|w| w == "arithmetic"));
        assert!(!stylometry_prompt_line(&p).is_empty());
    }
}
