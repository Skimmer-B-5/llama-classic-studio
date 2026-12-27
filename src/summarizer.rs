use crate::server::extract_think_blocks;
use crate::types::{
    next_unique_id, ChatSession, ConversationSummaryRecord, Role, SummaryChunkRecord, SummaryMode,
};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;

pub const CONTINUATION_HEADING: &str = "CURRENT SCENE — CONTINUATION POINT";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerSource {
    BackendEndpoint,
    HeuristicFallback,
}

impl TokenizerSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::BackendEndpoint => "Backend /tokenize",
            Self::HeuristicFallback => "Token Estimator (offline fallback)",
        }
    }
}

#[derive(Debug, Clone)]
pub enum SummaryProgressMsg {
    Started {
        job_id: u64,
        chat_id: String,
        summary_id: String,
        original_token_count: usize,
        total_chunks: usize,
        tokenizer_source: TokenizerSource,
    },
    Stage {
        job_id: u64,
        fraction: f32,
        label: String,
    },
    LiveText {
        job_id: u64,
        content: String,
    },
    ChunkCompleted {
        job_id: u64,
        summary_id: String,
        chunk: SummaryChunkRecord,
    },
    Completed {
        job_id: u64,
        record: ConversationSummaryRecord,
    },
    Failed {
        job_id: u64,
        summary_id: String,
        error: String,
        partial_chunks: Vec<SummaryChunkRecord>,
    },
}

#[derive(Debug, Clone)]
pub struct TranscriptTurn {
    pub msg_idx: usize,
    pub role_label: String,
    pub formatted: String,
    pub token_count: usize,
}

#[derive(Debug, Clone)]
pub struct TranscriptChunk {
    pub chunk_index: usize,
    pub start_msg_idx: usize,
    pub end_msg_idx: usize,
    pub combined_text: String,
    pub token_count: usize,
    pub has_overlap: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkBudgets {
    pub max_chunk_input_tokens: usize,
    pub chunk_output_tokens: usize,
    pub overlap_tokens: usize,
    pub synthesis_input_budget: usize,
    pub synthesis_output_tokens: usize,
    pub verbatim_tail_budget: usize,
}

#[derive(Debug, Clone)]
pub struct SummaryValidation {
    pub normalized_text: String,
    pub warnings: Vec<String>,
}

/// Word/punctuation/CJK-aware offline token estimator used when `/tokenize` is unavailable.
pub fn estimate_tokens_accurate(text: &str) -> usize {
    if text.trim().is_empty() {
        return 0;
    }
    let mut est = 0usize;
    let mut ascii_word_len = 0usize;
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            ascii_word_len += 1;
        } else {
            if ascii_word_len > 0 {
                est += (ascii_word_len + 3) / 4;
                ascii_word_len = 0;
            }
            if ch.is_whitespace() {
                if ch == '\n' {
                    est += 1;
                }
            } else if ch.is_ascii_punctuation() {
                est += 1;
            } else {
                // Non-ASCII / emoji / CJK often consumes 1-2 tokens per character
                est += 1;
            }
        }
    }
    if ascii_word_len > 0 {
        est += (ascii_word_len + 3) / 4;
    }
    // Never underestimate dense text relative to chars/4
    let char_floor = (text.chars().count() + 3) / 4;
    est.max(char_floor).max(1)
}

pub async fn count_tokens_with_backend(
    client: &reqwest::Client,
    host: &str,
    port: u16,
    text: &str,
) -> Option<usize> {
    let url = format!("http://{host}:{port}/tokenize");
    let body = json!({
        "content": text,
        "add_special": false,
    });
    let resp = tokio::time::timeout(
        Duration::from_secs(4),
        client.post(&url).json(&body).send(),
    )
    .await
    .ok()?
    .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let val: Value = resp.json().await.ok()?;
    val.get("tokens")
        .and_then(|v| v.as_array())
        .map(|arr| arr.len())
}

pub async fn count_tokens_live_or_fallback(
    client: &reqwest::Client,
    host: &str,
    port: u16,
    text: &str,
    try_backend: bool,
) -> (usize, TokenizerSource) {
    if text.is_empty() {
        return (
            0,
            if try_backend {
                TokenizerSource::BackendEndpoint
            } else {
                TokenizerSource::HeuristicFallback
            },
        );
    }
    if try_backend
        && let Some(n) = count_tokens_with_backend(client, host, port, text).await
    {
        return (n.max(1), TokenizerSource::BackendEndpoint);
    }
    (
        estimate_tokens_accurate(text),
        TokenizerSource::HeuristicFallback,
    )
}

pub fn extract_chronological_turns(chat: &ChatSession) -> Vec<TranscriptTurn> {
    let mut turns = Vec::new();
    for (idx, msg) in chat.messages.iter().enumerate() {
        let Some(ver) = msg.current() else {
            continue;
        };
        let role_label = match msg.role {
            Role::User => "User",
            Role::Assistant => "Assistant",
            Role::System => "System",
        }
        .to_string();
        let (_, answer) = extract_think_blocks(&ver.content, ver.reasoning.as_deref());
        let body = if answer.trim().is_empty() {
            ver.content.trim()
        } else {
            answer.trim()
        };
        if body.is_empty() && ver.attachments.is_empty() {
            continue;
        }
        let mut formatted = format!("[Turn {} | {}]", idx + 1, role_label);
        if !ver.attachments.is_empty() {
            let names: Vec<&str> = ver
                .attachments
                .iter()
                .map(|a| a.file_name.as_str())
                .collect();
            formatted.push_str(&format!(" [Attachments: {}]", names.join(", ")));
        }
        if !body.is_empty() {
            formatted.push('\n');
            formatted.push_str(body);
        }
        let token_count = estimate_tokens_accurate(&formatted);
        turns.push(TranscriptTurn {
            msg_idx: idx,
            role_label,
            formatted,
            token_count,
        });
    }
    turns
}

pub fn compute_chunk_budgets(
    n_ctx: u32,
    mode: SummaryMode,
    target_summary_tokens: Option<usize>,
) -> ChunkBudgets {
    let ctx = (n_ctx as usize).max(512);
    let desired_out = target_summary_tokens
        .unwrap_or_else(|| mode.default_target_tokens())
        .clamp(250, 8192);

    let prompt_overhead = (ctx / 5).clamp(240, 520);
    let chunk_output_tokens = desired_out.min(ctx / 3).max(160);
    let synthesis_output_tokens = desired_out.min((ctx * 2) / 5).max(180);

    let max_chunk_input_tokens = ctx
        .saturating_sub(prompt_overhead + chunk_output_tokens)
        .max(128);
    let synthesis_input_budget = ctx
        .saturating_sub(prompt_overhead + synthesis_output_tokens + 64)
        .max(128);
    let overlap_tokens = (max_chunk_input_tokens / 10)
        .clamp(24, 320)
        .min(max_chunk_input_tokens / 3);
    let verbatim_tail_budget = (synthesis_input_budget / 4).clamp(64, 650);

    ChunkBudgets {
        max_chunk_input_tokens,
        chunk_output_tokens,
        overlap_tokens,
        synthesis_input_budget,
        synthesis_output_tokens,
        verbatim_tail_budget,
    }
}

/// Splits an arbitrary string strictly under `max_tokens` without dropping any text,
/// preferring paragraph, line, sentence, word, and finally character boundaries.
pub fn split_text_to_token_budget(
    text: &str,
    max_tokens: usize,
    token_fn: &dyn Fn(&str) -> usize,
) -> Vec<String> {
    let max_t = max_tokens.max(16);
    if token_fn(text) <= max_t {
        return vec![text.to_string()];
    }

    // Try delimiter tiers in order from coarse structural breaks down to words
    let tiers: [&str; 4] = ["\n\n", "\n", ". ", " "];
    for delim in tiers {
        let parts: Vec<&str> = text.split(delim).collect();
        if parts.len() <= 1 {
            continue;
        }
        let mut out = Vec::new();
        let mut cur = String::new();
        for (i, part) in parts.iter().enumerate() {
            let piece = if delim == ". " && i + 1 < parts.len() {
                format!("{part}.")
            } else {
                (*part).to_string()
            };
            let joiner = if cur.is_empty() {
                ""
            } else if delim == ". " {
                " "
            } else {
                delim
            };
            let candidate = format!("{cur}{joiner}{piece}");
            if !cur.is_empty() && token_fn(&candidate) > max_t {
                out.push(cur);
                cur = piece;
            } else {
                cur = candidate;
            }
            if token_fn(&cur) > max_t {
                // Single unit exceeds budget; split recursively if finer tier exists
                let cur_owned = std::mem::take(&mut cur);
                let sub = split_single_unit(&cur_owned, delim, max_t, token_fn);
                out.extend(sub);
            }
        }
        if !cur.trim().is_empty() {
            out.push(cur);
        }
        if !out.is_empty() && out.iter().all(|s| token_fn(s) <= max_t) {
            return out;
        }
    }

    split_by_chars(text, max_t, token_fn)
}

fn split_single_unit(
    unit: &str,
    used_delim: &str,
    max_t: usize,
    token_fn: &dyn Fn(&str) -> usize,
) -> Vec<String> {
    match used_delim {
        "\n\n" => split_with_next_tiers(unit, &["\n", ". ", " "], max_t, token_fn),
        "\n" => split_with_next_tiers(unit, &[". ", " "], max_t, token_fn),
        ". " => split_with_next_tiers(unit, &[" "], max_t, token_fn),
        _ => split_by_chars(unit, max_t, token_fn),
    }
}

fn split_with_next_tiers(
    text: &str,
    tiers: &[&str],
    max_t: usize,
    token_fn: &dyn Fn(&str) -> usize,
) -> Vec<String> {
    if let Some((&delim, rest)) = tiers.split_first() {
        let parts: Vec<&str> = text.split(delim).collect();
        if parts.len() > 1 {
            let mut out = Vec::new();
            let mut cur = String::new();
            for (i, part) in parts.iter().enumerate() {
                let piece = if delim == ". " && i + 1 < parts.len() {
                    format!("{part}.")
                } else {
                    (*part).to_string()
                };
                let joiner = if cur.is_empty() {
                    ""
                } else if delim == ". " {
                    " "
                } else {
                    delim
                };
                let candidate = format!("{cur}{joiner}{piece}");
                if !cur.is_empty() && token_fn(&candidate) > max_t {
                    out.push(cur);
                    cur = piece;
                } else {
                    cur = candidate;
                }
                if token_fn(&cur) > max_t {
                    let cur_owned = std::mem::take(&mut cur);
                    out.extend(split_with_next_tiers(&cur_owned, rest, max_t, token_fn));
                }
            }
            if !cur.is_empty() {
                out.push(cur);
            }
            return out;
        }
        return split_with_next_tiers(text, rest, max_t, token_fn);
    }
    split_by_chars(text, max_t, token_fn)
}

fn split_by_chars(
    text: &str,
    max_t: usize,
    token_fn: &dyn Fn(&str) -> usize,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        cur.push(ch);
        if cur.chars().count() > 1 && token_fn(&cur) > max_t {
            let popped = cur.pop();
            if !cur.is_empty() {
                out.push(cur);
            }
            cur = popped.map(|c| c.to_string()).unwrap_or_default();
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

#[derive(Clone)]
struct ChronologicalPiece {
    msg_idx: usize,
    text: String,
    tokens: usize,
}

/// Builds strict chronological chunks with boundary overlap where beneficial,
/// guaranteeing 100% coverage of every message without truncation.
pub fn build_chronological_chunks(
    turns: &[TranscriptTurn],
    max_chunk_tokens: usize,
    overlap_tokens: usize,
    token_fn: &dyn Fn(&str) -> usize,
) -> Vec<TranscriptChunk> {
    if turns.is_empty() {
        return Vec::new();
    }
    let max_t = max_chunk_tokens.max(64);
    let sep = "\n\n";
    let sep_tokens = token_fn(sep).max(1);

    let mut pieces: Vec<ChronologicalPiece> = Vec::new();
    for turn in turns {
        if turn.token_count <= max_t {
            pieces.push(ChronologicalPiece {
                msg_idx: turn.msg_idx,
                text: turn.formatted.clone(),
                tokens: turn.token_count.max(1),
            });
        } else {
            let header = format!("[Turn {} | {}]", turn.msg_idx + 1, turn.role_label);
            let body = turn
                .formatted
                .strip_prefix(&header)
                .unwrap_or(&turn.formatted)
                .trim_start_matches('\n');
            let header_reserve = token_fn(&format!(
                "[Turn {} | {} (part 99/99)]\n",
                turn.msg_idx + 1,
                turn.role_label
            ))
            .max(12);
            let inner_budget = max_t.saturating_sub(header_reserve).max(24);
            let split_parts = split_text_to_token_budget(body, inner_budget, token_fn);
            let total_parts = split_parts.len();
            for (p_idx, part_txt) in split_parts.into_iter().enumerate() {
                let labeled = format!(
                    "[Turn {} | {} (part {}/{})]\n{}",
                    turn.msg_idx + 1,
                    turn.role_label,
                    p_idx + 1,
                    total_parts,
                    part_txt
                );
                let tok = token_fn(&labeled).max(1);
                pieces.push(ChronologicalPiece {
                    msg_idx: turn.msg_idx,
                    text: labeled,
                    tokens: tok,
                });
            }
        }
    }

    let mut chunks = Vec::new();
    let mut cursor = 0usize;
    let mut prev_start = 0usize;

    while cursor < pieces.len() {
        let mut overlap_slice: Vec<&ChronologicalPiece> = Vec::new();
        let mut overlap_tok = 0usize;
        if !chunks.is_empty() && overlap_tokens > 0 && cursor > prev_start {
            let mut back = cursor;
            while back > prev_start {
                back -= 1;
                let p = &pieces[back];
                let extra = if overlap_slice.is_empty() {
                    p.tokens
                } else {
                    p.tokens + sep_tokens
                };
                // Leave room for at least the new piece at `cursor`
                if overlap_tok + extra <= overlap_tokens
                    && overlap_tok + extra + sep_tokens + pieces[cursor].tokens <= max_t
                {
                    overlap_slice.push(p);
                    overlap_tok += extra;
                } else {
                    break;
                }
            }
            overlap_slice.reverse();
        }

        let has_overlap = !overlap_slice.is_empty();
        let start_piece_idx = if has_overlap {
            // Find the message index of first piece included in this chunk
            cursor - overlap_slice.len()
        } else {
            cursor
        };

        let mut combined_parts: Vec<String> = Vec::new();
        let mut total_tok = 0usize;

        for ov in &overlap_slice {
            if !combined_parts.is_empty() {
                total_tok += sep_tokens;
            }
            combined_parts.push(ov.text.clone());
            total_tok += ov.tokens;
        }

        let mut end_cursor = cursor;
        while end_cursor < pieces.len() {
            let p = &pieces[end_cursor];
            let next_cost = if combined_parts.is_empty() {
                p.tokens
            } else {
                sep_tokens + p.tokens
            };
            if !combined_parts.is_empty() && total_tok + next_cost > max_t {
                break;
            }
            combined_parts.push(p.text.clone());
            total_tok += next_cost;
            end_cursor += 1;
            if total_tok >= max_t {
                break;
            }
        }

        // Guarantee forward progress even on edge cases
        if end_cursor <= cursor {
            combined_parts.push(pieces[cursor].text.clone());
            end_cursor = cursor + 1;
        }

        let start_msg_idx = pieces[start_piece_idx].msg_idx;
        let end_msg_idx = pieces[end_cursor - 1].msg_idx;
        let combined_text = combined_parts.join(sep);
        let actual_tok = token_fn(&combined_text).max(total_tok);

        chunks.push(TranscriptChunk {
            chunk_index: chunks.len(),
            start_msg_idx,
            end_msg_idx,
            combined_text,
            token_count: actual_tok,
            has_overlap,
        });

        prev_start = cursor;
        cursor = end_cursor;
    }

    chunks
}

pub fn build_verbatim_ending_excerpt(
    turns: &[TranscriptTurn],
    token_budget: usize,
    token_fn: &dyn Fn(&str) -> usize,
) -> String {
    if turns.is_empty() || token_budget == 0 {
        return String::new();
    }
    let mut selected = Vec::new();
    let mut used = 0usize;
    for turn in turns.iter().rev() {
        let cost = turn.token_count + 2;
        if !selected.is_empty() && used + cost > token_budget {
            break;
        }
        selected.push(turn.formatted.clone());
        used += cost;
        if selected.len() >= 6 || used >= token_budget {
            break;
        }
    }
    selected.reverse();
    let joined = selected.join("\n\n");
    if token_fn(&joined) <= token_budget {
        joined
    } else {
        let parts = split_text_to_token_budget(&joined, token_budget, token_fn);
        parts.last().cloned().unwrap_or(joined)
    }
}

fn mode_guidance(mode: SummaryMode, target_tokens: Option<usize>) -> String {
    let tgt = target_tokens.unwrap_or_else(|| mode.default_target_tokens());
    match mode {
        SummaryMode::Concise => format!(
            "Detail Level: CONCISE (aim around ~{tgt} tokens). Keep every pivotal event, character promise/secret, established rule, writing style convention, and the exact final scene/expectation, while condensing repetitive banter cleanly."
        ),
        SummaryMode::Balanced => format!(
            "Detail Level: BALANCED (aim around ~{tgt} tokens). Preserve rich story continuity, character dynamics, emotional arcs, timeline facts, writing style nuances, and complete immediate scene fidelity."
        ),
        SummaryMode::Detailed => format!(
            "Detail Level: DETAILED (aim around ~{tgt} tokens). Preserve deep narrative fidelity, nuanced subtext, specific locations, inventory/possessions, character knowledge boundaries, exact dialogue beats leading up to the pause point, and stylistic details."
        ),
    }
}

pub fn build_chunk_map_prompt(
    chunk: &TranscriptChunk,
    total_chunks: usize,
    system_prompt: &str,
    mode: SummaryMode,
) -> (String, String) {
    let sys = "You are an objective archival story analyst. Extract complete, faithful factual notes from the assigned chronological excerpt of an ongoing roleplay/narrative conversation. Never invent events, never resolve conflicts, never write future dialogue or story continuation, and clearly separate confirmed facts from uncertain inferences.".to_string();

    let overlap_note = if chunk.has_overlap {
        " (includes brief boundary overlap from previous chunk for continuity)"
    } else {
        ""
    };
    let sys_premise = if system_prompt.trim().is_empty() {
        "(none)".to_string()
    } else {
        system_prompt.trim().chars().take(600).collect()
    };

    let detail = match mode {
        SummaryMode::Concise => "Be crisp yet thorough on plot facts, secrets, injuries/items, and scene transitions.",
        SummaryMode::Balanced => "Capture all plot beats, character emotions/knowledge, promises, established facts, and writing style cues in chronological order.",
        SummaryMode::Detailed => "Capture exhaustive chronological beat-by-beat facts, character internals, dialogue commitments, world details, and stylistic conventions.",
    };

    let user = format!(
        "Original Story Setup / System Prompt Reference:\n{sys_premise}\n\n\
        Task: Summarize Chunk {idx} of {total} covering turns {start}..={end}{overlap_note}.\n\
        {detail}\n\n\
        Include bullet notes for this chunk covering:\n\
        1. Chronological Events & Decisions (what actually happened in order)\n\
        2. Characters Present / Mentioned (states, knowledge gained, promises, secrets)\n\
        3. Relationships & Emotional Shifts\n\
        4. Established Locations, Objects, Dates, World Rules\n\
        5. Narrative Style Notes (POV, tense, formatting, dialogue tone)\n\
        6. Exact State at End of This Chunk\n\n\
        Strict Rules:\n\
        - Summarize strictly what occurs in this chunk; mark uncertainty explicitly if ambiguous.\n\
        - Do NOT conclude the story or invent actions beyond Turn {end}.\n\n\
        --- TRANSCRIPT CHUNK {idx}/{total} ---\n{text}",
        idx = chunk.chunk_index + 1,
        total = total_chunks,
        start = chunk.start_msg_idx + 1,
        end = chunk.end_msg_idx + 1,
        overlap_note = overlap_note,
        text = chunk.combined_text,
    );
    (sys, user)
}

pub fn build_reduce_group_prompt(
    group_idx: usize,
    total_groups: usize,
    summaries_block: &str,
    mode: SummaryMode,
) -> (String, String) {
    let sys = "You are a narrative continuity editor merging chronological story notes into a cohesive intermediate chronicle without losing early events, character knowledge, facts, or conflicts.".to_string();
    let user = format!(
        "Merge chronological chunk notes batch {}/{} into a unified chronological intermediate chronicle.\n\
        Preserve EVERY important early and late plot event in order, character states, secrets, promises, relationships, world facts, and writing style notes.\n\
        {} \n\
        Do NOT invent transitions, resolve unresolved conflicts, or write past the latest chunk note.\n\n\
        --- CHUNK NOTES BATCH ---\n{}",
        group_idx + 1,
        total_groups,
        match mode {
            SummaryMode::Concise => "Keep condensed while preserving all canon facts.",
            SummaryMode::Balanced => "Maintain balanced narrative detail.",
            SummaryMode::Detailed => "Preserve high detail across all character and world notes.",
        },
        summaries_block,
    );
    (sys, user)
}

pub fn build_final_synthesis_prompt(
    chat: &ChatSession,
    chronological_notes: &[String],
    verbatim_ending: &str,
    mode: SummaryMode,
    target_summary_tokens: Option<usize>,
    original_token_count: usize,
) -> (String, String) {
    let sys = "You are creating the master continuity dossier so a long-running roleplay story can seamlessly continue in a brand new chat without losing any canon, character memory, writing style, or immediate scene state.\n\
CRITICAL RULES:\n\
1. Cover the ENTIRE story chronologically from beginning to end—never drop early foundational events.\n\
2. Do NOT invent events, conclude the story, resolve unfinished conflicts, or make characters take new actions.\n\
3. Do NOT generate the next roleplay reply.\n\
4. Explicitly distinguish confirmed story facts from uncertain inferences when uncertainty exists.\n\
5. Follow the exact required markdown section structure ending with `### CURRENT SCENE — CONTINUATION POINT`.".to_string();

    let combined_notes = chronological_notes
        .iter()
        .enumerate()
        .map(|(i, s)| format!("[Chronological Segment {}]\n{}", i + 1, s.trim()))
        .collect::<Vec<_>>()
        .join("\n\n");

    let premise_block = if chat.system_prompt.trim().is_empty() {
        "(none specified)".to_string()
    } else {
        chat.system_prompt.trim().to_string()
    };

    let compression_hint = if original_token_count
        > target_summary_tokens.unwrap_or_else(|| mode.default_target_tokens()) * 3
    {
        "\nNotice: Because the original story is significantly longer than the target summary size, add a brief 1-sentence note inside Story Overview or at the bottom stating honestly if minor banter/repetitive filler was condensed."
    } else {
        ""
    };

    let user = format!(
        "Story Title: {title}\n\
        Total Conversation Turns: {turns} (~{orig_tok} tokens)\n\
        {mode_line}{compression_hint}\n\n\
        Original System Prompt / Style Instructions:\n{premise}\n\n\
        Chronological Story Notes (from start to end):\n{notes}\n\n\
        VERBATIM FINAL CONVERSATION TURNS (THE STORY STOPS EXACTLY HERE — DO NOT CONTINUE PAST THIS):\n{ending}\n\n\
        Produce the final summary using EXACTLY these markdown headings in this exact order:\n\
        ### Story Overview\n\
        - Original premise, setting and time period, major developments, and important events in chronological order.\n\n\
        ### Characters\n\
        - Every important character, identities/roles, personalities & behavioural traits, development, current emotional states, what each character knows/doesn't know, and key promises/disagreements/secrets.\n\n\
        ### Relationships\n\
        - Current interpersonal relationships, evolution across the story, unresolved conflicts, key conversations, and emotional shifts.\n\n\
        ### Established Facts\n\
        - Important locations, objects/possessions, timeline/dates, established world rules, and hard canon facts that future turns must not contradict.\n\n\
        ### Narrative Continuity\n\
        - Most recent events, exact situation where the original conversation ended, where every important character currently is, what each is doing, last relevant exchange, unresolved situations, and outstanding expectations.\n\n\
        ### Writing Style\n\
        - Point of view (1st/2nd/3rd), narrative tense, dialogue formatting conventions, prose style, tone/pacing, and relevant system-prompt rules.\n\n\
        ### {cont_heading}\n\
        This is the most critical section. Describe accurately and ONLY based on what already happened:\n\
        - Exact scene where the original conversation ended.\n\
        - Who is present.\n\
        - What each person is physically/mentally doing right now.\n\
        - What was just said verbatim/immediately prior.\n\
        - Immediate emotional atmosphere.\n\
        - What action or response is expected next from the user or assistant.\n\
        - What must happen next before the story can naturally progress.\n\
        STOP HERE. Do NOT write any new story action or conclusion.",
        title = chat.title,
        turns = chat.messages.len(),
        orig_tok = original_token_count,
        mode_line = mode_guidance(mode, target_summary_tokens),
        compression_hint = compression_hint,
        premise = premise_block,
        notes = combined_notes,
        ending = verbatim_ending,
        cont_heading = CONTINUATION_HEADING,
    );

    (sys, user)
}

pub fn validate_and_normalize_summary(
    raw_output: &str,
    mode: SummaryMode,
    original_tokens: usize,
    verbatim_ending: &str,
) -> SummaryValidation {
    let mut text = raw_output.trim().to_string();
    let mut warnings = Vec::new();

    if text.is_empty() {
        warnings.push("Model returned empty summary output.".to_string());
    }

    // Strip wrapping <think> blocks unconditionally so raw reasoning never leaks into saved summaries
    let (inline_th, clean_answer) = extract_think_blocks(&text, None);
    if !clean_answer.trim().is_empty() {
        text = clean_answer.trim().to_string();
    } else if inline_th.is_some() {
        text.clear();
        warnings.push("Summary output contained only internal thinking with no final text.".to_string());
    }

    // Normalize minor heading variants of CURRENT SCENE — CONTINUATION POINT
    for variant in [
        "CURRENT SCENE - CONTINUATION POINT",
        "CURRENT SCENE -- CONTINUATION POINT",
        "CURRENT SCENE: CONTINUATION POINT",
        "Current Scene — Continuation Point",
        "Current Scene - Continuation Point",
    ] {
        if text.contains(variant) && !text.contains(CONTINUATION_HEADING) {
            text = text.replace(variant, CONTINUATION_HEADING);
        }
    }

    let required_sections = [
        "Story Overview",
        "Characters",
        "Relationships",
        "Established Facts",
        "Narrative Continuity",
        "Writing Style",
    ];
    for sec in required_sections {
        if !text.to_lowercase().contains(&sec.to_lowercase()) {
            warnings.push(format!("Section '{sec}' was omitted or renamed by the model."));
        }
    }

    if !text.contains(CONTINUATION_HEADING) {
        warnings.push(format!(
            "Added fallback '{CONTINUATION_HEADING}' section because model omitted the exact final heading."
        ));
        if !text.is_empty() {
            text.push_str("\n\n");
        }
        text.push_str(&format!("### {CONTINUATION_HEADING}\n"));
        if verbatim_ending.trim().is_empty() {
            text.push_str("Story paused at the latest turn without further resolution.");
        } else {
            text.push_str("Exact latest exchange where conversation stopped:\n\n");
            let snippet: String = verbatim_ending.chars().take(900).collect();
            text.push_str(&snippet);
        }
    }

    let summary_tokens = estimate_tokens_accurate(&text);
    if original_tokens > 0 && summary_tokens > 0 && original_tokens > summary_tokens * 4 {
        let lower = text.to_lowercase();
        if !lower.contains("condensed") && !lower.contains("compressed") && !lower.contains("omitted") {
            text.push_str(&format!(
                "\n\n> Compression note ({} mode): Compressed ~{} original tokens to ~{} summary tokens; minor transitional banter or repetitive flavor details may be condensed while retaining canon continuity and exact scene state.",
                mode.label(),
                original_tokens,
                summary_tokens
            ));
        }
    }

    SummaryValidation {
        normalized_text: text,
        warnings,
    }
}

async fn wait_if_chat_generation_active(active_chat_flag: &AtomicBool) {
    // Cooperative yield so foreground streaming chat remains responsive
    for _ in 0..300 {
        if !active_chat_flag.load(Ordering::Relaxed) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(120)).await;
    }
}

fn parse_sse_data_payload(data: &str) -> Result<Option<(String, String, bool)>, String> {
    if data == "[DONE]" {
        return Ok(Some((String::new(), String::new(), true)));
    }
    let Ok(val) = serde_json::from_str::<Value>(data) else {
        return Ok(None);
    };
    if let Some(err_obj) = val.get("error") {
        let msg = err_obj
            .get("message")
            .and_then(|m| m.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| err_obj.to_string());
        return Err(format!("Backend returned error: {msg}"));
    }

    let mut content = String::new();
    let mut reasoning = String::new();
    let mut done = false;

    if let Some(choice) = val.get("choices").and_then(|c| c.get(0)) {
        if let Some(delta) = choice.get("delta") {
            if let Some(t) = delta.get("content").and_then(|v| v.as_str()) {
                content.push_str(t);
            }
            if let Some(r) = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(|v| v.as_str())
            {
                reasoning.push_str(r);
            }
        }
        if choice
            .get("finish_reason")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.is_empty())
        {
            done = true;
        }
    } else {
        if let Some(t) = val.get("content").and_then(|v| v.as_str()) {
            content.push_str(t);
        }
        if val.get("stop").and_then(|s| s.as_bool()) == Some(true) {
            done = true;
        }
    }

    if content.is_empty() && reasoning.is_empty() && !done {
        Ok(None)
    } else {
        Ok(Some((content, reasoning, done)))
    }
}

/// Returns `true` when a model filename/name indicates a thinking/reasoning model family
/// that emits `<think>...</think>` blocks by default.
pub fn model_likely_thinks(name_or_path: &str) -> bool {
    let low = name_or_path.to_ascii_lowercase();
    ["qwen3", "qwen-3", "qwq", "deepseek-r1", "-r1-", "thinking", "reason"]
        .iter()
        .any(|k| low.contains(k))
}

#[allow(clippy::too_many_arguments)]
async fn run_llm_prompt(
    client: &reqwest::Client,
    host: &str,
    port: u16,
    chat: &ChatSession,
    system_msg: &str,
    user_msg: &str,
    max_tokens: usize,
    active_chat_flag: &AtomicBool,
    progress: Option<(&mpsc::UnboundedSender<SummaryProgressMsg>, u64, f32, f32, &str)>,
) -> Result<String, String> {
    wait_if_chat_generation_active(active_chat_flag).await;

    let inf = &chat.inference_params;
    let use_raw = !chat.load_params.jinja_auto;
    let temp = inf.temp.min(0.45).max(0.05);
    let think_on = inf.thinking_enabled;
    let is_think_model = model_likely_thinks(&chat.last_model_path);

    // When Thinking is ON, allocate additive budget so thinking never starves the actual summary.
    let eff_think_budget = if think_on {
        crate::server::effective_reasoning_budget(inf).max(256)
    } else {
        0
    };
    let eff_max_tokens = if think_on {
        max_tokens.saturating_add(eff_think_budget.max(0) as usize)
    } else {
        max_tokens
    };

    let (url, body) = if use_raw {
        let mut temp_chat = chat.clone();
        temp_chat.system_prompt = system_msg.to_string();
        temp_chat.continuation_context.clear();
        let mut prompt = crate::server::format_raw_prompt(
            &temp_chat,
            &[(Role::User, user_msg.to_string(), Vec::new())],
            false,
        );
        if !think_on && is_think_model {
            prompt.push_str("<think>\n\n</think>\n\n");
        }
        let mut obj = json!({
            "prompt": prompt,
            "stream": true,
            "temperature": temp,
            "top_p": 0.9,
            "repeat_penalty": 1.05,
            "n_predict": eff_max_tokens,
        });
        if let Some(m) = obj.as_object_mut() {
            m.insert("enable_thinking".to_string(), json!(think_on));
            m.insert("reasoning_budget".to_string(), json!(eff_think_budget));
            m.insert("reasoning_budget_tokens".to_string(), json!(eff_think_budget));
            m.insert("thinking_budget_tokens".to_string(), json!(eff_think_budget));
        }
        (format!("http://{host}:{port}/completion"), obj)
    } else {
        let mut msgs = vec![
            json!({ "role": "system", "content": system_msg }),
            json!({ "role": "user", "content": user_msg }),
        ];
        // On Qwen3/3.5/R1 merges that ignore `enable_thinking: false`, an explicit closed
        // `<think>\n\n</think>\n\n` assistant prefill with `continue_final_message: true`
        // skips thinking reliably without corrupting non-thinking templates (Llama/Gemma).
        let use_prefill = !think_on && is_think_model;
        if use_prefill {
            msgs.push(json!({ "role": "assistant", "content": "<think>\n\n</think>\n\n" }));
        }
        let mut obj = json!({
            "messages": msgs,
            "stream": true,
            "temperature": temp,
            "top_p": 0.9,
            "repeat_penalty": 1.05,
            "max_tokens": eff_max_tokens,
            "enable_thinking": think_on,
            "reasoning_budget": eff_think_budget,
            "reasoning_budget_tokens": eff_think_budget,
            "thinking_budget_tokens": eff_think_budget,
            "chat_template_kwargs": { "enable_thinking": think_on },
        });
        if use_prefill
            && let Some(m) = obj.as_object_mut()
        {
            m.insert("continue_final_message".to_string(), json!(true));
            m.insert("add_generation_prompt".to_string(), json!(false));
        }
        (format!("http://{host}:{port}/v1/chat/completions"), obj)
    };

    let mut resp = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("Summarization request failed: {e}"))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let err_body = resp.text().await.unwrap_or_default();
        return Err(format!("Backend returned HTTP {status}: {err_body}"));
    }

    let mut out = String::new();
    let mut reasoning_buf = String::new();
    let mut line_buf = String::new();
    let mut received_chunks: usize = 0;
    let mut last_progress_report = std::time::Instant::now();
    let mut last_live_text_report = std::time::Instant::now();

    loop {
        let chunk_res = tokio::time::timeout(Duration::from_secs(90), resp.chunk())
            .await
            .map_err(|_| {
                "Timed out waiting 90s for model output during summarization (check server logs or context size)."
                    .to_string()
            })?
            .map_err(|e| format!("Stream read error during summarization: {e}"))?;

        let Some(chunk) = chunk_res else {
            break;
        };
        let s = String::from_utf8_lossy(&chunk);
        line_buf.push_str(&s);

        let mut hit_done = false;
        let mut got_content = false;
        while let Some(nl) = line_buf.find('\n') {
            let line = line_buf[..nl].trim().to_string();
            line_buf.drain(..=nl);
            let Some(data) = line.strip_prefix("data:").map(str::trim) else {
                continue;
            };
            if let Some((c, r, done)) = parse_sse_data_payload(data)? {
                if !c.is_empty() {
                    got_content = true;
                }
                out.push_str(&c);
                reasoning_buf.push_str(&r);
                received_chunks += 1;
                if done {
                    hit_done = true;
                    break;
                }
            }
        }

        if let Some((tx, job_id, f0, f1, label_prefix)) = progress {
            if (got_content && last_live_text_report.elapsed() >= Duration::from_millis(65))
                || hit_done
            {
                last_live_text_report = std::time::Instant::now();
                let (_, clean_live) = crate::server::extract_think_blocks(&out, None);
                if !clean_live.trim().is_empty() {
                    let _ = tx.send(SummaryProgressMsg::LiveText {
                        job_id,
                        content: clean_live,
                    });
                }
            }
            if received_chunks % 8 == 1 || last_progress_report.elapsed() >= Duration::from_millis(450)
            {
                last_progress_report = std::time::Instant::now();
                let approx_gen_tok = ((out.len() + reasoning_buf.len()) / 4).max(1);
                let est_ratio = (approx_gen_tok as f32 / max_tokens.max(120) as f32).clamp(0.02, 0.96);
                let frac = f0 + (f1 - f0) * est_ratio;
                let _ = tx.send(SummaryProgressMsg::Stage {
                    job_id,
                    fraction: frac,
                    label: format!("{label_prefix} (~{approx_gen_tok} tokens generated)..."),
                });
            }
        }

        if hit_done {
            break;
        }
    }

    // Flush any remaining trailing line without a newline if stream closed at EOF.
    let trailing = line_buf.trim();
    if let Some(data) = trailing.strip_prefix("data:").map(str::trim)
        && let Some((c, r, _)) = parse_sse_data_payload(data)?
    {
        out.push_str(&c);
        reasoning_buf.push_str(&r);
    }

    // Strip any inline `<think>...</think>` blocks before checking emptiness or returning chunk notes
    let (inline_think, clean_out) = crate::server::extract_think_blocks(&out, None);
    let had_reasoning = !reasoning_buf.trim().is_empty()
        || inline_think.as_deref().is_some_and(|t| !t.trim().is_empty());
    if clean_out.trim().is_empty() && had_reasoning {
        return Err(
            "Model spent all tokens inside internal reasoning without producing a final summary. Turn Thinking OFF in the model selector or increase Thinking Budget and Retry."
                .to_string(),
        );
    }

    Ok(clean_out)
}

#[allow(clippy::too_many_arguments)]
pub fn spawn_summarization_job(
    rt: &tokio::runtime::Runtime,
    job_id: u64,
    host: String,
    port: u16,
    chat: ChatSession,
    existing_summary_id: Option<String>,
    prev_version: u32,
    reuse_partial_chunks: Vec<SummaryChunkRecord>,
    mode: SummaryMode,
    target_summary_tokens: Option<usize>,
    active_chat_generation: Arc<AtomicBool>,
    tx: mpsc::UnboundedSender<SummaryProgressMsg>,
) -> tokio::task::AbortHandle {
    let join = rt.spawn(async move {
        let summary_id = existing_summary_id.unwrap_or_else(|| next_unique_id("sum"));
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        let _ = tx.send(SummaryProgressMsg::Stage {
            job_id,
            fraction: 0.03,
            label: "Reading complete chronological history & tokenizing...".to_string(),
        });

        let mut turns = extract_chronological_turns(&chat);
        if turns.is_empty() {
            let _ = tx.send(SummaryProgressMsg::Failed {
                job_id,
                summary_id,
                error: "This conversation has no non-empty messages to summarize.".to_string(),
                partial_chunks: Vec::new(),
            });
            return;
        }

        // Tokenize turns via backend `/tokenize` when reachable, with fallback
        let mut try_backend = true;
        let mut tok_source = TokenizerSource::HeuristicFallback;
        let mut total_original_tokens = 0usize;
        for t in &mut turns {
            let (cnt, src) =
                count_tokens_live_or_fallback(&client, &host, port, &t.formatted, try_backend)
                    .await;
            t.token_count = cnt.max(1);
            total_original_tokens += t.token_count;
            if src == TokenizerSource::BackendEndpoint {
                tok_source = TokenizerSource::BackendEndpoint;
            } else {
                try_backend = false;
            }
        }

        let budgets = compute_chunk_budgets(chat.load_params.n_ctx, mode, target_summary_tokens);
        let tok_fn = |s: &str| estimate_tokens_accurate(s);
        let verbatim_ending =
            build_verbatim_ending_excerpt(&turns, budgets.verbatim_tail_budget, &tok_fn);
        let mut chunks = build_chronological_chunks(
            &turns,
            budgets.max_chunk_input_tokens,
            budgets.overlap_tokens,
            &tok_fn,
        );

        // Ensure single-pass synthesis never overflows n_ctx once synthesis template + verbatim tail are added
        let mut use_single_pass = chunks.len() == 1;
        if use_single_pass {
            let (probe_sys, probe_user) = build_final_synthesis_prompt(
                &chat,
                std::slice::from_ref(&chunks[0].combined_text),
                &verbatim_ending,
                mode,
                target_summary_tokens,
                total_original_tokens,
            );
            let single_input_tok = tok_fn(&probe_sys) + tok_fn(&probe_user);
            let ctx_limit = (chat.load_params.n_ctx as usize).max(512);
            if single_input_tok + budgets.synthesis_output_tokens > ctx_limit {
                use_single_pass = false;
                if turns.len() > 1 {
                    let safer_chunk_budget = budgets.max_chunk_input_tokens.min(
                        ctx_limit
                            .saturating_sub(budgets.synthesis_output_tokens + tok_fn(&verbatim_ending) + 480)
                            .max(128),
                    );
                    chunks = build_chronological_chunks(
                        &turns,
                        safer_chunk_budget,
                        budgets.overlap_tokens.min(safer_chunk_budget / 3),
                        &tok_fn,
                    );
                }
            }
        }

        let total_chunks = chunks.len().max(1);
        let _ = tx.send(SummaryProgressMsg::Started {
            job_id,
            chat_id: chat.id.clone(),
            summary_id: summary_id.clone(),
            original_token_count: total_original_tokens,
            total_chunks,
            tokenizer_source: tok_source,
        });

        let mut completed_chunks: Vec<SummaryChunkRecord> = Vec::with_capacity(chunks.len());
        let mut synthesis_passes = 0usize;

        if use_single_pass {
            // Single-pass full story structured summarization (still includes verbatim ending & validation)
            let chunk = &chunks[0];
            let label_prefix = format!(
                "Summarizing full conversation (1/1 chunk, ~{} tokens)",
                total_original_tokens
            );
            let _ = tx.send(SummaryProgressMsg::Stage {
                job_id,
                fraction: 0.35,
                label: format!("{label_prefix}..."),
            });
            let (sys, user) = build_final_synthesis_prompt(
                &chat,
                std::slice::from_ref(&chunk.combined_text),
                &verbatim_ending,
                mode,
                target_summary_tokens,
                total_original_tokens,
            );
            match run_llm_prompt(
                &client,
                &host,
                port,
                &chat,
                &sys,
                &user,
                budgets.synthesis_output_tokens,
                &active_chat_generation,
                Some((&tx, job_id, 0.35, 0.90, &label_prefix)),
            )
            .await
            {
                Ok(raw) => {
                    let _ = tx.send(SummaryProgressMsg::Stage {
                        job_id,
                        fraction: 0.93,
                        label: "Validating & saving story continuity dossier...".to_string(),
                    });
                    synthesis_passes = 1;
                    let validated = validate_and_normalize_summary(
                        &raw,
                        mode,
                        total_original_tokens,
                        &verbatim_ending,
                    );
                    let (sum_tok, _) = count_tokens_live_or_fallback(
                        &client,
                        &host,
                        port,
                        &validated.normalized_text,
                        try_backend,
                    )
                    .await;
                    let now = chrono::Utc::now().timestamp_millis();
                    let rec = ConversationSummaryRecord {
                        summary_id,
                        source_chat_id: chat.id.clone(),
                        content: validated.normalized_text,
                        version: prev_version.saturating_add(1).max(1),
                        mode,
                        target_summary_tokens,
                        original_token_count: total_original_tokens,
                        summary_token_count: sum_tok,
                        tokenizer_source: tok_source.label().to_string(),
                        created_at: now,
                        updated_at: now,
                        destination_chat_ids: Vec::new(),
                        intermediate_chunk_summaries: Vec::new(),
                        synthesis_passes,
                        completed: true,
                        last_error: if validated.warnings.is_empty() {
                            None
                        } else {
                            Some(validated.warnings.join(" | "))
                        },
                    };
                    let _ = tx.send(SummaryProgressMsg::Completed { job_id, record: rec });
                }
                Err(err) => {
                    let _ = tx.send(SummaryProgressMsg::Failed {
                        job_id,
                        summary_id,
                        error: err,
                        partial_chunks: Vec::new(),
                    });
                }
            }
            return;
        }

        // Hierarchical Map -> Recursive Reduce -> Final Synthesis
        for chunk in &chunks {
            if let Some(prev) = reuse_partial_chunks.iter().find(|p| {
                p.chunk_index == chunk.chunk_index
                    && p.start_msg_idx == chunk.start_msg_idx
                    && p.end_msg_idx == chunk.end_msg_idx
                    && !p.summary_text.trim().is_empty()
            }) {
                completed_chunks.push(prev.clone());
                let _ = tx.send(SummaryProgressMsg::Stage {
                    job_id,
                    fraction: 0.08 + 0.62 * (completed_chunks.len() as f32 / total_chunks as f32),
                    label: format!(
                        "Reusing completed chunk {}/{} (turns {}..={})...",
                        chunk.chunk_index + 1,
                        total_chunks,
                        chunk.start_msg_idx + 1,
                        chunk.end_msg_idx + 1
                    ),
                });
                continue;
            }

            let frac = 0.08 + 0.62 * (chunk.chunk_index as f32 / total_chunks as f32);
            let _ = tx.send(SummaryProgressMsg::Stage {
                job_id,
                fraction: frac,
                label: format!(
                    "Summarizing chunk {}/{} (turns {}..={})...",
                    chunk.chunk_index + 1,
                    total_chunks,
                    chunk.start_msg_idx + 1,
                    chunk.end_msg_idx + 1
                ),
            });

            let chunk_label_prefix = format!(
                "Summarizing chunk {}/{} (turns {}..={})",
                chunk.chunk_index + 1,
                total_chunks,
                chunk.start_msg_idx + 1,
                chunk.end_msg_idx + 1
            );
            let next_frac = 0.08 + 0.62 * ((chunk.chunk_index + 1) as f32 / total_chunks as f32);
            let (sys, user) =
                build_chunk_map_prompt(chunk, total_chunks, &chat.system_prompt, mode);
            let chunk_text = match run_llm_prompt(
                &client,
                &host,
                port,
                &chat,
                &sys,
                &user,
                budgets.chunk_output_tokens,
                &active_chat_generation,
                Some((&tx, job_id, frac, next_frac, &chunk_label_prefix)),
            )
            .await
            {
                Ok(t) => t.trim().to_string(),
                Err(err) => {
                    let _ = tx.send(SummaryProgressMsg::Failed {
                        job_id,
                        summary_id,
                        error: format!("Failed on chunk {}/{}: {err}", chunk.chunk_index + 1, total_chunks),
                        partial_chunks: completed_chunks,
                    });
                    return;
                }
            };

            let chunk_rec = SummaryChunkRecord {
                chunk_index: chunk.chunk_index,
                start_msg_idx: chunk.start_msg_idx,
                end_msg_idx: chunk.end_msg_idx,
                input_tokens: chunk.token_count,
                summary_text: chunk_text,
            };
            let _ = tx.send(SummaryProgressMsg::ChunkCompleted {
                job_id,
                summary_id: summary_id.clone(),
                chunk: chunk_rec.clone(),
            });
            completed_chunks.push(chunk_rec);
        }

        // Recursive Reduce if combined intermediate notes exceed final synthesis budget
        let verbatim_ending =
            build_verbatim_ending_excerpt(&turns, budgets.verbatim_tail_budget, &tok_fn);
        let ending_tok = tok_fn(&verbatim_ending);
        let note_budget = budgets
            .synthesis_input_budget
            .saturating_sub(ending_tok + 96)
            .max(128);

        let mut current_notes: Vec<String> = completed_chunks
            .iter()
            .map(|c| {
                format!(
                    "(Turns {}..={}):\n{}",
                    c.start_msg_idx + 1,
                    c.end_msg_idx + 1,
                    c.summary_text
                )
            })
            .collect();

        while current_notes.len() > 1
            && current_notes.iter().map(|s| tok_fn(s) + 8).sum::<usize>() > note_budget
        {
            synthesis_passes += 1;
            let mut next_notes = Vec::new();
            let mut groups: Vec<Vec<String>> = Vec::new();
            let mut cur_group = Vec::new();
            let mut cur_tok = 0usize;

            for note in &current_notes {
                let nt = tok_fn(note) + 12;
                if !cur_group.is_empty() && cur_tok + nt > note_budget {
                    groups.push(cur_group);
                    cur_group = Vec::new();
                    cur_tok = 0;
                }
                cur_group.push(note.clone());
                cur_tok += nt;
            }
            if !cur_group.is_empty() {
                groups.push(cur_group);
            }
            // Safeguard against non-shrinking single group
            if groups.len() == current_notes.len() {
                groups = current_notes.chunks(2).map(|c| c.to_vec()).collect();
            }

            let total_g = groups.len().max(1);
            for (g_idx, group) in groups.into_iter().enumerate() {
                let _ = tx.send(SummaryProgressMsg::Stage {
                    job_id,
                    fraction: 0.72 + 0.14 * (g_idx as f32 / total_g as f32),
                    label: format!(
                        "Merging intermediate chronicles (pass {}, group {}/{})...",
                        synthesis_passes,
                        g_idx + 1,
                        total_g
                    ),
                });
                let joined = group.join("\n\n---\n\n");
                let (sys, user) = build_reduce_group_prompt(g_idx, total_g, &joined, mode);
                let merge_prefix = format!(
                    "Merging intermediate chronicles (pass {}, group {}/{})",
                    synthesis_passes,
                    g_idx + 1,
                    total_g
                );
                let g_start = 0.72 + 0.14 * (g_idx as f32 / total_g as f32);
                let g_end = 0.72 + 0.14 * ((g_idx + 1) as f32 / total_g as f32);
                match run_llm_prompt(
                    &client,
                    &host,
                    port,
                    &chat,
                    &sys,
                    &user,
                    budgets.chunk_output_tokens,
                    &active_chat_generation,
                    Some((&tx, job_id, g_start, g_end, &merge_prefix)),
                )
                .await
                {
                    Ok(merged) => next_notes.push(merged.trim().to_string()),
                    Err(err) => {
                        let _ = tx.send(SummaryProgressMsg::Failed {
                            job_id,
                            summary_id,
                            error: format!("Failed while merging intermediate notes: {err}"),
                            partial_chunks: completed_chunks,
                        });
                        return;
                    }
                }
            }
            current_notes = next_notes;
        }

        // Final Synthesis Pass
        let _ = tx.send(SummaryProgressMsg::Stage {
            job_id,
            fraction: 0.88,
            label: "Synthesizing unified story continuity dossier...".to_string(),
        });

        synthesis_passes += 1;
        let (sys, user) = build_final_synthesis_prompt(
            &chat,
            &current_notes,
            &verbatim_ending,
            mode,
            target_summary_tokens,
            total_original_tokens,
        );
        match run_llm_prompt(
            &client,
            &host,
            port,
            &chat,
            &sys,
            &user,
            budgets.synthesis_output_tokens,
            &active_chat_generation,
            Some((&tx, job_id, 0.88, 0.98, "Synthesizing unified story continuity dossier")),
        )
        .await
        {
            Ok(raw_final) => {
                let validated = validate_and_normalize_summary(
                    &raw_final,
                    mode,
                    total_original_tokens,
                    &verbatim_ending,
                );
                let (sum_tok, _) = count_tokens_live_or_fallback(
                    &client,
                    &host,
                    port,
                    &validated.normalized_text,
                    try_backend,
                )
                .await;
                let now = chrono::Utc::now().timestamp_millis();
                let rec = ConversationSummaryRecord {
                    summary_id,
                    source_chat_id: chat.id.clone(),
                    content: validated.normalized_text,
                    version: prev_version.saturating_add(1).max(1),
                    mode,
                    target_summary_tokens,
                    original_token_count: total_original_tokens,
                    summary_token_count: sum_tok,
                    tokenizer_source: tok_source.label().to_string(),
                    created_at: now,
                    updated_at: now,
                    destination_chat_ids: Vec::new(),
                    intermediate_chunk_summaries: completed_chunks,
                    synthesis_passes,
                    completed: true,
                    last_error: if validated.warnings.is_empty() {
                        None
                    } else {
                        Some(validated.warnings.join(" | "))
                    },
                };
                let _ = tx.send(SummaryProgressMsg::Completed { job_id, record: rec });
            }
            Err(err) => {
                let _ = tx.send(SummaryProgressMsg::Failed {
                    job_id,
                    summary_id,
                    error: format!("Final synthesis failed: {err}"),
                    partial_chunks: completed_chunks,
                });
            }
        }
    });

    join.abort_handle()
}

#[allow(clippy::too_many_arguments)]
pub fn upsert_saved_summary(
    source_chat: &mut ChatSession,
    summaries: &mut std::collections::HashMap<String, ConversationSummaryRecord>,
    existing_summary_id: Option<&str>,
    content: String,
    mode: SummaryMode,
    target_tokens: Option<usize>,
    original_tokens: usize,
    tokenizer_source: &str,
    intermediate_chunks: Vec<SummaryChunkRecord>,
    synthesis_passes: usize,
) -> ConversationSummaryRecord {
    let now = chrono::Utc::now().timestamp_millis();
    let trimmed = content.trim().to_string();
    let sum_tok = estimate_tokens_accurate(&trimmed);

    if let Some(id) = existing_summary_id
        && let Some(existing) = summaries.get_mut(id)
    {
        existing.content = trimmed;
        existing.mode = mode;
        existing.target_summary_tokens = target_tokens;
        existing.summary_token_count = sum_tok;
        if original_tokens > 0 {
            existing.original_token_count = original_tokens;
        }
        if !tokenizer_source.is_empty() {
            existing.tokenizer_source = tokenizer_source.to_string();
        }
        if !intermediate_chunks.is_empty() {
            existing.intermediate_chunk_summaries = intermediate_chunks;
        }
        if synthesis_passes > 0 {
            existing.synthesis_passes = synthesis_passes;
        }
        existing.updated_at = now;
        existing.completed = true;
        existing.last_error = None;
        source_chat.latest_summary_id = Some(existing.summary_id.clone());
        return existing.clone();
    }

    let next_ver = summaries
        .values()
        .filter(|r| r.source_chat_id == source_chat.id)
        .map(|r| r.version)
        .max()
        .unwrap_or(0)
        .saturating_add(1);
    let summary_id = next_unique_id("sum");
    let orig_tok = if original_tokens > 0 {
        original_tokens
    } else {
        extract_chronological_turns(source_chat)
            .iter()
            .map(|t| t.token_count)
            .sum()
    };

    let rec = ConversationSummaryRecord {
        summary_id: summary_id.clone(),
        source_chat_id: source_chat.id.clone(),
        content: trimmed,
        version: next_ver,
        mode,
        target_summary_tokens: target_tokens,
        original_token_count: orig_tok,
        summary_token_count: sum_tok,
        tokenizer_source: if tokenizer_source.is_empty() {
            TokenizerSource::HeuristicFallback.label().to_string()
        } else {
            tokenizer_source.to_string()
        },
        created_at: now,
        updated_at: now,
        destination_chat_ids: Vec::new(),
        intermediate_chunk_summaries: intermediate_chunks,
        synthesis_passes: synthesis_passes.max(1),
        completed: true,
        last_error: None,
    };
    source_chat.latest_summary_id = Some(summary_id.clone());
    summaries.insert(summary_id, rec.clone());
    rec
}

/// Creates a brand-new continuation chat preserving settings and injecting `edited_summary_content`
/// as structured background context (`continuation_context`), without modifying `source_chat.messages`,
/// and ensures both chats live inside a shared Story Folder.
pub fn build_continuation_chat_and_folder(
    source_chat: &mut ChatSession,
    folders: &mut Vec<crate::types::StoryFolder>,
    existing_continuations_count: usize,
    summary_record: Option<&mut ConversationSummaryRecord>,
    edited_summary_content: &str,
) -> ChatSession {
    let existing_folder_id = source_chat
        .story_folder_id
        .clone()
        .filter(|fid| folders.iter().any(|f| &f.id == fid));

    let folder_id = if let Some(fid) = existing_folder_id {
        fid
    } else {
        let mut folder = crate::types::StoryFolder::default();
        let clean_name = source_chat.title.trim();
        folder.name = if clean_name.is_empty() {
            "Untitled Story".to_string()
        } else {
            clean_name.to_string()
        };
        let fid = folder.id.clone();
        source_chat.story_folder_id = Some(fid.clone());
        folders.insert(0, folder);
        fid
    };

    let part_num = existing_continuations_count + 2;
    let base_title = source_chat
        .title
        .trim()
        .strip_suffix(")")
        .and_then(|s| s.rsplit_once(" (Part ").map(|(b, _)| b.trim()))
        .unwrap_or(source_chat.title.trim());
    let new_title = if base_title.is_empty() {
        format!("Story Continuation (Part {part_num})")
    } else {
        format!("{base_title} (Part {part_num})")
    };

    let mut cont_chat = ChatSession::default();
    cont_chat.id = next_unique_id("chat");
    cont_chat.title = new_title;
    cont_chat.created_at = chrono::Utc::now().timestamp_millis();
    cont_chat.preset_name = source_chat.preset_name.clone();
    cont_chat.system_prompt = source_chat.system_prompt.clone();
    cont_chat.notes = String::new();
    cont_chat.rtl = source_chat.rtl;
    cont_chat.overflow_policy = source_chat.overflow_policy;
    cont_chat.last_model_path = source_chat.last_model_path.clone();
    cont_chat.messages = Vec::new();
    cont_chat.load_params = source_chat.load_params.clone();
    cont_chat.inference_params = source_chat.inference_params.clone();
    cont_chat.story_folder_id = Some(folder_id);
    cont_chat.branched_from = None;
    cont_chat.continuation_of = Some(source_chat.id.clone());
    cont_chat.continuation_context = edited_summary_content.trim().to_string();
    cont_chat.latest_summary_id = None;

    if let Some(rec) = summary_record {
        cont_chat.continuation_summary_id = Some(rec.summary_id.clone());
        if !rec.destination_chat_ids.contains(&cont_chat.id) {
            rec.destination_chat_ids.push(cont_chat.id.clone());
        }
        rec.updated_at = chrono::Utc::now().timestamp_millis();
    }

    cont_chat
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ChatMessage, MessageVersion};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn mk_turn(id: u64, role: Role, text: &str) -> ChatMessage {
        ChatMessage {
            id,
            role,
            versions: vec![MessageVersion {
                content: text.to_string(),
                reasoning: None,
                attachments: Vec::new(),
                tokens_per_sec: None,
                ttft_secs: None,
                gen_secs: None,
                stop_reason: None,
                created_at: id as i64 * 1000,
            }],
            selected_version: 0,
        }
    }

    #[test]
    fn single_chunk_short_conversation_uses_structured_prompt() {
        let mut chat = ChatSession::default();
        chat.id = "short_1".into();
        chat.title = "Short Quest".into();
        chat.load_params.n_ctx = 4096;
        chat.messages = vec![
            mk_turn(1, Role::User, "We meet at the iron gate under rain."),
            mk_turn(2, Role::Assistant, "Aria adjusts her silver cloak and nods."),
            mk_turn(3, Role::User, "She hands me the sealed parchment."),
            mk_turn(4, Role::Assistant, "Do not open this until midnight, she whispers."),
        ];

        let turns = extract_chronological_turns(&chat);
        assert_eq!(turns.len(), 4);
        let budgets = compute_chunk_budgets(chat.load_params.n_ctx, SummaryMode::Balanced, None);
        let tok_fn = |s: &str| estimate_tokens_accurate(s);
        let chunks = build_chronological_chunks(
            &turns,
            budgets.max_chunk_input_tokens,
            budgets.overlap_tokens,
            &tok_fn,
        );
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].start_msg_idx, 0);
        assert_eq!(chunks[0].end_msg_idx, 3);

        let ending = build_verbatim_ending_excerpt(&turns, budgets.verbatim_tail_budget, &tok_fn);
        assert!(ending.contains("until midnight"));

        let (_sys, user_prompt) = build_final_synthesis_prompt(
            &chat,
            &[chunks[0].combined_text.clone()],
            &ending,
            SummaryMode::Balanced,
            None,
            turns.iter().map(|t| t.token_count).sum(),
        );
        for required in [
            "Story Overview",
            "Characters",
            "Relationships",
            "Established Facts",
            "Narrative Continuity",
            "Writing Style",
            CONTINUATION_HEADING,
        ] {
            assert!(user_prompt.contains(required), "Missing prompt section {required}");
        }
    }

    #[test]
    fn oversized_five_times_context_chunks_entire_chronology() {
        let mut chat = ChatSession::default();
        chat.id = "long_rp".into();
        chat.title = "Five Times Context Epic".into();
        chat.load_params.n_ctx = 1024; // Small active context to test >5x overflow scaling

        let mut msgs = Vec::new();
        for i in 0..48 {
            let role = if i % 2 == 0 { Role::User } else { Role::Assistant };
            let marker = match i {
                0 => "EARLY_SECRET_RING_TURN_1 ",
                23 => "MID_COUNCIL_BETRAYAL_TURN_24 ",
                47 => "FINAL_CLIFFHANGER_DOOR_TURN_48 ",
                _ => "",
            };
            let prose = "The storm battered the stone observatory windows while Elena studied the brass astrolabe and checked her ledger of alliances across three provinces. ";
            let body = format!("{marker}Turn {} — {}", i + 1, prose.repeat(3));
            msgs.push(mk_turn((i + 1) as u64, role, &body));
        }
        chat.messages = msgs;

        let turns = extract_chronological_turns(&chat);
        let total_tokens: usize = turns.iter().map(|t| t.token_count).sum();
        assert!(
            total_tokens > (chat.load_params.n_ctx as usize) * 5,
            "Expected > 5x context window, got {total_tokens} vs n_ctx {}",
            chat.load_params.n_ctx
        );

        let budgets = compute_chunk_budgets(chat.load_params.n_ctx, SummaryMode::Balanced, None);
        let tok_fn = |s: &str| estimate_tokens_accurate(s);
        let chunks = build_chronological_chunks(
            &turns,
            budgets.max_chunk_input_tokens,
            budgets.overlap_tokens,
            &tok_fn,
        );
        assert!(chunks.len() > 6, "Expected multi-chunk hierarchy, got {}", chunks.len());

        // Every chunk must respect chunk token budget
        for c in &chunks {
            assert!(
                c.token_count <= budgets.max_chunk_input_tokens,
                "Chunk {} exceeded budget: {} > {}",
                c.chunk_index,
                c.token_count,
                budgets.max_chunk_input_tokens
            );
        }

        // Strict chronological order & 100% turn coverage including earliest & latest markers
        assert_eq!(chunks.first().unwrap().start_msg_idx, 0);
        assert_eq!(chunks.last().unwrap().end_msg_idx, turns.len() - 1);
        for w in chunks.windows(2) {
            assert!(w[0].start_msg_idx <= w[1].start_msg_idx);
            assert!(w[0].end_msg_idx <= w[1].end_msg_idx);
        }
        assert!(chunks[0].combined_text.contains("EARLY_SECRET_RING_TURN_1"));
        assert!(chunks
            .iter()
            .any(|c| c.combined_text.contains("MID_COUNCIL_BETRAYAL_TURN_24")));
        assert!(chunks
            .last()
            .unwrap()
            .combined_text
            .contains("FINAL_CLIFFHANGER_DOOR_TURN_48"));
    }

    #[test]
    fn oversized_single_message_splits_without_dropping_words() {
        let mut chat = ChatSession::default();
        chat.load_params.n_ctx = 1024;
        let big_msg = (0..180)
            .map(|i| format!("Sentence_{i}_unique: the knight crosses bridge #{i}."))
            .collect::<Vec<_>>()
            .join(" ");
        chat.messages = vec![mk_turn(1, Role::User, &big_msg)];

        let turns = extract_chronological_turns(&chat);
        let budgets = compute_chunk_budgets(chat.load_params.n_ctx, SummaryMode::Balanced, None);
        let tok_fn = |s: &str| estimate_tokens_accurate(s);
        let chunks = build_chronological_chunks(
            &turns,
            budgets.max_chunk_input_tokens,
            budgets.overlap_tokens,
            &tok_fn,
        );
        assert!(chunks.len() >= 2);
        let joined: String = chunks
            .iter()
            .map(|c| c.combined_text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(joined.contains("Sentence_0_unique"));
        assert!(joined.contains("Sentence_89_unique"));
        assert!(joined.contains("Sentence_179_unique"));
    }

    #[test]
    fn summary_modes_and_budgets_scale_with_n_ctx() {
        let small = compute_chunk_budgets(1024, SummaryMode::Concise, Some(400));
        let large = compute_chunk_budgets(16384, SummaryMode::Detailed, Some(2400));
        assert!(small.max_chunk_input_tokens + small.chunk_output_tokens < 1024);
        assert!(large.max_chunk_input_tokens > small.max_chunk_input_tokens * 4);
        assert_eq!(SummaryMode::Concise.label(), "Concise");
        assert_eq!(SummaryMode::Balanced.label(), "Balanced");
        assert_eq!(SummaryMode::Detailed.label(), "Detailed");
    }

    #[test]
    fn backend_tokenize_endpoint_used_when_available_else_fallback() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let srv = tokio::spawn(async move {
                if let Ok((mut sock, _)) = listener.accept().await {
                    let mut buf = [0u8; 1024];
                    let _ = sock.read(&mut buf).await;
                    let body = r#"{"tokens":[101,102,103,104,105,106,107]}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                }
            });

            let client = reqwest::Client::new();
            let (cnt, src) = count_tokens_live_or_fallback(
                &client,
                "127.0.0.1",
                port,
                "Hello roleplay world",
                true,
            )
            .await;
            assert_eq!(cnt, 7);
            assert_eq!(src, TokenizerSource::BackendEndpoint);
            let _ = srv.await;

            // Closed port falls back cleanly without failing
            let (fb_cnt, fb_src) = count_tokens_live_or_fallback(
                &client,
                "127.0.0.1",
                1,
                "Hello roleplay world",
                true,
            )
            .await;
            assert!(fb_cnt >= 1);
            assert_eq!(fb_src, TokenizerSource::HeuristicFallback);
        });
    }

    #[test]
    fn validation_preserves_and_normalizes_continuation_point() {
        let missing = "### Story Overview\nThe tower fell.\n\n### Characters\nMara.\n\nCurrent Scene - Continuation Point\nMara holds the brass lantern in the rain waiting for Rowan's answer.";
        let val = validate_and_normalize_summary(missing, SummaryMode::Balanced, 5000, "[Turn 9 | User]\nRowan reaches out.");
        assert!(val.normalized_text.contains(CONTINUATION_HEADING));
        assert!(val.normalized_text.contains("Compression note"));

        let completely_missing = "Just a short paragraph.";
        let fallback_val = validate_and_normalize_summary(
            completely_missing,
            SummaryMode::Balanced,
            200,
            "[Turn 4 | Assistant]\nWait for my signal.",
        );
        assert!(fallback_val.normalized_text.contains(CONTINUATION_HEADING));
        assert!(fallback_val.normalized_text.contains("Wait for my signal."));
        assert!(!fallback_val.warnings.is_empty());
    }

    #[test]
    fn continue_in_new_chat_preserves_original_and_reuses_story_folder() {
        let mut orig = ChatSession::default();
        orig.id = "orig_tavern".into();
        orig.title = "Moonlit Tavern".into();
        orig.preset_name = "Creative RP".into();
        orig.system_prompt = "Write immersive third-person fantasy.".into();
        orig.load_params.n_ctx = 8192;
        orig.inference_params.temp = 0.72;
        orig.messages = vec![
            mk_turn(1, Role::User, "We enter the tavern."),
            mk_turn(2, Role::Assistant, "The barkeep watches quietly."),
        ];

        let mut summaries = std::collections::HashMap::new();
        let rec1 = upsert_saved_summary(
            &mut orig,
            &mut summaries,
            None,
            format!("### Story Overview\nInitial summary.\n\n### {CONTINUATION_HEADING}\nWaiting at bar."),
            SummaryMode::Balanced,
            None,
            1200,
            "Backend /tokenize",
            vec![],
            1,
        );

        // User edits summary before creating continuation chat
        let edited_text = format!(
            "### Story Overview\nUSER_EDITED_SWORD_COLOR_CRIMSON.\n\n### {CONTINUATION_HEADING}\nSitting at booth 4."
        );
        let updated = upsert_saved_summary(
            &mut orig,
            &mut summaries,
            Some(&rec1.summary_id),
            edited_text.clone(),
            SummaryMode::Balanced,
            None,
            1200,
            "Backend /tokenize",
            vec![],
            1,
        );
        assert_eq!(orig.messages.len(), 2, "Original conversation messages must not change");
        assert_eq!(orig.latest_summary_id.as_deref(), Some(updated.summary_id.as_str()));

        let mut folders = Vec::new();
        let mut rec_mut = summaries.get_mut(&updated.summary_id).unwrap();
        let part2 = build_continuation_chat_and_folder(
            &mut orig,
            &mut folders,
            0,
            Some(&mut rec_mut),
            &edited_text,
        );

        assert_eq!(folders.len(), 1);
        assert_eq!(folders[0].name, "Moonlit Tavern");
        assert_eq!(orig.story_folder_id.as_deref(), Some(folders[0].id.as_str()));
        assert_eq!(part2.story_folder_id.as_deref(), Some(folders[0].id.as_str()));
        assert_eq!(part2.continuation_of.as_deref(), Some("orig_tavern"));
        assert!(part2.branched_from.is_none());
        assert!(part2.messages.is_empty(), "Continuation chat must start without copied transcript messages");
        assert!(part2.continuation_context.contains("USER_EDITED_SWORD_COLOR_CRIMSON"));
        assert_eq!(part2.system_prompt, "Write immersive third-person fantasy.");
        assert_eq!(part2.preset_name, "Creative RP");
        assert_eq!(part2.load_params.n_ctx, 8192);
        assert!((part2.inference_params.temp - 0.72).abs() < 0.001);

        // Rename folder independently, then create a second continuation -> reuses folder & keeps independent name
        folders[0].name = "Silver Moon Chronicle".into();
        let mut part3_src = part2.clone();
        let mut rec2 = summaries.get_mut(&updated.summary_id).unwrap();
        let part3 = build_continuation_chat_and_folder(
            &mut part3_src,
            &mut folders,
            1,
            Some(&mut rec2),
            "Part 2 ending.",
        );
        assert_eq!(folders.len(), 1);
        assert_eq!(folders[0].name, "Silver Moon Chronicle");
        assert_eq!(part3.story_folder_id.as_deref(), Some(folders[0].id.as_str()));
    }

    #[test]
    fn sse_parser_handles_completion_without_done_and_errors() {
        let ok_chunk = parse_sse_data_payload(
            "{\"choices\":[{\"delta\":{\"content\":\"### Story Overview\"},\"finish_reason\":null}]}",
        )
        .unwrap()
        .unwrap();
        assert_eq!(ok_chunk.0, "### Story Overview");
        assert!(!ok_chunk.2);

        let eof_chunk = parse_sse_data_payload(
            r#"{"choices":[{"delta":{"content":" Done."},"finish_reason":"stop"}]}"#,
        )
        .unwrap()
        .unwrap();
        assert_eq!(eof_chunk.0, " Done.");
        assert!(eof_chunk.2);

        let err = parse_sse_data_payload(
            r#"{"error":{"message":"exceeded model context size","type":"invalid_request_error"}}"#,
        )
        .unwrap_err();
        assert!(err.contains("exceeded model context size"));
    }
}
