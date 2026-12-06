use crate::theme;
use crate::types::{ChatSession, Role};
use chrono::Timelike;
use egui::{vec2, Align, Frame, Layout, RichText, ScrollArea, Stroke, Ui};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

const MAX_TRACKED_WORDS: usize = 400;
const PRUNE_THRESHOLD_WORDS: usize = 650;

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
    pub total_tokens_generated: u64,
    pub total_summaries_created: u64,
    pub total_downloads_completed: u64,
    pub word_counts: HashMap<String, u64>,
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
            total_tokens_generated: 0,
            total_summaries_created: 0,
            total_downloads_completed: 0,
            word_counts: HashMap::new(),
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
            | "i'm"
            | "you're"
            | "it's"
            | "that's"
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

impl UserStatsMemory {
    pub fn ensure_buckets(&mut self) {
        if self.hour_buckets.len() != 24 {
            self.hour_buckets.resize(24, 0);
        }
    }

    pub fn load_from(base: &Path) -> Self {
        let path = crate::storage::user_stats_path_in(base);
        let mut s: Self = fs::read_to_string(path)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default();
        s.ensure_buckets();
        s
    }

    pub fn save_to(&self, base: &Path) {
        let _ = fs::create_dir_all(base);
        let path = crate::storage::user_stats_path_in(base);
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = fs::write(path, json);
        }
    }

    pub fn load() -> Self {
        Self::load_from(&crate::storage::app_data_dir())
    }

    pub fn save(&self) {
        self.save_to(&crate::storage::app_data_dir());
    }

    pub fn seed_from_chats_once(&mut self, chats: &[ChatSession], summary_count: usize) {
        if self.seeded_from_archive {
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

    pub fn observe_message_at(
        &mut self,
        text: &str,
        role: Role,
        chat_title: &str,
        is_continuation: bool,
        local_hour: u32,
    ) {
        self.ensure_buckets();
        match role {
            Role::User => self.total_user_messages += 1,
            Role::Assistant => self.total_assistant_messages += 1,
            Role::System => {}
        }
        let est_tok = ((text.chars().count() + 3) / 4) as u64;
        if role == Role::Assistant {
            self.total_tokens_generated += est_tok;
        }
        let h_idx = (local_hour as usize).min(23);
        if role == Role::User {
            self.hour_buckets[h_idx] += 1;
        }

        // Tokenize user messages cleanly for common-word memory (skip noisy system/code templates)
        if role == Role::User {
            let mut word_buf = String::new();
            let mut word_total = 0usize;
            for ch in text.chars() {
                if ch.is_ascii_alphabetic() || ch == '\'' {
                    word_buf.push(ch.to_ascii_lowercase());
                } else if !word_buf.is_empty() {
                    let clean = word_buf.trim_matches('\'');
                    if clean.len() >= 3 && !is_stopword(clean) {
                        *self.word_counts.entry(clean.to_string()).or_insert(0) += 1;
                        word_total += 1;
                    }
                    word_buf.clear();
                }
            }
            if !word_buf.is_empty() {
                let clean = word_buf.trim_matches('\'');
                if clean.len() >= 3 && !is_stopword(clean) {
                    *self.word_counts.entry(clean.to_string()).or_insert(0) += 1;
                    word_total += 1;
                }
            }
            if self.word_counts.len() > PRUNE_THRESHOLD_WORDS {
                self.prune_word_counts();
            }

            let combined_lower = format!("{} {}", chat_title, text).to_ascii_lowercase();
            let themes = classify_theme_keywords(&combined_lower);
            for t in &themes {
                *self.theme_counts.entry((*t).to_string()).or_insert(0) += 1;
            }

            // Classify primary activity passively
            let activity = if is_continuation {
                "Story Continuation & Long RP"
            } else if themes.contains(&"Coding & Technical") {
                "Coding & Debugging"
            } else if themes.contains(&"Roleplay & Story")
                || themes.contains(&"Romance & Relationships")
                || word_total >= 28
            {
                "Long-form Roleplay & Storytelling"
            } else {
                "Quick Chat & Brainstorming"
            };
            *self.activity_counts.entry(activity.to_string()).or_insert(0) += 1;
        }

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

    fn prune_word_counts(&mut self) {
        let mut pairs: Vec<(String, u64)> = self.word_counts.drain().collect();
        pairs.sort_by(|a, b| b.1.cmp(&a.1));
        pairs.truncate(MAX_TRACKED_WORDS);
        self.word_counts = pairs.into_iter().collect();
    }

    pub fn top_words(&self, limit: usize) -> Vec<(&str, u64)> {
        let mut items: Vec<(&str, u64)> =
            self.word_counts.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        items.truncate(limit);
        items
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
                        RichText::new("Stats & Passive Memory")
                            .font(theme::display_font(22.0))
                            .color(theme::p().heading_fg),
                    );
                    ui.label(
                        RichText::new("Lightweight local memory updated passively as you chat, continue stories, and load models.")
                            .size(12.0)
                            .color(theme::p().text_muted),
                    );
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if *confirm_reset {
                        if ui.button("Cancel").clicked() {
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

            ui.add_space(12.0);

            // Top 4 Highlight KPI Cards
            let cols = if avail_w >= 860.0 {
                4
            } else if avail_w >= 500.0 {
                2
            } else {
                1
            };
            let gap = 10.0;
            let card_w = ((avail_w - gap * (cols as f32 - 1.0)) / cols as f32).max(160.0);

            let top_word = stats
                .most_common_word()
                .map(|(w, c)| (format!("\"{w}\""), format!("Used {c} times")))
                .unwrap_or_else(|| ("—".to_string(), "Send messages to track".to_string()));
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
                .unwrap_or_else(|| ("—".to_string(), "No conversations tracked yet".to_string()));
            let fav_thing = (
                stats.favourite_thing_to_do(),
                format!("Peak time: {}", stats.peak_hour_label()),
            );
            let time_spent = (
                stats.formatted_hours_spent(),
                format!("Across {} sessions", stats.session_count.max(1)),
            );

            let cards = [
                ("Hours Spent", time_spent.0, time_spent.1, theme::p().accent_blue_pill_fg),
                ("Most Common Word", top_word.0, top_word.1, theme::p().accent_teal_fg),
                ("Most Common Theme", top_theme.0, top_theme.1, theme::p().accent_purple_fg),
                ("Favourite Thing To Do", fav_thing.0, fav_thing.1, theme::p().accent_green),
            ];

            for chunk in cards.chunks(cols) {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    for (label, value, sub, accent) in chunk {
                        Frame::new()
                            .fill(theme::p().bg_panel)
                            .stroke(Stroke::new(1.0, theme::p().border))
                            .corner_radius(6.0)
                            .inner_margin(12.0)
                            .show(ui, |ui| {
                                let inner = (card_w - 24.0).max(80.0);
                                ui.set_width(inner);
                                ui.set_max_width(inner);
                                ui.vertical(|ui| {
                                    ui.set_max_width(inner);
                                    ui.label(
                                        RichText::new(*label)
                                            .size(11.5)
                                            .color(theme::p().text_muted),
                                    );
                                    ui.add_space(4.0);
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(value)
                                                .font(theme::stats_font(16.5))
                                                .strong()
                                                .color(*accent),
                                        )
                                        .wrap(),
                                    );
                                    ui.add_space(2.0);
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
                ui.add_space(8.0);
            }

            ui.add_space(6.0);

            // Detail Panels (Top Words + Themes / Activities & Models)
            let two_col = avail_w >= 720.0;
            let col_w = if two_col {
                ((avail_w - 12.0) * 0.5).max(240.0)
            } else {
                avail_w
            };

            let render_words_and_totals = |ui: &mut Ui, w: f32| {
                Frame::new()
                    .fill(theme::p().bg_panel)
                    .stroke(Stroke::new(1.0, theme::p().border))
                    .corner_radius(6.0)
                    .inner_margin(12.0)
                    .show(ui, |ui| {
                        let inner = (w - 24.0).max(120.0);
                        ui.allocate_ui_with_layout(
                            vec2(inner, 0.0),
                            Layout::top_down(Align::LEFT),
                            |ui| {
                                ui.set_width(inner);
                                ui.set_max_width(inner);
                                ui.label(
                                    RichText::new("Most Common Words")
                                        .size(13.5)
                                        .strong()
                                        .color(theme::p().text_primary),
                                );
                                ui.add_space(6.0);
                                let words = stats.top_words(12);
                                if words.is_empty() {
                                    ui.label(
                                        RichText::new("No user messages tracked yet.")
                                            .size(12.0)
                                            .color(theme::p().text_muted),
                                    );
                                } else {
                                    let max_cnt = words[0].1.max(1) as f32;
                                    for (word, cnt) in words {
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
                                            vec2(inner, 5.0),
                                            egui::Sense::hover(),
                                        );
                                        ui.painter().rect_filled(bar_rect, 2.5, theme::p().bg_input);
                                        ui.painter().rect_filled(
                                            egui::Rect::from_min_size(
                                                bar_rect.min,
                                                vec2(bar_rect.width() * pct, bar_rect.height()),
                                            ),
                                            2.5,
                                            theme::p().accent_teal,
                                        );
                                        ui.add_space(4.0);
                                    }
                                }

                                ui.add_space(8.0);
                                ui.separator();
                                ui.add_space(6.0);
                                ui.label(
                                    RichText::new("Passive Memory Counters")
                                        .size(13.0)
                                        .strong()
                                        .color(theme::p().text_primary),
                                );
                                ui.add_space(4.0);
                                for (k, v) in [
                                    ("Messages Sent (User)", format!("{}", stats.total_user_messages)),
                                    ("Replies Received (AI)", format!("{}", stats.total_assistant_messages)),
                                    ("Est. Tokens Generated", format!("{}", stats.total_tokens_generated)),
                                    ("Story Summaries Created", format!("{}", stats.total_summaries_created)),
                                    ("Downloads Completed", format!("{}", stats.total_downloads_completed)),
                                ] {
                                    ui.horizontal(|ui| {
                                        ui.set_width(inner);
                                        ui.label(
                                            RichText::new(k)
                                                .size(11.5)
                                                .color(theme::p().text_secondary),
                                        );
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            ui.label(
                                                RichText::new(v)
                                                    .size(11.5)
                                                    .color(theme::p().text_primary),
                                            );
                                        });
                                    });
                                }
                            },
                        );
                    });
            };

            let render_themes_and_models = |ui: &mut Ui, w: f32| {
                Frame::new()
                    .fill(theme::p().bg_panel)
                    .stroke(Stroke::new(1.0, theme::p().border))
                    .corner_radius(6.0)
                    .inner_margin(12.0)
                    .show(ui, |ui| {
                        let inner = (w - 24.0).max(120.0);
                        ui.allocate_ui_with_layout(
                            vec2(inner, 0.0),
                            Layout::top_down(Align::LEFT),
                            |ui| {
                                ui.set_width(inner);
                                ui.set_max_width(inner);

                                ui.label(
                                    RichText::new("Common Themes & Interests")
                                        .size(13.5)
                                        .strong()
                                        .color(theme::p().text_primary),
                                );
                                ui.add_space(6.0);
                                let themes = stats.top_themes();
                                if themes.is_empty() {
                                    ui.label(
                                        RichText::new("Themes populate automatically as conversations grow.")
                                            .size(12.0)
                                            .color(theme::p().text_muted),
                                    );
                                } else {
                                    let max_t = themes[0].1.max(1) as f32;
                                    for (name, cnt) in themes.into_iter().take(6) {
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
                                            vec2(inner, 5.0),
                                            egui::Sense::hover(),
                                        );
                                        ui.painter().rect_filled(bar_rect, 2.5, theme::p().bg_input);
                                        ui.painter().rect_filled(
                                            egui::Rect::from_min_size(
                                                bar_rect.min,
                                                vec2(bar_rect.width() * pct, bar_rect.height()),
                                            ),
                                            2.5,
                                            theme::p().accent_purple,
                                        );
                                        ui.add_space(4.0);
                                    }
                                }

                                ui.add_space(8.0);
                                ui.separator();
                                ui.add_space(6.0);
                                ui.label(
                                    RichText::new("Favourite Activities")
                                        .size(13.0)
                                        .strong()
                                        .color(theme::p().text_primary),
                                );
                                ui.add_space(4.0);
                                for (act, cnt) in stats.top_activities().into_iter().take(5) {
                                    ui.horizontal(|ui| {
                                        ui.set_width(inner);
                                        ui.label(
                                            RichText::new(act)
                                                .size(11.5)
                                                .color(theme::p().text_secondary),
                                        );
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            ui.label(
                                                RichText::new(format!("{cnt}"))
                                                    .size(11.5)
                                                    .color(theme::p().text_primary),
                                            );
                                        });
                                    });
                                }

                                ui.add_space(8.0);
                                ui.separator();
                                ui.add_space(6.0);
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
                                        RichText::new("No model loads recorded yet.")
                                            .size(11.5)
                                            .color(theme::p().text_muted),
                                    );
                                } else {
                                    for m in models.into_iter().take(6) {
                                        ui.horizontal(|ui| {
                                            ui.set_width(inner);
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(&m.name)
                                                        .size(11.5)
                                                        .color(theme::p().text_primary),
                                                )
                                                .truncate(),
                                            );
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                ui.label(
                                                    RichText::new(format!("{} loads", m.loads))
                                                        .size(11.0)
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

            if two_col {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = 12.0;
                    render_words_and_totals(ui, col_w);
                    render_themes_and_models(ui, col_w);
                });
            } else {
                render_words_and_totals(ui, col_w);
                ui.add_space(10.0);
                render_themes_and_models(ui, col_w);
            }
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
        stats.observe_model_load("llama-3.2-3b-q4");
        stats.observe_summary_created();
        stats.tick_active_seconds(5400);

        assert_eq!(stats.most_common_word().map(|(w, c)| (w, c)), Some(("tavern", 3)));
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
}
