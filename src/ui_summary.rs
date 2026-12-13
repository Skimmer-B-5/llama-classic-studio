use crate::icons::{self, Icon};
use crate::summarizer::{estimate_tokens_accurate, CONTINUATION_HEADING};
use crate::theme;
use crate::types::{ChatSession, ConversationSummaryRecord, StoryFolder, SummaryChunkRecord, SummaryMode};
use crate::ui_chat::ChatAction;
use egui::{vec2, Align, Color32, Frame, Layout, RichText, ScrollArea, Stroke, TextEdit, Ui};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SummaryModalPurpose {
    SummarizeOnly,
    SummarizeAndContinue,
}

#[derive(Debug, Clone)]
pub struct SummaryUiState {
    pub open: bool,
    pub purpose: SummaryModalPurpose,
    pub source_chat_id: String,
    pub summary_id: Option<String>,
    pub version: u32,
    pub mode: SummaryMode,
    pub use_custom_target_tokens: bool,
    pub target_tokens_input: usize,
    pub draft_content: String,
    pub dirty: bool,
    pub original_tokens: usize,
    pub summary_tokens: usize,
    pub synthesis_passes: usize,
    pub tokenizer_source: String,
    pub intermediate_chunks: Vec<SummaryChunkRecord>,
    pub show_chunks: bool,
    pub is_running: bool,
    pub active_job_id: u64,
    pub progress_fraction: f32,
    pub progress_label: String,
    pub error_message: Option<String>,
    pub warning_message: Option<String>,
    pub confirm_regenerate: bool,
    pub destination_chat_ids: Vec<String>,
}

impl Default for SummaryUiState {
    fn default() -> Self {
        Self {
            open: false,
            purpose: SummaryModalPurpose::SummarizeOnly,
            source_chat_id: String::new(),
            summary_id: None,
            version: 0,
            mode: SummaryMode::Balanced,
            use_custom_target_tokens: false,
            target_tokens_input: SummaryMode::Balanced.default_target_tokens(),
            draft_content: String::new(),
            dirty: false,
            original_tokens: 0,
            summary_tokens: 0,
            synthesis_passes: 0,
            tokenizer_source: String::new(),
            intermediate_chunks: Vec::new(),
            show_chunks: false,
            is_running: false,
            active_job_id: 0,
            progress_fraction: 0.0,
            progress_label: String::new(),
            error_message: None,
            warning_message: None,
            confirm_regenerate: false,
            destination_chat_ids: Vec::new(),
        }
    }
}

impl SummaryUiState {
    pub fn load_from_record(&mut self, chat_id: &str, rec: &ConversationSummaryRecord) {
        self.source_chat_id = chat_id.to_string();
        self.summary_id = Some(rec.summary_id.clone());
        self.version = rec.version;
        self.mode = rec.mode;
        if let Some(t) = rec.target_summary_tokens {
            self.use_custom_target_tokens = true;
            self.target_tokens_input = t;
        } else {
            self.use_custom_target_tokens = false;
            self.target_tokens_input = rec.mode.default_target_tokens();
        }
        self.draft_content = rec.content.clone();
        self.dirty = false;
        self.original_tokens = rec.original_token_count;
        self.summary_tokens = rec.summary_token_count;
        self.synthesis_passes = rec.synthesis_passes;
        self.tokenizer_source = rec.tokenizer_source.clone();
        self.intermediate_chunks = rec.intermediate_chunk_summaries.clone();
        self.error_message = rec.last_error.clone().filter(|_| !rec.completed);
        self.warning_message = if rec.completed { rec.last_error.clone() } else { None };
        self.confirm_regenerate = false;
        self.destination_chat_ids = rec.destination_chat_ids.clone();
    }

    pub fn clear_for_new_chat(&mut self, chat_id: &str) {
        self.source_chat_id = chat_id.to_string();
        self.summary_id = None;
        self.version = 0;
        self.draft_content.clear();
        self.dirty = false;
        self.original_tokens = 0;
        self.summary_tokens = 0;
        self.synthesis_passes = 0;
        self.tokenizer_source.clear();
        self.intermediate_chunks.clear();
        self.error_message = None;
        self.warning_message = None;
        self.confirm_regenerate = false;
        self.destination_chat_ids.clear();
    }
}

#[derive(Debug, Clone)]
pub enum SummaryModalAction {
    None,
    Close,
    StartGenerate {
        chat_id: String,
        mode: SummaryMode,
        target_tokens: Option<usize>,
        reuse_partial: Vec<SummaryChunkRecord>,
        existing_summary_id: Option<String>,
    },
    CancelJob,
    SaveDraft {
        chat_id: String,
        summary_id: Option<String>,
        content: String,
        mode: SummaryMode,
        target_tokens: Option<usize>,
    },
    ContinueInNewChat {
        source_chat_id: String,
        summary_id: Option<String>,
        content: String,
        mode: SummaryMode,
        target_tokens: Option<usize>,
    },
    OpenChat(String),
}

#[derive(Debug, Clone, Default)]
pub struct StoryStripContext {
    pub has_saved_summary: bool,
    pub saved_summary_tokens: usize,
    pub parent_id: Option<String>,
    pub parent_title: Option<String>,
    pub parent_is_continuation: bool,
    pub folder_name: Option<String>,
    pub is_summarizing_this: bool,
    pub is_summarizing_other: bool,
    pub progress_fraction: f32,
    pub progress_label: String,
    pub effective_sys_tokens: usize,
}

#[derive(Debug, Default)]
pub struct SummarySidebarUi {
    pub renaming_chat_id: Option<String>,
    pub renaming_chat_draft: String,
    pub renaming_folder_id: Option<String>,
    pub renaming_folder_draft: String,
    pub creating_folder: bool,
    pub new_folder_draft: String,
}

pub fn render_chat_story_strip(
    ui: &mut Ui,
    chat: &mut ChatSession,
    strip: &StoryStripContext,
    show_inline_context: &mut bool,
    context_dirty: &mut bool,
) -> ChatAction {
    let mut action = ChatAction::None;
    let avail_w = ui.available_width().max(120.0);
    let compact = avail_w < 680.0;

    Frame::new()
        .fill(theme::p().bg_history)
        .inner_margin(egui::Margin::symmetric(12, 4))
        .show(ui, |ui| {
            ui.set_min_width((avail_w - 24.0).max(60.0));
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(6.0, 4.0);

                // Action A: Summarize
                let sum_lbl = if strip.has_saved_summary {
                    if compact {
                        "Summary".to_string()
                    } else if strip.saved_summary_tokens > 0 {
                        format!("View Summary ({}t)", strip.saved_summary_tokens)
                    } else {
                        "View / Edit Summary".to_string()
                    }
                } else {
                    "Summarize".to_string()
                };
                if icons::icon_text_button(
                    ui,
                    Icon::Description,
                    &sum_lbl,
                    13.0,
                    11.5,
                    [if compact { 82.0 } else { 112.0 }, 24.0],
                    if strip.has_saved_summary {
                        theme::p().accent_teal_bg
                    } else {
                        theme::p().bg_input
                    },
                    Stroke::new(
                        1.0,
                        if strip.has_saved_summary {
                            theme::p().accent_teal
                        } else {
                            theme::p().border
                        },
                    ),
                    if strip.has_saved_summary {
                        theme::p().accent_teal_fg
                    } else {
                        theme::p().text_primary
                    },
                    if strip.has_saved_summary {
                        theme::p().accent_teal_fg
                    } else {
                        theme::p().text_secondary
                    },
                    4,
                )
                .on_hover_text("Summarize entire chronological conversation & save with this chat")
                .clicked()
                {
                    action = ChatAction::OpenSummarizeModal;
                }

                // Action B: Summarize & Continue
                let cont_lbl = if compact {
                    "Continue Story"
                } else {
                    "Summarize & Continue"
                };
                if icons::icon_text_button(
                    ui,
                    Icon::Continue,
                    cont_lbl,
                    13.0,
                    11.5,
                    [if compact { 112.0 } else { 152.0 }, 24.0],
                    theme::p().accent_blue_pill_bg,
                    Stroke::new(1.0, theme::p().accent_blue_border),
                    theme::p().accent_blue_pill_fg,
                    theme::p().accent_blue_pill_fg,
                    4,
                )
                .on_hover_text("Generate a continuity summary and continue this story in a new chat")
                .clicked()
                {
                    action = ChatAction::OpenSummarizeAndContinueModal;
                }

                if strip.is_summarizing_this {
                    let pct = (strip.progress_fraction * 100.0).clamp(0.0, 100.0) as u32;
                    let pill = egui::Button::new(
                        RichText::new(format!("Summarizing {pct}%..."))
                            .size(11.0)
                            .color(theme::p().accent_purple_fg),
                    )
                    .fill(theme::p().accent_purple_bg)
                    .stroke(Stroke::new(1.0, theme::p().accent_purple_border))
                    .corner_radius(4)
                    .min_size(vec2(105.0, 22.0));
                    if ui
                        .add(pill)
                        .on_hover_text(&strip.progress_label)
                        .clicked()
                    {
                        action = ChatAction::OpenSummarizeModal;
                    }
                } else if strip.is_summarizing_other {
                    theme::pill_badge(
                        ui,
                        "Summary job active in another chat",
                        theme::p().bg_input,
                        theme::p().text_muted,
                    );
                }

                // Relationship & Folder pills (calm neutral treatment)
                if let (Some(pid), Some(ptitle)) = (&strip.parent_id, &strip.parent_title) {
                    let prefix = if strip.parent_is_continuation {
                        "Continued from:"
                    } else {
                        "Branched from:"
                    };
                    let short_t: String = ptitle.chars().take(26).collect();
                    let label = if ptitle.chars().count() > 26 {
                        format!("{prefix} {short_t}...")
                    } else {
                        format!("{prefix} {short_t}")
                    };
                    let origin_btn = egui::Button::new(
                        RichText::new(label)
                            .size(11.0)
                            .color(theme::p().tag_fg),
                    )
                    .fill(theme::p().tag_bg)
                    .stroke(Stroke::new(1.0, theme::p().tag_border))
                    .corner_radius(4)
                    .min_size(vec2(90.0, 22.0));
                    if ui
                        .add(origin_btn)
                        .on_hover_text("Click to open the original conversation")
                        .clicked()
                    {
                        action = ChatAction::JumpToChat(pid.clone());
                    }
                }

                if chat.continuation_of.is_some() || !chat.continuation_context.trim().is_empty() {
                    let ctx_tok = estimate_tokens_accurate(&chat.continuation_context);
                    let ctx_lbl = if *show_inline_context {
                        format!("Hide Story Context ({ctx_tok}t)")
                    } else {
                        format!("Story Context ({ctx_tok}t)")
                    };
                    let ctx_btn = egui::Button::new(
                        RichText::new(ctx_lbl)
                            .size(11.0)
                            .color(theme::p().text_secondary),
                    )
                    .fill(theme::p().bg_input)
                    .stroke(Stroke::new(1.0, theme::p().border))
                    .corner_radius(4)
                    .min_size(vec2(105.0, 22.0));
                    if ui
                        .add(ctx_btn)
                        .on_hover_text("Inspect or edit the continuation background passed in system context")
                        .clicked()
                    {
                        *show_inline_context = !*show_inline_context;
                    }
                }

                if let Some(fname) = &strip.folder_name {
                    theme::pill_badge(
                        ui,
                        &format!("Folder: {}", truncate_chars(fname, 14)),
                        theme::p().bg_input,
                        theme::p().text_muted,
                    );
                }
            });

            if *show_inline_context && (chat.continuation_of.is_some() || !chat.continuation_context.trim().is_empty()) {
                ui.add_space(6.0);
                Frame::new()
                    .fill(theme::p().bg_panel)
                    .stroke(Stroke::new(1.0, theme::p().border_strong))
                    .corner_radius(5.0)
                    .inner_margin(8.0)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Continuation Background Context (injected into single system context; never overwrites visible messages)")
                                    .size(11.5)
                                    .color(theme::p().text_secondary),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.small_button("Close").clicked() {
                                    *show_inline_context = false;
                                }
                                ui.label(
                                    RichText::new(format!(
                                        "Total effective system: ~{} / {} tokens",
                                        strip.effective_sys_tokens, chat.load_params.n_ctx
                                    ))
                                    .size(11.0)
                                    .color(theme::p().text_muted),
                                );
                            });
                        });
                        ui.add_space(4.0);
                        ScrollArea::vertical()
                            .id_salt("inline_cont_ctx_scroll")
                            .max_height(150.0)
                            .show(ui, |ui| {
                                let resp = ui.add(
                                    TextEdit::multiline(&mut chat.continuation_context)
                                        .desired_width(f32::INFINITY)
                                        .desired_rows(5),
                                );
                                if resp.changed() {
                                    *context_dirty = true;
                                }
                            });
                    });
            }
        });

    let line_y = ui.cursor().top();
    ui.painter().hline(
        ui.available_rect_before_wrap().x_range(),
        line_y,
        Stroke::new(1.0, theme::p().border_subtle),
    );

    action
}

pub fn render_story_chats_sidebar(
    ui: &mut Ui,
    chats: &mut [ChatSession],
    folders: &[StoryFolder],
    summaries: &HashMap<String, ConversationSummaryRecord>,
    active_chat_id: &str,
    sidebar_ui: &mut SummarySidebarUi,
) -> ChatAction {
    let mut action = ChatAction::None;

    // Header bar ("Chats" + "+ Folder" + "+ New Chat")
    let sidebar_w = ui.available_width();
    let compact_hdr = sidebar_w < 236.0;
    ui.allocate_ui_with_layout(
        vec2(sidebar_w.max(120.0), 28.0),
        Layout::right_to_left(Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            let new_btn = if compact_hdr {
                egui::Button::new(
                    RichText::new("+ New Chat")
                        .size(11.0)
                        .color(theme::p().text_primary),
                )
                .fill(theme::p().bg_input)
                .stroke(Stroke::new(1.0, theme::p().border))
                .corner_radius(4)
                .min_size(vec2(74.0, 24.0))
            } else {
                egui::Button::new((
                    RichText::new("+ New Chat")
                        .size(11.5)
                        .color(theme::p().text_primary),
                    RichText::new("Ctrl+N").size(10.0).color(theme::p().text_muted),
                ))
                .fill(theme::p().bg_input)
                .stroke(Stroke::new(1.0, theme::p().border))
                .corner_radius(4)
                .min_size(vec2(104.0, 26.0))
            };
            if ui
                .add(new_btn)
                .on_hover_text("Start a new conversation (Ctrl+N)")
                .clicked()
            {
                action = ChatAction::NewChat;
            }
            let folder_btn = egui::Button::new(
                RichText::new(if compact_hdr { "+Folder" } else { "+ Folder" })
                    .size(if compact_hdr { 10.5 } else { 11.0 })
                    .color(theme::p().text_secondary),
            )
            .fill(theme::p().bg_input)
            .stroke(Stroke::new(1.0, theme::p().border))
            .corner_radius(4)
            .min_size(vec2(if compact_hdr { 52.0 } else { 62.0 }, if compact_hdr { 24.0 } else { 26.0 }));
            if ui
                .add(folder_btn)
                .on_hover_text("Create a Story Folder to organize chats")
                .clicked()
            {
                sidebar_ui.creating_folder = !sidebar_ui.creating_folder;
                if sidebar_ui.creating_folder {
                    sidebar_ui.new_folder_draft.clear();
                }
            }
            let title_w = ui.available_width().max(32.0);
            ui.allocate_ui_with_layout(
                vec2(title_w, 24.0),
                Layout::left_to_right(Align::Center),
                |ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new("Chats")
                                .size(13.5)
                                .strong()
                                .color(theme::p().text_primary),
                        )
                        .truncate(),
                    );
                },
            );
        },
    );

    if sidebar_ui.creating_folder {
        ui.add_space(4.0);
        Frame::new()
            .fill(theme::p().bg_panel)
            .stroke(Stroke::new(1.0, theme::p().border))
            .corner_radius(4.0)
            .inner_margin(egui::Margin::symmetric(6, 5))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let resp = ui.add(
                        TextEdit::singleline(&mut sidebar_ui.new_folder_draft)
                            .hint_text("Folder name...")
                            .desired_width((ui.available_width() - 62.0).max(70.0)),
                    );
                    let enter = resp.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    if (ui.small_button("Create").clicked() || enter)
                        && !sidebar_ui.new_folder_draft.trim().is_empty()
                    {
                        action =
                            ChatAction::CreateStoryFolder(sidebar_ui.new_folder_draft.trim().to_string());
                        sidebar_ui.new_folder_draft.clear();
                        sidebar_ui.creating_folder = false;
                    }
                    if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                        sidebar_ui.creating_folder = false;
                    }
                });
            });
    }

    ui.add_space(6.0);
    ui.separator();
    ui.add_space(4.0);

    let title_by_id: HashMap<String, String> = chats
        .iter()
        .map(|c| (c.id.clone(), c.title.clone()))
        .collect();

    let row_w = ui.available_width().max(120.0);

    // 1. Render Story Folders with their grouped chats above the virtualized unfoldered list.
    if !folders.is_empty() {
        ScrollArea::vertical()
            .id_salt("chats_sidebar_folders_scroll")
            .max_height((ui.available_height() * 0.45).max(120.0))
            .auto_shrink([false, true])
            .show(ui, |ui| {
                for folder in folders {
                    let mut folder_members: Vec<&ChatSession> = chats
                        .iter()
                        .filter(|c| c.story_folder_id.as_deref() == Some(folder.id.as_str()))
                        .collect();
                    folder_members.sort_by_key(|c| c.created_at);

                    let is_renaming_folder =
                        sidebar_ui.renaming_folder_id.as_deref() == Some(folder.id.as_str());

                    Frame::new()
                        .fill(theme::p().bg_panel)
                        .stroke(Stroke::new(1.0, theme::p().border_subtle))
                        .corner_radius(5.0)
                        .inner_margin(egui::Margin::symmetric(6, 5))
                        .show(ui, |ui| {
                            ui.set_min_width((row_w - 14.0).max(80.0));
                            let hdr_w = ui.available_width().max(80.0);
                            ui.allocate_ui_with_layout(
                                vec2(hdr_w, 20.0),
                                Layout::right_to_left(Align::Center),
                                |ui| {
                                    ui.spacing_mut().item_spacing.x = 2.0;
                                    if !is_renaming_folder {
                                        if icons::subtle_icon_button(
                                            ui,
                                            Icon::Delete,
                                            11.0,
                                            theme::p().text_muted,
                                            "Delete story folder (keeps all chats)",
                                        )
                                        .clicked()
                                        {
                                            action = ChatAction::DeleteStoryFolder(folder.id.clone());
                                        }
                                        if icons::subtle_icon_button(
                                            ui,
                                            Icon::Edit,
                                            11.0,
                                            theme::p().text_muted,
                                            "Rename story folder (keeps independent folder name)",
                                        )
                                        .clicked()
                                        {
                                            sidebar_ui.renaming_folder_id = Some(folder.id.clone());
                                            sidebar_ui.renaming_folder_draft = folder.name.clone();
                                        }
                                        ui.add_space(2.0);
                                        ui.label(
                                            RichText::new(format!("{}", folder_members.len()))
                                                .size(10.0)
                                                .color(theme::p().text_muted),
                                        );
                                        ui.add_space(4.0);
                                    }
                                    let left_w = ui.available_width().max(32.0);
                                    ui.allocate_ui_with_layout(
                                        vec2(left_w, 20.0),
                                        Layout::left_to_right(Align::Center),
                                        |ui| {
                                            ui.set_max_width(left_w);
                                            ui.set_clip_rect(ui.max_rect().intersect(ui.clip_rect()));
                                            ui.spacing_mut().item_spacing.x = 4.0;
                                            let chev = if folder.collapsed {
                                                Icon::ChevronRight
                                            } else {
                                                Icon::ChevronDown
                                            };
                                            if icons::subtle_icon_button(
                                                ui,
                                                chev,
                                                12.0,
                                                theme::p().text_muted,
                                                if folder.collapsed {
                                                    "Expand story folder"
                                                } else {
                                                    "Collapse story folder"
                                                },
                                            )
                                        .clicked()
                                        {
                                            action = ChatAction::ToggleStoryFolder(folder.id.clone());
                                        }
                                        ui.add(icons::svg_image(
                                            Icon::MyModels,
                                            13.0,
                                            theme::p().text_secondary,
                                        ));
                                        if is_renaming_folder {
                                            let rem = ui.available_width().max(50.0);
                                            let resp = ui.add(
                                                TextEdit::singleline(&mut sidebar_ui.renaming_folder_draft)
                                                    .desired_width(rem),
                                            );
                                            if resp.lost_focus()
                                                || ui.input(|i| i.key_pressed(egui::Key::Enter))
                                            {
                                                let trimmed =
                                                    sidebar_ui.renaming_folder_draft.trim().to_string();
                                                if !trimmed.is_empty() {
                                                    action = ChatAction::RenameStoryFolder {
                                                        folder_id: folder.id.clone(),
                                                        name: trimmed,
                                                    };
                                                }
                                                sidebar_ui.renaming_folder_id = None;
                                            }
                                        } else {
                                            let lbl = ui.add(
                                                egui::Label::new(
                                                    RichText::new(&folder.name)
                                                        .size(11.5)
                                                        .strong()
                                                        .color(theme::p().text_primary),
                                                )
                                                .truncate()
                                                .sense(egui::Sense::click()),
                                            );
                                            if lbl.clicked() {
                                                action =
                                                    ChatAction::ToggleStoryFolder(folder.id.clone());
                                            }
                                        }
                                    },
                                );
                            },
                        );

                        let folder_t = ui.ctx().animate_bool_with_time(
                            ui.make_persistent_id(("story_folder_anim", &folder.id)),
                            !folder.collapsed,
                            0.16,
                        );
                        if folder_t > 0.02 {
                            ui.scope(|ui| {
                                if folder_t < 0.999 {
                                    ui.multiply_opacity(folder_t);
                                }
                                ui.add_space(4.0);
                                if folder_members.is_empty() {
                                    ui.label(
                                        RichText::new("Empty folder — click folder icon on any chat to move here")
                                            .size(10.5)
                                            .color(theme::p().text_muted),
                                    );
                                }
                                for member in folder_members {
                                    let child_act = render_sidebar_chat_row(
                                        ui,
                                        member,
                                        folders,
                                        active_chat_id,
                                        summaries.get(member.latest_summary_id.as_deref().unwrap_or("")),
                                        &title_by_id,
                                        sidebar_ui,
                                        true,
                                    );
                                    if !matches!(child_act, ChatAction::None) {
                                        action = child_act;
                                    }
                                }
                            });
                        }
                    });
                    ui.add_space(5.0);
                }
            });
    }

    // 2. Render unfoldered chats using ScrollArea::show_rows (uniform 30px rows)
    let valid_folder_ids: std::collections::HashSet<&str> =
        folders.iter().map(|f| f.id.as_str()).collect();
    let unfoldered: Vec<&ChatSession> = chats
        .iter()
        .filter(|chat| {
            !chat
                .story_folder_id
                .as_ref()
                .is_some_and(|fid| valid_folder_ids.contains(fid.as_str()))
        })
        .collect();

    ScrollArea::vertical()
        .id_salt("chats_sidebar_story_scroll")
        .auto_shrink([false, false])
        .show_rows(ui, 30.0, unfoldered.len(), |ui, row_range| {
            for chat in &unfoldered[row_range] {
                let row_act = render_sidebar_chat_row(
                    ui,
                    chat,
                    folders,
                    active_chat_id,
                    summaries.get(chat.latest_summary_id.as_deref().unwrap_or("")),
                    &title_by_id,
                    sidebar_ui,
                    false,
                );
                if !matches!(row_act, ChatAction::None) {
                    action = row_act;
                }
            }
        });

    action
}

fn render_sidebar_chat_row(
    ui: &mut Ui,
    chat: &ChatSession,
    folders: &[StoryFolder],
    active_chat_id: &str,
    summary_rec: Option<&ConversationSummaryRecord>,
    title_by_id: &HashMap<String, String>,
    sidebar_ui: &mut SummarySidebarUi,
    inside_folder: bool,
) -> ChatAction {
    let mut action = ChatAction::None;
    let is_active = chat.id == active_chat_id;
    let is_renaming = sidebar_ui.renaming_chat_id.as_deref() == Some(chat.id.as_str());

    let fill = if is_active {
        theme::p().selected_chat_bg
    } else {
        Color32::TRANSPARENT
    };
    let stroke = Stroke::NONE;

    Frame::new()
        .fill(fill)
        .stroke(stroke)
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(if inside_folder { 6 } else { 8 }, 5))
        .show(ui, |ui| {
            let row_w = ui.available_width().max(80.0);
            if is_renaming {
                let resp = ui.add(
                    TextEdit::singleline(&mut sidebar_ui.renaming_chat_draft)
                        .desired_width((row_w - 8.0).max(50.0)),
                );
                if resp.lost_focus() || ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    let next_title = sidebar_ui.renaming_chat_draft.trim().to_string();
                    if !next_title.is_empty() {
                        action = ChatAction::RenameChat {
                            chat_id: chat.id.clone(),
                            title: next_title,
                        };
                    }
                    sidebar_ui.renaming_chat_id = None;
                }
                return;
            }

            let mut info_lines = vec![
                format!("Title: {}", chat.title),
                format!("Turns: {}", chat.messages.len()),
            ];
            if !chat.last_model_path.is_empty() {
                info_lines.push(format!(
                    "Model: {}",
                    crate::ui_chat::compact_model_badge_name(&chat.last_model_path)
                ));
            }
            if let Some(pid) = &chat.continuation_of {
                let ptitle = title_by_id
                    .get(pid)
                    .map(String::as_str)
                    .unwrap_or("(archived/deleted)");
                info_lines.push(format!("Continuation of: {ptitle}"));
            }
            if let Some(bid) = &chat.branched_from {
                let btitle = title_by_id
                    .get(bid)
                    .map(String::as_str)
                    .unwrap_or("(archived/deleted)");
                info_lines.push(format!("Branched from: {btitle}"));
            }
            if let Some(rec) = summary_rec {
                info_lines.push(format!(
                    "Summary v{}: {} -> {} tokens ({})",
                    rec.version,
                    rec.original_token_count,
                    rec.summary_token_count,
                    rec.mode.label()
                ));
            }

            ui.allocate_ui_with_layout(
                vec2(row_w, 20.0),
                Layout::right_to_left(Align::Center),
                |ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    if icons::subtle_icon_button(
                        ui,
                        Icon::Delete,
                        11.5,
                        theme::p().text_muted,
                        "Delete conversation",
                    )
                    .clicked()
                    {
                        action = ChatAction::DeleteChat(chat.id.clone());
                    }
                    if icons::subtle_icon_button(
                        ui,
                        Icon::Edit,
                        11.5,
                        theme::p().text_muted,
                        "Rename conversation",
                    )
                    .clicked()
                    {
                        sidebar_ui.renaming_chat_id = Some(chat.id.clone());
                        sidebar_ui.renaming_chat_draft = chat.title.clone();
                    }

                    // Folder organizer menu (move chat in/out of Story Folders)
                    let folder_btn = icons::subtle_icon_button(
                        ui,
                        Icon::MyModels,
                        11.5,
                        if chat.story_folder_id.is_some() {
                            theme::p().accent_blue_pill_fg
                        } else {
                            theme::p().text_muted
                        },
                        "Move to Story Folder",
                    );
                    egui::Popup::menu(&folder_btn)
                        .width(210.0)
                        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                        .frame(
                            Frame::new()
                                .fill(theme::p().bg_panel)
                                .stroke(Stroke::new(1.0, theme::p().border_strong))
                                .corner_radius(6)
                                .inner_margin(8),
                        )
                        .show(|ui| {
                            ui.label(
                                RichText::new("Story Folder")
                                    .size(11.0)
                                    .color(theme::p().text_muted),
                            );
                            ui.separator();
                            if chat.story_folder_id.is_some()
                                && ui.button("Remove from folder").clicked()
                            {
                                action = ChatAction::MoveChatToFolder {
                                    chat_id: chat.id.clone(),
                                    folder_id: None,
                                };
                                ui.close();
                            }
                            if folders.is_empty() {
                                ui.label(
                                    RichText::new("No folders yet (click + Folder above)")
                                        .size(11.0)
                                        .color(theme::p().text_muted),
                                );
                            }
                            for f in folders {
                                let in_this =
                                    chat.story_folder_id.as_deref() == Some(f.id.as_str());
                                if ui.selectable_label(in_this, &f.name).clicked() {
                                    action = ChatAction::MoveChatToFolder {
                                        chat_id: chat.id.clone(),
                                        folder_id: Some(f.id.clone()),
                                    };
                                    ui.close();
                                }
                            }
                            ui.separator();
                            if ui.button("AI Auto-Name Chat").clicked() {
                                action = ChatAction::AutoNameChat(chat.id.clone());
                                ui.close();
                            }
                            if ui.button("Duplicate / Branch Chat").clicked() {
                                action = ChatAction::DuplicateChat(chat.id.clone());
                                ui.close();
                            }
                        });

                    // Info button: strictly read-only info popover (never duplicates/branches!)
                    let info_btn = icons::subtle_icon_button(
                        ui,
                        Icon::Info,
                        11.5,
                        theme::p().text_muted,
                        &info_lines.join("\n"),
                    );
                    egui::Popup::menu(&info_btn)
                        .width(250.0)
                        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                        .frame(
                            Frame::new()
                                .fill(theme::p().bg_panel)
                                .stroke(Stroke::new(1.0, theme::p().border_strong))
                                .corner_radius(6)
                                .inner_margin(8),
                        )
                        .show(|ui| {
                            ui.label(
                                RichText::new("Conversation Info")
                                    .size(11.5)
                                    .strong()
                                    .color(theme::p().heading_fg),
                            );
                            ui.separator();
                            for line in &info_lines {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(line)
                                            .size(11.5)
                                            .color(theme::p().text_secondary),
                                    )
                                    .wrap(),
                                );
                            }
                        });

                    ui.add_space(4.0);
                    let title_w = ui.available_width().max(24.0);
                    ui.allocate_ui_with_layout(
                        vec2(title_w, 20.0),
                        Layout::left_to_right(Align::Center),
                        |ui| {
                            ui.set_max_width(title_w);
                            ui.set_clip_rect(ui.max_rect().intersect(ui.clip_rect()));
                            let resp = ui.add(
                                egui::Label::new(
                                    RichText::new(&chat.title)
                                        .size(12.0)
                                        .color(if is_active {
                                            theme::p().text_primary
                                        } else {
                                            theme::p().text_secondary
                                        }),
                                )
                                .truncate()
                                .sense(egui::Sense::click()),
                            );
                            if resp.clicked() {
                                action = ChatAction::SelectChat(chat.id.clone());
                            }
                        },
                    );
                },
            );

            // Relationship & Summary status sub-tags (neutral pill styling)
            let is_legacy_branch = chat.branched_from.is_none()
                && chat.continuation_of.is_none()
                && chat.title.starts_with("Branched from ");
            let has_badges = chat.continuation_of.is_some()
                || chat.branched_from.is_some()
                || is_legacy_branch
                || summary_rec.is_some();
            if has_badges {
                ui.add_space(2.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
                    if let Some(pid) = &chat.continuation_of {
                        let ptitle = title_by_id
                            .get(pid)
                            .map(String::as_str)
                            .unwrap_or("original");
                        theme::pill_badge_bordered(
                            ui,
                            "Continued",
                            theme::p().tag_bg,
                            theme::p().tag_border,
                            theme::p().tag_fg,
                        );
                        ui.label(
                            RichText::new(format!("from {}", truncate_chars(ptitle, 18)))
                                .size(10.0)
                                .color(theme::p().text_muted),
                        );
                    }
                    if let Some(bid) = &chat.branched_from {
                        let btitle = title_by_id
                            .get(bid)
                            .map(String::as_str)
                            .unwrap_or("original");
                        theme::pill_badge_bordered(
                            ui,
                            "Branch",
                            theme::p().tag_bg,
                            theme::p().tag_border,
                            theme::p().tag_fg,
                        );
                        ui.label(
                            RichText::new(format!("of {}", truncate_chars(btitle, 18)))
                                .size(10.0)
                                .color(theme::p().text_muted),
                        );
                    } else if is_legacy_branch {
                        theme::pill_badge_bordered(
                            ui,
                            "Branch",
                            theme::p().tag_bg,
                            theme::p().tag_border,
                            theme::p().tag_fg,
                        );
                    }
                    if summary_rec.is_some() {
                        theme::pill_badge_bordered(
                            ui,
                            "Summary",
                            theme::p().tag_bg,
                            theme::p().tag_border,
                            theme::p().tag_fg,
                        );
                    }
                });
            }
        });

    action
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

#[allow(clippy::too_many_arguments)]
pub fn render_summary_modal(
    ctx: &egui::Context,
    state: &mut SummaryUiState,
    source_chat: Option<&ChatSession>,
    saved_record: Option<&ConversationSummaryRecord>,
    all_chats: &[ChatSession],
    server_ready: bool,
) -> SummaryModalAction {
    if !state.open {
        return SummaryModalAction::None;
    }

    let mut action = SummaryModalAction::None;
    let mut keep_open = state.open;

    let win_heading = match state.purpose {
        SummaryModalPurpose::SummarizeOnly => "AI Conversation Summary",
        SummaryModalPurpose::SummarizeAndContinue => "Summarize & Continue in New Chat",
    };

    egui::Window::new("Conversation Summary")
        .open(&mut keep_open)
        .collapsible(false)
        .resizable(true)
        .default_size([780.0, 620.0])
        .min_size([460.0, 380.0])
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .frame(
            Frame::new()
                .fill(theme::p().bg_panel)
                .stroke(Stroke::new(1.0, theme::p().border_strong))
                .corner_radius(8.0)
                .inner_margin(14.0),
        )
        .show(ctx, |ui| {
            let chat_title = source_chat
                .map(|c| c.title.as_str())
                .unwrap_or("Conversation");
            let msg_count = source_chat.map(|c| c.messages.len()).unwrap_or(0);

            // Header metadata & non-destructive guarantee
            ui.label(
                RichText::new(win_heading)
                    .size(14.5)
                    .strong()
                    .color(theme::p().text_primary),
            );
            ui.add_space(2.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!("{chat_title}  ({msg_count} messages)"))
                        .size(13.5)
                        .strong()
                        .color(theme::p().text_primary),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    theme::pill_badge_bordered(
                        ui,
                        "Original chat preserved read-only",
                        theme::p().accent_green_bg,
                        theme::p().accent_green,
                        theme::p().accent_green,
                    );
                });
            });

            ui.add_space(8.0);

            // Mode & Target Budget Toolbar
            Frame::new()
                .fill(theme::p().bg_input)
                .stroke(Stroke::new(1.0, theme::p().border))
                .corner_radius(5.0)
                .inner_margin(egui::Margin::symmetric(10, 7))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("Detail:")
                                .size(12.0)
                                .color(theme::p().text_secondary),
                        );
                        for mode in [SummaryMode::Concise, SummaryMode::Balanced, SummaryMode::Detailed] {
                            let active = state.mode == mode;
                            let btn = egui::Button::new(
                                RichText::new(mode.label())
                                    .size(11.5)
                                    .color(if active {
                                        theme::p().text_on_accent
                                    } else {
                                        theme::p().text_secondary
                                    }),
                            )
                            .fill(if active {
                                theme::p().accent_blue
                            } else {
                                theme::p().bg_panel
                            })
                            .stroke(Stroke::new(1.0, theme::p().border))
                            .corner_radius(4)
                            .min_size(vec2(72.0, 24.0));
                            if ui.add_enabled(!state.is_running, btn).clicked() {
                                state.mode = mode;
                                if !state.use_custom_target_tokens {
                                    state.target_tokens_input = mode.default_target_tokens();
                                }
                            }
                        }

                        ui.separator();
                        ui.add_enabled_ui(!state.is_running, |ui| {
                            ui.checkbox(&mut state.use_custom_target_tokens, "Target tokens:");
                            if state.use_custom_target_tokens {
                                ui.add(
                                    egui::DragValue::new(&mut state.target_tokens_input)
                                        .range(300..=8192)
                                        .speed(50),
                                );
                            } else {
                                ui.label(
                                    RichText::new(format!(
                                        "Auto (~{})",
                                        state.mode.default_target_tokens()
                                    ))
                                    .size(11.5)
                                    .color(theme::p().text_muted),
                                );
                            }
                        });

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let has_existing = saved_record.is_some() || !state.draft_content.trim().is_empty();
                            let gen_label = if state.is_running {
                                "Running..."
                            } else if has_existing {
                                "Regenerate Summary"
                            } else {
                                "Generate Summary"
                            };
                            let target = state
                                .use_custom_target_tokens
                                .then_some(state.target_tokens_input);
                            let can_generate = server_ready && !state.is_running && msg_count > 0;
                            let gen_btn = egui::Button::new(
                                RichText::new(gen_label).size(12.0).color(if can_generate {
                                    theme::p().text_on_accent
                                } else {
                                    theme::p().text_muted
                                }),
                            )
                            .fill(if can_generate {
                                theme::p().accent_purple
                            } else {
                                theme::p().bg_panel
                            })
                            .stroke(Stroke::new(1.0, theme::p().border_strong))
                            .corner_radius(4)
                            .min_size(vec2(142.0, 26.0));
                            let resp = ui.add_enabled(can_generate, gen_btn).on_disabled_hover_text(
                                if !server_ready {
                                    "Load a model first to generate an AI summary"
                                } else if msg_count == 0 {
                                    "Conversation has no messages to summarize"
                                } else {
                                    "Summarization already in progress"
                                },
                            );
                            if resp.clicked() {
                                if has_existing {
                                    state.confirm_regenerate = true;
                                } else {
                                    action = SummaryModalAction::StartGenerate {
                                        chat_id: state.source_chat_id.clone(),
                                        mode: state.mode,
                                        target_tokens: target,
                                        reuse_partial: Vec::new(),
                                        existing_summary_id: state.summary_id.clone(),
                                    };
                                }
                            }
                        });
                    });
                });

            // Regeneration protection confirmation
            if state.confirm_regenerate && !state.is_running {
                ui.add_space(6.0);
                Frame::new()
                    .fill(theme::p().accent_amber_bg)
                    .stroke(Stroke::new(1.0, theme::p().accent_amber))
                    .corner_radius(5.0)
                    .inner_margin(8.0)
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(
                                    "Regenerate summary? This runs a fresh hierarchical pass and creates a new summary version once completed (does not erase your saved copy while running).",
                                )
                                .size(11.5)
                                .color(theme::p().accent_amber),
                            );
                            let target = state
                                .use_custom_target_tokens
                                .then_some(state.target_tokens_input);
                            if ui.button("Confirm Regenerate").clicked() {
                                state.confirm_regenerate = false;
                                action = SummaryModalAction::StartGenerate {
                                    chat_id: state.source_chat_id.clone(),
                                    mode: state.mode,
                                    target_tokens: target,
                                    reuse_partial: Vec::new(),
                                    existing_summary_id: None, // Preserve prior summary version cleanly
                                };
                            }
                            if ui.button("Keep Current").clicked() {
                                state.confirm_regenerate = false;
                            }
                        });
                    });
            }

            // Progress bar during active background run
            if state.is_running {
                ui.add_space(6.0);
                Frame::new()
                    .fill(theme::p().accent_purple_bg)
                    .stroke(Stroke::new(1.0, theme::p().accent_purple_border))
                    .corner_radius(5.0)
                    .inner_margin(8.0)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(&state.progress_label)
                                    .size(12.0)
                                    .color(theme::p().accent_purple_fg),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.button("Cancel").clicked() {
                                    action = SummaryModalAction::CancelJob;
                                }
                                if !state.tokenizer_source.is_empty() {
                                    theme::pill_badge(
                                        ui,
                                        &state.tokenizer_source,
                                        theme::p().bg_input,
                                        theme::p().text_muted,
                                    );
                                }
                            });
                        });
                        ui.add_space(4.0);
                        ui.add(
                            egui::ProgressBar::new(state.progress_fraction.clamp(0.0, 1.0))
                                .show_percentage(),
                        );
                    });
            }

            // Error recovery panel
            if let Some(err) = state.error_message.clone() {
                ui.add_space(6.0);
                Frame::new()
                    .fill(theme::p().accent_red_bg)
                    .stroke(Stroke::new(1.0, theme::p().accent_red))
                    .corner_radius(5.0)
                    .inner_margin(8.0)
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(format!("Summarization interrupted: {err}"))
                                    .size(12.0)
                                    .color(theme::p().accent_red),
                            );
                            if server_ready && !state.is_running {
                                let target = state
                                    .use_custom_target_tokens
                                    .then_some(state.target_tokens_input);
                                let retry_lbl = if state.intermediate_chunks.is_empty() {
                                    "Retry"
                                } else {
                                    "Retry (Resume completed chunks)"
                                };
                                if ui.button(retry_lbl).clicked() {
                                    action = SummaryModalAction::StartGenerate {
                                        chat_id: state.source_chat_id.clone(),
                                        mode: state.mode,
                                        target_tokens: target,
                                        reuse_partial: state.intermediate_chunks.clone(),
                                        existing_summary_id: state.summary_id.clone(),
                                    };
                                }
                            }
                        });
                    });
            }

            if let Some(warn) = &state.warning_message {
                ui.add_space(4.0);
                Frame::new()
                    .fill(theme::p().accent_amber_bg)
                    .stroke(Stroke::new(1.0, theme::p().accent_amber))
                    .corner_radius(4.0)
                    .inner_margin(6.0)
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(format!("Validation notice: {warn}"))
                                .size(11.0)
                                .color(theme::p().accent_amber),
                        );
                    });
            }

            ui.add_space(6.0);

            // Token & Compression Metrics + Destination links
            let live_tokens = estimate_tokens_accurate(&state.draft_content);
            if state.original_tokens > 0 || live_tokens > 0 {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = vec2(8.0, 4.0);
                    if state.original_tokens > 0 {
                        theme::pill_badge(
                            ui,
                            &format!("Original: {} tok", state.original_tokens),
                            theme::p().bg_input,
                            theme::p().text_secondary,
                        );
                    }
                    theme::pill_badge(
                        ui,
                        &format!("Summary: {} tok", live_tokens),
                        theme::p().bg_input,
                        theme::p().text_secondary,
                    );
                    if state.original_tokens > 0 && live_tokens > 0 {
                        let ratio = state.original_tokens as f32 / live_tokens.max(1) as f32;
                        theme::pill_badge(
                            ui,
                            &format!("Compression: {:.1}x", ratio),
                            theme::p().accent_blue_pill_bg,
                            theme::p().accent_blue_pill_fg,
                        );
                    }
                    if !state.intermediate_chunks.is_empty() {
                        theme::pill_badge(
                            ui,
                            &format!(
                                "Chunks: {} (passes: {})",
                                state.intermediate_chunks.len(),
                                state.synthesis_passes.max(1)
                            ),
                            theme::p().bg_input,
                            theme::p().text_muted,
                        );
                    }
                    if !state.tokenizer_source.is_empty() {
                        theme::pill_badge(
                            ui,
                            &state.tokenizer_source,
                            theme::p().bg_input,
                            theme::p().text_muted,
                        );
                    }
                    if state.dirty {
                        theme::pill_badge_bordered(
                            ui,
                            "Unsaved edits",
                            theme::p().accent_amber_bg,
                            theme::p().accent_amber,
                            theme::p().accent_amber,
                        );
                    }
                });
            }

            if !state.destination_chat_ids.is_empty() {
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Linked continuation chats:")
                            .size(11.0)
                            .color(theme::p().text_muted),
                    );
                    for d_id in &state.destination_chat_ids {
                        let d_title = all_chats
                            .iter()
                            .find(|c| &c.id == d_id)
                            .map(|c| c.title.clone())
                            .unwrap_or_else(|| d_id.clone());
                        if ui.small_button(format!("Open '{d_title}'")).clicked() {
                            action = SummaryModalAction::OpenChat(d_id.clone());
                        }
                    }
                });
            }

            if !state.intermediate_chunks.is_empty() {
                ui.add_space(4.0);
                ui.checkbox(
                    &mut state.show_chunks,
                    format!(
                        "Inspect intermediate chunk notes ({} chronological chunks)",
                        state.intermediate_chunks.len()
                    ),
                );
                if state.show_chunks {
                    Frame::new()
                        .fill(theme::p().bg_input)
                        .stroke(Stroke::new(1.0, theme::p().border))
                        .corner_radius(5.0)
                        .inner_margin(8.0)
                        .show(ui, |ui| {
                            ScrollArea::vertical()
                                .id_salt("chunk_notes_inspector_scroll")
                                .max_height(130.0)
                                .show(ui, |ui| {
                                    for ch in &state.intermediate_chunks {
                                        ui.label(
                                            RichText::new(format!(
                                                "Chunk {} (Turns {}..={}, ~{} input tok)",
                                                ch.chunk_index + 1,
                                                ch.start_msg_idx + 1,
                                                ch.end_msg_idx + 1,
                                                ch.input_tokens
                                            ))
                                            .size(11.5)
                                            .strong()
                                            .color(theme::p().accent_blue_pill_fg),
                                        );
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(&ch.summary_text)
                                                    .size(11.0)
                                                    .color(theme::p().text_secondary),
                                            )
                                            .wrap(),
                                        );
                                        ui.add_space(6.0);
                                    }
                                });
                        });
                }
            }

            if !state.draft_content.trim().is_empty()
                && !state.draft_content.contains(CONTINUATION_HEADING)
            {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!(
                        "Tip: Keep the final section heading '{CONTINUATION_HEADING}' so continuation chats resume at the exact pause point."
                    ))
                    .size(11.0)
                    .color(theme::p().accent_amber),
                );
            }

            ui.add_space(6.0);

            // Main Editable Summary Editor (fills middle space cleanly)
            let editor_h = (ui.available_height() - 48.0).clamp(160.0, 360.0);
            Frame::new()
                .fill(theme::p().bg_input)
                .stroke(Stroke::new(1.0, theme::p().border))
                .corner_radius(5.0)
                .inner_margin(8.0)
                .show(ui, |ui| {
                    ScrollArea::vertical()
                        .id_salt("summary_draft_editor_scroll")
                        .min_scrolled_height(editor_h)
                        .max_height(editor_h)
                        .show(ui, |ui| {
                            let hint = if state.is_running {
                                "Summarizing full chronological history in the background..."
                            } else if !server_ready && state.draft_content.is_empty() {
                                "Load a GGUF model and click 'Generate Summary', or paste/write a manual continuity summary here."
                            } else {
                                "Click 'Generate Summary' to run hierarchical full-conversation summarization, or edit this summary directly before saving or continuing."
                            };
                            let resp = ui.add(
                                TextEdit::multiline(&mut state.draft_content)
                                    .hint_text(hint)
                                    .desired_width(f32::INFINITY)
                                    .desired_rows(16),
                            );
                            if resp.changed() {
                                state.dirty = true;
                                state.summary_tokens = estimate_tokens_accurate(&state.draft_content);
                            }
                        });
                });

            ui.add_space(8.0);

            // Bottom Footer CTA Row
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        !state.draft_content.trim().is_empty(),
                        egui::Button::new("Copy Summary"),
                    )
                    .clicked()
                {
                    ctx.copy_text(state.draft_content.clone());
                }

                let target = state
                    .use_custom_target_tokens
                    .then_some(state.target_tokens_input);
                let can_save_or_continue = !state.draft_content.trim().is_empty() && !state.is_running;

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let cont_btn = egui::Button::new((
                        icons::svg_image(
                            Icon::Continue,
                            14.0,
                            if can_save_or_continue {
                                theme::p().text_on_accent
                            } else {
                                theme::p().text_muted
                            },
                        ),
                        RichText::new("Continue in New Chat")
                            .size(12.5)
                            .strong()
                            .color(if can_save_or_continue {
                                theme::p().text_on_accent
                            } else {
                                theme::p().text_muted
                            }),
                    ))
                    .fill(if can_save_or_continue {
                        theme::p().accent_blue
                    } else {
                        theme::p().bg_input
                    })
                    .stroke(Stroke::new(1.0, theme::p().accent_blue_border))
                    .corner_radius(5)
                    .min_size(vec2(175.0, 32.0));
                    if ui
                        .add_enabled(can_save_or_continue, cont_btn)
                        .on_hover_text("Create a fresh continuation chat using this summary as background context (never modifies the original chat)")
                        .clicked()
                    {
                        action = SummaryModalAction::ContinueInNewChat {
                            source_chat_id: state.source_chat_id.clone(),
                            summary_id: state.summary_id.clone(),
                            content: state.draft_content.clone(),
                            mode: state.mode,
                            target_tokens: target,
                        };
                    }

                    let save_btn = egui::Button::new((
                        icons::svg_image(Icon::Check, 13.0, theme::p().text_primary),
                        RichText::new("Save Summary")
                            .size(12.0)
                            .color(theme::p().text_primary),
                    ))
                    .fill(theme::p().bg_input)
                    .stroke(Stroke::new(1.0, theme::p().border_strong))
                    .corner_radius(5)
                    .min_size(vec2(124.0, 32.0));
                    if ui
                        .add_enabled(can_save_or_continue, save_btn)
                        .on_hover_text("Save this edited summary alongside the original chat without changing its messages")
                        .clicked()
                    {
                        action = SummaryModalAction::SaveDraft {
                            chat_id: state.source_chat_id.clone(),
                            summary_id: state.summary_id.clone(),
                            content: state.draft_content.clone(),
                            mode: state.mode,
                            target_tokens: target,
                        };
                    }
                });
            });
        });

    if !keep_open && !matches!(action, SummaryModalAction::Close) {
        state.open = false;
        return SummaryModalAction::Close;
    }

    action
}
