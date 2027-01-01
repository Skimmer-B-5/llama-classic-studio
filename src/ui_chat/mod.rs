mod settings_panel;
pub use settings_panel::*;
use crate::icons::{self, Icon};
use crate::markdown::render_message_body_styled;
use crate::server::{estimate_tokens, extract_think_blocks, ServerStatus};
use crate::theme;
use crate::types::*;
use base64::Engine;
use egui::{vec2, Align, Color32, Frame, Layout, RichText, ScrollArea, Slider, Stroke, TextEdit, Ui};
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub struct ChatUiState {
    pub input_text: String,
    pub input_role: Role,
    pub pending_attachments: Vec<ChatAttachment>,
    pub editing_msg: Option<(u64, String)>,
    pub just_focused_edit_id: Option<u64>,
    pub collapsed_thinks: HashSet<(String, u64)>,
    pub show_settings_panel: bool,
    pub open_params: bool,
    pub open_gpu_settings: bool,
    pub open_prompt_format: bool,
    pub open_export_settings: bool,
    pub open_tools: bool,
    pub open_model_inspector: bool,
    pub open_overflow_policy: bool,
    pub open_localization: bool,
    pub open_notes: bool,
    pub new_preset_name: String,
    pub scroll_to_bottom: bool,
    pub middle_scroll_delta_y: f32,
    pub rewrite_target_msg_id: Option<u64>,
    pub rewrite_instruction: String,
    pub rewrite_preset: Option<CustomRewritePreset>,
    pub adding_rewrite_preset: bool,
    pub new_rw_label: String,
    pub new_rw_instruction: String,
    pub copied_flash: Option<(u64, std::time::Instant)>,
    pub msg_height_cache_key: (String, u32, u32, u32, u8),
    pub msg_heights: HashMap<(u64, usize), f32>,
    pub scroll_to_msg_id: Option<u64>,
    pub highlight_msg_id: Option<u64>,
    pub last_tokenized_input: String,
    pub accurate_input_tokens: Option<usize>,
    pub input_tokenize_dirty_at: Option<std::time::Instant>,
    pub composer_cached_key: (u64, u32, u32),
    pub composer_cached_h: f32,
    pub input_tokenize_in_flight: bool,
    pub kv_cache_used_tokens: Option<usize>,
    pub kv_cache_total_tokens: Option<usize>,
    pub last_kv_poll_at: Option<std::time::Instant>,
    pub visited_chat_scroll_ids: HashSet<String>,
    pub minimal_tinker_open: bool,
    pub minimal_sidebar_open: bool,
}

impl Default for ChatUiState {
    fn default() -> Self {
        Self {
            input_text: String::new(),
            input_role: Role::User,
            pending_attachments: Vec::new(),
            editing_msg: None,
            just_focused_edit_id: None,
            collapsed_thinks: HashSet::new(),
            show_settings_panel: true,
            // Collapse parameter groups on startup to keep clean System Prompt + Tools height.
            open_params: false,
            open_gpu_settings: false,
            open_prompt_format: false,
            open_export_settings: false,
            open_tools: true,
            open_model_inspector: false,
            open_overflow_policy: false,
            open_localization: false,
            open_notes: false,
            new_preset_name: String::new(),
            scroll_to_bottom: false,
            middle_scroll_delta_y: 0.0,
            rewrite_target_msg_id: None,
            rewrite_instruction: String::new(),
            rewrite_preset: None,
            adding_rewrite_preset: false,
            new_rw_label: String::new(),
            new_rw_instruction: String::new(),
            copied_flash: None,
            msg_height_cache_key: (String::new(), 0, 0, 0, 0),
            msg_heights: HashMap::new(),
            scroll_to_msg_id: None,
            highlight_msg_id: None,
            last_tokenized_input: String::new(),
            accurate_input_tokens: None,
            input_tokenize_dirty_at: None,
            composer_cached_key: (0, 0, 0),
            composer_cached_h: 0.0,
            input_tokenize_in_flight: false,
            kv_cache_used_tokens: None,
            kv_cache_total_tokens: None,
            last_kv_poll_at: None,
            visited_chat_scroll_ids: HashSet::new(),
            minimal_tinker_open: false,
            minimal_sidebar_open: true,
        }
    }
}

#[derive(Debug, Clone)]
pub enum ChatAction {
    None,
    NewChat,
    SelectChat(String),
    DuplicateChat(String),
    DeleteChat(String),
    BranchFromMessage(u64),
    SendOrAppend,
    StopGeneration,
    ContinueLast,
    RegenerateFrom(u64),
    RegenerateFromLatestUser,
    RewriteMessageFromPrompt {
        msg_id: u64,
        instruction: String,
        preset: Option<CustomRewritePreset>,
    },
    AddQuickRewritePreset(CustomRewritePreset),
    RemoveQuickRewritePreset(String),
    ToggleClaudeEasterEgg,
    OpenOverlordEasterEgg,
    DeleteMessage(u64),
    ReloadModelByPath(String),
    ReloadWithCurrentModel,
    ApplyFourGbFastProfile,
    SetResponseDepth {
        level: ResponseDepthLevel,
        persist: bool,
    },
    ClearHkvDiskCache,
    SwitchUiLayout(UiLayoutMode),
    SavePreset(String),
    OverridePreset,
    DiscardPresetChanges,
    ResetDefaults,
    CopyChatAsJson,
    CopyChatAsSimpleText,
    CopyChatAsFormattedPrompt,
    CopyChatAsApiPayload,
    ExportChatScreenshot,
    ExportChatMarkdown,
    ExportChatJson,
    ExportPresetJson,
    OpenModelInspectorModal,
    SaveChatsDirty,
    OpenSummarizeModal,
    OpenSummarizeAndContinueModal,
    JumpToChat(String),
    RenameChat {
        chat_id: String,
        title: String,
    },
    ToggleStoryFolder(String),
    RenameStoryFolder {
        folder_id: String,
        name: String,
    },
    CreateStoryFolder(String),
    MoveChatToFolder {
        chat_id: String,
        folder_id: Option<String>,
    },
    DeleteStoryFolder(String),
    AutoNameChat(String),
}

pub fn attach_image_from_path(path: &Path) -> Option<ChatAttachment> {
    let bytes = std::fs::read(path).ok()?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("png")
        .to_ascii_lowercase();
    let mime = match ext.as_str() {
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        _ => "image/png",
    };
    let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("image.png")
        .to_string();
    Some(ChatAttachment {
        path: path.to_string_lossy().to_string(),
        file_name,
        mime: mime.to_string(),
        data_url: format!("data:{mime};base64,{b64}"),
    })
}

pub fn is_plain_enter(i: &egui::InputState) -> bool {
    i.key_pressed(egui::Key::Enter)
        && !i.modifiers.shift
        && !i.modifiers.ctrl
        && !i.modifiers.alt
}

pub fn begin_double_tap_edit(
    state: &mut ChatUiState,
    msg_id: u64,
    content: &str,
    double_clicked: bool,
) -> bool {
    if double_clicked {
        state.editing_msg = Some((msg_id, content.to_string()));
        state.just_focused_edit_id = Some(msg_id);
        true
    } else {
        false
    }
}

#[cfg(test)]
pub fn apply_edit_key_action(
    state: &mut ChatUiState,
    msg_id: u64,
    dst_content: &mut String,
    enter_pressed: bool,
    escape_pressed: bool,
) -> ChatAction {
    if escape_pressed {
        state.editing_msg = None;
        return ChatAction::None;
    }
    if enter_pressed
        && let Some((edit_id, buf)) = &state.editing_msg
        && *edit_id == msg_id
    {
        *dst_content = buf.clone();
        state.editing_msg = None;
        return ChatAction::SaveChatsDirty;
    }
    ChatAction::None
}

fn friendly_model_label(path: &str) -> String {
    Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(path)
        .to_string()
}

pub fn compact_model_badge_name(raw: &str) -> String {
    let tail = raw.rsplit(['/', '\\']).next().unwrap_or(raw).trim();
    let stem = tail
        .strip_suffix(".gguf")
        .or_else(|| tail.strip_suffix(".GGUF"))
        .unwrap_or(tail);
    let lower = stem.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut cut_at = stem.len();
    let mut i = 1usize;
    while i + 1 < bytes.len() {
        let rest = &lower[i + 1..];
        let is_dash_or_us = bytes[i] == b'-' || bytes[i] == b'_';
        let is_dot_quant = bytes[i] == b'.'
            && (rest.starts_with("q2_")
                || rest.starts_with("q3_")
                || rest.starts_with("q4_")
                || rest.starts_with("q5_")
                || rest.starts_with("q6_")
                || rest.starts_with("q8_")
                || rest.starts_with("iq")
                || rest.starts_with("i1")
                || rest.starts_with("fp16")
                || rest.starts_with("bf16"));
        if is_dash_or_us || is_dot_quant {
            let rbytes = rest.as_bytes();
            let mut j = 0usize;
            while j < rbytes.len() && (rbytes[j].is_ascii_digit() || rbytes[j] == b'.') {
                j += 1;
            }
            if is_dash_or_us
                && j > 0
                && j < rbytes.len()
                && (rbytes[j] == b'b' || rbytes[j] == b'm')
                && (j + 1 == rbytes.len() || !rbytes[j + 1].is_ascii_alphanumeric())
            {
                cut_at = cut_at.min(i);
                break;
            }
            if rest.starts_with("gguf")
                || rest.starts_with("instruct")
                || rest.starts_with("chat")
                || rest.starts_with("i1-")
                || rest.starts_with("i1.")
                || rest == "i1"
                || rest.starts_with("q2_")
                || rest.starts_with("q3_")
                || rest.starts_with("q4_")
                || rest.starts_with("q5_")
                || rest.starts_with("q6_")
                || rest.starts_with("q8_")
                || rest.starts_with("iq")
                || rest.starts_with("fp16")
                || rest.starts_with("bf16")
            {
                cut_at = cut_at.min(i);
                break;
            }
        }
        i += 1;
    }
    let clean = stem[..cut_at].trim_end_matches(['-', '_', '.']);
    let result = if clean.is_empty() { stem } else { clean };
    if result.chars().count() > 24 {
        let mut s: String = result.chars().take(23).collect();
        s.push('…');
        s
    } else {
        result.to_string()
    }
}

#[allow(clippy::too_many_arguments)]
pub fn render_chat_center(
    ui: &mut Ui,
    chat: &mut ChatSession,
    loaded_model: Option<&LocalModelInfo>,
    all_models: &[LocalModelInfo],
    server_status: ServerStatus,
    is_streaming: bool,
    render_mode: &mut OutputRenderMode,
    state: &mut ChatUiState,
    story_strip: &crate::ui_summary::StoryStripContext,
    show_inline_context: &mut bool,
    quick_rewrites: &[CustomRewritePreset],
) -> ChatAction {
    let mut action = ChatAction::None;

    let reload_target_path = if loaded_model.is_none() {
        if !chat.last_model_path.is_empty() && Path::new(&chat.last_model_path).exists() {
            Some(chat.last_model_path.clone())
        } else {
            None
        }
    } else {
        None
    };

    // Drag-and-drop VL images
    let dropped_imgs: Vec<std::path::PathBuf> = ui.ctx().input(|i| {
        i.raw
            .dropped_files
            .iter()
            .map(|f| f.path().to_path_buf())
            .filter(|p| {
                matches!(
                    p.extension()
                        .and_then(|e| e.to_str())
                        .map(|s| s.to_ascii_lowercase())
                        .as_deref(),
                    Some("png" | "jpg" | "jpeg" | "webp" | "gif")
                )
            })
            .collect()
    });
    for p in dropped_imgs {
        if let Some(att) = attach_image_from_path(&p) {
            state.pending_attachments.push(att);
        }
    }

    // 1. Anchored Top Workspace Toolbar (~44 px)
    let toolbar_act = render_chat_toolbar(
        ui,
        chat,
        loaded_model,
        all_models,
        reload_target_path.as_deref(),
        render_mode,
    );
    if !matches!(toolbar_act, ChatAction::None) {
        action = toolbar_act;
    }

    // 1b. Anchored Story & Summarization Strip
    let mut ctx_dirty = false;
    let strip_act = crate::ui_summary::render_chat_story_strip(
        ui,
        chat,
        story_strip,
        show_inline_context,
        &mut ctx_dirty,
    );
    if !matches!(strip_act, ChatAction::None) {
        action = strip_act;
    } else if ctx_dirty {
        action = ChatAction::SaveChatsDirty;
    }

    // 2. Anchored Bottom Composer & Metrics Footer (guarantees visibility at any window height)
    let footer_act = render_chat_footer(
        ui,
        chat,
        all_models,
        reload_target_path.as_deref(),
        server_status,
        is_streaming,
        state,
    );
    if !matches!(footer_act, ChatAction::None) {
        action = footer_act;
    }

    // 3. Remaining Central Workspace: Vertically Scrollable Conversation Area
    let scroll_act = render_chat_messages(
        ui,
        chat,
        is_streaming,
        *render_mode,
        state,
        quick_rewrites,
    );
    if !matches!(scroll_act, ChatAction::None) {
        action = scroll_act;
    }

    action
}

fn approx_pill_width(label: &str) -> f32 {
    label.len() as f32 * 6.8 + 18.0
}

fn render_chat_toolbar(
    ui: &mut Ui,
    chat: &mut ChatSession,
    loaded_model: Option<&LocalModelInfo>,
    all_models: &[LocalModelInfo],
    reload_target_path: Option<&str>,
    render_mode: &mut OutputRenderMode,
) -> ChatAction {
    let mut action = ChatAction::None;

    egui::Panel::top("chat_center_toolbar")
        .show_separator_line(false)
        .frame(
            Frame::new()
                .fill(if theme::active_theme() == AppTheme::OrchordMidnightBlue {
                    theme::p().header_glass_bg
                } else {
                    theme::p().bg_main
                })
                .inner_margin(egui::Margin::symmetric(12, 8)),
        )
        .show(ui, |ui| {
            ui.set_min_height(28.0);
            let bar_w = ui.available_width();
            let compact = bar_w < 460.0;
            let show_brand_mark = (theme::is_claude_theme() || theme::is_orchord_theme()) && !compact;
            let left_w = 76.0;
            let seg_widths = if compact {
                [50.0, 56.0, 58.0]
            } else {
                [62.0, 68.0, 70.0]
            };
            let right_w =
                seg_widths.iter().sum::<f32>() + 4.0 + if show_brand_mark { 26.0 } else { 0.0 };
            let center_w = (bar_w - left_w - right_w - 16.0).max(0.0);

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;

                ui.allocate_ui_with_layout(
                    vec2(left_w, 28.0),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        let export_btn = egui::Button::image_and_text(
                            icons::svg_image(Icon::Upload, 13.0, theme::p().accent_purple_fg),
                            RichText::new("Export").size(12.0).color(theme::p().text_primary),
                        )
                        .fill(theme::p().accent_purple_bg)
                        .stroke(Stroke::new(1.0, theme::p().accent_purple_border))
                        .corner_radius(5)
                        .min_size(vec2(72.0, 26.0));
                        let export_resp = ui.add(export_btn);
                        egui::Popup::menu(&export_resp)
                            .width(248.0)
                            .gap(4.0)
                            .frame(
                                Frame::new()
                                    .fill(theme::p().bg_panel)
                                    .stroke(Stroke::new(1.0, theme::p().border_strong))
                                    .corner_radius(6)
                                    .inner_margin(6),
                            )
                            .show(|ui| {
                                ui.add_space(2.0);
                                ui.horizontal(|ui| {
                                    ui.add_space(6.0);
                                    ui.label(
                                        RichText::new("Export Chat to Clipboard (Choose Option)")
                                            .size(11.5)
                                            .color(theme::p().text_muted),
                                    );
                                });
                                ui.add_space(3.0);
                                ui.separator();

                                let menu_item =
                                    |ui: &mut Ui, label: &str, size: f32, color: Color32| {
                                        ui.button(RichText::new(label).size(size).color(color))
                                            .clicked()
                                    };
                                let item_groups: &[&[(&str, ChatAction, f32, Color32)]] = &[
                                    &[
                                        (
                                            "Copy as JSON",
                                            ChatAction::CopyChatAsJson,
                                            12.5,
                                            theme::p().text_primary,
                                        ),
                                        (
                                            "Copy as Simple Text",
                                            ChatAction::CopyChatAsSimpleText,
                                            12.5,
                                            theme::p().text_primary,
                                        ),
                                        (
                                            "Copy as Formatted Prompt",
                                            ChatAction::CopyChatAsFormattedPrompt,
                                            12.5,
                                            theme::p().text_primary,
                                        ),
                                    ],
                                    &[(
                                        "Copy as API Payload",
                                        ChatAction::CopyChatAsApiPayload,
                                        12.5,
                                        theme::p().text_primary,
                                    )],
                                    &[(
                                        "Export as Screenshot",
                                        ChatAction::ExportChatScreenshot,
                                        12.5,
                                        theme::p().text_primary,
                                    )],
                                    &[
                                        (
                                            "Save as Markdown (.md)",
                                            ChatAction::ExportChatMarkdown,
                                            12.0,
                                            theme::p().text_secondary,
                                        ),
                                        (
                                            "Save as JSON (.json)",
                                            ChatAction::ExportChatJson,
                                            12.0,
                                            theme::p().text_secondary,
                                        ),
                                    ],
                                ];
                                for (gi, group) in item_groups.iter().enumerate() {
                                    if gi > 0 {
                                        ui.add_space(2.0);
                                        ui.separator();
                                        ui.add_space(2.0);
                                    }
                                    for (label, act_val, size, color) in *group {
                                        if menu_item(ui, label, *size, *color) {
                                            action = act_val.clone();
                                            ui.close();
                                        }
                                    }
                                }
                            });
                    },
                );

                if center_w >= 64.0 {
                    ui.allocate_ui_with_layout(
                        vec2(center_w, 28.0),
                        Layout::left_to_right(Align::Center),
                        |ui| {
                            ui.set_max_width(center_w);
                            if let Some(m) = loaded_model {
                                let has_vl = m.is_vision || !chat.load_params.mmproj_path.is_empty();
                                let show_quant = center_w >= 115.0;
                                let show_vl = has_vl && center_w >= 150.0;
                                let show_gguf = center_w >= 175.0;
                                let mut badges_w = approx_pill_width(&m.arch);
                                if show_quant {
                                    badges_w += 6.0 + approx_pill_width(&m.quant);
                                }
                                if show_vl {
                                    badges_w += 6.0 + approx_pill_width("VL");
                                }
                                if show_gguf {
                                    badges_w += 6.0 + approx_pill_width("GGUF");
                                }
                                let side = ((center_w - badges_w) * 0.5).max(0.0);
                                if side > 0.0 {
                                    ui.add_space(side);
                                }
                                theme::pill_badge_bordered(
                                    ui,
                                    &m.arch,
                                    theme::p().tag_bg,
                                    theme::p().tag_border,
                                    theme::p().tag_fg,
                                );
                                if show_quant {
                                    theme::pill_badge_bordered(
                                        ui,
                                        &m.quant,
                                        theme::p().tag_bg,
                                        theme::p().tag_border,
                                        theme::p().tag_fg,
                                    );
                                }
                                if show_vl {
                                    theme::pill_badge_bordered(
                                        ui,
                                        "VL",
                                        theme::p().tag_bg,
                                        theme::p().tag_border,
                                        theme::p().tag_fg,
                                    );
                                }
                                if show_gguf {
                                    theme::pill_badge_bordered(
                                        ui,
                                        "GGUF",
                                        theme::p().tag_bg,
                                        theme::p().tag_border,
                                        theme::p().tag_fg,
                                    );
                                }
                            } else if let Some(last_p) = reload_target_path {
                                let full_name = all_models
                                    .iter()
                                    .find(|m| m.path == last_p)
                                    .map(|m| m.display_name.clone())
                                    .unwrap_or_else(|| friendly_model_label(last_p));
                                let short_name = compact_model_badge_name(&full_name);
                                let show_prefix = center_w >= 240.0;
                                let prefix = if show_prefix { "This chat last used " } else { "" };
                                let est_w =
                                    ((prefix.len() + short_name.len()) as f32 * 6.8).min(center_w);
                                let side = ((center_w - est_w) * 0.5).max(0.0);
                                if side > 0.0 {
                                    ui.add_space(side);
                                }
                                if show_prefix {
                                    ui.label(
                                        RichText::new("This chat last used")
                                            .size(12.0)
                                            .color(theme::p().text_muted),
                                    );
                                }
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&short_name)
                                            .size(12.0)
                                            .color(theme::p().text_primary),
                                    )
                                    .truncate(),
                                )
                                .on_hover_text(full_name);
                            }
                        },
                    );
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if !compact {
                        if theme::is_claude_theme() {
                            ui.add(icons::claude_fluffy_logo(18.0));
                            ui.add_space(6.0);
                        } else if theme::is_orchord_theme() {
                            ui.add(icons::orchord_logo(18.0));
                            ui.add_space(6.0);
                        }
                    }
                    Frame::new()
                        .fill(theme::p().bg_input)
                        .stroke(Stroke::new(1.0, theme::p().border))
                        .corner_radius(4.0)
                        .inner_margin(egui::Margin::ZERO)
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            let modes = [
                                (
                                    OutputRenderMode::Monospace,
                                    "monospace",
                                    seg_widths[2],
                                    egui::CornerRadius {
                                        nw: 0,
                                        sw: 0,
                                        ne: 3,
                                        se: 3,
                                    },
                                ),
                                (
                                    OutputRenderMode::Markdown,
                                    "markdown",
                                    seg_widths[1],
                                    egui::CornerRadius::ZERO,
                                ),
                                (
                                    OutputRenderMode::Plaintext,
                                    "plaintext",
                                    seg_widths[0],
                                    egui::CornerRadius {
                                        nw: 3,
                                        sw: 3,
                                        ne: 0,
                                        se: 0,
                                    },
                                ),
                            ];
                            let font_sz = if compact { 10.5 } else { 11.5 };
                            for (mode, label, btn_w, corner) in modes {
                                let active = *render_mode == mode;
                                let btn = egui::Button::new(
                                    RichText::new(label).size(font_sz).color(if active {
                                        theme::p().text_on_accent
                                    } else {
                                        theme::p().text_secondary
                                    }),
                                )
                                .fill(if active {
                                    theme::p().accent_blue
                                } else {
                                    Color32::TRANSPARENT
                                })
                                .stroke(Stroke::NONE)
                                .corner_radius(corner)
                                .min_size(vec2(btn_w, 24.0));
                                if ui.add(btn).clicked() {
                                    *render_mode = mode;
                                }
                            }
                        });
                });
            });
        });

    let line_y = ui.cursor().top();
    ui.painter().hline(
        ui.available_rect_before_wrap().x_range(),
        line_y,
        Stroke::new(1.0, theme::p().border_subtle),
    );

    action
}

fn render_chat_messages(
    ui: &mut Ui,
    chat: &mut ChatSession,
    is_streaming: bool,
    render_mode: OutputRenderMode,
    state: &mut ChatUiState,
    quick_rewrites: &[CustomRewritePreset],
) -> ChatAction {
    let mut action = ChatAction::None;
    let scroll_avail_w = ui.available_width().max(120.0);

    ScrollArea::vertical()
        .id_salt(("chat_messages_scroll", chat.id.as_str()))
        .auto_shrink([false, false])
        .stick_to_bottom(true)
        .show_viewport(ui, |ui, viewport| {
            if state.middle_scroll_delta_y.abs() > 0.001 {
                ui.scroll_with_delta_animation(
                    vec2(0.0, state.middle_scroll_delta_y),
                    egui::style::ScrollAnimation::none(),
                );
                state.middle_scroll_delta_y = 0.0;
            }
            ui.set_width(scroll_avail_w);
            ui.set_max_width(scroll_avail_w);
            let content_origin_y = ui.cursor().top();

            if chat.messages.is_empty() {
                if chat.continuation_of.is_some() || !chat.continuation_context.trim().is_empty() {
                    let avail_w = scroll_avail_w;
                    let col_w = (avail_w - 48.0).clamp(avail_w.min(120.0), 680.0);
                    let pad = ((avail_w - col_w) * 0.5).max(0.0);
                    let inner_w = (col_w - 28.0).max(80.0);
                    ui.add_space(28.0);
                    ui.horizontal(|ui| {
                        ui.add_space(pad);
                        Frame::new()
                            .fill(theme::p().bg_panel)
                            .stroke(Stroke::new(1.0, theme::p().accent_blue_border))
                            .corner_radius(8.0)
                            .inner_margin(14.0)
                            .show(ui, |ui| {
                                ui.allocate_ui_with_layout(
                                    vec2(inner_w, 0.0),
                                    Layout::top_down(Align::LEFT),
                                    |ui| {
                                        ui.set_max_width(inner_w);
                                        ui.label(
                                            RichText::new("Continuation Chat Ready")
                                                .size(14.5)
                                                .strong()
                                                .color(theme::p().accent_blue_pill_fg),
                                        );
                                        ui.add_space(6.0);
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(
                                                    "Established canon, character states, writing style, and the CURRENT SCENE — CONTINUATION POINT are loaded cleanly into background system context.\n\nSend your next turn below whenever you're ready to resume the story. Your original conversation remains intact.",
                                                )
                                                .size(12.5)
                                                .color(theme::p().text_secondary),
                                            )
                                            .wrap(),
                                        );
                                    },
                                );
                            });
                    });
                } else {
                    render_empty_chat_hints(ui);
                }
                return;
            }

            let rtl = chat.rtl;
            let chat_id = chat.id.clone();
            let total_msgs = chat.messages.len();
            let avail_w = scroll_avail_w;
            let margin_x = if avail_w > 540.0 { 24.0 } else { 10.0 };
            let prose_sz = theme::chat_prose_size();
            let ch_w = ui
                .fonts_mut(|f| f.glyph_width(&theme::prose_font(prose_sz, true), '0'))
                .max(prose_sz * 0.50);
            let target_measure_w = 64.0 * ch_w;
            let max_col_w = if theme::is_classic_theme() {
                820.0
            } else {
                // ~64ch reading measure inside bubble margin (36px) + badge/actions chrome (180px)
                (target_measure_w + 36.0 + 180.0).clamp(620.0, 920.0)
            };
            let col_w = (avail_w - margin_x * 2.0).clamp(avail_w.min(100.0), max_col_w);
            let side_pad = ((avail_w - col_w) * 0.5).max(0.0);

            if theme::is_claude_theme() || theme::is_orchord_theme() {
                ui.add_space(10.0);
                render_brand_lockup(ui, avail_w, 17.0, 15.5);
                ui.add_space(8.0);
            } else {
                ui.add_space(12.0);
            }

            let rm_key = match render_mode {
                OutputRenderMode::Plaintext => 0u8,
                OutputRenderMode::Markdown => 1u8,
                OutputRenderMode::Monospace => 2u8,
            };
            let cache_key = (
                chat_id.clone(),
                (col_w * 10.0).round() as u32,
                (prose_sz * 10.0).round() as u32,
                (theme::chat_line_height() * 100.0).round() as u32,
                rm_key,
            );
            if state.msg_height_cache_key != cache_key {
                state.msg_height_cache_key = cache_key;
                state.msg_heights.clear();
            }

            for idx in 0..total_msgs {
                let msg_id = chat.messages[idx].id;
                let sel_ver = chat.messages[idx].selected_version;
                let is_editing_this = state.editing_msg.as_ref().is_some_and(|(id, _)| *id == msg_id);
                let h_key = (msg_id, sel_ver);
                let cached_h = state.msg_heights.get(&h_key).copied();
                let est_h = cached_h.unwrap_or_else(|| {
                    let chars = chat.messages[idx]
                        .current()
                        .map(|v| v.content.len() + v.reasoning.as_ref().map_or(0, String::len))
                        .unwrap_or(0);
                    ((chars as f32 / 64.0).ceil().max(1.0) * (prose_sz * 1.65) + 56.0)
                        .clamp(60.0, 4000.0)
                });

                let rel_y = ui.cursor().top() - content_origin_y;
                let jump_to_this = state.scroll_to_msg_id == Some(msg_id);
                let in_viewport = rel_y + est_h >= viewport.min.y - 320.0
                    && rel_y <= viewport.max.y + 320.0;
                // Always keep the active generating / latest message rendered so its height
                // never collapses or snaps back to the start of the message while streaming.
                let force_render = is_editing_this
                    || jump_to_this
                    || idx + 1 == total_msgs
                    || (is_streaming && idx + 2 >= total_msgs)
                    || state.rewrite_target_msg_id == Some(msg_id)
                    || (state.scroll_to_bottom && idx + 12 >= total_msgs);

                if in_viewport || force_render {
                    let start_y = ui.cursor().top();
                    let msg_act = render_chat_message_item(
                        ui,
                        &mut chat.messages[idx],
                        &chat_id,
                        idx,
                        total_msgs,
                        col_w,
                        side_pad,
                        is_streaming,
                        render_mode,
                        rtl,
                        state,
                        quick_rewrites,
                    );
                    let measured_h = (ui.cursor().top() - start_y).max(20.0);
                    state.msg_heights.insert(h_key, measured_h);
                    if state.highlight_msg_id == Some(msg_id) {
                        let hl_rect = egui::Rect::from_min_size(
                            egui::pos2(ui.min_rect().left() + side_pad, start_y),
                            vec2(col_w, measured_h),
                        );
                        ui.painter().rect_stroke(
                            hl_rect,
                            8.0,
                            Stroke::new(1.5, theme::p().accent_blue),
                            egui::StrokeKind::Inside,
                        );
                    }
                    if jump_to_this {
                        let target_rect = egui::Rect::from_min_size(
                            egui::pos2(ui.min_rect().left() + side_pad, start_y),
                            vec2(col_w, measured_h),
                        );
                        ui.scroll_to_rect(target_rect, Some(Align::Center));
                        state.scroll_to_msg_id = None;
                    }
                    if !matches!(msg_act, ChatAction::None) {
                        action = msg_act;
                    }
                } else {
                    ui.allocate_space(vec2(col_w, est_h));
                }

                if idx + 1 < total_msgs {
                    ui.add_space(8.0);
                } else {
                    ui.add_space(14.0);
                }
            }

            if state.scroll_to_bottom {
                ui.scroll_to_cursor(Some(Align::BOTTOM));
                state.scroll_to_bottom = false;
            }
        });

    action
}

fn render_role_badge_box(ui: &mut Ui, role_label: &str, role_color: Color32, size: [f32; 2]) {
    let exact = vec2(size[0], size[1]);
    ui.scope(|ui| {
        ui.set_max_size(exact);
        let (rect, _) = ui.allocate_exact_size(exact, egui::Sense::hover());
        if role_label == "AI" && theme::is_claude_theme() {
            ui.painter().rect(
                rect,
                6.0,
                theme::p().accent_purple_bg,
                Stroke::new(1.0, theme::p().accent_purple_border),
                egui::StrokeKind::Inside,
            );
            let icon_px = (size[1] * 0.68).clamp(13.0, 19.0);
            let icon_rect = egui::Rect::from_center_size(rect.center(), vec2(icon_px, icon_px));
            ui.put(icon_rect, icons::claude_fluffy_logo(icon_px));
        } else if role_label == "AI" && theme::is_orchord_theme() {
            ui.painter().rect(
                rect,
                6.0,
                theme::p().accent_blue_pill_bg,
                Stroke::new(1.0, theme::p().accent_blue_border),
                egui::StrokeKind::Inside,
            );
            let icon_px = (size[1] * 0.70).clamp(14.0, 21.0);
            let icon_rect = egui::Rect::from_center_size(rect.center(), vec2(icon_px, icon_px));
            ui.put(icon_rect, icons::orchord_logo(icon_px));
        } else {
            ui.painter().rect(
                rect,
                4.0,
                theme::p().bg_input,
                Stroke::new(1.0, theme::p().border),
                egui::StrokeKind::Inside,
            );
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                role_label,
                egui::FontId::proportional(11.0),
                role_color,
            );
        }
    });
}

fn render_version_switcher(ui: &mut Ui, msg: &mut ChatMessage, action: &mut ChatAction) {
    let ver_count = msg.versions.len();
    if ver_count <= 1 {
        return;
    }
    let mut sel_ver = msg.selected_version;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 1.0;
        if icons::subtle_icon_button(
            ui,
            Icon::ChevronLeft,
            11.0,
            theme::p().text_muted,
            "Previous version",
        )
        .clicked()
            && sel_ver > 0
        {
            sel_ver -= 1;
            msg.selected_version = sel_ver;
            *action = ChatAction::SaveChatsDirty;
        }
        ui.label(
            RichText::new(format!("{}/{}", sel_ver + 1, ver_count))
                .size(10.5)
                .color(theme::p().text_muted),
        );
        if icons::subtle_icon_button(
            ui,
            Icon::ChevronRight,
            11.0,
            theme::p().text_muted,
            "Next version",
        )
        .clicked()
            && sel_ver + 1 < ver_count
        {
            sel_ver += 1;
            msg.selected_version = sel_ver;
            *action = ChatAction::SaveChatsDirty;
        }
    });
}

fn render_message_action_icons(
    ui: &mut Ui,
    msg: &ChatMessage,
    msg_id: u64,
    state: &mut ChatUiState,
    quick_rewrites: &[CustomRewritePreset],
    action: &mut ChatAction,
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 2.0;
        ui.spacing_mut().button_padding = vec2(2.0, 2.0);
        if icons::subtle_icon_button(
            ui,
            Icon::Branch,
            12.0,
            theme::p().text_muted,
            "Branch chat from here",
        )
        .clicked()
        {
            *action = ChatAction::BranchFromMessage(msg_id);
        }
        if let Some(ver) = msg.current() {
            let (_, answer_only) = extract_think_blocks(&ver.content, ver.reasoning.as_deref());
            if icons::subtle_icon_button(ui, Icon::Copy, 12.0, theme::p().text_muted, "Copy message")
                .clicked()
            {
                ui.ctx().copy_text(if answer_only.is_empty() {
                    ver.content.clone()
                } else {
                    answer_only
                });
                state.copied_flash = Some((msg_id, std::time::Instant::now()));
            }
        }
        if icons::subtle_icon_button(
            ui,
            Icon::Edit,
            12.0,
            theme::p().text_muted,
            "Edit message (or double-click)",
        )
        .clicked()
        {
            let txt = msg.current().map(|v| v.content.clone()).unwrap_or_default();
            state.editing_msg = Some((msg_id, txt));
            state.just_focused_edit_id = Some(msg_id);
        }
        if msg.role == Role::Assistant {
            if icons::subtle_icon_button(
                ui,
                Icon::Replay,
                12.0,
                theme::p().text_muted,
                "Regenerate response",
            )
            .clicked()
            {
                *action = ChatAction::RegenerateFrom(msg_id);
            }
            let rw_active = state.rewrite_target_msg_id == Some(msg_id);
            let rw_tint = if rw_active {
                theme::p().accent_purple_fg
            } else {
                theme::p().text_muted
            };
            let wand_resp = icons::subtle_icon_button(
                ui,
                Icon::WandSparkles,
                12.0,
                rw_tint,
                "Regenerate from Prompt (Rewrite response)",
            );
            let mut close_now = false;
            let rw_popup = egui::Popup::menu(&wand_resp)
                .width(320.0)
                .gap(6.0)
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                .frame(
                    Frame::new()
                        .fill(theme::p().bg_panel)
                        .stroke(Stroke::new(1.0, theme::p().accent_purple_border))
                        .corner_radius(8.0)
                        .shadow(egui::epaint::Shadow {
                            offset: [0, 4],
                            blur: 14,
                            spread: 0,
                            color: theme::p().shadow_popup,
                        })
                        .inner_margin(12.0),
                );
            let popup_open = rw_popup.is_open();
            if wand_resp.clicked() && state.rewrite_target_msg_id != Some(msg_id) {
                state.rewrite_target_msg_id = Some(msg_id);
                state.rewrite_instruction.clear();
                state.rewrite_preset = None;
                state.adding_rewrite_preset = false;
            }
            if popup_open {
                state.rewrite_target_msg_id = Some(msg_id);
            } else if state.rewrite_target_msg_id == Some(msg_id) && !wand_resp.clicked() {
                state.rewrite_target_msg_id = None;
                state.adding_rewrite_preset = false;
            }

            rw_popup.show(|ui| {
                let inner_w = ui.available_width().clamp(260.0, 296.0);
                ui.set_width(inner_w);
                ui.set_max_width(inner_w);
                ui.horizontal(|ui| {
                    ui.set_width(inner_w);
                    ui.add(icons::svg_image(
                        Icon::WandSparkles,
                        13.0,
                        theme::p().accent_purple_fg,
                    ));
                    ui.label(
                        RichText::new("Rewrite from Prompt")
                            .size(12.5)
                            .strong()
                            .color(theme::p().text_primary),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if icons::subtle_icon_button(
                            ui,
                            Icon::Close,
                            12.0,
                            theme::p().text_muted,
                            "Close",
                        )
                        .clicked()
                        {
                            close_now = true;
                        }
                    });
                });
                ui.label(
                    RichText::new("Uses only earlier context up to this message.")
                        .size(10.5)
                        .color(theme::p().text_muted),
                );
                ui.add_space(6.0);

                ui.horizontal_wrapped(|ui| {
                    ui.set_max_width(inner_w);
                    ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                    for preset in quick_rewrites {
                        let selected = state
                            .rewrite_preset
                            .as_ref()
                            .is_some_and(|sel| sel.id == preset.id);
                        let short_lbl: String = preset.label.chars().take(7).collect();
                        let chip_size = vec2(74.0, 24.0);
                        let (chip_rect, chip_resp) =
                            ui.allocate_exact_size(chip_size, egui::Sense::click());
                        let chip_hovered = ui.rect_contains_pointer(chip_rect);
                        let fill = if selected {
                            theme::p().accent_purple_bg
                        } else if chip_hovered {
                            theme::p().bg_hover
                        } else {
                            theme::p().bg_input
                        };
                        let stroke = Stroke::new(
                            1.0,
                            if selected {
                                theme::p().accent_purple_border
                            } else if chip_hovered {
                                theme::p().border_strong
                            } else {
                                theme::p().border
                            },
                        );
                        let fg = if selected {
                            theme::p().accent_purple_fg
                        } else {
                            theme::p().text_primary
                        };
                        ui.painter()
                            .rect(chip_rect, 4.0, fill, stroke, egui::StrokeKind::Inside);
                        ui.painter().text(
                            chip_rect.center(),
                            egui::Align2::CENTER_CENTER,
                            &short_lbl,
                            egui::FontId::proportional(11.5),
                            fg,
                        );

                        let mut removed = false;
                        if chip_hovered {
                            let x_rect = egui::Rect::from_center_size(
                                egui::pos2(chip_rect.right() - 5.0, chip_rect.top() + 5.0),
                                vec2(12.0, 12.0),
                            );
                            let x_resp = ui.interact(
                                x_rect,
                                ui.make_persistent_id(("rw_chip_del", msg_id, &preset.id)),
                                egui::Sense::click(),
                            );
                            let x_bg = if x_resp.hovered() {
                                theme::p().accent_red
                            } else {
                                theme::p().bg_panel
                            };
                            let x_fg = if x_resp.hovered() {
                                theme::p().text_on_accent
                            } else {
                                theme::p().text_muted
                            };
                            ui.painter().circle_filled(x_rect.center(), 6.0, x_bg);
                            ui.painter().circle_stroke(
                                x_rect.center(),
                                6.0,
                                Stroke::new(0.8, theme::p().border_strong),
                            );
                            ui.painter().text(
                                x_rect.center(),
                                egui::Align2::CENTER_CENTER,
                                "x",
                                egui::FontId::proportional(9.5),
                                x_fg,
                            );
                            if x_resp.on_hover_text("Remove from quick access").clicked() {
                                removed = true;
                                *action = ChatAction::RemoveQuickRewritePreset(preset.id.clone());
                                if selected {
                                    state.rewrite_preset = None;
                                }
                            }
                        }

                        let tip = if preset.instruction.trim().is_empty() {
                            preset.label.clone()
                        } else {
                            format!("{}\n{}", preset.label, preset.instruction)
                        };
                        if !removed && chip_resp.on_hover_text(tip).clicked() {
                            state.rewrite_preset = if selected {
                                None
                            } else {
                                Some(preset.clone())
                            };
                        }
                    }

                    let add_btn = egui::Button::new(
                        RichText::new("+")
                            .size(13.5)
                            .strong()
                            .color(if state.adding_rewrite_preset {
                                theme::p().accent_purple_fg
                            } else {
                                theme::p().text_secondary
                            }),
                    )
                    .fill(if state.adding_rewrite_preset {
                        theme::p().accent_purple_bg
                    } else {
                        theme::p().bg_input
                    })
                    .stroke(Stroke::new(
                        1.0,
                        if state.adding_rewrite_preset {
                            theme::p().accent_purple_border
                        } else {
                            theme::p().border
                        },
                    ))
                    .corner_radius(4.0)
                    .min_size(vec2(26.0, 24.0));
                    if ui
                        .add(add_btn)
                        .on_hover_text("Add custom quick rewrite prompt")
                        .clicked()
                    {
                        state.adding_rewrite_preset = !state.adding_rewrite_preset;
                        state.new_rw_label.clear();
                        state.new_rw_instruction.clear();
                    }
                });

                if state.adding_rewrite_preset {
                    ui.add_space(6.0);
                    Frame::new()
                        .fill(theme::p().bg_card)
                        .stroke(Stroke::new(1.0, theme::p().border_subtle))
                        .corner_radius(6.0)
                        .inner_margin(8.0)
                        .show(ui, |ui| {
                            let sub_w = (inner_w - 16.0).max(200.0);
                            ui.set_width(sub_w);
                            ui.set_max_width(sub_w);
                            ui.add(
                                TextEdit::singleline(&mut state.new_rw_label)
                                    .desired_width(sub_w)
                                    .margin(egui::Margin::symmetric(8, 5))
                                    .hint_text(
                                        RichText::new("Chip name (shown up to 7 chars)")
                                            .color(theme::p().text_muted.gamma_multiply(0.42)),
                                    ),
                            );
                            ui.add_space(4.0);
                            ui.add(
                                TextEdit::singleline(&mut state.new_rw_instruction)
                                    .desired_width(sub_w)
                                    .margin(egui::Margin::symmetric(8, 5))
                                    .hint_text(
                                        RichText::new("Rewrite instruction when clicked...")
                                            .color(theme::p().text_muted.gamma_multiply(0.42)),
                                    ),
                            );
                            ui.add_space(5.0);
                            ui.horizontal(|ui| {
                                ui.set_width(sub_w);
                                if ui.small_button("Cancel").clicked() {
                                    state.adding_rewrite_preset = false;
                                }
                                let can_save = !state.new_rw_label.trim().is_empty()
                                    && !state.new_rw_instruction.trim().is_empty();
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.add_enabled_ui(can_save, |ui| {
                                        if theme::primary_blue_button(ui, "Add Quick").clicked() {
                                            let created = CustomRewritePreset::new(
                                                &state.new_rw_label,
                                                &state.new_rw_instruction,
                                            );
                                            *action = ChatAction::AddQuickRewritePreset(created);
                                            state.adding_rewrite_preset = false;
                                            state.new_rw_label.clear();
                                            state.new_rw_instruction.clear();
                                        }
                                    });
                                });
                            });
                        });
                }

                ui.add_space(6.0);
                let enter_submit = ui.input(|i| {
                    i.key_pressed(egui::Key::Enter)
                        && !i.modifiers.shift
                        && !i.modifiers.ctrl
                        && !i.modifiers.alt
                });
                let mut edit_has_focus = false;
                let mut edit_clicked_req = false;
                Frame::new()
                    .fill(theme::p().bg_input)
                    .stroke(Stroke::new(1.0, theme::p().border))
                    .corner_radius(6.0)
                    .inner_margin(egui::Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        let edit_w = (inner_w - 16.0).max(180.0);
                        ui.set_width(edit_w);
                        ui.set_max_width(edit_w);
                        let edit_resp = ui.add(
                            TextEdit::multiline(&mut state.rewrite_instruction)
                                .id(ui.make_persistent_id(("chat_rewrite_edit", msg_id)))
                                .return_key(Some(egui::KeyboardShortcut::new(
                                    egui::Modifiers::SHIFT,
                                    egui::Key::Enter,
                                )))
                                .frame(Frame::NONE)
                                .margin(egui::Margin::ZERO)
                                .desired_width(edit_w)
                                .desired_rows(2)
                                .hint_text(
                                    RichText::new("How should this reply change? (Enter to apply)")
                                        .color(theme::p().text_muted.gamma_multiply(0.50)),
                                ),
                        );
                        if wand_resp.clicked() {
                            edit_resp.request_focus();
                            edit_clicked_req = true;
                        }
                        edit_has_focus = edit_resp.has_focus() || edit_clicked_req;
                    });

                ui.add_space(6.0);
                let can_rewrite = !state.rewrite_instruction.trim().is_empty()
                    || state.rewrite_preset.is_some();
                if edit_has_focus && enter_submit && can_rewrite {
                    while state.rewrite_instruction.ends_with('\n')
                        || state.rewrite_instruction.ends_with('\r')
                    {
                        state.rewrite_instruction.pop();
                    }
                    *action = ChatAction::RewriteMessageFromPrompt {
                        msg_id,
                        instruction: state.rewrite_instruction.clone(),
                        preset: state.rewrite_preset.clone(),
                    };
                    state.rewrite_target_msg_id = None;
                    close_now = true;
                }

                ui.horizontal(|ui| {
                    ui.set_width(inner_w);
                    if ui.small_button("Cancel").clicked() {
                        close_now = true;
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.add_enabled_ui(can_rewrite, |ui| {
                            if icons::icon_text_button(
                                ui,
                                Icon::WandSparkles,
                                "Rewrite",
                                12.0,
                                11.5,
                                [88.0, 24.0],
                                theme::p().accent_purple,
                                Stroke::new(1.0, theme::p().accent_purple_hover),
                                theme::p().text_on_accent,
                                theme::p().text_on_accent,
                                4,
                            )
                            .clicked()
                            {
                                *action = ChatAction::RewriteMessageFromPrompt {
                                    msg_id,
                                    instruction: state.rewrite_instruction.clone(),
                                    preset: state.rewrite_preset.clone(),
                                };
                                state.rewrite_target_msg_id = None;
                                close_now = true;
                            }
                        });
                    });
                });

                if close_now {
                    state.rewrite_target_msg_id = None;
                    ui.close();
                }
            });
        }
        if icons::subtle_icon_button(
            ui,
            Icon::Delete,
            12.0,
            theme::p().text_muted,
            "Delete message",
        )
        .clicked()
        {
            *action = ChatAction::DeleteMessage(msg_id);
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn render_message_surface_and_body(
    ui: &mut Ui,
    msg: &mut ChatMessage,
    chat_id: &str,
    idx: usize,
    total_msgs: usize,
    body_w: f32,
    is_streaming: bool,
    render_mode: OutputRenderMode,
    rtl: bool,
    state: &mut ChatUiState,
    action: &mut ChatAction,
) -> f32 {
    let msg_id = msg.id;
    let role = msg.role;
    let is_editing = state.editing_msg.as_ref().map(|(id, _)| *id) == Some(msg_id);

    let frame = match role {
        Role::Assistant => theme::ai_surface_frame(),
        Role::User | Role::System => Frame::new()
            .fill(Color32::TRANSPARENT)
            .inner_margin(egui::Margin::symmetric(4, 4)),
    };
    let margin_horiz = (frame.inner_margin.left + frame.inner_margin.right) as f32;
    let mut double_tap_target: Option<String> = None;
    let mut body_rect = egui::Rect::NOTHING;
    let mut think_rect: Option<egui::Rect> = None;

    let frame_resp = frame.show(ui, |ui| {
        let inner_w = (body_w - margin_horiz).max(80.0);
        ui.set_width(inner_w);
        ui.set_max_width(inner_w);

        if is_editing {
            let mut save_clicked = false;
            let mut cancel_clicked = false;
            let edit_id = ui.make_persistent_id(("chat_msg_edit", msg_id));
            let enter_save = ui.input(is_plain_enter);
            let esc_cancel = ui.input(|i| i.key_pressed(egui::Key::Escape));
            let mut has_edit_focus = false;
            if let Some((_, ref mut buf)) = state.editing_msg {
                let edit_resp = ui.add(
                    TextEdit::multiline(buf)
                        .id(edit_id)
                        .return_key(Some(egui::KeyboardShortcut::new(
                            egui::Modifiers::SHIFT,
                            egui::Key::Enter,
                        )))
                        .desired_width(inner_w)
                        .desired_rows(3),
                );
                if state.just_focused_edit_id == Some(msg_id) {
                    edit_resp.request_focus();
                    let end_char = buf.chars().count();
                    if let Some(mut tstate) = egui::TextEdit::load_state(ui.ctx(), edit_id) {
                        tstate.cursor.set_char_range(Some(
                            egui::text::CCursorRange::one(egui::text::CCursor::new(end_char)),
                        ));
                        tstate.store(ui.ctx(), edit_id);
                    }
                    state.just_focused_edit_id = None;
                }
                has_edit_focus = edit_resp.has_focus();
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    save_clicked = theme::primary_blue_button(ui, "Save").clicked();
                    cancel_clicked = theme::outline_button(ui, "Cancel").clicked();
                    ui.label(
                        RichText::new("Enter to save · Shift+Enter new line · Esc to cancel")
                            .size(10.5)
                            .color(theme::p().text_muted),
                    );
                });
            }
            if save_clicked || (has_edit_focus && enter_save) {
                if let Some((_, new_txt)) = state.editing_msg.take()
                    && let Some(v) = msg.current_mut()
                {
                    v.content = new_txt;
                }
                *action = ChatAction::SaveChatsDirty;
            } else if cancel_clicked || (has_edit_focus && esc_cancel) {
                state.editing_msg = None;
            }
        } else if let Some(ver) = msg.current().cloned() {
            if !ver.attachments.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    for att in &ver.attachments {
                        theme::pill_badge_bordered(
                            ui,
                            &att.file_name,
                            theme::p().bg_input,
                            theme::p().accent_blue_border,
                            theme::p().accent_blue_pill_fg,
                        );
                    }
                });
                ui.add_space(4.0);
            }

            let (thoughts, answer) = extract_think_blocks(&ver.content, ver.reasoning.as_deref());

            if let Some(think_text) = thoughts {
                let key = (chat_id.to_string(), msg_id);
                let expanded = !state.collapsed_thinks.contains(&key);
                let char_count = think_text.chars().count();
                let t_frame = Frame::new()
                    .fill(theme::p().bg_input)
                    .stroke(Stroke::new(1.0, theme::p().border))
                    .corner_radius(5.0)
                    .inner_margin(8.0)
                    .show(ui, |ui| {
                        let avail_hdr_w = (inner_w - 16.0).max(60.0);
                        ui.set_max_width(avail_hdr_w);
                        let (hdr_rect, hdr_resp) = ui.allocate_exact_size(
                            vec2(avail_hdr_w, 20.0),
                            egui::Sense::click(),
                        );
                        let hdr_resp = hdr_resp
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .on_hover_text(if expanded {
                                "Click to minimize thinking trace"
                            } else {
                                "Click to expand thinking trace"
                            });
                        if hdr_resp.hovered() {
                            ui.painter().rect_filled(
                                hdr_rect.expand2(vec2(4.0, 2.0)),
                                4.0,
                                theme::p().bg_hover,
                            );
                        }
                        let mut hdr_ui = ui.new_child(
                            egui::UiBuilder::new()
                                .max_rect(hdr_rect)
                                .layout(Layout::left_to_right(Align::Center)),
                        );
                        let chev = if expanded {
                            Icon::ChevronDown
                        } else {
                            Icon::ChevronRight
                        };
                        hdr_ui.add(icons::svg_image(chev, 14.0, theme::p().text_muted));
                        hdr_ui.add_space(4.0);
                        hdr_ui.label(
                            RichText::new(format!("Thinking ({char_count} chars)"))
                                .size(11.5)
                                .color(if hdr_resp.hovered() {
                                    theme::p().text_primary
                                } else {
                                    theme::p().text_muted
                                }),
                        );
                        hdr_ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                RichText::new(if expanded { "Minimize" } else { "Show" })
                                    .size(10.5)
                                    .color(theme::p().accent_blue_pill_fg),
                            );
                        });
                        if hdr_resp.clicked() {
                            if expanded {
                                state.collapsed_thinks.insert(key.clone());
                            } else {
                                state.collapsed_thinks.remove(&key);
                            }
                        }
                        let think_t = ui.ctx().animate_bool_with_time(
                            ui.make_persistent_id(("think_reveal_anim", chat_id, msg_id)),
                            expanded,
                            0.16,
                        );
                        if think_t > 0.02 {
                            ui.scope(|ui| {
                                if think_t < 0.999 {
                                    ui.multiply_opacity(think_t);
                                }
                                ui.separator();
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&think_text)
                                            .font(theme::thought_font(if theme::is_orchord_theme() {
                                                15.5
                                            } else {
                                                13.0
                                            }))
                                            .color(theme::p().text_primary.gamma_multiply(0.70)),
                                    )
                                    .wrap()
                                    .selectable(true),
                                );
                            });
                        }
                    });
                think_rect = Some(t_frame.response.rect);
                ui.add_space(6.0);
            }

            let is_waiting_first_tok = answer.is_empty() && is_streaming && idx + 1 == total_msgs;
            if is_waiting_first_tok {
                let dot_phase = ((ui.ctx().input(|i| i.time) * 2.4) as usize) % 4;
                let dots = ".".repeat(dot_phase);
                ui.horizontal(|ui| {
                    ui.add(
                        egui::Spinner::new()
                            .size(14.0)
                            .color(theme::p().text_secondary),
                    );
                    ui.label(
                        RichText::new(format!("Generating{dots}"))
                            .size(13.0)
                            .color(theme::p().text_muted),
                    );
                });
                ui.ctx().request_repaint();
            } else {
                let prefer_serif = role == Role::Assistant && theme::has_reading_serif();
                let copy_alpha = if let Some((fid, t0)) = state.copied_flash
                    && fid == msg_id
                {
                    let dt = t0.elapsed().as_secs_f32();
                    if dt >= 0.42 {
                        state.copied_flash = None;
                        1.0
                    } else {
                        let s = (dt / 0.42).clamp(0.0, 1.0);
                        let smooth = s * s * (3.0 - 2.0 * s);
                        ui.ctx().request_repaint();
                        0.60 + 0.40 * smooth
                    }
                } else {
                    1.0
                };
                let resp = ui.scope(|ui| {
                    ui.set_max_width(inner_w);
                    if copy_alpha < 0.999 {
                        ui.multiply_opacity(copy_alpha);
                    }
                    render_message_body_styled(
                        ui,
                        &answer,
                        render_mode,
                        rtl,
                        &format!("msg_{msg_id}"),
                        prefer_serif,
                    );
                });
                body_rect = resp.response.rect;
                if resp.response.double_clicked() {
                    double_tap_target = Some(ver.content.clone());
                }
            }
        }
    });

    if !is_editing {
        // Do NOT call `frame_resp.response.interact(Sense::click())` here — registering a full-card
        // click sense after `frame.show` steals single clicks from child buttons (like Thinking Minimize).
        let bubble_dbl = double_tap_target.is_some()
            || ui.input(|i| {
                i.pointer.button_double_clicked(egui::PointerButton::Primary)
                    && i.pointer.interact_pos().is_some_and(|p| {
                        !think_rect.is_some_and(|tr| tr.contains(p))
                            && (body_rect.contains(p) || frame_resp.response.rect.contains(p))
                    })
            });
        if bubble_dbl
            && let Some(content) = double_tap_target.or_else(|| msg.current().map(|v| v.content.clone()))
        {
            begin_double_tap_edit(state, msg_id, &content, true);
        }
    }

    frame_resp.response.rect.height()
}

#[allow(clippy::too_many_arguments)]
fn render_chat_message_item(
    ui: &mut Ui,
    msg: &mut ChatMessage,
    chat_id: &str,
    idx: usize,
    total_msgs: usize,
    col_w: f32,
    side_pad: f32,
    is_streaming: bool,
    render_mode: OutputRenderMode,
    rtl: bool,
    state: &mut ChatUiState,
    quick_rewrites: &[CustomRewritePreset],
) -> ChatAction {
    let mut action = ChatAction::None;
    let msg_id = msg.id;
    let ver_count = msg.versions.len();
    let is_editing = state.editing_msg.as_ref().map(|(id, _)| *id) == Some(msg_id);

    let (role_label, role_color) = match msg.role {
        Role::User => ("USER", theme::p().text_primary),
        Role::Assistant => ("AI", theme::p().text_primary),
        Role::System => ("SYS", theme::p().text_muted),
    };

    if col_w < 460.0 {
        // Narrow viewport (<460px): header + body vertical stack so text wraps cleanly without clipping
        ui.horizontal(|ui| {
            ui.add_space(side_pad);
            ui.allocate_ui_with_layout(
                vec2(col_w, 0.0),
                Layout::top_down(Align::LEFT),
                |ui| {
                    ui.set_width(col_w);
                    ui.set_max_width(col_w);

                    ui.horizontal(|ui| {
                        ui.set_max_width(col_w);
                        render_role_badge_box(ui, role_label, role_color, [44.0, 22.0]);
                        if ver_count > 1 {
                            ui.add_space(4.0);
                            render_version_switcher(ui, msg, &mut action);
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            render_message_action_icons(
                                ui,
                                msg,
                                msg_id,
                                state,
                                quick_rewrites,
                                &mut action,
                            );
                        });
                    });
                    ui.add_space(4.0);
                    render_message_surface_and_body(
                        ui,
                        msg,
                        chat_id,
                        idx,
                        total_msgs,
                        col_w,
                        is_streaming,
                        render_mode,
                        rtl,
                        state,
                        &mut action,
                    );
                },
            );
        });
    } else {
        // Standard viewport (>=460px): 46x30 role badge (left) + bounded body + 118px monochrome actions (right)
        let acts_w = 118.0;
        let body_w = (col_w - 46.0 - acts_w - 16.0).max(160.0);
        let height_id = ui.make_persistent_id(("chat_msg_body_h", chat_id, msg_id));
        let prev_h = ui
            .ctx()
            .data(|d| d.get_temp::<f32>(height_id))
            .unwrap_or(30.0);
        let badge_top_pad = if is_editing || prev_h <= 34.0 {
            0.0
        } else {
            ((prev_h - 30.0) * 0.5).clamp(0.0, 220.0)
        };
        let acts_h = if ver_count > 1 { 38.0 } else { 20.0 };
        let acts_top_pad = if is_editing || prev_h <= acts_h + 4.0 {
            0.0
        } else {
            ((prev_h - acts_h) * 0.5).clamp(0.0, 220.0)
        };

        let mut actual_body_h = prev_h;
        ui.horizontal(|ui| {
            ui.add_space(side_pad);
            ui.allocate_ui_with_layout(
                vec2(col_w, 0.0),
                Layout::left_to_right(Align::TOP),
                |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    ui.set_max_width(col_w);

                    ui.allocate_ui_with_layout(
                        vec2(46.0, 0.0),
                        Layout::top_down(Align::Center),
                        |ui| {
                            ui.set_max_width(46.0);
                            if badge_top_pad > 0.0 {
                                ui.add_space(badge_top_pad);
                            }
                            render_role_badge_box(ui, role_label, role_color, [46.0, 30.0]);
                        },
                    );

                    ui.allocate_ui_with_layout(
                        vec2(body_w, 0.0),
                        Layout::top_down(Align::LEFT),
                        |ui| {
                            ui.set_width(body_w);
                            ui.set_max_width(body_w);
                            actual_body_h = render_message_surface_and_body(
                                ui,
                                msg,
                                chat_id,
                                idx,
                                total_msgs,
                                body_w,
                                is_streaming,
                                render_mode,
                                rtl,
                                state,
                                &mut action,
                            );
                        },
                    );

                    ui.allocate_ui_with_layout(
                        vec2(acts_w, 0.0),
                        Layout::top_down(Align::Center),
                        |ui| {
                            ui.set_width(acts_w);
                            ui.set_max_width(acts_w);
                            if acts_top_pad > 0.0 {
                                ui.add_space(acts_top_pad);
                            }
                            render_message_action_icons(
                                ui,
                                msg,
                                msg_id,
                                state,
                                quick_rewrites,
                                &mut action,
                            );
                            if ver_count > 1 {
                                ui.add_space(2.0);
                                render_version_switcher(ui, msg, &mut action);
                            }
                        },
                    );
                },
            );
        });

        ui.ctx()
            .data_mut(|d| d.insert_temp(height_id, actual_body_h));
        if (actual_body_h - prev_h).abs() > 2.0 {
            ui.ctx().request_repaint();
        }
    }

    action
}

fn render_chat_footer(
    ui: &mut Ui,
    chat: &ChatSession,
    all_models: &[LocalModelInfo],
    reload_target_path: Option<&str>,
    server_status: ServerStatus,
    is_streaming: bool,
    state: &mut ChatUiState,
) -> ChatAction {
    let mut action = ChatAction::None;

    egui::Panel::bottom("chat_center_footer")
        .show_separator_line(true)
        .frame(
            Frame::new()
                .fill(if theme::active_theme() == AppTheme::OrchordMidnightBlue {
                    theme::p().ai_glass_bg
                } else {
                    theme::p().bg_main
                })
                .inner_margin(egui::Margin::symmetric(12, 8)),
        )
        .show(ui, |ui| {

            let avail_w = ui.available_width().max(120.0);
            let comp_w = (avail_w - 8.0).min(768.0).max(avail_w.min(160.0));
            let side_pad = ((avail_w - comp_w) * 0.5).max(0.0);

            ui.horizontal(|ui| {
                ui.add_space(side_pad);
                ui.allocate_ui_with_layout(
                    vec2(comp_w, 0.0),
                    Layout::top_down(Align::LEFT),
                    |ui| {
                        ui.set_width(comp_w);
                        ui.set_max_width(comp_w);
                        ui.spacing_mut().item_spacing.y = 6.0;

                        if let Some(last_p) = reload_target_path {
                            let full_name = all_models
                                .iter()
                                .find(|m| m.path == last_p)
                                .map(|m| m.display_name.clone())
                                .unwrap_or_else(|| friendly_model_label(last_p));
                            let model_label = compact_model_badge_name(&full_name);
                            ui.vertical_centered(|ui| {
                                let btn = egui::Button::new(
                                    RichText::new(format!("Reload \"{model_label}\""))
                                        .size(12.0)
                                        .color(theme::p().accent_amber),
                                )
                                .fill(theme::p().accent_amber_bg)
                                .stroke(Stroke::new(1.0, theme::p().accent_amber))
                                .corner_radius(5.0)
                                .truncate();
                                if ui.add(btn).on_hover_text(full_name).clicked() {
                                    action = ChatAction::ReloadModelByPath(last_p.to_string());
                                }
                            });
                        } else if !is_streaming
                            && server_status == ServerStatus::Ready
                            && !chat.messages.is_empty()
                            && chat.messages.iter().any(|m| m.role == Role::User)
                        {
                            let last_msg = chat.messages.last();
                            let last_is_assistant =
                                last_msg.is_some_and(|m| m.role == Role::Assistant);
                            let last_id = last_msg.map(|m| m.id).unwrap_or(0);
                            let approx_row_w = if last_is_assistant { 298.0 } else { 196.0 };
                            let lead = ((comp_w - approx_row_w) * 0.5).max(0.0);
                            ui.horizontal_wrapped(|ui| {
                                if lead > 0.0 {
                                    ui.add_space(lead);
                                }
                                if icons::icon_text_button(
                                    ui,
                                    Icon::Replay,
                                    "Regenerate",
                                    14.0,
                                    12.0,
                                    [98.0, 26.0],
                                    theme::p().bg_input,
                                    Stroke::new(1.0, theme::p().border),
                                    theme::p().text_primary,
                                    theme::p().accent_amber,
                                    4,
                                )
                                .on_hover_text(
                                    "Regenerate AI response based on the most recent user message",
                                )
                                .clicked()
                                {
                                    action = if last_is_assistant {
                                        ChatAction::RegenerateFrom(last_id)
                                    } else {
                                        ChatAction::RegenerateFromLatestUser
                                    };
                                }
                                if last_is_assistant
                                    && icons::icon_text_button(
                                        ui,
                                        Icon::Continue,
                                        "Continue",
                                        14.0,
                                        12.0,
                                        [90.0, 26.0],
                                        theme::p().bg_input,
                                        Stroke::new(1.0, theme::p().border),
                                        theme::p().text_primary,
                                        theme::p().accent_blue_pill_fg,
                                        4,
                                    )
                                    .clicked()
                                {
                                    action = ChatAction::ContinueLast;
                                }
                                if last_id > 0
                                    && icons::icon_text_button(
                                        ui,
                                        Icon::Branch,
                                        "Branch",
                                        14.0,
                                        12.0,
                                        [84.0, 26.0],
                                        theme::p().bg_input,
                                        Stroke::new(1.0, theme::p().border),
                                        theme::p().text_primary,
                                        theme::p().text_secondary,
                                        4,
                                    )
                                    .clicked()
                                {
                                    action = ChatAction::BranchFromMessage(last_id);
                                }
                            });
                        }

                        // Pending VL attachments
                        if !state.pending_attachments.is_empty() {
                            let mut remove_idx = None;
                            ui.horizontal_wrapped(|ui| {
                                for (i, att) in state.pending_attachments.iter().enumerate() {
                                    Frame::new()
                                        .fill(theme::p().bg_input)
                                        .stroke(Stroke::new(1.0, theme::p().border))
                                        .corner_radius(4.0)
                                        .inner_margin(egui::Margin::symmetric(6, 2))
                                        .show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                ui.add(icons::svg_image(
                                                    Icon::Attach,
                                                    12.0,
                                                    theme::p().text_secondary,
                                                ));
                                                ui.label(
                                                    RichText::new(&att.file_name)
                                                        .size(11.5)
                                                        .color(theme::p().text_secondary),
                                                );
                                                if icons::subtle_icon_button(
                                                    ui,
                                                    Icon::Close,
                                                    12.0,
                                                    theme::p().text_muted,
                                                    "Remove",
                                                )
                                                .clicked()
                                                {
                                                    remove_idx = Some(i);
                                                }
                                            });
                                        });
                                }
                            });
                            if let Some(idx) = remove_idx {
                                state.pending_attachments.remove(idx);
                            }
                        }

                        // Compact 7-Stage Magnetic Response Depth Slider + Active KV Mode Pill
                        // NOTE: Stage label is placed in a FIXED-WIDTH slot to the RIGHT of the
                        // slider so changing from "Brief" to "Expansive" NEVER shifts the rail!
                        {
                            let mut cur_depth = chat.inference_params.response_depth;
                            let is_hkv = chat.load_params.kv_cache_mode == KvCacheMode::HorizonKv;
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 8.0;
                                ui.label(
                                    RichText::new("Depth")
                                        .size(11.0)
                                        .color(theme::p().text_muted),
                                )
                                .on_hover_text(
                                    "7-stage magnetic response length & variety slider. Guides the model via prompt rather than cutting off tokens mid-sentence.",
                                );

                                let slider_w = (comp_w - 256.0).clamp(126.0, 250.0);
                                let (changed, committed) =
                                    render_magnetic_depth_slider_ex(ui, &mut cur_depth, true, slider_w);
                                if changed || committed {
                                    action = ChatAction::SetResponseDepth {
                                        level: cur_depth,
                                        persist: committed,
                                    };
                                }

                                let stage_fg = match cur_depth {
                                    ResponseDepthLevel::Minimal | ResponseDepthLevel::Brief => {
                                        theme::p().accent_amber
                                    }
                                    ResponseDepthLevel::Balanced | ResponseDepthLevel::Concise => {
                                        theme::p().accent_blue_pill_fg
                                    }
                                    _ => theme::p().accent_green,
                                };
                                ui.allocate_ui_with_layout(
                                    vec2(72.0, 20.0),
                                    Layout::left_to_right(Align::Center),
                                    |ui| {
                                        ui.label(
                                            RichText::new(cur_depth.label())
                                                .size(11.0)
                                                .strong()
                                                .color(stage_fg),
                                        )
                                        .on_hover_text(cur_depth.target_hint());
                                    },
                                );

                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let kv_lbl = if is_hkv {
                                        "HorizonKV · Rust"
                                    } else {
                                        "Standard KV"
                                    };
                                    let (kv_bg, kv_fg, kv_border) = if is_hkv {
                                        (
                                            theme::p().accent_green_bg,
                                            theme::p().accent_green,
                                            theme::p().accent_green,
                                        )
                                    } else {
                                        (
                                            theme::p().bg_input,
                                            theme::p().text_muted,
                                            theme::p().border,
                                        )
                                    };
                                    let kv_btn = egui::Button::new(
                                        RichText::new(kv_lbl).size(10.5).color(kv_fg),
                                    )
                                    .fill(kv_bg)
                                    .stroke(Stroke::new(1.0, kv_border))
                                    .corner_radius(10.0);
                                    if ui
                                        .add(kv_btn)
                                        .on_hover_text(
                                            "Active KV cache engine (Standard KV or HorizonKV O(1) Rust — mutually exclusive). Click to open GPU & KV Settings.",
                                        )
                                        .clicked()
                                    {
                                        state.show_settings_panel = true;
                                        state.open_tools = true;
                                        state.open_gpu_settings = true;
                                    }
                                });
                            });
                            ui.add_space(4.0);
                        }

                        // Composer Row
                        let comp_act =
                            render_chat_composer(ui, comp_w, server_status, is_streaming, state);
                        if !matches!(comp_act, ChatAction::None) {
                            action = comp_act;
                        }

                        ui.vertical_centered(|ui| {
                            ui.label(
                                RichText::new("⏎ to send, shift + ⏎ for new line")
                                    .size(11.0)
                                    .color(theme::p().text_muted),
                            );
                        });

                        if !chat.messages.is_empty() {
                            render_metrics_strip(ui, chat, state, comp_w);
                        }
                    },
                );
            });
        });

    action
}

pub fn render_magnetic_depth_slider(
    ui: &mut Ui,
    depth: &mut ResponseDepthLevel,
    compact: bool,
) -> bool {
    let w = ui.available_width().max(126.0);
    let (changed, committed) = render_magnetic_depth_slider_ex(ui, depth, compact, w);
    changed || committed
}

/// Returns `(value_changed_now, should_persist_to_disk)` so dragging updates smoothly at 60 FPS
/// without stalling on disk I/O every frame, and persists cleanly on click or drag release.
pub fn render_magnetic_depth_slider_ex(
    ui: &mut Ui,
    depth: &mut ResponseDepthLevel,
    compact: bool,
    width: f32,
) -> (bool, bool) {
    let mut changed = false;
    let mut committed = false;
    let total_w = width.max(126.0);
    let track_h = if compact { 22.0 } else { 28.0 };
    let (rect, resp) = ui.allocate_exact_size(vec2(total_w, track_h), egui::Sense::click_and_drag());

    let pad_x = 10.0;
    let left_x = rect.left() + pad_x;
    let right_x = (rect.right() - pad_x).max(left_x + 1.0);
    let span = right_x - left_x;
    let cy = rect.center().y;

    let stage_x = |idx: u8| -> f32 { left_x + span * (idx as f32 / 6.0) };

    let mut hovered_idx: Option<u8> = None;
    if let Some(pos) = resp.hover_pos() {
        let t = ((pos.x - left_x) / span).clamp(0.0, 1.0);
        hovered_idx = Some((t * 6.0).round() as u8);
    }

    if resp.hovered() || resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    if (resp.clicked() || resp.dragged())
        && let Some(pos) = resp.interact_pointer_pos()
    {
        let t = ((pos.x - left_x) / span).clamp(0.0, 1.0);
        let snapped = ResponseDepthLevel::from_index((t * 6.0).round() as u8);
        if snapped != *depth {
            *depth = snapped;
            changed = true;
        }
        if resp.clicked() {
            committed = true;
        }
    }
    if resp.drag_stopped() {
        committed = true;
    }

    let active_idx = depth.index();
    let anim_idx = ui.ctx().animate_value_with_time(
        resp.id.with("mag_thumb_idx"),
        active_idx as f32,
        0.10,
    );
    let thumb_x = left_x + span * (anim_idx / 6.0).clamp(0.0, 1.0);
    let accent = match *depth {
        ResponseDepthLevel::Minimal | ResponseDepthLevel::Brief => theme::p().accent_amber,
        ResponseDepthLevel::Concise | ResponseDepthLevel::Balanced => theme::p().accent_blue,
        _ => theme::p().accent_green,
    };

    let painter = ui.painter();
    let rail_h = 4.0;
    let rail_rect = egui::Rect::from_min_max(
        egui::pos2(left_x, cy - rail_h * 0.5),
        egui::pos2(right_x, cy + rail_h * 0.5),
    );
    painter.rect_filled(rail_rect, 2.0, theme::p().border_strong);

    if thumb_x > left_x {
        let fill_rect = egui::Rect::from_min_max(
            egui::pos2(left_x, cy - rail_h * 0.5),
            egui::pos2(thumb_x, cy + rail_h * 0.5),
        );
        painter.rect_filled(fill_rect, 2.0, accent);
    }

    // 7 distinct magnetic tips along the rail
    for i in 0..7u8 {
        let nx = stage_x(i);
        let is_active = i == active_idx;
        let is_passed = i < active_idx;
        let is_hov = hovered_idx == Some(i);

        if !compact {
            painter.line_segment(
                [egui::pos2(nx, cy + 6.0), egui::pos2(nx, cy + 10.0)],
                Stroke::new(
                    1.0,
                    if is_active {
                        accent
                    } else {
                        theme::p().border_strong
                    },
                ),
            );
        }

        if is_hov && !is_active {
            painter.circle_stroke(
                egui::pos2(nx, cy),
                6.5,
                Stroke::new(1.2, accent.gamma_multiply(0.55)),
            );
        }

        let dot_r = if is_active { 3.5 } else { 2.8 };
        let dot_col = if is_passed || is_active {
            accent
        } else {
            theme::p().text_muted
        };
        painter.circle_filled(egui::pos2(nx, cy), dot_r, dot_col);
    }

    // Smoothly snapped magnetic thumb with outer ring
    let thumb_r = if resp.dragged() || resp.hovered() { 7.0 } else { 6.0 };
    painter.circle_filled(
        egui::pos2(thumb_x, cy),
        thumb_r + 2.5,
        accent.gamma_multiply(0.22),
    );
    painter.circle_filled(egui::pos2(thumb_x, cy), thumb_r, theme::p().bg_panel);
    painter.circle_stroke(egui::pos2(thumb_x, cy), thumb_r, Stroke::new(2.0, accent));
    painter.circle_filled(egui::pos2(thumb_x, cy), 2.4, accent);

    let tip_stage = hovered_idx
        .map(ResponseDepthLevel::from_index)
        .unwrap_or(*depth);
    resp.on_hover_text(format!(
        "Stage {}/7: {} ({})\nAsks the model to adjust response length & variety via prompt — never truncates mid-sentence.",
        tip_stage.index() + 1,
        tip_stage.label(),
        tip_stage.target_hint()
    ));

    if !compact {
        ui.horizontal(|ui| {
            let step_w = (total_w / 7.0).max(24.0);
            ui.spacing_mut().item_spacing.x = 0.0;
            for lvl in ResponseDepthLevel::ALL {
                let sel = lvl == *depth;
                let col = if sel { accent } else { theme::p().text_muted };
                let btn = egui::Button::new(
                    RichText::new(lvl.short_label())
                        .size(10.0)
                        .color(col)
                        .strong(),
                )
                .fill(Color32::TRANSPARENT)
                .stroke(Stroke::NONE);
                if ui
                    .add_sized([step_w, 16.0], btn)
                    .on_hover_text(format!("{}: {}", lvl.label(), lvl.target_hint()))
                    .clicked()
                    && !sel
                {
                    *depth = lvl;
                    changed = true;
                    committed = true;
                }
            }
        });
    }

    (changed, committed)
}

fn render_chat_composer(
    ui: &mut Ui,
    comp_w: f32,
    server_status: ServerStatus,
    is_streaming: bool,
    state: &mut ChatUiState,
) -> ChatAction {
    let mut action = ChatAction::None;
    const CTRL_H: f32 = 40.0;
    const FRAME_PAD_X: i8 = 10;
    const FRAME_PAD_Y: i8 = 8;

    let compact = comp_w < 460.0;
    let role_w = if compact { 52.0 } else { 84.0 };
    let att_w = if compact { 30.0 } else { 40.0 };
    let send_w = if compact { 64.0 } else { 88.0 };
    let gap = if compact { 5.0 } else { 6.0 };
    let input_outer_w = (comp_w - role_w - att_w - send_w - gap * 3.0).max(80.0);

    let show_full_tok = input_outer_w >= 210.0;
    let show_short_tok = !show_full_tok && input_outer_w >= 145.0;
    let tok_reserve = if show_full_tok {
        86.0
    } else if show_short_tok {
        40.0
    } else {
        0.0
    };
    let inner_w = (input_outer_w - (FRAME_PAD_X as f32) * 2.0).max(60.0);
    let inner_gap = if tok_reserve > 0.0 { 6.0 } else { 0.0 };
    let text_w = (inner_w - tok_reserve - inner_gap).max(48.0);

    let hint = if server_status != ServerStatus::Ready && state.input_role == Role::User {
        if text_w < 190.0 {
            "Reload model"
        } else {
            "Reload the model to continue"
        }
    } else if state.input_role == Role::Assistant {
        if text_w < 190.0 {
            "Prefill"
        } else {
            "Prefill assistant response"
        }
    } else if text_w < 170.0 {
        "Message"
    } else {
        "Message model"
    };

    // Match the exact Body font TextEdit uses so height measurement is 1:1 (eliminates generation flicker).
    let body_font = egui::TextStyle::Body.resolve(ui.style());
    let row_h = ui.fonts_mut(|f| f.row_height(&body_font));
    let composer_hash = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        if state.input_text.is_empty() {
            hint.hash(&mut h);
        } else {
            state.input_text.hash(&mut h);
        }
        h.finish()
    };
    let composer_key = (
        composer_hash,
        (text_w * 4.0).round() as u32,
        (body_font.size * 10.0).round() as u32,
    );
    let galley_h = if state.composer_cached_key == composer_key && state.composer_cached_h > 0.0 {
        state.composer_cached_h
    } else {
        let h = ui.fonts_mut(|f| {
            let mut job = egui::text::LayoutJob::simple(
                if state.input_text.is_empty() {
                    hint.to_string()
                } else {
                    state.input_text.clone()
                },
                body_font.clone(),
                theme::p().text_primary,
                text_w,
            );
            job.wrap.break_anywhere = false;
            f.layout_job(job).size().y
        });
        state.composer_cached_key = composer_key;
        state.composer_cached_h = h;
        h
    };
    let min_inner_h = CTRL_H - (FRAME_PAD_Y as f32) * 2.0;
    let trailing_line = if state.input_text.ends_with('\n') {
        row_h
    } else {
        0.0
    };
    let text_h = (galley_h + trailing_line).max(row_h);
    let max_composer_h = (ui.ctx().content_rect().height() * 0.34).clamp(110.0, 260.0);
    let target_inner_h = text_h.clamp(min_inner_h, max_composer_h);
    let row_h_total = (target_inner_h + (FRAME_PAD_Y as f32) * 2.0).max(CTRL_H);

    // Pre-allocate exact row height so all 4 controls align bottom-to-bottom cleanly even as the box grows upward.
    ui.allocate_ui_with_layout(
        vec2(comp_w, row_h_total),
        Layout::left_to_right(Align::BOTTOM),
        |ui| {
            ui.set_min_height(row_h_total);
            ui.spacing_mut().item_spacing.x = gap;
            let saved_btn_pad = ui.spacing().button_padding;
            ui.spacing_mut().button_padding = vec2(8.0, 6.0);

            let role_lbl = match (state.input_role, compact) {
                (Role::Assistant, true) => "ASST",
                (Role::Assistant, false) => "ASSISTANT",
                _ => "USER",
            };
            let role_bg = if state.input_role == Role::Assistant {
                theme::p().accent_purple_bg
            } else {
                theme::p().bg_input
            };
            ui.allocate_ui_with_layout(
                vec2(role_w, CTRL_H),
                Layout::centered_and_justified(egui::Direction::LeftToRight),
                |ui| {
                    let role_btn = egui::Button::new(
                        RichText::new(role_lbl)
                            .size(if compact { 11.0 } else { 12.0 })
                            .color(theme::p().text_primary),
                    )
                    .fill(role_bg)
                    .stroke(Stroke::new(1.0, theme::p().border))
                    .corner_radius(5.0)
                    .min_size(vec2(role_w, CTRL_H));
                    if ui
                        .add(role_btn)
                        .on_hover_text("Click to toggle between USER and ASSISTANT prefill roles")
                        .clicked()
                    {
                        state.input_role = match state.input_role {
                            Role::User => Role::Assistant,
                            _ => Role::User,
                        };
                    }
                },
            );

            ui.allocate_ui_with_layout(
                vec2(att_w, CTRL_H),
                Layout::centered_and_justified(egui::Direction::LeftToRight),
                |ui| {
                    if icons::icon_button(
                        ui,
                        Icon::Attach,
                        16.0,
                        [att_w, CTRL_H],
                        theme::p().bg_input,
                        Stroke::new(1.0, theme::p().border),
                        theme::p().text_secondary,
                        5,
                    )
                    .on_hover_text("Attach image for Vision / VL models")
                    .clicked()
                        && let Some(paths) = rfd::FileDialog::new()
                            .add_filter("Images", &["png", "jpg", "jpeg", "webp", "gif"])
                            .pick_files()
                    {
                        for p in paths {
                            if let Some(att) = attach_image_from_path(&p) {
                                state.pending_attachments.push(att);
                            }
                        }
                    }
                },
            );

            let composer_stroke = if theme::is_claude_theme() {
                Stroke::new(1.1, theme::p().accent_purple_border)
            } else if theme::is_orchord_theme() {
                Stroke::new(1.0, theme::p().border_strong)
            } else {
                Stroke::new(1.0, theme::p().border)
            };
            let composer_corner = if theme::is_classic_theme() { 5.0 } else { 8.0 };
            let composer_margin = egui::Margin::symmetric(FRAME_PAD_X, FRAME_PAD_Y);
            Frame::new()
                .fill(theme::p().bg_input)
                .stroke(composer_stroke)
                .corner_radius(composer_corner)
                .inner_margin(composer_margin)
                .show(ui, |ui| {
                    ui.allocate_ui_with_layout(
                        vec2(inner_w, target_inner_h),
                        Layout::left_to_right(Align::Center),
                        |ui| {
                            ui.spacing_mut().item_spacing.x = inner_gap;
                            let composer_id = ui.make_persistent_id("chat_composer_input");
                            let can_autofocus = !ui.ctx().memory(|m| m.focused().is_some())
                                && state.editing_msg.is_none()
                                && state.rewrite_target_msg_id.is_none();
                            if can_autofocus {
                                let (has_text_or_paste, bksp, wants_select_all) = ui.ctx().input(|i| {
                                    let mut has_input = false;
                                    for ev in &i.events {
                                        match ev {
                                            egui::Event::Paste(_) => has_input = true,
                                            egui::Event::Text(_)
                                                if !i.modifiers.ctrl
                                                    && !i.modifiers.alt
                                                    && !i.modifiers.command =>
                                            {
                                                has_input = true;
                                            }
                                            _ => {}
                                        }
                                    }
                                    let bk = i.key_pressed(egui::Key::Backspace);
                                    let ctrl_v = (i.modifiers.ctrl || i.modifiers.command)
                                        && i.key_pressed(egui::Key::V);
                                    let ctrl_a = (i.modifiers.ctrl || i.modifiers.command)
                                        && i.key_pressed(egui::Key::A)
                                        && !state.input_text.is_empty();
                                    (has_input || ctrl_v, bk, ctrl_a)
                                });
                                if has_text_or_paste || bksp || wants_select_all {
                                    ui.ctx().memory_mut(|m| m.request_focus(composer_id));
                                    let end_char = state.input_text.chars().count();
                                    if let Some(mut tstate) =
                                        egui::TextEdit::load_state(ui.ctx(), composer_id)
                                    {
                                        if wants_select_all {
                                            tstate.cursor.set_char_range(Some(
                                                egui::text::CCursorRange::two(
                                                    egui::text::CCursor::new(0),
                                                    egui::text::CCursor::new(end_char),
                                                ),
                                            ));
                                        } else {
                                            tstate.cursor.set_char_range(Some(
                                                egui::text::CCursorRange::one(
                                                    egui::text::CCursor::new(end_char),
                                                ),
                                            ));
                                        }
                                        tstate.store(ui.ctx(), composer_id);
                                    }
                                }
                            }

                            let enter_send = ui.input(|i| {
                                i.key_pressed(egui::Key::Enter)
                                    && !i.modifiers.shift
                                    && !i.modifiers.ctrl
                                    && !i.modifiers.alt
                            });
                            let shift_return = Some(egui::KeyboardShortcut::new(
                                egui::Modifiers::SHIFT,
                                egui::Key::Enter,
                            ));

                            let mut edit_focused = false;
                            ui.allocate_ui_with_layout(
                                vec2(text_w, target_inner_h),
                                Layout::top_down(Align::LEFT),
                                |ui| {
                                    ScrollArea::vertical()
                                        .id_salt("composer_input_scroll")
                                        .scroll_bar_visibility(if text_h > max_composer_h {
                                            egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded
                                        } else {
                                            egui::scroll_area::ScrollBarVisibility::AlwaysHidden
                                        })
                                        .min_scrolled_height(target_inner_h)
                                        .max_height(target_inner_h)
                                        .max_width(text_w)
                                        .auto_shrink([false, false])
                                        .show(ui, |ui| {
                                            let top_pad =
                                                ((target_inner_h - text_h) * 0.5).max(0.0);
                                            if top_pad > 0.5 {
                                                ui.add_space(top_pad);
                                            }
                                            let edit_resp = ui.add(
                                                TextEdit::multiline(&mut state.input_text)
                                                    .id(composer_id)
                                                    .font(egui::TextStyle::Body)
                                                    .return_key(shift_return)
                                                    .hint_text(
                                                        RichText::new(hint).color(
                                                            theme::p()
                                                                .text_muted
                                                                .gamma_multiply(0.55),
                                                        ),
                                                    )
                                                    .frame(Frame::NONE)
                                                    .margin(egui::Margin::ZERO)
                                                    .desired_width(text_w)
                                                    .desired_rows(1),
                                            );
                                            edit_focused = edit_resp.has_focus();
                                        });
                                },
                            );

                            if enter_send
                                && !is_streaming
                                && (edit_focused
                                    || (can_autofocus && !state.input_text.trim().is_empty()))
                            {
                                if state.input_text.trim().eq_ignore_ascii_case("/claude") {
                                    state.input_text.clear();
                                    action = ChatAction::ToggleClaudeEasterEgg;
                                } else if state.input_text.trim().eq_ignore_ascii_case("/overlord") {
                                    state.input_text.clear();
                                    action = ChatAction::OpenOverlordEasterEgg;
                                } else {
                                    action = ChatAction::SendOrAppend;
                                }
                            }

                            if show_full_tok {
                                ui.allocate_ui_with_layout(
                                    vec2(tok_reserve, target_inner_h),
                                    Layout::right_to_left(Align::Center),
                                    |ui| {
                                        ui.spacing_mut().item_spacing.x = 4.0;
                                        ui.add(icons::svg_image(
                                            Icon::Info,
                                            12.0,
                                            theme::p().text_muted,
                                        ))
                                        .on_hover_text(
                                            "Input draft token count (live quantized via /tokenize when server is ready)",
                                        );
                                        let tok_str = if server_status != ServerStatus::Ready {
                                            "n/a tokens".to_string()
                                        } else if state.last_tokenized_input == state.input_text
                                            && let Some(exact) = state.accurate_input_tokens
                                        {
                                            format!("{exact} tokens")
                                        } else {
                                            format!("~{} tokens", estimate_tokens(&state.input_text))
                                        };
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(tok_str)
                                                    .size(11.0)
                                                    .color(theme::p().text_muted),
                                            )
                                            .truncate(),
                                        );
                                    },
                                );
                            } else if show_short_tok {
                                ui.allocate_ui_with_layout(
                                    vec2(tok_reserve, target_inner_h),
                                    Layout::right_to_left(Align::Center),
                                    |ui| {
                                        let tok_str = if server_status != ServerStatus::Ready {
                                            "n/a".to_string()
                                        } else if state.last_tokenized_input == state.input_text
                                            && let Some(exact) = state.accurate_input_tokens
                                        {
                                            format!("{exact}t")
                                        } else {
                                            format!("~{}t", estimate_tokens(&state.input_text))
                                        };
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(tok_str)
                                                    .size(10.5)
                                                    .color(theme::p().text_muted),
                                            )
                                            .truncate(),
                                        );
                                    },
                                );
                            }
                        },
                    );
                });

            let btn_corner = if theme::is_claude_theme() { 7 } else { 5 };
            ui.allocate_ui_with_layout(
                vec2(send_w, CTRL_H),
                Layout::centered_and_justified(egui::Direction::LeftToRight),
                |ui| {
                    if is_streaming {
                        if icons::icon_text_button(
                            ui,
                            Icon::Stop,
                            "Stop",
                            15.0,
                            12.0,
                            [send_w, CTRL_H],
                            theme::p().accent_red,
                            Stroke::NONE,
                            theme::p().text_on_accent,
                            theme::p().text_on_accent,
                            btn_corner,
                        )
                        .clicked()
                        {
                            action = ChatAction::StopGeneration;
                        }
                    } else {
                        let ready =
                            server_status == ServerStatus::Ready || state.input_role == Role::Assistant;
                        let lbl = match (state.input_role, compact) {
                            (Role::Assistant, true) => "Add",
                            (Role::Assistant, false) => "Append",
                            _ => "Send",
                        };
                        let fill = if ready {
                            theme::p().accent_blue
                        } else {
                            theme::p().bg_input
                        };
                        let stroke = if ready {
                            Stroke::new(1.0, theme::p().accent_blue_hover)
                        } else {
                            Stroke::new(1.0, theme::p().border)
                        };
                        let send_fg = if ready {
                            theme::p().text_on_accent
                        } else {
                            theme::p().text_muted
                        };
                        ui.add_enabled_ui(ready, |ui| {
                            if icons::icon_text_button(
                                ui,
                                Icon::Send,
                                lbl,
                                14.0,
                                12.0,
                                [send_w, CTRL_H],
                                fill,
                                stroke,
                                send_fg,
                                send_fg,
                                btn_corner,
                            )
                            .clicked()
                            {
                                action = ChatAction::SendOrAppend;
                            }
                        });
                    }
                },
            );
            ui.spacing_mut().button_padding = saved_btn_pad;
        },
    );

    action
}

fn render_metrics_strip(ui: &mut Ui, chat: &ChatSession, state: &ChatUiState, comp_w: f32) {
    let last_ai = chat
        .messages
        .iter()
        .rev()
        .find(|m| m.role == Role::Assistant)
        .and_then(|m| m.current());
    let total_toks: usize = estimate_tokens(&chat.system_prompt)
        + chat
            .messages
            .iter()
            .filter_map(|m| m.current())
            .map(|v| estimate_tokens(&v.content) + 4)
            .sum::<usize>();

    let items = [
        (
            if comp_w < 780.0 {
                "ttft:"
            } else {
                "time to first token:"
            },
            last_ai
                .and_then(|v| v.ttft_secs)
                .map(|s| format!("{s:.2}s"))
                .unwrap_or_else(|| "-".into()),
        ),
        (
            "gen t:",
            last_ai
                .and_then(|v| v.gen_secs)
                .map(|s| format!("{s:.2}s"))
                .unwrap_or_else(|| "-".into()),
        ),
        (
            "speed:",
            last_ai
                .and_then(|v| v.tokens_per_sec)
                .map(|s| format!("{s:.2} tok/s"))
                .unwrap_or_else(|| "-".into()),
        ),
        (
            "stop reason:",
            last_ai
                .and_then(|v| v.stop_reason.clone())
                .unwrap_or_else(|| "-".into()),
        ),
        (
            "gpu layers:",
            if chat.load_params.gpu_offload_enabled {
                chat.load_params.n_gpu_layers.to_string()
            } else {
                "0".into()
            },
        ),
        ("cpu threads:", chat.inference_params.n_threads.to_string()),
        ("mlock:", chat.load_params.use_mlock.to_string()),
        (
            "token count:",
            {
                let total_ctx = state
                    .kv_cache_total_tokens
                    .unwrap_or(chat.load_params.n_ctx as usize);
                if let Some(used_kv) = state.kv_cache_used_tokens {
                    format!("{used_kv}/{total_ctx}")
                } else {
                    format!("~{total_toks}/{total_ctx}")
                }
            },
        ),
    ];

    let cols = if comp_w >= 640.0 { 8 } else { 4 };
    let gap = 6.0;
    let cell_w = ((comp_w - gap * (cols as f32 - 1.0)) / cols as f32).max(40.0);

    for chunk in items.chunks(cols) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for (k, v) in chunk {
                ui.allocate_ui_with_layout(
                    vec2(cell_w, 30.0),
                    Layout::top_down(Align::Center),
                    |ui| {
                        ui.set_max_width(cell_w);
                        ui.add(
                            egui::Label::new(
                                RichText::new(*k)
                                    .font(theme::stats_font(11.0))
                                    .color(theme::p().text_muted),
                            )
                            .truncate(),
                        );
                        ui.add(
                            egui::Label::new(
                                RichText::new(v)
                                    .font(theme::stats_font(12.0))
                                    .color(theme::p().text_secondary),
                            )
                            .truncate(),
                        );
                    },
                );
            }
        });
    }
}

fn render_brand_lockup(ui: &mut Ui, avail_w: f32, logo_px: f32, font_sz: f32) {
    let title_font = theme::display_font(font_sz);
    let title_text = if theme::is_claude_theme() {
        "Ollama"
    } else {
        "Orchord"
    };
    let title_w = ui.fonts_mut(|f| {
        f.layout_no_wrap(title_text.to_owned(), title_font.clone(), theme::p().heading_fg)
            .size()
            .x
    });
    let gap_px = 8.0;
    let lockup_w = logo_px + gap_px + title_w + 4.0;
    let side_pad = ((avail_w - lockup_w) * 0.5).max(0.0);
    ui.horizontal(|ui| {
        ui.add_space(side_pad);
        ui.spacing_mut().item_spacing.x = gap_px;
        if theme::is_claude_theme() {
            ui.add(icons::claude_fluffy_logo(logo_px));
        } else {
            ui.add(icons::orchord_logo(logo_px));
        }
        ui.label(
            RichText::new(title_text)
                .font(title_font)
                .color(theme::p().heading_fg),
        );
    });
}

fn render_empty_chat_hints(ui: &mut Ui) {
    let avail_h = ui.available_height();
    let avail_w = ui.available_width().max(120.0);

    if theme::is_claude_theme() {
        ui.add_space(16.0);
        render_brand_lockup(ui, avail_w, 22.0, 19.5);

        let mid_pad = ((avail_h - 330.0) * 0.36).clamp(18.0, 130.0);
        ui.add_space(mid_pad);

        ui.vertical_centered(|ui| {
            ui.add(icons::claude_llama_mascot(84.0));
            ui.add_space(10.0);
            ui.label(
                RichText::new("Prompt a local LLM in a multi-turn conversation")
                    .font(theme::prose_font(14.5, true))
                    .color(theme::p().text_secondary),
            );
            ui.add_space(6.0);
            ui.label(
                RichText::new(
                    "Click USER below to toggle USER / ASSISTANT  ·  Double-click any message to edit",
                )
                .size(11.5)
                .color(theme::p().text_muted),
            );
        });
        return;
    }

    if theme::is_orchord_theme() {
        ui.add_space(16.0);
        render_brand_lockup(ui, avail_w, 22.0, 20.0);

        let mid_pad = ((avail_h - 350.0) * 0.34).clamp(20.0, 130.0);
        ui.add_space(mid_pad);

        ui.vertical_centered(|ui| {
            ui.add(icons::orchord_logo(84.0));
            ui.add_space(12.0);
            ui.label(
                RichText::new("Orchord")
                    .font(theme::display_font(26.0))
                    .color(theme::p().heading_fg),
            );
            ui.add_space(4.0);
            ui.label(
                RichText::new("Local multi-turn studio")
                    .font(theme::prose_font(16.0, true))
                    .color(theme::p().text_secondary),
            );
            ui.add_space(8.0);
            ui.label(
                RichText::new(
                    "Enter to send · Shift+Enter for new line · Double-tap any message to edit",
                )
                .size(11.5)
                .color(theme::p().text_muted),
            );
        });
        return;
    }

    let top_pad = ((avail_h - 380.0) * 0.30).max(12.0);
    ui.add_space(top_pad);

    ui.vertical_centered(|ui| {
        ui.label(
            RichText::new("Chat with a Large Language Model")
                .font(theme::display_font(20.0))
                .color(theme::p().heading_fg),
        );
        ui.add_space(4.0);
        ui.label(
            RichText::new("Prompt a local LLM in a multi-turn chat format")
                .size(12.0)
                .color(theme::p().text_muted),
        );
    });

    ui.add_space(18.0);

    let group_w = (avail_w - 32.0).clamp(avail_w.min(180.0), 590.0);
    let left_pad = ((avail_w - group_w) * 0.5).max(0.0);
    let hints = [
        "Sending messages as USER will trigger inferencing",
        "Config parameters are sticky (auto-save upon changes).",
        "Double click on any message to edit its contents",
        "Click the USER button next to the chat box to toggle between USER and ASSISTANT roles",
        "Sending messages as ASSISTANT will not trigger inferencing",
    ];

    for hint in hints {
        ui.horizontal(|ui| {
            ui.add_space(left_pad);
            Frame::new()
                .fill(theme::p().bg_history)
                .stroke(Stroke::new(1.0, theme::p().border_subtle))
                .corner_radius(4.0)
                .inner_margin(egui::Margin::symmetric(14, 10))
                .show(ui, |ui| {
                    let inner_w = (group_w - 28.0).max(100.0);
                    ui.set_min_width(inner_w);
                    ui.set_max_width(inner_w);
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!("•  {hint}"))
                                .size(12.5)
                                .color(theme::p().text_secondary),
                        )
                        .wrap(),
                    );
                });
        });
        ui.add_space(6.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_model_badge_strips_creator_size_and_quant() {
        assert_eq!(
            compact_model_badge_name(
                "mradermacher/MN-Violet-Lotus-12B-i1-GGUF/MN-Violet-Lotus-12B-i1-Q4_K_M.gguf"
            ),
            "MN-Violet-Lotus"
        );
        assert_eq!(
            compact_model_badge_name("bartowski/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"),
            "Meta-Llama-3.1"
        );
        assert_eq!(
            compact_model_badge_name(
                "C:\\models\\DeepSeek-R1-Distill-Qwen-14B-Q5_K_M.gguf"
            ),
            "DeepSeek-R1-Distill-Qwen"
        );
        assert_eq!(
            compact_model_badge_name(
                "nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q8_0.gguf"
            ),
            "nomic-embed-text-v1.5"
        );
        assert_eq!(
            compact_model_badge_name(
                "mradermacher/MN-Violet-Lotus-12B-i1-GGUF/MN-Violet-Lotus-12B.i1-IQ3_M.gguf"
            ),
            "MN-Violet-Lotus"
        );
    }

    #[test]
    fn double_tap_opens_message_editor_and_enter_vs_shift_enter_behave_correctly() {
        let mut st = ChatUiState::default();
        assert!(!begin_double_tap_edit(&mut st, 7, "hello", false));
        assert!(st.editing_msg.is_none());

        assert!(begin_double_tap_edit(&mut st, 7, "hello world", true));
        assert_eq!(st.editing_msg, Some((7, "hello world".to_string())));
        assert_eq!(st.just_focused_edit_id, Some(7));

        // Shift+Enter should NOT be treated as plain Enter
        let ctx = egui::Context::default();
        let mut shift_enter_raw = egui::RawInput::default();
        shift_enter_raw.events.push(egui::Event::Key {
            key: egui::Key::Enter,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::SHIFT,
        });
        let mut plain_on_shift = true;
        let mut out = ctx.run_ui(shift_enter_raw, |ui| {
            ui.ctx().input_mut(|i| i.modifiers = egui::Modifiers::SHIFT);
            plain_on_shift = ui.input(is_plain_enter);
        });
        out.textures_delta.clear();
        assert!(!plain_on_shift);

        let mut plain_enter_raw = egui::RawInput::default();
        plain_enter_raw.events.push(egui::Event::Key {
            key: egui::Key::Enter,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        let mut plain_on_enter = false;
        let mut out = ctx.run_ui(plain_enter_raw, |ui| {
            ui.ctx().input_mut(|i| i.modifiers = egui::Modifiers::NONE);
            plain_on_enter = ui.input(is_plain_enter);
        });
        out.textures_delta.clear();
        assert!(plain_on_enter);

        // Saving via plain Enter commits edited message
        let mut msg_body = String::from("old");
        let act = apply_edit_key_action(&mut st, 7, &mut msg_body, plain_on_enter, false);
        assert!(matches!(act, ChatAction::SaveChatsDirty));
        assert_eq!(msg_body, "hello world");
        assert!(st.editing_msg.is_none());
    }

    #[test]
    fn composer_autofocus_types_single_char_per_key_and_stays_fast() {
        let ctx = egui::Context::default();
        let mut st = ChatUiState::default();

        // Warm-up frame so layout/memory exist, composer initially unfocused
        let mut out0 = ctx.run_ui(egui::RawInput::default(), |ui| {
            let _ = render_chat_composer(ui, 640.0, ServerStatus::Stopped, false, &mut st);
        });
        out0.textures_delta.clear();
        assert!(ctx.memory(|m| m.focused().is_none()));

        let t0 = std::time::Instant::now();
        let sample = "hello world typing check 123";
        for ch in sample.chars() {
            let mut raw = egui::RawInput::default();
            raw.focused = true;
            raw.events.push(egui::Event::Text(ch.to_string()));
            let mut out = ctx.run_ui(raw, |ui| {
                let _ = render_chat_composer(ui, 640.0, ServerStatus::Stopped, false, &mut st);
            });
            out.textures_delta.clear();
        }
        let elapsed = t0.elapsed();
        assert_eq!(st.input_text, sample, "must type 1 char per key without duplicates or drops");
        assert!(ctx.memory(|m| m.focused().is_some()), "composer should retain focus");
        assert!(elapsed.as_millis() < 250, "28 keystrokes took too long: {elapsed:?}");
    }

    #[test]
    fn thinking_header_click_collapses_and_expands_without_opening_editor() {
        let ctx = egui::Context::default();
        let mut st = ChatUiState::default();
        let mut msg = ChatMessage {
            id: 42,
            role: Role::Assistant,
            versions: vec![crate::types::MessageVersion {
                content: "<think>1. Analyze prompt\n2. Plan tone</think>\nCrisp final answer.".into(),
                reasoning: None,
                attachments: Vec::new(),
                tokens_per_sec: Some(18.0),
                ttft_secs: Some(0.12),
                gen_secs: Some(0.8),
                stop_reason: Some("eosFound".into()),
                created_at: 0,
            }],
            selected_version: 0,
        };

        // Frame 1: lay out expanded message + Thinking box
        let mut act = ChatAction::None;
        let mut out0 = ctx.run_ui(egui::RawInput::default(), |ui| {
            let _ = render_message_surface_and_body(
                ui,
                &mut msg,
                "chat_1",
                0,
                1,
                640.0,
                false,
                OutputRenderMode::Markdown,
                false,
                &mut st,
                &mut act,
            );
        });
        out0.textures_delta.clear();
        assert!(!st.collapsed_thinks.contains(&("chat_1".to_string(), 42)));

        // Click right on the Thinking header bar (near top-left inside bubble padding)
        let click_pos = egui::pos2(80.0, 24.0);
        for pressed in [true, false] {
            let mut raw = egui::RawInput::default();
            raw.events.push(egui::Event::PointerMoved(click_pos));
            raw.events.push(egui::Event::PointerButton {
                pos: click_pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            });
            let mut out = ctx.run_ui(raw, |ui| {
                let _ = render_message_surface_and_body(
                    ui,
                    &mut msg,
                    "chat_1",
                    0,
                    1,
                    640.0,
                    false,
                    OutputRenderMode::Markdown,
                    false,
                    &mut st,
                    &mut act,
                );
            });
            out.textures_delta.clear();
        }
        assert!(
            st.collapsed_thinks.contains(&("chat_1".to_string(), 42)),
            "Single click on Thinking header must minimize the thinking block"
        );
        assert!(st.editing_msg.is_none(), "Minimizing Thinking must not open inline editor");
    }

    #[test]
    fn magnetic_depth_slider_drags_smoothly_across_all_7_stages_without_oscillation() {
        let ctx = egui::Context::default();
        let mut depth = ResponseDepthLevel::Minimal;
        let mut slider_rect = egui::Rect::NOTHING;

        let mut out0 = ctx.run_ui(egui::RawInput::default(), |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                let r0 = ui.cursor().min;
                let _ = render_magnetic_depth_slider_ex(ui, &mut depth, true, 210.0);
                slider_rect = egui::Rect::from_min_size(r0, vec2(210.0, 22.0));
            });
        });
        out0.textures_delta.clear();

        let left_x = slider_rect.left() + 10.0;
        let span = (slider_rect.width() - 20.0).max(1.0);
        let cy = slider_rect.center().y;

        for target in 0..7u8 {
            let px = left_x + span * (target as f32 / 6.0);
            let mut input = egui::RawInput::default();
            input.events.push(egui::Event::PointerMoved(egui::pos2(px, cy)));
            if target == 0 {
                input.events.push(egui::Event::PointerButton {
                    pos: egui::pos2(px, cy),
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                });
            }
            let mut out = ctx.run_ui(input, |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    let _ = render_magnetic_depth_slider_ex(ui, &mut depth, true, 210.0);
                });
            });
            out.textures_delta.clear();
            assert_eq!(
                depth.index(),
                target,
                "expected magnetic snap to stage {target}"
            );
        }
    }
}
