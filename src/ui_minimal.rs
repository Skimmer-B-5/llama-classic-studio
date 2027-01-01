//! Separate Minimal Material 3 ("Decluttered") Chat UI mode for Orchord.
//!
//! Built following Material Design 3 tonal surface hierarchy (no glass/glow/gradient clutter)
//! and inspired by the user's decluttered Orchord chat mockup. Dynamically adapts to both
//! Light (Orchord Light / Paper) and Dark themes, virtualizes large chat & message lists,
//! and keeps KV Engine & Response Depth cleanly inside Quick Tinker.

use crate::icons::{self, Icon};
use crate::markdown::render_message_body_styled;
use crate::server::{estimate_tokens, extract_think_blocks, ServerStatus};
use crate::theme;
use crate::types::*;
use crate::ui_chat::{
    attach_image_from_path, compact_model_badge_name, render_magnetic_depth_slider_ex, ChatAction,
    ChatUiState,
};
use egui::{
    vec2, Align, Color32, Frame, Layout, Margin, RichText, ScrollArea, Stroke, TextEdit, Ui,
};
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct M3Palette {
    surface: Color32,
    surface_low: Color32,
    surface_container: Color32,
    surface_high: Color32,
    surface_highest: Color32,
    primary_container: Color32,
    on_primary_container: Color32,
    on_surface: Color32,
    on_surface_var: Color32,
    outline_var: Color32,
    ok_dot: Color32,
    danger_bg: Color32,
    danger_fg: Color32,
}

impl M3Palette {
    fn from_active_theme() -> Self {
        let pal = theme::p();
        if pal.is_dark {
            Self {
                surface: Color32::from_rgb(19, 18, 23),            // #131217 outer chrome
                surface_low: Color32::from_rgb(24, 23, 29),        // #18171D reading canvas
                surface_container: Color32::from_rgb(31, 30, 37),  // #1F1E25 drawer / cards
                surface_high: Color32::from_rgb(37, 36, 43),       // #25242B composer / user bubble
                surface_highest: Color32::from_rgb(47, 45, 56),    // #2F2D38 active pill
                primary_container: Color32::from_rgb(208, 188, 255), // #D0BCFF lavender CTA
                on_primary_container: Color32::from_rgb(33, 0, 93),  // #21005D high-contrast ink
                on_surface: Color32::from_rgb(230, 225, 229),      // #E6E1E5 primary text
                on_surface_var: Color32::from_rgb(171, 166, 180),  // #ABA6B4 muted metadata
                outline_var: Color32::from_rgb(56, 54, 66),        // #383642 subtle separator
                ok_dot: Color32::from_rgb(125, 216, 125),          // #7DD87D loaded model dot
                danger_bg: Color32::from_rgb(76, 28, 34),
                danger_fg: Color32::from_rgb(255, 180, 171),
            }
        } else {
            // Material Design 3 Light tonal palette matching Paper / OrchordLight ink & warmth
            Self {
                surface: Color32::from_rgb(244, 242, 236),         // #F4F2EC outer chrome
                surface_low: Color32::from_rgb(253, 252, 249),     // #FDFCF9 reading canvas
                surface_container: Color32::from_rgb(239, 236, 229), // #EFECE5 drawer / think card
                surface_high: Color32::from_rgb(233, 229, 221),    // #E9E5DD composer / user bubble
                surface_highest: Color32::from_rgb(221, 216, 206), // #DDD8CE active pill
                primary_container: pal.accent_blue,
                on_primary_container: pal.text_on_accent,
                on_surface: Color32::from_rgb(26, 25, 24),         // #1A1918 crisp ink
                on_surface_var: Color32::from_rgb(94, 90, 84),     // #5E5A54 muted ink (>= 5.8:1)
                outline_var: Color32::from_rgb(206, 201, 191),     // #CEC9BF subtle separator
                ok_dot: pal.accent_green,
                danger_bg: pal.accent_red_bg,
                danger_fg: pal.accent_red,
            }
        }
    }
}

pub enum MinimalAction {
    None,
    Chat(ChatAction),
    Navigate(NavTab),
    OpenSearchModal,
    OpenDownloads,
    LoadModel(LocalModelInfo),
    UnloadModel,
    ToggleThinking(bool),
    SwitchToClassicUi,
}

#[allow(clippy::too_many_arguments)]
pub fn render_minimal_material_chat(
    ui: &mut Ui,
    chats: &mut [ChatSession],
    active_idx: usize,
    story_folders: &[StoryFolder],
    summaries: &HashMap<String, ConversationSummaryRecord>,
    local_models: &[LocalModelInfo],
    loaded_path: &str,
    loaded_name: &str,
    srv_status: ServerStatus,
    srv_err: Option<&str>,
    loading_stage: Option<&str>,
    toast_msg: Option<&str>,
    is_streaming: bool,
    render_mode: OutputRenderMode,
    state: &mut ChatUiState,
    _quick_rewrites: &[CustomRewritePreset],
) -> MinimalAction {
    let mut out = MinimalAction::None;
    let m3 = M3Palette::from_active_theme();
    let active_chat_id = chats
        .get(active_idx)
        .map(|c| c.id.clone())
        .unwrap_or_default();
    let _ = summaries; // Keep sidebar strictly names-only without summary tags

    // Prevent narrow viewports from crushing the reading column when both drawers are open.
    let viewport_w = ui.ctx().content_rect().width();
    if viewport_w < 1100.0 && state.minimal_tinker_open && state.minimal_sidebar_open {
        state.minimal_sidebar_open = false;
    }

    // 1. Left Decluttered Material 3 Sidebar (collapsible, virtualized for 500+ chats)
    if state.minimal_sidebar_open {
        egui::Panel::left("minimal_m3_sidebar")
            .exact_size(248.0)
            .resizable(false)
            .frame(
                Frame::new()
                    .fill(m3.surface)
                    .stroke(Stroke::new(1.0, m3.outline_var.gamma_multiply(0.65)))
                    .inner_margin(Margin::symmetric(12, 12)),
            )
            .show(ui, |ui| {
                let sb_w = ui.available_width();

                // Dominant top CTA: "+ New chat" (M3 Primary Container pill)
                let new_btn = egui::Button::new(
                    RichText::new("+  New chat")
                        .size(13.5)
                        .strong()
                        .color(m3.on_primary_container),
                )
                .fill(m3.primary_container)
                .stroke(Stroke::NONE)
                .corner_radius(16.0);
                if ui.add_sized([sb_w, 42.0], new_btn).clicked() {
                    out = MinimalAction::Chat(ChatAction::NewChat);
                }

                ui.add_space(10.0);

                // Quiet navigation rows: Search, New folder, More
                let nav_row = |ui: &mut Ui, icon: Icon, label: &str| -> egui::Response {
                    icons::icon_text_button(
                        ui,
                        icon,
                        label,
                        15.0,
                        13.0,
                        [sb_w, 32.0],
                        Color32::TRANSPARENT,
                        Stroke::NONE,
                        m3.on_surface,
                        m3.on_surface_var,
                        10,
                    )
                };

                if nav_row(ui, Icon::Search, "Search")
                    .on_hover_text("Search all chats & summaries (Ctrl+K)")
                    .clicked()
                {
                    out = MinimalAction::OpenSearchModal;
                }
                if nav_row(ui, Icon::Add, "New folder")
                    .on_hover_text("Create a new story folder")
                    .clicked()
                {
                    let next_num = story_folders.len() + 1;
                    out = MinimalAction::Chat(ChatAction::CreateStoryFolder(format!(
                        "Folder {next_num}"
                    )));
                }

                let more_resp = nav_row(ui, Icon::Tune, "More")
                    .on_hover_text("Open Home, Her, Mobile Remote, My Models, Settings, or Classic UI");
                egui::Popup::menu(&more_resp)
                    .width(218.0)
                    .gap(4.0)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .frame(
                        Frame::new()
                            .fill(m3.surface_high)
                            .stroke(Stroke::new(1.0, m3.outline_var))
                            .corner_radius(12.0)
                            .inner_margin(6),
                    )
                    .show(|ui| {
                        for (tab, lbl) in [
                            (NavTab::Home, "Home & Discovery"),
                            (NavTab::Her, "Her — Autonomous Mind"),
                            (NavTab::MobileRemote, "Mobile Remote"),
                            (NavTab::MyModels, "My Models"),
                            (NavTab::Search, "Discover Hugging Face"),
                            (NavTab::LocalServer, "Local Server & Logs"),
                            (NavTab::Stats, "Stats"),
                            (NavTab::Settings, "App Settings"),
                        ] {
                            if ui
                                .add_sized(
                                    [ui.available_width(), 30.0],
                                    egui::Button::new(
                                        RichText::new(lbl).size(12.5).color(m3.on_surface),
                                    )
                                    .fill(Color32::TRANSPARENT)
                                    .stroke(Stroke::NONE)
                                    .corner_radius(8.0),
                                )
                                .clicked()
                            {
                                out = MinimalAction::Navigate(tab);
                                ui.close();
                            }
                        }
                        ui.separator();
                        if ui
                            .add_sized(
                                [ui.available_width(), 30.0],
                                egui::Button::new(
                                    RichText::new("Switch to Classic Studio UI")
                                        .size(12.5)
                                        .strong()
                                        .color(m3.primary_container),
                                )
                                .fill(Color32::TRANSPARENT)
                                .stroke(Stroke::NONE)
                                .corner_radius(8.0),
                            )
                            .clicked()
                        {
                            out = MinimalAction::SwitchToClassicUi;
                            ui.close();
                        }
                    });

                ui.add_space(10.0);
                ui.label(RichText::new("Chats").size(11.5).color(m3.on_surface_var));
                ui.add_space(6.0);

                // Reserve exact bottom height for "Model downloads" CTA pill
                let total_list_h = (ui.available_height() - 56.0).max(80.0);

                // Render folders cleanly in their own compact section if present
                let folder_section_h = if story_folders.is_empty() {
                    0.0
                } else {
                    (total_list_h * 0.38).clamp(72.0, 220.0)
                };
                if !story_folders.is_empty() {
                    ScrollArea::vertical()
                        .id_salt("minimal_m3_folders_list")
                        .max_height(folder_section_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 3.0;
                            let inner_w = ui.available_width();
                            for folder in story_folders {
                                let count = chats
                                    .iter()
                                    .filter(|c| {
                                        c.story_folder_id.as_deref() == Some(folder.id.as_str())
                                    })
                                    .count();
                                let f_resp = ui.allocate_ui_with_layout(
                                    vec2(inner_w, 28.0),
                                    Layout::right_to_left(Align::Center),
                                    |ui| {
                                        if icons::subtle_icon_button(
                                            ui,
                                            Icon::Delete,
                                            11.5,
                                            m3.on_surface_var,
                                            "Delete folder (keeps chats)",
                                        )
                                        .clicked()
                                        {
                                            out = MinimalAction::Chat(
                                                ChatAction::DeleteStoryFolder(folder.id.clone()),
                                            );
                                        }
                                        ui.label(
                                            RichText::new(format!("{count}"))
                                                .size(11.0)
                                                .color(m3.on_surface_var),
                                        );
                                        ui.add_space(4.0);
                                        let left_w = ui.available_width().max(40.0);
                                        ui.allocate_ui_with_layout(
                                            vec2(left_w, 26.0),
                                            Layout::left_to_right(Align::Center),
                                            |ui| {
                                                ui.set_max_width(left_w);
                                                ui.set_clip_rect(
                                                    ui.max_rect().intersect(ui.clip_rect()),
                                                );
                                                let chev = if folder.collapsed {
                                                    Icon::ChevronRight
                                                } else {
                                                    Icon::ChevronDown
                                                };
                                                ui.add(icons::svg_image(
                                                    chev,
                                                    13.0,
                                                    m3.on_surface_var,
                                                ));
                                                ui.add_space(4.0);
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(&folder.name)
                                                            .size(12.0)
                                                            .color(m3.on_surface_var),
                                                    )
                                                    .truncate()
                                                    .sense(egui::Sense::click()),
                                                )
                                            },
                                        )
                                        .inner
                                    },
                                );
                                if f_resp.inner.clicked() {
                                    out = MinimalAction::Chat(ChatAction::ToggleStoryFolder(
                                        folder.id.clone(),
                                    ));
                                }
                                if !folder.collapsed {
                                    for c in chats.iter().filter(|c| {
                                        c.story_folder_id.as_deref() == Some(folder.id.as_str())
                                    }) {
                                        let row_act = render_minimal_chat_row(
                                            ui,
                                            c,
                                            c.id == active_chat_id,
                                            true,
                                            &m3,
                                        );
                                        if !matches!(row_act, ChatAction::None) {
                                            out = MinimalAction::Chat(row_act);
                                        }
                                    }
                                }
                            }
                        });
                    ui.add_space(6.0);
                }

                // Virtualized ungrouped chats (O(visible) instead of O(500)!)
                let unfoldered_indices: Vec<usize> = chats
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.story_folder_id.is_none())
                    .map(|(i, _)| i)
                    .collect();
                let unfoldered_h = (ui.available_height() - 56.0).max(80.0);
                ScrollArea::vertical()
                    .id_salt("minimal_m3_chats_list")
                    .max_height(unfoldered_h)
                    .auto_shrink([false, false])
                    .show_rows(ui, 34.0, unfoldered_indices.len(), |ui, row_range| {
                        ui.spacing_mut().item_spacing.y = 3.0;
                        for row_i in row_range {
                            let c = &chats[unfoldered_indices[row_i]];
                            let row_act =
                                render_minimal_chat_row(ui, c, c.id == active_chat_id, false, &m3);
                            if !matches!(row_act, ChatAction::None) {
                                out = MinimalAction::Chat(row_act);
                            }
                        }
                    });

                ui.with_layout(Layout::bottom_up(Align::Center), |ui| {
                    let dl_btn = egui::Button::new(
                        RichText::new("Model downloads")
                            .size(13.0)
                            .strong()
                            .color(m3.on_primary_container),
                    )
                    .fill(m3.primary_container)
                    .stroke(Stroke::NONE)
                    .corner_radius(16.0);
                    if ui
                        .add_sized([sb_w, 42.0], dl_btn)
                        .on_hover_text("Open model downloads drawer")
                        .clicked()
                    {
                        out = MinimalAction::OpenDownloads;
                    }
                });
            });
    }

    // 2. Collapsible Right-Side "Quick Tinker" Drawer (closed by default; KV Engine & Depth live here)
    if state.minimal_tinker_open
        && let Some(chat) = chats.get_mut(active_idx)
    {
        egui::Panel::right("minimal_m3_tinker_drawer")
            .exact_size(312.0)
            .resizable(false)
            .frame(
                Frame::new()
                    .fill(m3.surface_container)
                    .stroke(Stroke::new(1.0, m3.outline_var))
                    .inner_margin(Margin::symmetric(14, 14)),
            )
            .show(ui, |ui| {
                let mut dirty = false;
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Quick Tinker")
                            .size(15.0)
                            .strong()
                            .color(m3.on_surface),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if icons::subtle_icon_button(
                            ui,
                            Icon::Close,
                            15.0,
                            m3.on_surface_var,
                            "Close Quick Tinker",
                        )
                        .clicked()
                        {
                            state.minimal_tinker_open = false;
                        }
                    });
                });
                ui.add_space(10.0);

                ScrollArea::vertical()
                    .id_salt("minimal_tinker_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 10.0;

                        // (a) Mutually Exclusive KV Cache Engine
                        Frame::new()
                            .fill(m3.surface_high)
                            .corner_radius(14.0)
                            .inner_margin(12.0)
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new("KV Cache Engine")
                                        .size(12.0)
                                        .strong()
                                        .color(m3.on_surface),
                                );
                                ui.add_space(6.0);
                                let is_std =
                                    chat.load_params.kv_cache_mode == KvCacheMode::Standard;
                                let is_hkv =
                                    chat.load_params.kv_cache_mode == KvCacheMode::HorizonKv;
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 6.0;
                                    if m3_segment_pill(ui, "Standard KV", is_std, &m3).clicked()
                                        && !is_std
                                    {
                                        chat.load_params.kv_cache_mode = KvCacheMode::Standard;
                                        if chat.load_params.n_ctx > 32768 {
                                            chat.load_params.n_ctx = 8192;
                                        }
                                        dirty = true;
                                    }
                                    if m3_segment_pill(ui, "HorizonKV · Rust", is_hkv, &m3)
                                        .clicked()
                                        && !is_hkv
                                    {
                                        chat.load_params.kv_cache_mode = KvCacheMode::HorizonKv;
                                        chat.load_params.flash_attn = FlashAttnMode::On;
                                        if matches!(
                                            chat.load_params.cache_type_k,
                                            KvCacheType::F16 | KvCacheType::F32
                                        ) {
                                            chat.load_params.cache_type_k = KvCacheType::Q8_0;
                                        }
                                        if matches!(
                                            chat.load_params.cache_type_v,
                                            KvCacheType::F16 | KvCacheType::F32
                                        ) {
                                            chat.load_params.cache_type_v = KvCacheType::Q8_0;
                                        }
                                        if chat.load_params.n_ctx <= 8192 {
                                            chat.load_params.n_ctx = 65536;
                                        }
                                        dirty = true;
                                    }
                                });

                                if is_hkv {
                                    ui.add_space(6.0);
                                    let mb = crate::server::hkv_disk_cache_bytes() as f64
                                        / (1024.0 * 1024.0);
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(format!("O(1) VRAM · Disk: {mb:.1} MiB"))
                                                .size(11.0)
                                                .color(m3.on_surface_var),
                                        );
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            if ui.small_button("Clear").clicked() {
                                                out = MinimalAction::Chat(
                                                    ChatAction::ClearHkvDiskCache,
                                                );
                                            }
                                        });
                                    });
                                }

                                if !loaded_path.is_empty() {
                                    ui.add_space(6.0);
                                    if ui
                                        .add_sized(
                                            [ui.available_width(), 30.0],
                                            egui::Button::new(
                                                RichText::new("Apply & Reload Model")
                                                    .size(12.0)
                                                    .strong()
                                                    .color(m3.on_primary_container),
                                            )
                                            .fill(m3.primary_container)
                                            .stroke(Stroke::NONE)
                                            .corner_radius(10.0),
                                        )
                                        .clicked()
                                    {
                                        out = MinimalAction::Chat(
                                            ChatAction::ReloadWithCurrentModel,
                                        );
                                    }
                                }
                            });

                        // (b) 7-Stage Magnetic Response Depth Slider
                        Frame::new()
                            .fill(m3.surface_high)
                            .corner_radius(14.0)
                            .inner_margin(12.0)
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("Response Depth")
                                            .size(12.0)
                                            .strong()
                                            .color(m3.on_surface),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(
                                            RichText::new(
                                                chat.inference_params.response_depth.label(),
                                            )
                                            .size(11.5)
                                            .strong()
                                            .color(m3.on_surface),
                                        );
                                    });
                                });
                                ui.add_space(4.0);
                                let w = ui.available_width();
                                let (ch, co) = render_magnetic_depth_slider_ex(
                                    ui,
                                    &mut chat.inference_params.response_depth,
                                    false,
                                    w,
                                );
                                if ch || co {
                                    dirty = true;
                                }
                                ui.label(
                                    RichText::new(format!(
                                        "{} · prompt-guided",
                                        chat.inference_params.response_depth.target_hint()
                                    ))
                                    .size(10.5)
                                    .color(m3.on_surface_var),
                                );
                            });

                        // (c) Essential Tinkering Parameters ONLY (validated ranges)
                        Frame::new()
                            .fill(m3.surface_high)
                            .corner_radius(14.0)
                            .inner_margin(12.0)
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new("Essentials")
                                        .size(12.0)
                                        .strong()
                                        .color(m3.on_surface),
                                );
                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("Context Length")
                                            .size(12.0)
                                            .color(m3.on_surface),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        dirty |= ui
                                            .add_sized(
                                                [74.0, 24.0],
                                                egui::DragValue::new(&mut chat.load_params.n_ctx)
                                                    .range(512..=524_288)
                                                    .speed(512),
                                            )
                                            .changed();
                                    });
                                });
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("GPU Layers")
                                            .size(12.0)
                                            .color(m3.on_surface),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        dirty |= ui
                                            .add_sized(
                                                [74.0, 24.0],
                                                egui::DragValue::new(
                                                    &mut chat.load_params.n_gpu_layers,
                                                )
                                                .range(0..=999),
                                            )
                                            .changed();
                                    });
                                });
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("Temperature")
                                            .size(12.0)
                                            .color(m3.on_surface),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        dirty |= ui
                                            .add_sized(
                                                [74.0, 24.0],
                                                egui::DragValue::new(
                                                    &mut chat.inference_params.temp,
                                                )
                                                .speed(0.02)
                                                .range(0.0..=2.0)
                                                .max_decimals(2),
                                            )
                                            .changed();
                                    });
                                });
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("Max Tokens")
                                            .size(12.0)
                                            .color(m3.on_surface),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        dirty |= ui
                                            .add_sized(
                                                [74.0, 24.0],
                                                egui::DragValue::new(
                                                    &mut chat.inference_params.n_predict,
                                                )
                                                .range(-1..=131_072)
                                                .speed(64),
                                            )
                                            .changed();
                                    });
                                });
                                if chat.inference_params.thinking_enabled {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new("Think Budget")
                                                .size(12.0)
                                                .color(m3.on_surface),
                                        );
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            dirty |= ui
                                                .add_sized(
                                                    [74.0, 24.0],
                                                    egui::DragValue::new(
                                                        &mut chat.inference_params.reasoning_budget,
                                                    )
                                                    .speed(32)
                                                    .range(0..=2048),
                                                )
                                                .changed();
                                        });
                                    });
                                }
                            });

                        // (d) System Prompt (compact)
                        Frame::new()
                            .fill(m3.surface_high)
                            .corner_radius(14.0)
                            .inner_margin(12.0)
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new("System Prompt / Role")
                                        .size(12.0)
                                        .strong()
                                        .color(m3.on_surface),
                                );
                                ui.add_space(4.0);
                                if ui
                                    .add(
                                        TextEdit::multiline(&mut chat.system_prompt)
                                            .desired_rows(5)
                                            .desired_width(f32::INFINITY),
                                    )
                                    .changed()
                                {
                                    dirty = true;
                                }
                            });

                        // (e) Return to Classic UI
                        if ui
                            .add_sized(
                                [ui.available_width(), 32.0],
                                egui::Button::new(
                                    RichText::new("Switch back to Classic Studio UI")
                                        .size(12.0)
                                        .color(m3.on_surface_var),
                                )
                                .fill(m3.surface_high)
                                .stroke(Stroke::new(1.0, m3.outline_var))
                                .corner_radius(10.0),
                            )
                            .clicked()
                        {
                            out = MinimalAction::SwitchToClassicUi;
                        }
                    });

                if dirty && matches!(out, MinimalAction::None) {
                    out = MinimalAction::Chat(ChatAction::SaveChatsDirty);
                }
            });
    }

    // 3. Central Decluttered Canvas (Quiet Header + Optional Status Banner + Rounded Reading Card + Floating M3 Composer)
    egui::CentralPanel::default()
        .frame(
            Frame::new()
                .fill(m3.surface)
                .inner_margin(Margin::symmetric(16, 10)),
        )
        .show(ui, |ui| {
            let Some(chat) = chats.get_mut(active_idx) else {
                return;
            };
            let full_w = ui.available_width().max(320.0);

            // Quiet Top Header Bar (exact single-row alignment)
            ui.allocate_ui_with_layout(
                vec2(full_w, 34.0),
                Layout::left_to_right(Align::Center),
                |ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    if icons::subtle_icon_button(
                        ui,
                        Icon::DockLeft,
                        16.0,
                        m3.on_surface_var,
                        "Toggle chats sidebar",
                    )
                    .clicked()
                    {
                        state.minimal_sidebar_open = !state.minimal_sidebar_open;
                    }

                    let (dot_col, dot_tip) = match srv_status {
                        ServerStatus::Ready => (m3.ok_dot, "Model server ready"),
                        ServerStatus::Starting => (
                            theme::p().accent_amber,
                            loading_stage.unwrap_or("Loading model..."),
                        ),
                        ServerStatus::Error => (
                            theme::p().accent_red,
                            srv_err.unwrap_or("Model server error"),
                        ),
                        ServerStatus::Stopped => (m3.on_surface_var, "No model loaded"),
                    };
                    let (dot_r, dot_resp) =
                        ui.allocate_exact_size(vec2(10.0, 10.0), egui::Sense::hover());
                    ui.painter().circle_filled(dot_r.center(), 4.5, dot_col);
                    dot_resp.on_hover_text(dot_tip);

                    let model_lbl = if loaded_name.is_empty() {
                        "Select a model".to_string()
                    } else {
                        compact_model_badge_name(loaded_name)
                    };
                    egui::ComboBox::from_id_salt("minimal_m3_model_picker")
                        .selected_text(
                            RichText::new(model_lbl)
                                .size(13.5)
                                .strong()
                                .color(m3.on_surface),
                        )
                        .width(230.0)
                        .show_ui(ui, |ui| {
                            for m in local_models
                                .iter()
                                .filter(|m| !m.is_mmproj && !m.is_embedding)
                            {
                                let sel = m.path == loaded_path;
                                if ui
                                    .selectable_label(sel, compact_model_badge_name(&m.display_name))
                                    .on_hover_text(&m.display_name)
                                    .clicked()
                                {
                                    out = MinimalAction::LoadModel(m.clone());
                                }
                            }
                        });

                    if !loaded_path.is_empty()
                        && icons::subtle_icon_button(
                            ui,
                            Icon::Eject,
                            15.0,
                            m3.on_surface_var,
                            "Unload model & clear HKV session cache",
                        )
                        .clicked()
                    {
                        out = MinimalAction::UnloadModel;
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 10.0;
                        if icons::subtle_icon_button(
                            ui,
                            Icon::Settings,
                            16.0,
                            if state.minimal_tinker_open {
                                m3.primary_container
                            } else {
                                m3.on_surface_var
                            },
                            "Quick Tinker (KV Engine, Response Depth, Essentials)",
                        )
                        .clicked()
                        {
                            state.minimal_tinker_open = !state.minimal_tinker_open;
                        }
                        if icons::subtle_icon_button(
                            ui,
                            Icon::DockRight,
                            15.5,
                            m3.on_surface_var,
                            "Switch to Classic Studio UI",
                        )
                        .clicked()
                        {
                            out = MinimalAction::SwitchToClassicUi;
                        }
                        if icons::subtle_icon_button(
                            ui,
                            Icon::Home,
                            15.5,
                            m3.on_surface_var,
                            "Home & Discovery",
                        )
                        .clicked()
                        {
                            out = MinimalAction::Navigate(NavTab::Home);
                        }
                        if icons::subtle_icon_button(
                            ui,
                            Icon::Stats,
                            15.5,
                            m3.on_surface_var,
                            "Usage & Stats",
                        )
                        .clicked()
                        {
                            out = MinimalAction::Navigate(NavTab::Stats);
                        }
                        // Paper icon for Summary (no bright yellow button)
                        if icons::subtle_icon_button(
                            ui,
                            Icon::Description,
                            16.0,
                            m3.on_surface_var,
                            "Summarize conversation",
                        )
                        .clicked()
                        {
                            out = MinimalAction::Chat(ChatAction::OpenSummarizeModal);
                        }
                    });
                },
            );

            // Visible status banner for errors, model loading stages, or active toasts
            let banner: Option<(Color32, Color32, String)> = if let Some(err) = srv_err
                .filter(|e| !e.trim().is_empty() && srv_status == ServerStatus::Error)
            {
                Some((m3.danger_bg, m3.danger_fg, format!("Server error: {err}")))
            } else if srv_status == ServerStatus::Starting {
                Some((
                    m3.surface_high,
                    m3.on_surface,
                    loading_stage
                        .map(|s| format!("Loading model: {s}"))
                        .unwrap_or_else(|| "Loading model...".to_string()),
                ))
            } else {
                toast_msg.map(|t| (m3.surface_high, m3.on_surface, t.to_string()))
            };

            let banner_reserve = if banner.is_some() { 34.0 } else { 0.0 };
            if let Some((bg, fg, txt)) = banner {
                ui.add_space(4.0);
                Frame::new()
                    .fill(bg)
                    .stroke(Stroke::new(1.0, m3.outline_var))
                    .corner_radius(10.0)
                    .inner_margin(Margin::symmetric(12, 5))
                    .show(ui, |ui| {
                        ui.set_width((full_w - 24.0).max(200.0));
                        ui.add(
                            egui::Label::new(RichText::new(txt).size(11.5).color(fg)).truncate(),
                        );
                    });
            }

            ui.add_space(8.0);

            let col_w = (full_w - 64.0).clamp(320.0, 720.0);
            let col_pad = ((full_w - col_w) * 0.5).max(0.0);
            let rewrite_reserve = if state.rewrite_target_msg_id.is_some() {
                50.0
            } else {
                0.0
            };
            let attach_reserve = if state.pending_attachments.is_empty() {
                0.0
            } else {
                32.0
            };
            let composer_and_footer_h = 166.0 + rewrite_reserve + attach_reserve;
            let canvas_outer_h =
                (ui.available_height() - composer_and_footer_h - banner_reserve).max(160.0);
            let canvas_inner_h = (canvas_outer_h - 32.0).max(120.0);

            // Height cache key for message virtualization
            let cache_key = (
                chat.id.clone(),
                col_w.round() as u32,
                (theme::chat_prose_size() * 10.0).round() as u32,
                (theme::chat_line_height() * 100.0).round() as u32,
                render_mode as u8,
            );
            if state.msg_height_cache_key != cache_key {
                state.msg_height_cache_key = cache_key;
                state.msg_heights.clear();
            }

            // Rounded M3 Reading Canvas (20px radius, viewport-virtualized messages)
            Frame::new()
                .fill(m3.surface_low)
                .stroke(Stroke::new(1.0, m3.outline_var.gamma_multiply(0.45)))
                .corner_radius(20.0)
                .inner_margin(Margin::symmetric(0, 16))
                .show(ui, |ui| {
                    ui.set_min_size(vec2(full_w, canvas_inner_h));
                    ui.set_max_size(vec2(full_w, canvas_inner_h));

                    let first_visit = state.visited_chat_scroll_ids.insert(chat.id.clone());
                    ScrollArea::vertical()
                        .id_salt(("minimal_chat_scroll", chat.id.as_str()))
                        .auto_shrink([false, false])
                        .stick_to_bottom(first_visit || is_streaming || state.scroll_to_bottom)
                        .show_viewport(ui, |ui, viewport| {
                            if state.middle_scroll_delta_y.abs() > 0.001 {
                                ui.scroll_with_delta_animation(
                                    vec2(0.0, state.middle_scroll_delta_y),
                                    egui::style::ScrollAnimation::none(),
                                );
                                state.middle_scroll_delta_y = 0.0;
                            }
                            ui.set_width(full_w);
                            if chat.messages.is_empty() {
                                ui.add_space((canvas_inner_h * 0.34).max(32.0));
                                ui.vertical_centered(|ui| {
                                    ui.label(
                                        RichText::new("Orchord")
                                            .font(theme::display_font(28.0))
                                            .color(m3.on_surface),
                                    );
                                    ui.add_space(6.0);
                                    ui.label(
                                        RichText::new(
                                            "Decluttered Material 3 chat · Open Quick Tinker for Depth & KV controls.",
                                        )
                                        .size(13.0)
                                        .color(m3.on_surface_var),
                                    );
                                });
                            } else {
                                let total = chat.messages.len();
                                let mut edit_commit: Option<(u64, String)> = None;
                                let mut version_change: Option<(u64, usize)> = None;
                                let prose_sz = theme::chat_prose_size().clamp(13.5, 22.0);
                                let overscan = 380.0_f32;
                                let vis_top = (viewport.min.y - overscan).max(0.0);
                                let vis_bot = viewport.max.y + overscan;
                                let target_scroll_id = state.scroll_to_msg_id;
                                let mut cursor_y = 0.0_f32;

                                for (idx, msg) in chat.messages.iter().enumerate() {
                                    let is_last = idx + 1 == total;
                                    let Some(ver) = msg.current() else { continue };
                                    let h_key = (msg.id, msg.selected_version);
                                    let is_editing = state
                                        .editing_msg
                                        .as_ref()
                                        .is_some_and(|(id, _)| *id == msg.id);
                                    let must_render = is_last
                                        || is_editing
                                        || target_scroll_id == Some(msg.id);

                                    let est_h = state.msg_heights.get(&h_key).copied().unwrap_or_else(|| {
                                        let lines = ((ver.content.len() as f32 / (col_w / 8.5).max(30.0))
                                            .ceil()
                                            + ver.content.matches('\n').count() as f32)
                                            .max(1.0);
                                        (lines * (prose_sz * 1.45) + 46.0).clamp(62.0, 900.0)
                                    });

                                    if !must_render
                                        && (cursor_y + est_h < vis_top || cursor_y > vis_bot)
                                    {
                                        ui.allocate_space(vec2(full_w, est_h));
                                        cursor_y += est_h;
                                        continue;
                                    }

                                    let row_start_y = ui.cursor().top();
                                    let is_highlighted = state.highlight_msg_id == Some(msg.id);

                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 0.0;
                                        ui.add_space(col_pad);
                                        ui.allocate_ui_with_layout(
                                            vec2(col_w, 0.0),
                                            Layout::top_down(Align::LEFT),
                                            |ui| {
                                                ui.set_width(col_w);
                                                ui.set_max_width(col_w);

                                                if is_editing {
                                                    let mut cancel_edit = false;
                                                    if let Some((_, ref mut buf)) = state.editing_msg {
                                                        ui.add(
                                                            TextEdit::multiline(buf)
                                                                .desired_width(col_w)
                                                                .desired_rows(4),
                                                        );
                                                        ui.add_space(4.0);
                                                        ui.horizontal(|ui| {
                                                            if ui.button("Save").clicked() {
                                                                edit_commit =
                                                                    Some((msg.id, buf.clone()));
                                                            }
                                                            if ui.button("Cancel").clicked()
                                                                || ui.input(|i| {
                                                                    i.key_pressed(egui::Key::Escape)
                                                                })
                                                            {
                                                                cancel_edit = true;
                                                            }
                                                        });
                                                    }
                                                    if cancel_edit {
                                                        state.editing_msg = None;
                                                    }
                                                } else if msg.role == Role::User {
                                                    let max_bubble_w = (col_w * 0.78).max(200.0);
                                                    let bubble_stroke = if is_highlighted {
                                                        Stroke::new(1.5, m3.primary_container)
                                                    } else {
                                                        Stroke::NONE
                                                    };
                                                    ui.with_layout(
                                                        Layout::right_to_left(Align::TOP),
                                                        |ui| {
                                                            let fr = Frame::new()
                                                                .fill(m3.surface_high)
                                                                .stroke(bubble_stroke)
                                                                .corner_radius(18.0)
                                                                .inner_margin(Margin::symmetric(
                                                                    16, 11,
                                                                ))
                                                                .show(ui, |ui| {
                                                                    ui.with_layout(
                                                                        Layout::top_down(
                                                                            Align::LEFT,
                                                                        ),
                                                                        |ui| {
                                                                            ui.set_max_width(
                                                                                max_bubble_w - 32.0,
                                                                            );
                                                                            if !ver
                                                                                .attachments
                                                                                .is_empty()
                                                                            {
                                                                                ui.horizontal_wrapped(|ui| {
                                                                                    for att in &ver.attachments {
                                                                                        theme::pill_badge_bordered(
                                                                                            ui,
                                                                                            &att.file_name,
                                                                                            m3.surface_container,
                                                                                            m3.outline_var,
                                                                                            m3.on_surface_var,
                                                                                        );
                                                                                    }
                                                                                });
                                                                                ui.add_space(4.0);
                                                                            }
                                                                            let lbl = ui.add(
                                                                                egui::Label::new(
                                                                                    RichText::new(
                                                                                        &ver.content,
                                                                                    )
                                                                                    .size(prose_sz)
                                                                                    .color(
                                                                                        m3.on_surface,
                                                                                    ),
                                                                                )
                                                                                .wrap()
                                                                                .selectable(true),
                                                                            );
                                                                            if lbl.double_clicked() {
                                                                                state.editing_msg = Some((
                                                                                    msg.id,
                                                                                    ver.content
                                                                                        .clone(),
                                                                                ));
                                                                            }
                                                                        },
                                                                    );
                                                                });
                                                            if fr.response.hovered() {
                                                                ui.horizontal(|ui| {
                                                                    ui.spacing_mut()
                                                                        .item_spacing
                                                                        .x = 4.0;
                                                                    if icons::subtle_icon_button(
                                                                        ui,
                                                                        Icon::Edit,
                                                                        13.0,
                                                                        m3.on_surface_var,
                                                                        "Edit message",
                                                                    )
                                                                    .clicked()
                                                                    {
                                                                        state.editing_msg = Some((
                                                                            msg.id,
                                                                            ver.content.clone(),
                                                                        ));
                                                                    }
                                                                    if icons::subtle_icon_button(
                                                                        ui,
                                                                        Icon::Copy,
                                                                        13.0,
                                                                        m3.on_surface_var,
                                                                        "Copy message",
                                                                    )
                                                                    .clicked()
                                                                    {
                                                                        ui.ctx().copy_text(
                                                                            ver.content.clone(),
                                                                        );
                                                                    }
                                                                    if icons::subtle_icon_button(
                                                                        ui,
                                                                        Icon::Delete,
                                                                        13.0,
                                                                        m3.on_surface_var,
                                                                        "Delete message",
                                                                    )
                                                                    .clicked()
                                                                    {
                                                                        out = MinimalAction::Chat(
                                                                            ChatAction::DeleteMessage(
                                                                                msg.id,
                                                                            ),
                                                                        );
                                                                    }
                                                                });
                                                            }
                                                        },
                                                    );
                                                } else {
                                                    let (combined_think, visible_body) =
                                                        extract_think_blocks(
                                                            &ver.content,
                                                            ver.reasoning.as_deref(),
                                                        );
                                                    if let Some(th) = combined_think {
                                                        let key = (chat.id.clone(), msg.id);
                                                        let collapsed =
                                                            state.collapsed_thinks.contains(&key);
                                                        if ui
                                                            .add(
                                                                egui::Button::new(
                                                                    RichText::new(if collapsed {
                                                                        "▸ Thought process"
                                                                    } else {
                                                                        "▾ Thought process"
                                                                    })
                                                                    .size(11.5)
                                                                    .color(m3.on_surface_var),
                                                                )
                                                                .fill(Color32::TRANSPARENT)
                                                                .stroke(Stroke::NONE),
                                                            )
                                                            .clicked()
                                                        {
                                                            if collapsed {
                                                                state.collapsed_thinks.remove(&key);
                                                            } else {
                                                                state.collapsed_thinks.insert(key);
                                                            }
                                                        }
                                                        if !collapsed {
                                                            Frame::new()
                                                                .fill(m3.surface_container)
                                                                .corner_radius(12.0)
                                                                .inner_margin(10.0)
                                                                .show(ui, |ui| {
                                                                    ui.set_max_width(
                                                                        (col_w - 20.0).max(160.0),
                                                                    );
                                                                    ui.add(
                                                                        egui::Label::new(
                                                                            RichText::new(&th)
                                                                                .size(12.5)
                                                                                .italics()
                                                                                .color(
                                                                                    m3.on_surface_var,
                                                                                ),
                                                                        )
                                                                        .wrap()
                                                                        .selectable(true),
                                                                    );
                                                                });
                                                            ui.add_space(6.0);
                                                        }
                                                    }
                                                    let body_text = if visible_body.is_empty()
                                                        && is_streaming
                                                        && is_last
                                                    {
                                                        "..."
                                                    } else {
                                                        visible_body.as_str()
                                                    };
                                                    let body_id = format!(
                                                        "minimal_msg_{}_{}",
                                                        chat.id, msg.id
                                                    );
                                                    let body_resp = ui
                                                        .scope(|ui| {
                                                            ui.set_width(col_w);
                                                            ui.set_max_width(col_w);
                                                            render_message_body_styled(
                                                                ui,
                                                                body_text,
                                                                render_mode,
                                                                chat.rtl,
                                                                &body_id,
                                                                true,
                                                            );
                                                        })
                                                        .response;

                                                    // Show version switcher + compact actions on latest OR any multi-version/hovered assistant message
                                                    let ver_count = msg.versions.len();
                                                    let show_actions = !is_streaming
                                                        && (is_last
                                                            || ver_count > 1
                                                            || body_resp.hovered()
                                                            || is_highlighted);
                                                    if show_actions {
                                                        ui.add_space(8.0);
                                                        ui.horizontal(|ui| {
                                                            ui.spacing_mut().item_spacing.x = 10.0;
                                                            if ver_count > 1 {
                                                                if icons::subtle_icon_button(
                                                                    ui,
                                                                    Icon::ChevronLeft,
                                                                    12.0,
                                                                    m3.on_surface_var,
                                                                    "Previous version",
                                                                )
                                                                .clicked()
                                                                    && msg.selected_version > 0
                                                                {
                                                                    version_change = Some((
                                                                        msg.id,
                                                                        msg.selected_version - 1,
                                                                    ));
                                                                }
                                                                ui.label(
                                                                    RichText::new(format!(
                                                                        "{}/{}",
                                                                        msg.selected_version + 1,
                                                                        ver_count
                                                                    ))
                                                                    .size(11.0)
                                                                    .color(m3.on_surface_var),
                                                                );
                                                                if icons::subtle_icon_button(
                                                                    ui,
                                                                    Icon::ChevronRight,
                                                                    12.0,
                                                                    m3.on_surface_var,
                                                                    "Next version",
                                                                )
                                                                .clicked()
                                                                    && msg.selected_version + 1
                                                                        < ver_count
                                                                {
                                                                    version_change = Some((
                                                                        msg.id,
                                                                        msg.selected_version + 1,
                                                                    ));
                                                                }
                                                            }
                                                            let quiet_act = |ui: &mut Ui,
                                                                             icon: Icon,
                                                                             lbl: &str| {
                                                                icons::icon_text_button(
                                                                    ui,
                                                                    icon,
                                                                    lbl,
                                                                    13.5,
                                                                    12.0,
                                                                    [0.0, 26.0],
                                                                    Color32::TRANSPARENT,
                                                                    Stroke::NONE,
                                                                    m3.on_surface_var,
                                                                    m3.on_surface_var,
                                                                    8,
                                                                )
                                                            };
                                                            if is_last
                                                                && quiet_act(
                                                                    ui,
                                                                    Icon::Replay,
                                                                    "Regenerate",
                                                                )
                                                                .clicked()
                                                            {
                                                                out = MinimalAction::Chat(
                                                                    ChatAction::RegenerateFrom(
                                                                        msg.id,
                                                                    ),
                                                                );
                                                            } else if !is_last
                                                                && icons::subtle_icon_button(
                                                                    ui,
                                                                    Icon::Replay,
                                                                    13.5,
                                                                    m3.on_surface_var,
                                                                    "Regenerate from here",
                                                                )
                                                                .clicked()
                                                            {
                                                                out = MinimalAction::Chat(
                                                                    ChatAction::RegenerateFrom(
                                                                        msg.id,
                                                                    ),
                                                                );
                                                            }
                                                            if is_last
                                                                && quiet_act(
                                                                    ui,
                                                                    Icon::Play,
                                                                    "Continue",
                                                                )
                                                                .clicked()
                                                            {
                                                                out = MinimalAction::Chat(
                                                                    ChatAction::ContinueLast,
                                                                );
                                                            }
                                                            if icons::subtle_icon_button(
                                                                ui,
                                                                Icon::Branch,
                                                                13.5,
                                                                m3.on_surface_var,
                                                                "Branch chat from here",
                                                            )
                                                            .clicked()
                                                            {
                                                                out = MinimalAction::Chat(
                                                                    ChatAction::BranchFromMessage(
                                                                        msg.id,
                                                                    ),
                                                                );
                                                            }
                                                            if icons::subtle_icon_button(
                                                                ui,
                                                                Icon::Copy,
                                                                13.5,
                                                                m3.on_surface_var,
                                                                "Copy",
                                                            )
                                                            .clicked()
                                                            {
                                                                ui.ctx()
                                                                    .copy_text(visible_body.clone());
                                                            }
                                                            if icons::subtle_icon_button(
                                                                ui,
                                                                Icon::Edit,
                                                                13.5,
                                                                m3.on_surface_var,
                                                                "Edit",
                                                            )
                                                            .clicked()
                                                            {
                                                                state.editing_msg = Some((
                                                                    msg.id,
                                                                    ver.content.clone(),
                                                                ));
                                                            }
                                                            if icons::subtle_icon_button(
                                                                ui,
                                                                Icon::WandSparkles,
                                                                13.5,
                                                                m3.on_surface_var,
                                                                "Rewrite from prompt",
                                                            )
                                                            .clicked()
                                                            {
                                                                state.rewrite_target_msg_id =
                                                                    Some(msg.id);
                                                                state.rewrite_instruction.clear();
                                                                state.rewrite_preset = None;
                                                            }
                                                            if icons::subtle_icon_button(
                                                                ui,
                                                                Icon::Delete,
                                                                13.5,
                                                                m3.on_surface_var,
                                                                "Delete",
                                                            )
                                                            .clicked()
                                                            {
                                                                out = MinimalAction::Chat(
                                                                    ChatAction::DeleteMessage(
                                                                        msg.id,
                                                                    ),
                                                                );
                                                            }
                                                        });
                                                    }
                                                }
                                            },
                                        );
                                    });
                                    ui.add_space(18.0);
                                    let measured_h = (ui.cursor().top() - row_start_y).max(24.0);
                                    state.msg_heights.insert(h_key, measured_h);
                                    cursor_y += measured_h;
                                    if target_scroll_id == Some(msg.id) {
                                        ui.scroll_to_cursor(Some(Align::Center));
                                        state.scroll_to_msg_id = None;
                                    }
                                }
                                if let Some((mid, new_sel)) = version_change {
                                    if let Some(m) = chat.messages.iter_mut().find(|m| m.id == mid) {
                                        m.selected_version = new_sel;
                                    }
                                    out = MinimalAction::Chat(ChatAction::SaveChatsDirty);
                                }
                                if let Some((mid, new_txt)) = edit_commit {
                                    if let Some(m) = chat.messages.iter_mut().find(|m| m.id == mid)
                                        && let Some(v) = m.current_mut()
                                    {
                                        v.content = new_txt;
                                    }
                                    state.editing_msg = None;
                                    out = MinimalAction::Chat(ChatAction::SaveChatsDirty);
                                }
                                if state.scroll_to_bottom {
                                    ui.scroll_to_cursor(Some(Align::BOTTOM));
                                    state.scroll_to_bottom = false;
                                }
                            }
                        });
                });

            // Inline Rewrite prompt bar if active
            if let Some(rw_id) = state.rewrite_target_msg_id {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    ui.add_space(col_pad);
                    Frame::new()
                        .fill(m3.surface_high)
                        .stroke(Stroke::new(1.0, m3.outline_var))
                        .corner_radius(14.0)
                        .inner_margin(Margin::symmetric(12, 8))
                        .show(ui, |ui| {
                            ui.allocate_ui_with_layout(
                                vec2(col_w - 24.0, 26.0),
                                Layout::left_to_right(Align::Center),
                                |ui| {
                                    ui.spacing_mut().item_spacing.x = 8.0;
                                    ui.add(
                                        TextEdit::singleline(&mut state.rewrite_instruction)
                                            .hint_text("Rewrite instruction...")
                                            .desired_width((col_w - 170.0).max(140.0)),
                                    );
                                    if ui.button("Rewrite").clicked() {
                                        out = MinimalAction::Chat(
                                            ChatAction::RewriteMessageFromPrompt {
                                                msg_id: rw_id,
                                                instruction: state.rewrite_instruction.clone(),
                                                preset: state.rewrite_preset.clone(),
                                            },
                                        );
                                        state.rewrite_target_msg_id = None;
                                    }
                                    if ui.button("Cancel").clicked()
                                        || ui.input(|i| i.key_pressed(egui::Key::Escape))
                                    {
                                        state.rewrite_target_msg_id = None;
                                    }
                                },
                            );
                        });
                });
            }

            // Pending attachment chips with remove action
            if !state.pending_attachments.is_empty() {
                ui.add_space(6.0);
                let mut remove_idx: Option<usize> = None;
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    ui.add_space(col_pad);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = vec2(6.0, 4.0);
                        for (i, att) in state.pending_attachments.iter().enumerate() {
                            Frame::new()
                                .fill(m3.surface_high)
                                .stroke(Stroke::new(1.0, m3.outline_var))
                                .corner_radius(10.0)
                                .inner_margin(Margin::symmetric(8, 3))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 4.0;
                                        ui.label(
                                            RichText::new(&att.file_name)
                                                .size(11.0)
                                                .color(m3.on_surface),
                                        );
                                        if icons::subtle_icon_button(
                                            ui,
                                            Icon::Close,
                                            11.0,
                                            m3.on_surface_var,
                                            "Remove attachment",
                                        )
                                        .clicked()
                                        {
                                            remove_idx = Some(i);
                                        }
                                    });
                                });
                        }
                    });
                });
                if let Some(i) = remove_idx {
                    state.pending_attachments.remove(i);
                }
            }

            ui.add_space(8.0);

            // Floating Rounded Material 3 Composer Card (22px radius, bounded scroll height!)
            let comp_inner_w = (col_w - 36.0).max(240.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                ui.add_space(col_pad);
                Frame::new()
                    .fill(m3.surface_high)
                    .stroke(Stroke::new(1.0, m3.outline_var.gamma_multiply(0.55)))
                    .corner_radius(22.0)
                    .inner_margin(Margin::symmetric(18, 12))
                    .show(ui, |ui| {
                        ui.allocate_ui_with_layout(
                            vec2(comp_inner_w, 0.0),
                            Layout::top_down(Align::LEFT),
                            |ui| {
                                ui.set_width(comp_inner_w);
                                ui.set_max_width(comp_inner_w);

                                let enter_send = ui.input(|i| {
                                    i.key_pressed(egui::Key::Enter)
                                        && !i.modifiers.shift
                                        && !i.modifiers.ctrl
                                });
                                let mut comp_focused = false;
                                ScrollArea::vertical()
                                    .id_salt("minimal_composer_scroll")
                                    .max_height(100.0)
                                    .auto_shrink([false, true])
                                    .show(ui, |ui| {
                                        let comp_resp = ui.add(
                                            TextEdit::multiline(&mut state.input_text)
                                                .frame(Frame::NONE)
                                                .hint_text(
                                                    RichText::new("Message model")
                                                        .size(14.0)
                                                        .color(m3.on_surface_var),
                                                )
                                                .desired_width(comp_inner_w)
                                                .desired_rows(2),
                                        );
                                        comp_focused = comp_resp.has_focus();
                                    });
                                if comp_focused
                                    && enter_send
                                    && !state.input_text.trim().is_empty()
                                    && !is_streaming
                                {
                                    if state.input_text.ends_with('\n') {
                                        state.input_text.pop();
                                    }
                                    let trimmed = state.input_text.trim();
                                    if trimmed.eq_ignore_ascii_case("/claude") {
                                        state.input_text.clear();
                                        out = MinimalAction::Chat(ChatAction::ToggleClaudeEasterEgg);
                                    } else if trimmed.eq_ignore_ascii_case("/overlord") {
                                        state.input_text.clear();
                                        out =
                                            MinimalAction::Chat(ChatAction::OpenOverlordEasterEgg);
                                    } else {
                                        out = MinimalAction::Chat(ChatAction::SendOrAppend);
                                    }
                                }

                                ui.add_space(6.0);
                                // Clean bottom controls bar INSIDE composer (no Depth dial or HKV slapped here)
                                ui.allocate_ui_with_layout(
                                    vec2(comp_inner_w, 36.0),
                                    Layout::left_to_right(Align::Center),
                                    |ui| {
                                        ui.spacing_mut().item_spacing.x = 12.0;

                                        if icons::subtle_icon_button(
                                            ui,
                                            Icon::Attach,
                                            15.0,
                                            m3.on_surface_var,
                                            "Attach image",
                                        )
                                        .clicked()
                                            && let Some(p) = rfd::FileDialog::new()
                                                .add_filter(
                                                    "Images",
                                                    &["png", "jpg", "jpeg", "webp"],
                                                )
                                                .pick_file()
                                            && let Some(att) = attach_image_from_path(&p)
                                        {
                                            state.pending_attachments.push(att);
                                        }

                                        let role_lbl = if state.input_role == Role::User {
                                            "User"
                                        } else {
                                            "Assistant"
                                        };
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new(role_lbl)
                                                        .size(12.5)
                                                        .strong()
                                                        .color(m3.on_surface),
                                                )
                                                .fill(Color32::TRANSPARENT)
                                                .stroke(Stroke::NONE),
                                            )
                                            .clicked()
                                        {
                                            state.input_role = if state.input_role == Role::User {
                                                Role::Assistant
                                            } else {
                                                Role::User
                                            };
                                        }

                                        let think_on = chat.inference_params.thinking_enabled;
                                        let think_lbl = if think_on {
                                            "Think: on"
                                        } else {
                                            "Think: off"
                                        };
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new(think_lbl)
                                                        .size(12.5)
                                                        .strong()
                                                        .color(if think_on {
                                                            m3.primary_container
                                                        } else {
                                                            m3.on_surface_var
                                                        }),
                                                )
                                                .fill(Color32::TRANSPARENT)
                                                .stroke(Stroke::NONE),
                                            )
                                            .on_hover_text("Toggle model reasoning / <think> mode")
                                            .clicked()
                                        {
                                            out = MinimalAction::ToggleThinking(!think_on);
                                        }

                                        // Right side: token count + Send/Stop button
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            ui.spacing_mut().item_spacing.x = 10.0;
                                            let send_lbl = if is_streaming { "■" } else { "↑" };
                                            let send_btn = egui::Button::new(
                                                RichText::new(send_lbl)
                                                    .size(15.5)
                                                    .strong()
                                                    .color(if is_streaming {
                                                        theme::p().text_on_danger
                                                    } else {
                                                        m3.on_primary_container
                                                    }),
                                            )
                                            .fill(if is_streaming {
                                                theme::p().accent_red
                                            } else {
                                                m3.primary_container
                                            })
                                            .stroke(Stroke::NONE)
                                            .corner_radius(13.0);
                                            if ui.add_sized([36.0, 36.0], send_btn).clicked() {
                                                if is_streaming {
                                                    out = MinimalAction::Chat(
                                                        ChatAction::StopGeneration,
                                                    );
                                                } else if state
                                                    .input_text
                                                    .trim()
                                                    .eq_ignore_ascii_case("/claude")
                                                {
                                                    state.input_text.clear();
                                                    out = MinimalAction::Chat(
                                                        ChatAction::ToggleClaudeEasterEgg,
                                                    );
                                                } else if state
                                                    .input_text
                                                    .trim()
                                                    .eq_ignore_ascii_case("/overlord")
                                                {
                                                    state.input_text.clear();
                                                    out = MinimalAction::Chat(
                                                        ChatAction::OpenOverlordEasterEgg,
                                                    );
                                                } else {
                                                    out = MinimalAction::Chat(
                                                        ChatAction::SendOrAppend,
                                                    );
                                                }
                                            }

                                            let toks = state
                                                .accurate_input_tokens
                                                .unwrap_or_else(|| {
                                                    estimate_tokens(&state.input_text)
                                                });
                                            ui.label(
                                                RichText::new(format!("{toks} tokens"))
                                                    .size(11.5)
                                                    .color(m3.on_surface_var),
                                            );
                                        });
                                    },
                                );
                            },
                        );
                    });
            });

            // Truly centered quiet telemetry footer below composer
            ui.add_space(6.0);
            let tps_str = chat
                .messages
                .iter()
                .rev()
                .find_map(|m| m.current().and_then(|v| v.tokens_per_sec))
                .map(|t| format!("{t:.2} tok/s"))
                .unwrap_or_else(|| "ready".to_string());
            let used_k = state.kv_cache_used_tokens.unwrap_or_else(|| {
                chat.messages
                    .iter()
                    .filter_map(|m| m.current().map(|v| estimate_tokens(&v.content)))
                    .sum()
            }) as f32
                / 1000.0;
            let ctx_k = chat.load_params.n_ctx as f32 / 1000.0;
            let footer_text = format!("{tps_str} · {used_k:.1}k / {ctx_k:.0}k context · Quick Tinker");
            ui.allocate_ui_with_layout(
                vec2(full_w, 18.0),
                Layout::top_down(Align::Center),
                |ui| {
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(footer_text)
                                    .size(11.0)
                                    .color(m3.on_surface_var),
                            )
                            .fill(Color32::TRANSPARENT)
                            .stroke(Stroke::NONE),
                        )
                        .on_hover_text(
                            "Click to open Quick Tinker (Response Depth, KV Engine, Essentials)",
                        )
                        .clicked()
                    {
                        state.minimal_tinker_open = !state.minimal_tinker_open;
                    }
                },
            );
        });

    out
}

fn render_minimal_chat_row(
    ui: &mut Ui,
    chat: &ChatSession,
    active: bool,
    indented: bool,
    m3: &M3Palette,
) -> ChatAction {
    let mut action = ChatAction::None;
    let fill = if active {
        m3.surface_highest
    } else {
        Color32::TRANSPARENT
    };
    let left_pad = if indented { 18 } else { 10 };
    let fr = Frame::new()
        .fill(fill)
        .corner_radius(10.0)
        .inner_margin(Margin {
            left: left_pad,
            right: 8,
            top: 6,
            bottom: 6,
        })
        .show(ui, |ui| {
            let w = (ui.available_width() - 2.0).max(80.0);
            ui.allocate_ui_with_layout(
                vec2(w, 20.0),
                Layout::right_to_left(Align::Center),
                |ui| {
                    if active {
                        if icons::subtle_icon_button(
                            ui,
                            Icon::Delete,
                            11.5,
                            m3.on_surface_var,
                            "Delete conversation",
                        )
                        .clicked()
                        {
                            action = ChatAction::DeleteChat(chat.id.clone());
                        }
                    }
                    let title_w = ui.available_width().max(40.0);
                    ui.allocate_ui_with_layout(
                        vec2(title_w, 20.0),
                        Layout::left_to_right(Align::Center),
                        |ui| {
                            ui.set_max_width(title_w);
                            ui.set_clip_rect(ui.max_rect().intersect(ui.clip_rect()));
                            let lbl = ui.add(
                                egui::Label::new(
                                    RichText::new(&chat.title)
                                        .size(12.5)
                                        .color(if active {
                                            m3.on_surface
                                        } else {
                                            m3.on_surface_var
                                        }),
                                )
                                .truncate()
                                .sense(egui::Sense::click()),
                            );
                            if lbl.clicked() {
                                action = ChatAction::SelectChat(chat.id.clone());
                            }
                        },
                    );
                },
            );
        });
    if fr.response.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    action
}

fn m3_segment_pill(ui: &mut Ui, label: &str, active: bool, m3: &M3Palette) -> egui::Response {
    let (fill, fg) = if active {
        (m3.primary_container, m3.on_primary_container)
    } else {
        (m3.surface_container, m3.on_surface_var)
    };
    ui.add(
        egui::Button::new(RichText::new(label).size(11.5).strong().color(fg))
            .fill(fill)
            .stroke(if active {
                Stroke::NONE
            } else {
                Stroke::new(1.0, m3.outline_var)
            })
            .corner_radius(12.0),
    )
}
