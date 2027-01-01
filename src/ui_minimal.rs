//! Separate Minimal Material 3 ("Decluttered") Chat UI mode for Orchord.
//!
//! Built following Material Design 3 tonal surface hierarchy (no glass/glow/gradient clutter)
//! and inspired by the user's decluttered Orchord chat mockup. Leaves the Classic UI 100%
//! untouched and surfaces only controls that genuinely need tinkering (KV Engine & Depth live
//! inside the Quick Tinker menu, never slapped above the composer).

use crate::icons::{self, Icon};
use crate::markdown::render_message_body_styled;
use crate::server::{estimate_tokens, extract_think_blocks, ServerStatus};
use crate::theme;
use crate::types::*;
use crate::ui_chat::{
    attach_image_from_path, compact_model_badge_name, render_magnetic_depth_slider_ex, ChatAction,
    ChatUiState,
};
use egui::{vec2, Align, Color32, Frame, Layout, Margin, RichText, ScrollArea, Stroke, TextEdit, Ui};
use std::collections::HashMap;

// Material 3 Dark Tonal Palette (semantic surface roles, zero gradients/glows)
const M3_SURFACE: Color32 = Color32::from_rgb(19, 18, 23); // #131217 outer chrome
const M3_SURFACE_LOW: Color32 = Color32::from_rgb(24, 23, 29); // #18171D main reading canvas
const M3_SURFACE_CONTAINER: Color32 = Color32::from_rgb(31, 30, 37); // #1F1E25 tinker drawer / hover
const M3_SURFACE_HIGH: Color32 = Color32::from_rgb(37, 36, 43); // #25242B floating composer card
const M3_SURFACE_HIGHEST: Color32 = Color32::from_rgb(47, 45, 56); // #2F2D38 active pill / chip
const M3_PRIMARY_CONTAINER: Color32 = Color32::from_rgb(208, 188, 255); // #D0BCFF lavender CTA
const M3_ON_PRIMARY_CONTAINER: Color32 = Color32::from_rgb(33, 0, 93); // #21005D high-contrast ink
const M3_ON_SURFACE: Color32 = Color32::from_rgb(230, 225, 229); // #E6E1E5 primary text
const M3_ON_SURFACE_VAR: Color32 = Color32::from_rgb(171, 166, 180); // #ABA6B4 muted metadata
const M3_OUTLINE_VAR: Color32 = Color32::from_rgb(56, 54, 66); // #383642 subtle separator
const M3_OK_DOT: Color32 = Color32::from_rgb(125, 216, 125); // #7DD87D loaded model dot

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
    is_streaming: bool,
    render_mode: OutputRenderMode,
    state: &mut ChatUiState,
    quick_rewrites: &[CustomRewritePreset],
) -> MinimalAction {
    let mut out = MinimalAction::None;
    let active_chat_id = chats
        .get(active_idx)
        .map(|c| c.id.clone())
        .unwrap_or_default();
    let _ = summaries; // Keep sidebar strictly names-only without summary tags

    // 1. Left Decluttered Material 3 Sidebar (collapsible)
    if state.minimal_sidebar_open {
        egui::Panel::left("minimal_m3_sidebar")
            .exact_size(248.0)
            .resizable(false)
            .frame(
                Frame::new()
                    .fill(M3_SURFACE)
                    .stroke(Stroke::new(1.0, M3_OUTLINE_VAR.gamma_multiply(0.45)))
                    .inner_margin(Margin::symmetric(12, 12)),
            )
            .show(ui, |ui| {
                let sb_w = ui.available_width();

                // Dominant top CTA: "+ New chat" (M3 Primary Container pill)
                let new_btn = egui::Button::new(
                    RichText::new("+  New chat")
                        .size(13.5)
                        .strong()
                        .color(M3_ON_PRIMARY_CONTAINER),
                )
                .fill(M3_PRIMARY_CONTAINER)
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
                        M3_ON_SURFACE,
                        M3_ON_SURFACE_VAR,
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
                    out = MinimalAction::Chat(ChatAction::CreateStoryFolder(
                        "New Folder".to_string(),
                    ));
                }

                let more_resp = nav_row(ui, Icon::Tune, "More")
                    .on_hover_text("Open Her, Mobile Remote, My Models, Settings, or Classic UI");
                egui::Popup::menu(&more_resp)
                    .width(214.0)
                    .gap(4.0)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .frame(
                        Frame::new()
                            .fill(M3_SURFACE_HIGH)
                            .stroke(Stroke::new(1.0, M3_OUTLINE_VAR))
                            .corner_radius(12.0)
                            .inner_margin(6),
                    )
                    .show(|ui| {
                        for (tab, lbl) in [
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
                                        RichText::new(lbl).size(12.5).color(M3_ON_SURFACE),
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
                                        .color(M3_PRIMARY_CONTAINER),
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
                ui.label(RichText::new("Chats").size(11.5).color(M3_ON_SURFACE_VAR));
                ui.add_space(6.0);

                // Reserve exact bottom height for "Model downloads" CTA pill
                let list_h = (ui.available_height() - 56.0).max(80.0);
                ScrollArea::vertical()
                    .id_salt("minimal_m3_chats_list")
                    .max_height(list_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 3.0;
                        let inner_w = ui.available_width();

                        // Folders first (clean chevron + truncated folder name + right-aligned count)
                        for folder in story_folders {
                            let count = chats
                                .iter()
                                .filter(|c| c.story_folder_id.as_deref() == Some(folder.id.as_str()))
                                .count();
                            let f_resp = ui.allocate_ui_with_layout(
                                vec2(inner_w, 28.0),
                                Layout::right_to_left(Align::Center),
                                |ui| {
                                    ui.label(
                                        RichText::new(format!("{count}"))
                                            .size(11.0)
                                            .color(M3_ON_SURFACE_VAR),
                                    );
                                    ui.add_space(6.0);
                                    let left_w = ui.available_width().max(40.0);
                                    ui.allocate_ui_with_layout(
                                        vec2(left_w, 26.0),
                                        Layout::left_to_right(Align::Center),
                                        |ui| {
                                            ui.set_max_width(left_w);
                                            ui.set_clip_rect(ui.max_rect().intersect(ui.clip_rect()));
                                            let chev = if folder.collapsed {
                                                Icon::ChevronRight
                                            } else {
                                                Icon::ChevronDown
                                            };
                                            ui.add(icons::svg_image(chev, 13.0, M3_ON_SURFACE_VAR));
                                            ui.add_space(4.0);
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(&folder.name)
                                                        .size(12.0)
                                                        .color(M3_ON_SURFACE_VAR),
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
                                    if render_minimal_chat_row(ui, c, c.id == active_chat_id, true) {
                                        out = MinimalAction::Chat(ChatAction::SelectChat(
                                            c.id.clone(),
                                        ));
                                    }
                                }
                            }
                        }

                        // Ungrouped chats (names only — no Branch/Summary tags)
                        for c in chats.iter().filter(|c| c.story_folder_id.is_none()) {
                            if render_minimal_chat_row(ui, c, c.id == active_chat_id, false) {
                                out = MinimalAction::Chat(ChatAction::SelectChat(c.id.clone()));
                            }
                        }
                    });

                ui.with_layout(Layout::bottom_up(Align::Center), |ui| {
                    let dl_btn = egui::Button::new(
                        RichText::new("Model downloads")
                            .size(13.0)
                            .strong()
                            .color(M3_ON_PRIMARY_CONTAINER),
                    )
                    .fill(M3_PRIMARY_CONTAINER)
                    .stroke(Stroke::NONE)
                    .corner_radius(16.0);
                    if ui
                        .add_sized([sb_w, 42.0], dl_btn)
                        .on_hover_text("Browse Hugging Face GGUF models & active downloads")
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
                    .fill(M3_SURFACE_CONTAINER)
                    .stroke(Stroke::new(1.0, M3_OUTLINE_VAR))
                    .inner_margin(Margin::symmetric(14, 14)),
            )
            .show(ui, |ui| {
                let mut dirty = false;
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Quick Tinker")
                            .size(15.0)
                            .strong()
                            .color(M3_ON_SURFACE),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if icons::subtle_icon_button(
                            ui,
                            Icon::Close,
                            15.0,
                            M3_ON_SURFACE_VAR,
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
                            .fill(M3_SURFACE_HIGH)
                            .corner_radius(14.0)
                            .inner_margin(12.0)
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new("KV Cache Engine")
                                        .size(12.0)
                                        .strong()
                                        .color(M3_PRIMARY_CONTAINER),
                                );
                                ui.add_space(6.0);
                                let is_std = chat.load_params.kv_cache_mode == KvCacheMode::Standard;
                                let is_hkv = chat.load_params.kv_cache_mode == KvCacheMode::HorizonKv;
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 6.0;
                                    if m3_segment_pill(ui, "Standard KV", is_std).clicked() && !is_std {
                                        chat.load_params.kv_cache_mode = KvCacheMode::Standard;
                                        if chat.load_params.n_ctx > 32768 {
                                            chat.load_params.n_ctx = 8192;
                                        }
                                        dirty = true;
                                    }
                                    if m3_segment_pill(ui, "HorizonKV · Rust", is_hkv).clicked() && !is_hkv {
                                        chat.load_params.kv_cache_mode = KvCacheMode::HorizonKv;
                                        chat.load_params.flash_attn = FlashAttnMode::On;
                                        if matches!(chat.load_params.cache_type_k, KvCacheType::F16 | KvCacheType::F32) {
                                            chat.load_params.cache_type_k = KvCacheType::Q8_0;
                                        }
                                        if matches!(chat.load_params.cache_type_v, KvCacheType::F16 | KvCacheType::F32) {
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
                                    let mb = crate::server::hkv_disk_cache_bytes() as f64 / (1024.0 * 1024.0);
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(format!("O(1) VRAM · Disk: {mb:.1} MiB"))
                                                .size(11.0)
                                                .color(M3_ON_SURFACE_VAR),
                                        );
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            if ui.small_button("Clear").clicked() {
                                                out = MinimalAction::Chat(ChatAction::ClearHkvDiskCache);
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
                                                    .color(M3_ON_PRIMARY_CONTAINER),
                                            )
                                            .fill(M3_PRIMARY_CONTAINER)
                                            .stroke(Stroke::NONE)
                                            .corner_radius(10.0),
                                        )
                                        .clicked()
                                    {
                                        out = MinimalAction::Chat(ChatAction::ReloadWithCurrentModel);
                                    }
                                }
                            });

                        // (b) 7-Stage Magnetic Response Depth Slider
                        Frame::new()
                            .fill(M3_SURFACE_HIGH)
                            .corner_radius(14.0)
                            .inner_margin(12.0)
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("Response Depth")
                                            .size(12.0)
                                            .strong()
                                            .color(M3_PRIMARY_CONTAINER),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(
                                            RichText::new(chat.inference_params.response_depth.label())
                                                .size(11.5)
                                                .strong()
                                                .color(M3_ON_SURFACE),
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
                                    .color(M3_ON_SURFACE_VAR),
                                );
                            });

                        // (c) Essential Tinkering Parameters ONLY
                        Frame::new()
                            .fill(M3_SURFACE_HIGH)
                            .corner_radius(14.0)
                            .inner_margin(12.0)
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new("Essentials")
                                        .size(12.0)
                                        .strong()
                                        .color(M3_PRIMARY_CONTAINER),
                                );
                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Context Length").size(12.0).color(M3_ON_SURFACE));
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        dirty |= ui
                                            .add_sized([74.0, 24.0], egui::DragValue::new(&mut chat.load_params.n_ctx).speed(512))
                                            .changed();
                                    });
                                });
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("GPU Layers").size(12.0).color(M3_ON_SURFACE));
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        dirty |= ui
                                            .add_sized([74.0, 24.0], egui::DragValue::new(&mut chat.load_params.n_gpu_layers).range(0..=999))
                                            .changed();
                                    });
                                });
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Temperature").size(12.0).color(M3_ON_SURFACE));
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        dirty |= ui
                                            .add_sized([74.0, 24.0], egui::DragValue::new(&mut chat.inference_params.temp).speed(0.02).range(0.0..=2.0).max_decimals(2))
                                            .changed();
                                    });
                                });
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Max Tokens").size(12.0).color(M3_ON_SURFACE));
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        dirty |= ui
                                            .add_sized([74.0, 24.0], egui::DragValue::new(&mut chat.inference_params.n_predict).speed(64))
                                            .changed();
                                    });
                                });
                                if chat.inference_params.thinking_enabled {
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new("Think Budget").size(12.0).color(M3_ON_SURFACE));
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            dirty |= ui
                                                .add_sized([74.0, 24.0], egui::DragValue::new(&mut chat.inference_params.reasoning_budget).speed(32).range(0..=2048))
                                                .changed();
                                        });
                                    });
                                }
                            });

                        // (d) System Prompt (compact)
                        Frame::new()
                            .fill(M3_SURFACE_HIGH)
                            .corner_radius(14.0)
                            .inner_margin(12.0)
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new("System Prompt / Role")
                                        .size(12.0)
                                        .strong()
                                        .color(M3_PRIMARY_CONTAINER),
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
                                        .color(M3_ON_SURFACE_VAR),
                                )
                                .fill(M3_SURFACE_HIGH)
                                .stroke(Stroke::new(1.0, M3_OUTLINE_VAR))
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

    // 3. Central Decluttered Canvas (Quiet Header + Rounded Reading Card + Floating M3 Composer)
    egui::CentralPanel::default()
        .frame(Frame::new().fill(M3_SURFACE).inner_margin(Margin::symmetric(16, 10)))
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
                        M3_ON_SURFACE_VAR,
                        "Toggle chats sidebar",
                    )
                    .clicked()
                    {
                        state.minimal_sidebar_open = !state.minimal_sidebar_open;
                    }

                    let dot_col = match srv_status {
                        ServerStatus::Ready => M3_OK_DOT,
                        ServerStatus::Starting => theme::p().accent_amber,
                        ServerStatus::Error => theme::p().accent_red,
                        ServerStatus::Stopped => M3_ON_SURFACE_VAR,
                    };
                    let (dot_r, _) = ui.allocate_exact_size(vec2(10.0, 10.0), egui::Sense::hover());
                    ui.painter().circle_filled(dot_r.center(), 4.5, dot_col);

                    let model_lbl = if loaded_name.is_empty() {
                        "Select a model".to_string()
                    } else {
                        compact_model_badge_name(loaded_name)
                    };
                    egui::ComboBox::from_id_salt("minimal_m3_model_picker")
                        .selected_text(RichText::new(model_lbl).size(13.5).strong().color(M3_ON_SURFACE))
                        .width(230.0)
                        .show_ui(ui, |ui| {
                            for m in local_models.iter().filter(|m| !m.is_mmproj && !m.is_embedding) {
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
                            M3_ON_SURFACE_VAR,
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
                                M3_PRIMARY_CONTAINER
                            } else {
                                M3_ON_SURFACE_VAR
                            },
                            "Quick Tinker (KV Engine, Response Depth, Essentials)",
                        )
                        .clicked()
                        {
                            state.minimal_tinker_open = !state.minimal_tinker_open;
                        }
                        if icons::subtle_icon_button(
                            ui,
                            Icon::Home,
                            15.5,
                            M3_ON_SURFACE_VAR,
                            "Switch to Classic Studio UI",
                        )
                        .clicked()
                        {
                            out = MinimalAction::SwitchToClassicUi;
                        }
                        if icons::subtle_icon_button(
                            ui,
                            Icon::Stats,
                            15.5,
                            M3_ON_SURFACE_VAR,
                            "Usage & Stats",
                        )
                        .clicked()
                        {
                            out = MinimalAction::Navigate(NavTab::Stats);
                        }
                        // Paper icon for Summary (no yellow button)
                        if icons::subtle_icon_button(
                            ui,
                            Icon::Description,
                            16.0,
                            M3_ON_SURFACE_VAR,
                            "Summarize conversation",
                        )
                        .clicked()
                        {
                            out = MinimalAction::Chat(ChatAction::OpenSummarizeModal);
                        }
                    });
                },
            );

            ui.add_space(10.0);

            // Exact symmetric vertical + horizontal math so canvas, composer, and footer NEVER clip or misalign
            let col_w = (full_w - 64.0).clamp(320.0, 720.0);
            let col_pad = ((full_w - col_w) * 0.5).max(0.0);
            let rewrite_reserve = if state.rewrite_target_msg_id.is_some() { 50.0 } else { 0.0 };
            let composer_and_footer_h = 160.0 + rewrite_reserve;
            let canvas_outer_h = (ui.available_height() - composer_and_footer_h).max(160.0);
            let canvas_inner_h = (canvas_outer_h - 32.0).max(120.0);

            // Rounded M3 Reading Canvas (#18171D, 20px radius)
            Frame::new()
                .fill(M3_SURFACE_LOW)
                .corner_radius(20.0)
                .inner_margin(Margin::symmetric(0, 16))
                .show(ui, |ui| {
                    ui.set_min_size(vec2(full_w, canvas_inner_h));
                    ui.set_max_size(vec2(full_w, canvas_inner_h));

                    ScrollArea::vertical()
                        .id_salt(("minimal_chat_scroll", chat.id.as_str()))
                        .auto_shrink([false, false])
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            ui.set_width(full_w);
                            if chat.messages.is_empty() {
                                ui.add_space((canvas_inner_h * 0.34).max(32.0));
                                ui.vertical_centered(|ui| {
                                    ui.label(
                                        RichText::new("Orchord")
                                            .font(theme::display_font(28.0))
                                            .color(M3_ON_SURFACE),
                                    );
                                    ui.add_space(6.0);
                                    ui.label(
                                        RichText::new(
                                            "Decluttered Material 3 chat · Open Quick Tinker for Depth & KV controls.",
                                        )
                                        .size(13.0)
                                        .color(M3_ON_SURFACE_VAR),
                                    );
                                });
                            } else {
                                let total = chat.messages.len();
                                let mut edit_commit: Option<(u64, String)> = None;
                                for (idx, msg) in chat.messages.iter().enumerate() {
                                    let is_last = idx + 1 == total;
                                    let Some(ver) = msg.current() else { continue };
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 0.0;
                                        ui.add_space(col_pad);
                                        ui.allocate_ui_with_layout(
                                            vec2(col_w, 0.0),
                                            Layout::top_down(Align::LEFT),
                                            |ui| {
                                                ui.set_width(col_w);
                                                ui.set_max_width(col_w);
                                                let is_editing = state
                                                    .editing_msg
                                                    .as_ref()
                                                    .is_some_and(|(id, _)| *id == msg.id);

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
                                                                edit_commit = Some((msg.id, buf.clone()));
                                                            }
                                                            if ui.button("Cancel").clicked() {
                                                                cancel_edit = true;
                                                            }
                                                        });
                                                    }
                                                    if cancel_edit {
                                                        state.editing_msg = None;
                                                    }
                                                } else if msg.role == Role::User {
                                                    // Right-aligned bubble on the reading column, LEFT-aligned wrapped text inside!
                                                    let max_bubble_w = (col_w * 0.78).max(200.0);
                                                    ui.with_layout(Layout::right_to_left(Align::TOP), |ui| {
                                                        Frame::new()
                                                            .fill(M3_SURFACE_HIGH)
                                                            .corner_radius(18.0)
                                                            .inner_margin(Margin::symmetric(16, 11))
                                                            .show(ui, |ui| {
                                                                ui.with_layout(Layout::top_down(Align::LEFT), |ui| {
                                                                    ui.set_max_width(max_bubble_w - 32.0);
                                                                    ui.add(
                                                                        egui::Label::new(
                                                                            RichText::new(&ver.content)
                                                                                .size(14.5)
                                                                                .color(M3_ON_SURFACE),
                                                                        )
                                                                        .wrap()
                                                                        .selectable(true),
                                                                    );
                                                                });
                                                            });
                                                    });
                                                } else {
                                                    let (combined_think, visible_body) =
                                                        extract_think_blocks(&ver.content, ver.reasoning.as_deref());
                                                    if let Some(th) = combined_think {
                                                        let key = (chat.id.clone(), msg.id);
                                                        let collapsed = state.collapsed_thinks.contains(&key);
                                                        if ui
                                                            .add(
                                                                egui::Button::new(
                                                                    RichText::new(if collapsed {
                                                                        "▸ Thought process"
                                                                    } else {
                                                                        "▾ Thought process"
                                                                    })
                                                                    .size(11.5)
                                                                    .color(M3_ON_SURFACE_VAR),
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
                                                                .fill(M3_SURFACE_CONTAINER)
                                                                .corner_radius(12.0)
                                                                .inner_margin(10.0)
                                                                .show(ui, |ui| {
                                                                    ui.set_max_width((col_w - 20.0).max(160.0));
                                                                    ui.add(
                                                                        egui::Label::new(
                                                                            RichText::new(&th)
                                                                                .size(12.5)
                                                                                .italics()
                                                                                .color(M3_ON_SURFACE_VAR),
                                                                        )
                                                                        .wrap()
                                                                        .selectable(true),
                                                                    );
                                                                });
                                                            ui.add_space(6.0);
                                                        }
                                                    }
                                                    let body_text = if visible_body.is_empty() && is_streaming && is_last {
                                                        "..."
                                                    } else {
                                                        visible_body.as_str()
                                                    };
                                                    let body_id = format!("minimal_msg_{}_{}", chat.id, msg.id);
                                                    ui.scope(|ui| {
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
                                                    });

                                                    // Quiet inline action bar on the latest assistant message
                                                    if !is_streaming && is_last {
                                                        ui.add_space(10.0);
                                                        ui.horizontal(|ui| {
                                                            ui.spacing_mut().item_spacing.x = 12.0;
                                                            let quiet_act = |ui: &mut Ui, icon: Icon, lbl: &str| {
                                                                icons::icon_text_button(
                                                                    ui,
                                                                    icon,
                                                                    lbl,
                                                                    13.5,
                                                                    12.0,
                                                                    [0.0, 26.0],
                                                                    Color32::TRANSPARENT,
                                                                    Stroke::NONE,
                                                                    M3_ON_SURFACE_VAR,
                                                                    M3_ON_SURFACE_VAR,
                                                                    8,
                                                                )
                                                            };
                                                            if quiet_act(ui, Icon::Replay, "Regenerate").clicked() {
                                                                out = MinimalAction::Chat(ChatAction::RegenerateFrom(msg.id));
                                                            }
                                                            if quiet_act(ui, Icon::Play, "Continue").clicked() {
                                                                out = MinimalAction::Chat(ChatAction::ContinueLast);
                                                            }
                                                            if quiet_act(ui, Icon::Branch, "Branch").clicked() {
                                                                out = MinimalAction::Chat(ChatAction::BranchFromMessage(msg.id));
                                                            }
                                                            if icons::subtle_icon_button(ui, Icon::Copy, 14.0, M3_ON_SURFACE_VAR, "Copy").clicked() {
                                                                ui.ctx().copy_text(visible_body.clone());
                                                            }
                                                            if icons::subtle_icon_button(ui, Icon::Edit, 14.0, M3_ON_SURFACE_VAR, "Edit").clicked() {
                                                                state.editing_msg = Some((msg.id, ver.content.clone()));
                                                            }
                                                            if icons::subtle_icon_button(ui, Icon::WandSparkles, 14.0, M3_ON_SURFACE_VAR, "Rewrite from prompt").clicked() {
                                                                state.rewrite_target_msg_id = Some(msg.id);
                                                                state.rewrite_instruction.clear();
                                                                state.rewrite_preset = quick_rewrites.first().cloned();
                                                            }
                                                            if icons::subtle_icon_button(ui, Icon::Delete, 14.0, M3_ON_SURFACE_VAR, "Delete").clicked() {
                                                                out = MinimalAction::Chat(ChatAction::DeleteMessage(msg.id));
                                                            }
                                                        });
                                                    }
                                                }
                                            },
                                        );
                                    });
                                    ui.add_space(18.0);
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
                        .fill(M3_SURFACE_HIGH)
                        .stroke(Stroke::new(1.0, M3_OUTLINE_VAR))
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
                                        out = MinimalAction::Chat(ChatAction::RewriteMessageFromPrompt {
                                            msg_id: rw_id,
                                            instruction: state.rewrite_instruction.clone(),
                                            preset: state.rewrite_preset.clone(),
                                        });
                                        state.rewrite_target_msg_id = None;
                                    }
                                    if ui.button("Cancel").clicked() {
                                        state.rewrite_target_msg_id = None;
                                    }
                                },
                            );
                        });
                });
            }

            ui.add_space(10.0);

            // Floating Rounded Material 3 Composer Card (#25242B, 24px radius, VERTICALLY stacked!)
            let comp_inner_w = (col_w - 36.0).max(240.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                ui.add_space(col_pad);
                Frame::new()
                    .fill(M3_SURFACE_HIGH)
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
                                let comp_resp = ui.add(
                                    TextEdit::multiline(&mut state.input_text)
                                        .frame(Frame::NONE)
                                        .hint_text(
                                            RichText::new("Message model")
                                                .size(14.0)
                                                .color(M3_ON_SURFACE_VAR),
                                        )
                                        .desired_width(comp_inner_w)
                                        .desired_rows(2),
                                );
                                if comp_resp.has_focus()
                                    && enter_send
                                    && !state.input_text.trim().is_empty()
                                    && !is_streaming
                                {
                                    if state.input_text.ends_with('\n') {
                                        state.input_text.pop();
                                    }
                                    out = MinimalAction::Chat(ChatAction::SendOrAppend);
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
                                            M3_ON_SURFACE_VAR,
                                            "Attach image",
                                        )
                                        .clicked()
                                            && let Some(p) = rfd::FileDialog::new()
                                                .add_filter("Images", &["png", "jpg", "jpeg", "webp"])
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
                                                        .color(M3_ON_SURFACE),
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
                                        let think_lbl = if think_on { "Think: on" } else { "Think: off" };
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new(think_lbl)
                                                        .size(12.5)
                                                        .strong()
                                                        .color(if think_on {
                                                            M3_PRIMARY_CONTAINER
                                                        } else {
                                                            M3_ON_SURFACE_VAR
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

                                        // Right side: token count + lavender rounded-square Send/Stop button
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            ui.spacing_mut().item_spacing.x = 10.0;
                                            let send_lbl = if is_streaming { "■" } else { "↑" };
                                            let send_btn = egui::Button::new(
                                                RichText::new(send_lbl)
                                                    .size(15.5)
                                                    .strong()
                                                    .color(M3_ON_PRIMARY_CONTAINER),
                                            )
                                            .fill(M3_PRIMARY_CONTAINER)
                                            .stroke(Stroke::NONE)
                                            .corner_radius(13.0);
                                            if ui.add_sized([36.0, 36.0], send_btn).clicked() {
                                                out = MinimalAction::Chat(if is_streaming {
                                                    ChatAction::StopGeneration
                                                } else {
                                                    ChatAction::SendOrAppend
                                                });
                                            }

                                            let toks = state
                                                .accurate_input_tokens
                                                .unwrap_or_else(|| estimate_tokens(&state.input_text));
                                            ui.label(
                                                RichText::new(format!("{toks} tokens"))
                                                    .size(11.5)
                                                    .color(M3_ON_SURFACE_VAR),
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
            let footer_text = format!(
                "{tps_str} · {used_k:.1}k / {ctx_k:.0}k context · Quick Tinker"
            );
            ui.allocate_ui_with_layout(
                vec2(full_w, 18.0),
                Layout::top_down(Align::Center),
                |ui| {
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(footer_text)
                                    .size(11.0)
                                    .color(M3_ON_SURFACE_VAR),
                            )
                            .fill(Color32::TRANSPARENT)
                            .stroke(Stroke::NONE),
                        )
                        .on_hover_text("Click to open Quick Tinker (Response Depth, KV Engine, Essentials)")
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
) -> bool {
    let fill = if active {
        M3_SURFACE_HIGHEST
    } else {
        Color32::TRANSPARENT
    };
    let left_pad = if indented { 18 } else { 10 };
    let resp = Frame::new()
        .fill(fill)
        .corner_radius(10.0)
        .inner_margin(Margin {
            left: left_pad,
            right: 10,
            top: 7,
            bottom: 7,
        })
        .show(ui, |ui| {
            ui.set_width((ui.available_width() - 4.0).max(80.0));
            ui.add(
                egui::Label::new(
                    RichText::new(&chat.title)
                        .size(12.5)
                        .color(if active { M3_ON_SURFACE } else { M3_ON_SURFACE_VAR }),
                )
                .truncate(),
            );
        })
        .response
        .interact(egui::Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp.clicked()
}

fn m3_segment_pill(ui: &mut Ui, label: &str, active: bool) -> egui::Response {
    let (fill, fg) = if active {
        (M3_PRIMARY_CONTAINER, M3_ON_PRIMARY_CONTAINER)
    } else {
        (M3_SURFACE_CONTAINER, M3_ON_SURFACE_VAR)
    };
    ui.add(
        egui::Button::new(RichText::new(label).size(11.5).strong().color(fg))
            .fill(fill)
            .stroke(if active {
                Stroke::NONE
            } else {
                Stroke::new(1.0, M3_OUTLINE_VAR)
            })
            .corner_radius(12.0),
    )
}
