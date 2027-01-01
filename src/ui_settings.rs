use crate::gguf::format_bytes;
use crate::icons::{self, Icon};
use crate::markdown::render_message_body;
use crate::storage::app_data_dir;
use crate::theme;
use crate::types::*;
use egui::{vec2, Align, Color32, Frame, Layout, Margin, RichText, ScrollArea, Stroke, Ui};

pub struct SettingsUiState {
    pub active_tab: SettingsTab,
    pub backends: Vec<DetectedBackendInfo>,
    pub selected_backend: Option<BackendTarget>,
    pub checking_updates: bool,
    pub last_check_summary: Option<String>,
    pub release_notes_target: Option<BackendTarget>,
    pub pending_ollama_confirm: Option<BackendReleaseInfo>,
    pub easter_egg_clicks: u8,
    pub last_egg_click: Option<std::time::Instant>,
}

impl Default for SettingsUiState {
    fn default() -> Self {
        Self {
            active_tab: SettingsTab::Appearance,
            backends: Vec::new(),
            selected_backend: Some(BackendTarget::LlamaCppCuda),
            checking_updates: false,
            last_check_summary: None,
            release_notes_target: None,
            pending_ollama_confirm: None,
            easter_egg_clicks: 0,
            last_egg_click: None,
        }
    }
}

pub enum SettingsAction {
    None,
    ChangeTheme(AppTheme),
    UnlockClaudeEasterEgg,
    SavePrefs,
    ChangeModelsDir,
    OpenModelsDir,
    OpenAppDataDir,
    ClearHfCaches,
    ImportFromLmStudio,
    ResetPrefsToDefaults,
    RefreshBackends,
    CheckBackendUpdates,
    UpdateBackend(BackendTarget),
    UpdateAllSafeBackends,
    ConfirmOllamaUpdate,
    RollbackBackend(BackendTarget),
    OpenUrl(String),
}

pub fn render_app_settings(
    ui: &mut Ui,
    prefs: &mut AppPreferences,
    state: &mut SettingsUiState,
    telemetry: &SystemTelemetry,
    local_models: &[LocalModelInfo],
) -> SettingsAction {
    let mut action = SettingsAction::None;
    let total_w = ui.available_width().max(520.0);
    let compact = total_w < 860.0;

    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Application Settings")
                .font(theme::display_font(21.0))
                .color(theme::p().heading_fg),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new(format!("Active Theme: {}", prefs.theme.label()))
                    .size(11.5)
                    .color(theme::p().text_muted),
            );
        });
    });
    ui.add_space(8.0);
    ui.separator();
    ui.add_space(10.0);

    let nav_items = [
        (SettingsTab::General, "General"),
        (SettingsTab::Appearance, "Appearance"),
        (SettingsTab::BackendsUpdates, "Backends & Updates"),
        (SettingsTab::DownloadsStorage, "Downloads & Storage"),
        (SettingsTab::Advanced, "Advanced"),
        (SettingsTab::About, "About"),
    ];

    if compact {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
            for (tab, lbl) in nav_items {
                if theme::segmented_button(ui, lbl, state.active_tab == tab).clicked() {
                    state.active_tab = tab;
                    if tab == SettingsTab::BackendsUpdates && state.backends.is_empty() {
                        action = SettingsAction::RefreshBackends;
                    }
                }
            }
        });
        ui.add_space(10.0);
        ScrollArea::vertical()
            .id_salt("app_settings_body")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let act = render_tab_body(ui, prefs, state, telemetry, local_models);
                if !matches!(act, SettingsAction::None) {
                    action = act;
                }
            });
    } else {
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = 20.0;
            let side_w = 196.0;
            ui.vertical(|ui| {
                ui.set_width(side_w);
                ui.set_max_width(side_w);
                Frame::new()
                    .fill(theme::p().bg_panel)
                    .stroke(Stroke::new(1.0, theme::p().border))
                    .corner_radius(6.0)
                    .inner_margin(10.0)
                    .show(ui, |ui| {
                        ui.vertical(|ui| {
                            ui.set_width(side_w - 20.0);
                            ui.spacing_mut().item_spacing.y = 7.0;
                            for (tab, lbl) in nav_items {
                                let active = state.active_tab == tab;
                                let resp = Frame::new()
                                    .fill(if active {
                                        theme::p().selected_blue
                                    } else {
                                        Color32::TRANSPARENT
                                    })
                                    .stroke(if active {
                                        Stroke::new(1.0, theme::p().accent_blue)
                                    } else {
                                        Stroke::NONE
                                    })
                                    .corner_radius(5.0)
                                    .inner_margin(Margin::symmetric(11, 8))
                                    .show(ui, |ui| {
                                        ui.set_width(side_w - 42.0);
                                        ui.label(
                                            RichText::new(lbl)
                                                .size(12.5)
                                                .color(if active {
                                                    theme::p().text_primary
                                                } else {
                                                    theme::p().text_secondary
                                                }),
                                        );
                                    })
                                    .response
                                    .interact(egui::Sense::click())
                                    .on_hover_cursor(egui::CursorIcon::PointingHand);
                                if resp.clicked() {
                                    state.active_tab = tab;
                                    if tab == SettingsTab::BackendsUpdates
                                        && state.backends.is_empty()
                                    {
                                        action = SettingsAction::RefreshBackends;
                                    }
                                }
                            }
                        });
                    });
            });

            let body_w = (total_w - side_w - 32.0).max(320.0);
            ui.vertical(|ui| {
                ui.set_width(body_w);
                ui.set_max_width(body_w);
                ScrollArea::vertical()
                    .id_salt("app_settings_body")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.set_width(body_w);
                        ui.set_max_width(body_w);
                        let act = render_tab_body(ui, prefs, state, telemetry, local_models);
                        if !matches!(act, SettingsAction::None) {
                            action = act;
                        }
                    });
            });
        });
    }

    // Release notes modal
    if let Some(target) = state.release_notes_target {
        let mut open = true;
        if let Some(b) = state.backends.iter().find(|b| b.target == target).cloned()
            && let Some(rel) = b.release
        {
            egui::Window::new(format!("{} — Release {}", b.name, rel.tag))
                .open(&mut open)
                .default_size([560.0, 420.0])
                .show(ui.ctx(), |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("Published: {}", rel.published_at))
                                .size(11.5)
                                .color(theme::p().text_muted),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if theme::outline_button(ui, "Open on GitHub").clicked() {
                                action = SettingsAction::OpenUrl(rel.html_url.clone());
                            }
                        });
                    });
                    ui.separator();
                    ScrollArea::vertical()
                        .id_salt("release_notes_scroll")
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            render_message_body(
                                ui,
                                &rel.release_notes,
                                OutputRenderMode::Markdown,
                               false,
                                "rel_notes_md",
                            );
                        });
                });
        } else {
            open = false;
        }
        if !open {
            state.release_notes_target = None;
        }
    }

    // Explicit Ollama confirmation modal (never silently overwrite external install)
    if let Some(rel) = state.pending_ollama_confirm.clone() {
        let ollama_running = state
            .backends
            .iter()
            .find(|b| b.target == BackendTarget::Ollama)
            .map(|b| b.is_running)
            .unwrap_or(false);
        let cur_ver = state
            .backends
            .iter()
            .find(|b| b.target == BackendTarget::Ollama)
            .map(|b| b.installed_version.clone())
            .unwrap_or_else(|| "Unknown".to_string());

        let mut close_confirm = false;
        egui::Window::new("Confirm External Ollama Update")
            .collapsible(false)
            .resizable(false)
            .default_width(460.0)
            .show(ui.ctx(), |ui| {
                ui.label(
                    RichText::new(format!("Installed: {cur_ver}\nTarget official release: {}", rel.tag))
                        .size(12.5)
                        .color(theme::p().text_primary),
                );
                ui.add_space(6.0);
                if ollama_running {
                    ui.label(
                        RichText::new(
                            "Warning: Ollama appears to be running right now. Finish active generations before running the upgrade.",
                        )
                        .size(12.0)
                        .color(theme::p().accent_amber),
                    );
                    ui.add_space(4.0);
                }
                ui.label(
                    RichText::new(
                        "Ollama is managed as an external installation. Upgrading via official Windows `winget` or the official OllamaSetup.exe installer preserves your downloaded Ollama models in %USERPROFILE%\\.ollama\\models.",
                    )
                    .size(12.0)
                    .color(theme::p().text_secondary),
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if theme::primary_blue_button(ui, "Run Official winget Upgrade").clicked() {
                        action = SettingsAction::ConfirmOllamaUpdate;
                        close_confirm = true;
                    }
                    if theme::outline_button(ui, "Open Official Release").clicked() {
                        action = SettingsAction::OpenUrl(rel.html_url.clone());
                        close_confirm = true;
                    }
                    if theme::outline_button(ui, "Cancel").clicked() {
                        close_confirm = true;
                    }
                });
            });
        if close_confirm {
            state.pending_ollama_confirm = None;
        }
    }

    action
}

fn render_tab_body(
    ui: &mut Ui,
    prefs: &mut AppPreferences,
    state: &mut SettingsUiState,
    telemetry: &SystemTelemetry,
    local_models: &[LocalModelInfo],
) -> SettingsAction {
    let mut action = SettingsAction::None;
    ui.spacing_mut().item_spacing.y = 9.0;
    match state.active_tab {
        SettingsTab::General => {
            theme::card_frame().show(ui, |ui| {
                ui.label(
                    RichText::new("Startup & Application Behavior")
                        .size(14.0)
                        .strong()
                        .color(theme::p().heading_fg),
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Default startup page:")
                            .size(12.5)
                            .color(theme::p().text_secondary),
                    );
                    egui::ComboBox::from_id_salt("settings_startup_page")
                        .selected_text(format!("{:?}", prefs.startup_page))
                        .show_ui(ui, |ui| {
                            for (tab, lbl) in [
                                (NavTab::Home, "Home (Discovery)"),
                                (NavTab::Search, "Search Hugging Face"),
                                (NavTab::Chat, "AI Chat"),
                                (NavTab::Her, "Her (Living Neural Memory)"),
                                (NavTab::MultiModel, "Multi Model"),
                                (NavTab::LocalServer, "Local Server"),
                                (NavTab::MyModels, "My Models"),
                                (NavTab::Settings, "Application Settings"),
                                (NavTab::Stats, "Stats & Memory"),
                            ] {
                                if ui.selectable_value(&mut prefs.startup_page, tab, lbl).changed() {
                                    action = SettingsAction::SavePrefs;
                                }
                            }
                        });
                });
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if theme::outline_button(ui, "Import LM Studio Chats & Presets").clicked()
                    {
                        action = SettingsAction::ImportFromLmStudio;
                    }
                    if theme::outline_button(ui, "Open App Data Folder").clicked() {
                        action = SettingsAction::OpenAppDataDir;
                    }
                });
            });

            ui.add_space(14.0);
            theme::card_frame().show(ui, |ui| {
                ui.label(
                    RichText::new("Default Local Server Endpoint")
                        .size(14.0)
                        .strong()
                        .color(theme::p().heading_fg),
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Host").size(12.0).color(theme::p().text_secondary))
                        .on_hover_text("Bind address for local llama-server (127.0.0.1 = local machine only; 0.0.0.0 = expose on LAN).");
                    if ui
                        .add(egui::TextEdit::singleline(&mut prefs.server_host).desired_width(140.0))
                        .on_hover_text("Server listen IP/hostname. Keep 127.0.0.1 for private local use.")
                        .changed()
                    {
                        action = SettingsAction::SavePrefs;
                    }
                    ui.label(RichText::new("Port").size(12.0).color(theme::p().text_secondary))
                        .on_hover_text("TCP port for local llama-server HTTP API.");
                    if ui
                        .add(egui::DragValue::new(&mut prefs.server_port).range(1024..=65535))
                        .on_hover_text("Server listen port (1024-65535). Change if 1234 conflicts with another local tool.")
                        .changed()
                    {
                        action = SettingsAction::SavePrefs;
                    }
                    if ui
                        .checkbox(&mut prefs.server_cors, "Enable CORS (*)")
                        .on_hover_text("Enable: allows external web apps/extensions on localhost to call this server; Disable: blocks browser cross-origin access.")
                        .changed()
                    {
                        action = SettingsAction::SavePrefs;
                    }
                });
            });
        }
        SettingsTab::Appearance => {
            theme::card_frame().show(ui, |ui| {
                ui.vertical(|ui| {
                    ui.set_width(ui.available_width());
                    let heading_resp = ui.add(
                        egui::Label::new(
                            RichText::new("Theme & Typography")
                                .size(14.5)
                                .strong()
                                .color(theme::p().heading_fg),
                        )
                        .sense(egui::Sense::click()),
                    );
                    if heading_resp.clicked() {
                        let within = state
                            .last_egg_click
                            .is_some_and(|t| t.elapsed().as_secs_f32() < 3.5);
                        state.easter_egg_clicks = if within {
                            state.easter_egg_clicks.saturating_add(1)
                        } else {
                            1
                        };
                        state.last_egg_click = Some(std::time::Instant::now());
                        if state.easter_egg_clicks >= 5 {
                            state.easter_egg_clicks = 0;
                            action = SettingsAction::UnlockClaudeEasterEgg;
                        }
                    }
                    ui.add_space(4.0);
                    ui.add(
                        egui::Label::new(
                            RichText::new(
                                "Switch immediately without restarting. Preserves the studio workflow while adapting Orchord surfaces, gradients, and reading fonts.",
                            )
                            .size(12.0)
                            .color(theme::p().text_secondary),
                        )
                        .wrap(),
                    );
                });
                ui.add_space(14.0);

                // Separate UI Mode Switcher (Classic Studio vs Minimal Material 3 Decluttered)
                Frame::new()
                    .fill(theme::p().bg_input)
                    .stroke(Stroke::new(1.0, theme::p().border_subtle))
                    .corner_radius(8.0)
                    .inner_margin(egui::Margin::symmetric(12, 10))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new("Chat UI Layout")
                                    .size(12.5)
                                    .strong()
                                    .color(theme::p().text_primary),
                            );
                            ui.add_space(8.0);
                            for mode in [UiLayoutMode::Classic, UiLayoutMode::Minimal] {
                                let active = prefs.ui_layout_mode == mode;
                                if theme::segmented_button(ui, mode.label(), active)
                                    .on_hover_text(match mode {
                                        UiLayoutMode::Classic => "Full Classic Orchord Studio layout (unchanged).",
                                        UiLayoutMode::Minimal => "Separate decluttered Material 3 chat UI with only essential controls (KV engine, 7-stage Depth slider, Thinking, Quick-Tinker drawer).",
                                    })
                                    .clicked()
                                    && !active
                                {
                                    prefs.ui_layout_mode = mode;
                                    action = SettingsAction::SavePrefs;
                                }
                            }
                        });
                    });
                ui.add_space(14.0);

                let mut theme_cards = vec![
                    (
                        AppTheme::OrchordMidnight,
                        "Orchord Dark (Default)",
                        "Warm charcoal canvas (#1C1B19), softly elevated card bubbles (#242320), indigo-lavender accents (#8A93F0), DM Sans UI + Source Serif 4 SmText replies + IBM Plex Mono stats.",
                    ),
                    (
                        AppTheme::OrchordLight,
                        "Orchord Light",
                        "Warm paper canvas (#F5F2EB), parchment sidebar & rail (#EDE9E0), soft ivory cards (#FAF8F3), indigo accent (#4B55C8), DM Sans UI + Source Serif 4 Text replies.",
                    ),
                    (
                        AppTheme::OrchordMidnightBlue,
                        "Orchord Midnight Blue (Gradient)",
                        "Atmospheric multi-stop midnight blue gradient canvas, translucent navy cards, sky-blue highlights, Orchord typography stack.",
                    ),
                    (
                        AppTheme::Classic,
                        "Classic",
                        "Original slate blue-grey workspace, compact Inter typography, high information density.",
                    ),
                ];

                if prefs.claude_easter_egg_unlocked
                    || matches!(prefs.theme, AppTheme::Paper | AppTheme::Charcoal)
                {
                    theme_cards.push((
                        AppTheme::Charcoal,
                        "Charcoal",
                        "Warm charcoal canvas, terracotta highlights, Anthropic typography stack & Ollama llama mascot.",
                    ));
                    theme_cards.push((
                        AppTheme::Paper,
                        "Paper",
                        "Warm cream ivory, parchment sidebars, restrained terracotta, Anthropic typography stack & Ollama llama mascot.",
                    ));
                }

                for (kind, title, desc) in theme_cards {
                    let pal = theme::palette_for(kind);
                    let (bg_swatch, acc_swatch) = (pal.bg_main, pal.accent_blue);
                    let active = prefs.theme == kind;
                    let card_resp = Frame::new()
                        .fill(if active {
                            theme::p().selected_chat_bg
                        } else {
                            theme::p().bg_input
                        })
                        .stroke(Stroke::new(
                            1.0,
                            if active {
                                theme::p().accent_blue_border
                            } else {
                                theme::p().border
                            },
                        ))
                        .corner_radius(6.0)
                        .inner_margin(egui::Margin::symmetric(10, 7))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                // Compact two-tone swatch
                                let (sw_rect, _) =
                                    ui.allocate_exact_size(vec2(32.0, 22.0), egui::Sense::hover());
                                ui.painter().rect_filled(sw_rect, 4.0, bg_swatch);
                                let acc_rect = egui::Rect::from_min_max(
                                    egui::pos2(sw_rect.center().x, sw_rect.top()),
                                    sw_rect.max,
                                );
                                ui.painter().rect_filled(acc_rect, 3.0, acc_swatch);
                                ui.painter().rect_stroke(
                                    sw_rect,
                                    4.0,
                                    Stroke::new(1.0, theme::p().border_strong),
                                    egui::StrokeKind::Inside,
                                );

                                ui.vertical(|ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(title)
                                                .size(12.5)
                                                .strong()
                                                .color(theme::p().text_primary),
                                        );
                                        if active {
                                            theme::pill_badge_bordered(
                                                ui,
                                                "Active",
                                                theme::p().tag_bg,
                                                theme::p().tag_border,
                                                theme::p().tag_fg,
                                            );
                                        }
                                    });
                                    ui.label(
                                        RichText::new(desc)
                                            .size(11.0)
                                            .color(theme::p().text_secondary),
                                    );
                                });
                            });
                        })
                        .response
                        .interact(egui::Sense::click())
                        .on_hover_cursor(egui::CursorIcon::PointingHand);
                    if card_resp.clicked() && prefs.theme != kind {
                        action = SettingsAction::ChangeTheme(kind);
                    }
                    ui.add_space(5.0);
                }
            });

            ui.add_space(14.0);
            theme::card_frame().show(ui, |ui| {
                ui.vertical(|ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Chat Typography & Line Spacing")
                                .size(14.5)
                                .strong()
                                .color(theme::p().heading_fg),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if theme::outline_button(ui, "Reset Default (18 px / 1.65x)")
                                .clicked()
                            {
                                prefs.chat_font_size = 18.0;
                                prefs.chat_line_height_mult = 1.65;
                                theme::set_chat_typography(
                                    prefs.chat_font_size,
                                    prefs.chat_line_height_mult,
                                );
                                action = SettingsAction::SavePrefs;
                            }
                        });
                    });
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(
                            "Adjust reading font size and line height across user messages (DM Sans) and assistant replies (Source Serif 4).",
                        )
                        .size(12.0)
                        .color(theme::p().text_secondary),
                    );
                    ui.add_space(12.0);

                    let mut typo_changed = false;
                    egui::Grid::new("appearance_typo_grid")
                        .num_columns(3)
                        .spacing([14.0, 10.0])
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new("Chat Font Size")
                                    .size(12.5)
                                    .color(theme::p().text_primary),
                            )
                            .on_hover_text("Base reading size for user & AI messages. Increase: larger, easier-to-read text; Decrease: fits more conversation on screen.");
                            if ui
                                .add(
                                    egui::Slider::new(&mut prefs.chat_font_size, 13.0..=24.0)
                                        .step_by(0.5)
                                        .show_value(false),
                                )
                                .on_hover_text("Increase: larger prose font size (up to 24 px); Decrease: tighter, higher information density (down to 13 px).")
                                .changed()
                            {
                                typo_changed = true;
                            }
                            ui.label(
                                RichText::new(format!("{:.1} px", prefs.chat_font_size))
                                    .font(theme::stats_font(12.0))
                                    .color(theme::p().text_secondary),
                            );
                            ui.end_row();

                            ui.label(
                                RichText::new("Line Spacing")
                                    .size(12.5)
                                    .color(theme::p().text_primary),
                            )
                            .on_hover_text("Vertical line-height multiplier. Increase: more generous breathing room between lines; Decrease: tighter compact paragraphs.");
                            if ui
                                .add(
                                    egui::Slider::new(
                                        &mut prefs.chat_line_height_mult,
                                        1.25..=2.10,
                                    )
                                    .step_by(0.05)
                                    .show_value(false),
                                )
                                .on_hover_text("Increase: adds vertical line spacing up to 2.10x; Decrease: tightens line spacing down to 1.25x.")
                                .changed()
                            {
                                typo_changed = true;
                            }
                            ui.label(
                                RichText::new(format!(
                                    "{:.2}x ({:.1} px)",
                                    prefs.chat_line_height_mult,
                                    prefs.chat_font_size * prefs.chat_line_height_mult
                                ))
                                .font(theme::stats_font(12.0))
                                .color(theme::p().text_secondary),
                            );
                            ui.end_row();
                        });

                    if typo_changed {
                        theme::set_chat_typography(
                            prefs.chat_font_size,
                            prefs.chat_line_height_mult,
                        );
                        action = SettingsAction::SavePrefs;
                    }

                    ui.add_space(12.0);
                    ui.label(
                        RichText::new("Live Typography Sample")
                            .size(11.5)
                            .strong()
                            .color(theme::p().text_muted),
                    );
                    ui.add_space(6.0);
                    Frame::new()
                        .fill(theme::p().bg_main)
                        .stroke(Stroke::new(1.0, theme::p().border))
                        .corner_radius(6.0)
                        .inner_margin(14.0)
                        .show(ui, |ui| {
                            ui.set_width((ui.available_width() - 28.0).max(160.0));
                            ui.label(
                                RichText::new("USER (DM Sans)")
                                    .font(theme::stats_font(10.5))
                                    .color(theme::p().text_muted),
                            );
                            ui.add_space(3.0);
                            crate::markdown::render_message_body_styled(
                                ui,
                                "Did she say anything before stepping through the doorway?",
                                OutputRenderMode::Markdown,
                                false,
                                "settings_typo_preview_user",
                                false,
                            );
                            ui.add_space(10.0);
                            Frame::new()
                                .fill(theme::p().bg_ai_surface)
                                .stroke(Stroke::new(1.0, theme::p().border_subtle))
                                .corner_radius(6.0)
                                .inner_margin(12.0)
                                .show(ui, |ui| {
                                    ui.set_width((ui.available_width() - 24.0).max(140.0));
                                    ui.label(
                                        RichText::new("ASSISTANT (Source Serif 4)")
                                            .font(theme::stats_font(10.5))
                                            .color(theme::p().text_muted),
                                    );
                                    ui.add_space(3.0);
                                    crate::markdown::render_message_body_styled(
                                        ui,
                                        "Geetanjali: *she* hesitated near the threshold. *fiercely* No lantern burned inside.\n\nOnly the rain answered across the quiet stones.",
                                        OutputRenderMode::Markdown,
                                        false,
                                        "settings_typo_preview_ai",
                                        true,
                                    );
                                });
                        });
                });
            });
        }
        SettingsTab::BackendsUpdates => {
            theme::card_frame().show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                    if icons::icon_text_button(
                        ui,
                        Icon::Refresh,
                        if state.checking_updates {
                            "Checking..."
                        } else {
                            "Check for Updates"
                        },
                        13.5,
                        12.0,
                        [142.0, 28.0],
                        theme::p().accent_blue,
                        Stroke::new(1.0, theme::p().accent_blue_hover),
                        theme::p().text_on_accent,
                        theme::p().text_on_accent,
                        4,
                    )
                    .clicked()
                        && !state.checking_updates
                    {
                        action = SettingsAction::CheckBackendUpdates;
                    }

                    let sel_info = state
                        .selected_backend
                        .and_then(|t| state.backends.iter().find(|b| b.target == t))
                        .cloned();

                    let can_update_sel = sel_info
                        .as_ref()
                        .map(|b| {
                            !b.update_busy
                                && b.release.is_some()
                                && b.target != BackendTarget::LlamaCppCustom
                                && (b.can_auto_update || (b.target == BackendTarget::Ollama && b.installed))
                        })
                        .unwrap_or(false);
                    ui.add_enabled_ui(can_update_sel, |ui| {
                        if theme::outline_button_sized(ui, "Update Selected Backend", [164.0, 28.0])
                            .clicked()
                            && let Some(b) = &sel_info
                        {
                            if b.target == BackendTarget::Ollama {
                                if let Some(rel) = &b.release {
                                    state.pending_ollama_confirm = Some(rel.clone());
                                }
                            } else {
                                action = SettingsAction::UpdateBackend(b.target);
                            }
                        }
                    });

                    let any_safe_update = state.backends.iter().any(|b| {
                        b.can_auto_update
                            && b.installed
                            && b.update_available == Some(true)
                            && !b.update_busy
                    });
                    ui.add_enabled_ui(any_safe_update, |ui| {
                        if theme::outline_button_sized(ui, "Update All Bundled", [134.0, 28.0])
                            .on_hover_text("Safely updates outdated bundled llama.cpp backends with SHA-256 verification and automatic rollback")
                            .clicked()
                        {
                            action = SettingsAction::UpdateAllSafeBackends;
                        }
                    });

                    let has_rel_notes = sel_info
                        .as_ref()
                        .and_then(|b| b.release.as_ref())
                        .is_some();
                    ui.add_enabled_ui(has_rel_notes, |ui| {
                        if theme::outline_button_sized(ui, "View Release Notes", [134.0, 28.0])
                            .clicked()
                            && let Some(b) = &sel_info
                        {
                            state.release_notes_target = Some(b.target);
                        }
                    });

                    let can_rb = sel_info
                        .as_ref()
                        .map(|b| b.can_rollback && !b.update_busy)
                        .unwrap_or(false);
                    ui.add_enabled_ui(can_rb, |ui| {
                        if theme::outline_button_sized(ui, "Rollback Previous", [124.0, 28.0])
                            .clicked()
                            && let Some(b) = &sel_info
                        {
                            action = SettingsAction::RollbackBackend(b.target);
                        }
                    });

                    if theme::outline_button_sized(ui, "Rescan", [68.0, 28.0]).clicked() {
                        action = SettingsAction::RefreshBackends;
                    }
                });

                if let Some(summary) = &state.last_check_summary {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(summary)
                            .size(11.5)
                            .color(theme::p().text_secondary),
                    );
                }
            });

            ui.add_space(14.0);

            if state.backends.is_empty() {
                ui.label(
                    RichText::new("Detecting installed backends...")
                        .size(12.0)
                        .color(theme::p().text_muted),
                );
            }

            let backends_snapshot = state.backends.clone();
            for b in backends_snapshot {
                let selected = state.selected_backend == Some(b.target);
                let card_resp = Frame::new()
                    .fill(if selected {
                        theme::p().selected_blue
                    } else {
                        theme::p().bg_panel
                    })
                    .stroke(Stroke::new(
                        1.0,
                        if selected {
                            theme::p().accent_blue
                        } else {
                            theme::p().border
                        },
                    ))
                    .corner_radius(6.0)
                    .inner_margin(12.0)
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(&b.name)
                                    .size(13.5)
                                    .strong()
                                    .color(theme::p().text_primary),
                            );
                            if b.is_running {
                                theme::pill_badge_bordered(
                                    ui,
                                    "Running",
                                    theme::p().accent_green_bg,
                                    theme::p().accent_green,
                                    theme::p().accent_green,
                                );
                            } else {
                                theme::pill_badge(
                                    ui,
                                    "Stopped",
                                    theme::p().bg_input,
                                    theme::p().text_muted,
                                );
                            }
                            match b.update_available {
                                Some(true) => theme::pill_badge_bordered(
                                    ui,
                                    "Update available",
                                    theme::p().accent_amber_bg,
                                    theme::p().accent_amber,
                                    theme::p().accent_amber,
                                ),
                                Some(false) if b.installed => theme::pill_badge_bordered(
                                    ui,
                                    "Up to date",
                                    theme::p().accent_green_bg,
                                    theme::p().accent_green,
                                    theme::p().accent_green,
                                ),
                                _ => theme::pill_badge(
                                    ui,
                                    if b.installed { "Installed" } else { "Not installed" },
                                    theme::p().bg_input,
                                    theme::p().text_secondary,
                                ),
                            }
                            if b.can_rollback {
                                theme::pill_badge(
                                    ui,
                                    "Backup ready",
                                    theme::p().bg_input,
                                    theme::p().accent_teal_fg,
                                );
                            }
                        });

                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(format!(
                                "Installed version: {}   •   Source: {}",
                                b.installed_version, b.install_source
                            ))
                            .size(11.5)
                            .color(theme::p().text_secondary),
                        );
                        ui.label(
                            RichText::new(format!("Executable path: {}", b.exe_path))
                                .size(11.0)
                                .monospace()
                                .color(theme::p().text_muted),
                        );
                        let latest_lbl = b
                            .latest_version
                            .as_deref()
                            .unwrap_or("Not checked yet (click Check for Updates)");
                        ui.label(
                            RichText::new(format!(
                                "Latest supported release: {latest_lbl}   •   Update status: {}",
                                b.update_status
                            ))
                            .size(11.5)
                            .color(theme::p().text_secondary),
                        );
                    })
                    .response
                    .interact(egui::Sense::click())
                    .on_hover_cursor(egui::CursorIcon::PointingHand);
                if card_resp.clicked() {
                    state.selected_backend = Some(b.target);
                }
                ui.add_space(10.0);
            }
        }
        SettingsTab::DownloadsStorage => {
            theme::card_frame().show(ui, |ui| {
                ui.label(
                    RichText::new("Model & Cache Storage")
                        .size(14.0)
                        .strong()
                        .color(theme::p().heading_fg),
                );
                ui.add_space(12.0);
                let total_bytes: u64 = local_models.iter().map(|m| m.size_bytes).sum();
                ui.label(
                    RichText::new(format!(
                        "Models folder: {} ({} files, {})",
                        prefs.models_dir,
                        local_models.len(),
                        format_bytes(total_bytes)
                    ))
                    .size(12.0)
                    .color(theme::p().text_secondary),
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if theme::outline_button(ui, "Change Models Folder").clicked() {
                        action = SettingsAction::ChangeModelsDir;
                    }
                    if theme::outline_button(ui, "Open Models Folder").clicked() {
                        action = SettingsAction::OpenModelsDir;
                    }
                    if theme::outline_button(ui, "Clear HF Discovery & Search Caches").clicked() {
                        action = SettingsAction::ClearHfCaches;
                    }
                });
            });
        }
        SettingsTab::Advanced => {
            theme::card_frame().show(ui, |ui| {
                ui.label(
                    RichText::new("Diagnostics & Hardware Telemetry")
                        .size(14.0)
                        .strong()
                        .color(theme::p().heading_fg),
                );
                ui.add_space(10.0);
                ui.label(
                    RichText::new(format!(
                        "GPU: {}\nVRAM: {:.0} / {:.0} MB   •   System RAM: {:.2} / {:.2} GB\nApp Data Dir: {}",
                        if telemetry.gpu_name.is_empty() { "Not detected" } else { &telemetry.gpu_name },
                        telemetry.vram_used_mb,
                        telemetry.vram_total_mb,
                        telemetry.ram_used_gb,
                        telemetry.ram_total_gb,
                        app_data_dir().display()
                    ))
                    .size(12.0)
                    .color(theme::p().text_secondary),
                );
                ui.add_space(12.0);
                if theme::outline_button(ui, "Reset Application Preferences to Defaults").clicked()
                {
                    action = SettingsAction::ResetPrefsToDefaults;
                }
            });
        }
        SettingsTab::About => {
            theme::card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    let egg_logo = ui
                        .add(icons::orchord_logo(28.0).sense(egui::Sense::click()))
                        .on_hover_cursor(egui::CursorIcon::PointingHand);
                    if egg_logo.clicked() {
                        let within = state
                            .last_egg_click
                            .is_some_and(|t| t.elapsed().as_secs_f32() < 3.5);
                        state.easter_egg_clicks = if within {
                            state.easter_egg_clicks.saturating_add(1)
                        } else {
                            1
                        };
                        state.last_egg_click = Some(std::time::Instant::now());
                        if state.easter_egg_clicks >= 5 {
                            state.easter_egg_clicks = 0;
                            action = SettingsAction::UnlockClaudeEasterEgg;
                        }
                    }
                    ui.label(
                        RichText::new(concat!("Orchord v", env!("CARGO_PKG_VERSION")))
                            .font(theme::display_font(19.0))
                            .color(theme::p().heading_fg),
                    );
                });
                ui.add_space(10.0);
                ui.label(
                    RichText::new(
                        "Native Rust/egui local LLM workstation orchestrating GGUF inference via llama.cpp (`llama-server.exe`), Flash Attention, KV cache quantisation, live Hugging Face model discovery, context-isolated response rewriting, hierarchical story summarization, passive memory telemetry, and staged backend updates.",
                    )
                    .size(12.5)
                    .color(theme::p().text_secondary),
                );
                ui.add_space(10.0);
                ui.label(
                    RichText::new(
                        "Typography & Icons (Verified Open Licences):\n• Orchord Stack: DM Sans (UI & User turns), Source Serif 4 Text / SmText (Replies & Real Italics), Fraunces (Display headings), IBM Plex Mono (Code & Telemetry) — SIL Open Font License 1.1\n• Classic Stack: Inter + IBM Plex Mono — SIL OFL 1.1\n• Icons: Lucide Icons (ISC License)",
                    )
                    .size(11.5)
                    .color(theme::p().text_muted),
                );
            });
        }
    }
    action
}
