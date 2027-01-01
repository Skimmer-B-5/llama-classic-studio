use super::*;
pub fn render_my_models(
    ui: &mut Ui,
    state: &mut PagesState,
    models: &[LocalModelInfo],
    historical_missing: &[HistoricalModelEntry],
    models_dir: &str,
    presets: &[PresetConfig],
) -> PageAction {
    let mut action = PageAction::None;

    let total_bytes: u64 = models.iter().map(|m| m.size_bytes).sum();
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("My Models")
                .font(theme::display_font(22.0))
                .color(theme::p().heading_fg),
        );
        ui.label(
            RichText::new(format!(
                "You have {} models, taking up {} of disk space.",
                models.len(),
                format_bytes(total_bytes)
            ))
            .size(12.5)
            .color(theme::p().text_muted),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            Frame::new()
                .fill(theme::p().bg_input)
                .stroke(Stroke::new(1.0, theme::p().border))
                .corner_radius(5.0)
                .inner_margin(Margin::symmetric(8, 3))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.add(icons::svg_image(Icon::Search, 13.0, theme::p().text_muted));
                        ui.add_sized(
                            [170.0, 20.0],
                            TextEdit::singleline(&mut state.my_models_filter)
                                .frame(Frame::NONE)
                                .hint_text(RichText::new("Filter").color(theme::p().text_muted)),
                        );
                    });
                });

            if icons::icon_text_button(
                ui,
                Icon::Refresh,
                "Refresh",
                14.0,
                11.5,
                [82.0, 28.0],
                theme::p().bg_panel,
                Stroke::new(1.0, theme::p().border),
                theme::p().text_primary,
                theme::p().text_secondary,
                4,
            )
            .clicked()
            {
                action = PageAction::RescanModels;
            }
            if theme::outline_button(ui, "Import LM Studio Chats/Presets").clicked() {
                action = PageAction::ImportFromLmStudio;
            }
        });
    });

    ui.add_space(8.0);
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("Local models folder")
                .size(12.0)
                .color(theme::p().text_secondary),
        );
        let mut dir_ro = models_dir.to_string();
        ui.add_enabled(
            false,
            TextEdit::singleline(&mut dir_ro).desired_width(310.0),
        );
        if theme::outline_button_sized(ui, "Change", [68.0, 26.0]).clicked() {
            action = PageAction::ChangeModelsDir;
        }
        if theme::outline_button_sized(ui, "Show in File Explorer", [145.0, 26.0]).clicked() {
            action = PageAction::OpenModelsDirInExplorer;
        }

        // Compact dropdown for historical models used in the past but no longer on disk
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let hist_lbl = format!("Historical Models ({})", historical_missing.len());
            let hist_resp = icons::text_icon_button(
                ui,
                &hist_lbl,
                Icon::ChevronDown,
                13.0,
                11.5,
                [162.0, 26.0],
                theme::p().bg_panel,
                Stroke::new(1.0, theme::p().border_strong),
                theme::p().text_primary,
                theme::p().text_secondary,
                4,
            )
            .on_hover_text(
                "Previously used models no longer present on this system",
            );
            let hist_popup = egui::Popup::menu(&hist_resp)
                .width(380.0)
                .gap(4.0)
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                .frame(
                    Frame::new()
                        .fill(theme::p().bg_panel)
                        .stroke(Stroke::new(1.0, theme::p().border_strong))
                        .corner_radius(6)
                        .inner_margin(8),
                );
            hist_popup.show(|ui| {
                ui.label(
                    RichText::new("Previously Used Models (Not on Disk)")
                        .size(12.0)
                        .strong()
                        .color(theme::p().text_primary),
                );
                ui.add_space(4.0);
                if historical_missing.is_empty() {
                    ui.label(
                        RichText::new(
                            "No missing historical models recorded yet. Past models from chats or deleted local models appear here.",
                        )
                        .size(11.0)
                        .color(theme::p().text_muted),
                    );
                } else {
                    ScrollArea::vertical()
                        .id_salt("historical_models_dropdown_scroll")
                        .max_height(260.0)
                        .show(ui, |ui| {
                            for entry in historical_missing {
                                Frame::new()
                                    .fill(theme::p().bg_input)
                                    .stroke(Stroke::new(1.0, theme::p().border_subtle))
                                    .corner_radius(4.0)
                                    .inner_margin(Margin::symmetric(8, 6))
                                    .show(ui, |ui| {
                                        ui.set_width(344.0);
                                        ui.horizontal(|ui| {
                                            ui.vertical(|ui| {
                                                ui.set_max_width(210.0);
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(&entry.display_name)
                                                            .size(12.0)
                                                            .color(theme::p().text_primary),
                                                    )
                                                    .truncate(),
                                                );
                                                let mut meta_parts = Vec::new();
                                                if !entry.quant.is_empty() && entry.quant != "GGUF" {
                                                    meta_parts.push(entry.quant.clone());
                                                }
                                                if entry.size_bytes > 0 {
                                                    meta_parts.push(format_bytes(entry.size_bytes));
                                                }
                                                if let Some(dt) = DateTime::from_timestamp_millis(
                                                    entry.last_used_at,
                                                ) {
                                                    meta_parts.push(
                                                        dt.format("%Y-%m-%d").to_string(),
                                                    );
                                                }
                                                if !meta_parts.is_empty() {
                                                    ui.label(
                                                        RichText::new(meta_parts.join(" • "))
                                                            .size(10.5)
                                                            .color(theme::p().text_muted),
                                                    );
                                                }
                                            });
                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    if icons::subtle_icon_button(
                                                        ui,
                                                        Icon::Close,
                                                        11.5,
                                                        theme::p().text_muted,
                                                        "Remove from history",
                                                    )
                                                    .clicked()
                                                    {
                                                        action = PageAction::RemoveHistoricalModel(
                                                            entry.path.clone(),
                                                        );
                                                    }
                                                    if ui
                                                        .small_button("Find on HF")
                                                        .on_hover_text(
                                                            "Search Hugging Face for this model",
                                                        )
                                                        .clicked()
                                                    {
                                                        let stem = entry
                                                            .display_name
                                                            .split(['/', '\\'])
                                                            .next_back()
                                                            .unwrap_or(&entry.display_name)
                                                            .trim_end_matches(".gguf")
                                                            .to_string();
                                                        action = PageAction::RunSearch(
                                                            stem,
                                                            "downloads".to_string(),
                                                        );
                                                        ui.close();
                                                    }
                                                },
                                            );
                                        });
                                    });
                                ui.add_space(4.0);
                            }
                        });
                }
            });
        });
    });
    ui.add_space(6.0);
    ui.separator();

    let filter = state.my_models_filter.trim().to_ascii_lowercase();
    let matches_filter = |m: &LocalModelInfo| {
        filter.is_empty()
            || m.display_name.to_ascii_lowercase().contains(&filter)
            || m.arch.to_ascii_lowercase().contains(&filter)
            || m.quant.to_ascii_lowercase().contains(&filter)
    };

    let vision_models: Vec<&LocalModelInfo> = models
        .iter()
        .filter(|m| m.is_vision && !m.is_mmproj && !m.is_embedding && matches_filter(m))
        .collect();
    let llm_models: Vec<&LocalModelInfo> = models
        .iter()
        .filter(|m| !m.is_vision && !m.is_mmproj && !m.is_embedding && matches_filter(m))
        .collect();
    let embed_models: Vec<&LocalModelInfo> = models
        .iter()
        .filter(|m| m.is_embedding && matches_filter(m))
        .collect();
    let mmproj_models: Vec<&LocalModelInfo> = models
        .iter()
        .filter(|m| m.is_mmproj && matches_filter(m))
        .collect();

    ScrollArea::vertical()
        .id_salt("my_models_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let mut render_group = |title: &str, group: &[&LocalModelInfo]| {
                if group.is_empty() {
                    return;
                }
                ui.add_space(10.0);
                ui.label(RichText::new(title).size(14.0).color(theme::p().text_secondary));
                ui.add_space(5.0);
                for m in group {
                    Frame::new()
                        .fill(theme::p().bg_panel)
                        .stroke(Stroke::new(1.0, theme::p().border))
                        .corner_radius(5.0)
                        .inner_margin(Margin::symmetric(12, 8))
                        .show(ui, |ui| {
                            let row_w = ui.available_width();
                            let compact_row = row_w < 920.0;
                            ui.horizontal(|ui| {
                                let left_w = if compact_row {
                                    (row_w * 0.44).max(180.0)
                                } else {
                                    (row_w - 540.0).max(220.0)
                                };
                                ui.horizontal(|ui| {
                                    ui.set_width(left_w);
                                    ui.set_max_width(left_w);
                                    ui.set_clip_rect(ui.max_rect().intersect(ui.clip_rect()));
                                    theme::pill_badge_bordered(
                                        ui,
                                        &m.quant,
                                        theme::p().bg_input,
                                        theme::p().border,
                                        theme::p().text_secondary,
                                    );
                                    let (abg, aborder, afg) = arch_pill_style(&m.arch);
                                    theme::pill_badge_bordered(ui, &m.arch, abg, aborder, afg);
                                    if m.is_vision {
                                        theme::pill_badge_bordered(
                                            ui,
                                            "VL",
                                            theme::p().tag_bg,
                                            theme::p().tag_border,
                                            theme::p().tag_fg,
                                        );
                                    }
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&m.display_name)
                                                .size(12.5)
                                                .monospace()
                                                .color(theme::p().text_primary),
                                        )
                                        .truncate(),
                                    )
                                    .on_hover_text(&m.display_name);
                                });

                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if icons::icon_button(
                                        ui,
                                        Icon::Delete,
                                        14.0,
                                        [28.0, 26.0],
                                        theme::p().bg_input,
                                        Stroke::new(1.0, theme::p().border),
                                        theme::p().accent_red,
                                        4,
                                    )
                                    .on_hover_text("Delete model file")
                                    .clicked()
                                    {
                                        state.pending_delete_model = Some((*m).clone());
                                    }

                                    if icons::icon_button(
                                        ui,
                                        Icon::Info,
                                        14.0,
                                        [28.0, 26.0],
                                        theme::p().bg_input,
                                        Stroke::new(1.0, theme::p().border),
                                        theme::p().accent_blue_pill_fg,
                                        4,
                                    )
                                    .on_hover_text("Inspect GGUF headers")
                                    .clicked()
                                    {
                                        state.inspected_model = Some((*m).clone());
                                    }

                                    if !m.is_mmproj
                                        && theme::primary_blue_button_sized(ui, "Load", [54.0, 26.0])
                                            .clicked()
                                    {
                                        action = PageAction::LoadModel((*m).clone());
                                    }

                                    ui.label(
                                        RichText::new(format_bytes(m.size_bytes))
                                            .size(12.0)
                                            .strong()
                                            .color(theme::p().text_primary),
                                    );

                                    if !compact_row {
                                        let mod_str = format_unix_date(m.modified_secs);
                                        if !mod_str.is_empty() {
                                            ui.label(
                                                RichText::new(mod_str)
                                                    .size(11.5)
                                                    .color(theme::p().text_muted),
                                            );
                                        }
                                    }

                                    let fit_fg = match m.fit_status {
                                        FitStatus::FullGpuOffload => theme::p().accent_green,
                                        FitStatus::PartialGpuOffload => theme::p().accent_blue_pill_fg,
                                        FitStatus::CpuRamOnly => theme::p().accent_amber,
                                        FitStatus::TooLarge => theme::p().accent_red,
                                    };
                                    ui.label(
                                        RichText::new(m.fit_status.label())
                                            .size(11.5)
                                            .color(fit_fg),
                                    );

                                    if !m.is_mmproj && !m.is_embedding {
                                        let mut chosen = m.default_preset.clone();
                                        egui::ComboBox::from_id_salt(format!("def_preset_{}", m.id))
                                            .width(156.0)
                                            .selected_text(&chosen)
                                            .show_ui(ui, |ui| {
                                                for p in presets {
                                                    if ui
                                                        .selectable_value(
                                                            &mut chosen,
                                                            p.name.clone(),
                                                            &p.name,
                                                        )
                                                        .changed()
                                                    {
                                                        action = PageAction::SetModelDefaultPreset(
                                                            m.path.clone(),
                                                            p.name.clone(),
                                                        );
                                                    }
                                                }
                                            });
                                    } else if m.is_embedding {
                                        ui.label(
                                            RichText::new("Use through the Local Server")
                                                .size(11.5)
                                                .color(theme::p().text_muted),
                                        );
                                    }
                                });
                            });
                        });
                    ui.add_space(5.0);
                }
            };

            render_group("Vision / Multimodal (VL) Models", &vision_models);
            render_group("LLMs", &llm_models);
            render_group("Text Embedding Models", &embed_models);
            render_group("Vision Projectors (mmproj)", &mmproj_models);

            if models.is_empty() {
                ui.add_space(36.0);
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new("No .gguf models found in this directory yet.")
                            .size(14.0)
                            .color(theme::p().text_muted),
                    );
                });
            }
        });

    if let Some(target) = state.pending_delete_model.clone() {
        egui::Window::new("Confirm Delete Model")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ui.ctx(), |ui| {
                ui.label(
                    RichText::new(format!("Delete '{}' from disk?", target.display_name))
                        .color(theme::p().text_primary),
                );
                ui.label(
                    RichText::new(format!("Frees {}", format_bytes(target.size_bytes)))
                        .color(theme::p().text_muted),
                );
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new(RichText::new("Delete").color(theme::p().text_on_danger))
                                .fill(theme::p().accent_red),
                        )
                        .clicked()
                    {
                        action = PageAction::DeleteLocalModel(target);
                        state.pending_delete_model = None;
                    }
                    if theme::outline_button(ui, "Cancel").clicked() {
                        state.pending_delete_model = None;
                    }
                });
            });
    }

    if let Some(m) = state.inspected_model.clone() {
        egui::Window::new(format!("Model Inspector — {}", m.file_name))
            .default_size([520.0, 420.0])
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ui.ctx(), |ui| {
                let mut map: BTreeMap<String, String> = BTreeMap::new();
                map.insert("path".into(), m.path.clone());
                map.insert("architecture".into(), m.gguf.arch.clone());
                map.insert("layers".into(), m.gguf.block_count.to_string());
                map.insert("train_context".into(), m.gguf.context_length.to_string());
                map.insert("embedding_dim".into(), m.gguf.embedding_length.to_string());
                map.insert("expert_count".into(), m.gguf.expert_count.to_string());
                map.insert(
                    "has_jinja_template".into(),
                    m.gguf.has_chat_template.to_string(),
                );
                for (k, v) in &m.gguf.extra_kv {
                    map.insert(k.clone(), v.clone());
                }
                let json_str = serde_json::to_string_pretty(&map).unwrap_or_default();
                theme::input_frame().show(ui, |ui| {
                    ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(&json_str)
                                    .monospace()
                                    .size(12.0)
                                    .color(theme::p().text_primary),
                            )
                            .selectable(true),
                        );
                    });
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if icons::icon_text_button(
                        ui,
                        Icon::Copy,
                        "Copy JSON",
                        14.0,
                        12.0,
                        [96.0, 26.0],
                        theme::p().bg_input,
                        Stroke::new(1.0, theme::p().border),
                        theme::p().text_primary,
                        theme::p().text_secondary,
                        4,
                    )
                    .clicked()
                    {
                        ui.ctx().copy_text(json_str);
                    }
                    if theme::outline_button(ui, "Close").clicked() {
                        state.inspected_model = None;
                    }
                });
            });
    }

    action
}

// ---------------------------------------------------------------------------
// Local Server Page
// ---------------------------------------------------------------------------

pub fn render_local_server(
    ui: &mut Ui,
    prefs: &mut AppPreferences,
    server_status: ServerStatus,
    loaded_model_name: &str,
    logs: &[String],
    last_error: Option<&str>,
) -> PageAction {
    let mut action = PageAction::None;

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Local Server (OpenAI-Compatible)")
                .font(theme::display_font(20.0))
                .color(theme::p().heading_fg),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let (lbl, bg, col) = match server_status {
                ServerStatus::Stopped => ("Stopped", theme::p().bg_input, theme::p().text_muted),
                ServerStatus::Starting => ("Starting...", theme::p().accent_amber_bg, theme::p().accent_amber),
                ServerStatus::Ready => ("Running", theme::p().accent_green_bg, theme::p().accent_green),
                ServerStatus::Error => ("Error", theme::p().accent_red_bg, theme::p().accent_red),
            };
            theme::pill_badge(ui, lbl, bg, col);
        });
    });
    ui.separator();

    ui.columns(2, |cols| {
        theme::section_frame().show(&mut cols[0], |ui| {
            ui.spacing_mut().item_spacing.y = 9.0;
            ui.label(
                RichText::new("Server Configuration")
                    .size(13.5)
                    .strong()
                    .color(theme::p().text_primary),
            );
            ui.add_space(10.0);
            let mut srv_prefs_dirty = false;
            ui.horizontal(|ui| {
                ui.label(RichText::new("Host:").color(theme::p().text_secondary));
                srv_prefs_dirty |= ui
                    .add(TextEdit::singleline(&mut prefs.server_host).desired_width(120.0))
                    .changed();
                ui.label(RichText::new("Port:").color(theme::p().text_secondary));
                srv_prefs_dirty |= ui
                    .add(egui::DragValue::new(&mut prefs.server_port).range(1024..=65535))
                    .changed();
            });
            srv_prefs_dirty |= ui.checkbox(&mut prefs.server_cors, "Enable CORS (*)").changed();
            if srv_prefs_dirty {
                crate::storage::save_preferences(prefs);
            }
            ui.add_space(8.0);
            ui.label(
                RichText::new(if loaded_model_name.is_empty() {
                    "Active Model: None selected (select a model in the top bar first)"
                } else {
                    loaded_model_name
                })
                .size(12.0)
                .color(theme::p().text_secondary),
            );
            if let Some(err) = last_error {
                ui.label(RichText::new(err).size(12.0).color(theme::p().accent_red));
            }
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if server_status == ServerStatus::Stopped || server_status == ServerStatus::Error {
                    if icons::icon_text_button(
                        ui,
                        Icon::Play,
                        "Start / Reload Server",
                        15.0,
                        12.0,
                        [156.0, 28.0],
                        theme::p().accent_blue,
                        Stroke::new(1.0, theme::p().accent_blue_hover),
                        theme::p().text_on_accent,
                        theme::p().text_on_accent,
                        5,
                    )
                    .clicked()
                    {
                        action = PageAction::StartLocalServer;
                    }
                } else if icons::icon_text_button(
                    ui,
                    Icon::Stop,
                    "Stop Server",
                    15.0,
                    12.0,
                    [112.0, 28.0],
                    theme::p().accent_red,
                    Stroke::NONE,
                    theme::p().text_on_danger,
                    theme::p().text_on_danger,
                    5,
                )
                .clicked()
                {
                    action = PageAction::StopLocalServer;
                }
            });
        });

        cols[0].add_space(14.0);

        let endpoint = format!("http://{}:{}/v1", prefs.server_host, prefs.server_port);
        let curl_snip = format!(
            "curl {endpoint}/chat/completions \\\n  -H \"Content-Type: application/json\" \\\n  -d '{{\"model\":\"local\",\"messages\":[{{\"role\":\"user\",\"content\":\"Hello\"}}]}}'"
        );
        let py_snip = format!(
            "from openai import OpenAI\nclient = OpenAI(base_url=\"{endpoint}\", api_key=\"local\")\nresp = client.chat.completions.create(model=\"local\", messages=[{{\"role\":\"user\",\"content\":\"Hello\"}}])\nprint(resp.choices[0].message.content)"
        );

        for (title, code) in [("cURL Example", curl_snip), ("Python OpenAI SDK", py_snip)] {
            theme::section_frame().show(&mut cols[0], |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(title)
                            .size(12.5)
                            .strong()
                            .color(theme::p().text_primary),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if icons::subtle_icon_button(
                            ui,
                            Icon::Copy,
                            14.0,
                            theme::p().text_muted,
                            "Copy",
                        )
                        .clicked()
                        {
                            ui.ctx().copy_text(code.clone());
                        }
                    });
                });
                ui.add_space(4.0);
                theme::input_frame().show(ui, |ui| {
                    ScrollArea::horizontal()
                        .id_salt(("local_server_snip", title))
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&code)
                                        .monospace()
                                        .size(11.5)
                                        .color(theme::p().text_secondary),
                                )
                                .extend()
                                .selectable(true),
                            );
                        });
                });
            });
            cols[0].add_space(6.0);
        }

        theme::section_frame().show(&mut cols[1], |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("llama-server Live Logs")
                        .size(13.0)
                        .strong()
                        .color(theme::p().text_primary),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if theme::outline_button(ui, "Clear").clicked() {
                        action = PageAction::ClearServerLogs;
                    }
                    if icons::subtle_icon_button(
                        ui,
                        Icon::Copy,
                        14.0,
                        theme::p().text_muted,
                        "Copy all logs",
                    )
                    .clicked()
                    {
                        ui.ctx().copy_text(logs.join("\n"));
                    }
                });
            });
            ui.separator();
            theme::input_frame().show(ui, |ui| {
                ScrollArea::vertical()
                    .id_salt("server_logs_scroll")
                    .stick_to_bottom(true)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for line in logs {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(line)
                                        .monospace()
                                        .size(11.5)
                                        .color(theme::p().text_secondary),
                                )
                                .wrap()
                                .selectable(true),
                            );
                        }
                    });
            });
        });
    });

    action
}

// ---------------------------------------------------------------------------
// Multi Model Page
// ---------------------------------------------------------------------------

pub fn render_multi_model(
    ui: &mut Ui,
    state: &mut PagesState,
    models: &[LocalModelInfo],
) -> PageAction {
    let mut action = PageAction::None;

    ui.add_space(4.0);
    ui.label(
        RichText::new("Multi Model Playground (Compare Side-by-Side)")
            .font(theme::display_font(20.0))
            .color(theme::p().heading_fg),
    );
    ui.label(
        RichText::new(
            "Run one prompt across two models sequentially and compare output quality + tokens/sec.",
        )
        .size(12.0)
        .color(theme::p().text_muted),
    );
    ui.separator();

    ui.columns(2, |cols| {
        for (idx, (label, path, resp, tps)) in [
            (
                "Model A",
                &mut state.multi_model_a_path,
                &state.multi_resp_a,
                state.multi_tps_a,
            ),
            (
                "Model B",
                &mut state.multi_model_b_path,
                &state.multi_resp_b,
                state.multi_tps_b,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            theme::section_frame().show(&mut cols[idx], |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(label)
                            .size(13.0)
                            .strong()
                            .color(theme::p().text_primary),
                    );
                    egui::ComboBox::from_id_salt(format!("multi_pick_{idx}"))
                        .width((ui.available_width() - 125.0).max(110.0))
                        .truncate()
                        .selected_text(
                            models
                                .iter()
                                .find(|m| m.path == *path)
                                .map(|m| crate::ui_chat::compact_model_badge_name(&m.display_name))
                                .unwrap_or_else(|| "Select GGUF model...".to_string()),
                        )
                        .show_ui(ui, |ui| {
                            for m in models.iter().filter(|m| !m.is_mmproj && !m.is_embedding) {
                                let short = crate::ui_chat::compact_model_badge_name(&m.display_name);
                                ui.selectable_value(path, m.path.clone(), short)
                                    .on_hover_text(&m.display_name);
                            }
                        });
                    if let Some(t) = tps {
                        theme::pill_badge_bordered(
                            ui,
                            &format!("{t:.1} tok/s"),
                            theme::p().accent_green_bg,
                            theme::p().accent_green,
                            theme::p().accent_green,
                        );
                    }
                });
                ui.separator();
                theme::input_frame().show(ui, |ui| {
                    ScrollArea::vertical()
                        .id_salt(format!("multi_out_{idx}"))
                        .max_height((ui.available_height() - 140.0).max(160.0))
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(if resp.is_empty() {
                                        "Waiting for prompt..."
                                    } else {
                                        resp
                                    })
                                    .font(theme::prose_font(theme::chat_prose_size(), !resp.is_empty()))
                                    .color(if resp.is_empty() {
                                        theme::p().text_muted
                                    } else {
                                        theme::p().text_primary
                                    }),
                                )
                                .wrap()
                                .selectable(true),
                            );
                        });
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if icons::subtle_icon_button(
                        ui,
                        Icon::Copy,
                        14.0,
                        theme::p().text_muted,
                        "Copy output",
                    )
                    .clicked()
                    {
                        ui.ctx().copy_text(resp.clone());
                    }
                });
            });
        }
    });

    ui.add_space(8.0);
    ui.horizontal(|ui| {
        ui.add_sized(
            [(ui.available_width() - 140.0).max(200.0), 36.0],
            TextEdit::multiline(&mut state.multi_prompt)
                .hint_text("Prompt to compare across Model A and Model B...")
                .desired_rows(2),
        );
        let can_run = !state.multi_running
            && !state.multi_prompt.trim().is_empty()
            && !state.multi_model_a_path.is_empty()
            && !state.multi_model_b_path.is_empty();
        if ui
            .add_enabled(
                can_run,
                egui::Button::new(
                    RichText::new(if state.multi_running {
                        "Running..."
                    } else {
                        "Compare Both"
                    })
                    .color(theme::p().text_on_accent),
                )
                .fill(theme::p().accent_blue)
                .stroke(Stroke::new(1.0, theme::p().accent_blue_hover))
                .corner_radius(5.0)
                .min_size(vec2(128.0, 36.0)),
            )
            .clicked()
        {
            action = PageAction::RunMultiModelCompare;
        }
    });

    action
}

