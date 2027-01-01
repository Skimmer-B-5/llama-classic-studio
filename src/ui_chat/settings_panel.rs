use super::*;
fn param_row_u32(ui: &mut Ui, label: &str, key: &str, val: &mut u32, tip: &str) -> bool {
    let mut changed = false;
    let range = match key {
        "n_ctx" => 512..=524_288,
        "n_threads" => 1..=256,
        "n_batch" | "n_ubatch" => 32..=16_384,
        _ => 0..=1_000_000,
    };
    let row = ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(12.0).color(theme::p().text_secondary))
            .on_hover_text(tip);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui
                .add_sized([64.0, 24.0], egui::DragValue::new(val).range(range).speed(1))
                .on_hover_text(tip)
                .changed()
            {
                changed = true;
            }
            theme::param_key_pill(ui, key);
        });
    });
    row.response.on_hover_text(tip);
    ui.add_space(2.0);
    changed
}

fn param_row_i32(ui: &mut Ui, label: &str, key: &str, val: &mut i32, tip: &str) -> bool {
    let mut changed = false;
    let range = match key {
        "n_predict" => -1..=131_072,
        "top_k" => 0..=1000,
        _ => -1..=1_000_000,
    };
    let row = ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(12.0).color(theme::p().text_secondary))
            .on_hover_text(tip);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui
                .add_sized([64.0, 24.0], egui::DragValue::new(val).range(range).speed(1))
                .on_hover_text(tip)
                .changed()
            {
                changed = true;
            }
            theme::param_key_pill(ui, key);
        });
    });
    row.response.on_hover_text(tip);
    ui.add_space(2.0);
    changed
}

fn param_row_f32(ui: &mut Ui, label: &str, key: &str, val: &mut f32, speed: f64, tip: &str) -> bool {
    let mut changed = false;
    let range = match key {
        "temp" => 0.0..=2.0,
        "presence_penalty" => -2.0..=2.0,
        "dry_multiplier" => 0.0..=5.0,
        _ => -10.0..=100.0,
    };
    let row = ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(12.0).color(theme::p().text_secondary))
            .on_hover_text(tip);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui
                .add_sized(
                    [64.0, 24.0],
                    egui::DragValue::new(val).range(range).speed(speed).max_decimals(3),
                )
                .on_hover_text(tip)
                .changed()
            {
                changed = true;
            }
            theme::param_key_pill(ui, key);
        });
    });
    row.response.on_hover_text(tip);
    ui.add_space(2.0);
    changed
}

fn param_checkbox_f32(
    ui: &mut Ui,
    enabled: &mut bool,
    label: &str,
    key: &str,
    val: &mut f32,
    speed: f64,
    tip: &str,
) -> bool {
    let mut changed = false;
    let row = ui.horizontal(|ui| {
        if ui
            .checkbox(enabled, RichText::new(label).size(12.0).color(theme::p().text_secondary))
            .on_hover_text(tip)
            .changed()
        {
            changed = true;
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui
                .add_enabled(*enabled, egui::DragValue::new(val).speed(speed).max_decimals(3))
                .on_hover_text(tip)
                .changed()
            {
                changed = true;
            }
            theme::param_key_pill(ui, key);
        });
    });
    row.response.on_hover_text(tip);
    changed
}

fn render_danger_zone_buttons(ui: &mut Ui, rtl_order: bool, action: &mut ChatAction) {
    ui.spacing_mut().item_spacing.x = 6.0;
    ui.spacing_mut().button_padding = vec2(7.0, 3.0);
    let btns = if rtl_order {
        [
            (
                "Override Preset",
                "Override selected preset with current settings",
                ChatAction::OverridePreset,
            ),
            (
                "Discard Changes",
                "Discard changes and revert to preset",
                ChatAction::DiscardPresetChanges,
            ),
        ]
    } else {
        [
            (
                "Discard Changes",
                "Discard changes and revert to preset",
                ChatAction::DiscardPresetChanges,
            ),
            (
                "Override Preset",
                "Override selected preset with current settings",
                ChatAction::OverridePreset,
            ),
        ]
    };
    for (label, tip, act) in btns {
        if ui
            .add(
                egui::Button::new(
                    RichText::new(label)
                        .size(10.5)
                        .color(theme::p().text_secondary),
                )
                .fill(theme::p().bg_input)
                .stroke(Stroke::new(1.0, theme::p().border))
                .corner_radius(4.0),
            )
            .on_hover_text(tip)
            .clicked()
        {
            *action = act;
        }
    }
}

fn settings_inner_card(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui)) {
    Frame::new()
        .fill(theme::p().bg_card)
        .stroke(Stroke::new(1.0, theme::p().border_subtle))
        .corner_radius(5.0)
        .inner_margin(egui::Margin::symmetric(12, 12))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 9.0;
            add_contents(ui);
        });
}

fn collapsible_row(ui: &mut Ui, open: &mut bool, label: &str) -> f32 {
    ui.add_space(2.0);
    ui.allocate_ui_with_layout(
        vec2(ui.available_width(), 38.0),
        Layout::left_to_right(Align::Center),
        |ui| {
            let resp = ui.add(
                egui::Button::new(RichText::new(label).size(12.0).color(theme::p().text_primary))
                    .fill(Color32::TRANSPARENT)
                    .stroke(Stroke::NONE),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let icon = if *open { Icon::ChevronDown } else { Icon::ChevronRight };
                if icons::subtle_icon_button(ui, icon, 15.0, theme::p().text_secondary, label).clicked()
                    || resp.clicked()
                {
                    *open = !*open;
                }
            });
        },
    );
    ui.painter().hline(
        ui.available_rect_before_wrap().x_range(),
        ui.cursor().top(),
        Stroke::new(1.0, theme::p().border),
    );
    ui.add_space(2.0);
    ui.ctx()
        .animate_bool_with_time(ui.make_persistent_id(("settings_sec_anim", label)), *open, 0.16)
}

fn animated_collapsible_card(ui: &mut Ui, anim_t: f32, add_contents: impl FnOnce(&mut Ui)) {
    if anim_t <= 0.01 {
        return;
    }
    ui.scope(|ui| {
        if anim_t < 0.999 {
            ui.multiply_opacity(anim_t);
        }
        settings_inner_card(ui, add_contents);
    });
}

pub fn render_settings_panel(
    ui: &mut Ui,
    chat: &mut ChatSession,
    presets: &[PresetConfig],
    loaded_model: Option<&LocalModelInfo>,
    all_models: &[LocalModelInfo],
    state: &mut ChatUiState,
) -> ChatAction {
    let mut action = ChatAction::None;
    let mut dirty = false;

    // Header ~40 px high
    let hdr_w = ui.available_width();
    let reset_lbl = if hdr_w < 228.0 {
        "Reset Defaults"
    } else {
        "Reset to Default Settings"
    };
    ui.allocate_ui_with_layout(
        vec2(hdr_w, 36.0),
        Layout::left_to_right(Align::Center),
        |ui| {
            ui.label(RichText::new("Settings").size(14.0).color(theme::p().text_primary));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if theme::outline_button(ui, reset_lbl).clicked() {
                    action = ChatAction::ResetDefaults;
                }
            });
        },
    );
    ui.add_space(6.0);

    ScrollArea::vertical()
        .id_salt("settings_right_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 9.0;
            // Preset section in #252C36 card
            theme::card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Preset").size(12.0).color(theme::p().accent_blue_pill_fg));
                    ui.add(icons::svg_image(Icon::Info, 12.0, theme::p().text_muted));
                })
                .response
                .on_hover_text("Saved sampler + template bundle for this chat. Switching applies a preset's sampling, GPU, and prompt rules without restarting the app.");
                ui.add_space(8.0);
                let mut picked_preset = None;
                let base_visuals = ui.visuals().clone();
                ui.scope(|ui| {
                    let v = ui.visuals_mut();
                    v.widgets.inactive.bg_fill = theme::p().selected_blue;
                    v.widgets.inactive.weak_bg_fill = theme::p().selected_blue;
                    v.widgets.inactive.bg_stroke = Stroke::new(1.0, theme::p().accent_blue);
                    v.widgets.hovered.bg_fill = theme::p().accent_blue;
                    v.widgets.hovered.weak_bg_fill = theme::p().accent_blue;
                    v.widgets.hovered.bg_stroke = Stroke::new(1.0, theme::p().accent_blue_hover);
                    v.widgets.active.bg_fill = theme::p().accent_blue;
                    v.widgets.active.weak_bg_fill = theme::p().accent_blue;
                    v.widgets.open.bg_fill = theme::p().selected_blue;
                    v.widgets.open.weak_bg_fill = theme::p().selected_blue;

                    egui::ComboBox::from_id_salt("chat_preset_combo")
                        .width(ui.available_width())
                        .height(30.0)
                        .truncate()
                        .selected_text(
                            RichText::new(&chat.preset_name)
                                .size(12.5)
                                .color(theme::p().text_primary),
                        )
                        .show_ui(ui, |ui| {
                            *ui.visuals_mut() = base_visuals.clone();
                            for p in presets {
                                if ui
                                    .selectable_label(chat.preset_name == p.name, &p.name)
                                    .clicked()
                                {
                                    picked_preset = Some(p.clone());
                                }
                            }
                        });
                });
                if let Some(p) = picked_preset {
                    chat.preset_name = p.name;
                    let keep_kv_mode = chat.load_params.kv_cache_mode;
                    chat.load_params = p.load_params;
                    chat.load_params.kv_cache_mode = keep_kv_mode;
                    chat.load_params.jinja_auto = p.jinja_auto;
                    chat.inference_params = p.inference_params;
                    if !chat.inference_params.pre_prompt.is_empty() {
                        chat.system_prompt = chat.inference_params.pre_prompt.clone();
                    }
                    dirty = true;
                }

                ui.add_space(12.0);
                let dz_w = ui.available_width();
                if dz_w >= 262.0 {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Danger Zone").size(11.0).color(theme::p().text_muted));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            render_danger_zone_buttons(ui, true, &mut action);
                        });
                    });
                } else {
                    ui.label(RichText::new("Danger Zone").size(11.0).color(theme::p().text_muted));
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        render_danger_zone_buttons(ui, false, &mut action);
                    });
                }
            });

            ui.add_space(14.0);

            // System Prompt section (#111821 textarea + #343C49 border)
            ui.label(RichText::new("System Prompt").size(13.0).color(theme::p().accent_blue_pill_fg))
                .on_hover_text("Persistent instruction prepended to every turn. Sets persona, style, or hard rules before conversation turns begin.");
            ui.add_space(6.0);
            let sys_h = (ui.available_height() - 250.0).clamp(110.0, 340.0);
            Frame::new()
                .fill(theme::p().bg_input)
                .stroke(Stroke::new(1.0, theme::p().border))
                .corner_radius(5.0)
                .inner_margin(10.0)
                .show(ui, |ui| {
                    ScrollArea::vertical()
                        .id_salt("sys_prompt_scroll")
                        .max_height(sys_h)
                        .show(ui, |ui| {
                            if ui
                                .add(
                                    TextEdit::multiline(&mut chat.system_prompt)
                                        .frame(Frame::NONE)
                                        .desired_width(f32::INFINITY)
                                        .desired_rows(13),
                                )
                                .changed()
                            {
                                dirty = true;
                            }
                        });
                });

            ui.add_space(14.0);

            // Tools section header (~34px)
            ui.allocate_ui_with_layout(
                vec2(ui.available_width(), 34.0),
                Layout::left_to_right(Align::Center),
                |ui| {
                    ui.label(RichText::new("Tools").size(13.0).color(theme::p().text_primary));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if icons::subtle_icon_button(
                            ui,
                            if state.open_tools { Icon::ChevronDown } else { Icon::ChevronRight },
                            15.0,
                            theme::p().text_secondary,
                            "Toggle Tools",
                        )
                        .clicked()
                        {
                            state.open_tools = !state.open_tools;
                        }
                    });
                },
            );
            ui.painter().hline(
                ui.available_rect_before_wrap().x_range(),
                ui.cursor().top(),
                Stroke::new(1.0, theme::p().border),
            );

            if state.open_tools {
                let params_t = collapsible_row(ui, &mut state.open_params, "Parameters & Sampling");
                animated_collapsible_card(ui, params_t, |ui| {
                            dirty |= param_row_u32(
                                ui,
                                "Context Length",
                                "n_ctx",
                                &mut chat.load_params.n_ctx,
                                "Maximum conversation token window held in memory. Increase: keeps more past messages & lowers truncation, but uses more VRAM/RAM; Decrease: saves memory and speeds prompt eval (requires model reload).",
                            );
                            dirty |= param_row_f32(
                                ui,
                                "Temperature",
                                "temp",
                                &mut chat.inference_params.temp,
                                0.01,
                                "Sampling randomness. Increase: more creative, varied, and surprising replies; Decrease: more focused, literal, deterministic wording (0 = greedy).",
                            );
                            dirty |= param_row_i32(
                                ui,
                                "Tokens to generate",
                                "n_predict",
                                &mut chat.inference_params.n_predict,
                                "Maximum reply ceiling per turn (-1 = unlimited). Use the 7-stage Response Depth slider below to ask the model for shorter/longer replies naturally without mid-sentence cutoffs.",
                            );
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("Response Depth & Variety")
                                        .size(12.0)
                                        .color(theme::p().accent_blue_pill_fg),
                                )
                                .on_hover_text(
                                    "7-stage magnetic slider. Minimal asks the model to write only 1-2 short sentences; higher stages invite deeper, higher-variety answers without hard token cutoffs.",
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "{} ({}/7)",
                                            chat.inference_params.response_depth.label(),
                                            chat.inference_params.response_depth.index() + 1
                                        ))
                                        .font(theme::stats_font(11.0))
                                        .color(theme::p().text_primary),
                                    );
                                });
                            });
                            if render_magnetic_depth_slider(ui, &mut chat.inference_params.response_depth, false) {
                                dirty = true;
                            }
                            ui.label(
                                RichText::new(format!(
                                    "{} · prompt-guided (no token cutoff)",
                                    chat.inference_params.response_depth.target_hint()
                                ))
                                .size(10.5)
                                .color(theme::p().text_muted),
                            );
                            ui.add_space(4.0);
                            dirty |= param_row_u32(
                                ui,
                                "CPU Threads",
                                "n_threads",
                                &mut chat.inference_params.n_threads,
                                "CPU threads used for non-offloaded layers. Increase: faster CPU inference up to physical cores; Decrease: leaves more CPU headroom for OS & UI responsiveness.",
                            );
                            ui.add_space(6.0);
                            dirty |= param_row_i32(
                                ui,
                                "Top K Sampling",
                                "top_k",
                                &mut chat.inference_params.top_k,
                                "Restricts sampling to the K highest-scoring next tokens (0 = disabled). Increase: richer word variety; Decrease: safer, narrower vocabulary choices.",
                            );
                            dirty |= param_checkbox_f32(
                                ui,
                                &mut chat.inference_params.repeat_penalty_enabled,
                                "Repeat penalty",
                                "repeat_penalty",
                                &mut chat.inference_params.repeat_penalty,
                                0.01,
                                "Discourages reusing recent tokens (1.0 = neutral). Increase: breaks repetitive phrasing loops; Decrease: preserves natural dialogue & stylistic repetition.",
                            );
                            dirty |= param_checkbox_f32(
                                ui,
                                &mut chat.inference_params.min_p_enabled,
                                "Min P Sampling",
                                "min_p",
                                &mut chat.inference_params.min_p,
                                0.01,
                                "Filters unlikely tail tokens below a fraction of the top token's probability. Increase: cuts weird/incoherent words stricter; Decrease: allows rarer creative words.",
                            );
                            dirty |= param_checkbox_f32(
                                ui,
                                &mut chat.inference_params.top_p_enabled,
                                "Top P Sampling",
                                "top_p",
                                &mut chat.inference_params.top_p,
                                0.01,
                                "Nucleus cumulative probability cutoff. Increase (toward 1.0): looser, more expressive generation; Decrease: keeps output tightly predictable.",
                            );
                            dirty |= param_row_f32(
                                ui,
                                "Presence Penalty",
                                "presence_penalty",
                                &mut chat.inference_params.presence_penalty,
                                0.02,
                                "Flat penalty for any token already in the conversation. Increase: nudges model toward new words and fresh topics; Decrease (toward 0): stays on established phrasing.",
                            );
                            dirty |= param_row_f32(
                                ui,
                                "DRY Multiplier",
                                "dry_multiplier",
                                &mut chat.inference_params.dry_multiplier,
                                0.05,
                                "Sequence-level anti-repetition penalty (0 = disabled). Increase: stops repeated multi-word phrases and clichés; Decrease: relaxes sentence-structure freedom.",
                            );
                            if chat.inference_params.thinking_enabled {
                                let eff = crate::server::effective_reasoning_budget(&chat.inference_params);
                                let intensity = match eff {
                                    0 => "Off",
                                    1..=160 => "Light",
                                    161..=320 => "Balanced",
                                    321..=640 => "Deep",
                                    _ => "Intense",
                                };
                                let mut slider_val = chat.inference_params.reasoning_budget.clamp(0, 2048);
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("Thinking Budget")
                                            .size(12.0)
                                            .color(theme::p().text_secondary),
                                    )
                                    .on_hover_text("Controls how many tokens the model may spend inside `<think>` blocks. Always capped at <= 50% of Max Tokens so thinking never outweighs the answer.");
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(
                                            RichText::new(format!("{intensity} ({eff}t cap)"))
                                                .font(theme::stats_font(11.0))
                                                .color(theme::p().accent_blue_pill_fg),
                                        );
                                    });
                                });
                                ui.scope(|ui| {
                                    let vis = ui.visuals_mut();
                                    vis.widgets.inactive.bg_fill = theme::p().bg_input;
                                    vis.widgets.inactive.bg_stroke = Stroke::new(1.0, theme::p().border_strong);
                                    if ui
                                        .add(
                                            egui::Slider::new(&mut slider_val, 0..=2048)
                                                .step_by(64.0)
                                                .show_value(false),
                                        )
                                        .on_hover_text("Drag left for concise thoughts, right for deeper planning. Values above 256 auto-enable One-Shot so intense thinking runs only once.")
                                        .changed()
                                    {
                                        chat.inference_params.reasoning_budget = slider_val;
                                        if slider_val > 256 {
                                            chat.inference_params.thinking_one_shot = true;
                                        }
                                        dirty = true;
                                    }
                                });
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    for (val, lbl) in [
                                        (0, "Off"),
                                        (128, "128"),
                                        (256, "256"),
                                        (512, "512"),
                                        (1024, "1024"),
                                    ] {
                                        let active = chat.inference_params.reasoning_budget == val;
                                        if theme::segmented_button(ui, lbl, active)
                                            .on_hover_text(format!("Set thinking token budget to {val} tokens."))
                                            .clicked()
                                        {
                                            chat.inference_params.reasoning_budget = val;
                                            if val > 256 {
                                                chat.inference_params.thinking_one_shot = true;
                                            }
                                            dirty = true;
                                        }
                                    }
                                });
                                if ui
                                    .checkbox(
                                        &mut chat.inference_params.thinking_one_shot,
                                        "Think intensely once (auto-reset to 256t)",
                                    )
                                    .on_hover_text("Uses a high thinking budget for the very next reply only, then resets back to 256 tokens automatically so follow-ups stay fast.")
                                    .changed()
                                {
                                    dirty = true;
                                }
                            }

                            ui.add_space(6.0);
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Structured Output").size(12.0).color(theme::p().text_secondary))
                                    .on_hover_text("Constrains generation to valid JSON Schema or custom GBNF grammar. Off: unrestricted natural prose & markdown.");
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let mode_lbl = match chat.inference_params.structured_output_mode {
                                        StructuredOutputMode::None => "Off",
                                        StructuredOutputMode::JsonSchema => "JSON Schema",
                                        StructuredOutputMode::Gbnf => "GBNF Grammar",
                                    };
                                    egui::ComboBox::from_id_salt("structured_output_mode")
                                        .selected_text(mode_lbl)
                                        .width(120.0)
                                        .show_ui(ui, |ui| {
                                            dirty |= ui
                                                .selectable_value(
                                                    &mut chat.inference_params.structured_output_mode,
                                                    StructuredOutputMode::None,
                                                    "Off",
                                                )
                                                .changed();
                                            dirty |= ui
                                                .selectable_value(
                                                    &mut chat.inference_params.structured_output_mode,
                                                    StructuredOutputMode::JsonSchema,
                                                    "JSON Schema",
                                                )
                                                .changed();
                                            dirty |= ui
                                                .selectable_value(
                                                    &mut chat.inference_params.structured_output_mode,
                                                    StructuredOutputMode::Gbnf,
                                                    "GBNF Grammar",
                                                )
                                                .changed();
                                        })
                                        .response
                                        .on_hover_text("Constrains output tokens to a JSON Schema or GBNF grammar. Set Off for open prose.");
                                });
                            });
                            if chat.inference_params.structured_output_mode != StructuredOutputMode::None {
                                let hint = match chat.inference_params.structured_output_mode {
                                    StructuredOutputMode::JsonSchema => "{\"type\":\"object\",\"properties\":{...}}",
                                    StructuredOutputMode::Gbnf => "root ::= \"{\" ... \"}\"",
                                    StructuredOutputMode::None => "",
                                };
                                let resp = ui.add(
                                    TextEdit::multiline(&mut chat.inference_params.structured_output_spec)
                                        .desired_rows(3)
                                        .desired_width(f32::INFINITY)
                                        .hint_text(hint)
                                        .font(egui::TextStyle::Monospace),
                                );
                                if resp.changed() {
                                    dirty = true;
                                }
                                if let Err(err) = crate::server::validate_structured_output(
                                    chat.inference_params.structured_output_mode,
                                    &chat.inference_params.structured_output_spec,
                                ) {
                                    ui.label(RichText::new(err).size(11.0).color(theme::p().accent_red));
                                }
                            }
                        });

                let gpu_t = collapsible_row(ui, &mut state.open_gpu_settings, "GPU & Speed Settings");
                animated_collapsible_card(ui, gpu_t, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("GPU Acceleration").size(12.0).color(theme::p().accent_blue_pill_fg));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if theme::outline_button(ui, "4GB Fast Profile")
                                        .on_hover_text("Applies Flash Attention On, Q8_0 KV cache, 512/256 batching, prefix reuse, and fast load optimized for 4GB VRAM GPUs.")
                                        .clicked()
                                    {
                                        action = ChatAction::ApplyFourGbFastProfile;
                                    }
                                });
                            });
                            let ngl_tip = "Transformer layers offloaded to GPU VRAM. Increase: faster token speed until VRAM fills up; Decrease: frees VRAM and moves extra layers to CPU RAM (reload to apply).";
                            ui.horizontal(|ui| {
                                if ui
                                    .checkbox(&mut chat.load_params.gpu_offload_enabled, "GPU Offload")
                                    .on_hover_text(ngl_tip)
                                    .changed()
                                {
                                    dirty = true;
                                }
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ui
                                        .add_enabled(
                                            chat.load_params.gpu_offload_enabled,
                                            egui::DragValue::new(&mut chat.load_params.n_gpu_layers).range(0..=999),
                                        )
                                        .on_hover_text(ngl_tip)
                                        .changed()
                                    {
                                        dirty = true;
                                    }
                                    theme::param_key_pill(ui, "n_gpu_layers");
                                });
                            });

                            let max_layers = loaded_model
                                .map(|m| m.gguf.block_count.max(1))
                                .unwrap_or(chat.load_params.max_model_layers.max(40))
                                as i32;
                            let slider_resp = ui.add_enabled(
                                chat.load_params.gpu_offload_enabled,
                                Slider::new(&mut chat.load_params.n_gpu_layers, 0..=max_layers).show_value(false),
                            )
                            .on_hover_text(ngl_tip);
                            if slider_resp.changed() {
                                dirty = true;
                            }
                            let rect = slider_resp.rect;
                            for step in 0..=16 {
                                let x = rect.left() + (rect.width() * (step as f32 / 16.0));
                                ui.painter().line_segment(
                                    [egui::pos2(x, rect.bottom() + 1.0), egui::pos2(x, rect.bottom() + 5.0)],
                                    Stroke::new(1.0, theme::p().text_muted),
                                );
                            }
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(if loaded_model.is_some() {
                                        format!("Model has {max_layers} layers")
                                    } else {
                                        "Load a model to see layer count".to_string()
                                    })
                                    .size(11.0)
                                    .color(theme::p().accent_amber),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(RichText::new("max").size(11.0).color(theme::p().text_muted));
                                });
                            });

                            ui.add_space(6.0);
                            ui.label(RichText::new("GPU Backend Type").size(11.5).color(theme::p().text_muted))
                                .on_hover_text("Selects execution engine: CUDA (NVIDIA), Vulkan (broad GPU), CPU only, or custom llama-server binary (reload to apply).");
                            egui::ComboBox::from_id_salt("gpu_backend_combo")
                                .width(ui.available_width())
                                .selected_text(chat.load_params.backend_kind.label())
                                .show_ui(ui, |ui| {
                                    for kind in [
                                        BackendKind::Cuda12,
                                        BackendKind::Vulkan,
                                        BackendKind::Cpu,
                                        BackendKind::Custom,
                                    ] {
                                        if ui
                                            .selectable_value(&mut chat.load_params.backend_kind, kind, kind.label())
                                            .changed()
                                        {
                                            dirty = true;
                                        }
                                    }
                                })
                                .response
                                .on_hover_text("Execution backend for llama-server: CUDA (NVIDIA), Vulkan, CPU only, or Custom executable.");
                            if chat.load_params.backend_kind == BackendKind::Custom {
                                ui.horizontal(|ui| {
                                    ui.add(
                                        TextEdit::singleline(&mut chat.load_params.custom_server_path)
                                            .hint_text("Path to custom llama-server.exe"),
                                    );
                                    if ui.small_button("Browse").clicked()
                                        && let Some(p) = rfd::FileDialog::new().add_filter("Executable", &["exe"]).pick_file()
                                    {
                                        chat.load_params.custom_server_path = p.to_string_lossy().to_string();
                                        dirty = true;
                                    }
                                });
                            }

                            ui.add_space(8.0);
                            ui.horizontal(|ui| {
                                if ui
                                    .checkbox(&mut chat.load_params.use_mlock, "Keep entire model in RAM")
                                    .on_hover_text("Locks model pages in physical RAM (--mlock). Enable: avoids OS disk swap stutters when RAM is plentiful; Disable: safer on 8GB systems so Windows doesn't stall.")
                                    .changed()
                                {
                                    dirty = true;
                                }
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    theme::param_key_pill(ui, "use_mlock");
                                });
                            });
                            ui.horizontal(|ui| {
                                if ui
                                    .checkbox(&mut chat.load_params.use_mmap, "Memory-map model")
                                    .on_hover_text("Maps the GGUF file directly into virtual memory. Enable: near-instant initial load & lower RAM footprint; Disable (--no-mmap): reads everything into RAM upfront.")
                                    .changed()
                                {
                                    dirty = true;
                                }
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    theme::param_key_pill(ui, "mmap");
                                });
                            });
                            ui.horizontal(|ui| {
                                if ui
                                    .checkbox(&mut chat.load_params.no_warmup, "Fast load (skip warmup)")
                                    .on_hover_text("Skips dummy inference warmup pass on server startup. Enable: loads noticeably faster; Disable: pre-warms GPU kernels before first turn.")
                                    .changed()
                                {
                                    dirty = true;
                                }
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    theme::param_key_pill(ui, "no_warmup");
                                });
                            });
                            dirty |= param_row_u32(
                                ui,
                                "Prompt eval batch size",
                                "n_batch",
                                &mut chat.load_params.n_batch,
                                "Tokens processed per prompt batch. Increase: faster ingestion of long history using more compute memory; Decrease: lighter peak memory.",
                            );
                            dirty |= param_row_u32(
                                ui,
                                "Physical micro-batch",
                                "n_ubatch",
                                &mut chat.load_params.n_ubatch,
                                "Physical GPU chunk size per step. Increase: higher prompt throughput when VRAM allows; Decrease: lower peak VRAM compute spike.",
                            );

                            ui.add_space(8.0);
                            // Mutually Exclusive KV Cache Engine Selector (Standard KV vs HorizonKV O(1) Rust)
                            Frame::new()
                                .fill(theme::p().bg_input)
                                .stroke(Stroke::new(
                                    1.0,
                                    if chat.load_params.kv_cache_mode == KvCacheMode::HorizonKv {
                                        theme::p().accent_green
                                    } else {
                                        theme::p().border
                                    },
                                ))
                                .corner_radius(6.0)
                                .inner_margin(egui::Margin::symmetric(10, 8))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new("KV Cache Engine")
                                                .size(12.0)
                                                .strong()
                                                .color(theme::p().accent_blue_pill_fg),
                                        )
                                        .on_hover_text(
                                            "Only one KV cache engine can be enabled at a time. Standard KV is exact full-context llama.cpp attention; HorizonKV uses O(1) VRAM sparse paging + Rust AVX2+FMA retrieval for 64K-256K context on 4 GB GPUs.",
                                        );
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            ui.label(
                                                RichText::new("1 active at a time")
                                                    .size(10.0)
                                                    .color(theme::p().text_muted),
                                            );
                                        });
                                    });
                                    ui.add_space(4.0);
                                    let is_std = chat.load_params.kv_cache_mode == KvCacheMode::Standard;
                                    let is_hkv = chat.load_params.kv_cache_mode == KvCacheMode::HorizonKv;
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 6.0;
                                        if theme::segmented_button(ui, "Standard KV", is_std)
                                            .on_hover_text(
                                                "Classic llama.cpp full-attention KV cache (CUDA / Vulkan / CPU). Exact attention, VRAM grows linearly with n_ctx.",
                                            )
                                            .clicked()
                                            && !is_std
                                        {
                                            chat.load_params.kv_cache_mode = KvCacheMode::Standard;
                                            if chat.load_params.n_ctx > 32768 {
                                                chat.load_params.n_ctx = 8192;
                                            }
                                            dirty = true;
                                        }
                                        if theme::segmented_button(ui, "HorizonKV (O(1) Rust)", is_hkv)
                                            .on_hover_text(
                                                "Constant-VRAM O(1) sparse KV paging via Vulkan + llama_hkv_rs.dll (AVX2+FMA). Enables 64K-256K context on 4 GB VRAM. Lossy on global counting tasks and writes cold .blk files to disk.",
                                            )
                                            .clicked()
                                            && !is_hkv
                                        {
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
                                        ui.label(
                                            RichText::new(
                                                "Active: Vulkan HorizonKV + Rust AVX2+FMA (Flash Attn ON, Q8_0 KV, -np 1). Click Apply & Reload Model.",
                                            )
                                            .size(10.5)
                                            .color(theme::p().accent_green),
                                        );
                                        ui.add_space(4.0);
                                        dirty |= param_row_u32(
                                            ui,
                                            "Hot Window (VRAM)",
                                            "hkv_hot",
                                            &mut chat.load_params.hkv_hot,
                                            "Recent tokens kept hot in VRAM before cold block eviction (2048 for 4B, 1024 for 8B/12B).",
                                        );
                                        dirty |= param_row_u32(
                                            ui,
                                            "Retrieved Slots",
                                            "hkv_ret",
                                            &mut chat.load_params.hkv_ret,
                                            "Cold KV token slots paged back into VRAM per refresh (1024 for 4B/12B, 512 for 8B).",
                                        );
                                        dirty |= param_row_u32(
                                            ui,
                                            "RAM LRU Cache (MiB)",
                                            "hkv_ram_mb",
                                            &mut chat.load_params.hkv_ram_mb,
                                            "Host RAM flat-arena LRU budget across layers (256 MiB for 4B, 128 MiB for 8B/12B on 8 GB RAM).",
                                        );
                                        dirty |= param_row_u32(
                                            ui,
                                            "Refresh Interval N",
                                            "hkv_refresh_n",
                                            &mut chat.load_params.hkv_refresh_n,
                                            "Max decode steps between forced cold refreshes (4 = balanced fast decode; 1 = every token).",
                                        );
                                        dirty |= param_row_f32(
                                            ui,
                                            "Cosine Drift Tau",
                                            "hkv_drift_tau",
                                            &mut chat.load_params.hkv_drift_tau,
                                            0.01,
                                            "Query cosine drift threshold triggering immediate early refresh (0.38 recommended).",
                                        );
                                        if ui
                                            .checkbox(
                                                &mut chat.load_params.hkv_use_disk,
                                                "Page cold KV blocks to NVMe disk",
                                            )
                                            .on_hover_text(
                                                "Stores cold Q8_0 KV blocks in AppData/hkv_cache (~16.6 MiB/1K tokens on 4B, ~66 MiB/1K on 8B). Uncheck to keep cold blocks in host RAM only.",
                                            )
                                            .changed()
                                        {
                                            dirty = true;
                                        }
                                        let disk_mb = crate::server::hkv_disk_cache_bytes() as f64 / (1024.0 * 1024.0);
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(format!("HKV disk cache: {disk_mb:.1} MiB"))
                                                    .size(10.5)
                                                    .color(theme::p().text_muted),
                                            );
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                if ui
                                                    .small_button("Clear HKV Cache")
                                                    .on_hover_text("Deletes saved .blk files in AppData/hkv_cache to reclaim SSD space.")
                                                    .clicked()
                                                {
                                                    action = ChatAction::ClearHkvDiskCache;
                                                }
                                            });
                                        });
                                    }
                                });

                            if chat.load_params.kv_cache_mode == KvCacheMode::Standard {
                                ui.add_space(4.0);
                                let fa_tip = "Fuses attention kernels to cut KV VRAM & boost speed. On/Auto: much smaller KV footprint & faster attention; Off: disables fused kernel (uses more VRAM).";
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Flash Attention").size(12.0).color(theme::p().text_secondary))
                                        .on_hover_text(fa_tip);
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        egui::ComboBox::from_id_salt("flash_attn_combo")
                                            .width(72.0)
                                            .selected_text(chat.load_params.flash_attn.as_cli())
                                            .show_ui(ui, |ui| {
                                                for m in [FlashAttnMode::On, FlashAttnMode::Auto, FlashAttnMode::Off] {
                                                    if ui
                                                        .selectable_value(&mut chat.load_params.flash_attn, m, m.as_cli())
                                                        .changed()
                                                    {
                                                        dirty = true;
                                                    }
                                                }
                                            })
                                            .response
                                            .on_hover_text(fa_tip);
                                        theme::param_key_pill(ui, "flash_attn");
                                    });
                                });

                                let kv_k_tip = "Storage precision of Key KV cache. F16/F32: highest precision & largest VRAM use; Q8_0: halves Key VRAM with minimal quality impact; Q4_0: smallest VRAM for larger n_ctx.";
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("KV Cache K").size(12.0).color(theme::p().text_secondary))
                                        .on_hover_text(kv_k_tip);
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        egui::ComboBox::from_id_salt("kv_k_combo")
                                            .width(82.0)
                                            .selected_text(chat.load_params.cache_type_k.as_cli())
                                            .show_ui(ui, |ui| {
                                                for kv in [KvCacheType::Q8_0, KvCacheType::Q4_0, KvCacheType::F16, KvCacheType::F32] {
                                                    if ui
                                                        .selectable_value(&mut chat.load_params.cache_type_k, kv, kv.label())
                                                        .changed()
                                                    {
                                                        dirty = true;
                                                    }
                                                }
                                            })
                                            .response
                                            .on_hover_text(kv_k_tip);
                                        theme::param_key_pill(ui, "cache_type_k");
                                    });
                                });
                                let kv_v_tip = "Storage precision of Value KV cache. F16/F32: max fidelity & VRAM; Q8_0: ~50% smaller VRAM (requires Flash Attention); Q4_0: max context savings.";
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("KV Cache V").size(12.0).color(theme::p().text_secondary))
                                        .on_hover_text(kv_v_tip);
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        egui::ComboBox::from_id_salt("kv_v_combo")
                                            .width(82.0)
                                            .selected_text(chat.load_params.cache_type_v.as_cli())
                                            .show_ui(ui, |ui| {
                                                for kv in [KvCacheType::Q8_0, KvCacheType::Q4_0, KvCacheType::F16, KvCacheType::F32] {
                                                    if ui
                                                        .selectable_value(&mut chat.load_params.cache_type_v, kv, kv.label())
                                                        .changed()
                                                    {
                                                        dirty = true;
                                                    }
                                                }
                                            })
                                            .response
                                            .on_hover_text(kv_v_tip);
                                        theme::param_key_pill(ui, "cache_type_v");
                                    });
                                });

                                dirty |= param_row_u32(
                                    ui,
                                    "Prefix Cache Reuse",
                                    "cache_reuse",
                                    &mut chat.load_params.cache_reuse,
                                    "Min shared prefix tokens needed to reuse KV cache across turns (0 = off). Nonzero small values speed up multi-turn chats; Increasing raises threshold before reusing cache.",
                                );
                            }

                            dirty |= param_row_u32(
                                ui,
                                "CPU MoE Layers",
                                "n_cpu_moe",
                                &mut chat.load_params.n_cpu_moe,
                                "Mixture-of-Experts routed experts kept on CPU (0 = auto). Increase: saves VRAM on large MoE models; Decrease: speeds generation if experts fit on GPU.",
                            );

                            ui.add_space(4.0);
                            ui.label(RichText::new("Vision Projector (VL --mmproj)").size(11.5).color(theme::p().accent_blue_pill_fg));
                            ui.horizontal(|ui| {
                                ui.add(
                                    TextEdit::singleline(&mut chat.load_params.mmproj_path)
                                        .hint_text("Optional mmproj*.gguf")
                                        .desired_width((ui.available_width() - 56.0).max(80.0)),
                                );
                                if ui.small_button("Pick").clicked()
                                    && let Some(p) = rfd::FileDialog::new().add_filter("GGUF", &["gguf"]).pick_file()
                                {
                                    chat.load_params.mmproj_path = p.to_string_lossy().to_string();
                                    dirty = true;
                                }
                            });

                            ui.label(RichText::new("Speculative Draft Model").size(11.5).color(theme::p().accent_blue_pill_fg));
                            ui.horizontal(|ui| {
                                egui::ComboBox::from_id_salt("draft_model_combo")
                                    .width((ui.available_width() - 56.0).max(80.0))
                                    .selected_text(if chat.load_params.draft_model_path.is_empty() {
                                        "None".to_string()
                                    } else {
                                        Path::new(&chat.load_params.draft_model_path)
                                            .file_name()
                                            .and_then(|s| s.to_str())
                                            .unwrap_or("Selected")
                                            .to_string()
                                    })
                                    .show_ui(ui, |ui| {
                                        if ui
                                            .selectable_value(&mut chat.load_params.draft_model_path, String::new(), "None")
                                            .changed()
                                        {
                                            dirty = true;
                                        }
                                        for m in all_models.iter().filter(|m| !m.is_mmproj && !m.is_embedding) {
                                            let short = compact_model_badge_name(&m.display_name);
                                            if ui
                                                .selectable_value(&mut chat.load_params.draft_model_path, m.path.clone(), short)
                                                .on_hover_text(&m.display_name)
                                                .changed()
                                            {
                                                dirty = true;
                                            }
                                        }
                                    });
                                if ui.small_button("Pick").clicked()
                                    && let Some(p) = rfd::FileDialog::new().add_filter("GGUF", &["gguf"]).pick_file()
                                {
                                    chat.load_params.draft_model_path = p.to_string_lossy().to_string();
                                    dirty = true;
                                }
                            });
                            if !chat.load_params.draft_model_path.is_empty() {
                                dirty |= param_row_u32(
                                    ui,
                                    "Draft Max Tokens",
                                    "draft_max",
                                    &mut chat.load_params.draft_max,
                                    "Speculative tokens drafted per step. Increase: higher speedup if draft agrees closely; Decrease: reduces wasted speculation on mismatches.",
                                );
                            }

                            ui.label(RichText::new("LoRA Layer (.gguf)").size(11.5).color(theme::p().accent_blue_pill_fg));
                            ui.horizontal(|ui| {
                                let lora_lbl = if chat.load_params.active_lora_path.is_empty() {
                                    "None".to_string()
                                } else {
                                    Path::new(&chat.load_params.active_lora_path)
                                        .file_name()
                                        .and_then(|s| s.to_str())
                                        .unwrap_or("Selected")
                                        .to_string()
                                };
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(lora_lbl)
                                            .size(11.0)
                                            .color(if chat.load_params.active_lora_path.is_empty() {
                                                theme::p().text_muted
                                            } else {
                                                theme::p().text_primary
                                            }),
                                    )
                                    .truncate(),
                                );
                                if ui.small_button("Pick").on_hover_text("Attach a standalone .gguf LoRA adapter layer (stacked on top of the frozen base model, like SD1.5).").clicked()
                                    && let Some(p) = rfd::FileDialog::new().add_filter("GGUF LoRA", &["gguf"]).pick_file()
                                {
                                    chat.load_params.active_lora_path = p.to_string_lossy().to_string();
                                    dirty = true;
                                }
                                if !chat.load_params.active_lora_path.is_empty()
                                    && ui.small_button("Clear").clicked()
                                {
                                    chat.load_params.active_lora_path.clear();
                                    dirty = true;
                                }
                            });
                            if !chat.load_params.active_lora_path.is_empty() {
                                dirty |= param_row_f32(
                                    ui,
                                    "LoRA Strength",
                                    "active_lora_scale",
                                    &mut chat.load_params.active_lora_scale,
                                    0.05,
                                    "Weight applied to the stacked .gguf LoRA layer (0.0 = off, 1.0 = full persona layer). Reload server to apply path changes.",
                                );
                            }

                            dirty |= param_row_f32(
                                ui,
                                "RoPE Freq Scale",
                                "rope_freq_scale",
                                &mut chat.load_params.rope_freq_scale,
                                0.01,
                                "Linear RoPE position scaling factor (0 = use GGUF default). Decrease below 1.0 (e.g. 0.5) to stretch context; leave 0 unless extending model context.",
                            );
                            dirty |= param_row_f32(
                                ui,
                                "RoPE Freq Base",
                                "rope_freq_base",
                                &mut chat.load_params.rope_freq_base,
                                100.0,
                                "RoPE theta frequency base (0 = GGUF default). Increase for YaRN/NTK context extension; keep 0 to follow model metadata.",
                            );

                            if loaded_model.is_some() {
                                ui.add_space(6.0);
                                if theme::primary_blue_button(ui, "Apply & Reload Model").clicked() {
                                    action = ChatAction::ReloadWithCurrentModel;
                                }
                            }
                        });

                let fmt_t = collapsible_row(ui, &mut state.open_prompt_format, "Prompt Format");
                animated_collapsible_card(ui, fmt_t, |ui| {
                            if ui
                                .checkbox(
                                    &mut chat.load_params.jinja_auto,
                                    "Auto use GGUF Jinja template (--jinja)",
                                )
                                .on_hover_text("Enable: automatically formats messages using the model's built-in GGUF Jinja template; Disable: uses raw manual prefixes/suffixes below.")
                                .changed()
                            {
                                dirty = true;
                            }
                            ui.label(RichText::new("Message format preview").size(11.5).color(theme::p().accent_blue_pill_fg));
                            Frame::new()
                                .fill(theme::p().bg_input)
                                .stroke(Stroke::new(1.0, theme::p().border))
                                .corner_radius(5.0)
                                .inner_margin(8.0)
                                .show(ui, |ui| {
                                    let preview = if chat.load_params.jinja_auto {
                                        "<GGUF tokenizer.chat_template via llama-server --jinja>".to_string()
                                    } else {
                                        format!(
                                            "{}{{System}}{}\n{}{{User}}{}",
                                            chat.inference_params.pre_prompt_prefix,
                                            chat.inference_params.pre_prompt_suffix,
                                            chat.inference_params.input_prefix,
                                            chat.inference_params.input_suffix
                                        )
                                    };
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(preview)
                                                .monospace()
                                                .size(11.5)
                                                .color(theme::p().text_primary),
                                        )
                                        .wrap(),
                                    );
                                });
                            ui.label(RichText::new("User Prefix / Suffix").size(11.5).color(theme::p().text_muted));
                            if ui.text_edit_singleline(&mut chat.inference_params.input_prefix).changed() {
                                dirty = true;
                            }
                            if ui.text_edit_singleline(&mut chat.inference_params.input_suffix).changed() {
                                dirty = true;
                            }
                        });

                let exp_t = collapsible_row(ui, &mut state.open_export_settings, "Export Chat Settings");
                animated_collapsible_card(ui, exp_t, |ui| {
                            ui.label(
                                RichText::new(format!("Config for '{}'", chat.title))
                                    .size(11.5)
                                    .color(theme::p().text_muted),
                            );
                            ui.horizontal(|ui| {
                                ui.add(
                                    TextEdit::singleline(&mut state.new_preset_name)
                                        .hint_text("Preset name...")
                                        .desired_width((ui.available_width() - 125.0).max(80.0)),
                                );
                                if ui.button("Save Preset").clicked() {
                                    let name = if state.new_preset_name.trim().is_empty() {
                                        format!("{} Preset", chat.title)
                                    } else {
                                        state.new_preset_name.trim().to_string()
                                    };
                                    action = ChatAction::SavePreset(name);
                                    state.new_preset_name.clear();
                                }
                            });
                            if theme::outline_button(ui, "Export Preset JSON").clicked() {
                                action = ChatAction::ExportPresetJson;
                            }
                        });

                let insp_t = collapsible_row(ui, &mut state.open_model_inspector, "Model Inspector");
                animated_collapsible_card(ui, insp_t, |ui| {
                            let mut map: HashMap<&str, serde_json::Value> = HashMap::new();
                            if let Some(m) = loaded_model {
                                map.insert("name", serde_json::json!(m.gguf.name));
                                map.insert("arch", serde_json::json!(m.gguf.arch));
                                map.insert("layers", serde_json::json!(m.gguf.block_count));
                                map.insert("context_length", serde_json::json!(m.gguf.context_length));
                                map.insert(
                                    "rope",
                                    serde_json::json!({
                                        "freq_base": m.gguf.rope_freq_base,
                                        "scaling_factor": m.gguf.rope_scaling_factor
                                    }),
                                );
                            }
                            let json_str = serde_json::to_string_pretty(&map).unwrap_or_else(|_| "{}".into());
                            Frame::new()
                                .fill(theme::p().bg_input)
                                .stroke(Stroke::new(1.0, theme::p().border))
                                .corner_radius(5.0)
                                .inner_margin(8.0)
                                .show(ui, |ui| {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&json_str).monospace().size(11.5),
                                        )
                                        .wrap(),
                                    );
                                });
                            ui.horizontal(|ui| {
                                if icons::icon_text_button(
                                    ui,
                                    Icon::Copy,
                                    "Copy to Clipboard",
                                    13.0,
                                    11.5,
                                    [126.0, 26.0],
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
                                if ui.small_button("Full Inspector").clicked() {
                                    action = ChatAction::OpenModelInspectorModal;
                                }
                            });
                        });

                let ovf_t = collapsible_row(ui, &mut state.open_overflow_policy, "Context Overflow Policy");
                animated_collapsible_card(ui, ovf_t, |ui| {
                            ui.label(
                                RichText::new("Behavior for when the generated tokens length exceeds the context window size.")
                                    .size(11.5)
                                    .color(theme::p().accent_blue_pill_fg),
                            );
                            dirty |= ui
                                .radio_value(&mut chat.overflow_policy, ContextOverflowPolicy::StopAtLimit, "Stop at limit")
                                .on_hover_text("Halts with a notice when conversation reaches n_ctx.")
                                .changed();
                            dirty |= ui
                                .radio_value(
                                    &mut chat.overflow_policy,
                                    ContextOverflowPolicy::KeepSystemAndFirstTruncateMiddle,
                                    "Keep the system prompt and the first user message, truncate middle",
                                )
                                .on_hover_text("Anchors opening setup and drops oldest middle turns once n_ctx is exceeded.")
                                .changed();
                            dirty |= ui
                                .radio_value(
                                    &mut chat.overflow_policy,
                                    ContextOverflowPolicy::RollingWindow,
                                    "Maintain a rolling window and truncate past messages (default)",
                                )
                                .on_hover_text("Automatically trims earliest turns so only the most recent window fits in n_ctx.")
                                .changed();
                        });

                let loc_t = collapsible_row(ui, &mut state.open_localization, "Localization");
                animated_collapsible_card(ui, loc_t, |ui| {
                            ui.label(
                                RichText::new("Set the text direction for the chat interface.")
                                    .size(11.5)
                                    .color(theme::p().accent_blue_pill_fg),
                            );
                            dirty |= ui
                                .radio_value(&mut chat.rtl, false, "Left-to-Right")
                                .on_hover_text("Standard left-aligned message text flow.")
                                .changed();
                            dirty |= ui
                                .radio_value(&mut chat.rtl, true, "Right-to-Left")
                                .on_hover_text("Right-aligned message layout for RTL scripts.")
                                .changed();
                        });

                let notes_t = collapsible_row(ui, &mut state.open_notes, "Conversation Notes");
                animated_collapsible_card(ui, notes_t, |ui| {
                            if ui
                                .add(
                                    TextEdit::multiline(&mut chat.notes)
                                        .hint_text("Sticky notes for this chat...")
                                        .desired_width(f32::INFINITY)
                                        .desired_rows(4),
                                )
                                .changed()
                            {
                                dirty = true;
                            }
                        });
            }
        });

    if dirty && matches!(action, ChatAction::None) {
        action = ChatAction::SaveChatsDirty;
    }
    action
}

