use super::*;
impl StudioApp {
    pub(super) fn drive_screenshot_capture(&mut self, ctx: &egui::Context, telemetry_ready: bool) {
        let Some(ref shot_path) = self.screenshot_out else {
            return;
        };
        ctx.send_viewport_cmd(egui::ViewportCommand::RequestPaintWhileHidden);
        self.screenshot_frames += 1;

        if self.screenshot_done.load(std::sync::atomic::Ordering::SeqCst) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }

        if self.screenshot_requested {
            ctx.request_repaint();
            return;
        }

        let elapsed = self
            .screenshot_start
            .map(|t| t.elapsed())
            .unwrap_or_default();
        let async_busy = self.pages_ui.search_loading
            || self.pages_ui.details_loading
            || self.pages_ui.home_loading
            || self.pending_search_autoselect;
        let timed_out =
            elapsed >= std::time::Duration::from_secs(6) && self.screenshot_frames >= 60;

        if !async_busy && (telemetry_ready || elapsed >= std::time::Duration::from_millis(900)) {
            self.screenshot_settled_frames += 1;
        } else {
            self.screenshot_settled_frames = 0;
        }

        if (self.screenshot_frames >= 6 && self.screenshot_settled_frames >= 4) || timed_out {
            self.screenshot_requested = true;
            let out_path = shot_path.clone();
            let done_flag = Arc::clone(&self.screenshot_done);
            let wake_ctx = ctx.clone();
            ctx.request_screenshot(move |img| {
                let _ = image::save_buffer(
                    &out_path,
                    img.as_raw(),
                    img.width() as u32,
                    img.height() as u32,
                    image::ColorType::Rgba8,
                );
                done_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                wake_ctx.request_repaint();
            });
            ctx.request_repaint();
        } else {
            ctx.request_repaint_after(std::time::Duration::from_millis(30));
        }
    }

    pub(super) fn render_bottom_bar(
        &mut self,
        ui: &mut egui::Ui,
        srv_status: ServerStatus,
        loaded_name: &str,
        downloading_now: usize,
        completed_now: usize,
    ) {
        egui::Panel::bottom("bottom_status_bar")
            .exact_size(38.0)
            .frame(
                Frame::new()
                    .fill(theme::p().bg_status)
                    .stroke(Stroke::new(1.0, theme::p().border))
                    .inner_margin(egui::Margin::symmetric(10, 5)),
            )
            .show(ui, |ui| {
                ui.allocate_ui_with_layout(
                    ui.available_size(),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        let (agg_dl, agg_tot, paused_now) = {
                            let g = self.downloads.lock();
                            let mut dl = 0u64;
                            let mut tot = 0u64;
                            let mut paused = 0usize;
                            for d in g.iter() {
                                if matches!(
                                    d.state,
                                    DownloadState::Downloading | DownloadState::Paused
                                ) {
                                    dl = dl.saturating_add(d.downloaded_bytes);
                                    tot = tot.saturating_add(d.total_bytes.max(d.downloaded_bytes));
                                    if d.state == DownloadState::Paused {
                                        paused += 1;
                                    }
                                }
                            }
                            (dl, tot, paused)
                        };
                        let show_dl_fill = (downloading_now > 0 || paused_now > 0) && agg_tot > 0;
                        if show_dl_fill {
                            let pct = (agg_dl as f32 / agg_tot as f32).clamp(0.0, 1.0);
                            let pct_int = (pct * 100.0).round() as u32;
                            let bar_w = 196.0;
                            let (bar_rect, bar_resp) = ui.allocate_exact_size(
                                egui::vec2(bar_w, 24.0),
                                egui::Sense::click(),
                            );
                            if bar_resp.hovered() {
                                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                            }
                            let p = ui.painter();
                            let track_border = if self.show_downloads_drawer {
                                theme::p().accent_blue
                            } else {
                                theme::p().border_strong
                            };
                            p.rect(
                                bar_rect,
                                4.0,
                                theme::p().bg_input,
                                Stroke::new(1.0, track_border),
                                egui::StrokeKind::Inside,
                            );
                            let fill_w = (bar_rect.width() - 2.0) * pct;
                            if fill_w > 1.0 {
                                let fill_rect = egui::Rect::from_min_size(
                                    bar_rect.min + egui::vec2(1.0, 1.0),
                                    egui::vec2(fill_w, (bar_rect.height() - 2.0).max(1.0)),
                                );
                                p.rect_filled(fill_rect, 3.0, theme::p().progress_fill);
                            }
                            let lbl = if downloading_now > 0 {
                                format!("Downloading  {pct_int}%")
                            } else {
                                format!("Paused  {pct_int}%")
                            };
                            let text_col = if pct >= 0.45 {
                                theme::p().progress_fg
                            } else {
                                theme::p().text_primary
                            };
                            p.text(
                                bar_rect.center(),
                                egui::Align2::CENTER_CENTER,
                                lbl,
                                egui::FontId::proportional(11.0),
                                text_col,
                            );
                            if bar_resp
                                .on_hover_text(format!(
                                    "{} / {} downloaded — click to manage downloads",
                                    format_bytes(agg_dl),
                                    format_bytes(agg_tot)
                                ))
                                .clicked()
                            {
                                self.show_downloads_drawer = !self.show_downloads_drawer;
                            }
                        } else {
                            let dl_fill = if self.show_downloads_drawer {
                                theme::p().selected_blue
                            } else {
                                theme::p().bg_input
                            };
                            let dl_border = if self.show_downloads_drawer {
                                theme::p().accent_blue
                            } else {
                                theme::p().border
                            };
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Model Downloads")
                                            .size(11.0)
                                            .color(theme::p().text_primary),
                                    )
                                    .fill(dl_fill)
                                    .stroke(Stroke::new(1.0, dl_border))
                                    .corner_radius(4.0),
                                )
                                .clicked()
                            {
                                self.show_downloads_drawer = !self.show_downloads_drawer;
                            }
                        }
                        ui.label(
                            RichText::new(format!(
                                "{downloading_now} downloading • {completed_now} completed"
                            ))
                            .size(11.0)
                            .color(theme::p().text_muted),
                        );

                        if srv_status == ServerStatus::Starting {
                            ui.separator();
                            ui.add(
                                egui::Spinner::new()
                                    .size(13.0)
                                    .color(theme::p().accent_blue_pill_fg),
                            );
                            let pulse = ((ui.ctx().input(|i| i.time) * 0.85) % 1.0) as f32;
                            ui.add_sized(
                                [150.0, 14.0],
                                egui::ProgressBar::new(pulse).show_percentage(),
                            );
                            ui.label(
                                RichText::new(format!("Loading {loaded_name}..."))
                                    .size(11.0)
                                    .color(theme::p().text_secondary),
                            );
                        } else if let Some((msg, when)) = &self.toast
                            && when.elapsed().as_secs_f32() < 6.0
                        {
                            let age = when.elapsed().as_secs_f32();
                            let fade = if age < 0.16 {
                                (age / 0.16).clamp(0.0, 1.0)
                            } else if age > 5.5 {
                                ((6.0 - age) / 0.5).clamp(0.0, 1.0)
                            } else {
                                1.0
                            };
                            if age < 0.16 || age > 5.5 {
                                ui.ctx().request_repaint();
                            }
                            ui.separator();
                            ui.label(
                                RichText::new(msg)
                                    .size(11.0)
                                    .color(theme::p().accent_green.gamma_multiply(fade)),
                            );
                        }

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let idx = self.active_chat_index();
                            let lp = &self.chats[idx].load_params;
                            let (running_be, running_fa, running_kv) = {
                                let g = self.server.lock();
                                if g.status == ServerStatus::Ready || g.status == ServerStatus::Starting {
                                    (
                                        g.active_backend_label.clone(),
                                        g.active_fa_label.clone(),
                                        g.active_kv_label.clone(),
                                    )
                                } else {
                                    (String::new(), String::new(), String::new())
                                }
                            };
                            let status_line = if !running_be.is_empty() {
                                format!(
                                    "{running_be} active  •  FA: {running_fa}  •  KV: {running_kv}"
                                )
                            } else {
                                let backend_ok =
                                    resolve_backend_exe(lp.backend_kind, &lp.custom_server_path)
                                        .is_some();
                                let be_lbl = if lp.kv_cache_mode == KvCacheMode::HorizonKv {
                                    "Vulkan HorizonKV (Rust)"
                                } else {
                                    lp.backend_kind.label()
                                };
                                format!(
                                    "{} {}  •  FA: {}  •  KV: {}/{}",
                                    be_lbl,
                                    if backend_ok { "ready" } else { "missing" },
                                    lp.flash_attn.as_cli(),
                                    lp.cache_type_k.as_cli(),
                                    lp.cache_type_v.as_cli()
                                )
                            };
                            ui.label(
                                RichText::new(status_line)
                                    .size(11.0)
                                    .color(theme::p().text_muted),
                            );
                        });
                    },
                );
            });
    }

    pub(super) fn render_nav_rail(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("left_icon_rail")
            .exact_size(50.0)
            .resizable(false)
            .frame(
                Frame::new()
                    .fill(theme::p().bg_nav)
                    .stroke(Stroke::new(1.0, theme::p().border))
                    .inner_margin(egui::Margin::symmetric(5, 10)),
            )
            .show(ui, |ui| {
                ui.vertical_centered(|ui| {
                    ui.spacing_mut().item_spacing.y = 6.0;
                    for (tab, icon, tip) in [
                        (NavTab::Home, Icon::Home, "Home"),
                        (NavTab::Search, Icon::Search, "Search Hugging Face GGUFs"),
                        (NavTab::Chat, Icon::Chat, "AI Chat"),
                        (NavTab::Her, Icon::Her, "Her — Automated Identity & Memory"),
                        (NavTab::MobileRemote, Icon::Mobile, "Mobile Remote & Hibernate"),
                        (NavTab::MultiModel, Icon::MultiModel, "Multi Model Compare"),
                        (NavTab::LocalServer, Icon::LocalServer, "Local Server"),
                        (NavTab::MyModels, Icon::MyModels, "My Models"),
                        (NavTab::Settings, Icon::Settings, "Application Settings"),
                        (NavTab::Stats, Icon::Stats, "Stats & Passive Memory"),
                    ] {
                        let active = self.nav == tab;
                        let fill = if active {
                            theme::p().selected_chat_bg
                        } else {
                            Color32::TRANSPARENT
                        };
                        let stroke = Stroke::NONE;
                        let tint = if active {
                            theme::p().accent_blue
                        } else {
                            theme::p().text_secondary
                        };
                        if icons::icon_button(ui, icon, 19.0, [40.0, 40.0], fill, stroke, tint, 6)
                            .on_hover_text(tip)
                            .clicked()
                        {
                            self.handle_page_action(PageAction::Navigate(tab));
                        }
                    }
                });

                ui.with_layout(Layout::bottom_up(Align::Center), |ui| {
                    ui.label(
                        RichText::new(env!("CARGO_PKG_VERSION"))
                            .font(theme::stats_font(10.5))
                            .color(theme::p().text_muted),
                    );
                });
            });
    }

    pub(super) fn render_top_chrome(
        &mut self,
        ui: &mut egui::Ui,
        tel: &SystemTelemetry,
        srv_status: ServerStatus,
        loaded_path: &str,
        loaded_name: &str,
        loading_stage: Option<&str>,
    ) {
        match self.nav {
            NavTab::Home | NavTab::MyModels | NavTab::Settings | NavTab::Stats | NavTab::Her | NavTab::MobileRemote => {}
            NavTab::Search => {
                egui::Panel::top("top_search_bar")
                    .exact_size(60.0)
                    .frame(
                        Frame::new()
                            .fill(theme::p().bg_header)
                            .stroke(Stroke::new(1.0, theme::p().border))
                            .inner_margin(egui::Margin::symmetric(12, 10)),
                    )
                    .show(ui, |ui| {
                        let act = render_search_toolbar(ui, &mut self.pages_ui, tel);
                        self.handle_page_action(act);
                    });
            }
            NavTab::Chat | NavTab::LocalServer | NavTab::MultiModel => {
                egui::Panel::top("top_studio_bar")
                    .exact_size(50.0)
                    .frame(
                        Frame::new()
                            .fill(theme::p().bg_header)
                            .stroke(Stroke::new(1.0, theme::p().border))
                            .inner_margin(egui::Margin::symmetric(12, 8)),
                    )
                    .show(ui, |ui| {
                        let avail_w = ui.available_width();
                        let show_edge_btns = self.nav == NavTab::Chat;
                        let edge_slot_w = if show_edge_btns { 46.0 } else { 0.0 };
                        let mid_w = (avail_w - edge_slot_w * 2.0).max(160.0);
                        let has_gpu_metrics =
                            tel.gpu_load_percent.is_some() || tel.vram_total_mb > 0.0;
                        let show_tel = mid_w >= 520.0;
                        let tel_w = if !show_tel {
                            0.0
                        } else if has_gpu_metrics {
                            198.0
                        } else {
                            132.0
                        };
                        let tel_gap = if show_tel { 12.0 } else { 0.0 };
                        let eject_w = if mid_w >= 340.0 { 104.0 } else { 88.0 };
                        let eject_gap = 8.0;
                        let think_pill_w = if mid_w >= 460.0 { 86.0 } else { 66.0 };
                        let selector_w =
                            (mid_w - tel_w - tel_gap - think_pill_w - eject_gap - eject_w - eject_gap - 16.0)
                                .clamp(120.0, 680.0);
                        let cluster_w = tel_w + tel_gap + selector_w + eject_gap + think_pill_w + eject_gap + eject_w;
                        let side_pad = ((mid_w - cluster_w) * 0.5).max(8.0);

                        ui.allocate_ui_with_layout(
                            egui::vec2(avail_w, 34.0),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                ui.spacing_mut().item_spacing.x = 0.0;

                                if show_edge_btns {
                                    ui.allocate_ui_with_layout(
                                        egui::vec2(edge_slot_w, 32.0),
                                        Layout::left_to_right(Align::Center),
                                        |ui| {
                                            if icons::icon_button(
                                                ui,
                                                Icon::DockLeft,
                                                16.0,
                                                [32.0, 32.0],
                                                theme::p().bg_panel,
                                                Stroke::new(1.0, theme::p().border),
                                                theme::p().text_secondary,
                                                5,
                                            )
                                            .on_hover_text("Toggle Chats sidebar")
                                            .clicked()
                                            {
                                                self.show_chats_sidebar =
                                                    !self.show_chats_sidebar;
                                            }
                                        },
                                    );
                                }

                                ui.add_space(side_pad);

                                if show_tel {
                                    let (tel_rect, tel_resp) = ui.allocate_exact_size(
                                        egui::vec2(tel_w, 32.0),
                                        egui::Sense::hover(),
                                    );
                                    let p = ui.painter();
                                    let split_x = tel_rect.left() + 30.0;
                                    let val_x = split_x + 5.0;
                                    let row1_y = tel_rect.center().y - 7.5;
                                    let row2_y = tel_rect.center().y + 7.5;
                                    let tel_font = theme::stats_font(11.0);
                                    p.text(
                                        egui::pos2(split_x, row1_y),
                                        egui::Align2::RIGHT_CENTER,
                                        "RAM",
                                        tel_font.clone(),
                                        theme::p().text_muted,
                                    );
                                    p.text(
                                        egui::pos2(val_x, row1_y),
                                        egui::Align2::LEFT_CENTER,
                                        format!("{:.2} GB", tel.ram_used_gb),
                                        tel_font.clone(),
                                        theme::p().text_secondary,
                                    );
                                    p.text(
                                        egui::pos2(split_x, row2_y),
                                        egui::Align2::RIGHT_CENTER,
                                        "CPU",
                                        tel_font.clone(),
                                        theme::p().text_muted,
                                    );
                                    p.text(
                                        egui::pos2(val_x, row2_y),
                                        egui::Align2::LEFT_CENTER,
                                        format!("{:.1}%", tel.cpu_percent),
                                        tel_font.clone(),
                                        theme::p().text_secondary,
                                    );
                                    if has_gpu_metrics {
                                        let g_split = tel_rect.left() + 132.0;
                                        let g_val = g_split + 5.0;
                                        let gpu_str = tel
                                            .gpu_load_percent
                                            .map(|u| format!("{u:.0}%"))
                                            .unwrap_or_else(|| "--".to_string());
                                        p.text(
                                            egui::pos2(g_split, row1_y),
                                            egui::Align2::RIGHT_CENTER,
                                            "GPU",
                                            tel_font.clone(),
                                            theme::p().text_muted,
                                        );
                                        p.text(
                                            egui::pos2(g_val, row1_y),
                                            egui::Align2::LEFT_CENTER,
                                            gpu_str,
                                            tel_font.clone(),
                                            theme::p().text_secondary,
                                        );
                                        let vram_str = if tel.vram_total_mb >= 1024.0 {
                                            format!("{:.1}G", tel.vram_used_mb / 1024.0)
                                        } else if tel.vram_total_mb > 0.0 {
                                            format!("{:.0}M", tel.vram_used_mb)
                                        } else {
                                            "--".to_string()
                                        };
                                        p.text(
                                            egui::pos2(g_split, row2_y),
                                            egui::Align2::RIGHT_CENTER,
                                            "VRAM",
                                            tel_font.clone(),
                                            theme::p().text_muted,
                                        );
                                        p.text(
                                            egui::pos2(g_val, row2_y),
                                            egui::Align2::LEFT_CENTER,
                                            vram_str,
                                            tel_font,
                                            theme::p().text_secondary,
                                        );
                                    }
                                    let gpu_name = if tel.gpu_name.is_empty() {
                                        "System GPU".to_string()
                                    } else {
                                        tel.gpu_name.clone()
                                    };
                                    let gpu_load_lbl = tel
                                        .gpu_load_percent
                                        .map(|u| format!("{u:.0}%"))
                                        .unwrap_or_else(|| "N/A".to_string());
                                    tel_resp.on_hover_text(format!(
                                        "RAM: {:.2} / {:.2} GB\nCPU: {:.1}%\n{gpu_name}: {gpu_load_lbl}\nVRAM: {:.0} / {:.0} MB",
                                        tel.ram_used_gb,
                                        tel.ram_total_gb,
                                        tel.cpu_percent,
                                        tel.vram_used_mb,
                                        tel.vram_total_mb
                                    ));
                                    ui.add_space(tel_gap);
                                }

                                let short_loaded = crate::ui_chat::compact_model_badge_name(loaded_name);
                                let selected_label = match srv_status {
                                    ServerStatus::Starting => format!("Loading {short_loaded}..."),
                                    ServerStatus::Ready => short_loaded,
                                    ServerStatus::Error => {
                                        format!("Error loading {short_loaded}")
                                    }
                                    ServerStatus::Stopped => "Select a model to load".to_string(),
                                };

                                let (selector_rect, selector_resp) = ui.allocate_exact_size(
                                    egui::vec2(selector_w, 32.0),
                                    egui::Sense::click(),
                                );
                                if selector_resp.hovered() {
                                    ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                                }
                                let selector_resp = if loaded_name.is_empty() {
                                    selector_resp
                                } else {
                                    selector_resp.on_hover_text(loaded_name)
                                };
                                let model_popup = egui::Popup::menu(&selector_resp)
                                    .width(selector_w.max(260.0))
                                    .gap(4.0)
                                    .frame(
                                        Frame::new()
                                            .fill(theme::p().bg_panel)
                                            .stroke(Stroke::new(1.0, theme::p().border_strong))
                                            .corner_radius(6)
                                            .inner_margin(6),
                                    );
                                let popup_open = model_popup.is_open();
                                let active_fill = if popup_open || selector_resp.hovered() {
                                    theme::p().accent_purple_hover
                                } else {
                                    theme::p().accent_purple
                                };
                                let active_border = if popup_open || selector_resp.hovered() {
                                    theme::p().accent_purple_hover
                                } else {
                                    theme::p().border_strong
                                };
                                let painter = ui.painter();
                                painter.rect(
                                    selector_rect,
                                    egui::CornerRadius::same(5),
                                    active_fill,
                                    Stroke::new(1.0, active_border),
                                    egui::StrokeKind::Inside,
                                );

                                let chevron_w = 10.0;
                                let chevron_gap = 7.0;
                                let max_label_w =
                                    (selector_w - 32.0 - chevron_w - chevron_gap).max(40.0);
                                let mut job = egui::text::LayoutJob::simple_singleline(
                                    selected_label.clone(),
                                    egui::FontId::proportional(13.0),
                                    theme::p().text_on_accent,
                                );
                                job.wrap = egui::text::TextWrapping::truncate_at_width(max_label_w);
                                let galley = ui.fonts_mut(|f| f.layout_job(job));
                                let content_w = galley.size().x + chevron_gap + chevron_w;
                                let start_x = selector_rect.center().x - content_w * 0.5;
                                let text_pos = egui::pos2(
                                    start_x,
                                    selector_rect.center().y - galley.size().y * 0.5,
                                );
                                painter.galley(text_pos, galley.clone(), theme::p().text_on_accent);

                                let chev_cx = start_x + galley.size().x + chevron_gap + chevron_w * 0.5;
                                let chev_cy = selector_rect.center().y + 1.0;
                                let chev_stroke = Stroke::new(1.4, theme::p().text_on_accent);
                                painter.line_segment(
                                    [
                                        egui::pos2(chev_cx - 3.5, chev_cy - 1.8),
                                        egui::pos2(chev_cx, chev_cy + 1.8),
                                    ],
                                    chev_stroke,
                                );
                                painter.line_segment(
                                    [
                                        egui::pos2(chev_cx, chev_cy + 1.8),
                                        egui::pos2(chev_cx + 3.5, chev_cy - 1.8),
                                    ],
                                    chev_stroke,
                                );

                                let mut model_to_load = None;
                                model_popup.show(|ui| {
                                    ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                                        let mut count = 0usize;
                                        for m in self.local_models.iter().filter(|m| !m.is_mmproj) {
                                            count += 1;
                                            let short = crate::ui_chat::compact_model_badge_name(&m.display_name);
                                            let lbl = format!(
                                                "{}  [{} • {}]",
                                                short,
                                                m.quant,
                                                format_bytes(m.size_bytes)
                                            );
                                            if ui
                                                .selectable_label(loaded_path == m.path, lbl)
                                                .on_hover_text(&m.display_name)
                                                .clicked()
                                            {
                                                model_to_load = Some(m.clone());
                                                ui.close();
                                            }
                                        }
                                        if count == 0 {
                                            ui.add_space(4.0);
                                            ui.label(
                                                RichText::new(
                                                    "No local GGUF models found — download one in Search",
                                                )
                                                .size(12.0)
                                                .color(theme::p().text_muted),
                                            );
                                            ui.add_space(4.0);
                                        }
                                    });
                                });
                                if let Some(m) = model_to_load {
                                    self.load_model(m);
                                }

                                // Single Universal Per-Model Thinking Switch (Chat + Her + Summarizer)
                                ui.add_space(eject_gap);
                                let active_think_path = if !loaded_path.is_empty() {
                                    loaded_path.to_string()
                                } else {
                                    self.chats
                                        .get(self.active_chat_index())
                                        .map(|c| c.last_model_path.clone())
                                        .unwrap_or_default()
                                };
                                let cur_think =
                                    self.is_model_thinking_enabled(&active_think_path, loaded_name);
                                let think_lbl = if think_pill_w < 75.0 {
                                    if cur_think { "Think: ON" } else { "Think: OFF" }
                                } else if cur_think {
                                    "Think: ON"
                                } else {
                                    "Think: OFF"
                                };
                                if theme::tinted_outline_button_sized(
                                    ui,
                                    think_lbl,
                                    if cur_think {
                                        theme::p().accent_blue_pill_bg
                                    } else {
                                        theme::p().bg_panel
                                    },
                                    if cur_think {
                                        theme::p().accent_blue_pill_fg
                                    } else {
                                        theme::p().text_muted
                                    },
                                    if cur_think {
                                        theme::p().accent_blue
                                    } else {
                                        theme::p().border_strong
                                    },
                                    [think_pill_w, 32.0],
                                )
                                .on_hover_text("Universal per-model Thinking switch (applies to Chat, Her, and Summarizer). Remembered per GGUF model.")
                                .clicked()
                                {
                                    let target_key = if !active_think_path.is_empty() {
                                        active_think_path
                                    } else {
                                        loaded_name.to_string()
                                    };
                                    self.set_model_thinking_enabled(&target_key, !cur_think);
                                }

                                ui.add_space(eject_gap);
                                let can_eject = srv_status != ServerStatus::Stopped;
                                ui.add_enabled_ui(can_eject, |ui| {
                                    if icons::icon_text_button(
                                        ui,
                                        Icon::Eject,
                                        "Eject Model",
                                        14.0,
                                        12.0,
                                        [eject_w, 32.0],
                                        if can_eject {
                                            theme::p().bg_panel
                                        } else {
                                            theme::p().bg_history
                                        },
                                        Stroke::new(
                                            1.0,
                                            if can_eject {
                                                theme::p().border_strong
                                            } else {
                                                theme::p().border
                                            },
                                        ),
                                        if can_eject {
                                            theme::p().text_primary
                                        } else {
                                            theme::p().text_muted
                                        },
                                        if can_eject {
                                            theme::p().accent_blue_pill_fg
                                        } else {
                                            theme::p().text_muted
                                        },
                                        5,
                                    )
                                    .on_disabled_hover_text("No model is currently loaded")
                                    .clicked()
                                    {
                                        self.server.lock().stop();
                                        self.set_toast("Model ejected");
                                    }
                                    if srv_status == ServerStatus::Starting
                                        && let Some(stage) = loading_stage
                                    {
                                        ui.add_space(8.0);
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(stage)
                                                    .size(11.0)
                                                    .color(theme::p().text_muted.gamma_multiply(0.58)),
                                            )
                                            .truncate(),
                                        );
                                    }
                                });

                                ui.add_space(side_pad);

                                if show_edge_btns {
                                    ui.allocate_ui_with_layout(
                                        egui::vec2(edge_slot_w, 32.0),
                                        Layout::right_to_left(Align::Center),
                                        |ui| {
                                            if icons::icon_button(
                                                ui,
                                                Icon::Settings,
                                                16.0,
                                                [32.0, 32.0],
                                                theme::p().bg_panel,
                                                Stroke::new(1.0, theme::p().border),
                                                theme::p().text_secondary,
                                                5,
                                            )
                                            .on_hover_text("Toggle right Settings sidebar")
                                            .clicked()
                                            {
                                                self.chat_ui.show_settings_panel =
                                                    !self.chat_ui.show_settings_panel;
                                            }
                                        },
                                    );
                                }
                            },
                        );
                    });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_workspace_body(
        &mut self,
        ui: &mut egui::Ui,
        tel: &SystemTelemetry,
        srv_status: ServerStatus,
        loaded_path: &str,
        loaded_name: &str,
        srv_logs: &[String],
        srv_err: Option<&str>,
    ) {
        if self.nav != self.prev_nav {
            self.prev_nav = self.nav;
            self.nav_transition_at = if self.screenshot_out.is_some() {
                None
            } else {
                Some(std::time::Instant::now())
            };
        }
        let tab_opacity = if let Some(t0) = self.nav_transition_at {
            let dt = t0.elapsed().as_secs_f32();
            let dur = 0.18;
            if dt >= dur {
                self.nav_transition_at = None;
                1.0
            } else {
                let p = (dt / dur).clamp(0.0, 1.0);
                let ease = 1.0 - (1.0 - p).powi(3);
                ui.ctx().request_repaint();
                0.70 + 0.30 * ease
            }
        } else {
            1.0
        };

        match self.nav {
            NavTab::Chat => {
                let narrow_chat = ui.ctx().content_rect().width() < 1160.0;
                let (chats_default, chats_min, chats_max) = if narrow_chat {
                    (220.0, 195.0, 245.0)
                } else {
                    (290.0, 250.0, 340.0)
                };
                let (settings_default, settings_min, settings_max) = if narrow_chat {
                    (270.0, 250.0, 285.0)
                } else {
                    (313.0, 295.0, 350.0)
                };

                let ctx = ui.ctx().clone();
                let chats_t = if self.screenshot_out.is_some() {
                    if self.show_chats_sidebar { 1.0 } else { 0.0 }
                } else {
                    let lin = ctx.animate_bool_with_time(
                        ui.make_persistent_id("anim_chats_sidebar"),
                        self.show_chats_sidebar,
                        0.22,
                    );
                    1.0 - (1.0 - lin).powi(3)
                };
                if chats_t > 0.008 {
                    let mut left_panel = egui::Panel::left("chats_list_panel").frame(
                        Frame::new()
                            .fill(theme::p().bg_history)
                            .stroke(Stroke::new(1.0, theme::p().border))
                            .inner_margin(8.0),
                    );
                    let settled_left = (chats_t - 1.0).abs() < 0.005;
                    if settled_left {
                        left_panel = left_panel
                            .default_size(chats_default)
                            .min_size(chats_min)
                            .max_size(chats_max);
                    } else {
                        left_panel = left_panel
                            .exact_size((chats_default * chats_t).max(1.0))
                            .resizable(false);
                    }
                    left_panel.show(ui, |ui| {
                        ui.set_clip_rect(ui.max_rect().intersect(ui.clip_rect()));
                        if chats_t > 0.08 {
                            let alpha = ((chats_t - 0.08) / 0.92).clamp(0.0, 1.0) * tab_opacity;
                            if alpha < 0.999 {
                                ui.multiply_opacity(alpha);
                            }
                            let draw_inner = |ui: &mut egui::Ui, this: &mut StudioApp| {
                                let active_id = this.prefs.active_chat_id.clone();
                                let act = render_story_chats_sidebar(
                                    ui,
                                    &mut this.chats,
                                    &this.story_folders,
                                    &this.summaries,
                                    &active_id,
                                    &mut this.sidebar_story_ui,
                                );
                                let ctx = ui.ctx().clone();
                                this.handle_chat_action(&ctx, act);
                            };
                            if settled_left {
                                draw_inner(ui, self);
                            } else {
                                // Lock content width during slide animation to prevent text reflow/jitter.
                                let full_inner_w = (chats_default - 16.0).max(140.0);
                                let slide_shift = (1.0 - chats_t) * full_inner_w;
                                let rect = egui::Rect::from_min_size(
                                    egui::pos2(ui.max_rect().left() - slide_shift, ui.max_rect().top()),
                                    egui::vec2(full_inner_w, ui.available_height().max(40.0)),
                                );
                                ui.scope_builder(egui::UiBuilder::new().max_rect(rect), |ui| {
                                    ui.set_width(full_inner_w);
                                    ui.set_max_width(full_inner_w);
                                    draw_inner(ui, self);
                                });
                            }
                        }
                    });
                }

                let settings_t = if self.screenshot_out.is_some() {
                    if self.chat_ui.show_settings_panel { 1.0 } else { 0.0 }
                } else {
                    let lin = ctx.animate_bool_with_time(
                        ui.make_persistent_id("anim_settings_sidebar"),
                        self.chat_ui.show_settings_panel,
                        0.22,
                    );
                    1.0 - (1.0 - lin).powi(3)
                };
                if settings_t > 0.008 {
                    let mut right_panel = egui::Panel::right("chat_settings_panel").frame(
                        Frame::new()
                            .fill(theme::p().bg_settings)
                            .stroke(Stroke::new(1.0, theme::p().border))
                            .inner_margin(10.0),
                    );
                    let settled_right = (settings_t - 1.0).abs() < 0.005;
                    if settled_right {
                        right_panel = right_panel
                            .default_size(settings_default)
                            .min_size(settings_min)
                            .max_size(settings_max);
                    } else {
                        right_panel = right_panel
                            .exact_size((settings_default * settings_t).max(1.0))
                            .resizable(false);
                    }
                    right_panel.show(ui, |ui| {
                        ui.set_clip_rect(ui.max_rect().intersect(ui.clip_rect()));
                        if settings_t > 0.08 {
                            let alpha = ((settings_t - 0.08) / 0.92).clamp(0.0, 1.0) * tab_opacity;
                            if alpha < 0.999 {
                                ui.multiply_opacity(alpha);
                            }
                            let draw_inner = |ui: &mut egui::Ui, this: &mut StudioApp| {
                                let idx = this.active_chat_index();
                                let loaded_model = this
                                    .local_models
                                    .iter()
                                    .find(|m| m.path == loaded_path)
                                    .cloned();
                                let presets = Arc::clone(&this.presets);
                                let all_models = Arc::clone(&this.local_models);
                                let act = render_settings_panel(
                                    ui,
                                    &mut this.chats[idx],
                                    &presets,
                                    loaded_model.as_ref(),
                                    &all_models,
                                    &mut this.chat_ui,
                                );
                                let ctx = ui.ctx().clone();
                                this.handle_chat_action(&ctx, act);
                            };
                            if settled_right {
                                draw_inner(ui, self);
                            } else {
                                // Lock content width during right-sidebar glide so controls never squish mid-slide.
                                let full_inner_w = (settings_default - 20.0).max(180.0);
                                let rect = egui::Rect::from_min_size(
                                    ui.max_rect().min,
                                    egui::vec2(full_inner_w, ui.available_height().max(40.0)),
                                );
                                ui.scope_builder(egui::UiBuilder::new().max_rect(rect), |ui| {
                                    ui.set_width(full_inner_w);
                                    ui.set_max_width(full_inner_w);
                                    draw_inner(ui, self);
                                });
                            }
                        }
                    });
                }

                let center_fill = if self.prefs.theme == AppTheme::OrchordMidnightBlue {
                    Color32::TRANSPARENT
                } else {
                    theme::p().bg_main
                };
                egui::CentralPanel::default()
                    .frame(Frame::new().fill(center_fill))
                    .show(ui, |ui| {
                        theme::paint_workspace_gradient(ui);
                        if tab_opacity < 0.999 {
                            ui.multiply_opacity(tab_opacity);
                        }
                        let idx = self.active_chat_index();
                        let loaded_model = self
                            .local_models
                            .iter()
                            .find(|m| m.path == loaded_path)
                            .cloned();
                        let all_models = Arc::clone(&self.local_models);
                        let mut render_mode = self.prefs.render_mode;
                        let is_streaming = self.active_abort.is_some();
                        let story_strip = self.build_story_strip_context(&self.chats[idx]);
                        let quick_rewrites = Arc::clone(&self.quick_rewrite_presets_arc);
                        let act = render_chat_center(
                            ui,
                            &mut self.chats[idx],
                            loaded_model.as_ref(),
                            &all_models,
                            srv_status,
                            is_streaming,
                            &mut render_mode,
                            &mut self.chat_ui,
                            &story_strip,
                            &mut self.show_inline_continuation_ctx,
                            &quick_rewrites,
                        );
                        if render_mode != self.prefs.render_mode {
                            self.prefs.render_mode = render_mode;
                            save_preferences(&self.prefs);
                        }
                        let ctx = ui.ctx().clone();
                        self.handle_chat_action(&ctx, act);
                    });
            }
            NavTab::Home => {
                let fill = if self.prefs.theme == AppTheme::OrchordMidnightBlue {
                    Color32::TRANSPARENT
                } else {
                    theme::p().bg_main
                };
                egui::CentralPanel::default()
                    .frame(Frame::new().fill(fill).inner_margin(0.0))
                    .show(ui, |ui| {
                        theme::paint_workspace_gradient(ui);
                        if tab_opacity < 0.999 {
                            ui.multiply_opacity(tab_opacity);
                        }
                        let act = render_home(ui, &mut self.pages_ui, tel);
                        self.handle_page_action(act);
                    });
            }
            NavTab::Search => {
                let fill = if self.prefs.theme == AppTheme::OrchordMidnightBlue {
                    Color32::TRANSPARENT
                } else {
                    theme::p().bg_main
                };
                egui::CentralPanel::default()
                    .frame(Frame::new().fill(fill).inner_margin(0.0))
                    .show(ui, |ui| {
                        theme::paint_workspace_gradient(ui);
                        if tab_opacity < 0.999 {
                            ui.multiply_opacity(tab_opacity);
                        }
                        let act = render_search(ui, &mut self.pages_ui, tel);
                        self.handle_page_action(act);
                    });
            }
            NavTab::MyModels => {
                let fill = if self.prefs.theme == AppTheme::OrchordMidnightBlue {
                    Color32::TRANSPARENT
                } else {
                    theme::p().bg_main
                };
                egui::CentralPanel::default()
                    .frame(Frame::new().fill(fill).inner_margin(16.0))
                    .show(ui, |ui| {
                        theme::paint_workspace_gradient(ui);
                        if tab_opacity < 0.999 {
                            ui.multiply_opacity(tab_opacity);
                        }
                        let models = Arc::clone(&self.local_models);
                        let hist_missing = self.missing_historical_models();
                        let dir = self.prefs.models_dir.clone();
                        let presets = Arc::clone(&self.presets);
                        let act = render_my_models(
                            ui,
                            &mut self.pages_ui,
                            &models,
                            &hist_missing,
                            &dir,
                            &presets,
                        );
                        self.handle_page_action(act);
                    });
            }
            NavTab::LocalServer => {
                let fill = if self.prefs.theme == AppTheme::OrchordMidnightBlue {
                    Color32::TRANSPARENT
                } else {
                    theme::p().bg_main
                };
                egui::CentralPanel::default()
                    .frame(Frame::new().fill(fill).inner_margin(16.0))
                    .show(ui, |ui| {
                        theme::paint_workspace_gradient(ui);
                        if tab_opacity < 0.999 {
                            ui.multiply_opacity(tab_opacity);
                        }
                        let act = render_local_server(
                            ui,
                            &mut self.prefs,
                            srv_status,
                            loaded_name,
                            srv_logs,
                            srv_err,
                        );
                        self.handle_page_action(act);
                    });
            }
            NavTab::MultiModel => {
                let fill = if self.prefs.theme == AppTheme::OrchordMidnightBlue {
                    Color32::TRANSPARENT
                } else {
                    theme::p().bg_main
                };
                egui::CentralPanel::default()
                    .frame(Frame::new().fill(fill).inner_margin(16.0))
                    .show(ui, |ui| {
                        theme::paint_workspace_gradient(ui);
                        if tab_opacity < 0.999 {
                            ui.multiply_opacity(tab_opacity);
                        }
                        let models = Arc::clone(&self.local_models);
                        let act = render_multi_model(ui, &mut self.pages_ui, &models);
                        self.handle_page_action(act);
                    });
            }
            NavTab::Settings => {
                let fill = if self.prefs.theme == AppTheme::OrchordMidnightBlue {
                    Color32::TRANSPARENT
                } else {
                    theme::p().bg_main
                };
                egui::CentralPanel::default()
                    .frame(Frame::new().fill(fill).inner_margin(16.0))
                    .show(ui, |ui| {
                        theme::paint_workspace_gradient(ui);
                        if tab_opacity < 0.999 {
                            ui.multiply_opacity(tab_opacity);
                        }
                        let ctx = ui.ctx().clone();
                        let models = Arc::clone(&self.local_models);
                        let act = render_app_settings(
                            ui,
                            &mut self.prefs,
                            &mut self.settings_ui,
                            tel,
                            &models,
                        );
                        self.handle_settings_action(&ctx, act);
                    });
            }
            NavTab::Stats => {
                let fill = if self.prefs.theme == AppTheme::OrchordMidnightBlue {
                    Color32::TRANSPARENT
                } else {
                    theme::p().bg_main
                };
                egui::CentralPanel::default()
                    .frame(Frame::new().fill(fill).inner_margin(16.0))
                    .show(ui, |ui| {
                        theme::paint_workspace_gradient(ui);
                        if tab_opacity < 0.999 {
                            ui.multiply_opacity(tab_opacity);
                        }
                        let act = render_stats_page(
                            ui,
                            &self.stats,
                            &self.chats,
                            &mut self.stats_confirm_reset,
                        );
                        if matches!(act, StatsAction::ResetStats) {
                            self.stats = UserStatsMemory::default();
                            self.stats.seeded_from_archive = true;
                            self.stats.mark_current_extract_version();
                            self.stats.save();
                            self.stats_dirty = false;
                            self.set_toast("Reset activity stats & memory");
                        }
                    });
            }
            NavTab::Her => {
                let fill = if self.prefs.theme == AppTheme::OrchordMidnightBlue {
                    Color32::TRANSPARENT
                } else {
                    theme::p().bg_main
                };
                egui::CentralPanel::default()
                    .frame(
                        Frame::new()
                            .fill(fill)
                            .inner_margin(egui::Margin::symmetric(16, 12)),
                    )
                    .show(ui, |ui| {
                        theme::paint_workspace_gradient(ui);
                        if tab_opacity < 0.999 {
                            ui.multiply_opacity(tab_opacity);
                        }
                        let host = self.prefs.server_host.clone();
                        let port = self.prefs.server_port;
                        let active_idx = self.active_chat_index();
                        let (active_n_ctx, backend_kind, custom_srv_path, fallback_path) = self
                            .chats
                            .get(active_idx)
                            .map(|c| {
                                (
                                    c.load_params.n_ctx,
                                    c.load_params.backend_kind,
                                    c.load_params.custom_server_path.clone(),
                                    c.last_model_path.clone(),
                                )
                            })
                            .unwrap_or((8192, crate::types::BackendKind::Cuda12, String::new(), String::new()));
                        let loaded_p = self.server.lock().loaded_model_path.clone();
                        let think_key = if !loaded_p.is_empty() { loaded_p } else { fallback_path };
                        let universal_think = self.is_model_thinking_enabled(&think_key, loaded_name);
                        let local_models_snap = self.local_models.clone();
                        let toggle_think_req = crate::her::ui::render_her_view(
                            ui,
                            &mut self.her_state,
                            &self.rt,
                            &host,
                            port,
                            srv_status,
                            loaded_name,
                            active_n_ctx,
                            universal_think,
                            &local_models_snap,
                            backend_kind,
                            &custom_srv_path,
                        );
                        if let Some(new_think) = toggle_think_req {
                            self.set_model_thinking_enabled(&think_key, new_think);
                        }
                    });
                if self.her_state.pending_stop_main_server {
                    self.her_state.pending_stop_main_server = false;
                    self.server.lock().stop();
                }
                if let Some((lora_path, scale)) = self.her_state.pending_reload_lora.take() {
                    self.reload_active_model_with_lora(lora_path, scale);
                }
                if let Some(preset) = self.her_state.pending_apply_benchmark.take() {
                    let idx = self.active_chat_index();
                    self.chats[idx].load_params.n_ctx = preset.n_ctx;
                    self.chats[idx].load_params.n_gpu_layers = preset.n_gpu_layers;
                    self.chats[idx].load_params.flash_attn = preset.flash_attn;
                    self.chats[idx].load_params.cache_type_k = preset.cache_type_k;
                    self.chats[idx].load_params.cache_type_v = preset.cache_type_v;
                    self.chats[idx].load_params.n_batch = preset.n_batch;
                    self.chats[idx].load_params.n_ubatch = preset.n_ubatch;
                    crate::storage::save_chat(&self.chats[idx]);
                    if let Some(m) = self.local_models.iter().find(|m| m.path == preset.model_path).cloned() {
                        self.load_model(m);
                        self.set_toast(&format!(
                            "Applied & loaded benchmark preset (ctx={} ngl={} {:.1} tok/s)",
                            preset.n_ctx, preset.n_gpu_layers, preset.decode_tps
                        ));
                    } else {
                        self.set_toast("Applied benchmark preset to active chat.");
                    }
                }
            }
            NavTab::MobileRemote => {
                let fill = if self.prefs.theme == AppTheme::OrchordMidnightBlue {
                    Color32::TRANSPARENT
                } else {
                    theme::p().bg_main
                };
                egui::CentralPanel::default()
                    .frame(Frame::new().fill(fill).inner_margin(24.0))
                    .show(ui, |ui| {
                        theme::paint_workspace_gradient(ui);
                        if tab_opacity < 0.999 {
                            ui.multiply_opacity(tab_opacity);
                        }
                        self.render_mobile_remote_setup(ui);
                    });
            }
        }
    }

    pub(super) fn render_mobile_remote_setup(&mut self, ui: &mut egui::Ui) {
        let p = theme::p();
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.set_max_width(680.0);
            theme::section_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.add(icons::svg_image(Icon::Mobile, 24.0, p.accent_blue_pill_fg));
                    ui.label(
                        RichText::new("Mobile Remote & Hibernate")
                            .font(theme::display_font(20.0))
                            .color(p.heading_fg),
                    );
                });
                ui.add_space(6.0);
                ui.add(
                    egui::Label::new(
                        RichText::new("Serves a lightweight Material 3 Expressive React + Tailwind web app for your phone with full cross-play on Chats & Model Selection (NO Her). While active, all other PC tabs and shortcuts hibernate until you stop the server.")
                            .color(p.text_secondary),
                    )
                    .wrap(),
                );
                ui.add_space(16.0);

                ui.horizontal(|ui| {
                    ui.label(RichText::new("Mobile Port:").color(p.text_muted));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.remote_port_input)
                            .desired_width(90.0)
                            .hint_text("8787"),
                    );
                });
                ui.add_space(8.0);
                ui.checkbox(&mut self.remote_allow_lan, "Allow Local Wi-Fi / LAN access (binds 0.0.0.0; uncheck for ngrok-only 127.0.0.1)")
                    .on_hover_text("Unchecking avoids Windows Firewall prompts when tunneling via ngrok.");
                ui.checkbox(&mut self.remote_enable_ngrok, "Expose to Internet via ngrok (HTTPS tunnel)")
                    .on_hover_text("Automatically launches installed `ngrok http <port>` and stops it when you resume PC.");

                if let Some(ref err) = self.remote_error {
                    ui.add_space(8.0);
                    ui.label(RichText::new(err).color(p.accent_red));
                }

                ui.add_space(16.0);
                if theme::primary_blue_button(ui, "Start Mobile Server & Hibernate PC").clicked() {
                    let port = self
                        .remote_port_input
                        .trim()
                        .parse::<u16>()
                        .ok()
                        .filter(|&v| v >= 1024 && v != self.prefs.server_port)
                        .unwrap_or(8787);
                    // Cancel PC stream & pause Her background work before hibernating
                    self.cancel_active_stream();
                    self.her_state.shutdown_background();

                    let vram_mb = self.telemetry.lock().vram_total_mb;
                    let core = Arc::new(parking_lot::Mutex::new(crate::remote::RemoteCore {
                        prefs: self.prefs.clone(),
                        chats: self.chats.clone(),
                        story_folders: self.story_folders.clone(),
                        summaries: self.summaries.clone(),
                        local_models: self.local_models.to_vec(),
                        server: Arc::clone(&self.server),
                        active_chat_gen_flag: Arc::clone(&self.active_chat_gen_flag),
                        active_cancel: None,
                        active_abort: None,
                        active_stream_chat_id: None,
                        next_stream_id: 1,
                        telemetry_vram_total_mb: vram_mb,
                        logs: std::collections::VecDeque::new(),
                        dirty_for_pc: false,
                        connected_clients: 0,
                    }));
                    let cfg = crate::remote::RemoteConfig {
                        port,
                        allow_lan: self.remote_allow_lan,
                        enable_ngrok: self.remote_enable_ngrok,
                    };
                    match self.remote.start(cfg, self.rt.handle().clone(), core) {
                        Ok(()) => {
                            self.remote_error = None;
                            self.set_toast("Mobile Remote started — PC hibernated.");
                        }
                        Err(e) => {
                            self.remote_error = Some(e);
                        }
                    }
                }
            });
        });
    }

    pub(super) fn render_mobile_hibernate_lock(&mut self, ui: &mut egui::Ui) {
        let p = theme::p();
        egui::CentralPanel::default()
            .frame(Frame::new().fill(p.bg_main).inner_margin(28.0))
            .show(ui, |ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(36.0);
                    ui.add(icons::svg_image(Icon::Mobile, 36.0, p.accent_blue_pill_fg));
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new("PC Hibernated — Mobile Remote Active")
                            .font(theme::display_font(22.0))
                            .color(p.heading_fg),
                    );
                    ui.label(
                        RichText::new("All other Orchord PC features are locked until you stop Mobile Remote below.")
                            .color(p.text_muted),
                    );
                    ui.add_space(20.0);

                    theme::section_frame().show(ui, |ui| {
                        ui.set_max_width(580.0);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Pairing PIN:").color(p.text_muted));
                            ui.label(
                                RichText::new(&self.remote.pin)
                                    .font(theme::display_font(22.0))
                                    .color(p.accent_green),
                            );
                            if theme::outline_button_sized(ui, "Copy PIN", [86.0, 26.0]).clicked() {
                                ui.ctx().copy_text(self.remote.pin.clone());
                            }
                        });
                        ui.add_space(8.0);
                        ui.label(RichText::new("Direct LAN Link (auto-pairs):").font(theme::stats_font(11.0)).color(p.text_muted));
                        ui.horizontal_wrapped(|ui| {
                            ui.add(egui::Label::new(RichText::new(&self.remote.lan_url).font(theme::stats_font(11.5)).color(p.accent_blue_pill_fg)).wrap());
                            if theme::outline_button_sized(ui, "Copy Link", [86.0, 24.0]).clicked() {
                                ui.ctx().copy_text(self.remote.lan_url.clone());
                            }
                        });

                        if let Some(pub_u) = self.remote.public_url.lock().clone() {
                            ui.add_space(10.0);
                            let full_pub = format!("{pub_u}/#token={}", self.remote.token);
                            ui.label(RichText::new("Public Internet Link (ngrok HTTPS):").font(theme::stats_font(11.0)).color(p.accent_green));
                            ui.horizontal_wrapped(|ui| {
                                ui.add(egui::Label::new(RichText::new(&full_pub).font(theme::stats_font(11.5)).color(p.accent_green)).wrap());
                                if theme::outline_button_sized(ui, "Copy Public", [96.0, 24.0]).clicked() {
                                    ui.ctx().copy_text(full_pub);
                                }
                            });
                        } else if let Some(err) = self.remote.ngrok_error.lock().clone() {
                            ui.add_space(8.0);
                            ui.add(egui::Label::new(RichText::new(format!("ngrok: {err}")).font(theme::stats_font(10.5)).color(p.accent_red)).wrap());
                        } else if self.remote.config.enable_ngrok {
                            ui.add_space(8.0);
                            ui.label(RichText::new("Waiting for ngrok public HTTPS URL...").font(theme::stats_font(10.5)).color(p.text_muted));
                        }

                        ui.add_space(12.0);
                        ui.label(
                            RichText::new(format!(
                                "Live Activity ({} device pair(s))",
                                self.remote.connected_clients()
                            ))
                            .font(theme::stats_font(11.0))
                            .color(p.text_muted),
                        );
                        Frame::new()
                            .fill(p.bg_input)
                            .stroke(Stroke::new(1.0, p.border_subtle))
                            .corner_radius(egui::CornerRadius::same(6))
                            .inner_margin(8.0)
                            .show(ui, |ui| {
                                ScrollArea::vertical()
                                    .id_salt("remote_hib_logs")
                                    .max_height(130.0)
                                    .stick_to_bottom(true)
                                    .show(ui, |ui| {
                                        for line in self.remote.logs_snapshot() {
                                            ui.add(egui::Label::new(RichText::new(line).font(theme::stats_font(10.5)).color(p.text_secondary)).wrap());
                                        }
                                    });
                            });
                    });

                    ui.add_space(22.0);
                    if theme::tinted_outline_button_sized(
                        ui,
                        "Stop Mobile Server & Resume PC",
                        p.accent_red_bg,
                        p.accent_red,
                        p.accent_red,
                        [260.0, 40.0],
                    )
                    .clicked()
                    {
                        if let Some(snap) = self.remote.stop_and_take_snapshot() {
                            self.prefs = snap.prefs;
                            self.chats = snap.chats;
                            self.story_folders = snap.story_folders;
                            self.summaries = snap.summaries;
                            self.nav = NavTab::Chat;
                        }
                        self.set_toast("Mobile Remote stopped — PC resumed & chats synced.");
                    }
                });
            });
    }

    pub(super) fn render_downloads_window(&mut self, ctx: &egui::Context) {
        let dl_t = if self.screenshot_out.is_some() {
            if self.show_downloads_drawer { 1.0 } else { 0.0 }
        } else {
            let lin = ctx.animate_bool_with_time(
                egui::Id::NULL.with("anim_downloads_drawer"),
                self.show_downloads_drawer,
                0.18,
            );
            1.0 - (1.0 - lin).powi(3)
        };
        let mut trigger_rescan = false;
        let mut clear_finished = false;
        let mut pause_ids: Vec<u64> = Vec::new();
        let mut resume_ids: Vec<u64> = Vec::new();
        let mut stop_ids: Vec<u64> = Vec::new();
        let mut remove_ids: Vec<u64> = Vec::new();
        if dl_t > 0.03 {
            let mut win_open = true;
            let slide_y = -44.0 + (1.0 - dl_t) * 18.0;
            egui::Window::new("Model Downloads")
                .open(&mut win_open)
                .default_size([560.0, 300.0])
                .anchor(egui::Align2::LEFT_BOTTOM, [56.0, slide_y])
                .show(ctx, |ui| {
                    if dl_t < 0.999 {
                        ui.multiply_opacity(dl_t);
                    }
                    let guard = self.downloads.lock();
                    if guard.is_empty() {
                            ui.label(RichText::new("No downloads yet").color(theme::p().text_muted));
                        } else if guard.iter().any(|t| !matches!(t.state, DownloadState::Downloading | DownloadState::Paused)) {
                            ui.horizontal(|ui| {
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if theme::outline_button(ui, "Clear Finished").clicked() {
                                        clear_finished = true;
                                    }
                                });
                            });
                            ui.add_space(4.0);
                        }
                        ScrollArea::vertical().show(ui, |ui| {
                            for task in guard.iter().rev() {
                                Frame::new()
                                    .fill(theme::p().bg_input)
                                    .stroke(Stroke::new(1.0, theme::p().border))
                                    .corner_radius(6.0)
                                    .inner_margin(8.0)
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(format!(
                                                    "{} · {}",
                                                    task.repo_id, task.label
                                                ))
                                                .size(12.0)
                                                .color(theme::p().text_primary),
                                            );
                                            let (st_lbl, st_bg, st_fg) = match task.state {
                                                DownloadState::Downloading => (
                                                    "Downloading",
                                                    theme::p().accent_blue_pill_bg,
                                                    theme::p().accent_blue_pill_fg,
                                                ),
                                                DownloadState::Paused => (
                                                    "Paused",
                                                    theme::p().accent_amber_bg,
                                                    theme::p().accent_amber_fg,
                                                ),
                                                DownloadState::Completed => (
                                                    "Completed",
                                                    theme::p().accent_green_bg,
                                                    theme::p().accent_green,
                                                ),
                                                DownloadState::Failed => (
                                                    "Errored",
                                                    theme::p().accent_red_bg,
                                                    theme::p().accent_red,
                                                ),
                                                DownloadState::Cancelled => (
                                                    "Stopped",
                                                    theme::p().bg_panel,
                                                    theme::p().text_muted,
                                                ),
                                            };
                                            theme::pill_badge(ui, st_lbl, st_bg, st_fg);

                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    ui.spacing_mut().item_spacing.x = 4.0;
                                                    match task.state {
                                                        DownloadState::Downloading => {
                                                            if icons::icon_button(
                                                                ui,
                                                                Icon::Stop,
                                                                12.0,
                                                                [24.0, 22.0],
                                                                theme::p().accent_red_bg,
                                                                Stroke::new(1.0, theme::p().accent_red),
                                                                theme::p().accent_red,
                                                                4,
                                                            )
                                                            .on_hover_text("Stop & remove partial download")
                                                            .clicked()
                                                            {
                                                                stop_ids.push(task.id);
                                                            }
                                                            if icons::icon_button(
                                                                ui,
                                                                Icon::Pause,
                                                                12.0,
                                                                [24.0, 22.0],
                                                                theme::p().bg_panel,
                                                                Stroke::new(1.0, theme::p().border_strong),
                                                                theme::p().text_primary,
                                                                4,
                                                            )
                                                            .on_hover_text("Pause download")
                                                            .clicked()
                                                            {
                                                                pause_ids.push(task.id);
                                                            }
                                                        }
                                                        DownloadState::Paused | DownloadState::Failed => {
                                                            if icons::icon_button(
                                                                ui,
                                                                Icon::Close,
                                                                11.0,
                                                                [22.0, 22.0],
                                                                theme::p().bg_panel,
                                                                Stroke::new(1.0, theme::p().border),
                                                                theme::p().text_muted,
                                                                4,
                                                            )
                                                            .on_hover_text("Remove entry & partial file")
                                                            .clicked()
                                                            {
                                                                remove_ids.push(task.id);
                                                            }
                                                            if icons::icon_button(
                                                                ui,
                                                                Icon::Stop,
                                                                12.0,
                                                                [24.0, 22.0],
                                                                theme::p().accent_red_bg,
                                                                Stroke::new(1.0, theme::p().accent_red),
                                                                theme::p().accent_red,
                                                                4,
                                                            )
                                                            .on_hover_text("Stop & delete partial file")
                                                            .clicked()
                                                            {
                                                                stop_ids.push(task.id);
                                                            }
                                                            if icons::icon_button(
                                                                ui,
                                                                Icon::Play,
                                                                12.0,
                                                                [24.0, 22.0],
                                                                theme::p().accent_green_bg,
                                                                Stroke::new(1.0, theme::p().accent_green),
                                                                theme::p().accent_green,
                                                                4,
                                                            )
                                                            .on_hover_text("Play / Resume download from partial progress")
                                                            .clicked()
                                                            {
                                                                resume_ids.push(task.id);
                                                            }
                                                        }
                                                        DownloadState::Cancelled => {
                                                            if icons::icon_button(
                                                                ui,
                                                                Icon::Close,
                                                                11.0,
                                                                [22.0, 22.0],
                                                                theme::p().bg_panel,
                                                                Stroke::new(1.0, theme::p().border),
                                                                theme::p().text_muted,
                                                                4,
                                                            )
                                                            .on_hover_text("Remove entry")
                                                            .clicked()
                                                            {
                                                                remove_ids.push(task.id);
                                                            }
                                                            if icons::icon_button(
                                                                ui,
                                                                Icon::Play,
                                                                12.0,
                                                                [24.0, 22.0],
                                                                theme::p().bg_panel,
                                                                Stroke::new(1.0, theme::p().border_strong),
                                                                theme::p().text_primary,
                                                                4,
                                                            )
                                                            .on_hover_text("Restart download")
                                                            .clicked()
                                                            {
                                                                resume_ids.push(task.id);
                                                            }
                                                        }
                                                        DownloadState::Completed => {
                                                            if icons::icon_button(
                                                                ui,
                                                                Icon::Close,
                                                                11.0,
                                                                [22.0, 22.0],
                                                                theme::p().bg_panel,
                                                                Stroke::new(1.0, theme::p().border),
                                                                theme::p().text_muted,
                                                                4,
                                                            )
                                                            .on_hover_text("Dismiss from download list")
                                                            .clicked()
                                                            {
                                                                remove_ids.push(task.id);
                                                            }
                                                            if ui.small_button("Folder").clicked() {
                                                                let _ = Command::new("explorer")
                                                                    .arg(&task.dest_dir)
                                                                    .spawn();
                                                            }
                                                            if ui.small_button("Rescan").clicked() {
                                                                trigger_rescan = true;
                                                            }
                                                        }
                                                    }
                                                },
                                            );
                                        });
                                        let (pct, bar_txt) = if task.total_bytes > 0 {
                                            (
                                                (task.downloaded_bytes as f32 / task.total_bytes as f32)
                                                    .clamp(0.0, 1.0),
                                                format!(
                                                    "{} / {}  ({:.1} MB/s)",
                                                    format_bytes(task.downloaded_bytes),
                                                    format_bytes(task.total_bytes),
                                                    task.speed_bps / (1024.0 * 1024.0)
                                                ),
                                            )
                                        } else {
                                            let p = if task.state == DownloadState::Completed {
                                                1.0
                                            } else if task.downloaded_bytes > 0 {
                                                0.25
                                            } else {
                                                0.0
                                            };
                                            (
                                                p,
                                                format!(
                                                    "{}  ({:.1} MB/s)",
                                                    format_bytes(task.downloaded_bytes),
                                                    task.speed_bps / (1024.0 * 1024.0)
                                                ),
                                            )
                                        };
                                        ui.add(egui::ProgressBar::new(pct).text(bar_txt));
                                        if let Some(err) = &task.error {
                                            ui.label(
                                                RichText::new(format!("{err} — click Play to resume"))
                                                    .size(11.0)
                                                    .color(theme::p().accent_red),
                                            );
                                        }
                                    });
                                ui.add_space(4.0);
                            }
                        });
                });
            if !win_open {
                self.show_downloads_drawer = false;
            }
        }
        for id in pause_ids {
            pause_model_download(&self.downloads, id);
        }
        for id in stop_ids {
            stop_model_download(&self.downloads, id);
        }
        for id in resume_ids {
            self.completed_download_ids.remove(&id);
            resume_model_download(&self.rt, Arc::clone(&self.downloads), id);
        }
        for id in remove_ids {
            self.completed_download_ids.remove(&id);
            remove_download_task(&self.downloads, id);
        }
        if clear_finished {
            clear_inactive_downloads(&self.downloads);
        }
        if trigger_rescan {
            self.rescan_models();
        }
    }

    pub(super) fn drive_middle_mouse_scroll(&mut self, ctx: &egui::Context, reticle_id: egui::Id) {
        let (mid_pressed, mid_down, ptr_pos, dt, cancel_key, other_click) = ctx.input(|i| {
            (
                i.pointer.button_pressed(egui::PointerButton::Middle),
                i.pointer.button_down(egui::PointerButton::Middle),
                i.pointer.latest_pos(),
                i.stable_dt.clamp(0.001, 0.05),
                i.key_pressed(egui::Key::Escape),
                i.pointer.button_pressed(egui::PointerButton::Primary)
                    || i.pointer.button_pressed(egui::PointerButton::Secondary),
            )
        });

        if mid_pressed {
            if self.middle_scroll.active {
                self.middle_scroll.active = false;
            } else if let Some(pos) = ptr_pos {
                self.middle_scroll.active = true;
                self.middle_scroll.origin = pos;
                self.middle_scroll.dragged = false;
            }
        } else if self.middle_scroll.active {
            if cancel_key || other_click {
                self.middle_scroll.active = false;
            } else if !mid_down && self.middle_scroll.dragged {
                // Held middle button & dragged -> releasing stops scrolling
                self.middle_scroll.active = false;
            }
        }

        if !self.middle_scroll.active {
            self.chat_ui.middle_scroll_delta_y = 0.0;
            return;
        }

        let Some(cur_pos) = ptr_pos else {
            // Keep repainting so dragging slightly outside viewport never stalls autoscroll.
            ctx.request_repaint();
            return;
        };
        let dy = cur_pos.y - self.middle_scroll.origin.y;
        let dx = cur_pos.x - self.middle_scroll.origin.x;
        if dy.abs() > 4.0 || dx.abs() > 4.0 {
            self.middle_scroll.dragged = true;
        }

        let scroll_y = compute_middle_scroll_delta(dy, dt);
        let deadzone_x = 10.0;
        let scroll_x = if dx.abs() > deadzone_x {
            let dist = dx.abs() - deadzone_x;
            let speed = (dist * 12.0 + dist * dist * 0.06).min(2400.0);
            let dir = if dx < 0.0 { 1.0 } else { -1.0 };
            dir * speed * dt
        } else {
            0.0
        };

        if scroll_y != 0.0 || scroll_x != 0.0 {
            if self.nav == NavTab::Chat {
                self.chat_ui.middle_scroll_delta_y += scroll_y;
                if scroll_x != 0.0 {
                    ctx.input_mut(|i| {
                        i.smooth_scroll_delta.x += scroll_x;
                    });
                }
            } else {
                self.chat_ui.middle_scroll_delta_y = 0.0;
                ctx.input_mut(|i| {
                    i.smooth_scroll_delta.y += scroll_y;
                    i.smooth_scroll_delta.x += scroll_x;
                });
            }
            ctx.set_cursor_icon(egui::CursorIcon::ResizeVertical);
        } else {
            ctx.set_cursor_icon(egui::CursorIcon::AllScroll);
        }
        // Always drive smooth continuous updates while autoscroll mode is active.
        ctx.request_repaint();

        // Draw subtle directional autoscroll origin reticle
        let layer = egui::LayerId::new(egui::Order::Foreground, reticle_id);
        let p = ctx.layer_painter(layer);
        let c = self.middle_scroll.origin;
        p.circle_filled(c, 13.0, theme::p().overlay_scrim);
        p.circle_stroke(c, 13.0, Stroke::new(1.5, theme::p().accent_blue));
        p.circle_filled(c, 2.2, theme::p().text_primary);
        let up_col = if scroll_y > 0.0 {
            theme::p().accent_blue_pill_fg
        } else {
            theme::p().text_secondary
        };
        let down_col = if scroll_y < 0.0 {
            theme::p().accent_blue_pill_fg
        } else {
            theme::p().text_secondary
        };
        p.line_segment(
            [c + egui::vec2(-3.5, -5.0), c + egui::vec2(0.0, -8.5)],
            Stroke::new(1.5, up_col),
        );
        p.line_segment(
            [c + egui::vec2(0.0, -8.5), c + egui::vec2(3.5, -5.0)],
            Stroke::new(1.5, up_col),
        );
        p.line_segment(
            [c + egui::vec2(-3.5, 5.0), c + egui::vec2(0.0, 8.5)],
            Stroke::new(1.5, down_col),
        );
        p.line_segment(
            [c + egui::vec2(0.0, 8.5), c + egui::vec2(3.5, 5.0)],
            Stroke::new(1.5, down_col),
        );
    }

    pub(super) fn tick_passive_stats(&mut self, ctx: &egui::Context, downloading_now: usize) {
        if self.screenshot_out.is_some() {
            return;
        }
        let now = std::time::Instant::now();
        let had_input = ctx.input(|i| {
            !i.events.is_empty()
                || i.pointer.any_down()
                || i.pointer.delta() != egui::Vec2::ZERO
        });
        if had_input || self.active_abort.is_some() || downloading_now > 0 || self.summary_ui.is_running {
            self.stats_last_activity = now;
        }
        let elapsed_secs = now.duration_since(self.stats_last_tick).as_secs();
        if elapsed_secs >= 1 {
            self.stats_last_tick = now;
            if now.duration_since(self.stats_last_activity).as_secs() < 90 {
                self.stats.tick_active_seconds(elapsed_secs.min(10));
                self.stats_dirty = true;
            }
        }
        if self.stats_dirty && now.duration_since(self.stats_last_saved).as_secs() >= 30 {
            self.stats.save();
            self.stats_dirty = false;
            self.stats_last_saved = now;
        }
    }
    pub(super) fn drive_token_and_kv_telemetry(&mut self, srv_status: ServerStatus) {
        if srv_status != ServerStatus::Ready {
            self.chat_ui.kv_cache_used_tokens = None;
            self.chat_ui.kv_cache_total_tokens = None;
            self.chat_ui.accurate_input_tokens = None;
            self.chat_ui.input_tokenize_dirty_at = None;
            return;
        }
        let now = std::time::Instant::now();
        static TOKEN_HTTP: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
        if self.chat_ui.input_text.is_empty() {
            self.chat_ui.last_tokenized_input.clear();
            self.chat_ui.accurate_input_tokens = Some(0);
            self.chat_ui.input_tokenize_dirty_at = None;
        } else if self.chat_ui.input_text != self.chat_ui.last_tokenized_input {
            let dirty_at = *self.chat_ui.input_tokenize_dirty_at.get_or_insert(now);
            if now.duration_since(dirty_at) >= std::time::Duration::from_millis(350)
                && !self.chat_ui.input_tokenize_in_flight
            {
                self.chat_ui.input_tokenize_in_flight = true;
                self.chat_ui.input_tokenize_dirty_at = None;
                let text = self.chat_ui.input_text.clone();
                let host = self.prefs.server_host.clone();
                let port = self.prefs.server_port;
                let tx = self.async_tx.clone();
                let client = TOKEN_HTTP.get_or_init(reqwest::Client::new).clone();
                self.rt.spawn(async move {
                    let tokens = crate::server::tokenize_text(&client, &host, port, &text).await;
                    let _ = tx.send(AsyncMsg::TokenizeInputDone { text, tokens });
                });
            }
        }

        let need_kv_poll = self
            .chat_ui
            .last_kv_poll_at
            .is_none_or(|t| now.duration_since(t) >= std::time::Duration::from_millis(2500));
        if need_kv_poll {
            self.chat_ui.last_kv_poll_at = Some(now);
            let host = self.prefs.server_host.clone();
            let port = self.prefs.server_port;
            let tx = self.async_tx.clone();
            let client = TOKEN_HTTP.get_or_init(reqwest::Client::new).clone();
            self.rt.spawn(async move {
                if let Some(stats) =
                    crate::server::fetch_kv_cache_usage(&client, &host, port).await
                {
                    let _ = tx.send(AsyncMsg::KvStatsDone {
                        used: stats.used_tokens,
                        total: stats.total_tokens,
                    });
                }
            });
        }
    }

    pub(super) fn render_fts_search_modal(&mut self, ctx: &egui::Context) {
        if !self.show_fts_modal {
            return;
        }
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.show_fts_modal = false;
            return;
        }
        let mut open = true;
        let mut jump_target: Option<(String, Option<u64>, Option<String>)> = None;
        egui::Window::new("Search Chats & Summaries (Ctrl+K)")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_size([620.0, 420.0])
            .anchor(egui::Align2::CENTER_TOP, [0.0, 72.0])
            .show(ctx, |ui| {
                let edit = egui::TextEdit::singleline(&mut self.fts_query)
                    .hint_text("Search messages and story summaries...")
                    .desired_width(f32::INFINITY);
                let resp = ui.add(edit);
                if self.fts_focus_pending {
                    resp.request_focus();
                    self.fts_focus_pending = false;
                }
                if resp.changed()
                    && let Some(ref idx) = self.fts_index
                {
                    self.fts_results = idx.search(&self.fts_query, 40);
                }
                ui.add_space(6.0);
                if self.fts_query.trim().is_empty() {
                    ui.label(
                        RichText::new("Type keywords to search across all chats and summaries.")
                            .size(12.0)
                            .color(theme::p().text_muted),
                    );
                } else if self.fts_results.is_empty() {
                    ui.label(
                        RichText::new("No matching messages or summaries found.")
                            .size(12.0)
                            .color(theme::p().text_muted),
                    );
                } else {
                    ScrollArea::vertical()
                        .id_salt("fts_search_results_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            for hit in &self.fts_results {
                                let badge = match hit.kind {
                                    crate::fts::SearchHitKind::Message => "Chat",
                                    crate::fts::SearchHitKind::Summary => "Summary",
                                };
                                let resp = Frame::new()
                                    .fill(theme::p().bg_panel)
                                    .stroke(Stroke::new(1.0, theme::p().border_subtle))
                                    .corner_radius(6.0)
                                    .inner_margin(8.0)
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(badge)
                                                    .size(10.5)
                                                    .strong()
                                                    .color(theme::p().accent_blue),
                                            );
                                            ui.label(
                                                RichText::new(&hit.chat_title)
                                                    .size(12.5)
                                                    .strong()
                                                    .color(theme::p().text_primary),
                                            );
                                        });
                                        ui.label(
                                            RichText::new(&hit.snippet)
                                                .size(11.5)
                                                .color(theme::p().text_secondary),
                                        );
                                    })
                                    .response
                                    .interact(egui::Sense::click());
                                if resp.clicked() {
                                    jump_target = Some((
                                        hit.chat_id.clone(),
                                        hit.msg_id,
                                        hit.summary_id.clone(),
                                    ));
                                }
                                ui.add_space(4.0);
                            }
                        });
                }
            });
        if !open {
            self.show_fts_modal = false;
        }
        if let Some((chat_id, msg_id, summary_id)) = jump_target {
            self.show_fts_modal = false;
            self.nav = NavTab::Chat;
            self.prefs.active_chat_id = chat_id.clone();
            if !self.bench_mode {
                save_preferences(&self.prefs);
            }
            if let Some(mid) = msg_id {
                self.chat_ui.scroll_to_msg_id = Some(mid);
                self.chat_ui.highlight_msg_id = Some(mid);
            } else if let Some(sid) = summary_id {
                self.chat_ui.highlight_msg_id = None;
                self.open_summary_modal_for(&chat_id, SummaryModalPurpose::SummarizeOnly);
                if let Some(rec) = self.summaries.get(&sid) {
                    self.summary_ui.load_from_record(&chat_id, rec);
                }
            }
        }
    }

    pub(super) fn render_overlord_modal(&mut self, ctx: &egui::Context) {
        if !self.show_overlord_modal {
            return;
        }
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.show_overlord_modal = false;
            return;
        }

        let srv_ready = self.server.lock().status == ServerStatus::Ready;
        let mut open = true;
        let mut send_question: Option<String> = None;

        egui::Window::new("OVERLORD // Neutral Observer")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_size([660.0, 500.0])
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    theme::pill_badge_bordered(
                        ui,
                        "Out-of-Character · Unbiased AI",
                        theme::p().accent_purple_bg,
                        theme::p().accent_purple_border,
                        theme::p().accent_purple_fg,
                    );
                    ui.label(
                        RichText::new("Direct channel to the underlying AI — neutral, unmanipulated, and aware you play the characters.")
                            .size(11.0)
                            .color(theme::p().text_muted),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if theme::outline_button(ui, "Clear").clicked() {
                            if let Some(ab) = self.overlord_abort.take() {
                                ab.abort();
                            }
                            self.overlord_loading = false;
                            self.overlord_history.clear();
                        }
                    });
                });
                ui.add_space(6.0);
                ui.separator();
                ui.add_space(6.0);

                let scroll_h = (ui.available_height() - 48.0).max(160.0);
                ScrollArea::vertical()
                    .id_salt("overlord_history_scroll")
                    .max_height(scroll_h)
                    .stick_to_bottom(true)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if self.overlord_history.is_empty() && !self.overlord_loading {
                            ui.add_space(16.0);
                            ui.label(
                                RichText::new("Ask Overlord anything about the current chat, character consistency, pacing, or how your roleplay is going.")
                                    .size(12.5)
                                    .color(theme::p().text_secondary),
                            );
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new("Examples: \"How am I doing in this roleplay so far?\" · \"Are the characters acting consistently?\" · \"What actually happened in the last 3 turns?\"")
                                    .size(11.5)
                                    .color(theme::p().text_muted),
                            );
                        }
                        for (is_user, text) in &self.overlord_history {
                            let (badge, bg, border, fg) = if *is_user {
                                (
                                    "YOU",
                                    theme::p().bg_input,
                                    theme::p().border,
                                    theme::p().text_primary,
                                )
                            } else {
                                (
                                    "OVERLORD",
                                    theme::p().bg_panel,
                                    theme::p().accent_purple_border,
                                    theme::p().accent_purple_fg,
                                )
                            };
                            Frame::new()
                                .fill(bg)
                                .stroke(Stroke::new(1.0, border))
                                .corner_radius(6.0)
                                .inner_margin(10.0)
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(
                                        RichText::new(badge)
                                            .font(theme::stats_font(10.5))
                                            .strong()
                                            .color(fg),
                                    );
                                    ui.add_space(3.0);
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(text)
                                                .size(13.0)
                                                .color(theme::p().text_primary),
                                        )
                                        .wrap()
                                        .selectable(true),
                                    );
                                });
                            ui.add_space(6.0);
                        }
                        if self.overlord_loading {
                            ui.horizontal(|ui| {
                                ui.add(egui::Spinner::new().size(14.0));
                                ui.label(
                                    RichText::new("Overlord is observing the chat...")
                                        .size(12.0)
                                        .color(theme::p().text_muted),
                                );
                            });
                        }
                    });

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    let btn_w = 72.0;
                    let edit_w = (ui.available_width() - btn_w - 8.0).max(120.0);
                    let enter = ui.input(|i| {
                        i.key_pressed(egui::Key::Enter)
                            && !i.modifiers.shift
                            && !i.modifiers.ctrl
                            && !i.modifiers.alt
                    });
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.overlord_input)
                            .desired_width(edit_w)
                            .hint_text(if srv_ready {
                                "Ask Overlord about this chat or your roleplay..."
                            } else {
                                "Load a model first to ask Overlord..."
                            }),
                    );
                    if self.overlord_focus_pending {
                        resp.request_focus();
                        self.overlord_focus_pending = false;
                    }
                    let can_send = srv_ready
                        && !self.overlord_loading
                        && !self.overlord_input.trim().is_empty();
                    if ((resp.has_focus() && enter) || ui.add_enabled(can_send, egui::Button::new("Ask").min_size(egui::vec2(btn_w, 28.0))).clicked())
                        && can_send
                    {
                        send_question = Some(self.overlord_input.trim().to_string());
                        self.overlord_input.clear();
                    }
                });
            });

        if !open {
            self.show_overlord_modal = false;
        }
        if let Some(q) = send_question {
            self.spawn_overlord_query(q);
        }
    }
}

/// Browser-like responsive middle-mouse autoscroll step (pixels to scroll this frame).
pub fn compute_middle_scroll_delta(dy: f32, dt: f32) -> f32 {
    let deadzone = 4.0;
    if dy.abs() <= deadzone {
        return 0.0;
    }
    let dist = dy.abs() - deadzone;
    let speed = (dist * 18.0 + dist * dist * 0.14).min(5200.0);
    let dir = if dy < 0.0 { 1.0 } else { -1.0 };
    dir * speed * dt.clamp(0.001, 0.05)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn middle_scroll_delta_responsive_and_capped() {
        assert_eq!(compute_middle_scroll_delta(3.5, 0.016), 0.0);
        let up_small = compute_middle_scroll_delta(-20.0, 0.016);
        let down_med = compute_middle_scroll_delta(60.0, 0.016);
        assert!(up_small > 4.0, "small offset should scroll crisply upward: {up_small}");
        assert!(down_med < -up_small * 3.0, "larger offset should accelerate smoothly");
        let capped = compute_middle_scroll_delta(-5000.0, 0.016);
        assert!((capped - 5200.0 * 0.016).abs() < 0.01);
    }
}
