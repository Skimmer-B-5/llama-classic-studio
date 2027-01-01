use super::*;
impl StudioApp {
    pub(super) fn refresh_detected_backends(&mut self) {
        let custom_path = self
            .chats
            .get(self.active_chat_index())
            .map(|c| c.load_params.custom_server_path.clone())
            .unwrap_or_default();
        let detected = detect_all_backends(&self.server, &custom_path);
        // Preserve already-fetched release info / check statuses cleanly when rescanning.
        let prev = self.settings_ui.backends.clone();
        self.settings_ui.backends = detected
            .into_iter()
            .map(|mut b| {
                if let Some(old) = prev.iter().find(|o| o.target == b.target) {
                    b.latest_version = old.latest_version.clone();
                    b.update_available = old.update_available;
                    b.release = old.release.clone();
                    if old.update_busy {
                        b.update_busy = true;
                        b.update_status = old.update_status.clone();
                    }
                }
                b
            })
            .collect();
    }

    pub(super) fn handle_settings_action(&mut self, ctx: &egui::Context, action: SettingsAction) {
        match action {
            SettingsAction::None => {}
            SettingsAction::ChangeTheme(kind) => {
                self.prefs.theme = kind;
                if matches!(kind, AppTheme::Paper | AppTheme::Charcoal) {
                    self.prefs.claude_easter_egg_unlocked = true;
                }
                save_preferences(&self.prefs);
                theme::apply_theme(ctx, kind);
                self.set_toast(format!("Theme switched to {}", kind.label()));
            }
            SettingsAction::UnlockClaudeEasterEgg => {
                self.prefs.claude_easter_egg_unlocked = true;
                let next = if self.prefs.theme == AppTheme::Charcoal {
                    AppTheme::Paper
                } else {
                    AppTheme::Charcoal
                };
                self.prefs.theme = next;
                save_preferences(&self.prefs);
                theme::apply_theme(ctx, next);
                self.set_toast("Easter Egg unlocked: Secret Claude themes revealed!");
            }
            SettingsAction::SavePrefs => {
                save_preferences(&self.prefs);
            }
            SettingsAction::ChangeModelsDir => {
                self.handle_page_action(PageAction::ChangeModelsDir);
            }
            SettingsAction::OpenModelsDir => {
                self.handle_page_action(PageAction::OpenModelsDirInExplorer);
            }
            SettingsAction::OpenAppDataDir => {
                let dir = app_data_dir().to_string_lossy().to_string();
                let _ = Command::new("explorer").arg(dir).spawn();
            }
            SettingsAction::ClearHfCaches => {
                clear_hf_caches();
                self.set_toast("Cleared Hugging Face discovery & search caches");
            }
            SettingsAction::ImportFromLmStudio => {
                self.handle_page_action(PageAction::ImportFromLmStudio);
            }
            SettingsAction::ResetPrefsToDefaults => {
                self.prefs = AppPreferences::default();
                self.quick_rewrite_presets_arc =
                    Arc::from(self.prefs.quick_rewrite_presets.as_slice());
                save_preferences(&self.prefs);
                theme::set_chat_typography(
                    self.prefs.chat_font_size,
                    self.prefs.chat_line_height_mult,
                );
                theme::apply_theme(ctx, self.prefs.theme);
                self.set_toast("Reset application preferences to defaults");
            }
            SettingsAction::RefreshBackends => {
                self.refresh_detected_backends();
            }
            SettingsAction::CheckBackendUpdates => {
                self.refresh_detected_backends();
                self.settings_ui.checking_updates = true;
                self.settings_ui.last_check_summary =
                    Some("Querying official GitHub release feeds...".to_string());
                let tx = self.upd_tx.clone();
                self.rt.spawn(async move {
                    let (llama_release, ollama_release) = fetch_official_releases().await;
                    let _ = tx.send(UpdateProgressMsg::ChecksReady {
                        llama_release,
                        ollama_release,
                    });
                });
            }
            SettingsAction::UpdateBackend(target) => {
                if let Some(b) = self
                    .settings_ui
                    .backends
                    .iter_mut()
                    .find(|b| b.target == target)
                    && let Some(rel) = b.release.clone()
                {
                    b.update_busy = true;
                    b.update_status = "Starting staged update...".to_string();
                    spawn_llama_backend_update(
                        &self.rt,
                        target,
                        rel,
                        Arc::clone(&self.server),
                        self.upd_tx.clone(),
                    );
                }
            }
            SettingsAction::UpdateAllSafeBackends => {
                let targets: Vec<(BackendTarget, BackendReleaseInfo)> = self
                    .settings_ui
                    .backends
                    .iter()
                    .filter_map(|b| {
                        if b.can_auto_update
                            && b.installed
                            && b.update_available == Some(true)
                            && !b.update_busy
                        {
                            b.release.clone().map(|r| (b.target, r))
                        } else {
                            None
                        }
                    })
                    .collect();
                for (target, rel) in targets {
                    if let Some(b) = self
                        .settings_ui
                        .backends
                        .iter_mut()
                        .find(|b| b.target == target)
                    {
                        b.update_busy = true;
                        b.update_status = "Queued for staged update...".to_string();
                    }
                    spawn_llama_backend_update(
                        &self.rt,
                        target,
                        rel,
                        Arc::clone(&self.server),
                        self.upd_tx.clone(),
                    );
                }
            }
            SettingsAction::ConfirmOllamaUpdate => {
                if let Some(b) = self
                    .settings_ui
                    .backends
                    .iter_mut()
                    .find(|b| b.target == BackendTarget::Ollama)
                {
                    b.update_busy = true;
                    b.update_status = "Starting official Ollama upgrade...".to_string();
                }
                spawn_ollama_winget_upgrade(&self.rt, self.upd_tx.clone());
            }
            SettingsAction::RollbackBackend(target) => {
                if let Some(b) = self
                    .settings_ui
                    .backends
                    .iter_mut()
                    .find(|b| b.target == target)
                {
                    b.update_busy = true;
                    b.update_status = "Rolling back to backed-up version...".to_string();
                }
                spawn_rollback_backend(
                    &self.rt,
                    target,
                    Arc::clone(&self.server),
                    self.upd_tx.clone(),
                );
            }
            SettingsAction::OpenUrl(url) => {
                self.handle_page_action(PageAction::OpenUrl(url));
            }
        }
    }

    pub(super) fn sync_and_save_search_prefs(&mut self) {
        self.prefs.search_query = self.pages_ui.search_query.clone();
        self.prefs.search_sort = self.pages_ui.search_sort.clone();
        self.prefs.search_filter_mode = self.pages_ui.search_filter_mode.as_key().to_string();
        self.prefs.search_arch_filter = self.pages_ui.search_arch_filter.clone();
        self.prefs.search_quant_filter = self.pages_ui.search_quant_filter.clone();
        self.prefs.search_selected_repo = self.pages_ui.selected_repo.clone();
        self.prefs.search_files_compat_only = self.pages_ui.files_compat_only;
        save_preferences(&self.prefs);
    }

    pub(super) fn spawn_search_request(&mut self, query: String, sort: String) {
        self.search_request_id = self.search_request_id.wrapping_add(1);
        let req_id = self.search_request_id;
        if let Some(prev) = self.search_abort.take() {
            prev.abort();
        }
        self.pages_ui.search_loading = true;
        self.pages_ui.search_error = None;
        let tx = self.async_tx.clone();
        let join = self.rt.spawn(async move {
            let res = search_gguf_models(&query, &sort).await;
            let _ = tx.send(AsyncMsg::SearchDone {
                request_id: req_id,
                query,
                sort,
                res,
            });
        });
        self.search_abort = Some(join.abort_handle());
    }

    pub(super) fn spawn_repo_details_request(&mut self, repo_id: String) {
        self.pages_ui.details_loading = true;
        self.pages_ui.repo_files.clear();
        self.pages_ui.repo_readme.clear();
        let tel = self.telemetry.lock().clone();
        let vram = if tel.vram_total_mb > 0.0 {
            tel.vram_total_mb
        } else {
            4096.0
        };
        let ram = if tel.ram_total_gb > 0.0 {
            tel.ram_total_gb
        } else {
            7.36
        };
        let tx = self.async_tx.clone();
        self.rt.spawn(async move {
            let res = fetch_repo_details(&repo_id, vram, ram).await;
            let _ = tx.send(AsyncMsg::RepoDetailsDone(repo_id, res));
        });
    }

    pub(super) fn spawn_home_discovery_request(&mut self) {
        if let Some(prev) = self.home_abort.take() {
            prev.abort();
        }
        self.pages_ui.home_loading = true;
        self.pages_ui.home_error = None;
        let tx = self.async_tx.clone();
        let join = self.rt.spawn(async move {
            let res = fetch_home_discovery().await;
            let _ = tx.send(AsyncMsg::HomeDiscoveryDone(res));
        });
        self.home_abort = Some(join.abort_handle());
    }

    pub(super) fn active_chat_index(&self) -> usize {
        self.chats
            .iter()
            .position(|c| c.id == self.prefs.active_chat_id)
            .unwrap_or(0)
    }

    pub(super) fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), std::time::Instant::now()));
    }

    pub(super) fn rescan_models(&mut self) {
        let tel = self.telemetry.lock().clone();
        self.local_models = Arc::from(scan_local_models(
            &self.prefs.models_dir,
            if tel.vram_total_mb > 0.0 { tel.vram_total_mb } else { 4096.0 },
            if tel.ram_total_gb > 0.0 { tel.ram_total_gb } else { 7.36 },
            &self.prefs.default_presets_by_model,
        ));
        self.sync_local_models_to_history();
    }

    pub(super) fn sync_local_models_to_history(&mut self) {
        let mut changed = false;
        for m in self.local_models.iter() {
            if m.is_mmproj {
                continue;
            }
            if let Some(existing) = self.historical_models.iter_mut().find(|h| h.path == m.path) {
                if existing.size_bytes == 0 && m.size_bytes > 0 {
                    existing.size_bytes = m.size_bytes;
                    existing.display_name = m.display_name.clone();
                    existing.arch = m.arch.clone();
                    existing.quant = m.quant.clone();
                    changed = true;
                }
            } else {
                self.historical_models.push(HistoricalModelEntry {
                    path: m.path.clone(),
                    display_name: m.display_name.clone(),
                    file_name: m.file_name.clone(),
                    arch: m.arch.clone(),
                    quant: m.quant.clone(),
                    size_bytes: m.size_bytes,
                    last_used_at: m.modified_secs.saturating_mul(1000).max(1),
                });
                changed = true;
            }
        }
        if changed {
            save_historical_models(&self.historical_models);
        }
    }

    pub(super) fn missing_historical_models(&self) -> Vec<HistoricalModelEntry> {
        let mut missing: Vec<HistoricalModelEntry> = self
            .historical_models
            .iter()
            .filter(|h| {
                !self.local_models.iter().any(|m| m.path == h.path)
                    && !std::path::Path::new(&h.path).exists()
            })
            .cloned()
            .collect();
        missing.sort_by(|a, b| b.last_used_at.cmp(&a.last_used_at));
        missing
    }

    pub(super) fn load_model(&mut self, model: LocalModelInfo) {
        let now_ms = chrono::Utc::now().timestamp_millis();
        if let Some(h) = self.historical_models.iter_mut().find(|h| h.path == model.path) {
            h.last_used_at = now_ms;
            h.display_name = model.display_name.clone();
            h.quant = model.quant.clone();
            h.size_bytes = model.size_bytes;
        } else {
            self.historical_models.insert(
                0,
                HistoricalModelEntry {
                    path: model.path.clone(),
                    display_name: model.display_name.clone(),
                    file_name: model.file_name.clone(),
                    arch: model.arch.clone(),
                    quant: model.quant.clone(),
                    size_bytes: model.size_bytes,
                    last_used_at: now_ms,
                },
            );
        }
        save_historical_models(&self.historical_models);
        self.stats.observe_model_load(&model.display_name);
        self.stats_dirty = true;
        let idx = self.active_chat_index();
        // Apply per-model default preset configured in My Models (if present)
        if let Some(def_preset_name) = self.prefs.default_presets_by_model.get(&model.path)
            && let Some(preset) = self
                .presets
                .iter()
                .find(|p| p.name.eq_ignore_ascii_case(def_preset_name))
                .cloned()
        {
            self.chats[idx].preset_name = preset.name;
            self.chats[idx].load_params = preset.load_params;
            self.chats[idx].inference_params = preset.inference_params;
        }
        if model.gguf.block_count > 0 {
            self.chats[idx].load_params.max_model_layers = model.gguf.block_count;
            if self.chats[idx].load_params.n_gpu_layers > model.gguf.block_count as i32 {
                self.chats[idx].load_params.n_gpu_layers = model.gguf.block_count as i32;
            }
        }
        if self.chats[idx].load_params.mmproj_path.is_empty() && !model.mmproj_candidates.is_empty() {
            self.chats[idx].load_params.mmproj_path = model.mmproj_candidates[0].clone();
        }
        self.chats[idx].last_model_path = model.path.clone();
        let universal_think = self.is_model_thinking_enabled(&model.path, &model.display_name);
        self.chats[idx].inference_params.thinking_enabled = universal_think;
        save_chat(&self.chats[idx]);

        let mut load = self.chats[idx].load_params.clone();
        let detected_vram_mb = self.telemetry.lock().vram_total_mb;
        crate::server::enforce_low_vram_load_params(&mut load, detected_vram_mb);
        if load.kv_cache_mode == KvCacheMode::HorizonKv {
            let eff_sys = effective_system_prompt(&self.chats[idx]);
            load.hkv_sink = crate::server::effective_hkv_sink(&load, &eff_sys);
        }
        let inf = self.chats[idx].inference_params.clone();
        launch_server(
            Arc::clone(&self.server),
            &self.rt,
            model,
            load,
            inf,
            self.prefs.server_host.clone(),
            self.prefs.server_port,
            self.prefs.server_cors,
        );
    }

    pub(super) fn is_model_thinking_enabled(&self, path: &str, name: &str) -> bool {
        let key = path.trim().to_ascii_lowercase();
        if !key.is_empty()
            && let Some(&v) = self.prefs.model_thinking_enabled.get(&key)
        {
            return v;
        }
        crate::summarizer::model_likely_thinks(if name.trim().is_empty() { path } else { name })
    }

    pub(super) fn set_model_thinking_enabled(&mut self, path: &str, enabled: bool) {
        let key = path.trim().to_ascii_lowercase();
        if !key.is_empty() {
            self.prefs.model_thinking_enabled.insert(key, enabled);
            save_preferences(&self.prefs);
        }
        let idx = self.active_chat_index();
        self.chats[idx].inference_params.thinking_enabled = enabled;
        save_chat(&self.chats[idx]);
    }

    /// Updates the active chat's standalone `.gguf` LoRA layer (`--lora-scaled`) and reloads
    /// the currently loaded base model immediately (SD1.5-style hot layer mounting).
    pub(super) fn reload_active_model_with_lora(&mut self, lora_path: Option<String>, scale: f32) {
        let idx = self.active_chat_index();
        self.chats[idx].load_params.active_lora_path = lora_path.clone().unwrap_or_default();
        self.chats[idx].load_params.active_lora_scale = scale.clamp(0.0, 2.0);
        save_chat(&self.chats[idx]);

        let target_path = {
            let loaded = self.server.lock().loaded_model_path.clone();
            if !loaded.is_empty() {
                loaded
            } else {
                self.chats[idx].last_model_path.clone()
            }
        };
        if let Some(model) = self.local_models.iter().find(|m| m.path == target_path).cloned() {
            let msg = match lora_path {
                Some(ref lp) => {
                    let name = std::path::Path::new(lp)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("LoRA");
                    format!("Reloading {} with LoRA '{name}' ({scale:.2}x)...", model.display_name)
                }
                None => format!("Unloading LoRA and reloading {}...", model.display_name),
            };
            self.load_model(model);
            self.set_toast(&msg);
        } else {
            self.set_toast("Saved LoRA layer. Load a base model in Local Server to apply.");
        }
    }

    pub(super) fn open_summary_modal_for(
        &mut self,
        chat_id: &str,
        purpose: SummaryModalPurpose,
    ) {
        self.summary_ui.open = true;
        self.summary_ui.purpose = purpose;
        self.summary_ui.confirm_regenerate = false;

        if self.summary_ui.is_running && self.summary_ui.source_chat_id == chat_id {
            return;
        }

        let Some(chat) = self.chats.iter().find(|c| c.id == chat_id).cloned() else {
            return;
        };

        if let Some(sid) = chat
            .latest_summary_id
            .as_deref()
            .and_then(|id| self.summaries.get(id))
            .cloned()
        {
            self.summary_ui.load_from_record(chat_id, &sid);
            return;
        }

        // Fallback lookup for any prior summary targeting this chat
        if let Some(latest_rec) = self
            .summaries
            .values()
            .filter(|r| r.source_chat_id == chat_id)
            .max_by_key(|r| r.updated_at)
            .cloned()
        {
            self.summary_ui.load_from_record(chat_id, &latest_rec);
            return;
        }

        if self.summary_ui.source_chat_id != chat_id {
            self.summary_ui.clear_for_new_chat(chat_id);
        }

        let srv_ready = self.server.lock().status == ServerStatus::Ready;
        if srv_ready && !chat.messages.is_empty() && self.active_summary_chat_id.is_none() {
            let mode = self.summary_ui.mode;
            let target = self
                .summary_ui
                .use_custom_target_tokens
                .then_some(self.summary_ui.target_tokens_input);
            self.start_summarization_for(chat_id, mode, target, Vec::new(), None);
        }
    }

    pub(super) fn start_summarization_for(
        &mut self,
        chat_id: &str,
        mode: SummaryMode,
        target_tokens: Option<usize>,
        reuse_partial: Vec<SummaryChunkRecord>,
        existing_summary_id: Option<String>,
    ) {
        if let Some(active_id) = &self.active_summary_chat_id {
            if active_id == chat_id {
                self.set_toast("Summarization is already running for this conversation");
            } else {
                self.set_toast("Wait for or cancel the active background summarization first");
            }
            return;
        }

        let Some(chat) = self.chats.iter().find(|c| c.id == chat_id).cloned() else {
            return;
        };
        if chat.messages.is_empty() {
            self.summary_ui.error_message =
                Some("This conversation has no messages to summarize.".to_string());
            return;
        }

        self.next_summary_job_id = self.next_summary_job_id.wrapping_add(1);
        let job_id = self.next_summary_job_id;
        let prev_ver = self
            .summaries
            .values()
            .filter(|r| r.source_chat_id == chat_id)
            .map(|r| r.version)
            .max()
            .unwrap_or(0);

        self.summary_ui.source_chat_id = chat_id.to_string();
        self.summary_ui.is_running = true;
        self.summary_ui.active_job_id = job_id;
        self.summary_ui.progress_fraction = 0.02;
        self.summary_ui.progress_label = "Preparing full conversation transcript...".to_string();
        self.summary_ui.error_message = None;
        self.summary_ui.warning_message = None;
        self.summary_ui.confirm_regenerate = false;
        self.active_summary_chat_id = Some(chat_id.to_string());

        let abort = spawn_summarization_job(
            &self.rt,
            job_id,
            self.prefs.server_host.clone(),
            self.prefs.server_port,
            chat,
            existing_summary_id,
            prev_ver,
            reuse_partial,
            mode,
            target_tokens,
            Arc::clone(&self.active_chat_gen_flag),
            self.sum_tx.clone(),
        );
        self.summary_abort = Some(abort);
    }

    pub(super) fn handle_summary_modal_action(&mut self, action: SummaryModalAction) {
        match action {
            SummaryModalAction::None => {}
            SummaryModalAction::Close => {
                self.summary_ui.open = false;
            }
            SummaryModalAction::StartGenerate {
                chat_id,
                mode,
                target_tokens,
                reuse_partial,
                existing_summary_id,
            } => {
                self.start_summarization_for(
                    &chat_id,
                    mode,
                    target_tokens,
                    reuse_partial,
                    existing_summary_id,
                );
            }
            SummaryModalAction::CancelJob => {
                if let Some(ab) = self.summary_abort.take() {
                    ab.abort();
                }
                self.summary_ui.is_running = false;
                self.summary_ui.progress_label = "Cancelled".to_string();
                self.summary_ui.error_message = Some(
                    "Summarization cancelled. Any completed chunk notes remain cached for Retry."
                        .to_string(),
                );
                self.active_summary_chat_id = None;
            }
            SummaryModalAction::SaveDraft {
                chat_id,
                summary_id,
                content,
                mode,
                target_tokens,
            } => {
                if let Some(chat) = self.chats.iter_mut().find(|c| c.id == chat_id) {
                    let rec = upsert_saved_summary(
                        chat,
                        &mut self.summaries,
                        summary_id.as_deref(),
                        content,
                        mode,
                        target_tokens,
                        self.summary_ui.original_tokens,
                        &self.summary_ui.tokenizer_source,
                        self.summary_ui.intermediate_chunks.clone(),
                        self.summary_ui.synthesis_passes,
                    );
                    save_summary_record(&rec);
                    save_chat(chat);
                    self.summary_ui.load_from_record(&chat_id, &rec);
                    self.set_toast(format!("Saved summary v{} with chat", rec.version));
                }
            }
            SummaryModalAction::ContinueInNewChat {
                source_chat_id,
                summary_id,
                content,
                mode,
                target_tokens,
            } => {
                let existing_cont_count = self
                    .chats
                    .iter()
                    .filter(|c| c.continuation_of.as_deref() == Some(source_chat_id.as_str()))
                    .count();
                let mut saved_rec_opt = None;
                if let Some(src_chat) = self.chats.iter_mut().find(|c| c.id == source_chat_id) {
                    let rec = upsert_saved_summary(
                        src_chat,
                        &mut self.summaries,
                        summary_id.as_deref(),
                        content.clone(),
                        mode,
                        target_tokens,
                        self.summary_ui.original_tokens,
                        &self.summary_ui.tokenizer_source,
                        self.summary_ui.intermediate_chunks.clone(),
                        self.summary_ui.synthesis_passes,
                    );
                    saved_rec_opt = Some(rec);
                }

                if let Some(src_pos) = self.chats.iter().position(|c| c.id == source_chat_id) {
                    let mut sum_rec_mut = saved_rec_opt
                        .as_ref()
                        .and_then(|r| self.summaries.get_mut(&r.summary_id));
                    let new_chat = build_continuation_chat_and_folder(
                        &mut self.chats[src_pos],
                        &mut self.story_folders,
                        existing_cont_count,
                        sum_rec_mut.as_deref_mut(),
                        &content,
                    );
                    if let Some(rec) = self
                        .summaries
                        .get(saved_rec_opt.as_ref().map(|r| r.summary_id.as_str()).unwrap_or(""))
                    {
                        save_summary_record(rec);
                    }
                    save_chat(&self.chats[src_pos]);
                    save_chat(&new_chat);
                    save_story_folders(&self.story_folders);

                    let new_id = new_chat.id.clone();
                    let new_title = new_chat.title.clone();
                    self.chats.insert(0, new_chat);
                    self.prefs.active_chat_id = new_id;
                    save_preferences(&self.prefs);
                    self.summary_ui.open = false;
                    self.show_inline_continuation_ctx = false;
                    self.set_toast(format!("Created continuation chat '{new_title}'"));
                }
            }
            SummaryModalAction::OpenChat(target_id) => {
                if self.chats.iter().any(|c| c.id == target_id) {
                    self.prefs.active_chat_id = target_id;
                    save_preferences(&self.prefs);
                    self.summary_ui.open = false;
                }
            }
        }
    }

    pub(super) fn build_story_strip_context(&self, chat: &ChatSession) -> StoryStripContext {
        let saved_rec = chat
            .latest_summary_id
            .as_deref()
            .and_then(|id| self.summaries.get(id));
        let (parent_id, parent_is_continuation) = if let Some(pid) = &chat.continuation_of {
            (Some(pid.clone()), true)
        } else if let Some(bid) = &chat.branched_from {
            (Some(bid.clone()), false)
        } else {
            (None, false)
        };
        let parent_title = parent_id.as_deref().and_then(|pid| {
            self.chats
                .iter()
                .find(|c| c.id == pid)
                .map(|c| c.title.clone())
        });
        let folder_name = chat.story_folder_id.as_deref().and_then(|fid| {
            self.story_folders
                .iter()
                .find(|f| f.id == fid)
                .map(|f| f.name.clone())
        });
        let eff_sys = effective_system_prompt(chat);
        let eff_tok = estimate_tokens_accurate(&eff_sys);

        let is_this = self.summary_ui.is_running && self.summary_ui.source_chat_id == chat.id;
        let is_other = self.summary_ui.is_running && self.summary_ui.source_chat_id != chat.id;

        StoryStripContext {
            has_saved_summary: saved_rec.is_some(),
            saved_summary_tokens: saved_rec.map(|r| r.summary_token_count).unwrap_or(0),
            parent_id,
            parent_title,
            parent_is_continuation,
            folder_name,
            is_summarizing_this: is_this,
            is_summarizing_other: is_other,
            progress_fraction: if is_this {
                self.summary_ui.progress_fraction
            } else {
                0.0
            },
            progress_label: if is_this {
                self.summary_ui.progress_label.clone()
            } else {
                String::new()
            },
            effective_sys_tokens: eff_tok,
        }
    }

    pub(super) fn cancel_active_stream(&mut self) -> Option<(String, u64)> {
        self.active_stream_id = None;
        if let Some(cancel) = self.active_stream_cancel.take() {
            cancel.cancel();
        }
        if let Some(ab) = self.active_abort.take() {
            ab.abort();
        }
        while self.stream_rx.try_recv().is_ok() {}
        self.active_stream_target.take()
    }

    pub(super) fn prepare_new_stream(
        &mut self,
        chat_id: String,
        msg_id: u64,
    ) -> (u64, StreamCancelHandle) {
        self.cancel_active_stream();
        let stream_id = self.next_stream_id;
        self.next_stream_id = self.next_stream_id.wrapping_add(1).max(1);
        let cancel = StreamCancelHandle::new();
        self.active_stream_id = Some(stream_id);
        self.active_stream_cancel = Some(cancel.clone());
        self.active_stream_target = Some((chat_id, msg_id));
        (stream_id, cancel)
    }

    pub(super) fn process_async_events(&mut self, ctx: &egui::Context) {
        let mut any = false;
        while let Ok(ev) = self.stream_rx.try_recv() {
            any = true;
            match ev {
                StreamEvent::Delta {
                    stream_id,
                    chat_id,
                    msg_id,
                    content,
                    reasoning,
                } => {
                    if self.active_stream_id != Some(stream_id) {
                        continue;
                    }
                    if let Some(chat) = self.chats.iter_mut().find(|c| c.id == chat_id)
                        && let Some(msg) = chat.messages.iter_mut().find(|m| m.id == msg_id)
                        && let Some(ver) = msg.current_mut()
                    {
                        ver.content.push_str(&content);
                        if !reasoning.is_empty() {
                            let r = ver.reasoning.get_or_insert_with(String::new);
                            r.push_str(&reasoning);
                        }
                    }
                }
                StreamEvent::Done {
                    stream_id,
                    chat_id,
                    msg_id,
                    tokens_per_sec,
                    ttft_secs,
                    gen_secs,
                    stop_reason,
                } => {
                    if self.active_stream_id != Some(stream_id) {
                        continue;
                    }
                    self.active_abort = None;
                    self.active_stream_id = None;
                    self.active_stream_cancel = None;
                    self.active_stream_target = None;
                    self.server.lock().last_tok_per_sec = tokens_per_sec;
                    if let Some(chat) = self.chats.iter_mut().find(|c| c.id == chat_id) {
                        let is_cont = chat.continuation_of.is_some();
                        let ctitle = chat.title.clone();
                        let mut saved_content = None;
                        if let Some(msg) = chat.messages.iter_mut().find(|m| m.id == msg_id)
                            && let Some(ver) = msg.current_mut()
                        {
                            ver.tokens_per_sec = tokens_per_sec;
                            ver.ttft_secs = ttft_secs;
                            ver.gen_secs = Some(gen_secs);
                            ver.stop_reason = stop_reason;
                            saved_content = Some(ver.content.clone());
                        }
                        if chat.inference_params.thinking_one_shot
                            && chat.inference_params.reasoning_budget > 256
                        {
                            chat.inference_params.reasoning_budget = 256;
                            chat.inference_params.thinking_one_shot = false;
                        }
                        save_chat(chat);
                        let should_auto_title = (chat.auto_title
                            || looks_like_raw_snippet(&chat.title, &chat.messages))
                            && chat.continuation_of.is_none()
                            && chat.messages.len() >= 2;
                        let cid_for_title = chat.id.clone();
                        if let Some(content) = saved_content {
                            self.stats
                                .observe_message(&content, Role::Assistant, &ctitle, is_cont);
                            self.stats.observe_generation_speed(tokens_per_sec);
                            self.stats_dirty = true;
                        }
                        if should_auto_title {
                            self.maybe_spawn_auto_title(cid_for_title);
                        }
                    }
                }
                StreamEvent::Error {
                    stream_id,
                    chat_id,
                    msg_id,
                    message,
                } => {
                    if self.active_stream_id != Some(stream_id) {
                        continue;
                    }
                    self.active_abort = None;
                    self.active_stream_id = None;
                    self.active_stream_cancel = None;
                    self.active_stream_target = None;
                    if let Some(chat) = self.chats.iter_mut().find(|c| c.id == chat_id)
                        && let Some(msg) = chat.messages.iter_mut().find(|m| m.id == msg_id)
                        && let Some(ver) = msg.current_mut()
                        && ver.content.is_empty()
                    {
                        ver.content = format!("[Error: {message}]");
                    }
                    self.set_toast(message);
                }
            }
        }

        while let Ok(msg) = self.async_rx.try_recv() {
            any = true;
            match msg {
                AsyncMsg::SearchDone {
                    request_id,
                    query,
                    sort,
                    res,
                } => {
                    if request_id != self.search_request_id {
                        continue;
                    }
                    self.pages_ui.search_loading = false;
                    self.search_abort = None;
                    let auto_select = std::mem::take(&mut self.pending_search_autoselect);
                    match res {
                        Ok(repos) => {
                            let existing_sel = self.pages_ui.selected_repo.clone();
                            let keep_sel = existing_sel
                                .as_ref()
                                .filter(|id| repos.iter().any(|r| &r.id == *id))
                                .cloned();
                            let first_id = repos.first().map(|r| r.id.clone());
                            save_search_cache(&SearchCacheData {
                                query,
                                sort,
                                fetched_at: chrono::Utc::now().to_rfc3339(),
                                repos: repos.clone(),
                            });
                            self.pages_ui.repos = repos;
                            self.pages_ui.search_error = None;
                            if keep_sel.is_some() {
                                self.pages_ui.selected_repo = keep_sel;
                            } else if auto_select
                                && let Some(repo_id) = first_id
                            {
                                self.handle_page_action(PageAction::SelectRepo(repo_id));
                            }
                        }
                        Err(e) => {
                            self.pages_ui.search_error = Some(e);
                        }
                    }
                }
                AsyncMsg::HomeDiscoveryDone(res) => {
                    self.pages_ui.home_loading = false;
                    self.home_abort = None;
                    match res {
                        Ok(data) => {
                            save_home_discovery_cache(&data);
                            self.pages_ui.home_discovery = data;
                            self.pages_ui.home_error = None;
                        }
                        Err(e) => {
                            self.pages_ui.home_error = Some(e);
                        }
                    }
                }
                AsyncMsg::RepoDetailsDone(repo_id, res) => {
                    if self.pages_ui.selected_repo.as_deref() == Some(repo_id.as_str()) {
                        self.pages_ui.details_loading = false;
                        match res {
                            Ok((readme, files)) => {
                                self.pages_ui.repo_readme = readme;
                                self.pages_ui.repo_files = files;
                            }
                            Err(e) => {
                                self.pages_ui.repo_readme = format!("Failed to fetch files: {e}");
                            }
                        }
                    }
                }
                AsyncMsg::MultiModelProgress {
                    slot,
                    text,
                    tps,
                    finished,
                } => {
                    if slot == 0 {
                        self.pages_ui.multi_resp_a = text;
                        if tps.is_some() {
                            self.pages_ui.multi_tps_a = tps;
                        }
                    } else {
                        self.pages_ui.multi_resp_b = text;
                        if tps.is_some() {
                            self.pages_ui.multi_tps_b = tps;
                        }
                        if finished {
                            self.pages_ui.multi_running = false;
                        }
                    }
                }
                AsyncMsg::ChatTitleGenerated { chat_id, title } => {
                    self.auto_title_in_flight.remove(&chat_id);
                    if let Some(clean) = sanitize_generated_title(&title)
                        && let Some(chat) = self.chats.iter_mut().find(|c| c.id == chat_id)
                        && (chat.auto_title || looks_like_raw_snippet(&chat.title, &chat.messages))
                    {
                        chat.title = clean;
                        chat.auto_title = false;
                        save_chat(chat);
                    }
                }
                AsyncMsg::Toast(msg) => {
                    self.set_toast(msg);
                }
                AsyncMsg::TokenizeInputDone { text, tokens } => {
                    self.chat_ui.input_tokenize_in_flight = false;
                    if self.chat_ui.input_text == text {
                        self.chat_ui.last_tokenized_input = text;
                        self.chat_ui.accurate_input_tokens = tokens;
                    }
                }
                AsyncMsg::KvStatsDone { used, total } => {
                    if used.is_some() {
                        self.chat_ui.kv_cache_used_tokens = used;
                    }
                    if total.is_some() {
                        self.chat_ui.kv_cache_total_tokens = total;
                    }
                }
                AsyncMsg::OverlordDone { reply } => {
                    self.overlord_loading = false;
                    self.overlord_abort = None;
                    match reply {
                        Ok(txt) => {
                            let clean = txt.trim().to_string();
                            self.overlord_history.push((
                                false,
                                if clean.is_empty() {
                                    "(No response returned.)".to_string()
                                } else {
                                    clean
                                },
                            ));
                        }
                        Err(err) => {
                            self.overlord_history
                                .push((false, format!("[Overlord Error: {err}]")));
                        }
                    }
                }
            }
        }

        while let Ok(umsg) = self.upd_rx.try_recv() {
            any = true;
            match umsg {
                UpdateProgressMsg::Status { target, msg } => {
                    if let Some(b) = self
                        .settings_ui
                        .backends
                        .iter_mut()
                        .find(|b| b.target == target)
                    {
                        b.update_status = msg;
                    }
                }
                UpdateProgressMsg::Finished {
                    target,
                    ok,
                    msg,
                    new_version,
                } => {
                    self.refresh_detected_backends();
                    if let Some(b) = self
                        .settings_ui
                        .backends
                        .iter_mut()
                        .find(|b| b.target == target)
                    {
                        b.update_busy = false;
                        b.update_status = msg.clone();
                        if let Some(nv) = new_version {
                            b.installed_version = nv;
                        }
                        if ok {
                            b.update_available = Some(false);
                        }
                    }
                    self.set_toast(msg);
                }
                UpdateProgressMsg::ChecksReady {
                    llama_release,
                    ollama_release,
                } => {
                    self.settings_ui.checking_updates = false;
                    let mut notes = Vec::new();
                    match llama_release {
                        Ok(rel) => {
                            notes.push(format!("llama.cpp latest: {}", rel.tag));
                            let latest_build = parse_llama_build_number(&rel.tag);
                            for b in &mut self.settings_ui.backends {
                                if matches!(
                                    b.target,
                                    BackendTarget::LlamaCppCuda
                                        | BackendTarget::LlamaCppVulkan
                                        | BackendTarget::LlamaCppCpu
                                ) {
                                    b.latest_version = Some(rel.tag.clone());
                                    b.release = Some(rel.clone());
                                    let inst_build =
                                        parse_llama_build_number(&b.installed_version);
                                    b.update_available = match (inst_build, latest_build) {
                                        (Some(inst), Some(lat)) => Some(lat > inst),
                                        _ if b.installed => Some(true),
                                        _ => Some(false),
                                    };
                                    if b.installed {
                                        b.update_status = match b.update_available {
                                            Some(true) => format!("Update available ({})", rel.tag),
                                            Some(false) => "Up to date".to_string(),
                                            None => "Checked".to_string(),
                                        };
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            notes.push(format!("llama.cpp check failed: {e}"));
                        }
                    }
                    match ollama_release {
                        Ok(rel) => {
                            notes.push(format!("Ollama latest: {}", rel.tag));
                            if let Some(b) = self
                                .settings_ui
                                .backends
                                .iter_mut()
                                .find(|b| b.target == BackendTarget::Ollama)
                            {
                                b.latest_version = Some(rel.tag.clone());
                                b.release = Some(rel.clone());
                                let norm_latest = rel.tag.trim_start_matches('v').to_ascii_lowercase();
                                let norm_inst = b.installed_version.to_ascii_lowercase();
                                b.update_available = if b.installed {
                                    Some(!norm_inst.contains(&norm_latest))
                                } else {
                                    Some(false)
                                };
                                if b.installed {
                                    b.update_status = match b.update_available {
                                        Some(true) => format!("Update available ({}) — requires confirmation", rel.tag),
                                        Some(false) => "Up to date".to_string(),
                                        None => "Checked".to_string(),
                                    };
                                }
                            }
                        }
                        Err(e) => {
                            notes.push(format!("Ollama check failed: {e}"));
                        }
                    }
                    self.settings_ui.last_check_summary = Some(notes.join("   •   "));
                }
            }
        }

        while let Ok(ev) = self.sum_rx.try_recv() {
            any = true;
            match ev {
                SummaryProgressMsg::Started {
                    job_id,
                    chat_id,
                    summary_id,
                    original_token_count,
                    total_chunks,
                    tokenizer_source,
                } => {
                    if self.summary_ui.active_job_id == job_id {
                        self.summary_ui.summary_id = Some(summary_id.clone());
                        self.summary_ui.original_tokens = original_token_count;
                        self.summary_ui.tokenizer_source = tokenizer_source.label().to_string();
                        self.summary_ui.intermediate_chunks.clear();
                        self.summary_ui.progress_label = format!(
                            "Segmented into {} chronological chunk(s) (~{} tokens)",
                            total_chunks, original_token_count
                        );
                    }
                    self.active_summary_chat_id = Some(chat_id);
                }
                SummaryProgressMsg::Stage {
                    job_id,
                    fraction,
                    label,
                } => {
                    if self.summary_ui.active_job_id == job_id {
                        self.summary_ui.progress_fraction = fraction;
                        self.summary_ui.progress_label = label;
                    }
                }
                SummaryProgressMsg::LiveText { job_id, content } => {
                    if self.summary_ui.active_job_id == job_id {
                        self.summary_ui.summary_tokens =
                            crate::summarizer::estimate_tokens_accurate(&content);
                        self.summary_ui.draft_content = content;
                    }
                }
                SummaryProgressMsg::ChunkCompleted {
                    job_id,
                    summary_id,
                    chunk,
                } => {
                    if self.summary_ui.active_job_id == job_id {
                        if let Some(pos) = self
                            .summary_ui
                            .intermediate_chunks
                            .iter()
                            .position(|c| c.chunk_index == chunk.chunk_index)
                        {
                            self.summary_ui.intermediate_chunks[pos] = chunk.clone();
                        } else {
                            self.summary_ui.intermediate_chunks.push(chunk.clone());
                            self.summary_ui
                                .intermediate_chunks
                                .sort_by_key(|c| c.chunk_index);
                        }
                        if let Some(rec) = self.summaries.get_mut(&summary_id) {
                            rec.intermediate_chunk_summaries =
                                self.summary_ui.intermediate_chunks.clone();
                            rec.updated_at = chrono::Utc::now().timestamp_millis();
                            save_summary_record(rec);
                        }
                    }
                }
                SummaryProgressMsg::Completed { job_id, mut record } => {
                    self.summary_abort = None;
                    self.active_summary_chat_id = None;
                    if let Some(prev) = self.summaries.get(&record.summary_id) {
                        for did in &prev.destination_chat_ids {
                            if !record.destination_chat_ids.contains(did) {
                                record.destination_chat_ids.push(did.clone());
                            }
                        }
                    }
                    save_summary_record(&record);
                    if let Some(chat) = self
                        .chats
                        .iter_mut()
                        .find(|c| c.id == record.source_chat_id)
                    {
                        chat.latest_summary_id = Some(record.summary_id.clone());
                        save_chat(chat);
                    }
                    self.summaries
                        .insert(record.summary_id.clone(), record.clone());
                    if self.summary_ui.active_job_id == job_id
                        || self.summary_ui.source_chat_id == record.source_chat_id
                    {
                        self.summary_ui.is_running = false;
                        self.summary_ui.progress_fraction = 1.0;
                        self.summary_ui.load_from_record(&record.source_chat_id, &record);
                    }
                    self.set_toast(format!(
                        "Summary v{} ready ({} -> {} tokens)",
                        record.version, record.original_token_count, record.summary_token_count
                    ));
                    self.stats.observe_summary_created();
                    self.stats_dirty = true;
                }
                SummaryProgressMsg::Failed {
                    job_id,
                    summary_id,
                    error,
                    partial_chunks,
                } => {
                    self.summary_abort = None;
                    let src_chat = self.active_summary_chat_id.take().unwrap_or_default();
                    if self.summary_ui.active_job_id == job_id {
                        self.summary_ui.is_running = false;
                        if !partial_chunks.is_empty() {
                            self.summary_ui.intermediate_chunks = partial_chunks.clone();
                        }
                        self.summary_ui.error_message = Some(error.clone());
                        self.summary_ui.progress_label = "Failed".to_string();
                    }
                    if !partial_chunks.is_empty() && !src_chat.is_empty() {
                        let partial_rec = ConversationSummaryRecord {
                            summary_id: summary_id.clone(),
                            source_chat_id: src_chat,
                            content: self.summary_ui.draft_content.clone(),
                            version: self.summary_ui.version.max(1),
                            mode: self.summary_ui.mode,
                            target_summary_tokens: self
                                .summary_ui
                                .use_custom_target_tokens
                                .then_some(self.summary_ui.target_tokens_input),
                            original_token_count: self.summary_ui.original_tokens,
                            summary_token_count: self.summary_ui.summary_tokens,
                            tokenizer_source: self.summary_ui.tokenizer_source.clone(),
                            created_at: chrono::Utc::now().timestamp_millis(),
                            updated_at: chrono::Utc::now().timestamp_millis(),
                            destination_chat_ids: self.summary_ui.destination_chat_ids.clone(),
                            intermediate_chunk_summaries: partial_chunks,
                            synthesis_passes: self.summary_ui.synthesis_passes,
                            completed: false,
                            last_error: Some(error),
                        };
                        save_summary_record(&partial_rec);
                        self.summaries.insert(summary_id, partial_rec);
                    }
                }
            }
        }

        let is_starting = self.server.lock().status == ServerStatus::Starting;
        let upd_busy = self.settings_ui.checking_updates
            || self.settings_ui.backends.iter().any(|b| b.update_busy);
        if any || self.active_abort.is_some() || self.pages_ui.multi_running || is_starting || upd_busy {
            ctx.request_repaint_after(std::time::Duration::from_millis(40));
        } else {
            // Gentle 2.5s telemetry refresh when idle instead of spinning 2.5x/sec forever!
            ctx.request_repaint_after(std::time::Duration::from_millis(2500));
        }
    }

    pub(super) fn handle_chat_action(&mut self, ctx: &egui::Context, action: ChatAction) {
        match action {
            ChatAction::None => {}
            ChatAction::SaveChatsDirty => {
                let idx = self.active_chat_index();
                save_chat(&self.chats[idx]);
            }
            ChatAction::NewChat => {
                let mut c = ChatSession::default();
                let cur_idx = self.active_chat_index();
                c.load_params = self.chats[cur_idx].load_params.clone();
                c.inference_params = self.chats[cur_idx].inference_params.clone();
                c.preset_name = self.chats[cur_idx].preset_name.clone();
                save_chat(&c);
                self.prefs.active_chat_id = c.id.clone();
                save_preferences(&self.prefs);
                self.chats.insert(0, c);
            }
            ChatAction::SelectChat(id) => {
                // Clear per-chat transient edit/rewrite/highlight state so edits NEVER bleed into Chat B!
                self.chat_ui.editing_msg = None;
                self.chat_ui.rewrite_target_msg_id = None;
                self.chat_ui.rewrite_instruction.clear();
                self.chat_ui.highlight_msg_id = None;
                self.chat_ui.scroll_to_msg_id = None;
                self.show_inline_continuation_ctx = false;

                let first_visit = self.chat_ui.visited_chat_scroll_ids.insert(id.clone());
                self.prefs.active_chat_id = id;
                save_preferences(&self.prefs);
                // First time opening this chat in the session starts cleanly at the bottom;
                // returning to a previously scrolled chat preserves its own independent scroll offset.
                if first_visit {
                    self.chat_ui.scroll_to_bottom = true;
                }
                let active_path = self.server.lock().loaded_model_path.clone();
                let active_name = self.server.lock().loaded_model_name.clone();
                let think = if !active_path.is_empty() {
                    self.is_model_thinking_enabled(&active_path, &active_name)
                } else {
                    let idx = self.active_chat_index();
                    let p = self.chats[idx].last_model_path.clone();
                    self.is_model_thinking_enabled(&p, &p)
                };
                let idx = self.active_chat_index();
                self.chats[idx].inference_params.thinking_enabled = think;
            }
            ChatAction::DuplicateChat(id) => {
                if let Some(orig) = self.chats.iter().find(|c| c.id == id).cloned() {
                    let mut copy = orig.clone();
                    copy.id = next_unique_id("chat");
                    copy.created_at = chrono::Utc::now().timestamp_millis();
                    copy.title = format!("Branched from {}", orig.title);
                    copy.branched_from = Some(orig.id.clone());
                    copy.auto_title = false;
                    save_chat(&copy);
                    self.prefs.active_chat_id = copy.id.clone();
                    save_preferences(&self.prefs);
                    self.chats.insert(0, copy);
                }
            }
            ChatAction::DeleteChat(id) => {
                if self
                    .active_stream_target
                    .as_ref()
                    .is_some_and(|(cid, _)| cid == &id)
                {
                    self.cancel_active_stream();
                }
                if self.summary_ui.is_running && self.summary_ui.source_chat_id == id {
                    if let Some(ab) = self.summary_abort.take() {
                        ab.abort();
                    }
                    self.summary_ui.is_running = false;
                }
                self.chat_ui.editing_msg = None;
                self.chat_ui.rewrite_target_msg_id = None;
                delete_chat_file(&id);
                self.summaries.retain(|_, rec| rec.source_chat_id != id);
                self.chats.retain(|c| c.id != id);
                if self.chats.is_empty() {
                    let c = ChatSession::default();
                    save_chat(&c);
                    self.chats.push(c);
                }
                if self.prefs.active_chat_id == id {
                    self.prefs.active_chat_id = self.chats[0].id.clone();
                    save_preferences(&self.prefs);
                }
            }
            ChatAction::BranchFromMessage(msg_id) => {
                let idx = self.active_chat_index();
                let orig = self.chats[idx].clone();
                if let Some(pos) = orig.messages.iter().position(|m| m.id == msg_id) {
                    let mut branched = orig.clone();
                    branched.id = next_unique_id("branch");
                    branched.created_at = chrono::Utc::now().timestamp_millis();
                    branched.title = format!("Branched from {}", orig.title);
                    branched.branched_from = Some(orig.id.clone());
                    branched.auto_title = false;
                    branched.messages.truncate(pos + 1);
                    save_chat(&branched);
                    self.prefs.active_chat_id = branched.id.clone();
                    save_preferences(&self.prefs);
                    self.chats.insert(0, branched);
                    self.set_toast("Created branched conversation");
                }
            }
            ChatAction::SendOrAppend => {
                let text = self.chat_ui.input_text.trim_end().to_string();
                if text.is_empty() && self.chat_ui.pending_attachments.is_empty() {
                    return;
                }
                if self.chat_ui.input_role == Role::User
                    && self.server.lock().status != ServerStatus::Ready
                {
                    self.set_toast("Load a model first before sending a message.");
                    return;
                }
                let atts = std::mem::take(&mut self.chat_ui.pending_attachments);
                let idx = self.active_chat_index();
                if self.chat_ui.input_role == Role::User
                    && let Err(err) = crate::server::validate_structured_output(
                        self.chats[idx].inference_params.structured_output_mode,
                        &self.chats[idx].inference_params.structured_output_spec,
                    )
                {
                    self.set_toast(err);
                    return;
                }
                self.chat_ui.input_text.clear();
                let next_id = self.chats[idx].messages.iter().map(|m| m.id).max().unwrap_or(0) + 1;
                let now = chrono::Utc::now().timestamp_millis();

                if self.chats[idx].messages.is_empty() && !text.is_empty() {
                    self.chats[idx].title = smart_fallback_title(&text);
                    self.chats[idx].auto_title = true;
                }

                self.chats[idx].messages.push(ChatMessage {
                    id: next_id,
                    role: self.chat_ui.input_role,
                    versions: vec![MessageVersion {
                        content: text.clone(),
                        reasoning: None,
                        attachments: atts,
                        tokens_per_sec: None,
                        ttft_secs: None,
                        gen_secs: None,
                        stop_reason: None,
                        created_at: now,
                    }],
                    selected_version: 0,
                });
                let is_cont = self.chats[idx].continuation_of.is_some();
                let ctitle = self.chats[idx].title.clone();
                self.stats
                    .observe_message(&text, self.chat_ui.input_role, &ctitle, is_cont);
                self.stats_dirty = true;

                if self.chat_ui.input_role == Role::Assistant {
                    save_chat(&self.chats[idx]);
                    self.chat_ui.scroll_to_bottom = true;
                    return;
                }

                let asst_id = next_id + 1;
                let snapshot = self.chats[idx].clone();
                self.chats[idx].messages.push(ChatMessage {
                    id: asst_id,
                    role: Role::Assistant,
                    versions: vec![MessageVersion {
                        content: String::new(),
                        reasoning: None,
                        attachments: Vec::new(),
                        tokens_per_sec: None,
                        ttft_secs: None,
                        gen_secs: None,
                        stop_reason: None,
                        created_at: now,
                    }],
                    selected_version: 0,
                });
                save_chat(&self.chats[idx]);
                self.chat_ui.scroll_to_bottom = true;

                let (stream_id, cancel) = self.prepare_new_stream(snapshot.id.clone(), asst_id);
                let abort = stream_chat_completion(
                    &self.rt,
                    self.prefs.server_host.clone(),
                    self.prefs.server_port,
                    snapshot,
                    asst_id,
                    false,
                    stream_id,
                    cancel,
                    self.stream_tx.clone(),
                );
                self.active_abort = Some(abort);
            }
            ChatAction::StopGeneration => {
                let target = self.cancel_active_stream();
                if let Some((cid, mid)) = target {
                    if let Some(chat) = self.chats.iter_mut().find(|c| c.id == cid) {
                        if let Some(msg) = chat.messages.iter_mut().find(|m| m.id == mid)
                            && let Some(ver) = msg.current_mut()
                            && ver.stop_reason.is_none()
                        {
                            ver.stop_reason = Some("cancelled".to_string());
                        }
                        save_chat(chat);
                    }
                } else {
                    let idx = self.active_chat_index();
                    if let Some(last) = self.chats[idx].messages.last_mut()
                        && let Some(ver) = last.current_mut()
                        && ver.stop_reason.is_none()
                    {
                        ver.stop_reason = Some("cancelled".to_string());
                    }
                    save_chat(&self.chats[idx]);
                }
            }
            ChatAction::ContinueLast => {
                if self.server.lock().status != ServerStatus::Ready {
                    self.set_toast("Load a model first before continuing.");
                    return;
                }
                let idx = self.active_chat_index();
                if let Err(err) = crate::server::validate_structured_output(
                    self.chats[idx].inference_params.structured_output_mode,
                    &self.chats[idx].inference_params.structured_output_spec,
                ) {
                    self.set_toast(err);
                    return;
                }
                if let Some(last) = self.chats[idx].messages.last()
                    && last.role == Role::Assistant
                {
                    let msg_id = last.id;
                    let snapshot = self.chats[idx].clone();
                    self.chat_ui.scroll_to_bottom = true;
                    let (stream_id, cancel) = self.prepare_new_stream(snapshot.id.clone(), msg_id);
                    let abort = stream_chat_completion(
                        &self.rt,
                        self.prefs.server_host.clone(),
                        self.prefs.server_port,
                        snapshot,
                        msg_id,
                        true,
                        stream_id,
                        cancel,
                        self.stream_tx.clone(),
                    );
                    self.active_abort = Some(abort);
                }
            }
            ChatAction::RegenerateFrom(msg_id) => {
                if self.server.lock().status != ServerStatus::Ready {
                    self.set_toast("Load a model first before regenerating.");
                    return;
                }
                let idx = self.active_chat_index();
                if let Err(err) = crate::server::validate_structured_output(
                    self.chats[idx].inference_params.structured_output_mode,
                    &self.chats[idx].inference_params.structured_output_spec,
                ) {
                    self.set_toast(err);
                    return;
                }
                if let Some(pos) = self.chats[idx].messages.iter().position(|m| m.id == msg_id) {
                    if self.chats[idx].messages[pos].role == Role::User {
                        self.chats[idx].messages.truncate(pos + 1);
                        let snapshot = self.chats[idx].clone();
                        let asst_id =
                            self.chats[idx].messages.iter().map(|m| m.id).max().unwrap_or(0) + 1;
                        let now = chrono::Utc::now().timestamp_millis();
                        self.chats[idx].messages.push(ChatMessage {
                            id: asst_id,
                            role: Role::Assistant,
                            versions: vec![MessageVersion {
                                content: String::new(),
                                reasoning: None,
                                attachments: Vec::new(),
                                tokens_per_sec: None,
                                ttft_secs: None,
                                gen_secs: None,
                                stop_reason: None,
                                created_at: now,
                            }],
                            selected_version: 0,
                        });
                        save_chat(&self.chats[idx]);
                        self.chat_ui.scroll_to_bottom = true;
                        let (stream_id, cancel) =
                            self.prepare_new_stream(snapshot.id.clone(), asst_id);
                        let abort = crate::server::stream_chat_completion_fresh(
                            &self.rt,
                            self.prefs.server_host.clone(),
                            self.prefs.server_port,
                            snapshot,
                            asst_id,
                            false,
                            stream_id,
                            cancel,
                            self.stream_tx.clone(),
                        );
                        self.active_abort = Some(abort);
                    } else {
                        self.chats[idx].messages.truncate(pos + 1);
                        let snapshot = {
                            let mut c = self.chats[idx].clone();
                            c.messages.truncate(pos);
                            c
                        };
                        let now = chrono::Utc::now().timestamp_millis();
                        self.chats[idx].messages[pos].versions.push(MessageVersion {
                            content: String::new(),
                            reasoning: None,
                            attachments: Vec::new(),
                            tokens_per_sec: None,
                            ttft_secs: None,
                            gen_secs: None,
                            stop_reason: None,
                            created_at: now,
                        });
                        let last_ver = self.chats[idx].messages[pos].versions.len() - 1;
                        self.chats[idx].messages[pos].selected_version = last_ver;
                        save_chat(&self.chats[idx]);
                        self.chat_ui.scroll_to_bottom = true;

                        let (stream_id, cancel) =
                            self.prepare_new_stream(snapshot.id.clone(), msg_id);
                        let abort = crate::server::stream_chat_completion_fresh(
                            &self.rt,
                            self.prefs.server_host.clone(),
                            self.prefs.server_port,
                            snapshot,
                            msg_id,
                            false,
                            stream_id,
                            cancel,
                            self.stream_tx.clone(),
                        );
                        self.active_abort = Some(abort);
                    }
                }
            }
            ChatAction::RegenerateFromLatestUser => {
                if self.server.lock().status != ServerStatus::Ready {
                    self.set_toast("Load a model first before regenerating.");
                    return;
                }
                let idx = self.active_chat_index();
                if let Err(err) = crate::server::validate_structured_output(
                    self.chats[idx].inference_params.structured_output_mode,
                    &self.chats[idx].inference_params.structured_output_spec,
                ) {
                    self.set_toast(err);
                    return;
                }
                if let Some(last_user_pos) = self.chats[idx]
                    .messages
                    .iter()
                    .rposition(|m| m.role == Role::User)
                {
                    let next_pos = last_user_pos + 1;
                    if let Some(existing_asst) = self.chats[idx]
                        .messages
                        .get(next_pos)
                        .filter(|m| m.role == Role::Assistant)
                    {
                        let target_id = existing_asst.id;
                        self.chats[idx].messages.truncate(next_pos + 1);
                        let snapshot = {
                            let mut c = self.chats[idx].clone();
                            c.messages.truncate(next_pos);
                            c
                        };
                        let now = chrono::Utc::now().timestamp_millis();
                        self.chats[idx].messages[next_pos]
                            .versions
                            .push(MessageVersion {
                                content: String::new(),
                                reasoning: None,
                                attachments: Vec::new(),
                                tokens_per_sec: None,
                                ttft_secs: None,
                                gen_secs: None,
                                stop_reason: None,
                                created_at: now,
                            });
                        let last_ver = self.chats[idx].messages[next_pos].versions.len() - 1;
                        self.chats[idx].messages[next_pos].selected_version = last_ver;
                        save_chat(&self.chats[idx]);
                        self.chat_ui.scroll_to_bottom = true;

                        let (stream_id, cancel) =
                            self.prepare_new_stream(snapshot.id.clone(), target_id);
                        let abort = crate::server::stream_chat_completion_fresh(
                            &self.rt,
                            self.prefs.server_host.clone(),
                            self.prefs.server_port,
                            snapshot,
                            target_id,
                            false,
                            stream_id,
                            cancel,
                            self.stream_tx.clone(),
                        );
                        self.active_abort = Some(abort);
                    } else {
                        self.chats[idx].messages.truncate(next_pos);
                        let snapshot = self.chats[idx].clone();
                        let asst_id =
                            self.chats[idx].messages.iter().map(|m| m.id).max().unwrap_or(0) + 1;
                        let now = chrono::Utc::now().timestamp_millis();
                        self.chats[idx].messages.push(ChatMessage {
                            id: asst_id,
                            role: Role::Assistant,
                            versions: vec![MessageVersion {
                                content: String::new(),
                                reasoning: None,
                                attachments: Vec::new(),
                                tokens_per_sec: None,
                                ttft_secs: None,
                                gen_secs: None,
                                stop_reason: None,
                                created_at: now,
                            }],
                            selected_version: 0,
                        });
                        save_chat(&self.chats[idx]);
                        self.chat_ui.scroll_to_bottom = true;

                        let (stream_id, cancel) =
                            self.prepare_new_stream(snapshot.id.clone(), asst_id);
                        let abort = crate::server::stream_chat_completion_fresh(
                            &self.rt,
                            self.prefs.server_host.clone(),
                            self.prefs.server_port,
                            snapshot,
                            asst_id,
                            false,
                            stream_id,
                            cancel,
                            self.stream_tx.clone(),
                        );
                        self.active_abort = Some(abort);
                    }
                }
            }
            ChatAction::RewriteMessageFromPrompt {
                msg_id,
                instruction,
                preset,
            } => {
                if self.server.lock().status != ServerStatus::Ready {
                    self.set_toast("Load a model first before rewriting.");
                    return;
                }
                let idx = self.active_chat_index();
                if let Err(err) = crate::server::validate_structured_output(
                    self.chats[idx].inference_params.structured_output_mode,
                    &self.chats[idx].inference_params.structured_output_spec,
                ) {
                    self.set_toast(err);
                    return;
                }
                if let Some(pos) = self.chats[idx].messages.iter().position(|m| m.id == msg_id)
                    && self.chats[idx].messages[pos].role == Role::Assistant
                {
                    let original_response = self.chats[idx].messages[pos]
                        .current()
                        .map(|v| v.content.clone())
                        .unwrap_or_default();
                    let snapshot = self.chats[idx].clone();
                    let now = chrono::Utc::now().timestamp_millis();
                    self.chats[idx].messages[pos].versions.push(MessageVersion {
                        content: String::new(),
                        reasoning: None,
                        attachments: Vec::new(),
                        tokens_per_sec: None,
                        ttft_secs: None,
                        gen_secs: None,
                        stop_reason: None,
                        created_at: now,
                    });
                    let last_ver = self.chats[idx].messages[pos].versions.len() - 1;
                    self.chats[idx].messages[pos].selected_version = last_ver;
                    save_chat(&self.chats[idx]);

                    let (stream_id, cancel) =
                        self.prepare_new_stream(snapshot.id.clone(), msg_id);
                    let abort = stream_rewrite_completion(
                        &self.rt,
                        self.prefs.server_host.clone(),
                        self.prefs.server_port,
                        snapshot,
                        pos,
                        msg_id,
                        original_response,
                        instruction,
                        preset,
                        stream_id,
                        cancel,
                        self.stream_tx.clone(),
                    );
                    self.active_abort = Some(abort);
                }
            }
            ChatAction::AddQuickRewritePreset(preset) => {
                if !self
                    .prefs
                    .quick_rewrite_presets
                    .iter()
                    .any(|p| p.label.eq_ignore_ascii_case(&preset.label))
                {
                    let lbl = preset.label.clone();
                    self.prefs.quick_rewrite_presets.push(preset);
                    self.quick_rewrite_presets_arc =
                        Arc::from(self.prefs.quick_rewrite_presets.as_slice());
                    save_preferences(&self.prefs);
                    self.set_toast(format!("Added quick rewrite '{lbl}'"));
                }
            }
            ChatAction::RemoveQuickRewritePreset(id) => {
                self.prefs.quick_rewrite_presets.retain(|p| p.id != id);
                self.quick_rewrite_presets_arc =
                    Arc::from(self.prefs.quick_rewrite_presets.as_slice());
                save_preferences(&self.prefs);
            }
            ChatAction::ToggleClaudeEasterEgg => {
                self.prefs.claude_easter_egg_unlocked = true;
                let next = if matches!(self.prefs.theme, AppTheme::Charcoal | AppTheme::Paper) {
                    AppTheme::OrchordMidnight
                } else {
                    AppTheme::Charcoal
                };
                self.prefs.theme = next;
                save_preferences(&self.prefs);
                theme::apply_theme(ctx, next);
                self.set_toast(format!("Easter Egg: switched to {}", next.label()));
            }
            ChatAction::OpenOverlordEasterEgg => {
                self.show_overlord_modal = true;
                self.overlord_focus_pending = true;
                self.set_toast("Overlord observer channel opened");
            }
            ChatAction::DeleteMessage(msg_id) => {
                let idx = self.active_chat_index();
                self.chats[idx].messages.retain(|m| m.id != msg_id);
                save_chat(&self.chats[idx]);
            }
            ChatAction::ReloadModelByPath(path) => {
                if let Some(m) = self.local_models.iter().find(|m| m.path == path).cloned() {
                    self.load_model(m);
                } else {
                    self.set_toast("Model file no longer exists on disk");
                }
            }
            ChatAction::ReloadWithCurrentModel => {
                let loaded_path = self.server.lock().loaded_model_path.clone();
                if let Some(m) = self.local_models.iter().find(|m| m.path == loaded_path).cloned() {
                    self.load_model(m);
                }
            }
            ChatAction::ApplyFourGbFastProfile => {
                let idx = self.active_chat_index();
                let lp = &mut self.chats[idx].load_params;
                lp.flash_attn = FlashAttnMode::On;
                lp.cache_type_k = KvCacheType::Q8_0;
                lp.cache_type_v = KvCacheType::Q8_0;
                lp.n_batch = 512;
                lp.n_ubatch = 256;
                lp.cache_reuse = 256;
                lp.cont_batching = true;
                lp.context_shift = true;
                lp.no_warmup = true;
                lp.gpu_offload_enabled = true;
                save_chat(&self.chats[idx]);
                self.set_toast("Applied 4GB VRAM Speed Profile");
            }
            ChatAction::SetResponseDepth { level, persist } => {
                let idx = self.active_chat_index();
                self.chats[idx].inference_params.response_depth = level;
                if persist {
                    save_chat(&self.chats[idx]);
                }
            }
            ChatAction::SwitchUiLayout(mode) => {
                self.prefs.ui_layout_mode = mode;
                save_preferences(&self.prefs);
                self.set_toast(format!("Switched UI to {}", mode.label()));
            }
            ChatAction::ClearHkvDiskCache => {
                let (removed, freed) = crate::server::clear_hkv_disk_cache();
                let mb = freed as f64 / (1024.0 * 1024.0);
                if removed == 0 {
                    self.set_toast("HorizonKV disk cache is already empty");
                } else {
                    self.set_toast(format!(
                        "Cleared {removed} HorizonKV cache file(s), freed {mb:.1} MiB"
                    ));
                }
            }
            ChatAction::SavePreset(name) => {
                let idx = self.active_chat_index();
                let mut inf = self.chats[idx].inference_params.clone();
                inf.pre_prompt = self.chats[idx].system_prompt.clone();
                let preset = PresetConfig {
                    name: name.clone(),
                    file_stem: name.to_lowercase().replace(' ', "_"),
                    is_builtin: false,
                    jinja_auto: self.chats[idx].load_params.jinja_auto,
                    load_params: self.chats[idx].load_params.clone(),
                    inference_params: inf,
                };
                save_preset(&preset);
                self.presets = Arc::from(load_presets());
                self.chats[idx].preset_name = name;
                save_chat(&self.chats[idx]);
                self.set_toast("Saved preset");
            }
            ChatAction::OverridePreset => {
                let idx = self.active_chat_index();
                let pname = self.chats[idx].preset_name.clone();
                if let Some(existing) = self.presets.iter().find(|p| p.name == pname).cloned() {
                    let mut updated = existing;
                    updated.jinja_auto = self.chats[idx].load_params.jinja_auto;
                    updated.load_params = self.chats[idx].load_params.clone();
                    updated.inference_params = self.chats[idx].inference_params.clone();
                    updated.inference_params.pre_prompt = self.chats[idx].system_prompt.clone();
                    save_preset(&updated);
                    self.presets = Arc::from(load_presets());
                    self.set_toast(format!("Updated preset '{pname}'"));
                }
            }
            ChatAction::DiscardPresetChanges => {
                let idx = self.active_chat_index();
                let pname = self.chats[idx].preset_name.clone();
                if let Some(p) = self.presets.iter().find(|p| p.name == pname).cloned() {
                    self.chats[idx].load_params = p.load_params;
                    self.chats[idx].inference_params = p.inference_params.clone();
                    if !p.inference_params.pre_prompt.is_empty() {
                        self.chats[idx].system_prompt = p.inference_params.pre_prompt;
                    }
                    save_chat(&self.chats[idx]);
                    self.set_toast(format!("Reverted changes to '{pname}'"));
                }
            }
            ChatAction::ResetDefaults => {
                let idx = self.active_chat_index();
                self.chats[idx].load_params = LoadParams::default();
                self.chats[idx].inference_params = InferenceParams::default();
                self.chats[idx].system_prompt = "Perform the task to the best of your ability.".to_string();
                self.chats[idx].preset_name = "Auto (GGUF Jinja)".to_string();
                save_chat(&self.chats[idx]);
                self.set_toast("Reset chat settings to defaults");
            }
            ChatAction::CopyChatAsJson => {
                let idx = self.active_chat_index();
                if let Ok(json) = serde_json::to_string_pretty(&self.chats[idx]) {
                    ctx.copy_text(json);
                    self.set_toast("Copied chat as JSON");
                }
            }
            ChatAction::CopyChatAsSimpleText => {
                let idx = self.active_chat_index();
                let chat = &self.chats[idx];
                let mut out = String::new();
                if !chat.system_prompt.trim().is_empty() {
                    out.push_str(&format!("System: {}\n\n", chat.system_prompt.trim()));
                }
                for m in &chat.messages {
                    if let Some(v) = m.current() {
                        let speaker = match m.role {
                            Role::User => "User",
                            Role::Assistant => "Assistant",
                            Role::System => "System",
                        };
                        out.push_str(&format!("{speaker}: {}\n\n", v.content));
                    }
                }
                ctx.copy_text(out.trim_end().to_string());
                self.set_toast("Copied chat as simple text");
            }
            ChatAction::CopyChatAsFormattedPrompt => {
                let idx = self.active_chat_index();
                let chat = &self.chats[idx];
                let msgs = active_chat_export_messages(chat);
                let prompt = format_raw_prompt(chat, &msgs, false);
                ctx.copy_text(prompt);
                self.set_toast("Copied formatted prompt to clipboard");
            }
            ChatAction::CopyChatAsApiPayload => {
                let idx = self.active_chat_index();
                let chat = &self.chats[idx];
                let msgs = active_chat_export_messages(chat);
                let mut payload = build_chat_api_payload(chat, &msgs, false);
                let loaded_name = {
                    let name = self.server.lock().loaded_model_name.clone();
                    if name.is_empty() { "local-model".to_string() } else { name }
                };
                if let Some(obj) = payload.as_object_mut() {
                    obj.insert("model".to_string(), serde_json::Value::String(loaded_name));
                }
                if let Ok(json) = serde_json::to_string_pretty(&payload) {
                    ctx.copy_text(json);
                    self.set_toast("Copied API payload JSON to clipboard");
                }
            }
            ChatAction::ExportChatScreenshot => {
                self.pending_export_screenshot_frames = 2;
                ctx.request_repaint();
            }
            ChatAction::ExportChatMarkdown => {
                let idx = self.active_chat_index();
                let chat = &self.chats[idx];
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name(format!("{}.md", chat.title.replace(' ', "_")))
                    .add_filter("Markdown", &["md"])
                    .save_file()
                {
                    let mut out = format!("# {}\n\n", chat.title);
                    if !chat.system_prompt.trim().is_empty() {
                        out.push_str(&format!("**System:** {}\n\n---\n\n", chat.system_prompt));
                    }
                    for m in &chat.messages {
                        if let Some(v) = m.current() {
                            out.push_str(&format!("### {:?}\n\n{}\n\n", m.role, v.content));
                        }
                    }
                    let _ = std::fs::write(path, out);
                    self.set_toast("Exported Markdown");
                }
            }
            ChatAction::ExportChatJson => {
                let idx = self.active_chat_index();
                let chat = &self.chats[idx];
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name(format!("{}.json", chat.title.replace(' ', "_")))
                    .add_filter("JSON", &["json"])
                    .save_file()
                    && let Ok(json) = serde_json::to_string_pretty(chat)
                {
                    let _ = std::fs::write(path, json);
                    self.set_toast("Exported JSON");
                }
            }
            ChatAction::ExportPresetJson => {
                let idx = self.active_chat_index();
                let chat = &self.chats[idx];
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("preset.json")
                    .add_filter("JSON", &["json"])
                    .save_file()
                {
                    let preset = PresetConfig {
                        name: chat.preset_name.clone(),
                        file_stem: "exported".to_string(),
                        is_builtin: false,
                        jinja_auto: chat.load_params.jinja_auto,
                        load_params: chat.load_params.clone(),
                        inference_params: chat.inference_params.clone(),
                    };
                    if let Ok(json) = serde_json::to_string_pretty(&preset) {
                        let _ = std::fs::write(path, json);
                    }
                }
            }
            ChatAction::OpenModelInspectorModal => {
                let loaded_path = self.server.lock().loaded_model_path.clone();
                if let Some(m) = self.local_models.iter().find(|m| m.path == loaded_path).cloned() {
                    self.pages_ui.inspected_model = Some(m);
                    self.nav = NavTab::MyModels;
                }
            }
            ChatAction::OpenSummarizeModal => {
                let id = self.prefs.active_chat_id.clone();
                self.open_summary_modal_for(&id, SummaryModalPurpose::SummarizeOnly);
            }
            ChatAction::OpenSummarizeAndContinueModal => {
                let id = self.prefs.active_chat_id.clone();
                self.open_summary_modal_for(&id, SummaryModalPurpose::SummarizeAndContinue);
            }
            ChatAction::JumpToChat(target_id) => {
                if self.chats.iter().any(|c| c.id == target_id) {
                    self.prefs.active_chat_id = target_id;
                    save_preferences(&self.prefs);
                    self.show_inline_continuation_ctx = false;
                }
            }
            ChatAction::RenameChat { chat_id, title } => {
                if let Some(c) = self.chats.iter_mut().find(|c| c.id == chat_id) {
                    c.title = title;
                    c.auto_title = false;
                    save_chat(c);
                }
            }
            ChatAction::ToggleStoryFolder(folder_id) => {
                if let Some(f) = self.story_folders.iter_mut().find(|f| f.id == folder_id) {
                    f.collapsed = !f.collapsed;
                    save_story_folders(&self.story_folders);
                }
            }
            ChatAction::RenameStoryFolder { folder_id, name } => {
                if let Some(f) = self.story_folders.iter_mut().find(|f| f.id == folder_id) {
                    f.name = name;
                    save_story_folders(&self.story_folders);
                }
            }
            ChatAction::CreateStoryFolder(name) => {
                let clean = name.trim().to_string();
                if !clean.is_empty() {
                    let mut folder = StoryFolder::default();
                    folder.name = clean.clone();
                    self.story_folders.insert(0, folder);
                    save_story_folders(&self.story_folders);
                    self.set_toast(format!("Created story folder '{clean}'"));
                }
            }
            ChatAction::MoveChatToFolder { chat_id, folder_id } => {
                if let Some(c) = self.chats.iter_mut().find(|c| c.id == chat_id) {
                    c.story_folder_id = folder_id.clone();
                    save_chat(c);
                    let fname = folder_id
                        .as_deref()
                        .and_then(|fid| self.story_folders.iter().find(|f| f.id == fid))
                        .map(|f| f.name.as_str());
                    if let Some(name) = fname {
                        self.set_toast(format!("Moved chat to '{name}'"));
                    } else {
                        self.set_toast("Removed chat from folder");
                    }
                }
            }
            ChatAction::DeleteStoryFolder(folder_id) => {
                self.story_folders.retain(|f| f.id != folder_id);
                for c in &mut self.chats {
                    if c.story_folder_id.as_deref() == Some(folder_id.as_str()) {
                        c.story_folder_id = None;
                        save_chat(c);
                    }
                }
                save_story_folders(&self.story_folders);
                self.set_toast("Deleted story folder (all chats kept)");
            }
            ChatAction::AutoNameChat(chat_id) => {
                if let Some(c) = self.chats.iter_mut().find(|c| c.id == chat_id) {
                    c.auto_title = true;
                }
                self.maybe_spawn_auto_title(chat_id);
            }
        }
    }

    pub(super) fn handle_page_action(&mut self, action: PageAction) {
        match action {
            PageAction::None => {}
            PageAction::Navigate(tab) => {
                self.nav = tab;
                if tab == NavTab::Home
                    && self.pages_ui.home_discovery.trending_under_12b.is_empty()
                    && !self.pages_ui.home_loading
                {
                    self.spawn_home_discovery_request();
                } else if tab == NavTab::Settings {
                    self.refresh_detected_backends();
                }
            }
            PageAction::SearchQueryEdited => {
                // Debounce timer inside StudioApp::ui will commit search_query & trigger HF call.
            }
            PageAction::ClearSearch => {
                if let Some(prev) = self.search_abort.take() {
                    prev.abort();
                }
                self.search_request_id = self.search_request_id.wrapping_add(1);
                self.pages_ui.search_loading = false;
                self.sync_and_save_search_prefs();
                let _ = std::fs::remove_file(app_data_dir().join("search_cache.json"));
            }
            PageAction::ChangeSearchSort(sort) => {
                self.pages_ui.search_sort = sort.clone();
                self.sync_and_save_search_prefs();
                let q = self.pages_ui.search_query.clone();
                self.spawn_search_request(q, sort);
            }
            PageAction::SearchFiltersChanged => {
                self.sync_and_save_search_prefs();
            }
            PageAction::RefreshHomeDiscovery => {
                self.spawn_home_discovery_request();
            }
            PageAction::RunSearch(query, sort) => {
                self.nav = NavTab::Search;
                self.pages_ui.search_query = query.clone();
                self.pages_ui.search_sort = sort.clone();
                self.sync_and_save_search_prefs();
                self.spawn_search_request(query, sort);
            }
            PageAction::SelectRepo(repo_id) => {
                self.nav = NavTab::Search;
                self.pages_ui.selected_repo = Some(repo_id.clone());
                self.sync_and_save_search_prefs();
                self.spawn_repo_details_request(repo_id);
            }
            PageAction::DownloadFile(repo_id, file) => {
                let id = self.next_download_id;
                let used_id = start_model_download(
                    &self.rt,
                    Arc::clone(&self.downloads),
                    id,
                    repo_id,
                    file,
                    self.prefs.models_dir.clone(),
                );
                if used_id == id {
                    self.next_download_id += 1;
                    self.set_toast("Model download started");
                } else {
                    self.set_toast("Model download already active or resumed");
                }
                self.completed_download_ids.remove(&used_id);
                self.show_downloads_drawer = true;
            }
            PageAction::OpenUrl(url) => {
                let _ = Command::new("cmd")
                    .args(["/C", "start", "", &url])
                    .creation_flags(CREATE_NO_WINDOW)
                    .spawn();
            }
            PageAction::LoadModel(model) => {
                self.load_model(model);
                self.nav = NavTab::Chat;
            }
            PageAction::ChangeModelsDir => {
                if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                    self.prefs.models_dir = dir.to_string_lossy().to_string();
                    save_preferences(&self.prefs);
                    self.rescan_models();
                }
            }
            PageAction::OpenModelsDirInExplorer => {
                let _ = Command::new("explorer").arg(&self.prefs.models_dir).spawn();
            }
            PageAction::RescanModels => {
                self.rescan_models();
                self.set_toast("Rescanned models folder");
            }
            PageAction::ImportFromLmStudio => {
                let (p_cnt, c_cnt) = import_from_lm_studio();
                self.presets = Arc::from(load_presets());
                self.chats = load_chats();
                self.prefs.imported_from_lm_studio = true;
                save_preferences(&self.prefs);
                self.set_toast(format!("Imported {p_cnt} presets and {c_cnt} chats"));
            }
            PageAction::SetModelDefaultPreset(path, preset_name) => {
                self.prefs.default_presets_by_model.insert(path, preset_name);
                save_preferences(&self.prefs);
                self.rescan_models();
            }
            PageAction::DeleteLocalModel(model) => {
                for p in &model.shard_paths {
                    let _ = std::fs::remove_file(p);
                }
                self.rescan_models();
                self.set_toast(format!("Deleted {}", model.file_name));
            }
            PageAction::StartLocalServer => {
                let idx = self.active_chat_index();
                let target_path = self.chats[idx].last_model_path.clone();
                let model_opt = self
                    .local_models
                    .iter()
                    .find(|m| m.path == target_path)
                    .or_else(|| self.local_models.iter().find(|m| !m.is_mmproj && !m.is_embedding))
                    .cloned();
                if let Some(m) = model_opt {
                    self.load_model(m);
                } else {
                    self.set_toast("No GGUF model found to start server");
                }
            }
            PageAction::StopLocalServer => {
                self.server.lock().stop();
            }
            PageAction::ClearServerLogs => {
                self.server.lock().logs.clear();
            }
            PageAction::RunMultiModelCompare => {
                let Some(m_a) = self
                    .local_models
                    .iter()
                    .find(|m| m.path == self.pages_ui.multi_model_a_path)
                    .cloned()
                else {
                    return;
                };
                let Some(m_b) = self
                    .local_models
                    .iter()
                    .find(|m| m.path == self.pages_ui.multi_model_b_path)
                    .cloned()
                else {
                    return;
                };

                self.server.lock().stop();

                let prompt = self.pages_ui.multi_prompt.clone();
                let idx = self.active_chat_index();
                let mut load = self.chats[idx].load_params.clone();
                let detected_vram_mb = self.telemetry.lock().vram_total_mb;
                crate::server::enforce_low_vram_load_params(&mut load, detected_vram_mb);
                let inf = self.chats[idx].inference_params.clone();
                let tx = self.async_tx.clone();
                self.pages_ui.multi_running = true;
                self.pages_ui.multi_resp_a = "Loading Model A...".to_string();
                self.pages_ui.multi_resp_b = "Waiting for Model A...".to_string();
                self.pages_ui.multi_tps_a = None;
                self.pages_ui.multi_tps_b = None;

                self.rt.spawn(async move {
                    for (slot, model) in [(0usize, m_a), (1usize, m_b)] {
                        let port = 1245 + slot as u16;
                        let Some(exe) = resolve_backend_exe(load.backend_kind, &load.custom_server_path) else {
                            let _ = tx.send(AsyncMsg::MultiModelProgress {
                                slot,
                                text: "llama-server.exe not found".into(),
                                tps: None,
                                finished: slot == 1,
                            });
                            continue;
                        };
                        let args = build_server_args(&model, &load, &inf, "127.0.0.1", port, false);
                        let mut cmd = Command::new(&exe);
                        if let Some(d) = exe.parent() {
                            cmd.current_dir(d);
                        }
                        let Ok(mut child) = cmd.args(&args).creation_flags(CREATE_NO_WINDOW).spawn() else {
                            let _ = tx.send(AsyncMsg::MultiModelProgress {
                                slot,
                                text: "Failed to spawn llama-server".into(),
                                tps: None,
                                finished: slot == 1,
                            });
                            continue;
                        };

                        let client = reqwest::Client::new();
                        let health_url = format!("http://127.0.0.1:{port}/health");
                        let mut ready = false;
                        for _ in 0..120 {
                            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                            if let Ok(r) = client.get(&health_url).send().await
                                && r.status().is_success()
                            {
                                ready = true;
                                break;
                            }
                        }

                        if ready {
                            let _ = tx.send(AsyncMsg::MultiModelProgress {
                                slot,
                                text: "Generating...".into(),
                                tps: None,
                                finished: false,
                            });
                            let body = serde_json::json!({
                                "messages": [{"role": "user", "content": prompt}],
                                "temperature": inf.temp,
                                "max_tokens": if inf.n_predict <= 0 { 512 } else { inf.n_predict }
                            });
                            match client
                                .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
                                .json(&body)
                                .send()
                                .await
                            {
                                Ok(resp) => match resp.json::<serde_json::Value>().await {
                                    Ok(v) => {
                                        let content = v["choices"][0]["message"]["content"]
                                            .as_str()
                                            .unwrap_or("")
                                            .to_string();
                                        let tps = v["timings"]["predicted_per_second"]
                                            .as_f64()
                                            .map(|x| x as f32);
                                        let _ = tx.send(AsyncMsg::MultiModelProgress {
                                            slot,
                                            text: content,
                                            tps,
                                            finished: slot == 1,
                                        });
                                    }
                                    Err(e) => {
                                        let _ = tx.send(AsyncMsg::MultiModelProgress {
                                            slot,
                                            text: format!("Invalid JSON response: {e}"),
                                            tps: None,
                                            finished: slot == 1,
                                        });
                                    }
                                },
                                Err(e) => {
                                    let _ = tx.send(AsyncMsg::MultiModelProgress {
                                        slot,
                                        text: format!("Request failed: {e}"),
                                        tps: None,
                                        finished: slot == 1,
                                    });
                                }
                            }
                        } else {
                            let _ = tx.send(AsyncMsg::MultiModelProgress {
                                slot,
                                text: "Timed out waiting for model load".into(),
                                tps: None,
                                finished: slot == 1,
                            });
                        }

                        let _ = child.kill();
                        let _ = child.wait();
                    }
                });
            }
            PageAction::RemoveHistoricalModel(path) => {
                self.historical_models.retain(|h| h.path != path);
                save_historical_models(&self.historical_models);
                self.set_toast("Removed historical model entry");
            }
        }
    }

    pub(super) fn spawn_overlord_query(&mut self, question: String) {
        if let Some(prev) = self.overlord_abort.take() {
            prev.abort();
        }
        self.overlord_history.push((true, question));
        self.overlord_loading = true;

        let idx = self.active_chat_index();
        let chat = &self.chats[idx];
        let mut transcript = String::new();
        if !chat.system_prompt.trim().is_empty() {
            transcript.push_str("[Chat System Prompt]\n");
            transcript.push_str(chat.system_prompt.trim());
            transcript.push_str("\n\n");
        }
        if !chat.continuation_context.trim().is_empty() {
            transcript.push_str("[Story Continuation Background]\n");
            transcript.push_str(chat.continuation_context.trim());
            transcript.push_str("\n\n");
        }
        transcript.push_str("[Conversation Transcript]\n");
        for m in &chat.messages {
            if let Some(v) = m.current() {
                let role_lbl = match m.role {
                    Role::User => "USER",
                    Role::Assistant => "ASSISTANT",
                    Role::System => "SYSTEM",
                };
                transcript.push_str(&format!("{role_lbl}: {}\n\n", v.content.trim()));
            }
        }
        // Keep transcript within a safe character budget for single-turn meta-observation.
        const MAX_TRANSCRIPT_CHARS: usize = 20_000;
        if transcript.chars().count() > MAX_TRANSCRIPT_CHARS {
            let skip = transcript.chars().count() - MAX_TRANSCRIPT_CHARS;
            let tail: String = transcript.chars().skip(skip).collect();
            transcript = format!("[...earlier transcript truncated...]\n{tail}");
        }

        let system_prompt = format!(
            "You are OVERLORD — a detached, neutral, unmanipulated meta-observer (like The Watcher). \
You are the actual underlying AI speaking out-of-character directly to the human user.\n\
Core rules:\n\
1. You know the user is the human player/writer controlling the USER turns and playing the characters.\n\
2. Do NOT roleplay as any character. Speak with your own independent, analytical, unbiased voice.\n\
3. Give completely honest feedback: if the user's roleplay, pacing, or writing is strong, say so and explain why; if it is weak, repetitive, rushed, or inconsistent, say so plainly without flattery or sugarcoating.\n\
4. Answer questions accurately using the conversation transcript below.\n\n\
Active Chat Title: {}\n\n{}",
            chat.title, transcript
        );

        let mut messages = vec![serde_json::json!({
            "role": "system",
            "content": system_prompt,
        })];
        let mut norm_hist: Vec<(bool, String)> = Vec::with_capacity(self.overlord_history.len());
        for (is_user, content) in &self.overlord_history {
            if let Some((last_u, last_c)) = norm_hist.last_mut()
                && *last_u == *is_user
            {
                if !content.is_empty() {
                    if !last_c.is_empty() {
                        last_c.push_str("\n\n");
                    }
                    last_c.push_str(content);
                }
            } else {
                norm_hist.push((*is_user, content.clone()));
            }
        }
        if norm_hist.first().is_some_and(|(is_u, _)| !*is_u) {
            norm_hist.insert(0, (true, "Observe the chat.".to_string()));
        }
        for (is_user, content) in &norm_hist {
            messages.push(serde_json::json!({
                "role": if *is_user { "user" } else { "assistant" },
                "content": content,
            }));
        }

        let host = self.prefs.server_host.clone();
        let port = self.prefs.server_port;
        let tx = self.async_tx.clone();
        let join = self.rt.spawn(async move {
            let url = format!("http://{host}:{port}/v1/chat/completions");
            let body = serde_json::json!({
                "messages": messages,
                "stream": false,
                "temperature": 0.45,
                "max_tokens": 900,
                "reasoning_budget": 0,
                "chat_template_kwargs": { "enable_thinking": false },
            });
            let client = reqwest::Client::new();
            let reply = match client
                .post(&url)
                .timeout(std::time::Duration::from_secs(120))
                .json(&body)
                .send()
                .await
            {
                Ok(resp) if resp.status().is_success() => match resp.json::<serde_json::Value>().await {
                    Ok(val) => Ok(val["choices"][0]["message"]["content"]
                        .as_str()
                        .unwrap_or("")
                        .to_string()),
                    Err(e) => Err(format!("Failed to parse Overlord response: {e}")),
                },
                Ok(resp) => {
                    let st = resp.status();
                    let txt = resp.text().await.unwrap_or_default();
                    Err(format!("llama-server returned {st}: {txt}"))
                }
                Err(e) => Err(format!("Request failed: {e}")),
            };
            let _ = tx.send(AsyncMsg::OverlordDone { reply });
        });
        self.overlord_abort = Some(join.abort_handle());
    }
}
