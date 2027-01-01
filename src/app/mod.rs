mod actions;
mod chrome;
use crate::backend_updates::{
    detect_all_backends, detect_gpu_backend_target, fetch_official_releases,
    parse_llama_build_number, spawn_first_run_backend_install, spawn_llama_backend_update,
    spawn_ollama_winget_upgrade, spawn_rollback_backend, UpdateProgressMsg,
};
use crate::gguf::{format_bytes, infer_quant_from_name};
use crate::hf::{
    clear_inactive_downloads, fetch_home_discovery, fetch_repo_details, pause_model_download,
    remove_download_task, resume_model_download, search_gguf_models, start_model_download,
    stop_model_download,
};
use crate::icons::{self, Icon};
use crate::server::{
    build_chat_api_payload, build_server_args, effective_system_prompt, format_raw_prompt,
    launch_server, resolve_backend_exe, stream_chat_completion, stream_rewrite_completion,
    ServerHandle, ServerStatus, StreamCancelHandle, StreamEvent,
};
use crate::stats::{render_stats_page, StatsAction, UserStatsMemory};
use crate::storage::{
    app_data_dir, clear_hf_caches, delete_chat_file, import_from_lm_studio, load_all_summaries,
    load_chats, load_historical_models, load_home_discovery_cache, load_preferences, load_presets,
    load_search_cache, load_story_folders, save_chat, save_historical_models,
    save_home_discovery_cache, save_preferences, save_preset, save_search_cache,
    save_story_folders, save_summary_record, scan_local_models,
};
use crate::summarizer::{
    build_continuation_chat_and_folder, estimate_tokens_accurate, spawn_summarization_job,
    upsert_saved_summary, SummaryProgressMsg,
};
use crate::system_info::{probe_gpu_vram_mb, spawn_telemetry_poller};
use crate::theme;
use crate::types::*;
use crate::ui_chat::{render_chat_center, render_settings_panel, ChatAction, ChatUiState};
use crate::ui_pages::{
    render_home, render_local_server, render_multi_model, render_my_models, render_search,
    render_search_toolbar, PageAction, PagesState, SearchFilterMode,
};
use crate::ui_settings::{render_app_settings, SettingsAction, SettingsUiState};
use crate::ui_summary::{
    render_story_chats_sidebar, render_summary_modal, StoryStripContext, SummaryModalAction,
    SummaryModalPurpose, SummarySidebarUi, SummaryUiState,
};
use egui::{Align, Color32, Frame, Layout, RichText, ScrollArea, Stroke};
use std::collections::HashMap;
use std::os::windows::process::CommandExt;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use parking_lot::Mutex;
use std::sync::Arc;
use tokio::sync::mpsc;

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn active_chat_export_messages(chat: &ChatSession) -> Vec<(Role, String, Vec<ChatAttachment>)> {
    chat.messages
        .iter()
        .filter_map(|m| {
            m.current()
                .map(|v| (m.role, v.content.clone(), v.attachments.clone()))
        })
        .collect()
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct LaunchOptions {
    pub screenshot_out: Option<String>,
    pub initial_page: Option<NavTab>,
    pub search_query: Option<String>,
    pub theme: Option<AppTheme>,
    pub open_summary: bool,
    pub story_demo: bool,
    pub feature_demo: bool,
    pub open_downloads: bool,
    pub scale_factor: Option<f32>,
    pub bench_profile: bool,
    pub bench_out: Option<String>,
    pub skip_splash: bool,
}

enum AsyncMsg {
    SearchDone {
        request_id: u64,
        query: String,
        sort: String,
        res: Result<Vec<HfRepoSummary>, String>,
    },
    HomeDiscoveryDone(Result<HomeDiscoveryData, String>),
    RepoDetailsDone(String, Result<(String, Vec<HfModelFile>), String>),
    MultiModelProgress {
        slot: usize,
        text: String,
        tps: Option<f32>,
        finished: bool,
    },
    ChatTitleGenerated {
        chat_id: String,
        title: String,
    },
    TokenizeInputDone {
        text: String,
        tokens: Option<usize>,
    },
    KvStatsDone {
        used: Option<usize>,
        total: Option<usize>,
    },
    OverlordDone {
        reply: Result<String, String>,
    },
    Toast(String),
}

pub struct StudioApp {
    rt: tokio::runtime::Runtime,
    nav: NavTab,
    show_chats_sidebar: bool,
    prefs: AppPreferences,
    presets: Arc<[PresetConfig]>,
    chats: Vec<ChatSession>,
    local_models: Arc<[LocalModelInfo]>,
    quick_rewrite_presets_arc: Arc<[CustomRewritePreset]>,
    chat_ui: ChatUiState,
    pages_ui: PagesState,
    settings_ui: SettingsUiState,
    telemetry: Arc<Mutex<SystemTelemetry>>,
    server: Arc<Mutex<ServerHandle>>,
    downloads: Arc<Mutex<Vec<DownloadTask>>>,
    show_downloads_drawer: bool,
    next_download_id: u64,
    stream_tx: mpsc::UnboundedSender<StreamEvent>,
    stream_rx: mpsc::UnboundedReceiver<StreamEvent>,
    async_tx: mpsc::UnboundedSender<AsyncMsg>,
    async_rx: mpsc::UnboundedReceiver<AsyncMsg>,
    upd_tx: mpsc::UnboundedSender<UpdateProgressMsg>,
    upd_rx: mpsc::UnboundedReceiver<UpdateProgressMsg>,
    active_abort: Option<tokio::task::AbortHandle>,
    next_stream_id: u64,
    active_stream_id: Option<u64>,
    active_stream_cancel: Option<StreamCancelHandle>,
    active_stream_target: Option<(String, u64)>,
    completed_download_ids: std::collections::HashSet<u64>,
    toast: Option<(String, std::time::Instant)>,
    screenshot_out: Option<String>,
    screenshot_frames: u32,
    screenshot_settled_frames: u32,
    screenshot_start: Option<std::time::Instant>,
    screenshot_requested: bool,
    screenshot_done: Arc<std::sync::atomic::AtomicBool>,
    pending_export_screenshot_frames: u8,
    pending_search_autoselect: bool,
    search_request_id: u64,
    search_abort: Option<tokio::task::AbortHandle>,
    home_abort: Option<tokio::task::AbortHandle>,
    story_folders: Vec<StoryFolder>,
    summaries: HashMap<String, ConversationSummaryRecord>,
    summary_ui: SummaryUiState,
    sidebar_story_ui: SummarySidebarUi,
    show_inline_continuation_ctx: bool,
    sum_tx: mpsc::UnboundedSender<SummaryProgressMsg>,
    sum_rx: mpsc::UnboundedReceiver<SummaryProgressMsg>,
    summary_abort: Option<tokio::task::AbortHandle>,
    active_chat_gen_flag: Arc<AtomicBool>,
    next_summary_job_id: u64,
    active_summary_chat_id: Option<String>,
    historical_models: Vec<HistoricalModelEntry>,
    stats: UserStatsMemory,
    stats_confirm_reset: bool,
    stats_dirty: bool,
    stats_last_tick: std::time::Instant,
    stats_last_activity: std::time::Instant,
    stats_last_saved: std::time::Instant,
    middle_scroll: MiddleScrollState,
    scale_override: Option<f32>,
    prev_server_status: ServerStatus,
    auto_title_in_flight: std::collections::HashSet<String>,
    prev_nav: NavTab,
    nav_transition_at: Option<std::time::Instant>,
    bench_mode: bool,
    bench_out: Option<String>,
    bench_frame_ms: Vec<f32>,
    bench_start: Option<std::time::Instant>,
    bench_written: bool,
    fts_index: Option<crate::fts::FtsIndex>,
    show_fts_modal: bool,
    fts_query: String,
    fts_results: Vec<crate::fts::SearchHit>,
    fts_focus_pending: bool,
    show_overlord_modal: bool,
    overlord_input: String,
    overlord_history: Vec<(bool, String)>,
    overlord_loading: bool,
    overlord_focus_pending: bool,
    overlord_abort: Option<tokio::task::AbortHandle>,
    her_state: crate::her::ui::HerUiState,
    remote: crate::remote::RemoteHandle,
    remote_port_input: String,
    remote_allow_lan: bool,
    remote_enable_ngrok: bool,
    remote_error: Option<String>,
    #[cfg(windows)]
    splash_handle: Option<crate::splash_sim::win32_host::SplashHandle>,
    splash_dismissed_frames: u8,
    startup_error: Option<String>,
}

pub struct BootData {
    rt: tokio::runtime::Runtime,
    prefs: AppPreferences,
    presets: Arc<[PresetConfig]>,
    chats: Vec<ChatSession>,
    story_folders: Vec<StoryFolder>,
    summaries: HashMap<String, ConversationSummaryRecord>,
    local_models: Arc<[LocalModelInfo]>,
    historical_models: Vec<HistoricalModelEntry>,
    stats: UserStatsMemory,
    fts_index: Option<crate::fts::FtsIndex>,
    her_state: crate::her::ui::HerUiState,
    home_cache: Option<HomeDiscoveryData>,
    search_cache: Option<SearchCacheData>,
    telemetry: Arc<Mutex<SystemTelemetry>>,
    server: Arc<Mutex<ServerHandle>>,
    detected_backends: Vec<DetectedBackendInfo>,
    recovery_notices: Vec<String>,
    startup_error: Option<String>,
}

/// Executes heavy startup I/O, SQLite initialization, model scanning, backend detection, and
/// CPU embedder setup off the UI thread so the startup splash stays fluid at 60 FPS with 0 MB VRAM.
pub fn prepare_boot_data(
    launch: &LaunchOptions,
    app_ready: Option<&Arc<AtomicBool>>,
) -> BootData {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        prepare_boot_data_inner(launch)
    }));
    let data = match outcome {
        Ok(d) => d,
        Err(_) => {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("tokio runtime");
            let mut chats = vec![ChatSession::default()];
            chats[0].title = "Recovered Chat".into();
            BootData {
                rt,
                prefs: AppPreferences::default(),
                presets: Arc::from(Vec::<PresetConfig>::new()),
                chats,
                story_folders: Vec::new(),
                summaries: HashMap::new(),
                local_models: Arc::from(Vec::<LocalModelInfo>::new()),
                historical_models: Vec::new(),
                stats: UserStatsMemory::default(),
                fts_index: None,
                her_state: crate::her::ui::HerUiState::new(Err(
                    "Startup panicked before Her Mind DB init".to_string(),
                )),
                home_cache: None,
                search_cache: None,
                telemetry: Arc::new(Mutex::new(SystemTelemetry::default())),
                server: Arc::new(Mutex::new(ServerHandle::default())),
                detected_backends: Vec::new(),
                recovery_notices: Vec::new(),
                startup_error: Some("Startup encountered an unexpected initialization panic; recovered with defaults.".to_string()),
            }
        }
    };
    if let Some(flag) = app_ready {
        flag.store(true, Ordering::Release);
    }
    data
}

fn prepare_boot_data_inner(launch: &LaunchOptions) -> BootData {
    let mut errors: Vec<String> = Vec::new();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");

    let telemetry = Arc::new(Mutex::new(SystemTelemetry::default()));
    spawn_telemetry_poller(Arc::clone(&telemetry));
    let (_gpu_name, probed_vram_mb) = probe_gpu_vram_mb();
    if probed_vram_mb > 0.0 {
        telemetry.lock().vram_total_mb = probed_vram_mb;
    }

    let mut prefs = load_preferences();
    if !prefs.imported_from_lm_studio {
        let (p_cnt, c_cnt) = import_from_lm_studio();
        if p_cnt > 0 || c_cnt > 0 {
            prefs.imported_from_lm_studio = true;
            save_preferences(&prefs);
        }
    }

    let presets: Arc<[PresetConfig]> = Arc::from(load_presets());
    let chats = load_chats();
    let story_folders = load_story_folders();
    let summaries = load_all_summaries();
    if prefs.active_chat_id.is_empty() || !chats.iter().any(|c| c.id == prefs.active_chat_id) {
        prefs.active_chat_id = chats[0].id.clone();
        save_preferences(&prefs);
    }

    let vram_for_scan = if probed_vram_mb > 0.0 {
        probed_vram_mb
    } else {
        4096.0
    };
    let local_models: Arc<[LocalModelInfo]> = Arc::from(scan_local_models(
        &prefs.models_dir,
        vram_for_scan,
        7.36,
        &prefs.default_presets_by_model,
    ));

    let mut historical_models = load_historical_models();
    let mut hist_changed = false;
    for m in local_models.iter() {
        if !m.is_mmproj && !historical_models.iter().any(|h| h.path == m.path) {
            historical_models.push(HistoricalModelEntry {
                path: m.path.clone(),
                display_name: m.display_name.clone(),
                file_name: m.file_name.clone(),
                arch: m.arch.clone(),
                quant: m.quant.clone(),
                size_bytes: m.size_bytes,
                last_used_at: m.modified_secs.saturating_mul(1000).max(1),
            });
            hist_changed = true;
        }
    }
    for c in &chats {
        if !c.last_model_path.trim().is_empty()
            && !historical_models.iter().any(|h| h.path == c.last_model_path)
        {
            let fname = std::path::Path::new(&c.last_model_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&c.last_model_path)
                .to_string();
            let stem = fname.trim_end_matches(".gguf").to_string();
            let quant = infer_quant_from_name(&fname);
            historical_models.push(HistoricalModelEntry {
                path: c.last_model_path.clone(),
                display_name: stem,
                file_name: fname,
                arch: String::new(),
                quant,
                size_bytes: 0,
                last_used_at: c.created_at.max(1),
            });
            hist_changed = true;
        }
    }
    if hist_changed && launch.screenshot_out.is_none() {
        save_historical_models(&historical_models);
    }

    let mut stats = UserStatsMemory::load();
    let was_seeded = stats.seeded_from_archive;
    if !launch.story_demo {
        let had_split = stats.total_user_words > 0 || stats.total_assistant_words > 0;
        let prev_extract_ver = stats.stats_extract_version;
        stats.seed_from_chats_once(&chats, summaries.len());
        stats.backfill_split_from_chats_if_needed(&chats);
        let just_backfilled = (!had_split
            && (stats.total_user_words > 0 || stats.total_assistant_words > 0))
            || stats.stats_extract_version > prev_extract_ver;
        if launch.screenshot_out.is_none() {
            stats.session_count = stats.session_count.saturating_add(1);
            if !was_seeded || just_backfilled {
                stats.save();
            }
        }
    }

    let fts_index = if launch.bench_profile {
        crate::fts::FtsIndex::open_in_memory().ok()
    } else {
        match crate::fts::FtsIndex::open_default() {
            Ok(idx) => Some(idx),
            Err(e) => {
                errors.push(format!("FTS SQLite setup failed: {e}"));
                None
            }
        }
    };

    let enable_bg_onnx = !launch.bench_profile && launch.screenshot_out.is_none();
    let her_embedder = Arc::new(crate::her::embedder::HotCpuEmbedder::spawn(
        &app_data_dir().join("fastembed_cache"),
        enable_bg_onnx,
    ));
    let her_res = crate::her::memory::HerMindStore::open_default(her_embedder);
    if let Err(ref e) = her_res {
        errors.push(e.clone());
    }
    let her_state = crate::her::ui::HerUiState::new(her_res);

    let home_cache = load_home_discovery_cache();
    let search_cache = load_search_cache();

    let server = Arc::new(Mutex::new(ServerHandle::default()));
    let custom_path = chats
        .iter()
        .find(|c| c.id == prefs.active_chat_id)
        .or_else(|| chats.first())
        .map(|c| c.load_params.custom_server_path.clone())
        .unwrap_or_default();
    let detected_backends = detect_all_backends(&server, &custom_path);
    let recovery_notices = crate::storage::take_recovery_notices();
    let startup_error = (!errors.is_empty()).then(|| errors.join(" | "));

    BootData {
        rt,
        prefs,
        presets,
        chats,
        story_folders,
        summaries,
        local_models,
        historical_models,
        stats,
        fts_index,
        her_state,
        home_cache,
        search_cache,
        telemetry,
        server,
        detected_backends,
        recovery_notices,
        startup_error,
    }
}

#[derive(Debug, Default)]
struct MiddleScrollState {
    active: bool,
    origin: egui::Pos2,
    dragged: bool,
}

impl Drop for StudioApp {
    fn drop(&mut self) {
        if self.stats_dirty && !self.bench_mode {
            self.stats.save();
        }
        let _ = self.remote.stop_and_take_snapshot();
        self.server.lock().stop();
    }
}

impl StudioApp {
    pub fn new(cc: &eframe::CreationContext<'_>, launch: LaunchOptions) -> Self {
        let boot = prepare_boot_data(&launch, None);
        #[cfg(windows)]
        {
            Self::from_boot(cc, launch, boot, None)
        }
        #[cfg(not(windows))]
        {
            Self::from_boot(cc, launch, boot)
        }
    }

    pub fn from_boot(
        cc: &eframe::CreationContext<'_>,
        launch: LaunchOptions,
        boot: BootData,
        #[cfg(windows)] splash_handle: Option<crate::splash_sim::win32_host::SplashHandle>,
    ) -> Self {
        let mut prefs = boot.prefs;
        theme::set_chat_typography(prefs.chat_font_size, prefs.chat_line_height_mult);
        theme::apply_theme(&cc.egui_ctx, prefs.theme);
        egui_extras::install_image_loaders(&cc.egui_ctx);

        let rt = boot.rt;
        let telemetry = boot.telemetry;
        let presets = boot.presets;
        let chats = boot.chats;
        let story_folders = boot.story_folders;
        let summaries = boot.summaries;
        let local_models = boot.local_models;
        let quick_rewrite_presets_arc: Arc<[CustomRewritePreset]> =
            Arc::from(prefs.quick_rewrite_presets.as_slice());
        let historical_models = boot.historical_models;
        let stats = boot.stats;
        let fts_index = boot.fts_index;
        let her_state = boot.her_state;
        let home_cache_opt = boot.home_cache;
        let search_cache_opt = boot.search_cache;
        let server = boot.server;
        let detected_backends = boot.detected_backends;
        let recovery_notices = boot.recovery_notices;
        let startup_error = boot.startup_error;
        let now_inst = std::time::Instant::now();

        let (stream_tx, stream_rx) = mpsc::unbounded_channel();
        let (async_tx, async_rx) = mpsc::unbounded_channel();
        let (upd_tx, upd_rx) = mpsc::unbounded_channel();
        let (sum_tx, sum_rx) = mpsc::unbounded_channel();

        let initial_nav = launch.initial_page.unwrap_or(prefs.startup_page);
        if let Some(theme_override) = launch.theme {
            prefs.theme = theme_override;
            theme::set_chat_typography(prefs.chat_font_size, prefs.chat_line_height_mult);
            theme::apply_theme(&cc.egui_ctx, prefs.theme);
        }
        if let Some(scale) = launch.scale_factor {
            cc.egui_ctx.set_pixels_per_point(scale);
        }
        let bench_mode = launch.bench_profile;
        let bench_out = launch.bench_out.clone();
        let screenshot_start = launch
            .screenshot_out
            .as_ref()
            .map(|_| std::time::Instant::now());

        let mut app = Self {
            rt,
            nav: initial_nav,
            show_chats_sidebar: true,
            prefs,
            presets,
            chats,
            local_models,
            quick_rewrite_presets_arc,
            chat_ui: ChatUiState::default(),
            pages_ui: PagesState::new(),
            settings_ui: SettingsUiState::default(),
            telemetry,
            server,
            downloads: Arc::new(Mutex::new(Vec::new())),
            show_downloads_drawer: false,
            next_download_id: 1,
            stream_tx,
            stream_rx,
            async_tx,
            async_rx,
            upd_tx,
            upd_rx,
            active_abort: None,
            next_stream_id: 1,
            active_stream_id: None,
            active_stream_cancel: None,
            active_stream_target: None,
            completed_download_ids: std::collections::HashSet::new(),
            toast: None,
            screenshot_out: launch.screenshot_out,
            screenshot_frames: 0,
            screenshot_settled_frames: 0,
            screenshot_start,
            screenshot_requested: false,
            screenshot_done: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            pending_export_screenshot_frames: 0,
            pending_search_autoselect: false,
            search_request_id: 0,
            search_abort: None,
            home_abort: None,
            story_folders,
            summaries,
            summary_ui: SummaryUiState::default(),
            sidebar_story_ui: SummarySidebarUi::default(),
            show_inline_continuation_ctx: false,
            sum_tx,
            sum_rx,
            summary_abort: None,
            active_chat_gen_flag: Arc::new(AtomicBool::new(false)),
            next_summary_job_id: 1,
            active_summary_chat_id: None,
            historical_models,
            stats,
            stats_confirm_reset: false,
            stats_dirty: false,
            stats_last_tick: now_inst,
            stats_last_activity: now_inst,
            stats_last_saved: now_inst,
            middle_scroll: MiddleScrollState::default(),
            scale_override: launch.scale_factor,
            prev_server_status: ServerStatus::Stopped,
            auto_title_in_flight: std::collections::HashSet::new(),
            prev_nav: initial_nav,
            nav_transition_at: None,
            bench_mode,
            bench_out: bench_out.clone(),
            bench_frame_ms: Vec::with_capacity(128),
            bench_start: bench_out.as_ref().map(|_| now_inst),
            bench_written: false,
            fts_index,
            show_fts_modal: false,
            fts_query: String::new(),
            fts_results: Vec::new(),
            fts_focus_pending: false,
            show_overlord_modal: false,
            overlord_input: String::new(),
            overlord_history: Vec::new(),
            overlord_loading: false,
            overlord_focus_pending: false,
            overlord_abort: None,
            her_state,
            remote: crate::remote::RemoteHandle::default(),
            remote_port_input: "8787".to_string(),
            remote_allow_lan: true,
            remote_enable_ngrok: false,
            remote_error: None,
            #[cfg(windows)]
            splash_handle,
            splash_dismissed_frames: 0,
            startup_error: startup_error.clone(),
        };

        // Restore persisted search query, sort, filters, and cached lists immediately.
        app.pages_ui.search_query = app.prefs.search_query.clone();
        app.pages_ui.search_sort = app.prefs.search_sort.clone();
        app.pages_ui.search_filter_mode =
            SearchFilterMode::from_key(&app.prefs.search_filter_mode);
        app.pages_ui.search_arch_filter = app.prefs.search_arch_filter.clone();
        app.pages_ui.search_quant_filter = app.prefs.search_quant_filter.clone();
        app.pages_ui.selected_repo = app.prefs.search_selected_repo.clone();
        app.pages_ui.files_compat_only = app.prefs.search_files_compat_only;

        if let Some(home_cache) = home_cache_opt {
            app.pages_ui.home_discovery = home_cache;
        }
        if let Some(search_cache) = search_cache_opt
            && launch.search_query.is_none()
            && search_cache.query == app.pages_ui.search_query
        {
            app.pages_ui.repos = search_cache.repos;
        }

        if launch.feature_demo {
            let mut missing_a = HistoricalModelEntry {
                path: "C:\\deleted_models\\Violet-Lotus-12B-Q4_K_M.gguf".into(),
                display_name: "mradermacher / Violet-Lotus-12B-GGUF".into(),
                file_name: "Violet-Lotus-12B-Q4_K_M.gguf".into(),
                arch: "Mistral".into(),
                quant: "Q4_K_M".into(),
                size_bytes: 7_420_000_000,
                last_used_at: 1733200000000,
            };
            missing_a.arch = "Mistral".into();
            let missing_b = HistoricalModelEntry {
                path: "C:\\deleted_models\\Qwen2.5-Coder-7B-Q5_K_M.gguf".into(),
                display_name: "bartowski / Qwen2.5-Coder-7B-Instruct".into(),
                file_name: "Qwen2.5-Coder-7B-Q5_K_M.gguf".into(),
                arch: "Qwen2".into(),
                quant: "Q5_K_M".into(),
                size_bytes: 5_440_000_000,
                last_used_at: 1733100000000,
            };
            app.historical_models.insert(0, missing_b);
            app.historical_models.insert(0, missing_a);

            app.chat_ui.input_text = "She steps quietly onto the lantern gallery while rain sweeps over the bay.\nHer fingers tighten around the warm brass astrolabe.\n\"Wait,\" she breathes, glancing toward the half-open iron hatch.\n\"Someone else arrived before midnight.\"".into();

            {
                let mut dl = app.downloads.lock();
                dl.push(DownloadTask::new(
                    901,
                    "bartowski/Llama-3.2-3B-Instruct-GGUF".into(),
                    "Q4_K_M (2.02 GB)".into(),
                    2_020_000_000,
                    610_000_000,
                    DownloadState::Failed,
                    Some("Connection reset by peer".into()),
                    app.prefs.models_dir.clone(),
                    app.prefs.models_dir.clone(),
                    HfModelFile {
                        label: "Q4_K_M".into(),
                        shard_filenames: vec!["Llama-3.2-3B-Instruct-Q4_K_M.gguf".into()],
                        shard_sizes: vec![2_020_000_000],
                        download_urls: vec!["https://example.invalid/model.gguf".into()],
                        size_bytes: 2_020_000_000,
                        quant: "Q4_K_M".into(),
                        is_mmproj: false,
                        fit_status: FitStatus::FullGpuOffload,
                    },
                ));
                let mut dl2 = DownloadTask::new(
                    902,
                    "unsloth/gemma-3-4b-it-GGUF".into(),
                    "Q4_K_M (2.49 GB)".into(),
                    2_490_000_000,
                    1_590_000_000,
                    DownloadState::Downloading,
                    None,
                    app.prefs.models_dir.clone(),
                    app.prefs.models_dir.clone(),
                    HfModelFile {
                        label: "Q4_K_M".into(),
                        shard_filenames: vec!["gemma-3-4b-it-Q4_K_M.gguf".into()],
                        shard_sizes: vec![2_490_000_000],
                        download_urls: vec!["https://example.invalid/model2.gguf".into()],
                        size_bytes: 2_490_000_000,
                        quant: "Q4_K_M".into(),
                        is_mmproj: false,
                        fit_status: FitStatus::FullGpuOffload,
                    },
                );
                dl2.speed_bps = 18_400_000.0;
                dl.push(dl2);
            }
            app.show_downloads_drawer = launch.open_downloads;

            app.stats = UserStatsMemory::default();
            app.stats.total_active_secs = 44_640; // 12.4 hrs
            app.stats.session_count = 19;
            app.stats.total_summaries_created = 4;
            app.stats.total_downloads_completed = 6;
            app.stats.observe_message_at(
                "Walking into the moonlit tavern while clutching the silver key and whispering carefully.",
                Role::User,
                "Moonlit Tavern",
                true,
                22,
            );
            app.stats.observe_message_at(
                "Whispering softly near the lantern table, keeping the lantern silver glow bright?",
                Role::User,
                "Moonlit Tavern",
                true,
                22,
            );
            app.stats.observe_message_at(
                "\"Stay low beneath the window arch,\" Vane murmured as amber lanternlight spilled over the brass astrolabe and rain drummed against the iron shutter.",
                Role::Assistant,
                "Moonlit Tavern",
                true,
                22,
            );
            app.stats.observe_generation_speed(Some(42.8));
            app.stats.observe_model_load("MN-Violet-Lotus-12B-Q3_K_M");
            app.stats.observe_model_load("gemma-3-4b-it-Q4_K_M");
        }

        if launch.story_demo {
            let mut orig = ChatSession::default();
            orig.id = "demo_orig_1".into();
            orig.title = "Moonlit Observatory Chronicle".into();
            orig.system_prompt = "Write immersive third-person fantasy roleplay.".into();
            orig.load_params.n_ctx = 4096;
            orig.messages = vec![
                ChatMessage {
                    id: 1,
                    role: Role::User,
                    versions: vec![MessageVersion {
                        content: "We climb the flooded stairs toward the lantern room while the tide batters the sea wall below.".into(),
                        reasoning: None,
                        attachments: Vec::new(),
                        tokens_per_sec: None,
                        ttft_secs: None,
                        gen_secs: None,
                        stop_reason: None,
                        created_at: 1733400100000,
                    }],
                    selected_version: 0,
                },
                ChatMessage {
                    id: 2,
                    role: Role::Assistant,
                    versions: vec![MessageVersion {
                        content: "Vane stops with one gloved hand on the rusted iron latch. *fiercely* No lantern burned inside the stairwell, yet salt mist curled along the flagstones as if a draft still answered the rising swell beyond the outer jetty.\n\nGeetanjali: *she* listened carefully to the bronze pendulum slowing behind the oak panelling, counting each ragged beat against the storm. ***Do not* draw yet** until the eastern floodgate seals and the harbor lanterns go dark along the quay.\n\n\"Hold the astrolabe steady,\" Elena murmured, wiping rain from the engraved brass rings before the ink on the chart blurred beyond reading. Even a *single misaligned vernier degree* could scatter their bearings across the reefs.".into(),
                        reasoning: None,
                        attachments: Vec::new(),
                        tokens_per_sec: Some(41.2),
                        ttft_secs: Some(0.28),
                        gen_secs: Some(2.45),
                        stop_reason: Some("stop".into()),
                        created_at: 1733400200000,
                    }],
                    selected_version: 0,
                },
                ChatMessage {
                    id: 3,
                    role: Role::User,
                    versions: vec![MessageVersion {
                        content: "I steady the brass ring against the doorframe and point toward the salt-crusted pressure dial above the lintel.".into(),
                        reasoning: None,
                        attachments: Vec::new(),
                        tokens_per_sec: None,
                        ttft_secs: None,
                        gen_secs: None,
                        stop_reason: None,
                        created_at: 1733400250000,
                    }],
                    selected_version: 0,
                },
                ChatMessage {
                    id: 4,
                    role: Role::Assistant,
                    versions: vec![MessageVersion {
                        content: "Beyond the narrow lancet window, the lighthouse beam swept once across the slate-grey water and vanished behind a squall. Within the vaulted chamber, every gear tooth clicked into place with *quiet, unhurried finality* as the tide locked the lower sluices shut.".into(),
                        reasoning: None,
                        attachments: Vec::new(),
                        tokens_per_sec: Some(42.8),
                        ttft_secs: Some(0.24),
                        gen_secs: Some(1.62),
                        stop_reason: Some("stop".into()),
                        created_at: 1733400300000,
                    }],
                    selected_version: 0,
                },
            ];
            let sum_txt = "### Story Overview\nElena and Captain Vane uncovered the brass cipher beneath the flooded observatory.\n\n### Characters\n- **Elena Rostova**: Analytical archivist with a sprained wrist holding the brass astrolabe.\n- **Captain Vane**: Skeptical mercenary committed to protecting the remaining crew.\n\n### Relationships\nGuarded mutual trust forged after Chamber 3 collapsed.\n\n### Established Facts\n- Eastern floodgate seals automatically at midnight.\n- Vane secretly knows the harbor master bribed the quartermaster.\n\n### Narrative Continuity\nThey reached the wet granite landing outside the lantern room door.\n\n### Writing Style\nThird-person limited past tense; grounded tactile sensory detail.\n\n### CURRENT SCENE — CONTINUATION POINT\nElena stands two steps below Vane clutching the brass astrolabe. Rain lashes the arched slit window. Vane's hand rests on the iron latch; he just warned quietly not to draw first. Elena's immediate choice on entering or signaling is expected next.".to_string();
            let rec = ConversationSummaryRecord {
                summary_id: "demo_sum_1".into(),
                source_chat_id: orig.id.clone(),
                content: sum_txt.clone(),
                version: 1,
                mode: SummaryMode::Balanced,
                target_summary_tokens: None,
                original_token_count: 9420,
                summary_token_count: 218,
                tokenizer_source: "Backend /tokenize".into(),
                created_at: 1733400500000,
                updated_at: 1733400500000,
                destination_chat_ids: vec!["demo_cont_2".into()],
                intermediate_chunk_summaries: vec![
                    SummaryChunkRecord {
                        chunk_index: 0,
                        start_msg_idx: 0,
                        end_msg_idx: 13,
                        input_tokens: 3100,
                        summary_text: "Arrival at observatory; Elena sprains wrist retrieving brass astrolabe.".into(),
                    },
                    SummaryChunkRecord {
                        chunk_index: 1,
                        start_msg_idx: 12,
                        end_msg_idx: 27,
                        input_tokens: 3240,
                        summary_text: "Chamber 3 collapse; Vane discovers quartermaster bribe and climbs to lantern door.".into(),
                    },
                ],
                synthesis_passes: 2,
                completed: true,
                last_error: None,
            };
            orig.latest_summary_id = Some(rec.summary_id.clone());

            let folder = StoryFolder {
                id: "demo_folder_1".into(),
                name: "Moonlit Observatory Saga".into(),
                created_at: 1733400000000,
                collapsed: false,
            };
            orig.story_folder_id = Some(folder.id.clone());

            let mut cont2 = ChatSession::default();
            cont2.id = "demo_cont_2".into();
            cont2.title = "Moonlit Observatory Chronicle (Part 2)".into();
            cont2.created_at = 1733400600000;
            cont2.system_prompt = orig.system_prompt.clone();
            cont2.load_params.n_ctx = 4096;
            cont2.story_folder_id = Some(folder.id.clone());
            cont2.continuation_of = Some(orig.id.clone());
            cont2.continuation_summary_id = Some(rec.summary_id.clone());
            cont2.continuation_context = sum_txt;

            let mut br1 = ChatSession::default();
            br1.id = "demo_branch_1".into();
            br1.title = "Branched from Chamber 3".into();
            br1.created_at = 1733400300000;
            br1.story_folder_id = Some(folder.id.clone());
            br1.branched_from = Some(orig.id.clone());

            let mut sample1 = ChatSession::default();
            sample1.id = "demo_sample_1".into();
            sample1.title = "Harbor Cipher Translation".into();
            sample1.created_at = 1733390000000;

            let mut sample2 = ChatSession::default();
            sample2.id = "demo_sample_2".into();
            sample2.title = "Coastal Tide Tables & Bearings".into();
            sample2.created_at = 1733380000000;

            app.story_folders = vec![folder];
            app.summaries.clear();
            app.summaries.insert(rec.summary_id.clone(), rec);
            app.chats = vec![cont2, br1, orig, sample1, sample2];
            app.prefs.active_chat_id = "demo_orig_1".into();
            if !launch.feature_demo {
                app.stats = UserStatsMemory::default();
                app.stats.total_active_secs = 14_400;
                app.stats.session_count = 7;
                app.stats.total_downloads_completed = 3;
                app.stats.seed_from_chats_once(&app.chats, app.summaries.len());
                app.stats.observe_model_load("MN-Violet-Lotus-12B-Q3_K_M");
            }
        }

        if launch.open_summary {
            let active_id = app.prefs.active_chat_id.clone();
            app.open_summary_modal_for(&active_id, SummaryModalPurpose::SummarizeAndContinue);
        }

        if let Some(query) = launch.search_query {
            app.pages_ui.search_query = query.clone();
            if launch.initial_page.is_none() || launch.initial_page == Some(NavTab::Search) {
                app.pending_search_autoselect = true;
                let sort = app.pages_ui.search_sort.clone();
                app.handle_page_action(PageAction::RunSearch(query, sort));
            }
        } else if !app.pages_ui.search_query.trim().is_empty()
            || !app.pages_ui.repos.is_empty()
        {
            // Background refresh on startup for persisted query without stealing active page.
            let q = app.pages_ui.search_query.clone();
            let s = app.pages_ui.search_sort.clone();
            app.spawn_search_request(q, s);
            if let Some(sel_repo) = app.pages_ui.selected_repo.clone() {
                app.spawn_repo_details_request(sel_repo);
            }
        }

        if launch.bench_profile {
            app.chats = build_synthetic_bench_chats(500, 300);
            app.prefs.active_chat_id = "bench_chat_000".into();
            if launch.initial_page.is_none() {
                app.nav = NavTab::Chat;
            }
            app.show_chats_sidebar = true;
            app.chat_ui.scroll_to_bottom = true;
        }

        // Fetch live under-12B Home discovery models on startup (non-blocking, with cache shown immediately).
        app.spawn_home_discovery_request();
        app.settings_ui.backends = detected_backends;

        let any_llama_installed = app.settings_ui.backends.iter().any(|b| {
            matches!(
                b.target,
                BackendTarget::LlamaCppCuda
                    | BackendTarget::LlamaCppVulkan
                    | BackendTarget::LlamaCppCpu
                    | BackendTarget::LlamaCppCustom
            ) && b.installed
        });
        if !any_llama_installed && !launch.bench_profile && app.screenshot_out.is_none() {
            let gpu_target = detect_gpu_backend_target();
            if let Some(b) = app
                .settings_ui
                .backends
                .iter_mut()
                .find(|b| b.target == gpu_target)
            {
                b.update_busy = true;
                b.update_status = "First-run download...".to_string();
            }
            spawn_first_run_backend_install(
                &app.rt,
                gpu_target,
                Arc::clone(&app.server),
                app.upd_tx.clone(),
            );
            app.set_toast(format!(
                "No llama.cpp backend found — downloading llama-server for {:?}",
                gpu_target
            ));
        }

        let mut init_notices = recovery_notices;
        if let Some(err) = startup_error {
            init_notices.push(err);
        }
        if !init_notices.is_empty() {
            app.set_toast(init_notices.join(" | "));
        }

        app
    }

}

impl eframe::App for StudioApp {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        theme::p().bg_main.to_normalized_gamma_f32()
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        let _ = self.remote.stop_and_take_snapshot();
        self.her_state.shutdown_background();
        self.server.lock().stop();
        let _ = crate::server::clear_hkv_disk_cache();
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let bench_t0 = std::time::Instant::now();
        let ctx = ui.ctx().clone();
        // STRICT PC HIBERNATE LOCK: while Mobile Remote is active, lock out all PC tabs,
        // keyboard shortcuts (`Ctrl+N`/`Ctrl+K`), chrome bars, and modals until explicitly stopped.
        if self.remote.is_running() {
            self.render_mobile_hibernate_lock(ui);
            ctx.request_repaint_after(std::time::Duration::from_millis(400));
            return;
        }
        if self.splash_dismissed_frames < 12 {
            self.splash_dismissed_frames = self.splash_dismissed_frames.saturating_add(1);
            if self.splash_dismissed_frames == 1 {
                #[cfg(windows)]
                if let Some(ref handle) = self.splash_handle {
                    handle.close();
                }
                if self.screenshot_out.is_none() {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(true));
                }
                ctx.request_repaint();
            } else if self.splash_dismissed_frames == 2 {
                #[cfg(windows)]
                {
                    if let Some(handle) = self.splash_handle.take() {
                        handle.join();
                    }
                    if !crate::splash_sim::win32_host::is_current_process_foreground() {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
                    }
                    crate::splash_sim::win32_host::repair_main_window_keyboard_focus();
                }
                if let Some(ref err) = self.startup_error {
                    self.set_toast(err.clone());
                }
                ctx.request_repaint();
            } else {
                #[cfg(windows)]
                crate::splash_sim::win32_host::repair_main_window_keyboard_focus();
            }
        }
        self.process_async_events(&ctx);
        self.drive_middle_mouse_scroll(&ctx, ui.scope_id().with("middle_scroll_reticle"));

        let any_modal_open = self.show_fts_modal
            || self.show_overlord_modal
            || self.summary_ui.open
            || self.show_downloads_drawer;
        self.chat_ui.modal_blocks_typing = any_modal_open;
        if !any_modal_open && ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::N)) {
            self.handle_chat_action(&ctx, ChatAction::NewChat);
            self.nav = NavTab::Chat;
        }
        if ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::K)) {
            self.show_fts_modal = !self.show_fts_modal;
            if self.show_fts_modal {
                self.fts_focus_pending = true;
                if let Some(ref mut idx) = self.fts_index {
                    let _ = idx.sync_chats(&self.chats);
                    let _ = idx.sync_summaries(&self.summaries, &self.chats);
                    self.fts_results = idx.search(&self.fts_query, 40);
                }
            }
        }

        if self.pages_ui.search_debounce_dirty
            && let Some(t) = self.pages_ui.last_search_input_at
        {
            if t.elapsed() >= std::time::Duration::from_millis(400) {
                self.pages_ui.search_debounce_dirty = false;
                let q = self.pages_ui.search_query.clone();
                let s = self.pages_ui.search_sort.clone();
                self.sync_and_save_search_prefs();
                self.spawn_search_request(q, s);
            } else {
                ctx.request_repaint_after(std::time::Duration::from_millis(80));
            }
        }

        if self.pending_export_screenshot_frames > 0 {
            self.pending_export_screenshot_frames -= 1;
            if self.pending_export_screenshot_frames == 0 {
                let idx = self.active_chat_index();
                let default_name = format!("{}.png", self.chats[idx].title.replace(' ', "_"));
                let tx = self.async_tx.clone();
                let wake_ctx = ctx.clone();
                ctx.request_screenshot(move |img| {
                    std::thread::spawn(move || {
                        if let Some(path) = rfd::FileDialog::new()
                            .set_file_name(&default_name)
                            .add_filter("PNG Image", &["png"])
                            .save_file()
                            && image::save_buffer(
                                &path,
                                img.as_raw(),
                                img.width() as u32,
                                img.height() as u32,
                                image::ColorType::Rgba8,
                            )
                            .is_ok()
                        {
                            let _ = tx.send(AsyncMsg::Toast("Saved screenshot PNG".to_string()));
                            wake_ctx.request_repaint();
                        }
                    });
                });
            }
            ctx.request_repaint();
        }

        let mut newly_completed = false;
        let (completed_now, downloading_now) = {
            let g = self.downloads.lock();
            let mut comp = 0usize;
            let mut down = 0usize;
            for d in g.iter() {
                match d.state {
                    DownloadState::Completed => {
                        comp += 1;
                        if self.completed_download_ids.insert(d.id) {
                            newly_completed = true;
                        }
                    }
                    DownloadState::Downloading => down += 1,
                    _ => {}
                }
            }
            (comp, down)
        };
        if newly_completed {
            self.rescan_models();
            self.stats.observe_download_completed();
            self.stats_dirty = true;
            self.set_toast("Download completed — model added to My Models");
        }

        self.tick_passive_stats(&ctx, downloading_now);
        if let Some(scale) = self.scale_override
            && (ctx.pixels_per_point() - scale).abs() > 0.01
        {
            ctx.set_pixels_per_point(scale);
        }
        self.active_chat_gen_flag
            .store(self.active_abort.is_some(), Ordering::Relaxed);
        if self.summary_ui.is_running || downloading_now > 0 {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }

        let tel = self.telemetry.lock().clone();
        self.drive_screenshot_capture(&ctx, tel.ram_total_gb > 0.0);

        let collect_logs = self.nav == NavTab::LocalServer;
        let (srv_status, loaded_path, loaded_name, srv_logs, srv_err, loading_stage) = {
            let g = self.server.lock();
            (
                g.status,
                g.loaded_model_path.clone(),
                g.loaded_model_name.clone(),
                if collect_logs {
                    g.logs.iter().cloned().collect::<Vec<_>>()
                } else {
                    Vec::new()
                },
                g.last_error.clone(),
                g.loading_stage.clone(),
            )
        };
        if self.prev_server_status != srv_status {
            self.prev_server_status = srv_status;
            if srv_status == ServerStatus::Ready && self.screenshot_out.is_none() {
                let idx = self.active_chat_index();
                let chat = &self.chats[idx];
                if !chat.messages.is_empty()
                    && chat.continuation_of.is_none()
                    && (chat.auto_title || looks_like_raw_snippet(&chat.title, &chat.messages))
                {
                    let cid = chat.id.clone();
                    self.maybe_spawn_auto_title(cid);
                }
            }
        }

        if self.prefs.ui_layout_mode == UiLayoutMode::Minimal && self.nav == NavTab::Chat {
            let idx = self.active_chat_index();
            let all_models = Arc::clone(&self.local_models);
            let quick_rewrites = Arc::clone(&self.quick_rewrite_presets_arc);
            let toast_txt = self
                .toast
                .as_ref()
                .filter(|(_, ts)| ts.elapsed().as_secs_f32() < 6.0)
                .map(|(m, _)| m.as_str());
            let min_act = crate::ui_minimal::render_minimal_material_chat(
                ui,
                &mut self.chats,
                idx,
                &self.story_folders,
                &self.summaries,
                &all_models,
                &loaded_path,
                &loaded_name,
                srv_status,
                srv_err.as_deref(),
                loading_stage.as_deref(),
                toast_txt,
                self.active_abort.is_some(),
                self.prefs.render_mode,
                &mut self.chat_ui,
                &quick_rewrites,
            );
            match min_act {
                crate::ui_minimal::MinimalAction::None => {}
                crate::ui_minimal::MinimalAction::Chat(act) => {
                    self.handle_chat_action(&ctx, act);
                }
                crate::ui_minimal::MinimalAction::Navigate(tab) => {
                    self.handle_page_action(PageAction::Navigate(tab));
                }
                crate::ui_minimal::MinimalAction::OpenSearchModal => {
                    self.show_fts_modal = true;
                    self.fts_focus_pending = true;
                    if let Some(ref mut fts) = self.fts_index {
                        let _ = fts.sync_chats(&self.chats);
                        let _ = fts.sync_summaries(&self.summaries, &self.chats);
                        self.fts_results = fts.search(&self.fts_query, 40);
                    }
                }
                crate::ui_minimal::MinimalAction::OpenDownloads => {
                    self.show_downloads_drawer = true;
                }
                crate::ui_minimal::MinimalAction::LoadModel(model) => {
                    self.load_model(model);
                }
                crate::ui_minimal::MinimalAction::UnloadModel => {
                    self.server.lock().stop();
                    self.set_toast("Model unloaded and HorizonKV session cache cleared");
                }
                crate::ui_minimal::MinimalAction::ToggleThinking(enabled) => {
                    let p = if !loaded_path.is_empty() {
                        loaded_path.clone()
                    } else {
                        self.chats[idx].last_model_path.clone()
                    };
                    self.set_model_thinking_enabled(&p, enabled);
                }
                crate::ui_minimal::MinimalAction::SwitchToClassicUi => {
                    self.prefs.ui_layout_mode = UiLayoutMode::Classic;
                    save_preferences(&self.prefs);
                    self.set_toast("Switched back to Classic Studio UI");
                }
            }
        } else {
            self.render_bottom_bar(ui, srv_status, &loaded_name, downloading_now, completed_now);
            self.render_nav_rail(ui);
            self.render_top_chrome(
                ui,
                &tel,
                srv_status,
                &loaded_path,
                &loaded_name,
                loading_stage.as_deref(),
            );
            self.render_workspace_body(
                ui,
                &tel,
                srv_status,
                &loaded_path,
                &loaded_name,
                &srv_logs,
                srv_err.as_deref(),
            );
        }
        self.render_downloads_window(&ctx);
        let (sum_source, sum_saved) = if self.summary_ui.open {
            (
                self.chats
                    .iter()
                    .find(|c| c.id == self.summary_ui.source_chat_id)
                    .cloned(),
                self.summary_ui
                    .summary_id
                    .as_deref()
                    .and_then(|id| self.summaries.get(id))
                    .cloned(),
            )
        } else {
            (None, None)
        };
        let sum_act = render_summary_modal(
            &ctx,
            &mut self.summary_ui,
            sum_source.as_ref(),
            sum_saved.as_ref(),
            &self.chats,
            srv_status == ServerStatus::Ready,
        );
        self.handle_summary_modal_action(sum_act);
        self.drive_token_and_kv_telemetry(srv_status);
        self.render_fts_search_modal(&ctx);
        self.render_overlord_modal(&ctx);

        if let Some(ref bench_path) = self.bench_out.clone() {
            let ms = bench_t0.elapsed().as_secs_f32() * 1000.0;
            self.bench_frame_ms.push(ms);
            let ready_to_write = !self.bench_written
                && self.bench_frame_ms.len() >= 45
                && self
                    .bench_start
                    .is_some_and(|t| t.elapsed() >= std::time::Duration::from_secs(2));
            if ready_to_write {
                self.bench_written = true;
                let mut sorted = self.bench_frame_ms.clone();
                sorted.sort_by(|a, b| a.total_cmp(b));
                let n = sorted.len() as f32;
                let avg = sorted.iter().sum::<f32>() / n.max(1.0);
                let p50 = sorted[sorted.len() / 2];
                let p95 = sorted
                    [((sorted.len() as f32 * 0.95) as usize).min(sorted.len().saturating_sub(1))];
                let max = sorted.last().copied().unwrap_or(0.0);
                let tel = self.telemetry.lock().clone();
                let report = format!(
                    "frames={}\navg_frame_ms={:.3}\np50_frame_ms={:.3}\np95_frame_ms={:.3}\nmax_frame_ms={:.3}\nidle_cpu_percent={:.2}\napp_ram_mb={:.2}\nsys_ram_used_gb={:.2}\nsys_ram_total_gb={:.2}\n",
                    sorted.len(),
                    avg,
                    p50,
                    p95,
                    max,
                    tel.cpu_percent,
                    tel.app_ram_mb,
                    tel.ram_used_gb,
                    tel.ram_total_gb,
                );
                let _ = crate::storage::atomic_write_bytes(
                    std::path::Path::new(bench_path),
                    report.as_bytes(),
                    false,
                );
                if self.screenshot_out.is_none() {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            } else if !self.bench_written {
                ctx.request_repaint();
            }
        }
    }
}

fn build_synthetic_bench_chats(num_chats: usize, active_msgs: usize) -> Vec<ChatSession> {
    let mut chats = Vec::with_capacity(num_chats);
    let base_ts = 1_733_000_000_000_i64;
    for c_idx in 0..num_chats {
        let mut session = ChatSession::default();
        session.id = format!("bench_chat_{c_idx:03}");
        session.title = format!("Synthetic Benchmark Story #{:03}", c_idx + 1);
        session.created_at = base_ts - (c_idx as i64) * 60_000;
        let msg_count = if c_idx == 0 { active_msgs } else { 2 };
        session.messages.reserve(msg_count);
        for m_idx in 0..msg_count {
            let is_user = m_idx % 2 == 0;
            let content = if is_user {
                format!(
                    "Turn {}: We inspect the *chronometer* near bulkhead `SEC-{:02}` while the lantern flickers.",
                    m_idx + 1,
                    (m_idx % 24) + 1
                )
            } else {
                format!(
                    "Turn {}: *quietly* Elena adjusted the brass sextant. **Do not** open the floodgate until `pressure_kpa < 120`.\n\nGeetanjali: *she* listened to the rain beating against the observatory dome across the harbor.",
                    m_idx + 1
                )
            };
            session.messages.push(ChatMessage {
                id: (m_idx + 1) as u64,
                role: if is_user { Role::User } else { Role::Assistant },
                versions: vec![MessageVersion {
                    content,
                    reasoning: None,
                    attachments: Vec::new(),
                    tokens_per_sec: if is_user { None } else { Some(42.0) },
                    ttft_secs: if is_user { None } else { Some(0.25) },
                    gen_secs: if is_user { None } else { Some(1.4) },
                    stop_reason: if is_user { None } else { Some("stop".into()) },
                    created_at: session.created_at + (m_idx as i64) * 1000,
                }],
                selected_version: 0,
            });
        }
        chats.push(session);
    }
    chats
}

impl StudioApp {
    fn maybe_spawn_auto_title(&mut self, chat_id: String) {
        let ready = self.server.lock().status == ServerStatus::Ready;
        if !ready || self.auto_title_in_flight.contains(&chat_id) {
            return;
        }
        let Some(chat) = self.chats.iter().find(|c| c.id == chat_id).cloned() else {
            return;
        };
        if chat.messages.is_empty() {
            return;
        }
        let excerpt: Vec<String> = chat
            .messages
            .iter()
            .take(4)
            .filter_map(|m| {
                let txt = m.current()?.content.trim();
                if txt.is_empty() {
                    return None;
                }
                let role_lbl = match m.role {
                    Role::User => "User",
                    Role::Assistant => "Assistant",
                    Role::System => "System",
                };
                let clip: String = txt.chars().take(280).collect();
                Some(format!("{role_lbl}: {clip}"))
            })
            .collect();
        if excerpt.is_empty() {
            return;
        }

        self.auto_title_in_flight.insert(chat_id.clone());
        let host = crate::server::client_connect_host(&self.prefs.server_host).to_string();
        let port = self.prefs.server_port;
        let tx = self.async_tx.clone();
        self.rt.spawn(async move {
            let url = format!("http://{host}:{port}/v1/chat/completions");
            let body = serde_json::json!({
                "messages": [
                    {
                        "role": "system",
                        "content": "Respond ONLY with a concise, natural 3 to 6 word title summarizing the topic or story of this chat. No quotes, no punctuation at end, no prefix."
                    },
                    {
                        "role": "user",
                        "content": excerpt.join("\n\n")
                    }
                ],
                "stream": false,
                "temperature": 0.2,
                "max_tokens": 24
            });
            let client = reqwest::Client::builder()
                .connect_timeout(std::time::Duration::from_secs(3))
                .timeout(std::time::Duration::from_secs(12))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new());
            if let Ok(resp) = client.post(&url).json(&body).send().await
                && resp.status().is_success()
                && let Ok(val) = resp.json::<serde_json::Value>().await
                && let Some(raw) = val
                    .get("choices")
                    .and_then(|c| c.get(0))
                    .and_then(|c0| c0.get("message"))
                    .and_then(|m| m.get("content"))
                    .and_then(|t| t.as_str())
            {
                let _ = tx.send(AsyncMsg::ChatTitleGenerated {
                    chat_id,
                    title: raw.to_string(),
                });
            }
        });
    }
}

fn smart_fallback_title(raw: &str) -> String {
    let cleaned = raw
        .replace('\n', " ")
        .replace('\r', " ")
        .trim()
        .trim_start_matches(|c: char| matches!(c, '*' | '#' | '>' | '"' | '\'' | '(' | '[' | '.' | ',' | ':' | ';'))
        .trim()
        .to_string();
    if cleaned.is_empty() {
        return "Untitled Chat".to_string();
    }
    let mut out = String::new();
    for word in cleaned.split_whitespace() {
        let next_len = if out.is_empty() {
            word.chars().count()
        } else {
            out.chars().count() + 1 + word.chars().count()
        };
        if next_len > 36 && !out.is_empty() {
            break;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    let trimmed: String = out.chars().take(38).collect();
    let trimmed = trimmed.trim_end_matches(|c: char| matches!(c, ',' | ';' | ':' | '-')).trim();
    if trimmed.is_empty() {
        "Untitled Chat".to_string()
    } else {
        trimmed.to_string()
    }
}

fn looks_like_raw_snippet(title: &str, messages: &[ChatMessage]) -> bool {
    let t = title.trim();
    if t.is_empty() || t == "Untitled Chat" {
        return true;
    }
    if let Some(first_msg) = messages.first().and_then(|m| m.current()) {
        let raw_flat = first_msg.content.replace('\n', " ");
        let raw42: String = raw_flat.chars().take(42).collect();
        let raw40: String = raw_flat.chars().take(40).collect();
        if t == raw42.trim() || t == raw40.trim() {
            return true;
        }
    }
    false
}

fn sanitize_generated_title(raw: &str) -> Option<String> {
    let (_, clean_answer) = crate::server::extract_think_blocks(raw, None);
    let candidate = if clean_answer.trim().is_empty() {
        raw.trim()
    } else {
        clean_answer.trim()
    };
    let line = candidate.lines().next().unwrap_or("").trim();
    let line = line
        .strip_prefix("Title:")
        .or_else(|| line.strip_prefix("title:"))
        .unwrap_or(line)
        .trim();
    let unquoted = line.trim_matches(|c: char| matches!(c, '"' | '\'' | '*' | '`')).trim();
    let collapsed = unquoted.split_whitespace().collect::<Vec<_>>().join(" ");
    let clipped: String = collapsed.chars().take(48).collect();
    if clipped.trim().is_empty() {
        None
    } else {
        Some(clipped.trim().to_string())
    }
}

#[cfg(test)]
mod app_tests {
    use super::*;

    #[test]
    fn title_helpers_avoid_midword_truncation_and_sanitize() {
        assert_eq!(
            smart_fallback_title("Geetanjali and Rohan were walking through the rainy market together"),
            "Geetanjali and Rohan were walking"
        );
        assert_eq!(
            sanitize_generated_title("<think>thinking</think>\n\"Rainy Market Walk\"").as_deref(),
            Some("Rainy Market Walk")
        );
    }
}
