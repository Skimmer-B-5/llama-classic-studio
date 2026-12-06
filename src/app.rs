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
    ServerHandle, ServerStatus, StreamEvent,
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
use crate::system_info::spawn_telemetry_poller;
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
        self.server.lock().stop();
    }
}

impl StudioApp {
    pub fn new(cc: &eframe::CreationContext<'_>, launch: LaunchOptions) -> Self {
        let mut prefs = load_preferences();
        theme::set_chat_typography(prefs.chat_font_size, prefs.chat_line_height_mult);
        theme::apply_theme(&cc.egui_ctx, prefs.theme);
        egui_extras::install_image_loaders(&cc.egui_ctx);

        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");

        let telemetry = Arc::new(Mutex::new(SystemTelemetry::default()));
        spawn_telemetry_poller(Arc::clone(&telemetry));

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

        let local_models: Arc<[LocalModelInfo]> = Arc::from(scan_local_models(
            &prefs.models_dir,
            4096.0,
            7.36,
            &prefs.default_presets_by_model,
        ));
        let quick_rewrite_presets_arc: Arc<[CustomRewritePreset]> =
            Arc::from(prefs.quick_rewrite_presets.as_slice());
        let mut historical_models = load_historical_models();
        let mut hist_changed = false;
        for m in local_models.iter() {
            if !m.is_mmproj
                && !historical_models.iter().any(|h| h.path == m.path)
            {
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
            stats.seed_from_chats_once(&chats, summaries.len());
            stats.backfill_split_from_chats_if_needed(&chats);
            let just_backfilled = !had_split
                && (stats.total_user_words > 0 || stats.total_assistant_words > 0);
            if launch.screenshot_out.is_none() {
                stats.session_count = stats.session_count.saturating_add(1);
                if !was_seeded || just_backfilled {
                    stats.save();
                }
            }
        }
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
            server: Arc::new(Mutex::new(ServerHandle::default())),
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
            fts_index: if bench_mode {
                crate::fts::FtsIndex::open_in_memory().ok()
            } else {
                crate::fts::FtsIndex::open_default().ok()
            },
            show_fts_modal: false,
            fts_query: String::new(),
            fts_results: Vec::new(),
            fts_focus_pending: false,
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

        if let Some(home_cache) = load_home_discovery_cache() {
            app.pages_ui.home_discovery = home_cache;
        }
        if let Some(search_cache) = load_search_cache()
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
        app.refresh_detected_backends();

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

        let recovery_notices = crate::storage::take_recovery_notices();
        if !recovery_notices.is_empty() {
            app.set_toast(recovery_notices.join(" | "));
        }

        app
    }

    fn refresh_detected_backends(&mut self) {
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

    fn handle_settings_action(&mut self, ctx: &egui::Context, action: SettingsAction) {
        match action {
            SettingsAction::None => {}
            SettingsAction::ChangeTheme(kind) => {
                self.prefs.theme = kind;
                if matches!(kind, AppTheme::ClaudeLight | AppTheme::ClaudeDark) {
                    self.prefs.claude_easter_egg_unlocked = true;
                }
                save_preferences(&self.prefs);
                theme::apply_theme(ctx, kind);
                self.set_toast(format!("Theme switched to {}", kind.label()));
            }
            SettingsAction::UnlockClaudeEasterEgg => {
                self.prefs.claude_easter_egg_unlocked = true;
                let next = if self.prefs.theme == AppTheme::ClaudeDark {
                    AppTheme::ClaudeLight
                } else {
                    AppTheme::ClaudeDark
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

    fn sync_and_save_search_prefs(&mut self) {
        self.prefs.search_query = self.pages_ui.search_query.clone();
        self.prefs.search_sort = self.pages_ui.search_sort.clone();
        self.prefs.search_filter_mode = self.pages_ui.search_filter_mode.as_key().to_string();
        self.prefs.search_arch_filter = self.pages_ui.search_arch_filter.clone();
        self.prefs.search_quant_filter = self.pages_ui.search_quant_filter.clone();
        self.prefs.search_selected_repo = self.pages_ui.selected_repo.clone();
        self.prefs.search_files_compat_only = self.pages_ui.files_compat_only;
        save_preferences(&self.prefs);
    }

    fn spawn_search_request(&mut self, query: String, sort: String) {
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

    fn spawn_repo_details_request(&mut self, repo_id: String) {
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

    fn spawn_home_discovery_request(&mut self) {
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

    fn active_chat_index(&self) -> usize {
        self.chats
            .iter()
            .position(|c| c.id == self.prefs.active_chat_id)
            .unwrap_or(0)
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), std::time::Instant::now()));
    }

    fn rescan_models(&mut self) {
        let tel = self.telemetry.lock().clone();
        self.local_models = Arc::from(scan_local_models(
            &self.prefs.models_dir,
            if tel.vram_total_mb > 0.0 { tel.vram_total_mb } else { 4096.0 },
            if tel.ram_total_gb > 0.0 { tel.ram_total_gb } else { 7.36 },
            &self.prefs.default_presets_by_model,
        ));
        self.sync_local_models_to_history();
    }

    fn sync_local_models_to_history(&mut self) {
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

    fn missing_historical_models(&self) -> Vec<HistoricalModelEntry> {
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

    fn load_model(&mut self, model: LocalModelInfo) {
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
        save_chat(&self.chats[idx]);

        let load = self.chats[idx].load_params.clone();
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

    fn open_summary_modal_for(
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

    fn start_summarization_for(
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

    fn handle_summary_modal_action(&mut self, action: SummaryModalAction) {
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

    fn build_story_strip_context(&self, chat: &ChatSession) -> StoryStripContext {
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

    fn process_async_events(&mut self, ctx: &egui::Context) {
        let mut any = false;
        while let Ok(ev) = self.stream_rx.try_recv() {
            any = true;
            match ev {
                StreamEvent::Delta {
                    chat_id,
                    msg_id,
                    content,
                    reasoning,
                } => {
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
                    chat_id,
                    msg_id,
                    tokens_per_sec,
                    ttft_secs,
                    gen_secs,
                    stop_reason,
                } => {
                    self.active_abort = None;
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
                    chat_id,
                    msg_id,
                    message,
                } => {
                    self.active_abort = None;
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
            ctx.request_repaint_after(std::time::Duration::from_millis(400));
        }
    }

    fn handle_chat_action(&mut self, ctx: &egui::Context, action: ChatAction) {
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
                self.prefs.active_chat_id = id;
                save_preferences(&self.prefs);
            }
            ChatAction::DuplicateChat(id) => {
                if let Some(orig) = self.chats.iter().find(|c| c.id == id).cloned() {
                    let mut copy = orig.clone();
                    copy.id = format!("{}", chrono::Utc::now().timestamp_millis());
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
                delete_chat_file(&id);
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
                    branched.id = format!("{}", chrono::Utc::now().timestamp_millis());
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
                let atts = std::mem::take(&mut self.chat_ui.pending_attachments);
                if text.is_empty() && atts.is_empty() {
                    return;
                }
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

                let abort = stream_chat_completion(
                    &self.rt,
                    self.prefs.server_host.clone(),
                    self.prefs.server_port,
                    snapshot,
                    asst_id,
                    false,
                    self.stream_tx.clone(),
                );
                self.active_abort = Some(abort);
            }
            ChatAction::StopGeneration => {
                if let Some(ab) = self.active_abort.take() {
                    ab.abort();
                    let idx = self.active_chat_index();
                    if let Some(last) = self.chats[idx].messages.last_mut()
                        && let Some(ver) = last.current_mut()
                    {
                        ver.stop_reason = Some("cancelled".to_string());
                    }
                    save_chat(&self.chats[idx]);
                }
            }
            ChatAction::ContinueLast => {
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
                    let abort = stream_chat_completion(
                        &self.rt,
                        self.prefs.server_host.clone(),
                        self.prefs.server_port,
                        snapshot,
                        msg_id,
                        true,
                        self.stream_tx.clone(),
                    );
                    self.active_abort = Some(abort);
                }
            }
            ChatAction::RegenerateFrom(msg_id) => {
                let idx = self.active_chat_index();
                if let Err(err) = crate::server::validate_structured_output(
                    self.chats[idx].inference_params.structured_output_mode,
                    &self.chats[idx].inference_params.structured_output_spec,
                ) {
                    self.set_toast(err);
                    return;
                }
                if let Some(pos) = self.chats[idx].messages.iter().position(|m| m.id == msg_id) {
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

                    let abort = stream_chat_completion(
                        &self.rt,
                        self.prefs.server_host.clone(),
                        self.prefs.server_port,
                        snapshot,
                        msg_id,
                        false,
                        self.stream_tx.clone(),
                    );
                    self.active_abort = Some(abort);
                }
            }
            ChatAction::RewriteMessageFromPrompt {
                msg_id,
                instruction,
                preset,
            } => {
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
                let next = if matches!(self.prefs.theme, AppTheme::ClaudeDark | AppTheme::ClaudeLight) {
                    AppTheme::OrchordMidnight
                } else {
                    AppTheme::ClaudeDark
                };
                self.prefs.theme = next;
                save_preferences(&self.prefs);
                theme::apply_theme(ctx, next);
                self.set_toast(format!("Easter Egg: switched to {}", next.label()));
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

    fn handle_page_action(&mut self, action: PageAction) {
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
                let load = self.chats[idx].load_params.clone();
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
                            if let Ok(resp) = client
                                .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
                                .json(&body)
                                .send()
                                .await
                                && let Ok(v) = resp.json::<serde_json::Value>().await
                            {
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

    fn drive_screenshot_capture(&mut self, ctx: &egui::Context, telemetry_ready: bool) {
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

    fn render_bottom_bar(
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
                            && when.elapsed().as_secs() < 6
                        {
                            ui.separator();
                            ui.label(RichText::new(msg).size(11.0).color(theme::p().accent_green));
                        }

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let idx = self.active_chat_index();
                            let lp = &self.chats[idx].load_params;
                            let backend_ok =
                                resolve_backend_exe(lp.backend_kind, &lp.custom_server_path)
                                    .is_some();
                            ui.label(
                                RichText::new(format!(
                                    "{} {}  •  FA: {}  •  KV: {}/{}",
                                    lp.backend_kind.label(),
                                    if backend_ok { "ready" } else { "missing" },
                                    lp.flash_attn.as_cli(),
                                    lp.cache_type_k.as_cli(),
                                    lp.cache_type_v.as_cli()
                                ))
                                .size(11.0)
                                .color(theme::p().text_muted),
                            );
                        });
                    },
                );
            });
    }

    fn render_nav_rail(&mut self, ui: &mut egui::Ui) {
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
                        RichText::new(if theme::is_classic_theme() {
                            "0.2.28"
                        } else {
                            "1.0.0"
                        })
                        .font(theme::stats_font(10.5))
                        .color(theme::p().text_muted),
                    );
                });
            });
    }

    fn render_top_chrome(
        &mut self,
        ui: &mut egui::Ui,
        tel: &SystemTelemetry,
        srv_status: ServerStatus,
        loaded_path: &str,
        loaded_name: &str,
    ) {
        match self.nav {
            NavTab::Home | NavTab::MyModels | NavTab::Settings | NavTab::Stats => {}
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
                        let eject_gap = 10.0;
                        let selector_w =
                            (mid_w - tel_w - tel_gap - eject_w - eject_gap - 16.0).clamp(120.0, 720.0);
                        let cluster_w = tel_w + tel_gap + selector_w + eject_gap + eject_w;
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
    fn render_workspace_body(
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
            let dur = 0.14;
            if dt >= dur {
                self.nav_transition_at = None;
                1.0
            } else {
                let p = (dt / dur).clamp(0.0, 1.0);
                let ease = 1.0 - (1.0 - p).powi(3);
                ui.ctx().request_repaint();
                0.76 + 0.24 * ease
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
                        0.19,
                    );
                    1.0 - (1.0 - lin).powi(3)
                };
                if chats_t > 0.02 {
                    let mut left_panel = egui::Panel::left("chats_list_panel").frame(
                        Frame::new()
                            .fill(theme::p().bg_history)
                            .stroke(Stroke::new(1.0, theme::p().border))
                            .inner_margin(8.0),
                    );
                    if (chats_t - 1.0).abs() < 0.005 {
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
                        if chats_t > 0.14 {
                            let alpha = ((chats_t - 0.14) / 0.86).clamp(0.0, 1.0) * tab_opacity;
                            if alpha < 0.999 {
                                ui.multiply_opacity(alpha);
                            }
                            let active_id = self.prefs.active_chat_id.clone();
                            let act = render_story_chats_sidebar(
                                ui,
                                &mut self.chats,
                                &self.story_folders,
                                &self.summaries,
                                &active_id,
                                &mut self.sidebar_story_ui,
                            );
                            let ctx = ui.ctx().clone();
                            self.handle_chat_action(&ctx, act);
                        }
                    });
                }

                let settings_t = if self.screenshot_out.is_some() {
                    if self.chat_ui.show_settings_panel { 1.0 } else { 0.0 }
                } else {
                    let lin = ctx.animate_bool_with_time(
                        ui.make_persistent_id("anim_settings_sidebar"),
                        self.chat_ui.show_settings_panel,
                        0.19,
                    );
                    1.0 - (1.0 - lin).powi(3)
                };
                if settings_t > 0.02 {
                    let mut right_panel = egui::Panel::right("chat_settings_panel").frame(
                        Frame::new()
                            .fill(theme::p().bg_settings)
                            .stroke(Stroke::new(1.0, theme::p().border))
                            .inner_margin(10.0),
                    );
                    if (settings_t - 1.0).abs() < 0.005 {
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
                        if settings_t > 0.14 {
                            let alpha = ((settings_t - 0.14) / 0.86).clamp(0.0, 1.0) * tab_opacity;
                            if alpha < 0.999 {
                                ui.multiply_opacity(alpha);
                            }
                            let idx = self.active_chat_index();
                            let loaded_model = self
                                .local_models
                                .iter()
                                .find(|m| m.path == loaded_path)
                                .cloned();
                            let presets = Arc::clone(&self.presets);
                            let all_models = Arc::clone(&self.local_models);
                            let act = render_settings_panel(
                                ui,
                                &mut self.chats[idx],
                                &presets,
                                loaded_model.as_ref(),
                                &all_models,
                                &mut self.chat_ui,
                            );
                            let ctx = ui.ctx().clone();
                            self.handle_chat_action(&ctx, act);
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
                            self.stats.save();
                            self.stats_dirty = false;
                            self.set_toast("Reset activity stats & memory");
                        }
                    });
            }
        }
    }

    fn render_downloads_window(&mut self, ctx: &egui::Context) {
        let mut open_dl = self.show_downloads_drawer;
        let mut trigger_rescan = false;
        let mut clear_finished = false;
        let mut pause_ids: Vec<u64> = Vec::new();
        let mut resume_ids: Vec<u64> = Vec::new();
        let mut stop_ids: Vec<u64> = Vec::new();
        let mut remove_ids: Vec<u64> = Vec::new();
        if open_dl {
            egui::Window::new("Model Downloads")
                .open(&mut open_dl)
                .default_size([560.0, 300.0])
                .anchor(egui::Align2::LEFT_BOTTOM, [56.0, -44.0])
                .show(ctx, |ui| {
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
        }
        self.show_downloads_drawer = open_dl;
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

    fn drive_middle_mouse_scroll(&mut self, ctx: &egui::Context, reticle_id: egui::Id) {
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
            return;
        }

        let Some(cur_pos) = ptr_pos else {
            return;
        };
        let dy = cur_pos.y - self.middle_scroll.origin.y;
        let dx = cur_pos.x - self.middle_scroll.origin.x;
        if dy.abs() > 5.0 || dx.abs() > 5.0 {
            self.middle_scroll.dragged = true;
        }

        let deadzone = 6.0;
        let scroll_y = if dy.abs() > deadzone {
            let dist = dy.abs() - deadzone;
            let speed = (dist * 10.0 + dist * dist * 0.05).min(2800.0);
            let dir = if dy < 0.0 { 1.0 } else { -1.0 };
            dir * speed * dt
        } else {
            0.0
        };
        let scroll_x = if dx.abs() > deadzone * 2.0 {
            let dist = dx.abs() - deadzone * 2.0;
            let speed = (dist * 6.0).min(1200.0);
            let dir = if dx < 0.0 { 1.0 } else { -1.0 };
            dir * speed * dt
        } else {
            0.0
        };

        if scroll_y != 0.0 || scroll_x != 0.0 {
            ctx.input_mut(|i| {
                i.smooth_scroll_delta.y += scroll_y;
                i.smooth_scroll_delta.x += scroll_x;
            });
            ctx.set_cursor_icon(egui::CursorIcon::ResizeVertical);
            ctx.request_repaint();
        } else {
            ctx.set_cursor_icon(egui::CursorIcon::AllScroll);
        }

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

    fn tick_passive_stats(&mut self, ctx: &egui::Context, downloading_now: usize) {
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
    fn drive_token_and_kv_telemetry(&mut self, srv_status: ServerStatus) {
        if srv_status != ServerStatus::Ready {
            self.chat_ui.kv_cache_used_tokens = None;
            self.chat_ui.kv_cache_total_tokens = None;
            self.chat_ui.accurate_input_tokens = None;
            self.chat_ui.input_tokenize_dirty_at = None;
            return;
        }
        let now = std::time::Instant::now();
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
                self.rt.spawn(async move {
                    let client = reqwest::Client::new();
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
            self.rt.spawn(async move {
                let client = reqwest::Client::new();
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

    fn render_fts_search_modal(&mut self, ctx: &egui::Context) {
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
}

impl eframe::App for StudioApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let bench_t0 = std::time::Instant::now();
        let ctx = ui.ctx().clone();
        self.process_async_events(&ctx);
        self.drive_middle_mouse_scroll(&ctx, ui.scope_id().with("middle_scroll_reticle"));

        if ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::N)) {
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
        let (srv_status, loaded_path, loaded_name, srv_logs, srv_err) = {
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

        self.render_bottom_bar(ui, srv_status, &loaded_name, downloading_now, completed_now);
        self.render_nav_rail(ui);
        self.render_top_chrome(ui, &tel, srv_status, &loaded_path, &loaded_name);
        self.render_workspace_body(
            ui,
            &tel,
            srv_status,
            &loaded_path,
            &loaded_name,
            &srv_logs,
            srv_err.as_deref(),
        );
        self.render_downloads_window(&ctx);
        let sum_source = self
            .chats
            .iter()
            .find(|c| c.id == self.summary_ui.source_chat_id)
            .cloned();
        let sum_saved = self
            .summary_ui
            .summary_id
            .as_deref()
            .and_then(|id| self.summaries.get(id))
            .cloned();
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
        let host = self.prefs.server_host.clone();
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
