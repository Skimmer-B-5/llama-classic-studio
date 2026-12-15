//! Unified Minimalist 0%-GPU "Her" UI (`NavTab::Her`).
//!
//! Designed for clarity without exposing math/ML jargon:
//! 1. Live & Chat — talk to Her directly + watch her live autonomous reading/writing
//! 2. Auto-Train (8h) — hands-free multi-hour study, self-training, cache cleanup, finished Soul export
//! 3. Identity & Interests — starter templates, custom rules (locked), interest sliders, export/import
//! 4. Memory Caches — separate isolated caches: Core Rules (Locked), Notes & Writings, Web Reading Links

use crate::her::arena::{
    spawn_arena_round_task, spawn_teacher_bootstrap, submit_rank_with_source,
    train_text_ranking_with_replay, ArenaAsyncEvent, ArenaRound,
};
use crate::her::autotrain::{
    format_duration_hms, parse_feed_items, spawn_autotrain_session, AutoTrainConfig,
    AutoTrainEvent, AutoTrainProgress, FinishedIdentityResult,
};
use crate::her::drives::{tick_gauges, DriveGauge, StarterPreset};
use crate::her::forge::{
    ask_model_and_forge_persona, ensure_margaret_thatcher_seeded_once,
    seed_margaret_thatcher_test_persona, ForgeRequest, ForgedPersonaOutcome,
};
use crate::her::memory::{
    familiarity_tier_label, now_unix_secs, AdditionalMemoryRow, AddressMemoryRow, HerMindStore,
    MainMemoryRow, OpinionRow, PersonaRow,
};
use crate::her::nn::SplitMix64;
use crate::her::policy::{build_state_vec, composite_policy_reward, MacroDrive, PolicyForward};
use crate::her::reward_net::STATE_DIM;
use crate::her::runner::{
    rolling_agreement_ratio, run_one_step_async, spawn_autonomous_runner, split_message_for_pacing,
    stream_her_chat_turn, AutonomousLogEntry, ChatTurnContextMeta, GlassBoxSnapshot,
    HerActivityState, RunnerEvent, SharedActivityState,
};
use crate::her::tools::{
    self, CustomScriptTool, HerToolsConfig, McpServerConfig, McpToolInfo, McpTransportKind,
};
use crate::her::web;
use crate::markdown::render_message_body_styled;
use crate::server::{extract_think_blocks, ServerStatus};
use crate::theme;
use crate::types::OutputRenderMode;
use egui::{
    Align, Color32, CornerRadius, Frame, Layout, Margin, RichText, ScrollArea, Sense, Stroke, Vec2,
};
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HerSubView {
    LiveAndChat,
    TrainInstincts,
    SoulAndDrives,
    FourModuleMemory,
}

impl HerSubView {
    pub fn label(self) -> &'static str {
        match self {
            Self::LiveAndChat => "Live & Chat",
            Self::TrainInstincts => "Auto-Train (8h)",
            Self::SoulAndDrives => "Identity & Interests",
            Self::FourModuleMemory => "Memory Caches",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryTabKind {
    MainLocked,
    AdditionalVault,
    Addresses,
    Opinions,
}

#[derive(Debug, Clone)]
pub struct PacedBeat {
    pub deliver_at: std::time::Instant,
    pub chunk: String,
}

#[derive(Debug, Clone)]
pub enum ToolsUiEvent {
    ScriptTestResult {
        script_id: String,
        ok: bool,
        output: String,
    },
    McpDiscovered {
        server_id: String,
        ok: bool,
        tools: Vec<McpToolInfo>,
        message: String,
    },
}

#[derive(Debug, Clone)]
pub enum ForgeUiEvent {
    Completed {
        outcome: ForgedPersonaOutcome,
        auto_start: bool,
    },
    Error(String),
}

#[derive(Debug, Clone)]
pub struct HerChatMsg {
    pub is_user: bool,
    pub is_unsolicited: bool,
    pub text: String,
    pub tps: Option<f32>,
    pub filter_badge: Option<String>,
    pub state_vec: Vec<f32>,
    pub reply_proj: Vec<f32>,
    pub ranked_delta: Option<f32>,
}

pub struct HerUiState {
    pub store: Option<HerMindStore>,
    pub init_error: Option<String>,
    pub subview: HerSubView,

    pub personas: Vec<PersonaRow>,
    pub selected_persona_id: Option<i64>,
    pub main_memories: Vec<MainMemoryRow>,
    pub additional_memories: Vec<AdditionalMemoryRow>,
    pub addresses: Vec<AddressMemoryRow>,
    pub opinions: Vec<OpinionRow>,
    pub total_rankings_count: usize,
    pub policy_forward: Option<PolicyForward>,

    // Live & Chat state
    pub stream_collapsed: bool,
    pub loop_running: bool,
    pub stop_flag: Arc<AtomicBool>,
    pub preempt_flag: Arc<AtomicBool>,
    pub step_now_flag: Arc<AtomicBool>,
    pub shared_activity: SharedActivityState,
    pub runner_abort: Option<tokio::task::AbortHandle>,
    pub runner_tx: mpsc::UnboundedSender<RunnerEvent>,
    pub runner_rx: mpsc::UnboundedReceiver<RunnerEvent>,
    pub activity_logs: Vec<AutonomousLogEntry>,
    pub chat_messages: Vec<HerChatMsg>,
    pub chat_input: String,
    pub chat_streaming: bool,
    pub chat_abort: Option<tokio::task::AbortHandle>,
    pub current_focus: Option<String>,

    // Automated Long-Run Trainer (default 8h)
    pub autotrain_hours: f32,
    pub autotrain_pace_secs: u64,
    pub autotrain_topics_input: String,
    pub autotrain_urls_input: String,
    pub autotrain_allow_web: bool,
    pub autotrain_running: bool,
    pub autotrain_paused: bool,
    pub autotrain_stop: Arc<AtomicBool>,
    pub autotrain_paused_flag: Arc<AtomicBool>,
    pub autotrain_finish_now: Arc<AtomicBool>,
    pub autotrain_abort: Option<tokio::task::AbortHandle>,
    pub autotrain_tx: mpsc::UnboundedSender<AutoTrainEvent>,
    pub autotrain_rx: mpsc::UnboundedReceiver<AutoTrainEvent>,
    pub autotrain_progress: AutoTrainProgress,
    pub autotrain_finished: Option<FinishedIdentityResult>,
    pub show_manual_coaching: bool,

    // Manual Instinct Coaching (optional quick 1-4 trainer)
    pub arena_round: Option<ArenaRound>,
    pub arena_loading: bool,
    pub bootstrap_running: bool,
    pub bootstrap_progress: (usize, usize),
    pub bootstrap_stop: Arc<AtomicBool>,
    pub bootstrap_abort: Option<tokio::task::AbortHandle>,
    pub arena_tx: mpsc::UnboundedSender<ArenaAsyncEvent>,
    pub arena_rx: mpsc::UnboundedReceiver<ArenaAsyncEvent>,

    // Identity & Interests state
    pub custom_name: String,
    pub custom_axiom: String,
    pub new_main_kind: String,
    pub new_main_content: String,
    pub unlocked_main_ids: HashSet<i64>,
    pub main_drafts: std::collections::HashMap<i64, String>,
    pub new_gauge_name: String,
    pub new_gauge_kw: String,

    // Memory Caches state
    pub memory_tab: MemoryTabKind,
    pub selected_vault_id: Option<i64>,
    pub selected_vault_body: String,

    // Web, Custom Scripts & MCP Servers state
    pub tools_config: HerToolsConfig,
    pub tools_tx: mpsc::UnboundedSender<ToolsUiEvent>,
    pub tools_rx: mpsc::UnboundedReceiver<ToolsUiEvent>,
    pub show_tools_panel: bool,
    pub tools_status_log: String,
    pub new_script_name: String,
    pub new_script_cmd: String,
    pub new_script_args: String,
    pub new_script_kw: String,
    pub new_mcp_name: String,
    pub new_mcp_is_http: bool,
    pub new_mcp_endpoint: String,
    pub new_mcp_args: String,
    pub new_mcp_token: String,

    // Custom Person Forge & Filter Above Model
    pub forge_name_input: String,
    pub forge_features_input: String,
    pub forge_loading: bool,
    pub last_forge_outcome: Option<ForgedPersonaOutcome>,
    pub pending_forge_autostart: Option<(i64, AutoTrainConfig)>,
    pub forge_tx: mpsc::UnboundedSender<ForgeUiEvent>,
    pub forge_rx: mpsc::UnboundedReceiver<ForgeUiEvent>,
    pub persona_filter_enabled: bool,

    // Step 3-5 Continuity, Glass-Box & Natural Pacing
    pub show_glass_box: bool,
    pub glass_box: Option<GlassBoxSnapshot>,
    pub pending_repair_note: Option<String>,
    pub agreement_samples: Vec<f32>,
    pub natural_pacing_enabled: bool,
    pub paced_beats_queue: Vec<PacedBeat>,
    pub live_activity_label: String,

    pub status_banner: Option<String>,
    pub last_gauge_tick_ui: std::time::Instant,
}

impl HerUiState {
    pub fn new(store_res: Result<HerMindStore, String>) -> Self {
        let (runner_tx, runner_rx) = mpsc::unbounded_channel();
        let (arena_tx, arena_rx) = mpsc::unbounded_channel();
        let (autotrain_tx, autotrain_rx) = mpsc::unbounded_channel();
        let (tools_tx, tools_rx) = mpsc::unbounded_channel();
        let (forge_tx, forge_rx) = mpsc::unbounded_channel();
        let (store, init_error) = match store_res {
            Ok(s) => (Some(s), None),
            Err(e) => (None, Some(e)),
        };

        let mut st = Self {
            store,
            init_error,
            subview: HerSubView::LiveAndChat,
            personas: Vec::new(),
            selected_persona_id: None,
            main_memories: Vec::new(),
            additional_memories: Vec::new(),
            addresses: Vec::new(),
            opinions: Vec::new(),
            total_rankings_count: 0,
            policy_forward: None,
            stream_collapsed: false,
            loop_running: false,
            stop_flag: Arc::new(AtomicBool::new(false)),
            preempt_flag: Arc::new(AtomicBool::new(false)),
            step_now_flag: Arc::new(AtomicBool::new(false)),
            shared_activity: Arc::new(parking_lot::Mutex::new(HerActivityState::Idle)),
            runner_abort: None,
            runner_tx,
            runner_rx,
            activity_logs: Vec::new(),
            chat_messages: Vec::new(),
            chat_input: String::new(),
            chat_streaming: false,
            chat_abort: None,
            current_focus: None,
            autotrain_hours: 8.0,
            autotrain_pace_secs: 10,
            autotrain_topics_input: String::new(),
            autotrain_urls_input: String::new(),
            autotrain_allow_web: true,
            autotrain_running: false,
            autotrain_paused: false,
            autotrain_stop: Arc::new(AtomicBool::new(false)),
            autotrain_paused_flag: Arc::new(AtomicBool::new(false)),
            autotrain_finish_now: Arc::new(AtomicBool::new(false)),
            autotrain_abort: None,
            autotrain_tx,
            autotrain_rx,
            autotrain_progress: AutoTrainProgress::default(),
            autotrain_finished: None,
            show_manual_coaching: false,
            arena_round: None,
            arena_loading: false,
            bootstrap_running: false,
            bootstrap_progress: (0, 0),
            bootstrap_stop: Arc::new(AtomicBool::new(false)),
            bootstrap_abort: None,
            arena_tx,
            arena_rx,
            custom_name: String::new(),
            custom_axiom: String::new(),
            new_main_kind: "rule".to_string(),
            new_main_content: String::new(),
            unlocked_main_ids: HashSet::new(),
            main_drafts: std::collections::HashMap::new(),
            new_gauge_name: String::new(),
            new_gauge_kw: String::new(),
            memory_tab: MemoryTabKind::MainLocked,
            selected_vault_id: None,
            selected_vault_body: String::new(),
            tools_config: tools::load_tools_config(),
            tools_tx,
            tools_rx,
            show_tools_panel: true,
            tools_status_log: String::new(),
            new_script_name: String::new(),
            new_script_cmd: "python".to_string(),
            new_script_args: "path/to/scraper.py --query \"{query}\" --url \"{url}\"".to_string(),
            new_script_kw: "*".to_string(),
            new_mcp_name: String::new(),
            new_mcp_is_http: false,
            new_mcp_endpoint: "npx".to_string(),
            new_mcp_args: "-y @modelcontextprotocol/server-fetch".to_string(),
            new_mcp_token: String::new(),
            forge_name_input: String::new(),
            forge_features_input: String::new(),
            forge_loading: false,
            last_forge_outcome: None,
            pending_forge_autostart: None,
            forge_tx,
            forge_rx,
            persona_filter_enabled: true,
            show_glass_box: false,
            glass_box: None,
            pending_repair_note: None,
            agreement_samples: Vec::new(),
            natural_pacing_enabled: true,
            paced_beats_queue: Vec::new(),
            live_activity_label: "idle".to_string(),
            status_banner: None,
            last_gauge_tick_ui: std::time::Instant::now(),
        };
        if let Some(ref s) = st.store
            && let Some(tid) = ensure_margaret_thatcher_seeded_once(s)
        {
            st.selected_persona_id = Some(tid);
            st.status_banner = Some(
                "Ready with Margaret Thatcher (test) + open Person Forge for creating anyone."
                    .to_string(),
            );
        }
        st.refresh_all();
        st
    }

    pub fn shutdown_background(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.runner_abort.take() {
            h.abort();
        }
        if let Some(h) = self.chat_abort.take() {
            h.abort();
        }
        self.bootstrap_stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.bootstrap_abort.take() {
            h.abort();
        }
        self.autotrain_stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.autotrain_abort.take() {
            h.abort();
        }
        self.loop_running = false;
        self.chat_streaming = false;
        self.bootstrap_running = false;
        self.autotrain_running = false;
        self.autotrain_paused = false;
    }

    pub fn stop_idle_runner_only(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.runner_abort.take() {
            h.abort();
        }
        self.loop_running = false;
    }

    pub fn active_persona(&self) -> Option<&PersonaRow> {
        let pid = self.selected_persona_id?;
        self.personas.iter().find(|p| p.id == pid)
    }

    pub fn refresh_all(&mut self) {
        let Some(ref store) = self.store else {
            return;
        };
        if let Ok(list) = store.list_personas() {
            self.personas = list;
        }
        if self.selected_persona_id.is_none()
            || !self
                .personas
                .iter()
                .any(|p| Some(p.id) == self.selected_persona_id)
        {
            self.selected_persona_id = self.personas.first().map(|p| p.id);
        }
        self.refresh_selected();
    }

    pub fn refresh_selected(&mut self) {
        let Some(ref store) = self.store else {
            return;
        };
        let Some(pid) = self.selected_persona_id else {
            self.main_memories.clear();
            self.additional_memories.clear();
            self.addresses.clear();
            self.opinions.clear();
            self.total_rankings_count = 0;
            self.policy_forward = None;
            return;
        };
        if let Ok(Some(fresh)) = store.get_persona(pid) {
            if let Some(slot) = self.personas.iter_mut().find(|p| p.id == pid) {
                *slot = fresh.clone();
            }
            let spine = store
                .main_memory_spine_proj(pid)
                .unwrap_or_else(|_| vec![0.0; 64]);
            let recent5 = store.recent_action_projs(pid, 5).unwrap_or_default();
            let s = build_state_vec(
                &spine,
                &recent5,
                &fresh.gauges,
                fresh.charnet.boredom_ratio,
                1.0,
            );
            self.policy_forward = Some(fresh.charnet.policy.forward(&s));
        }
        self.main_memories = store.list_main_memory(pid).unwrap_or_default();
        self.additional_memories = store.list_additional_memories(pid, None, 200).unwrap_or_default();
        self.addresses = store.list_addresses(pid, 200).unwrap_or_default();
        self.opinions = store.list_opinions(pid, 120).unwrap_or_default();
        self.total_rankings_count = store.count_rankings(pid);
        if let Some(vid) = self.selected_vault_id {
            if let Some(art) = self.additional_memories.iter().find(|a| a.id == vid) {
                if !art.vault_path.is_empty() {
                    self.selected_vault_body =
                        std::fs::read_to_string(&art.vault_path).unwrap_or_default();
                } else {
                    self.selected_vault_body = art.content.clone();
                }
            }
        }
    }

    pub fn poll_background(&mut self, ctx: &egui::Context) {
        let mut need_refresh = false;

        while let Ok(ev) = self.runner_rx.try_recv() {
            match ev {
                RunnerEvent::TickCompleted(entry) => {
                    self.current_focus = Some(entry.executed_summary.clone());
                    self.status_banner = Some(format!(
                        "{}: {}",
                        friendly_drive_name(entry.drive),
                        entry.executed_summary,
                    ));
                    self.activity_logs.insert(0, entry);
                    if self.activity_logs.len() > 60 {
                        self.activity_logs.truncate(60);
                    }
                    need_refresh = true;
                    ctx.request_repaint();
                }
                RunnerEvent::UnsolicitedMessage(msg) => {
                    let (sv, proj) = if let (Some(store), Some(pid)) = (&self.store, self.selected_persona_id) {
                        let spine = store.main_memory_spine_proj(pid).unwrap_or_else(|_| vec![0.0; 64]);
                        let recent5 = store.recent_action_projs(pid, 5).unwrap_or_default();
                        let g = self
                            .active_persona()
                            .map(|p| p.gauges.clone())
                            .unwrap_or_default();
                        let svec = build_state_vec(&spine, &recent5, &g, 0.3, 1.0);
                        let (_, rproj) = store.embed_and_project(&msg);
                        (svec.to_vec(), rproj)
                    } else {
                        (Vec::new(), Vec::new())
                    };
                    self.chat_messages.push(HerChatMsg {
                        is_user: false,
                        is_unsolicited: true,
                        text: msg,
                        tps: None,
                        filter_badge: None,
                        state_vec: sv,
                        reply_proj: proj,
                        ranked_delta: None,
                    });
                    need_refresh = true;
                    ctx.request_repaint();
                }
                RunnerEvent::LookupNotice(note) => {
                    self.current_focus = Some(note.clone());
                    self.status_banner = Some(note);
                    ctx.request_repaint();
                }
                RunnerEvent::ActivityChanged(st) => {
                    self.live_activity_label = st.label();
                    ctx.request_repaint();
                }
                RunnerEvent::GlassBox(gb) => {
                    self.glass_box = Some(gb);
                    ctx.request_repaint();
                }
                RunnerEvent::ClearRepairNote => {
                    self.pending_repair_note = None;
                }
                RunnerEvent::AgreementSample(sample) => {
                    self.agreement_samples.push(sample);
                    if self.agreement_samples.len() > 20 {
                        let excess = self.agreement_samples.len() - 20;
                        self.agreement_samples.drain(..excess);
                    }
                }
                RunnerEvent::FilterDecision {
                    chosen_stance,
                    score,
                    candidate_count,
                } => {
                    if let Some(last) = self.chat_messages.last_mut()
                        && !last.is_user
                    {
                        last.filter_badge = Some(format!(
                            "Filter: {} ({} drafts, {:+.2})",
                            chosen_stance, candidate_count, score
                        ));
                    }
                    ctx.request_repaint();
                }
                RunnerEvent::ChatDelta(tok) => {
                    if !self.natural_pacing_enabled
                        && let Some(last) = self.chat_messages.last_mut()
                        && !last.is_user
                    {
                        last.text.push_str(&tok);
                    } else if self.natural_pacing_enabled
                        && let Some(last) = self.chat_messages.last_mut()
                        && !last.is_user
                    {
                        last.text.push_str(&tok);
                    }
                    ctx.request_repaint();
                }
                RunnerEvent::ChatDone {
                    tps,
                    state_vec,
                    reply_proj,
                } => {
                    if let Some(last) = self.chat_messages.last_mut()
                        && !last.is_user
                    {
                        last.tps = tps;
                        last.state_vec = state_vec;
                        last.reply_proj = reply_proj;
                        if self.natural_pacing_enabled {
                            let beats = split_message_for_pacing(&last.text);
                            if beats.len() >= 2 {
                                last.text = beats[0].clone();
                                let now_i = std::time::Instant::now();
                                self.paced_beats_queue.clear();
                                for (idx, chunk) in beats.into_iter().skip(1).enumerate() {
                                    self.paced_beats_queue.push(PacedBeat {
                                        deliver_at: now_i
                                            + std::time::Duration::from_millis(550 * (idx as u64 + 1)),
                                        chunk,
                                    });
                                }
                            }
                        }
                    }
                    self.chat_streaming = false;
                    self.chat_abort = None;
                    self.preempt_flag.store(false, Ordering::Release);
                    need_refresh = true;
                    ctx.request_repaint();
                }
                RunnerEvent::Error(err) => {
                    if self.chat_streaming {
                        if let Some(last) = self.chat_messages.last_mut()
                            && !last.is_user
                            && last.text.is_empty()
                        {
                            last.text = format!("[Model message error: {err}]");
                        }
                        self.chat_streaming = false;
                        self.chat_abort = None;
                        self.preempt_flag.store(false, Ordering::Release);
                    }
                    self.status_banner = Some(err);
                    ctx.request_repaint();
                }
            }
        }

        while let Ok(ev) = self.arena_rx.try_recv() {
            match ev {
                ArenaAsyncEvent::RoundReady(round) => {
                    self.arena_round = Some(round);
                    self.arena_loading = false;
                    ctx.request_repaint();
                }
                ArenaAsyncEvent::BootstrapProgress {
                    done,
                    total,
                    last_note,
                } => {
                    self.bootstrap_progress = (done, total);
                    self.status_banner = Some(format!("Auto-practice {done}/{total}: {last_note}"));
                    need_refresh = true;
                    ctx.request_repaint();
                }
                ArenaAsyncEvent::BootstrapDone { completed } => {
                    self.bootstrap_running = false;
                    self.bootstrap_abort = None;
                    self.status_banner =
                        Some(format!("Finished {completed} self-practice rounds"));
                    need_refresh = true;
                    ctx.request_repaint();
                }
                ArenaAsyncEvent::Error(err) => {
                    self.arena_loading = false;
                    self.bootstrap_running = false;
                    self.bootstrap_abort = None;
                    self.status_banner = Some(err);
                    ctx.request_repaint();
                }
            }
        }

        while let Ok(ev) = self.autotrain_rx.try_recv() {
            match ev {
                AutoTrainEvent::Progress(p) => {
                    if p.cycles_completed != self.autotrain_progress.cycles_completed
                        || p.urls_read != self.autotrain_progress.urls_read
                        || p.notes_written != self.autotrain_progress.notes_written
                        || p.instinct_steps != self.autotrain_progress.instinct_steps
                        || p.caches_cleaned != self.autotrain_progress.caches_cleaned
                    {
                        need_refresh = true;
                    }
                    self.autotrain_progress = p;
                    ctx.request_repaint();
                }
                AutoTrainEvent::Completed { result, progress } => {
                    self.autotrain_running = false;
                    self.autotrain_paused = false;
                    self.autotrain_abort = None;
                    self.autotrain_progress = progress;
                    self.status_banner = Some(result.summary.clone());
                    self.autotrain_finished = Some(result);
                    need_refresh = true;
                    ctx.request_repaint();
                }
                AutoTrainEvent::Stopped { progress } => {
                    self.autotrain_running = false;
                    self.autotrain_paused = false;
                    self.autotrain_abort = None;
                    self.autotrain_progress = progress;
                    self.status_banner = Some("Auto-training stopped".to_string());
                    need_refresh = true;
                    ctx.request_repaint();
                }
                AutoTrainEvent::Error(e) => {
                    self.autotrain_running = false;
                    self.autotrain_paused = false;
                    self.autotrain_abort = None;
                    self.status_banner = Some(e);
                    ctx.request_repaint();
                }
            }
        }

        while let Ok(tev) = self.tools_rx.try_recv() {
            match tev {
                ToolsUiEvent::ScriptTestResult {
                    script_id,
                    ok,
                    output,
                } => {
                    if let Some(s) = self
                        .tools_config
                        .custom_scripts
                        .iter_mut()
                        .find(|s| s.id == script_id)
                    {
                        s.last_status = if ok {
                            "OK".to_string()
                        } else {
                            "Error".to_string()
                        };
                    }
                    let _ = tools::save_tools_config(&self.tools_config);
                    self.tools_status_log = output;
                    ctx.request_repaint();
                }
                ToolsUiEvent::McpDiscovered {
                    server_id,
                    ok,
                    tools: discovered,
                    message,
                } => {
                    if let Some(m) = self
                        .tools_config
                        .mcp_servers
                        .iter_mut()
                        .find(|m| m.id == server_id)
                    {
                        if ok {
                            m.discovered_tools = discovered;
                        }
                        m.last_status = if ok {
                            format!("{} tools ready", m.discovered_tools.len())
                        } else {
                            "Connect failed".to_string()
                        };
                    }
                    let _ = tools::save_tools_config(&self.tools_config);
                    self.tools_status_log = message;
                    ctx.request_repaint();
                }
            }
        }

        while let Ok(fev) = self.forge_rx.try_recv() {
            match fev {
                ForgeUiEvent::Completed {
                    outcome,
                    auto_start,
                } => {
                    self.forge_loading = false;
                    self.shutdown_background();
                    self.selected_persona_id = Some(outcome.persona.id);
                    self.activity_logs.clear();
                    self.chat_messages.clear();
                    self.arena_round = None;
                    self.autotrain_finished = None;
                    self.autotrain_progress = AutoTrainProgress::default();

                    let mut combined_topics = outcome.blueprint.search_queries.clone();
                    for t in &outcome.blueprint.fond_of_topics {
                        if !combined_topics.iter().any(|x| x.eq_ignore_ascii_case(t)) {
                            combined_topics.push(t.clone());
                        }
                    }
                    self.autotrain_topics_input = combined_topics.join("\n");
                    self.status_banner = Some(outcome.summary.clone());

                    if auto_start {
                        self.pending_forge_autostart = Some((
                            outcome.persona.id,
                            AutoTrainConfig {
                                target_hours: self.autotrain_hours,
                                pace_secs: self.autotrain_pace_secs,
                                feed_topics: combined_topics,
                                seed_urls: parse_feed_items(&self.autotrain_urls_input),
                                enable_web_exploration: true,
                                checkpoint_every_cycles: 10,
                            },
                        ));
                    }
                    self.last_forge_outcome = Some(outcome);
                    need_refresh = true;
                    ctx.request_repaint();
                }
                ForgeUiEvent::Error(e) => {
                    self.forge_loading = false;
                    self.status_banner = Some(format!("Person forge notice: {e}"));
                    ctx.request_repaint();
                }
            }
        }

        // Gentle CPU-only interest meter tick every 15s while open
        if self.last_gauge_tick_ui.elapsed().as_secs() >= 15 {
            let elapsed = self.last_gauge_tick_ui.elapsed().as_secs_f32();
            self.last_gauge_tick_ui = std::time::Instant::now();
            if let (Some(store), Some(mut p)) = (&self.store, self.active_persona().cloned()) {
                tick_gauges(&mut p.gauges, elapsed);
                let _ = store.save_persona_state(p.id, None, &p.gauges, &p.charnet);
                need_refresh = true;
            }
        }

        if need_refresh {
            self.refresh_selected();
        }
    }
}

fn friendly_drive_name(d: MacroDrive) -> &'static str {
    match d {
        MacroDrive::BrowseNew => "Search & Read Web",
        MacroDrive::DeepenPointer => "Revisit Saved Link",
        MacroDrive::WriteArtifact => "Write Note or Essay",
        MacroDrive::SelfReflect => "Connect Ideas Silently",
        MacroDrive::ContactUser => "Message You",
        MacroDrive::Rest => "Quiet Rest",
    }
}

pub fn render_her_view(
    ui: &mut egui::Ui,
    state: &mut HerUiState,
    rt: &tokio::runtime::Runtime,
    host: &str,
    port: u16,
    srv_status: ServerStatus,
    loaded_model_name: &str,
) {
    let ctx = ui.ctx().clone();
    state.poll_background(&ctx);

    // Sync shared live HerActivityState label and drain sequential natural pacing beats
    {
        let st_lbl = state.shared_activity.lock().label();
        if st_lbl != "idle" || state.autotrain_running || state.loop_running {
            state.live_activity_label = st_lbl;
        } else {
            state.live_activity_label = "idle".to_string();
        }
    }
    if !state.paced_beats_queue.is_empty() {
        let now_i = std::time::Instant::now();
        while let Some(front) = state.paced_beats_queue.first() {
            if now_i >= front.deliver_at {
                let beat = state.paced_beats_queue.remove(0);
                if let Some(last) = state.chat_messages.last_mut()
                    && !last.is_user
                {
                    if !last.text.is_empty() {
                        last.text.push_str("\n\n");
                    }
                    last.text.push_str(&beat.chunk);
                }
            } else {
                break;
            }
        }
        ctx.request_repaint_after(std::time::Duration::from_millis(120));
    }

    if let Some((forge_pid, cfg)) = state.pending_forge_autostart.take()
        && let Some(store) = state.store.clone()
        && srv_status == ServerStatus::Ready
    {
        state.stop_idle_runner_only();
        state.autotrain_finished = None;
        state.autotrain_stop.store(false, Ordering::Release);
        state.autotrain_paused_flag.store(false, Ordering::Release);
        state.autotrain_finish_now.store(false, Ordering::Release);
        state.autotrain_paused = false;
        state.autotrain_running = true;
        state.autotrain_abort = Some(spawn_autotrain_session(
            rt,
            store,
            forge_pid,
            cfg,
            host.to_string(),
            port,
            Arc::clone(&state.autotrain_stop),
            Arc::clone(&state.autotrain_paused_flag),
            Arc::clone(&state.preempt_flag),
            Arc::clone(&state.autotrain_finish_now),
            Arc::clone(&state.shared_activity),
            state.autotrain_tx.clone(),
        ));
    }
    if state.chat_streaming || state.arena_loading || state.bootstrap_running || state.forge_loading {
        ctx.request_repaint_after(std::time::Duration::from_millis(90));
    } else if state.autotrain_running {
        ctx.request_repaint_after(std::time::Duration::from_millis(450));
    }

    let p = theme::p();
    Frame::new()
        .fill(p.bg_main)
        .inner_margin(Margin::symmetric(18, 14))
        .show(ui, |ui| {
            render_header(ui, state, srv_status, loaded_model_name);
            ui.add_space(10.0);

            if let Some(ref err) = state.init_error {
                Frame::new()
                    .fill(p.accent_red_bg)
                    .stroke(Stroke::new(1.0, p.accent_red))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(12.0)
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(format!("Her memory database unavailable: {err}"))
                                .color(p.text_primary),
                        );
                    });
                return;
            }

            if state.personas.is_empty() {
                render_onboarding_starter(ui, state);
                return;
            }

            match state.subview {
                HerSubView::LiveAndChat => {
                    render_live_and_chat(ui, state, rt, host, port, srv_status, loaded_model_name);
                }
                HerSubView::TrainInstincts => {
                    render_autotrain_and_coach(ui, state, rt, host, port, srv_status);
                }
                HerSubView::SoulAndDrives => {
                    render_soul_and_drives(ui, state);
                }
                HerSubView::FourModuleMemory => {
                    render_four_module_memory(ui, state);
                }
            }
        });
}

fn render_header(
    ui: &mut egui::Ui,
    state: &mut HerUiState,
    srv_status: ServerStatus,
    loaded_model_name: &str,
) {
    let p = theme::p();
    Frame::new()
        .fill(p.bg_panel)
        .stroke(Stroke::new(1.0, p.border))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(14, 10))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                ui.label(
                    RichText::new("Her")
                        .font(theme::display_font(18.0))
                        .color(p.heading_fg),
                );

                let sel_name = state
                    .active_persona()
                    .map(|pr| pr.name.clone())
                    .unwrap_or_else(|| "Select Identity".to_string());
                let mut switch_to: Option<i64> = None;
                egui::ComboBox::from_id_salt("her_persona_picker")
                    .selected_text(sel_name)
                    .width(156.0)
                    .show_ui(ui, |ui| {
                        for pr in &state.personas {
                            if ui
                                .selectable_label(Some(pr.id) == state.selected_persona_id, &pr.name)
                                .clicked()
                            {
                                switch_to = Some(pr.id);
                            }
                        }
                    });
                if let Some(new_id) = switch_to
                    && Some(new_id) != state.selected_persona_id
                {
                    state.shutdown_background();
                    if let Some(ref store) = state.store {
                        let _ = store.set_active_persona(new_id);
                    }
                    state.selected_persona_id = Some(new_id);
                    state.activity_logs.clear();
                    state.chat_messages.clear();
                    state.arena_round = None;
                    state.autotrain_finished = None;
                    state.autotrain_progress = AutoTrainProgress::default();
                    state.unlocked_main_ids.clear();
                    state.main_drafts.clear();
                    state.refresh_selected();
                }

                ui.separator();

                for tab in [
                    HerSubView::LiveAndChat,
                    HerSubView::TrainInstincts,
                    HerSubView::SoulAndDrives,
                    HerSubView::FourModuleMemory,
                ] {
                    if theme::segmented_button(ui, tab.label(), state.subview == tab).clicked() {
                        state.subview = tab;
                    }
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let (badge, bg, fg) = match srv_status {
                        ServerStatus::Ready => (
                            if loaded_model_name.trim().is_empty() {
                                "Model Ready".to_string()
                            } else {
                                format!("Model: {}", loaded_model_name)
                            },
                            p.accent_green_bg,
                            p.accent_green,
                        ),
                        ServerStatus::Starting => (
                            "Model Starting...".to_string(),
                            p.accent_amber_bg,
                            p.accent_amber_fg,
                        ),
                        _ => (
                            "No Model Loaded (Load in Chat or Local Server)".to_string(),
                            p.tag_bg,
                            p.text_muted,
                        ),
                    };
                    theme::pill_badge(ui, &badge, bg, fg);

                    if let Some(pr) = state.active_persona() {
                        let tier = familiarity_tier_label(pr.familiarity_score);
                        theme::pill_badge(
                            ui,
                            &format!("{} | {tier}", state.live_activity_label),
                            if state.live_activity_label == "idle" {
                                p.tag_bg
                            } else {
                                p.accent_amber_bg
                            },
                            if state.live_activity_label == "idle" {
                                p.text_secondary
                            } else {
                                p.accent_amber_fg
                            },
                        );
                    }

                    if state.autotrain_running {
                        let frac = if state.autotrain_progress.target_secs > 0 {
                            (state.autotrain_progress.elapsed_secs as f32
                                / state.autotrain_progress.target_secs as f32)
                                .clamp(0.0, 1.0)
                                * 100.0
                        } else {
                            0.0
                        };
                        theme::pill_badge(
                            ui,
                            &format!("Auto-Train {:.0}%", frac),
                            p.accent_purple_bg,
                            p.accent_purple_fg,
                        );
                    } else {
                        let emb = state
                            .store
                            .as_ref()
                            .map(|s| s.embedder_label())
                            .unwrap_or("CPU");
                        theme::pill_badge(ui, emb, p.accent_blue_pill_bg, p.accent_blue_pill_fg);
                    }
                });
            });

            if let Some(ref status) = state.status_banner {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(status)
                        .font(theme::stats_font(11.0))
                        .color(p.text_secondary),
                );
            }
        });
}

fn render_onboarding_starter(ui: &mut egui::Ui, state: &mut HerUiState) {
    let p = theme::p();
    theme::section_frame().show(ui, |ui| {
        ui.label(
            RichText::new("Welcome to Her — Automated Self-Training Identity")
                .font(theme::display_font(16.0))
                .color(p.heading_fg),
        );
        ui.add_space(6.0);
        ui.label(
            RichText::new(
                "Pick a starter character below (or make your own). Once created, open 'Auto-Train (8h)' to feed topics or web links, let her study & practice overnight, and export a finished portable Identity file (.charnet).",
            )
            .color(p.text_secondary),
        );
        ui.add_space(12.0);
        ui.horizontal_wrapped(|ui| {
            for preset in [
                StarterPreset::ObsessiveStrategist,
                StarterPreset::MidnightWanderer,
            ] {
                if theme::primary_blue_button(ui, &format!("Start with: {}", preset.label())).clicked()
                    && let Some(ref store) = state.store
                {
                    match store.create_persona_from_preset(preset) {
                        Ok(created) => {
                            state.selected_persona_id = Some(created.id);
                            state.subview = HerSubView::TrainInstincts;
                            state.status_banner =
                                Some(format!("Created '{}' — ready to configure Auto-Train or Chat", created.name));
                            state.refresh_all();
                        }
                        Err(e) => state.status_banner = Some(e),
                    }
                }
            }
        });
    });
}

// ------------------------------------------------------------------
// 1. LIVE & CHAT (DEFAULT VIEW)
// ------------------------------------------------------------------

fn render_live_and_chat(
    ui: &mut egui::Ui,
    state: &mut HerUiState,
    rt: &tokio::runtime::Runtime,
    host: &str,
    port: u16,
    srv_status: ServerStatus,
    loaded_model_name: &str,
) {
    let p = theme::p();
    let Some(pid) = state.selected_persona_id else {
        return;
    };

    ui.horizontal_wrapped(|ui| {
        if !state.loop_running {
            ui.add_enabled_ui(srv_status == ServerStatus::Ready && !state.autotrain_running, |ui| {
                if theme::primary_blue_button(ui, "Start Background Mind").clicked()
                    && let Some(ref store) = state.store
                {
                    state.stop_flag.store(false, Ordering::Release);
                    state.preempt_flag.store(false, Ordering::Release);
                    state.loop_running = true;
                    state.runner_abort = Some(spawn_autonomous_runner(
                        rt,
                        store.clone(),
                        pid,
                        host.to_string(),
                        port,
                        Arc::clone(&state.stop_flag),
                        Arc::clone(&state.preempt_flag),
                        Arc::clone(&state.step_now_flag),
                        Arc::clone(&state.shared_activity),
                        state.runner_tx.clone(),
                    ));
                }
            });
        } else if theme::outline_button_sized(ui, "Pause Background Mind", [172.0, 30.0]).clicked()
        {
            state.stop_idle_runner_only();
        }

        ui.add_enabled_ui(srv_status == ServerStatus::Ready && !state.autotrain_running, |ui| {
            if theme::outline_button_sized(ui, "Do One Step", [104.0, 30.0]).clicked() {
                if state.loop_running {
                    state.step_now_flag.store(true, Ordering::Release);
                } else if let Some(ref store) = state.store {
                    rt.spawn(run_one_step_async(
                        store.clone(),
                        pid,
                        host.to_string(),
                        port,
                        Arc::clone(&state.shared_activity),
                        state.runner_tx.clone(),
                    ));
                    state.status_banner = Some("Thinking and running one autonomous action...".into());
                }
            }
        });

        if theme::outline_button_sized(ui, "Clean Web Cache", [132.0, 30.0]).clicked()
            && let Some(ref store) = state.store
        {
            match store.consolidate_addresses(pid) {
                Ok(rep) => {
                    state.status_banner = Some(format!(
                        "Cleaned Web Cache: merged {} duplicates, removed {} stale links",
                        rep.merged_addresses, rep.pruned_orphans
                    ));
                    state.refresh_selected();
                }
                Err(e) => state.status_banner = Some(e),
            }
        }

        if theme::outline_button_sized(
            ui,
            if state.stream_collapsed {
                "Show Live Activity"
            } else {
                "Hide Live Activity"
            },
            [144.0, 30.0],
        )
        .clicked()
        {
            state.stream_collapsed = !state.stream_collapsed;
        }

        if ui
            .checkbox(&mut state.persona_filter_enabled, "Persona Filter Above Model")
            .on_hover_text("Drafts multiple candidate openings and lets Her's trained .charnet voice filter select the most in-character reply before streaming.")
            .changed()
        {}
        if ui
            .checkbox(&mut state.natural_pacing_enabled, "Natural Message Pacing")
            .on_hover_text("Reveals multi-paragraph beats sequentially with brief realistic pauses.")
            .changed()
            && !state.natural_pacing_enabled
        {
            while !state.paced_beats_queue.is_empty() {
                let beat = state.paced_beats_queue.remove(0);
                if let Some(last) = state.chat_messages.last_mut()
                    && !last.is_user
                {
                    if !last.text.is_empty() {
                        last.text.push_str("\n\n");
                    }
                    last.text.push_str(&beat.chunk);
                }
            }
        }
        if theme::outline_button_sized(
            ui,
            if state.show_glass_box { "Hide Glass-Box" } else { "Glass-Box" },
            [116.0, 28.0],
        )
        .clicked()
        {
            state.show_glass_box = !state.show_glass_box;
        }
        if ui
            .checkbox(&mut state.tools_config.live_web_in_chat, "Live Web & Tools in Chat")
            .changed()
        {
            let _ = tools::save_tools_config(&state.tools_config);
        }
        let active_scripts = state.tools_config.custom_scripts.iter().filter(|s| s.enabled).count();
        let active_mcps = state.tools_config.mcp_servers.iter().filter(|m| m.enabled).count();
        if active_scripts > 0 || active_mcps > 0 {
            theme::pill_badge(
                ui,
                &format!("{} Script / {} MCP", active_scripts, active_mcps),
                p.accent_blue_pill_bg,
                p.accent_blue_pill_fg,
            );
        }
    });

    ui.add_space(10.0);

    if state.stream_collapsed {
        render_chat_column(ui, state, rt, pid, host, port, srv_status, loaded_model_name);
    } else {
        ui.columns(2, |cols| {
            render_chat_column(&mut cols[0], state, rt, pid, host, port, srv_status, loaded_model_name);

            theme::section_frame().show(&mut cols[1], |ui| {
                if state.show_glass_box {
                    render_glass_box_drawer(ui, state);
                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(6.0);
                }
                ui.label(
                    RichText::new("Live Mind Activity")
                        .font(theme::display_font(14.0))
                        .color(p.heading_fg),
                );
                ui.label(
                    RichText::new("Shows what interests triggered her, which options she compared, and what she read or wrote.")
                        .font(theme::stats_font(11.0))
                        .color(p.text_muted),
                );
                ui.add_space(4.0);
                if let Some(persona) = state.active_persona() {
                    ui.horizontal_wrapped(|ui| {
                        for g in &persona.gauges {
                            let hot = g.value >= g.threshold;
                            theme::pill_badge(
                                ui,
                                &format!("{}: {:.0}%", g.name, g.value * 100.0),
                                if hot { p.accent_amber_bg } else { p.tag_bg },
                                if hot { p.accent_amber_fg } else { p.text_secondary },
                            );
                        }
                    });
                }
                ui.add_space(8.0);
                ScrollArea::vertical().id_salt("her_stream_log").show(ui, |ui| {
                    if state.activity_logs.is_empty() {
                        ui.label(
                            RichText::new("Click 'Do One Step' or start 'Auto-Train (8h)' to see what she explores and writes.")
                                .color(p.text_muted),
                        );
                        return;
                    }
                    for entry in &state.activity_logs {
                        theme::card_frame().show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                theme::pill_badge(
                                    ui,
                                    friendly_drive_name(entry.drive),
                                    p.accent_blue_pill_bg,
                                    p.accent_blue_pill_fg,
                                );
                                if let Some(ref g) = entry.triggered_gauge {
                                    theme::pill_badge(ui, g, p.accent_amber_bg, p.accent_amber_fg);
                                }
                                let ago = now_unix_secs().saturating_sub(entry.timestamp);
                                theme::pill_badge(
                                    ui,
                                    &format!("{}s ago | Novelty {:.0}%", ago, entry.r_novelty * 100.0),
                                    p.tag_bg,
                                    p.text_secondary,
                                );
                            });
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new(&entry.executed_summary)
                                    .font(theme::prose_font(13.0, false))
                                    .color(p.text_primary),
                            )
                            .on_hover_text(format!(
                                "Match strength: {:+.2} | Overall session score: {:+.2}",
                                entry.r_theta, entry.composite_reward
                            ));
                            if !entry.candidates.is_empty() {
                                ui.add_space(4.0);
                                for c in &entry.candidates {
                                    let mark = if c.chosen { "CHOSEN" } else { "skipped" };
                                    ui.label(
                                        RichText::new(format!(
                                            "  [{mark}] {} — {} ({})",
                                            c.action, c.query_or_title, c.tone
                                        ))
                                        .font(theme::stats_font(11.0))
                                        .color(if c.chosen { p.accent_green } else { p.text_muted }),
                                    )
                                    .on_hover_text(format!("Option fit score: {:+.2}", c.score));
                                }
                            }
                        });
                        ui.add_space(6.0);
                    }
                });
            });
        });
    }
}

fn render_chat_column(
    ui: &mut egui::Ui,
    state: &mut HerUiState,
    rt: &tokio::runtime::Runtime,
    pid: i64,
    host: &str,
    port: u16,
    srv_status: ServerStatus,
    loaded_model_name: &str,
) {
    let p = theme::p();
    theme::section_frame().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Direct Chat (Pauses Auto-Train Automatically While Speaking)")
                    .font(theme::display_font(13.5))
                    .color(p.heading_fg),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if !state.chat_messages.is_empty()
                    && !state.chat_streaming
                    && theme::outline_button_sized(ui, "Undo & Retry", [108.0, 26.0]).clicked()
                    && let Some(ref store) = state.store
                {
                    let _ = store.rollback_last_turn(pid);
                    if let Some(last) = state.chat_messages.last()
                        && !last.is_user
                    {
                        state.chat_messages.pop();
                    }
                    if let Some(last_u) = state.chat_messages.last()
                        && last_u.is_user
                    {
                        let retry_text = last_u.text.clone();
                        state.chat_messages.pop();
                        state.chat_input = retry_text;
                    }
                    state.status_banner = Some("Undid last turn cleanly from memory".into());
                    state.refresh_selected();
                }
            });
        });
        ui.add_space(6.0);

        let chat_h = (ui.available_height() - 88.0).max(160.0);
        let mut online_feedback: Option<(usize, f32)> = None;
        ScrollArea::vertical()
            .id_salt("her_chat_feed")
            .max_height(chat_h)
            .stick_to_bottom(true)
            .show(ui, |ui| {
                if state.chat_messages.is_empty() {
                    ui.label(
                        RichText::new("Message Her anytime — even while 8-hour Auto-Training runs in the background, your message takes priority and uses what she has read.")
                            .color(p.text_muted),
                    );
                }
                for (i, msg) in state.chat_messages.iter().enumerate() {
                    let frame = if msg.is_user {
                        Frame::new()
                            .fill(p.bg_panel)
                            .stroke(Stroke::new(1.0, p.border_subtle))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(10.0)
                    } else {
                        theme::ai_surface_frame()
                    };
                    frame.show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let who = if msg.is_user {
                                "You"
                            } else if msg.is_unsolicited {
                                "Her (Reached Out)"
                            } else {
                                state
                                    .active_persona()
                                    .map(|pr| pr.name.as_str())
                                    .unwrap_or("Her")
                            };
                            ui.label(
                                RichText::new(who)
                                    .font(theme::display_font(12.5))
                                    .color(if msg.is_user {
                                        p.accent_blue_pill_fg
                                    } else {
                                        p.heading_fg
                                    }),
                            );
                            if let Some(tps) = msg.tps {
                                ui.label(
                                    RichText::new(format!("{tps:.1} tok/s"))
                                        .font(theme::stats_font(10.5))
                                        .color(p.text_muted),
                                );
                            }
                            if let Some(ref fbadge) = msg.filter_badge {
                                theme::pill_badge(
                                    ui,
                                    fbadge,
                                    p.accent_purple_bg,
                                    p.accent_purple_fg,
                                );
                            }
                            if !msg.is_user && (!msg.reply_proj.is_empty() || msg.is_unsolicited) {
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let (pos_lbl, neg_lbl) = if msg.is_unsolicited {
                                        ("Glad", "Meh")
                                    } else {
                                        ("Good", "Off")
                                    };
                                    if theme::tinted_outline_button_sized(
                                        ui,
                                        neg_lbl,
                                        p.accent_red_bg,
                                        p.accent_red,
                                        p.accent_red,
                                        [46.0, 22.0],
                                    )
                                    .clicked()
                                    {
                                        online_feedback = Some((i, -1.0));
                                    }
                                    if theme::green_outline_button(ui, pos_lbl).clicked() {
                                        online_feedback = Some((i, 1.0));
                                    }
                                    if let Some(r) = msg.ranked_delta {
                                        let badge_txt = match (msg.is_unsolicited, r > 0.0) {
                                            (true, true) => "Rated Glad",
                                            (true, false) => "Rated Meh",
                                            (false, true) => "Rated Good",
                                            (false, false) => "Rated Off",
                                        };
                                        theme::pill_badge(
                                            ui,
                                            badge_txt,
                                            p.accent_purple_bg,
                                            p.accent_purple_fg,
                                        );
                                    }
                                });
                            }
                        });
                        let (_, stripped) = extract_think_blocks(&msg.text, None);
                        let shown = if stripped.trim().is_empty() {
                            &msg.text
                        } else {
                            &stripped
                        };
                        render_message_body_styled(
                            ui,
                            shown,
                            OutputRenderMode::Markdown,
                            false,
                            &format!("her_chat_m_{i}"),
                            !msg.is_user,
                        );
                    });
                    ui.add_space(6.0);
                }
            });

        if let Some((idx, delta)) = online_feedback
            && let (Some(store), Some(mut persona)) =
                (&state.store, state.active_persona().cloned())
            && let Some(msg) = state.chat_messages.get_mut(idx)
            && msg.state_vec.len() == STATE_DIM
        {
            let mut sv = [0.0_f32; STATE_DIM];
            sv.copy_from_slice(&msg.state_vec);
            let mut rng = SplitMix64::new(now_unix_secs() as u64 ^ (pid as u64));
            let ai_anchor = String::from(
                "As an AI language model, here are several balanced objective points to consider.",
            );
            let src_tag = if msg.is_unsolicited {
                if delta > 0.0 { "human_init_glad" } else { "human_init_meh" }
            } else if delta > 0.0 {
                "human_chat_good"
            } else {
                "human_chat_off"
            };
            if delta > 0.0 {
                let _ = train_text_ranking_with_replay(
                    store,
                    pid,
                    &sv,
                    &msg.text,
                    &[ai_anchor],
                    MacroDrive::ContactUser as usize,
                    src_tag,
                    &mut rng,
                );
            } else {
                let target_anchor = state
                    .main_memories
                    .first()
                    .map(|m| m.content.clone())
                    .unwrap_or_else(|| format!("Speak purely in first person strictly as {}.", persona.name));
                let _ = train_text_ranking_with_replay(
                    store,
                    pid,
                    &sv,
                    &target_anchor,
                    &[msg.text.clone()],
                    MacroDrive::ContactUser as usize,
                    src_tag,
                    &mut rng,
                );
                if !msg.is_unsolicited {
                    state.pending_repair_note = Some(
                        "Previous reply felt off-tone/cliché — stay grounded in lived voice and avoid generic helper phrasing.".to_string(),
                    );
                }
            }
            if msg.is_unsolicited {
                // Explicit ContactUser RL policy update on Glad / Meh
                let r_bt = if !msg.reply_proj.is_empty() {
                    persona.charnet.reward_net.score(&sv, &msg.reply_proj)
                } else {
                    0.0
                };
                let comp = composite_policy_reward(r_bt, 0.5, 0.0, Some(delta));
                persona.charnet.policy.update_a2c(
                    &sv,
                    MacroDrive::ContactUser as usize,
                    comp,
                    None,
                    4e-3,
                );
                let _ = store.save_persona_state(pid, None, &persona.gauges, &persona.charnet);
            }
            msg.ranked_delta = Some(delta);
            state.status_banner = Some(if msg.is_unsolicited {
                if delta > 0.0 {
                    "Glad (+): reinforced unsolicited initiation drive & filter".to_string()
                } else {
                    "Meh (-): quieted unsolicited initiation frequency & filter".to_string()
                }
            } else if delta > 0.0 {
                "Trained Filter (+): reinforced authentic voice".to_string()
            } else {
                "Trained Filter (-): stored 1-turn repair cue & penalized off-character tone".to_string()
            });
            state.refresh_selected();
        }

        ui.add_space(8.0);
        let mut send = false;
        ui.horizontal(|ui| {
            let w = (ui.available_width() - 88.0).max(120.0);
            let resp = ui.add_sized(
                [w, 54.0],
                egui::TextEdit::multiline(&mut state.chat_input)
                    .hint_text("Talk to Her (Enter sends, Shift+Enter new line)..."),
            );
            if resp.has_focus()
                && ui.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.shift)
                && !state.chat_input.trim().is_empty()
                && !state.chat_streaming
                && srv_status == ServerStatus::Ready
            {
                send = true;
            }
            ui.add_enabled_ui(
                !state.chat_input.trim().is_empty()
                    && !state.chat_streaming
                    && srv_status == ServerStatus::Ready,
                |ui| {
                    if theme::primary_blue_button_sized(ui, "Send", [76.0, 54.0]).clicked() {
                        send = true;
                    }
                },
            );
        });

        if send {
            let user_text = state.chat_input.trim().to_string();
            state.chat_input.clear();
            state.preempt_flag.store(true, Ordering::Release);
            let hist: Vec<(bool, String)> = state
                .chat_messages
                .iter()
                .map(|m| (m.is_user, m.text.clone()))
                .collect();
            state.chat_messages.push(HerChatMsg {
                is_user: true,
                is_unsolicited: false,
                text: user_text.clone(),
                tps: None,
                filter_badge: None,
                state_vec: Vec::new(),
                reply_proj: Vec::new(),
                ranked_delta: None,
            });
            state.chat_messages.push(HerChatMsg {
                is_user: false,
                is_unsolicited: false,
                text: String::new(),
                tps: None,
                filter_badge: None,
                state_vec: Vec::new(),
                reply_proj: Vec::new(),
                ranked_delta: None,
            });
            if let Some(ref store) = state.store {
                state.paced_beats_queue.clear();
                let interrupted = {
                    let act = state.shared_activity.lock();
                    if act.is_busy() {
                        Some(act.label())
                    } else {
                        None
                    }
                };
                let ctx_meta = ChatTurnContextMeta {
                    loaded_model_name: loaded_model_name.to_string(),
                    persona_filter_enabled: state.persona_filter_enabled,
                    pending_repair_note: state.pending_repair_note.clone(),
                    rolling_agreement_ratio: rolling_agreement_ratio(&state.agreement_samples),
                    interrupted_activity: interrupted,
                };
                state.chat_streaming = true;
                let h = rt.spawn(stream_her_chat_turn(
                    store.clone(),
                    pid,
                    host.to_string(),
                    port,
                    hist,
                    user_text,
                    state.current_focus.clone(),
                    ctx_meta,
                    state.runner_tx.clone(),
                ));
                state.chat_abort = Some(h.abort_handle());
            }
        }
    });
}

// ------------------------------------------------------------------
// 2. AUTO-TRAIN (8H+ OVERNIGHT SELF-TRAINING + OPTIONAL MANUAL COACHING)
// ------------------------------------------------------------------

fn render_autotrain_and_coach(
    ui: &mut egui::Ui,
    state: &mut HerUiState,
    rt: &tokio::runtime::Runtime,
    host: &str,
    port: u16,
    srv_status: ServerStatus,
) {
    let p = theme::p();
    let Some(pid) = state.selected_persona_id else {
        return;
    };

    ScrollArea::vertical().id_salt("her_autotrain_scroll").show(ui, |ui| {
        ui.columns(2, |cols| {
            // LEFT COLUMN: Simple setup & feeding material
            theme::section_frame().show(&mut cols[0], |ui| {
                ui.label(
                    RichText::new("Custom Person Trainer & Filter Builder")
                        .font(theme::display_font(15.0))
                        .color(p.heading_fg),
                );
                ui.label(
                    RichText::new("Give a person's name or features. Her asks the loaded model what they are fond of, creates their study plan, searches live sources to become them, and builds a trained Voice Filter above the model.")
                        .font(theme::stats_font(11.5))
                        .color(p.text_secondary),
                );
                ui.add_space(10.0);

                // STEP 1: Custom Person Forge
                theme::card_frame().show(ui, |ui| {
                    ui.label(
                        RichText::new("1. Who Do You Want Her To Become?")
                            .font(theme::display_font(13.0))
                            .color(p.heading_fg),
                    );
                    ui.add_space(4.0);
                    ui.add_enabled_ui(!state.forge_loading && !state.autotrain_running, |ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut state.forge_name_input)
                                .desired_width(f32::INFINITY)
                                .hint_text("Person Name (e.g. Mahatma Gandhi, Nikola Tesla, Marcus Aurelius, or custom name)"),
                        );
                        ui.add_space(4.0);
                        ui.add(
                            egui::TextEdit::multiline(&mut state.forge_features_input)
                                .desired_rows(2)
                                .desired_width(f32::INFINITY)
                                .hint_text("Optional Features / Traits (e.g. calm minimalism, fierce devotion to truth, speaks in gentle parables)"),
                        );
                    });
                    ui.add_space(6.0);
                    ui.horizontal_wrapped(|ui| {
                        let can_forge = srv_status == ServerStatus::Ready
                            && !state.forge_loading
                            && !state.autotrain_running
                            && (!state.forge_name_input.trim().is_empty()
                                || !state.forge_features_input.trim().is_empty());
                        ui.add_enabled_ui(can_forge, |ui| {
                            if theme::outline_button_sized(
                                ui,
                                if state.forge_loading {
                                    "Asking Model..."
                                } else {
                                    "Ask Model What They're Fond Of"
                                },
                                [230.0, 28.0],
                            )
                            .clicked()
                                && let Some(store) = state.store.clone()
                            {
                                state.forge_loading = true;
                                state.status_banner = Some("Asking loaded model what this person loves & building plan...".into());
                                let req = ForgeRequest {
                                    person_name: state.forge_name_input.clone(),
                                    features: state.forge_features_input.clone(),
                                };
                                let h_s = host.to_string();
                                let tx = state.forge_tx.clone();
                                rt.spawn(async move {
                                    match ask_model_and_forge_persona(&store, &h_s, port, req).await {
                                        Ok(outcome) => {
                                            let _ = tx.send(ForgeUiEvent::Completed {
                                                outcome,
                                                auto_start: false,
                                            });
                                        }
                                        Err(e) => {
                                            let _ = tx.send(ForgeUiEvent::Error(e));
                                        }
                                    }
                                });
                            }

                            if theme::primary_blue_button(ui, "Become Person & Start Training").clicked()
                                && let Some(store) = state.store.clone()
                            {
                                state.forge_loading = true;
                                state.status_banner = Some("Analyzing person with model & preparing auto-training...".into());
                                let req = ForgeRequest {
                                    person_name: state.forge_name_input.clone(),
                                    features: state.forge_features_input.clone(),
                                };
                                let h_s = host.to_string();
                                let tx = state.forge_tx.clone();
                                rt.spawn(async move {
                                    match ask_model_and_forge_persona(&store, &h_s, port, req).await {
                                        Ok(outcome) => {
                                            let _ = tx.send(ForgeUiEvent::Completed {
                                                outcome,
                                                auto_start: true,
                                            });
                                        }
                                        Err(e) => {
                                            let _ = tx.send(ForgeUiEvent::Error(e));
                                        }
                                    }
                                });
                            }
                        });
                    });

                    if let Some(ref f) = state.last_forge_outcome {
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(format!(
                                "Discovered Fondnesses ({} | {} live bio link(s)): {}",
                                f.persona.name,
                                f.pre_grounded_sources,
                                f.blueprint.fond_of_topics.join(" • ")
                            ))
                            .font(theme::stats_font(11.0))
                            .color(p.accent_green),
                        );
                        if let Some(vr) = f.blueprint.voice_rules.first() {
                            ui.label(
                                RichText::new(format!("Voice Filter Rule: {vr}"))
                                    .font(theme::stats_font(11.0))
                                    .color(p.text_muted),
                            );
                        }
                        ui.label(
                            RichText::new(format!(
                                "Persona Filter Spec: {} workflow rules | {} tool habits | {} contrastive exemplars calibrated",
                                f.filter_profile.workflow_rules.len(),
                                f.filter_profile.tool_patterns.len(),
                                f.calibrated_exemplars,
                            ))
                            .font(theme::stats_font(11.0))
                            .color(p.text_secondary),
                        );
                    }
                });

                ui.add_space(10.0);
                ui.label(RichText::new("2. How Long Should Training Run?").font(theme::display_font(13.0)).color(p.heading_fg));
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    for (hrs, lbl) in [
                        (0.5_f32, "30m Test"),
                        (2.0, "2h"),
                        (4.0, "4h"),
                        (8.0, "8h Overnight"),
                        (12.0, "12h Deep"),
                    ] {
                        let active = (state.autotrain_hours - hrs).abs() < 0.05;
                        if theme::segmented_button(ui, lbl, active).clicked() && !state.autotrain_running {
                            state.autotrain_hours = hrs;
                        }
                    }
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.add_enabled_ui(!state.autotrain_running, |ui| {
                        ui.add(
                            egui::Slider::new(&mut state.autotrain_hours, 0.25..=24.0)
                                .step_by(0.25)
                                .text("Hours"),
                        );
                    });
                });
                ui.add_enabled_ui(!state.autotrain_running, |ui| {
                    ui.add(
                        egui::Slider::new(&mut state.autotrain_pace_secs, 3..=60)
                            .text("Cooldown (sec) between cycles"),
                    );
                });

                ui.add_space(10.0);
                ui.label(RichText::new("3. Study Plan (Auto-Filled by Model, Editable)").font(theme::display_font(13.0)).color(p.heading_fg));
                ui.label(
                    RichText::new("Topics or subjects to explore (one per line or comma-separated):")
                        .font(theme::stats_font(11.0))
                        .color(p.text_muted),
                );
                ui.add_enabled_ui(!state.autotrain_running, |ui| {
                    ui.add(
                        egui::TextEdit::multiline(&mut state.autotrain_topics_input)
                            .desired_rows(3)
                            .desired_width(f32::INFINITY)
                            .hint_text("e.g. maritime cartography, stoic letters, architectural acoustics"),
                    );
                });

                ui.add_space(6.0);
                ui.label(
                    RichText::new("Specific Web URLs to read first into Web Cache (one per line):")
                        .font(theme::stats_font(11.0))
                        .color(p.text_muted),
                );
                ui.add_enabled_ui(!state.autotrain_running, |ui| {
                    ui.add(
                        egui::TextEdit::multiline(&mut state.autotrain_urls_input)
                            .desired_rows(3)
                            .desired_width(f32::INFINITY)
                            .hint_text("https://en.wikipedia.org/wiki/..."),
                    );
                    ui.checkbox(
                        &mut state.autotrain_allow_web,
                        "Allow autonomous web searching beyond fed links",
                    );
                });

                ui.add_space(10.0);
                ui.horizontal_wrapped(|ui| {
                    if !state.autotrain_running {
                        ui.add_enabled_ui(srv_status == ServerStatus::Ready, |ui| {
                            let start_lbl = if (state.autotrain_hours - 1.0).abs() < 0.01 {
                                "Start 1h Auto-Train".to_string()
                            } else if state.autotrain_hours < 1.0 {
                                format!("Start {:.0}m Auto-Train", state.autotrain_hours * 60.0)
                            } else {
                                format!("Start {:.1}h Auto-Train", state.autotrain_hours)
                            };
                            if theme::primary_blue_button(ui, &start_lbl).clicked()
                                && let Some(store) = state.store.clone()
                            {
                                state.stop_idle_runner_only();
                                state.autotrain_finished = None;
                                state.autotrain_stop.store(false, Ordering::Release);
                                state.autotrain_paused_flag.store(false, Ordering::Release);
                                state.autotrain_finish_now.store(false, Ordering::Release);
                                state.autotrain_paused = false;
                                state.autotrain_running = true;

                                let cfg = AutoTrainConfig {
                                    target_hours: state.autotrain_hours,
                                    pace_secs: state.autotrain_pace_secs,
                                    feed_topics: parse_feed_items(&state.autotrain_topics_input),
                                    seed_urls: parse_feed_items(&state.autotrain_urls_input),
                                    enable_web_exploration: state.autotrain_allow_web,
                                    checkpoint_every_cycles: 10,
                                };
                                state.autotrain_abort = Some(spawn_autotrain_session(
                                    rt,
                                    store,
                                    pid,
                                    cfg,
                                    host.to_string(),
                                    port,
                                    Arc::clone(&state.autotrain_stop),
                                    Arc::clone(&state.autotrain_paused_flag),
                                    Arc::clone(&state.preempt_flag),
                                    Arc::clone(&state.autotrain_finish_now),
                                    Arc::clone(&state.shared_activity),
                                    state.autotrain_tx.clone(),
                                ));
                                state.status_banner = Some("Auto-Training session started".into());
                            }
                        });
                    } else {
                        let pause_lbl = if state.autotrain_paused { "Resume" } else { "Pause" };
                        if theme::outline_button_sized(ui, pause_lbl, [88.0, 30.0]).clicked() {
                            state.autotrain_paused = !state.autotrain_paused;
                            state
                                .autotrain_paused_flag
                                .store(state.autotrain_paused, Ordering::Release);
                        }
                        if theme::green_outline_button(ui, "Finish & Build Identity Now").clicked() {
                            state.autotrain_paused = false;
                            state.autotrain_paused_flag.store(false, Ordering::Release);
                            state.autotrain_finish_now.store(true, Ordering::Release);
                        }
                        if theme::tinted_outline_button_sized(
                            ui,
                            "Stop",
                            p.accent_red_bg,
                            p.accent_red,
                            p.accent_red,
                            [68.0, 30.0],
                        )
                        .clicked()
                        {
                            state.autotrain_stop.store(true, Ordering::Release);
                        }
                    }
                });

                if srv_status != ServerStatus::Ready {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new("Load any GGUF model in Chat or Local Server first so Her has a thinking engine.")
                            .font(theme::stats_font(11.5))
                            .color(p.accent_amber_fg),
                    );
                }
            });

            // RIGHT COLUMN: Live progress, cache counters, Finished Identity output & log
            theme::section_frame().show(&mut cols[1], |ui| {
                ui.label(
                    RichText::new("Live Training Progress & Output")
                        .font(theme::display_font(15.0))
                        .color(p.heading_fg),
                );
                ui.add_space(6.0);

                let pr = &state.autotrain_progress;
                let frac = if pr.target_secs > 0 {
                    (pr.elapsed_secs as f32 / pr.target_secs as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let (bar_rect, _) =
                    ui.allocate_exact_size(Vec2::new(ui.available_width().max(120.0), 14.0), Sense::hover());
                ui.painter().rect_filled(bar_rect, CornerRadius::same(6), p.bg_input);
                if frac > 0.005 {
                    let fill_rect = egui::Rect::from_min_size(
                        bar_rect.min,
                        Vec2::new((bar_rect.width() * frac).max(6.0), bar_rect.height()),
                    );
                    ui.painter().rect_filled(fill_rect, CornerRadius::same(6), p.accent_blue);
                }

                ui.add_space(4.0);
                let elapsed_str = format_duration_hms(pr.elapsed_secs);
                let target_str = if pr.target_secs > 0 {
                    format_duration_hms(pr.target_secs)
                } else {
                    format_duration_hms((state.autotrain_hours * 3600.0).round() as u64)
                };
                ui.label(
                    RichText::new(format!(
                        "{elapsed_str} / {target_str} ({:.0}%) — {}",
                        frac * 100.0,
                        if pr.current_phase.is_empty() {
                            "Waiting to start"
                        } else {
                            &pr.current_phase
                        }
                    ))
                    .font(theme::stats_font(11.5))
                    .color(p.text_primary),
                );

                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    theme::pill_badge(
                        ui,
                        &format!("Pages Read (Web Cache): {}", pr.urls_read),
                        p.accent_blue_pill_bg,
                        p.accent_blue_pill_fg,
                    );
                    theme::pill_badge(
                        ui,
                        &format!("Notes & Writings: {}", pr.notes_written),
                        p.accent_green_bg,
                        p.accent_green,
                    );
                    theme::pill_badge(
                        ui,
                        &format!("Decisions Practiced: {}", pr.instinct_steps),
                        p.accent_purple_bg,
                        p.accent_purple_fg,
                    );
                    theme::pill_badge(
                        ui,
                        &format!("Cache Cleanups: {}", pr.caches_cleaned),
                        p.tag_bg,
                        p.text_secondary,
                    );
                    theme::pill_badge(
                        ui,
                        &format!("Checkpoints: {}", pr.checkpoints_saved),
                        p.tag_bg,
                        p.text_secondary,
                    );
                });

                if let Some(ref fin) = state.autotrain_finished {
                    ui.add_space(10.0);
                    Frame::new()
                        .fill(p.accent_green_bg)
                        .stroke(Stroke::new(1.0, p.accent_green))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(10.0)
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new("Finished Identity Ready!")
                                    .font(theme::display_font(14.0))
                                    .color(p.accent_green),
                            );
                            ui.label(RichText::new(&fin.summary).color(p.text_primary));
                            ui.label(
                                RichText::new(format!("Soul File: {}", fin.identity_path))
                                    .font(theme::stats_font(11.0))
                                    .color(p.text_secondary),
                            );
                            ui.add_space(6.0);
                            ui.horizontal_wrapped(|ui| {
                                if theme::primary_blue_button(ui, "Save Copy of Finished Soul (.charnet)...")
                                    .clicked()
                                    && let Ok(bytes) = std::fs::read(&fin.identity_path)
                                    && let Some(dest) = rfd::FileDialog::new()
                                        .set_file_name("finished_her_identity.charnet")
                                        .add_filter("Her Identity", &["charnet"])
                                        .save_file()
                                {
                                    if crate::storage::atomic_write_bytes(&dest, &bytes, false).is_ok() {
                                        state.status_banner =
                                            Some(format!("Saved copy -> {}", dest.display()));
                                    }
                                }
                                if theme::outline_button_sized(ui, "Read Identity Report", [152.0, 28.0])
                                    .clicked()
                                {
                                    state.subview = HerSubView::FourModuleMemory;
                                    state.memory_tab = MemoryTabKind::AdditionalVault;
                                    state.selected_vault_body =
                                        std::fs::read_to_string(&fin.report_path)
                                            .unwrap_or_default();
                                }
                            });
                        });
                }

                ui.add_space(8.0);
                ui.label(
                    RichText::new("Session Activity Feed")
                        .font(theme::display_font(12.5))
                        .color(p.heading_fg),
                );
                ScrollArea::vertical()
                    .id_salt("her_autotrain_feed")
                    .max_height(260.0)
                    .show(ui, |ui| {
                        if pr.recent_feed.is_empty() {
                            ui.label(
                                RichText::new("Activity updates will stream here once Auto-Training starts.")
                                    .color(p.text_muted),
                            );
                        } else {
                            for item in &pr.recent_feed {
                                ui.label(
                                    RichText::new(item)
                                        .font(theme::stats_font(11.0))
                                        .color(p.text_secondary),
                                );
                            }
                        }
                    });
            });
        });

        ui.add_space(10.0);
        render_web_and_tools_panel(ui, state, rt);

        ui.add_space(10.0);
        ui.horizontal(|ui| {
            let toggle_lbl = if state.show_manual_coaching {
                "Hide Manual Coaching (Keys 1-4)"
            } else {
                "Show Manual Coaching (Optional Keys 1-4)"
            };
            if theme::outline_button_sized(ui, toggle_lbl, [280.0, 28.0]).clicked() {
                state.show_manual_coaching = !state.show_manual_coaching;
            }
        });

        if state.show_manual_coaching {
            ui.add_space(8.0);
            render_manual_coaching_panel(ui, state, rt, pid, host, port, srv_status);
        }
    });
}

fn render_manual_coaching_panel(
    ui: &mut egui::Ui,
    state: &mut HerUiState,
    rt: &tokio::runtime::Runtime,
    pid: i64,
    host: &str,
    port: u16,
    srv_status: ServerStatus,
) {
    let p = theme::p();
    let mut pick_idx: Option<usize> = None;
    let mut skip_round = false;
    if !ui.ctx().egui_wants_keyboard_input() && !state.arena_loading && state.arena_round.is_some() {
        ui.input(|i| {
            if i.key_pressed(egui::Key::Num1) {
                pick_idx = Some(0);
            } else if i.key_pressed(egui::Key::Num2) {
                pick_idx = Some(1);
            } else if i.key_pressed(egui::Key::Num3) {
                pick_idx = Some(2);
            } else if i.key_pressed(egui::Key::Num4) {
                pick_idx = Some(3);
            } else if i.key_pressed(egui::Key::S) {
                skip_round = true;
            }
        });
    }

    theme::section_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new("Coach Her's Taste by Hand (Optional)")
                    .font(theme::display_font(14.5))
                    .color(p.heading_fg),
            );
            theme::pill_badge(
                ui,
                &format!("Total Decisions Trained: {}", state.total_rankings_count),
                p.accent_blue_pill_bg,
                p.accent_blue_pill_fg,
            );

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if !state.bootstrap_running {
                    ui.add_enabled_ui(srv_status == ServerStatus::Ready, |ui| {
                        if theme::outline_button_sized(ui, "Auto-Practice 25 Rounds", [170.0, 28.0])
                            .clicked()
                            && let Some(ref store) = state.store
                        {
                            state.bootstrap_stop.store(false, Ordering::Release);
                            state.bootstrap_running = true;
                            state.bootstrap_progress = (0, 25);
                            state.bootstrap_abort = Some(spawn_teacher_bootstrap(
                                rt,
                                store.clone(),
                                pid,
                                25,
                                host.to_string(),
                                port,
                                Arc::clone(&state.bootstrap_stop),
                                state.arena_tx.clone(),
                            ));
                        }
                    });
                } else if theme::tinted_outline_button_sized(
                    ui,
                    "Stop Practice",
                    p.accent_red_bg,
                    p.accent_red,
                    p.accent_red,
                    [110.0, 28.0],
                )
                .clicked()
                {
                    state.bootstrap_stop.store(true, Ordering::Release);
                    if let Some(h) = state.bootstrap_abort.take() {
                        h.abort();
                    }
                    state.bootstrap_running = false;
                }

                ui.add_enabled_ui(
                    srv_status == ServerStatus::Ready && !state.arena_loading,
                    |ui| {
                        if theme::primary_blue_button(ui, "New Choice (S)").clicked() {
                            skip_round = true;
                        }
                    },
                );
            });
        });
        ui.add_space(4.0);
        ui.label(
            RichText::new("Press keys [1], [2], [3], or [4] (or click Pick) to teach which action fits her character best.")
                .font(theme::stats_font(11.5))
                .color(p.text_muted),
        );

        ui.add_space(8.0);
        if state.arena_loading {
            ui.label(RichText::new("Thinking of 4 candidate choices...").color(p.accent_blue_pill_fg));
        } else if let Some(round) = state.arena_round.clone() {
            theme::card_frame().show(ui, |ui| {
                ui.label(RichText::new("SITUATION").font(theme::stats_font(10.5)).color(p.text_muted));
                ui.label(
                    RichText::new(&round.scenario)
                        .font(theme::prose_font(13.5, false))
                        .color(p.heading_fg),
                );
            });
            ui.add_space(8.0);
            ui.columns(2, |cols| {
                for (idx, card) in round.cards.iter().enumerate() {
                    let col = &mut cols[idx % 2];
                    theme::card_frame().show(col, |ui| {
                        ui.horizontal(|ui| {
                            theme::pill_badge(
                                ui,
                                &format!("[{}] {}", idx + 1, friendly_drive_name(card.drive)),
                                p.accent_blue_pill_bg,
                                p.accent_blue_pill_fg,
                            );
                            theme::pill_badge(
                                ui,
                                &format!("Fit {:+.2}", card.r_theta_score),
                                p.tag_bg,
                                p.text_secondary,
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if theme::green_outline_button(ui, &format!("Pick {}", idx + 1)).clicked()
                                {
                                    pick_idx = Some(idx);
                                }
                            });
                        });
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(&card.impulse)
                                .font(theme::prose_font(13.0, false))
                                .color(p.text_primary),
                        );
                        ui.label(
                            RichText::new(format!("Focus: {}", card.target))
                                .font(theme::stats_font(11.5))
                                .color(p.text_secondary),
                        );
                    });
                    col.add_space(6.0);
                }
            });
        } else if srv_status == ServerStatus::Ready {
            ui.label(RichText::new("Click 'New Choice (S)' above to practice manually.").color(p.text_muted));
        }
    });

    if let Some(winner) = pick_idx
        && let (Some(store), Some(round)) = (&state.store, state.arena_round.as_ref())
    {
        let mut rng = SplitMix64::new(now_unix_secs() as u64 ^ 0xA4E4);
        match submit_rank_with_source(store, pid, round, winner, "human", &mut rng) {
            Ok(_) => {
                state.status_banner = Some(format!(
                    "Saved preference for option #{}",
                    winner + 1
                ));
                state.arena_round = None;
                state.refresh_selected();
                if srv_status == ServerStatus::Ready {
                    skip_round = true;
                }
            }
            Err(e) => state.status_banner = Some(e),
        }
    }

    if skip_round
        && srv_status == ServerStatus::Ready
        && let Some(ref store) = state.store
    {
        state.arena_loading = true;
        spawn_arena_round_task(
            rt,
            store.clone(),
            pid,
            host.to_string(),
            port,
            state.arena_tx.clone(),
        );
    }
}

// ------------------------------------------------------------------
// 3. IDENTITY & INTERESTS
// ------------------------------------------------------------------

fn render_soul_and_drives(ui: &mut egui::Ui, state: &mut HerUiState) {
    let p = theme::p();
    let Some(mut persona) = state.active_persona().cloned() else {
        return;
    };

    ui.columns(2, |cols| {
        ScrollArea::vertical().id_salt("her_soul_left").show(&mut cols[0], |ui| {
            theme::section_frame().show(ui, |ui| {
                ui.label(
                    RichText::new("Identity Profiles & Portable Soul Files (.charnet)")
                        .font(theme::display_font(14.0))
                        .color(p.heading_fg),
                );
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    for preset in [
                        StarterPreset::ObsessiveStrategist,
                        StarterPreset::MidnightWanderer,
                    ] {
                        if theme::outline_button_sized(ui, &format!("+ {}", preset.label()), [156.0, 26.0])
                            .clicked()
                            && let Some(ref store) = state.store
                            && let Ok(created) = store.create_persona_from_preset(preset)
                        {
                            state.selected_persona_id = Some(created.id);
                            state.refresh_all();
                        }
                    }
                    if theme::outline_button_sized(ui, "+ Test: Margaret Thatcher", [180.0, 26.0])
                        .clicked()
                        && let Some(ref store) = state.store
                        && let Ok(created) = seed_margaret_thatcher_test_persona(store)
                    {
                        state.selected_persona_id = Some(created.persona.id);
                        state.status_banner = Some(created.summary);
                        state.refresh_all();
                    }
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut state.custom_name)
                            .hint_text("Character Name...")
                            .desired_width(130.0),
                    );
                    ui.add(
                        egui::TextEdit::singleline(&mut state.custom_axiom)
                            .hint_text("Core personality description...")
                            .desired_width(f32::INFINITY),
                    );
                    if theme::outline_button_sized(ui, "Create", [68.0, 24.0]).clicked()
                        && !state.custom_name.trim().is_empty()
                        && !state.custom_axiom.trim().is_empty()
                        && let Some(ref store) = state.store
                    {
                        let g = vec![DriveGauge {
                            name: "Curiosity".into(),
                            value: 0.55,
                            rise_per_hour: 0.35,
                            threshold: 0.50,
                            drop_on_satisfy: 0.30,
                            attractor_keywords: state.custom_axiom.clone(),
                            attractor_emb: store.embed(&state.custom_axiom),
                        }];
                        if let Ok(created) = store.create_persona(
                            &state.custom_name,
                            g,
                            &[("rule".into(), state.custom_axiom.clone())],
                            None,
                        ) {
                            state.custom_name.clear();
                            state.custom_axiom.clear();
                            state.selected_persona_id = Some(created.id);
                            state.refresh_all();
                        }
                    }
                });
                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    if theme::primary_blue_button(ui, "Save Soul File (.charnet)").clicked()
                        && let Some(ref store) = state.store
                        && let Ok(bytes) = store.export_charnet_bundle(persona.id)
                        && let Some(path) = rfd::FileDialog::new()
                            .set_file_name(&format!("{}.charnet", persona.name.replace(' ', "_")))
                            .add_filter("Her Identity File", &["charnet"])
                            .save_file()
                    {
                        if crate::storage::atomic_write_bytes(&path, &bytes, false).is_ok() {
                            state.status_banner = Some(format!("Saved Soul File -> {}", path.display()));
                        }
                    }
                    if theme::outline_button_sized(ui, "Load Soul File (.charnet)", [164.0, 30.0]).clicked()
                        && let Some(ref store) = state.store
                        && let Some(path) = rfd::FileDialog::new()
                            .add_filter("Her Identity File", &["charnet"])
                            .pick_file()
                        && let Ok(bytes) = std::fs::read(&path)
                    {
                        match store.import_charnet_bundle(&bytes) {
                            Ok(imp) => {
                                state.selected_persona_id = Some(imp.id);
                                state.status_banner = Some(format!("Loaded '{}' successfully", imp.name));
                                state.refresh_all();
                            }
                            Err(e) => state.status_banner = Some(e),
                        }
                    }
                    if theme::tinted_outline_button_sized(
                        ui,
                        "Delete",
                        p.accent_red_bg,
                        p.accent_red,
                        p.accent_red,
                        [76.0, 30.0],
                    )
                    .clicked()
                    {
                        state.shutdown_background();
                        if let Some(ref store) = state.store {
                            let _ = store.delete_persona(persona.id);
                        }
                        state.selected_persona_id = None;
                        state.refresh_all();
                    }
                });
            });

            ui.add_space(10.0);
            theme::section_frame().show(ui, |ui| {
                ui.label(
                    RichText::new("Core Rules (Permanent & Locked)")
                        .font(theme::display_font(14.0))
                        .color(p.heading_fg),
                );
                ui.label(
                    RichText::new("Her auto-training cannot overwrite locked rules. Unlock only if you want to edit them.")
                        .font(theme::stats_font(11.0))
                        .color(p.text_muted),
                );
                ui.add_space(6.0);
                for row in state.main_memories.clone() {
                    let is_unlocked = !row.locked || state.unlocked_main_ids.contains(&row.id);
                    theme::card_frame().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            theme::pill_badge(ui, &row.slot_kind, p.accent_purple_bg, p.accent_purple_fg);
                            theme::pill_badge(
                                ui,
                                if is_unlocked { "UNLOCKED" } else { "LOCKED" },
                                if is_unlocked { p.accent_amber_bg } else { p.tag_bg },
                                if is_unlocked { p.accent_amber_fg } else { p.text_muted },
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if theme::outline_button_sized(ui, "Del", [42.0, 22.0]).clicked()
                                    && let Some(ref store) = state.store
                                {
                                    let _ = store.ui_delete_main_memory(row.id);
                                    state.refresh_selected();
                                }
                                if !is_unlocked {
                                    if theme::outline_button_sized(ui, "Unlock", [62.0, 22.0]).clicked()
                                        && let Some(ref store) = state.store
                                    {
                                        let _ = store.ui_set_main_memory_lock(row.id, false);
                                        state.unlocked_main_ids.insert(row.id);
                                        state.main_drafts.insert(row.id, row.content.clone());
                                        state.refresh_selected();
                                    }
                                } else if theme::green_outline_button(ui, "Save & Lock").clicked()
                                    && let Some(ref store) = state.store
                                {
                                    let txt = state
                                        .main_drafts
                                        .get(&row.id)
                                        .cloned()
                                        .unwrap_or_else(|| row.content.clone());
                                    let _ = store.ui_update_main_memory(row.id, &row.slot_kind, &txt);
                                    let _ = store.ui_set_main_memory_lock(row.id, true);
                                    state.unlocked_main_ids.remove(&row.id);
                                    state.refresh_selected();
                                }
                            });
                        });
                        if is_unlocked {
                            let buf = state
                                .main_drafts
                                .entry(row.id)
                                .or_insert_with(|| row.content.clone());
                            ui.add(egui::TextEdit::multiline(buf).desired_rows(2).desired_width(f32::INFINITY));
                        } else {
                            ui.label(RichText::new(&row.content).color(p.text_primary));
                        }
                    });
                    ui.add_space(4.0);
                }

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("her_new_main_kind")
                        .selected_text(&state.new_main_kind)
                        .width(96.0)
                        .show_ui(ui, |ui| {
                            for k in [
                                "rule",
                                "worldview",
                                "background",
                                "voice",
                                "blind_spot",
                                "workflow_rule",
                                "tool_pattern",
                            ] {
                                ui.selectable_value(&mut state.new_main_kind, k.to_string(), k);
                            }
                        });
                    ui.add(
                        egui::TextEdit::singleline(&mut state.new_main_content)
                            .hint_text("Add a permanent identity rule or trait...")
                            .desired_width(f32::INFINITY),
                    );
                    if theme::outline_button_sized(ui, "Add", [54.0, 24.0]).clicked()
                        && !state.new_main_content.trim().is_empty()
                        && let Some(ref store) = state.store
                    {
                        let _ = store.ui_add_main_memory(
                            persona.id,
                            &state.new_main_kind,
                            &state.new_main_content,
                        );
                        state.new_main_content.clear();
                        state.refresh_selected();
                    }
                });
            });
        });

        ScrollArea::vertical().id_salt("her_soul_right").show(&mut cols[1], |ui| {
            theme::section_frame().show(ui, |ui| {
                ui.label(
                    RichText::new("Interests & Urge Meters")
                        .font(theme::display_font(14.0))
                        .color(p.heading_fg),
                );
                ui.label(
                    RichText::new("When an interest rises past its trigger level, Her naturally researches or writes about it.")
                        .font(theme::stats_font(11.0))
                        .color(p.text_muted),
                );
                ui.add_space(6.0);
                let mut gauges_dirty = false;
                for g in persona.gauges.iter_mut() {
                    theme::card_frame().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(&g.name).font(theme::display_font(12.5)).color(p.heading_fg));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "now {:.0}% | triggers at {:.0}%",
                                        g.value * 100.0,
                                        g.threshold * 100.0
                                    ))
                                    .font(theme::stats_font(11.0))
                                    .color(p.text_secondary),
                                );
                            });
                        });
                        if ui.add(egui::Slider::new(&mut g.value, 0.0..=1.0).text("Current Level")).changed() {
                            gauges_dirty = true;
                        }
                        if ui.add(egui::Slider::new(&mut g.threshold, 0.1..=0.95).text("Trigger Level")).changed() {
                            gauges_dirty = true;
                        }
                        if ui
                            .add(egui::TextEdit::singleline(&mut g.attractor_keywords).desired_width(f32::INFINITY))
                            .changed()
                        {
                            if let Some(ref store) = state.store {
                                g.attractor_emb = store.embed(&g.attractor_keywords);
                            }
                            gauges_dirty = true;
                        }
                    });
                    ui.add_space(4.0);
                }

                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut state.new_gauge_name).hint_text("Interest name").desired_width(110.0));
                    ui.add(egui::TextEdit::singleline(&mut state.new_gauge_kw).hint_text("Keywords / topics she seeks").desired_width(f32::INFINITY));
                    if theme::outline_button_sized(ui, "+ Add", [68.0, 24.0]).clicked()
                        && !state.new_gauge_name.trim().is_empty()
                        && let Some(ref store) = state.store
                    {
                        persona.gauges.push(DriveGauge {
                            name: state.new_gauge_name.trim().to_string(),
                            value: 0.45,
                            rise_per_hour: 0.30,
                            threshold: 0.55,
                            drop_on_satisfy: 0.30,
                            attractor_keywords: state.new_gauge_kw.clone(),
                            attractor_emb: store.embed(&state.new_gauge_kw),
                        });
                        state.new_gauge_name.clear();
                        state.new_gauge_kw.clear();
                        gauges_dirty = true;
                    }
                });
                if gauges_dirty && let Some(ref store) = state.store {
                    let _ = store.save_persona_state(persona.id, None, &persona.gauges, &persona.charnet);
                    state.refresh_selected();
                }
            });

            ui.add_space(10.0);
            theme::section_frame().show(ui, |ui| {
                ui.label(
                    RichText::new("Learned Habit Balance")
                        .font(theme::display_font(14.0))
                        .color(p.heading_fg),
                );
                ui.label(
                    RichText::new("Shows how likely Her is right now to pick each behavior automatically.")
                        .font(theme::stats_font(11.0))
                        .color(p.text_muted),
                );
                ui.add_space(6.0);
                if let Some(ref pf) = state.policy_forward {
                    for (i, act) in MacroDrive::ALL.iter().enumerate() {
                        render_prob_bar(ui, friendly_drive_name(*act), pf.probs[i], p.accent_blue_pill_fg);
                    }
                }
            });
        });
    });
}

fn render_prob_bar(ui: &mut egui::Ui, label: &str, v01: f32, fill: Color32) {
    let p = theme::p();
    let v = v01.clamp(0.0, 1.0);
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(Vec2::new(150.0, 18.0), Layout::left_to_right(Align::Center), |ui| {
            ui.label(RichText::new(label).font(theme::stats_font(11.5)).color(p.text_secondary));
        });
        let w = (ui.available_width() - 48.0).max(60.0);
        let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 12.0), Sense::hover());
        ui.painter().rect_filled(rect, CornerRadius::same(4), p.bg_input);
        let fr = egui::Rect::from_min_size(rect.min, Vec2::new((rect.width() * v).max(2.0), rect.height()));
        ui.painter().rect_filled(fr, CornerRadius::same(4), fill);
        ui.label(RichText::new(format!("{:.0}%", v * 100.0)).font(theme::stats_font(11.0)).color(p.text_primary));
    });
    ui.add_space(3.0);
}

// ------------------------------------------------------------------
// 4. ISOLATED MEMORY CACHES
// ------------------------------------------------------------------

fn render_four_module_memory(ui: &mut egui::Ui, state: &mut HerUiState) {
    let p = theme::p();
    ui.horizontal_wrapped(|ui| {
        if theme::segmented_button(
            ui,
            &format!("Core Rules - Locked ({})", state.main_memories.len()),
            state.memory_tab == MemoryTabKind::MainLocked,
        )
        .clicked()
        {
            state.memory_tab = MemoryTabKind::MainLocked;
        }
        if theme::segmented_button(
            ui,
            &format!("Notes & Writings Cache ({})", state.additional_memories.len()),
            state.memory_tab == MemoryTabKind::AdditionalVault,
        )
        .clicked()
        {
            state.memory_tab = MemoryTabKind::AdditionalVault;
        }
        if theme::segmented_button(
            ui,
            &format!("Web Reading Cache ({})", state.addresses.len()),
            state.memory_tab == MemoryTabKind::Addresses,
        )
        .clicked()
        {
            state.memory_tab = MemoryTabKind::Addresses;
        }
        if theme::segmented_button(
            ui,
            &format!("Opinions ({})", state.opinions.len()),
            state.memory_tab == MemoryTabKind::Opinions,
        )
        .clicked()
        {
            state.memory_tab = MemoryTabKind::Opinions;
        }
        if let (Some(store), Some(persona)) = (&state.store, state.active_persona().cloned()) {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if theme::outline_button_sized(ui, "Open desk.md", [118.0, 28.0]).clicked()
                    && let Ok(desk_path) = store.ensure_desk_file(persona.id, &persona.name)
                {
                    let _ = open_file_externally(&desk_path);
                    state.status_banner = Some(format!("Opened {}", desk_path.display()));
                }
            });
        }
    });
    ui.add_space(10.0);

    match state.memory_tab {
        MemoryTabKind::MainLocked => {
            ScrollArea::vertical().id_salt("her_mem_main").show(ui, |ui| {
                for m in &state.main_memories {
                    theme::card_frame().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            theme::pill_badge(ui, &m.slot_kind, p.accent_purple_bg, p.accent_purple_fg);
                            theme::pill_badge(
                                ui,
                                if m.locked { "Locked" } else { "Unlocked" },
                                p.tag_bg,
                                p.text_muted,
                            );
                        });
                        ui.label(RichText::new(&m.content).color(p.text_primary));
                    });
                    ui.add_space(4.0);
                }
            });
        }
        MemoryTabKind::AdditionalVault => {
            ui.columns(2, |cols| {
                ScrollArea::vertical().id_salt("her_mem_add_list").show(&mut cols[0], |ui| {
                    for item in &state.additional_memories {
                        let sel = Some(item.id) == state.selected_vault_id;
                        theme::selected_row_frame(sel, false).show(ui, |ui| {
                            let r = ui
                                .vertical(|ui| {
                                    ui.horizontal(|ui| {
                                        theme::pill_badge(ui, &item.kind, p.accent_blue_pill_bg, p.accent_blue_pill_fg);
                                        ui.label(RichText::new(&item.title).font(theme::display_font(12.5)).color(p.heading_fg));
                                    });
                                    let preview: String = item.content.chars().take(120).collect();
                                    ui.label(RichText::new(preview).font(theme::stats_font(11.0)).color(p.text_secondary));
                                })
                                .response
                                .interact(Sense::click());
                            if r.clicked() {
                                state.selected_vault_id = Some(item.id);
                                state.selected_vault_body = if !item.vault_path.is_empty() {
                                    std::fs::read_to_string(&item.vault_path)
                                        .unwrap_or_else(|_| item.content.clone())
                                } else {
                                    item.content.clone()
                                };
                            }
                        });
                        ui.add_space(4.0);
                    }
                });
                theme::ai_surface_frame().show(&mut cols[1], |ui| {
                    ScrollArea::vertical().id_salt("her_vault_preview").show(ui, |ui| {
                        if state.selected_vault_body.trim().is_empty() {
                            ui.label(RichText::new("Select a note, writing, or Finished Identity Report on the left to read.").color(p.text_muted));
                        } else {
                            render_message_body_styled(
                                ui,
                                &state.selected_vault_body,
                                OutputRenderMode::Markdown,
                                false,
                                "her_vault_md",
                                true,
                            );
                        }
                    });
                });
            });
        }
        MemoryTabKind::Addresses => {
            ScrollArea::vertical().id_salt("her_mem_addrs").show(ui, |ui| {
                ui.label(
                    RichText::new("Pointer-only cache: saves web addresses + 1-2 sentence summaries while discarding bulky raw HTML.")
                        .font(theme::stats_font(11.5))
                        .color(p.text_muted),
                );
                ui.add_space(6.0);
                if state.addresses.is_empty() {
                    ui.label(RichText::new("No web pages read yet. Start 'Auto-Train (8h)' or 'Do One Step' to fill this cache.").color(p.text_muted));
                    return;
                }
                for a in &state.addresses {
                    theme::card_frame().show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(&a.title).font(theme::display_font(13.0)).color(p.heading_fg));
                            theme::pill_badge(ui, &a.drive_tag, p.tag_bg, p.text_secondary);
                            theme::pill_badge(
                                ui,
                                &format!("Interest {:+.2}", a.dopamine_delta),
                                if a.dopamine_delta >= 0.0 { p.accent_amber_bg } else { p.tag_bg },
                                if a.dopamine_delta >= 0.0 { p.accent_amber_fg } else { p.text_muted },
                            );
                            theme::pill_badge(ui, &format!("Reads {}", a.visit_count), p.tag_bg, p.text_muted);
                        });
                        if a.uri.starts_with("http://") || a.uri.starts_with("https://") {
                            if ui.link(&a.uri).clicked() {
                                ui.ctx().open_url(egui::OpenUrl::new_tab(&a.uri));
                            }
                        } else {
                            ui.label(RichText::new(&a.uri).font(theme::stats_font(11.0)).color(p.text_muted));
                        }
                        ui.label(RichText::new(&a.impression).color(p.text_primary));
                    });
                    ui.add_space(5.0);
                }
            });
        }
        MemoryTabKind::Opinions => {
            let mut adjust_req: Option<(i64, f32)> = None;
            ScrollArea::vertical().id_salt("her_mem_opinions").show(ui, |ui| {
                ui.label(
                    RichText::new("Opinion Ledger: stances formed from study & conversation, with reasoning history when minds change.")
                        .font(theme::stats_font(11.5))
                        .color(p.text_muted),
                );
                ui.add_space(6.0);
                if state.opinions.is_empty() {
                    ui.label(RichText::new("No opinions recorded yet. Auto-Train or discuss a topic to populate this ledger.").color(p.text_muted));
                    return;
                }
                for op in &state.opinions {
                    theme::card_frame().show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(&op.topic).font(theme::display_font(13.0)).color(p.heading_fg));
                            theme::pill_badge(
                                ui,
                                &format!("Conviction {:.0}%", op.conviction * 100.0),
                                p.accent_blue_pill_bg,
                                p.accent_blue_pill_fg,
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if theme::outline_button_sized(ui, "-", [26.0, 22.0]).clicked() {
                                    adjust_req = Some((op.id, -0.10));
                                }
                                if theme::outline_button_sized(ui, "+", [26.0, 22.0]).clicked() {
                                    adjust_req = Some((op.id, 0.10));
                                }
                            });
                        });
                        ui.label(RichText::new(&op.stance).color(p.text_primary));
                        if !op.reasoning.trim().is_empty() {
                            ui.label(
                                RichText::new(format!("Why: {}", op.reasoning))
                                    .font(theme::stats_font(11.0))
                                    .color(p.text_secondary),
                            );
                        }
                        if !op.source_uri.trim().is_empty() {
                            ui.label(
                                RichText::new(&op.source_uri)
                                    .font(theme::stats_font(10.5))
                                    .color(p.text_muted),
                            );
                        }
                    });
                    ui.add_space(5.0);
                }
            });
            if let Some((oid, delta)) = adjust_req
                && let Some(ref store) = state.store
            {
                let _ = store.adjust_conviction(oid, delta, "Adjusted in Memory UI");
                state.refresh_selected();
            }
        }
    }
}

fn render_glass_box_drawer(ui: &mut egui::Ui, state: &HerUiState) {
    let p = theme::p();
    ui.label(
        RichText::new("Glass-Box Reasoning (Last Turn)")
            .font(theme::display_font(13.5))
            .color(p.heading_fg),
    );
    let Some(ref gb) = state.glass_box else {
        ui.label(RichText::new("Send a chat message to inspect gauges, retrieved memories, opinions, candidate filter scores, and agreement guardrail.").font(theme::stats_font(11.0)).color(p.text_muted));
        return;
    };
    ui.horizontal_wrapped(|ui| {
        theme::pill_badge(ui, &gb.persona_name, p.tag_bg, p.heading_fg);
        theme::pill_badge(ui, &format!("State: {}", gb.activity_label), p.tag_bg, p.text_secondary);
        theme::pill_badge(ui, &format!("Familiarity: {}", gb.familiarity_tier), p.accent_blue_pill_bg, p.accent_blue_pill_fg);
        theme::pill_badge(
            ui,
            &format!("Agreement {:.0}%", gb.rolling_agreement_ratio * 100.0),
            if gb.guardrail_triggered { p.accent_amber_bg } else { p.tag_bg },
            if gb.guardrail_triggered { p.accent_amber_fg } else { p.text_secondary },
        );
        if gb.confidence_hedge_triggered {
            theme::pill_badge(
                ui,
                &format!("Confidence Hedge ({:.2})", gb.top_memory_confidence),
                p.accent_amber_bg,
                p.accent_amber_fg,
            );
        } else {
            theme::pill_badge(
                ui,
                &format!("Top Mem Sim {:.2}", gb.top_memory_confidence),
                p.accent_green_bg,
                p.accent_green,
            );
        }
    });
    if !gb.active_gauges.is_empty() {
        let g_line: String = gb
            .active_gauges
            .iter()
            .map(|(n, v)| format!("{n}:{:.0}%", v * 100.0))
            .collect::<Vec<_>>()
            .join(" | ");
        ui.label(RichText::new(format!("Gauges: {g_line}")).font(theme::stats_font(10.5)).color(p.text_muted));
    }
    ui.label(RichText::new(&gb.diurnal_cue).font(theme::stats_font(10.5)).color(p.text_muted));
    if let Some(ref sw) = gb.swap_notice {
        ui.label(RichText::new(sw).font(theme::stats_font(11.0)).color(p.accent_amber_fg));
    }
    if let Some(ref de) = gb.desk_edit_notice {
        ui.label(RichText::new(format!("Desk edit noted: {}", de.chars().take(90).collect::<String>())).font(theme::stats_font(11.0)).color(p.accent_blue_pill_fg));
    }
    if !gb.retrieved_memories.is_empty() {
        ui.label(RichText::new("Retrieved Notes:").font(theme::display_font(11.5)).color(p.heading_fg));
        for (title, sim) in &gb.retrieved_memories {
            ui.label(RichText::new(format!("  • [{sim:.2}] {title}")).font(theme::stats_font(11.0)).color(p.text_secondary));
        }
    }
    if !gb.retrieved_opinions.is_empty() {
        ui.label(RichText::new("Active Opinions:").font(theme::display_font(11.5)).color(p.heading_fg));
        for (top, st, conv) in &gb.retrieved_opinions {
            ui.label(RichText::new(format!("  • {top} ({:.0}%): {st}", conv * 100.0)).font(theme::stats_font(11.0)).color(p.text_secondary));
        }
    }
    if !gb.drafted_candidates.is_empty() {
        ui.label(RichText::new("Persona Filter Candidates (CPU Scoring):").font(theme::display_font(11.5)).color(p.heading_fg));
        for c in &gb.drafted_candidates {
            let mark = if c.chosen { "WINNER" } else { "draft" };
            ui.label(
                RichText::new(format!(
                    "  [{mark} {:+.2}] ({}) \"{}\" [R:{:+.2} Align:{:+.2} AI_Pen:{:.2}]",
                    c.total_score, c.stance, c.preview, c.r_bt, c.spine_align, c.ai_penalty
                ))
                .font(theme::stats_font(10.5))
                .color(if c.chosen { p.accent_green } else { p.text_muted }),
            );
        }
    }
}

fn open_file_externally(path: &std::path::Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        std::process::Command::new("cmd")
            .args(["/C", "start", "", &path.to_string_lossy()])
            .creation_flags(0x0800_0000)
            .spawn()
            .map_err(|e| e.to_string())?;
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg(path)
            .spawn()
            .map_err(|e| e.to_string())?;
        return Ok(());
    }
    #[cfg(all(not(windows), not(target_os = "macos")))]
    {
        std::process::Command::new("xdg-open")
            .arg(path)
            .spawn()
            .map_err(|e| e.to_string())?;
        return Ok(());
    }
}

fn render_web_and_tools_panel(
    ui: &mut egui::Ui,
    state: &mut HerUiState,
    rt: &tokio::runtime::Runtime,
) {
    let p = theme::p();
    theme::section_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new("Web Intelligence, Custom Scripts & MCP Servers")
                    .font(theme::display_font(14.5))
                    .color(p.heading_fg),
            );
            let sc_n = state.tools_config.custom_scripts.len();
            let mcp_n = state.tools_config.mcp_servers.len();
            theme::pill_badge(
                ui,
                &format!("{sc_n} Scripts | {mcp_n} MCP Servers"),
                p.tag_bg,
                p.text_secondary,
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let lbl = if state.show_tools_panel { "Collapse" } else { "Expand" };
                if theme::outline_button_sized(ui, lbl, [88.0, 26.0]).clicked() {
                    state.show_tools_panel = !state.show_tools_panel;
                }
            });
        });

        if !state.show_tools_panel {
            return;
        }

        ui.add_space(4.0);
        ui.label(
            RichText::new("Queries in Chat and Auto-Train automatically combine local model internal memory + built-in Web/DOI/PDF/arXiv + your custom Python/LangChain/Playwright scripts and MCP servers.")
                .font(theme::stats_font(11.5))
                .color(p.text_secondary),
        );
        ui.add_space(6.0);

        let mut changed = false;
        ui.horizontal_wrapped(|ui| {
            changed |= ui
                .checkbox(
                    &mut state.tools_config.live_web_in_chat,
                    "Trigger live lookup in Chat",
                )
                .changed();
            changed |= ui
                .checkbox(
                    &mut state.tools_config.live_tools_in_autotrain,
                    "Use Scripts & MCP in Auto-Train",
                )
                .changed();
            changed |= ui
                .checkbox(
                    &mut state.tools_config.include_builtin_search,
                    "Built-in Web / OpenAlex DOI / arXiv / PDF",
                )
                .changed();
        });
        if changed {
            let _ = tools::save_tools_config(&state.tools_config);
        }

        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            if theme::outline_button_sized(ui, "+ Starter Python Scraper", [178.0, 28.0]).clicked() {
                match tools::ensure_starter_python_scraper_file() {
                    Ok(path) => {
                        let id = "starter_py_scraper".to_string();
                        if !state
                            .tools_config
                            .custom_scripts
                            .iter()
                            .any(|s| s.id == id)
                        {
                            state.tools_config.custom_scripts.push(CustomScriptTool {
                                id,
                                name: "Python Web Scraper".to_string(),
                                description: "Stdlib + optional trafilatura/bs4 live web scraper & DDG search".to_string(),
                                enabled: true,
                                trigger_keywords: "*".to_string(),
                                command: "python".to_string(),
                                args_template: format!(
                                    "\"{}\" --query \"{{query}}\" --url \"{{url}}\"",
                                    path.display()
                                ),
                                timeout_secs: 15,
                                last_status: "Ready".to_string(),
                            });
                            let _ = tools::save_tools_config(&state.tools_config);
                        }
                        state.tools_status_log =
                            format!("Starter Python scraper ready at {}", path.display());
                    }
                    Err(e) => state.tools_status_log = e,
                }
            }

            if theme::outline_button_sized(ui, "+ Starter Python MCP Server", [198.0, 28.0]).clicked() {
                match tools::ensure_starter_mcp_server_file() {
                    Ok(path) => {
                        let id = "starter_mcp_web".to_string();
                        if !state.tools_config.mcp_servers.iter().any(|m| m.id == id) {
                            let cfg = McpServerConfig {
                                id: id.clone(),
                                name: "Starter MCP Web".to_string(),
                                description: "Local MCP stdio server (web_search, fetch_url)".to_string(),
                                enabled: true,
                                transport: McpTransportKind::Stdio,
                                endpoint_or_command: "python".to_string(),
                                args: format!("\"{}\"", path.display()),
                                bearer_token: String::new(),
                                env_vars: Default::default(),
                                discovered_tools: Vec::new(),
                                last_status: "Connecting...".to_string(),
                            };
                            let cfg_clone = cfg.clone();
                            state.tools_config.mcp_servers.push(cfg);
                            let _ = tools::save_tools_config(&state.tools_config);
                            let tx = state.tools_tx.clone();
                            rt.spawn(async move {
                                let client = web::build_client();
                                match tools::mcp_discover_tools(&client, &cfg_clone).await {
                                    Ok(found) => {
                                        let names = found
                                            .iter()
                                            .map(|t| t.name.as_str())
                                            .collect::<Vec<_>>()
                                            .join(", ");
                                        let _ = tx.send(ToolsUiEvent::McpDiscovered {
                                            server_id: id,
                                            ok: true,
                                            tools: found,
                                            message: format!("Connected Starter MCP Web: tools [{names}]"),
                                        });
                                    }
                                    Err(e) => {
                                        let _ = tx.send(ToolsUiEvent::McpDiscovered {
                                            server_id: id,
                                            ok: false,
                                            tools: Vec::new(),
                                            message: format!("Starter MCP connect error: {e}"),
                                        });
                                    }
                                }
                            });
                        }
                    }
                    Err(e) => state.tools_status_log = e,
                }
            }
        });

        ui.add_space(10.0);
        ui.label(
            RichText::new("Custom Scripts (Python / LangChain / Playwright / CLI)")
                .font(theme::display_font(12.5))
                .color(p.heading_fg),
        );
        let mut del_script_idx: Option<usize> = None;
        let mut save_scripts = false;
        for idx in 0..state.tools_config.custom_scripts.len() {
            let s = &mut state.tools_config.custom_scripts[idx];
            theme::card_frame().show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    save_scripts |= ui.checkbox(&mut s.enabled, "").changed();
                    ui.label(RichText::new(&s.name).strong().color(p.heading_fg));
                    if !s.last_status.is_empty() {
                        theme::pill_badge(ui, &s.last_status, p.tag_bg, p.text_secondary);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if theme::outline_button_sized(ui, "Delete", [64.0, 24.0]).clicked() {
                            del_script_idx = Some(idx);
                        }
                        if theme::outline_button_sized(ui, "Test", [58.0, 24.0]).clicked() {
                            let s_clone = s.clone();
                            let tx = state.tools_tx.clone();
                            rt.spawn(async move {
                                match tools::run_custom_script(
                                    &s_clone,
                                    "nonverbal synchrony",
                                    Some("https://en.wikipedia.org/wiki/Nonverbal_communication"),
                                )
                                .await
                                {
                                    Ok(out) => {
                                        let _ = tx.send(ToolsUiEvent::ScriptTestResult {
                                            script_id: s_clone.id,
                                            ok: true,
                                            output: format!("Script '{}' OK:\n{out}", s_clone.name),
                                        });
                                    }
                                    Err(e) => {
                                        let _ = tx.send(ToolsUiEvent::ScriptTestResult {
                                            script_id: s_clone.id,
                                            ok: false,
                                            output: format!("Script '{}' error: {e}", s_clone.name),
                                        });
                                    }
                                }
                            });
                        }
                    });
                });
                ui.label(
                    RichText::new(format!(
                        "{} {}  (triggers: {})",
                        s.command, s.args_template, s.trigger_keywords
                    ))
                    .font(theme::stats_font(11.0))
                    .color(p.text_muted),
                );
            });
            ui.add_space(3.0);
        }
        if let Some(i) = del_script_idx {
            state.tools_config.custom_scripts.remove(i);
            save_scripts = true;
        }
        if save_scripts {
            let _ = tools::save_tools_config(&state.tools_config);
        }

        ui.horizontal_wrapped(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut state.new_script_name)
                    .desired_width(130.0)
                    .hint_text("Name (e.g. LangChain)"),
            );
            ui.add(
                egui::TextEdit::singleline(&mut state.new_script_cmd)
                    .desired_width(90.0)
                    .hint_text("python / node"),
            );
            ui.add(
                egui::TextEdit::singleline(&mut state.new_script_args)
                    .desired_width(280.0)
                    .hint_text("Args ({query}, {url})"),
            );
            ui.add(
                egui::TextEdit::singleline(&mut state.new_script_kw)
                    .desired_width(90.0)
                    .hint_text("Triggers (*)"),
            );
            if theme::outline_button_sized(ui, "Add Script", [92.0, 26.0]).clicked()
                && !state.new_script_name.trim().is_empty()
                && !state.new_script_cmd.trim().is_empty()
            {
                let id = format!("script_{}", now_unix_secs());
                state.tools_config.custom_scripts.push(CustomScriptTool {
                    id,
                    name: state.new_script_name.trim().to_string(),
                    description: "Custom user script".to_string(),
                    enabled: true,
                    trigger_keywords: if state.new_script_kw.trim().is_empty() {
                        "*".to_string()
                    } else {
                        state.new_script_kw.trim().to_string()
                    },
                    command: state.new_script_cmd.trim().to_string(),
                    args_template: state.new_script_args.trim().to_string(),
                    timeout_secs: 15,
                    last_status: String::new(),
                });
                let _ = tools::save_tools_config(&state.tools_config);
                state.new_script_name.clear();
            }
        });

        ui.add_space(10.0);
        ui.label(
            RichText::new("MCP Servers (Model Context Protocol — Stdio or HTTP)")
                .font(theme::display_font(12.5))
                .color(p.heading_fg),
        );
        let mut del_mcp_idx: Option<usize> = None;
        let mut save_mcps = false;
        for idx in 0..state.tools_config.mcp_servers.len() {
            let m = &mut state.tools_config.mcp_servers[idx];
            theme::card_frame().show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    save_mcps |= ui.checkbox(&mut m.enabled, "").changed();
                    ui.label(RichText::new(&m.name).strong().color(p.heading_fg));
                    theme::pill_badge(
                        ui,
                        if m.transport == McpTransportKind::Http {
                            "HTTP"
                        } else {
                            "Stdio"
                        },
                        p.accent_blue_pill_bg,
                        p.accent_blue_pill_fg,
                    );
                    if !m.last_status.is_empty() {
                        theme::pill_badge(ui, &m.last_status, p.tag_bg, p.text_secondary);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if theme::outline_button_sized(ui, "Delete", [64.0, 24.0]).clicked() {
                            del_mcp_idx = Some(idx);
                        }
                        if theme::outline_button_sized(ui, "Connect & List Tools", [148.0, 24.0])
                            .clicked()
                        {
                            let m_clone = m.clone();
                            let tx = state.tools_tx.clone();
                            rt.spawn(async move {
                                let client = web::build_client();
                                match tools::mcp_discover_tools(&client, &m_clone).await {
                                    Ok(found) => {
                                        let names = found
                                            .iter()
                                            .map(|t| t.name.as_str())
                                            .collect::<Vec<_>>()
                                            .join(", ");
                                        let _ = tx.send(ToolsUiEvent::McpDiscovered {
                                            server_id: m_clone.id,
                                            ok: true,
                                            tools: found,
                                            message: format!("MCP '{}' connected: [{names}]", m_clone.name),
                                        });
                                    }
                                    Err(e) => {
                                        let _ = tx.send(ToolsUiEvent::McpDiscovered {
                                            server_id: m_clone.id,
                                            ok: false,
                                            tools: Vec::new(),
                                            message: format!("MCP '{}' error: {e}", m_clone.name),
                                        });
                                    }
                                }
                            });
                        }
                    });
                });
                ui.label(
                    RichText::new(format!("{} {}", m.endpoint_or_command, m.args))
                        .font(theme::stats_font(11.0))
                        .color(p.text_muted),
                );
                if !m.discovered_tools.is_empty() {
                    ui.horizontal_wrapped(|ui| {
                        for t in m.discovered_tools.iter().take(8) {
                            theme::pill_badge(ui, &t.name, p.tag_bg, p.text_secondary);
                        }
                    });
                }
            });
            ui.add_space(3.0);
        }
        if let Some(i) = del_mcp_idx {
            state.tools_config.mcp_servers.remove(i);
            save_mcps = true;
        }
        if save_mcps {
            let _ = tools::save_tools_config(&state.tools_config);
        }

        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut state.new_mcp_is_http, "HTTP");
            ui.add(
                egui::TextEdit::singleline(&mut state.new_mcp_name)
                    .desired_width(120.0)
                    .hint_text("Server name"),
            );
            ui.add(
                egui::TextEdit::singleline(&mut state.new_mcp_endpoint)
                    .desired_width(160.0)
                    .hint_text(if state.new_mcp_is_http {
                        "http://localhost:8000/mcp"
                    } else {
                        "npx / python / uvx"
                    }),
            );
            if !state.new_mcp_is_http {
                ui.add(
                    egui::TextEdit::singleline(&mut state.new_mcp_args)
                        .desired_width(210.0)
                        .hint_text("-y @modelcontextprotocol/server-fetch"),
                );
            } else {
                ui.add(
                    egui::TextEdit::singleline(&mut state.new_mcp_token)
                        .desired_width(150.0)
                        .password(true)
                        .hint_text("Optional Bearer token"),
                );
            }
            if theme::outline_button_sized(ui, "Add MCP", [82.0, 26.0]).clicked()
                && !state.new_mcp_name.trim().is_empty()
                && !state.new_mcp_endpoint.trim().is_empty()
            {
                let id = format!("mcp_{}", now_unix_secs());
                state.tools_config.mcp_servers.push(McpServerConfig {
                    id,
                    name: state.new_mcp_name.trim().to_string(),
                    description: "User MCP Server".to_string(),
                    enabled: true,
                    transport: if state.new_mcp_is_http {
                        McpTransportKind::Http
                    } else {
                        McpTransportKind::Stdio
                    },
                    endpoint_or_command: state.new_mcp_endpoint.trim().to_string(),
                    args: if state.new_mcp_is_http {
                        String::new()
                    } else {
                        state.new_mcp_args.trim().to_string()
                    },
                    bearer_token: state.new_mcp_token.trim().to_string(),
                    env_vars: Default::default(),
                    discovered_tools: Vec::new(),
                    last_status: "Not tested".to_string(),
                });
                let _ = tools::save_tools_config(&state.tools_config);
                state.new_mcp_name.clear();
            }
        });

        if !state.tools_status_log.trim().is_empty() {
            ui.add_space(6.0);
            theme::card_frame().show(ui, |ui| {
                ui.label(
                    RichText::new(&state.tools_status_log)
                        .font(theme::stats_font(11.0))
                        .color(p.text_primary),
                );
            });
        }
    });
}
