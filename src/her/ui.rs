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
    format_duration_hms, parse_feed_items, poll_background_world_touch, run_sleep_digest_pass,
    spawn_autotrain_session, AutoTrainConfig, AutoTrainEvent, AutoTrainProgress,
    FinishedIdentityResult,
};
use crate::her::drives::{tick_gauges, DriveGauge, StarterPreset, UserFrictionTracker};
use crate::her::forge::{
    ask_model_and_forge_persona_live, ensure_margaret_thatcher_seeded_once,
    seed_margaret_thatcher_test_persona, ForgeRequest, ForgedPersonaOutcome,
};
use crate::her::memory::{
    now_unix_secs, AdditionalMemoryRow, AddressMemoryRow,
    FailureCaseRow, FeedSubscriptionRow, HerLogRow, HerMindStore, HypothesisRow, MainMemoryRow,
    MemorySkillRow, OpinionRow, PersonaRow, ProceduralSkillRow, UserBeliefRow,
};
use crate::her::nn::SplitMix64;
use crate::her::policy::{build_state_vec, composite_policy_reward, MacroDrive, PolicyForward};
use crate::her::reward_net::STATE_DIM;
use crate::her::runner::{
    build_llm_client, classify_exit_tone, rolling_agreement_ratio, run_one_step_async,
    separate_thinking_and_answer, spawn_autonomous_runner, split_message_for_pacing,
    stream_her_chat_turn, zone1_frozen_prefix, AutonomousLogEntry, ChatTurnContextMeta,
    GlassBoxSnapshot, HerActivityState, RunnerEvent, SharedActivityState,
};
use crate::her::synth;
use crate::her::tools::{
    self, CustomScriptTool, HerToolsConfig, McpServerConfig, McpToolInfo, McpTransportKind,
};
use crate::her::web;
use crate::markdown::render_message_body_styled;
use crate::server::ServerStatus;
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
    #[allow(dead_code)]
    SoulAndDrives,
    FourModuleMemory,
    ForensicLogs,
}

impl HerSubView {
    pub fn label(self) -> &'static str {
        match self {
            Self::LiveAndChat => "Chat",
            Self::TrainInstincts => "Forge & Train",
            Self::SoulAndDrives => "Identity",
            Self::FourModuleMemory => "Memory",
            Self::ForensicLogs => "Logs",
        }
    }

    pub fn hover_hint(self) -> &'static str {
        match self {
            Self::LiveAndChat => "Single-pass direct chat with compact activity toggle and Options popover.",
            Self::TrainInstincts => "Create or import a persona, choose duration, and run hands-free training.",
            Self::SoulAndDrives => "Edit locked core axioms, 4-scalar mind state, steering, and .charnet export.",
            Self::FourModuleMemory => "Browse Core Rules, Epistemic Memory, Web Cache, Opinions, Hypotheses, Skills, Feeds, and User Model.",
            Self::ForensicLogs => "Filterable SQLite audit trail across errors, embedder status, scraper, verify, and memory events.",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryTabKind {
    MainLocked,
    AdditionalVault,
    Addresses,
    Opinions,
    Hypotheses,
    SkillsAndSynth,
    FeedsAndShelf,
    UserModel,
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
    SkillActionOutcome {
        message: String,
    },
}

#[derive(Debug, Clone)]
pub enum ForgeUiEvent {
    ThinkingClear,
    ThinkingDelta(String),
    Completed {
        outcome: ForgedPersonaOutcome,
        auto_start: bool,
    },
    Error(String),
}

#[derive(Debug, Clone, Default)]
pub struct HerMsgVersion {
    pub text: String,
    pub reasoning: String,
    pub tps: Option<f32>,
    pub ttft_secs: Option<f32>,
    pub gen_secs: Option<f32>,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    pub stop_reason: Option<String>,
    pub filter_badge: Option<String>,
    pub state_vec: Vec<f32>,
    pub reply_proj: Vec<f32>,
    pub ranked_delta: Option<f32>,
    pub db_id: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct HerChatMsg {
    pub is_user: bool,
    pub is_unsolicited: bool,
    pub versions: Vec<HerMsgVersion>,
    pub active_version: usize,
}

impl HerChatMsg {
    pub fn single(is_user: bool, is_unsolicited: bool, text: String, db_id: Option<i64>) -> Self {
        Self {
            is_user,
            is_unsolicited,
            versions: vec![HerMsgVersion {
                text,
                db_id,
                ..Default::default()
            }],
            active_version: 0,
        }
    }

    pub fn cur(&self) -> &HerMsgVersion {
        self.versions
            .get(self.active_version)
            .unwrap_or(&self.versions[0])
    }

    pub fn cur_mut(&mut self) -> &mut HerMsgVersion {
        let idx = self.active_version.min(self.versions.len().saturating_sub(1));
        &mut self.versions[idx]
    }

    pub fn text(&self) -> &str {
        &self.cur().text
    }
}

fn append_capped_thinking(buf: &mut String, chunk: &str) {
    buf.push_str(chunk);
    const MAX_CHARS: usize = 12_000;
    if buf.len() > MAX_CHARS {
        let mut cut = buf.len() - MAX_CHARS;
        while cut < buf.len() && !buf.is_char_boundary(cut) {
            cut += 1;
        }
        buf.drain(..cut);
    }
}

pub(crate) fn format_her_ctx_fill(used: usize, capacity: u32, estimated: bool) -> String {
    let cap = capacity.max(1) as usize;
    let pct = ((used as f64 / cap as f64) * 100.0).min(999.9);
    let prefix = if estimated { "~" } else { "" };
    format!("{prefix}{used} / {cap} ({pct:.1}%)")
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
    pub hypotheses: Vec<HypothesisRow>,
    pub user_beliefs: Vec<UserBeliefRow>,
    pub procedural_skills: Vec<ProceduralSkillRow>,
    pub memory_skills: Vec<MemorySkillRow>,
    pub unresolved_failures: Vec<FailureCaseRow>,
    pub feed_subs: Vec<FeedSubscriptionRow>,
    pub forensic_logs: Vec<HerLogRow>,
    pub log_filter: String,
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
    pub streaming_msg_idx: Option<usize>,
    pub editing_msg_idx: Option<usize>,
    pub editing_msg_draft: String,
    pub expanded_think_msgs: HashSet<usize>,
    pub show_system_prompt: bool,
    pub live_thinking_buf: String,
    pub chat_abort: Option<tokio::task::AbortHandle>,
    pub chat_cancel: Option<crate::server::StreamCancelHandle>,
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
    pub show_filter_debug_pill: bool,
    pub manual_live_lookup: bool,
    pub her_thinking_enabled: bool,
    pub confirm_delete_persona: Option<i64>,
    pub logged_embedder_error: Option<String>,

    // Step 3-5 Continuity, Glass-Box & Natural Pacing
    pub show_glass_box: bool,
    pub glass_box: Option<GlassBoxSnapshot>,
    pub pending_repair_note: Option<String>,
    pub agreement_samples: Vec<f32>,
    pub natural_pacing_enabled: bool,
    pub paced_beats_queue: Vec<PacedBeat>,
    pub live_activity_label: String,

    // Cognitive Architecture Pass 1-3 UI controls
    pub friction_tracker: UserFrictionTracker,
    pub new_hypothesis_claim: String,
    pub new_feed_url: String,
    pub new_feed_kind: String,
    pub new_feed_topic: String,
    pub new_belief_key: String,
    pub new_belief_value: String,
    pub new_belief_kind: String,
    pub synth_task_input: String,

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
            hypotheses: Vec::new(),
            user_beliefs: Vec::new(),
            procedural_skills: Vec::new(),
            memory_skills: Vec::new(),
            unresolved_failures: Vec::new(),
            feed_subs: Vec::new(),
            forensic_logs: Vec::new(),
            log_filter: "All".to_string(),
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
            streaming_msg_idx: None,
            editing_msg_idx: None,
            editing_msg_draft: String::new(),
            expanded_think_msgs: HashSet::new(),
            show_system_prompt: false,
            live_thinking_buf: String::new(),
            chat_abort: None,
            chat_cancel: None,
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
            persona_filter_enabled: false,
            show_filter_debug_pill: false,
            manual_live_lookup: false,
            her_thinking_enabled: false,
            confirm_delete_persona: None,
            logged_embedder_error: None,
            show_glass_box: false,
            glass_box: None,
            pending_repair_note: None,
            agreement_samples: Vec::new(),
            natural_pacing_enabled: false,
            paced_beats_queue: Vec::new(),
            live_activity_label: "idle".to_string(),
            friction_tracker: UserFrictionTracker::default(),
            new_hypothesis_claim: String::new(),
            new_feed_url: String::new(),
            new_feed_kind: "rss".to_string(),
            new_feed_topic: String::new(),
            new_belief_key: String::new(),
            new_belief_value: String::new(),
            new_belief_kind: "interest".to_string(),
            synth_task_input: String::new(),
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
        if let Some(pid) = st.selected_persona_id {
            load_persona_chat_history(&mut st, pid);
        }
        st
    }

    pub fn shutdown_background(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.runner_abort.take() {
            h.abort();
        }
        if let Some(c) = self.chat_cancel.take() {
            c.cancel();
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
        self.streaming_msg_idx = None;
        self.bootstrap_running = false;
        self.autotrain_running = false;
        self.autotrain_paused = false;
    }

    pub fn stop_chat_stream(&mut self) {
        if let Some(c) = self.chat_cancel.take() {
            c.cancel();
        }
        if let Some(h) = self.chat_abort.take() {
            h.abort();
        }
        self.chat_streaming = false;
        self.streaming_msg_idx = None;
        self.preempt_flag.store(false, Ordering::Release);
        self.paced_beats_queue.clear();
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
            self.hypotheses.clear();
            self.user_beliefs.clear();
            self.procedural_skills.clear();
            self.memory_skills.clear();
            self.unresolved_failures.clear();
            self.feed_subs.clear();
            self.forensic_logs.clear();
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
        self.hypotheses = store.list_hypotheses(pid, 80).unwrap_or_default();
        self.user_beliefs = store.list_user_beliefs(pid, false, 120).unwrap_or_default();
        self.procedural_skills = store.list_procedural_skills(pid).unwrap_or_default();
        self.memory_skills = store.list_memory_skills(pid, false).unwrap_or_default();
        self.unresolved_failures = store.list_unresolved_failures(pid, 40).unwrap_or_default();
        self.feed_subs = store.list_feed_subscriptions(pid).unwrap_or_default();
        self.forensic_logs = store.list_logs(pid, Some(&self.log_filter), 200).unwrap_or_default();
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
                        versions: vec![HerMsgVersion {
                            text: msg,
                            state_vec: sv,
                            reply_proj: proj,
                            ..Default::default()
                        }],
                        active_version: 0,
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
                    let target_idx = self
                        .streaming_msg_idx
                        .or_else(|| self.chat_messages.len().checked_sub(1));
                    if let Some(ti) = target_idx
                        && let Some(msg) = self.chat_messages.get_mut(ti)
                        && !msg.is_user
                    {
                        msg.cur_mut().filter_badge = Some(format!(
                            "Filter: {} ({} drafts, {:+.2})",
                            chosen_stance, candidate_count, score
                        ));
                    }
                    ctx.request_repaint();
                }
                RunnerEvent::ChatReasoningDelta(tok) => {
                    if !self.chat_streaming {
                        continue;
                    }
                    let target_idx = self
                        .streaming_msg_idx
                        .or_else(|| self.chat_messages.len().checked_sub(1));
                    if let Some(ti) = target_idx
                        && let Some(msg) = self.chat_messages.get_mut(ti)
                        && !msg.is_user
                    {
                        msg.cur_mut().reasoning.push_str(&tok);
                    }
                    ctx.request_repaint();
                }
                RunnerEvent::ChatDelta(tok) => {
                    if !self.chat_streaming {
                        continue;
                    }
                    let target_idx = self
                        .streaming_msg_idx
                        .or_else(|| self.chat_messages.len().checked_sub(1));
                    if let Some(ti) = target_idx
                        && let Some(msg) = self.chat_messages.get_mut(ti)
                        && !msg.is_user
                    {
                        msg.cur_mut().text.push_str(&tok);
                    }
                    ctx.request_repaint();
                }
                RunnerEvent::ChatDone {
                    tps,
                    ttft_secs,
                    gen_secs,
                    stop_reason,
                    prompt_tokens,
                    completion_tokens,
                    user_db_id,
                    assistant_db_id,
                    state_vec,
                    reply_proj,
                } => {
                    if !self.chat_streaming {
                        continue;
                    }
                    let target_idx = self
                        .streaming_msg_idx
                        .or_else(|| self.chat_messages.len().checked_sub(1));
                    if let Some(ti) = target_idx {
                        if let Some(uid) = user_db_id
                            && ti > 0
                            && let Some(um) = self.chat_messages.get_mut(ti - 1)
                            && um.is_user
                        {
                            um.cur_mut().db_id = Some(uid);
                        }
                        if let Some(msg) = self.chat_messages.get_mut(ti)
                            && !msg.is_user
                        {
                            let v = msg.cur_mut();
                            v.tps = tps;
                            v.ttft_secs = ttft_secs;
                            v.gen_secs = Some(gen_secs);
                            v.stop_reason = stop_reason;
                            v.prompt_tokens = prompt_tokens;
                            v.completion_tokens = completion_tokens;
                            if let Some(aid) = assistant_db_id {
                                v.db_id = Some(aid);
                            }
                            v.state_vec = state_vec;
                            v.reply_proj = reply_proj;
                            if self.natural_pacing_enabled {
                                let beats = split_message_for_pacing(&v.text);
                                if beats.len() >= 2 {
                                    v.text = beats[0].clone();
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
                    }
                    self.chat_streaming = false;
                    self.streaming_msg_idx = None;
                    self.chat_abort = None;
                    self.chat_cancel = None;
                    self.preempt_flag.store(false, Ordering::Release);
                    need_refresh = true;
                    ctx.request_repaint();
                }
                RunnerEvent::Error(err) => {
                    if self.chat_streaming {
                        let target_idx = self
                            .streaming_msg_idx
                            .or_else(|| self.chat_messages.len().checked_sub(1));
                        if let Some(ti) = target_idx
                            && let Some(msg) = self.chat_messages.get_mut(ti)
                            && !msg.is_user
                            && msg.text().is_empty()
                        {
                            msg.cur_mut().text = format!("[Model message error: {err}]");
                        }
                        self.chat_streaming = false;
                        self.streaming_msg_idx = None;
                        self.chat_abort = None;
                        self.chat_cancel = None;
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
                AutoTrainEvent::ThinkingClear => {
                    self.live_thinking_buf.clear();
                    ctx.request_repaint();
                }
                AutoTrainEvent::ThinkingDelta(chunk) => {
                    append_capped_thinking(&mut self.live_thinking_buf, &chunk);
                    ctx.request_repaint();
                }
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
                ToolsUiEvent::SkillActionOutcome { message } => {
                    self.status_banner = Some(message);
                    need_refresh = true;
                    ctx.request_repaint();
                }
            }
        }

        while let Ok(fev) = self.forge_rx.try_recv() {
            match fev {
                ForgeUiEvent::ThinkingClear => {
                    self.live_thinking_buf.clear();
                    ctx.request_repaint();
                }
                ForgeUiEvent::ThinkingDelta(chunk) => {
                    append_capped_thinking(&mut self.live_thinking_buf, &chunk);
                    ctx.request_repaint();
                }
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
                    self.refresh_all();
                    if let Some(pid) = self.selected_persona_id {
                        load_persona_chat_history(self, pid);
                    }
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

        // Surface any fastembed initialization error directly into SQLite her_logs (category = 'Error')
        if let (Some(store), Some(pid)) = (&self.store, self.selected_persona_id)
            && let Some(emb_err) = store.embedder_last_error()
            && self.logged_embedder_error.as_deref() != Some(emb_err.as_str())
        {
            self.logged_embedder_error = Some(emb_err.clone());
            let _ = store.append_log(pid, "Error", &format!("fastembed init failed: {emb_err}"), "{}");
            need_refresh = true;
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

fn pill_hover(ui: &mut egui::Ui, text: &str, bg: Color32, fg: Color32, hint: &str) {
    ui.horizontal(|ui| {
        theme::pill_badge(ui, text, bg, fg);
    })
    .response
    .on_hover_text(hint);
}

pub fn render_her_view(
    ui: &mut egui::Ui,
    state: &mut HerUiState,
    rt: &tokio::runtime::Runtime,
    host: &str,
    port: u16,
    srv_status: ServerStatus,
    loaded_model_name: &str,
    active_n_ctx: u32,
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
                    let v = last.cur_mut();
                    if !v.text.is_empty() {
                        v.text.push_str("\n\n");
                    }
                    v.text.push_str(&beat.chunk);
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
                    render_live_and_chat(
                        ui,
                        state,
                        rt,
                        host,
                        port,
                        srv_status,
                        loaded_model_name,
                        active_n_ctx,
                    );
                }
                HerSubView::TrainInstincts => {
                    render_autotrain_and_coach(ui, state, rt, host, port, srv_status);
                }
                HerSubView::SoulAndDrives => {
                    render_soul_and_drives(ui, state);
                }
                HerSubView::FourModuleMemory => {
                    render_four_module_memory(ui, state, rt, host, port, srv_status);
                }
                HerSubView::ForensicLogs => {
                    render_forensic_logs_tab(ui, state);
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
                    if let Some(store) = state.store.clone() {
                        let _ = store.set_active_persona(new_id);
                    }
                    reset_persona_transient_state(state, new_id);
                    state.refresh_selected();
                }

                if theme::outline_button_sized(ui, "Load File", [78.0, 26.0])
                    .on_hover_text("Load a portable .charnet or 3-tier epistemic .json persona pack (upserts cleanly by name).")
                    .clicked()
                {
                    open_charnet_file_loader(state);
                }

                let folder_hint = state
                    .store
                    .as_ref()
                    .map(|store| {
                        let dir = state
                            .active_persona()
                            .map(|pr| store.persona_vault_dir(pr.id))
                            .unwrap_or_else(|| store.vault_root_dir().to_path_buf());
                        format!("Open Her's character folder in Explorer:\n{}", dir.display())
                    })
                    .unwrap_or_else(|| "Open Her's character folder in Explorer.".to_string());
                if theme::outline_button_sized(ui, "Folder", [58.0, 26.0])
                    .on_hover_text(folder_hint)
                    .clicked()
                {
                    open_character_folder(state);
                }

                ui.separator();

                for tab in [
                    HerSubView::LiveAndChat,
                    HerSubView::TrainInstincts,
                    HerSubView::FourModuleMemory,
                    HerSubView::ForensicLogs,
                ] {
                    if theme::segmented_button(ui, tab.label(), state.subview == tab)
                        .on_hover_text(tab.hover_hint())
                        .clicked()
                    {
                        state.subview = tab;
                        state.refresh_selected();
                    }
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let short_model = if srv_status == ServerStatus::Ready && !loaded_model_name.trim().is_empty() {
                        loaded_model_name
                            .split(['/', '\\'])
                            .next_back()
                            .unwrap_or(loaded_model_name)
                            .trim_end_matches(".gguf")
                            .chars()
                            .take(18)
                            .collect::<String>()
                    } else if srv_status == ServerStatus::Starting {
                        "Starting".to_string()
                    } else {
                        "No Model".to_string()
                    };
                    let act_label = if state.autotrain_running {
                        "Training"
                    } else if state.chat_streaming {
                        "Replying"
                    } else if state.live_activity_label == "idle" {
                        "Idle"
                    } else {
                        &state.live_activity_label
                    };
                    let (bg, fg) = if srv_status == ServerStatus::Ready {
                        (p.accent_green_bg, p.accent_green)
                    } else if srv_status == ServerStatus::Starting {
                        (p.accent_amber_bg, p.accent_amber_fg)
                    } else {
                        (p.tag_bg, p.text_muted)
                    };
                    let emb_status = state
                        .store
                        .as_ref()
                        .map(|s| {
                            let lbl = s.embedder_label();
                            if let Some(err) = s.embedder_last_error() {
                                format!("{lbl} ({err})")
                            } else {
                                lbl.to_string()
                            }
                        })
                        .unwrap_or_else(|| "unavailable".to_string());
                    let active_scripts = state.tools_config.custom_scripts.iter().filter(|s| s.enabled).count();
                    let active_mcps = state.tools_config.mcp_servers.iter().filter(|m| m.enabled).count();
                    let state_line = state
                        .active_persona()
                        .map(|pr| {
                            format!(
                                "State: energy={:.2} trust={:.2} irritation={:.2} fatigue={:.2}",
                                pr.mind_state.energy,
                                pr.mind_state.trust,
                                pr.mind_state.irritation,
                                pr.mind_state.topic_fatigue
                            )
                        })
                        .unwrap_or_default();
                    let hover = format!(
                        "Model: {}\nEmbedder: {}\nTools: {} script(s), {} MCP(s)\n{}",
                        if loaded_model_name.trim().is_empty() {
                            "none loaded"
                        } else {
                            loaded_model_name
                        },
                        emb_status,
                        active_scripts,
                        active_mcps,
                        state_line
                    );
                    pill_hover(ui, &format!("{short_model} · {act_label}"), bg, fg, &hover);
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
    active_n_ctx: u32,
) {
    let p = theme::p();
    let Some(pid) = state.selected_persona_id else {
        return;
    };

    // Clean 3-control Chat Toolbar: Mind toggle | Activity toggle | Options popover
    ui.horizontal(|ui| {
        if !state.loop_running {
            ui.add_enabled_ui(srv_status == ServerStatus::Ready && !state.autotrain_running, |ui| {
                if theme::outline_button_sized(ui, "Mind: Paused", [112.0, 28.0])
                    .on_hover_text("Click to start paced background curiosity, feed polling, and project shelf checks.")
                    .on_disabled_hover_text("Load a model in Local Server or pause Auto-Train to start the background mind.")
                    .clicked()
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
        } else if theme::primary_blue_button(ui, "Mind: Active")
            .on_hover_text("Background mind is running on CPU. Click to pause immediately.")
            .clicked()
        {
            state.stop_idle_runner_only();
        }

        if theme::outline_button_sized(
            ui,
            if state.stream_collapsed {
                "Activity"
            } else {
                "Hide Activity"
            },
            [108.0, 28.0],
        )
        .on_hover_text("Shows or hides the side panel for live mind activity and Glass-Box inspection.")
        .clicked()
        {
            state.stream_collapsed = !state.stream_collapsed;
        }

        let opts_btn = theme::outline_button_sized(ui, "Options", [84.0, 28.0])
            .on_hover_text("Opens secondary controls: Do One Step, Glass-Box, debug pill, pacing, tools, undo, cache cleanup, and embedder retry.");
        egui::Popup::menu(&opts_btn)
            .width(240.0)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .show(|ui| {
                ui.add_enabled_ui(srv_status == ServerStatus::Ready && !state.autotrain_running, |ui| {
                    if ui
                        .button("Do One Step")
                        .on_hover_text("Runs one immediate autonomous thought, browse, or write cycle.")
                        .clicked()
                    {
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
                ui.checkbox(&mut state.show_glass_box, "Glass-Box Inspector")
                    .on_hover_text("Shows active state, retrieved memories, and verification details inside the Activity panel.");
                ui.checkbox(&mut state.her_thinking_enabled, "Allow Thinking in Chat (128 tok cap)")
                    .on_hover_text("Off by default for fast instant conversation. Enable to allow a brief 128-token thought trace before replies.");
                ui.checkbox(&mut state.show_filter_debug_pill, "Show Filter Debug Pill")
                    .on_hover_text("Displays the internal filter badge on assistant messages (off by default for clean chat).");
                if ui
                    .checkbox(&mut state.natural_pacing_enabled, "Natural Message Pacing")
                    .on_hover_text("Reveals multi-paragraph replies sequentially with brief natural pauses.")
                    .changed()
                    && !state.natural_pacing_enabled
                {
                    while !state.paced_beats_queue.is_empty() {
                        let beat = state.paced_beats_queue.remove(0);
                        if let Some(last) = state.chat_messages.last_mut()
                            && !last.is_user
                        {
                            let v = last.cur_mut();
                            if !v.text.is_empty() {
                                v.text.push_str("\n\n");
                            }
                            v.text.push_str(&beat.chunk);
                        }
                    }
                }
                if ui
                    .checkbox(&mut state.manual_live_lookup, "Force Live Web & Tools")
                    .on_hover_text("When enabled, triggers web/script/MCP lookup on every chat message instead of only explicit URLs or search cues.")
                    .changed()
                {}
                if ui
                    .checkbox(&mut state.tools_config.live_web_in_chat, "Allow Explicit Web Lookups")
                    .on_hover_text("Allows URLs and explicit search cues in chat to trigger live lookups.")
                    .changed()
                {
                    let _ = tools::save_tools_config(&state.tools_config);
                }
                ui.separator();
                if ui
                    .button("Undo & Retry Last Turn")
                    .on_hover_text("Rolls back the last chat turn cleanly from SQLite memory and puts your prompt back in the composer.")
                    .clicked()
                    && !state.chat_streaming
                    && let Some(ref store) = state.store
                {
                    let _ = store.rollback_last_turn(pid);
                    if state.chat_messages.last().is_some_and(|m| !m.is_user) {
                        state.chat_messages.pop();
                    }
                    if let Some(last_u) = state.chat_messages.last()
                        && last_u.is_user
                    {
                        let retry_text = last_u.text().to_string();
                        state.chat_messages.pop();
                        state.chat_input = retry_text;
                    }
                    state.status_banner = Some("Undid last turn cleanly from memory".into());
                    state.refresh_selected();
                }
                if ui
                    .button("Clean Web Cache")
                    .on_hover_text("Deduplicates links, compresses old conflict notes into scar residues, and decays stale 7-day beliefs.")
                    .clicked()
                    && let Some(ref store) = state.store
                {
                    match store.consolidate_addresses(pid) {
                        Ok(rep) => {
                            state.status_banner = Some(format!(
                                "Cleaned Cache: merged {} links, pruned {} orphans, decayed {} beliefs",
                                rep.merged_addresses, rep.pruned_orphans, rep.decayed_beliefs
                            ));
                            state.refresh_selected();
                        }
                        Err(e) => state.status_banner = Some(e),
                    }
                }
                if ui
                    .button("Retry Semantic Embedder")
                    .on_hover_text("Retries loading fastembed AllMiniLML6V2Q from app_data_dir/fastembed_cache/.")
                    .clicked()
                    && let Some(ref store) = state.store
                {
                    state.logged_embedder_error = None;
                    store.retry_semantic_embedder();
                    state.status_banner = Some("Retrying fastembed AllMiniLML6V2Q initialization...".into());
                }
            });
    });

    ui.add_space(8.0);

    if state.stream_collapsed {
        let full_w = ui.available_width().max(240.0);
        ui.set_max_width(full_w);
        render_chat_column(
            ui,
            state,
            rt,
            pid,
            host,
            port,
            srv_status,
            loaded_model_name,
            active_n_ctx,
            full_w,
        );
    } else {
        let total_w = ui.available_width().max(420.0);
        let gap = 12.0;
        let chat_col_w = ((total_w - gap) * 0.56).max(260.0);
        let side_col_w = (total_w - gap - chat_col_w).max(180.0);
        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(
                egui::vec2(chat_col_w, ui.available_height().max(240.0)),
                Layout::top_down(Align::LEFT),
                |ui| {
                    ui.set_max_width(chat_col_w);
                    render_chat_column(
                        ui,
                        state,
                        rt,
                        pid,
                        host,
                        port,
                        srv_status,
                        loaded_model_name,
                        active_n_ctx,
                        chat_col_w,
                    );
                },
            );
            ui.add_space(gap);
            ui.allocate_ui_with_layout(
                egui::vec2(side_col_w, ui.available_height().max(240.0)),
                Layout::top_down(Align::LEFT),
                |ui| {
                    ui.set_max_width(side_col_w);
                    theme::section_frame().show(ui, |ui| {
                        ui.set_max_width((side_col_w - 20.0).max(140.0));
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
            },
            );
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
    active_n_ctx: u32,
    col_w: f32,
) {
    let p = theme::p();
    let inner_col_w = (col_w - 22.0).max(220.0);
    ui.set_max_width(col_w);
    theme::section_frame().show(ui, |ui| {
        ui.set_max_width(inner_col_w);
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Direct Chat")
                    .font(theme::display_font(13.5))
                    .color(p.heading_fg),
            );
            if let Some(pr) = state.active_persona() {
                ui.label(
                    RichText::new(format!(
                        "· E {:.0}% · T {:.0}% · I {:.0}% · F {:.0}%",
                        pr.mind_state.energy * 100.0,
                        pr.mind_state.trust * 100.0,
                        pr.mind_state.irritation * 100.0,
                        pr.mind_state.topic_fatigue * 100.0,
                    ))
                    .font(theme::stats_font(10.5))
                    .color(p.text_muted),
                )
                .on_hover_text("Deterministic 4-scalar mind state: Energy · Trust · Irritation · Topic Fatigue.");
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let lbl = if state.show_system_prompt {
                    "Hide Prompt"
                } else {
                    "System Prompt"
                };
                if theme::outline_button_sized(ui, lbl, [104.0, 22.0])
                    .on_hover_text("Inspect or copy the persistent Zone 1 system prompt compiled from model knowledge and pre-grounding.")
                    .clicked()
                {
                    state.show_system_prompt = !state.show_system_prompt;
                }
            });
        });

        if state.show_system_prompt
            && let Some(pr) = state.active_persona()
        {
            let sys_prompt = zone1_frozen_prefix(&pr.name, &state.main_memories);
            ui.add_space(4.0);
            Frame::new()
                .fill(p.bg_input)
                .stroke(Stroke::new(1.0, p.border_subtle))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(8.0)
                .show(ui, |ui| {
                    ui.set_max_width((inner_col_w - 16.0).max(160.0));
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Persistent Zone 1 System Prompt")
                                .font(theme::display_font(11.5))
                                .color(p.accent_blue_pill_fg),
                        );
                        if theme::outline_button_sized(ui, "Copy", [52.0, 20.0])
                            .on_hover_text("Copy the persistent persona system prompt to clipboard.")
                            .clicked()
                        {
                            ui.ctx().copy_text(sys_prompt.clone());
                            state.status_banner = Some("Copied persistent system prompt.".into());
                        }
                    });
                    ScrollArea::vertical()
                        .id_salt(("her_sys_prompt_scroll", pid))
                        .max_height(110.0)
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&sys_prompt)
                                        .font(theme::stats_font(10.5))
                                        .color(p.text_secondary),
                                )
                                .wrap(),
                            );
                        });
                });
        }
        ui.add_space(6.0);

        // Reserve room cleanly for composer (54), quick action row (26), and metrics strip (36).
        let reserve_h = if state.show_system_prompt { 150.0 } else { 142.0 };
        let chat_h = (ui.available_height() - reserve_h).max(160.0);
        let mut online_feedback: Option<(usize, f32)> = None;
        let mut delete_idx: Option<usize> = None;
        let mut save_edit: Option<(usize, String)> = None;
        let mut regen_idx: Option<usize> = None;
        let mut continue_idx: Option<usize> = None;
        let mut switch_ver: Option<(usize, isize)> = None;
        let mut toggle_think: Option<usize> = None;
        let mut cancel_edit = false;
        let mut start_edit: Option<(usize, String)> = None;
        let mut copy_msg: Option<String> = None;
        let total_msgs = state.chat_messages.len();
        let persona_label = state
            .active_persona()
            .map(|pr| pr.name.clone())
            .unwrap_or_else(|| "Her".to_string());

        ScrollArea::vertical()
            .id_salt(("her_chat_feed", pid))
            .max_height(chat_h)
            .min_scrolled_height(chat_h)
            .stick_to_bottom(true)
            .show(ui, |ui| {
                ui.set_max_width(inner_col_w);
                if state.chat_messages.is_empty() {
                    ui.label(
                        RichText::new("Message Her anytime — even while 8-hour Auto-Training runs in the background, your message takes priority and uses what she has read.")
                            .color(p.text_muted),
                    );
                }
                let chat_streaming_now = state.chat_streaming;
                let streaming_idx_now = state.streaming_msg_idx;
                let show_filter_pill = state.show_filter_debug_pill;
                for (i, msg) in state.chat_messages.iter().enumerate() {
                    let cur = msg.cur();
                    let is_this_streaming =
                        chat_streaming_now && streaming_idx_now == Some(i);
                    let is_editing = state.editing_msg_idx == Some(i);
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
                        ui.set_max_width((inner_col_w - 22.0).max(180.0));
                        ui.horizontal_wrapped(|ui| {
                            let who = if msg.is_user {
                                "You"
                            } else if msg.is_unsolicited {
                                "Her (Reached Out)"
                            } else {
                                persona_label.as_str()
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
                            if !msg.is_user {
                                let mut parts = Vec::new();
                                if let Some(pt) = cur.prompt_tokens {
                                    parts.push(format!("{pt} in"));
                                }
                                if let Some(ct) = cur.completion_tokens {
                                    parts.push(format!("{ct} out"));
                                }
                                if let Some(tps) = cur.tps {
                                    parts.push(format!("{tps:.1} tok/s"));
                                }
                                if !parts.is_empty() {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(parts.join(" · "))
                                                .font(theme::stats_font(10.5))
                                                .color(p.text_muted),
                                        )
                                        .wrap(),
                                    );
                                }
                            }
                            if show_filter_pill
                                && let Some(ref fbadge) = cur.filter_badge
                            {
                                theme::pill_badge(
                                    ui,
                                    fbadge,
                                    p.accent_purple_bg,
                                    p.accent_purple_fg,
                                );
                            }
                            if msg.versions.len() > 1 {
                                let prev_on = msg.active_version > 0 && !is_this_streaming;
                                ui.add_enabled_ui(prev_on, |ui| {
                                    if theme::outline_button_sized(ui, "<", [22.0, 20.0])
                                        .on_hover_text("Previous version")
                                        .clicked()
                                    {
                                        switch_ver = Some((i, -1));
                                    }
                                });
                                ui.label(
                                    RichText::new(format!("{}/{}", msg.active_version + 1, msg.versions.len()))
                                        .font(theme::stats_font(10.5))
                                        .color(p.text_muted),
                                );
                                let next_on =
                                    msg.active_version + 1 < msg.versions.len() && !is_this_streaming;
                                ui.add_enabled_ui(next_on, |ui| {
                                    if theme::outline_button_sized(ui, ">", [22.0, 20.0])
                                        .on_hover_text("Next version")
                                        .clicked()
                                    {
                                        switch_ver = Some((i, 1));
                                    }
                                });
                            }
                            if !msg.is_user && (!cur.reply_proj.is_empty() || msg.is_unsolicited) {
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
                                    if let Some(r) = cur.ranked_delta {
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

                        // Live collapsible Thinking block inside assistant bubbles
                        let (embedded_think, stripped) = separate_thinking_and_answer(
                            &cur.text,
                            if cur.reasoning.trim().is_empty() {
                                None
                            } else {
                                Some(cur.reasoning.as_str())
                            },
                        );
                        if !msg.is_user
                            && (embedded_think.is_some()
                                || (is_this_streaming && stripped.trim().is_empty()))
                        {
                            let think_txt = embedded_think.unwrap_or_default();
                            let auto_open = is_this_streaming && stripped.trim().is_empty();
                            let is_open =
                                auto_open || state.expanded_think_msgs.contains(&i);
                            ui.add_space(3.0);
                            Frame::new()
                                .fill(p.bg_input)
                                .stroke(Stroke::new(1.0, p.border_subtle))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(6.0)
                                .show(ui, |ui| {
                                    ui.set_max_width((inner_col_w - 38.0).max(160.0));
                                    let hdr = if is_this_streaming && stripped.trim().is_empty() {
                                        format!(
                                            "{} Thinking... ({} chars)",
                                            if is_open { "v" } else { ">" },
                                            think_txt.len()
                                        )
                                    } else {
                                        format!(
                                            "{} Thinking ({} chars)",
                                            if is_open { "v" } else { ">" },
                                            think_txt.len()
                                        )
                                    };
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new(hdr)
                                                    .font(theme::stats_font(10.5))
                                                    .color(p.accent_blue_pill_fg),
                                            )
                                            .frame(false),
                                        )
                                        .clicked()
                                    {
                                        toggle_think = Some(i);
                                    }
                                    if is_open {
                                        ScrollArea::vertical()
                                            .id_salt(("her_msg_think", pid, i))
                                            .max_height(130.0)
                                            .stick_to_bottom(is_this_streaming)
                                            .show(ui, |ui| {
                                                let shown_t = if think_txt.trim().is_empty() {
                                                    "Waiting for first thought token..."
                                                } else {
                                                    think_txt.trim()
                                                };
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(shown_t)
                                                            .font(theme::stats_font(10.5))
                                                            .color(p.text_muted),
                                                    )
                                                    .wrap(),
                                                );
                                            });
                                    }
                                });
                        }

                        if is_editing {
                            ui.add_space(4.0);
                            let edit_w = (inner_col_w - 30.0).max(160.0);
                            ui.add(
                                egui::TextEdit::multiline(&mut state.editing_msg_draft)
                                    .desired_width(edit_w)
                                    .desired_rows(3),
                            );
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                if theme::primary_blue_button(ui, "Save").clicked() {
                                    save_edit = Some((i, state.editing_msg_draft.clone()));
                                }
                                if theme::outline_button_sized(ui, "Cancel", [62.0, 22.0]).clicked() {
                                    cancel_edit = true;
                                }
                            });
                        } else {
                            let shown = if !stripped.trim().is_empty() {
                                stripped.as_str()
                            } else if is_this_streaming {
                                ""
                            } else {
                                cur.text.as_str()
                            };
                            if !shown.is_empty() {
                                render_message_body_styled(
                                    ui,
                                    shown,
                                    OutputRenderMode::Markdown,
                                    false,
                                    &format!("her_chat_m_{i}_{}", msg.active_version),
                                    !msg.is_user,
                                );
                            } else if is_this_streaming && cur.reasoning.trim().is_empty() {
                                ui.label(
                                    RichText::new("Generating...")
                                        .font(theme::stats_font(11.0))
                                        .color(p.text_muted),
                                );
                            }
                        }

                        // Main-chat parity per-message action row
                        if !is_editing && !is_this_streaming {
                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                if theme::outline_button_sized(ui, "Copy", [44.0, 20.0])
                                    .on_hover_text("Copy message text to clipboard.")
                                    .clicked()
                                {
                                    copy_msg = Some(cur.text.clone());
                                }
                                if theme::outline_button_sized(ui, "Edit", [40.0, 20.0])
                                    .on_hover_text("Edit this message inline and update SQLite chat memory.")
                                    .clicked()
                                {
                                    start_edit = Some((i, cur.text.clone()));
                                }
                                if !msg.is_user && !chat_streaming_now && srv_status == ServerStatus::Ready {
                                    if theme::outline_button_sized(ui, "Regenerate", [78.0, 20.0])
                                        .on_hover_text("Generate a new version of this reply while preserving previous versions (< 1/2 >).")
                                        .clicked()
                                    {
                                        regen_idx = Some(i);
                                    }
                                    if i + 1 == total_msgs
                                        && theme::outline_button_sized(ui, "Continue", [64.0, 20.0])
                                            .on_hover_text("Continue generating seamlessly from the end of this reply.")
                                            .clicked()
                                    {
                                        continue_idx = Some(i);
                                    }
                                }
                                if !chat_streaming_now
                                    && theme::tinted_outline_button_sized(
                                        ui,
                                        "Delete",
                                        p.accent_red_bg,
                                        p.accent_red,
                                        p.accent_red,
                                        [50.0, 20.0],
                                    )
                                    .on_hover_text("Remove this message from the chat view and SQLite memory.")
                                    .clicked()
                                {
                                    delete_idx = Some(i);
                                }
                            });
                        }
                    });
                    ui.add_space(6.0);
                }
            });

        if let Some(ti) = toggle_think {
            if state.expanded_think_msgs.contains(&ti) {
                state.expanded_think_msgs.remove(&ti);
            } else {
                state.expanded_think_msgs.insert(ti);
            }
        }
        if cancel_edit {
            state.editing_msg_idx = None;
            state.editing_msg_draft.clear();
        }
        if let Some((ei, txt)) = start_edit {
            state.editing_msg_idx = Some(ei);
            state.editing_msg_draft = txt;
        }
        if let Some(txt) = copy_msg {
            ui.ctx().copy_text(txt);
            state.status_banner = Some("Copied message.".into());
        }

        if let Some((idx, dir)) = switch_ver
            && let Some(msg) = state.chat_messages.get_mut(idx)
        {
            let next = (msg.active_version as isize + dir)
                .clamp(0, msg.versions.len().saturating_sub(1) as isize) as usize;
            msg.active_version = next;
        }

        if let Some((idx, new_txt)) = save_edit
            && let Some(msg) = state.chat_messages.get_mut(idx)
        {
            let clean = new_txt.trim().to_string();
            let db_id = msg.cur().db_id;
            msg.cur_mut().text = clean.clone();
            if let (Some(store), Some(id)) = (&state.store, db_id) {
                let _ = store.update_additional_memory_content(id, &clean);
            }
            state.editing_msg_idx = None;
            state.editing_msg_draft.clear();
            state.status_banner = Some("Updated message.".into());
        }

        if let Some(idx) = delete_idx
            && idx < state.chat_messages.len()
        {
            let db_id = state.chat_messages[idx].cur().db_id;
            if let (Some(store), Some(id)) = (&state.store, db_id) {
                let _ = store.delete_additional_memory(id);
            }
            state.chat_messages.remove(idx);
            state.editing_msg_idx = None;
            state.status_banner = Some("Deleted message.".into());
        }

        if let Some((idx, delta)) = online_feedback
            && let (Some(store), Some(mut persona)) =
                (&state.store, state.active_persona().cloned())
        {
            let prev_user_ctx: String = if idx > 0 {
                state
                    .chat_messages
                    .get(idx - 1)
                    .map(|m| m.text().to_string())
                    .unwrap_or_default()
            } else {
                String::new()
            };
            if let Some(msg) = state.chat_messages.get_mut(idx)
                && msg.cur().state_vec.len() == STATE_DIM
            {
                let mut sv = [0.0_f32; STATE_DIM];
                sv.copy_from_slice(&msg.cur().state_vec);
                let msg_text = msg.cur().text.clone();
                let reply_proj = msg.cur().reply_proj.clone();
                let is_unsol = msg.is_unsolicited;
                let mut rng = SplitMix64::new(now_unix_secs() as u64 ^ (pid as u64));
                let ai_anchor = String::from(
                    "As an AI language model, here are several balanced objective points to consider.",
                );
                let src_tag = if is_unsol {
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
                        &msg_text,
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
                        &[msg_text.clone()],
                        MacroDrive::ContactUser as usize,
                        src_tag,
                        &mut rng,
                    );
                    let fk = if is_unsol { "meh" } else { "off" };
                    let _ = store.record_failure_case(pid, &prev_user_ctx, &msg_text, fk);
                    if !is_unsol {
                        state.pending_repair_note = Some(
                            "Previous reply felt off-tone/cliché — stay grounded in lived voice and avoid generic helper phrasing.".to_string(),
                        );
                    }
                }
                persona.mind_state.apply_feedback(delta > 0.0);
                let _ = store.save_mind_state(pid, &persona.mind_state);
                if is_unsol {
                    let r_bt = if !reply_proj.is_empty() {
                        persona.charnet.reward_net.score(&sv, &reply_proj)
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
                msg.cur_mut().ranked_delta = Some(delta);
                let rollback_alert = store
                    .record_feedback_and_check_rollback(pid, delta > 0.0)
                    .ok()
                    .flatten();
                state.status_banner = Some(if let Some(alert) = rollback_alert {
                    alert
                } else if is_unsol {
                    if delta > 0.0 {
                        "Glad (+): reinforced unsolicited initiation drive & filter".to_string()
                    } else {
                        "Meh (-): quieted initiation frequency & recorded failure case".to_string()
                    }
                } else if delta > 0.0 {
                    "Trained Filter (+): reinforced authentic voice".to_string()
                } else {
                    "Trained Filter (-): stored repair cue & failure case for SleepDigest".to_string()
                });
                state.refresh_selected();
            }
        }

        // Bottom quick actions when idle + last msg is assistant
        ui.add_space(4.0);
        if !state.chat_streaming
            && srv_status == ServerStatus::Ready
            && state.chat_messages.last().is_some_and(|m| !m.is_user)
        {
            let last_i = state.chat_messages.len() - 1;
            ui.horizontal_wrapped(|ui| {
                if theme::outline_button_sized(ui, "Regenerate", [84.0, 22.0])
                    .on_hover_text("Roll back the last reply in SQLite and generate a fresh version (< 1/2 >).")
                    .clicked()
                {
                    regen_idx = Some(last_i);
                }
                if theme::outline_button_sized(ui, "Continue", [72.0, 22.0])
                    .on_hover_text("Continue generating seamlessly from the end of the last reply.")
                    .clicked()
                {
                    continue_idx = Some(last_i);
                }
                if theme::outline_button_sized(ui, "Undo & Retry", [88.0, 22.0])
                    .on_hover_text("Remove the last turn from memory and restore your message to the input box.")
                    .clicked()
                    && let Some(ref store) = state.store
                {
                    let _ = store.rollback_last_turn(pid);
                    if state.chat_messages.last().is_some_and(|m| !m.is_user) {
                        state.chat_messages.pop();
                    }
                    if let Some(last_u) = state.chat_messages.last()
                        && last_u.is_user
                    {
                        let retry_text = last_u.text().to_string();
                        state.chat_messages.pop();
                        state.chat_input = retry_text;
                    }
                    state.refresh_selected();
                }
            });
            ui.add_space(4.0);
        }

        let mut send = false;
        ui.horizontal(|ui| {
            let w = (ui.available_width() - 88.0).max(120.0);
            let her_composer_id = ui.make_persistent_id(("her_chat_composer", pid));
            // Allow typing or Ctrl+V paste without clicking the composer first
            if !ui.ctx().memory(|m| m.focused().is_some()) {
                let wants_focus = ui.ctx().input(|i| {
                    i.key_pressed(egui::Key::Backspace)
                        || i.events.iter().any(|ev| {
                            matches!(ev, egui::Event::Paste(_))
                                || (!i.modifiers.ctrl
                                    && !i.modifiers.alt
                                    && !i.modifiers.command
                                    && matches!(ev, egui::Event::Text(_)))
                        })
                });
                if wants_focus {
                    ui.ctx().memory_mut(|m| m.request_focus(her_composer_id));
                }
            }
            let resp = ui.add_sized(
                [w, 54.0],
                egui::TextEdit::multiline(&mut state.chat_input)
                    .id(her_composer_id)
                    .desired_width(w)
                    .desired_rows(2)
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
            if state.chat_streaming {
                if theme::tinted_outline_button_sized(
                    ui,
                    "Stop",
                    p.accent_red_bg,
                    p.accent_red,
                    p.accent_red,
                    [76.0, 54.0],
                )
                .on_hover_text("Stop generating reply immediately.")
                .clicked()
                {
                    state.stop_chat_stream();
                }
            } else {
                ui.add_enabled_ui(
                    !state.chat_input.trim().is_empty() && srv_status == ServerStatus::Ready,
                    |ui| {
                        if theme::primary_blue_button_sized(ui, "Send", [76.0, 54.0]).clicked() {
                            send = true;
                        }
                    },
                );
            }
        });

        // Bottom metrics strip matching Main Chat (ttft, gen t, tok/s, stop reason, tokens, ctx fill)
        ui.add_space(4.0);
        let last_ai = state
            .chat_messages
            .iter()
            .rev()
            .find(|m| !m.is_user)
            .map(|m| m.cur());
        let z1_len = state
            .active_persona()
            .map(|pr| zone1_frozen_prefix(&pr.name, &state.main_memories).len())
            .unwrap_or(0);
        let est_total_toks = (z1_len
            + state
                .chat_messages
                .iter()
                .map(|m| m.text().len() + 16)
                .sum::<usize>())
            .div_ceil(4);
        let (ctx_used, is_est) = match last_ai.and_then(|v| {
            v.prompt_tokens
                .map(|pt| pt as usize + v.completion_tokens.unwrap_or(0) as usize)
        }) {
            Some(exact) => (exact, false),
            None => (est_total_toks, true),
        };
        let metric_items = [
            (
                "ttft:",
                last_ai
                    .and_then(|v| v.ttft_secs)
                    .map(|s| format!("{s:.2}s"))
                    .unwrap_or_else(|| "-".into()),
            ),
            (
                "gen t:",
                last_ai
                    .and_then(|v| v.gen_secs)
                    .map(|s| format!("{s:.2}s"))
                    .unwrap_or_else(|| "-".into()),
            ),
            (
                "speed:",
                last_ai
                    .and_then(|v| v.tps)
                    .map(|s| format!("{s:.2} tok/s"))
                    .unwrap_or_else(|| "-".into()),
            ),
            (
                "stop:",
                last_ai
                    .and_then(|v| v.stop_reason.clone())
                    .unwrap_or_else(|| "-".into()),
            ),
            (
                "in / out:",
                format!(
                    "{} / {}",
                    last_ai
                        .and_then(|v| v.prompt_tokens)
                        .map(|n| n.to_string())
                        .unwrap_or_else(|| "-".into()),
                    last_ai
                        .and_then(|v| v.completion_tokens)
                        .map(|n| n.to_string())
                        .unwrap_or_else(|| "-".into()),
                ),
            ),
            (
                "ctx filled:",
                format_her_ctx_fill(ctx_used, active_n_ctx.max(2048), is_est),
            ),
        ];
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;
            for (k, v) in metric_items {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    ui.label(
                        RichText::new(k)
                            .font(theme::stats_font(10.0))
                            .color(p.text_muted),
                    );
                    ui.label(
                        RichText::new(v)
                            .font(theme::stats_font(10.5))
                            .color(p.text_secondary),
                    );
                });
            }
        });

        // Dispatch Regenerate / Continue / Send cleanly
        let mut launch: Option<(usize, Vec<(bool, String)>, String, Option<String>, Option<i64>)> =
            None;

        if let Some(idx) = regen_idx
            && let Some(store) = state.store.clone()
        {
            if let Some((u_idx, u_txt)) = state.chat_messages[..idx]
                .iter()
                .enumerate()
                .rev()
                .find(|(_, m)| m.is_user)
                .map(|(ui_, m)| (ui_, m.text().to_string()))
            {
                let hist: Vec<(bool, String)> = state.chat_messages[..u_idx]
                    .iter()
                    .map(|m| (m.is_user, m.text().to_string()))
                    .collect();
                if idx + 1 == state.chat_messages.len() {
                    let _ = store.rollback_last_turn(pid);
                }
                if let Some(msg) = state.chat_messages.get_mut(idx) {
                    msg.versions.push(HerMsgVersion::default());
                    msg.active_version = msg.versions.len() - 1;
                }
                launch = Some((idx, hist, u_txt, None, None));
            }
        } else if let Some(idx) = continue_idx
            && let Some(msg) = state.chat_messages.get(idx)
        {
            let prefix = msg.text().to_string();
            let db_id = msg.cur().db_id;
            let hist: Vec<(bool, String)> = state.chat_messages[..=idx]
                .iter()
                .map(|m| (m.is_user, m.text().to_string()))
                .collect();
            launch = Some((idx, hist, String::new(), Some(prefix), db_id));
        } else if send {
            let user_text = state.chat_input.trim().to_string();
            state.chat_input.clear();
            let hist: Vec<(bool, String)> = state
                .chat_messages
                .iter()
                .map(|m| (m.is_user, m.text().to_string()))
                .collect();
            state
                .chat_messages
                .push(HerChatMsg::single(true, false, user_text.clone(), None));
            state
                .chat_messages
                .push(HerChatMsg::single(false, false, String::new(), None));
            let ai_idx = state.chat_messages.len() - 1;
            launch = Some((ai_idx, hist, user_text, None, None));
        }

        if let Some((ai_idx, hist, user_text, continue_prefix, continue_db_id)) = launch
            && let Some(store) = state.store.clone()
        {
            state.preempt_flag.store(true, Ordering::Release);
            state.paced_beats_queue.clear();
            let friction_signals = if continue_prefix.is_none() && !user_text.is_empty() {
                let u_emb = store.embed(&user_text);
                let u_words = user_text.split_whitespace().count();
                let prev_reply = state
                    .chat_messages
                    .iter()
                    .rev()
                    .find(|m| !m.is_user && !m.text().is_empty())
                    .map(|m| m.text())
                    .unwrap_or("");
                let is_tense = classify_exit_tone(&user_text, prev_reply) == "tense";
                state.friction_tracker.observe_turn(
                    now_unix_secs(),
                    u_words,
                    &u_emb,
                    is_tense,
                )
            } else {
                Default::default()
            };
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
                active_n_ctx: active_n_ctx.max(2048),
                persona_filter_enabled: state.persona_filter_enabled,
                manual_live_lookup: state.manual_live_lookup && continue_prefix.is_none(),
                pending_repair_note: state.pending_repair_note.clone(),
                rolling_agreement_ratio: rolling_agreement_ratio(&state.agreement_samples),
                interrupted_activity: interrupted,
                friction_signals,
                continue_assistant_prefix: continue_prefix,
                continue_assistant_db_id: continue_db_id,
                thinking_enabled: state.her_thinking_enabled,
                thinking_budget: 128,
            };
            state.stop_chat_stream();
            let cancel = crate::server::StreamCancelHandle::new();
            state.chat_cancel = Some(cancel.clone());
            state.chat_streaming = true;
            state.streaming_msg_idx = Some(ai_idx);
            let h = rt.spawn(stream_her_chat_turn(
                store.clone(),
                pid,
                host.to_string(),
                port,
                hist,
                user_text,
                state.current_focus.clone(),
                ctx_meta,
                cancel,
                state.runner_tx.clone(),
            ));
            state.chat_abort = Some(h.abort_handle());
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
                                state.live_thinking_buf.clear();
                                state.status_banner = Some("Asking loaded model what this person loves & building plan...".into());
                                let req = ForgeRequest {
                                    person_name: state.forge_name_input.clone(),
                                    features: state.forge_features_input.clone(),
                                };
                                let h_s = host.to_string();
                                let tx = state.forge_tx.clone();
                                rt.spawn(async move {
                                    let _ = tx.send(ForgeUiEvent::ThinkingClear);
                                    let tx_th = tx.clone();
                                    match ask_model_and_forge_persona_live(
                                        &store,
                                        &h_s,
                                        port,
                                        req,
                                        move |chunk| {
                                            let _ = tx_th.send(ForgeUiEvent::ThinkingDelta(chunk.to_string()));
                                        },
                                    )
                                    .await
                                    {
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

                            if theme::primary_blue_button(ui, "Become & Train")
                                .on_hover_text("Asks the loaded model what this person cares about, writes first-person rules, and starts background training.")
                                .on_disabled_hover_text("Load a model in Local Server and enter a person name or traits first.")
                                .clicked()
                                && let Some(store) = state.store.clone()
                            {
                                state.forge_loading = true;
                                state.live_thinking_buf.clear();
                                state.status_banner = Some("Analyzing person with model & preparing auto-training...".into());
                                let req = ForgeRequest {
                                    person_name: state.forge_name_input.clone(),
                                    features: state.forge_features_input.clone(),
                                };
                                let h_s = host.to_string();
                                let tx = state.forge_tx.clone();
                                rt.spawn(async move {
                                    let _ = tx.send(ForgeUiEvent::ThinkingClear);
                                    let tx_th = tx.clone();
                                    match ask_model_and_forge_persona_live(
                                        &store,
                                        &h_s,
                                        port,
                                        req,
                                        move |chunk| {
                                            let _ = tx_th.send(ForgeUiEvent::ThinkingDelta(chunk.to_string()));
                                        },
                                    )
                                    .await
                                    {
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
                        if theme::outline_button_sized(ui, "Import JSON / .charnet", [158.0, 28.0])
                            .on_hover_text("Imports a 3-tier epistemic .json pack or portable .charnet file, upserting by normalized persona name.")
                            .clicked()
                        {
                            open_charnet_file_loader(state);
                        }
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
                ui.scope(|ui| {
                    let vis = ui.visuals_mut();
                    vis.widgets.inactive.bg_fill = egui::Color32::from_rgb(56, 66, 84);
                    vis.widgets.inactive.bg_stroke = Stroke::new(1.0, p.border_strong);
                    vis.widgets.hovered.bg_fill = egui::Color32::from_rgb(76, 92, 120);
                    ui.horizontal(|ui| {
                        ui.add_enabled_ui(!state.autotrain_running, |ui| {
                            ui.add(
                                egui::Slider::new(&mut state.autotrain_hours, 0.25..=24.0)
                                    .step_by(0.25)
                                    .text("Hours"),
                            )
                            .on_hover_text("Sets total target duration for background training.");
                        });
                    });
                    ui.add_enabled_ui(!state.autotrain_running, |ui| {
                        ui.add(
                            egui::Slider::new(&mut state.autotrain_pace_secs, 3..=60)
                                .text("Cooldown (sec) between cycles"),
                        )
                        .on_hover_text("Pause between autonomous training cycles so GPU stays responsive.");
                    });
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
                            let card_w = ui.available_width().max(160.0);
                            ui.set_max_width(card_w);
                            ui.label(
                                RichText::new("Finished Identity Ready!")
                                    .font(theme::display_font(14.0))
                                    .color(p.accent_green),
                            );
                            ui.add(
                                egui::Label::new(RichText::new(&fin.summary).color(p.text_primary))
                                    .wrap(),
                            );
                            ui.add(
                                egui::Label::new(
                                    RichText::new(format!("Soul File: {}", fin.identity_path))
                                        .font(theme::stats_font(11.0))
                                        .color(p.text_secondary),
                                )
                                .wrap(),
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
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(if state.forge_loading || state.autotrain_running {
                            "Live Thinking (streaming)"
                        } else {
                            "Live Thinking"
                        })
                        .font(theme::display_font(12.5))
                        .color(p.accent_blue_pill_fg),
                    );
                    if !state.live_thinking_buf.is_empty()
                        && theme::outline_button_sized(ui, "Clear", [52.0, 20.0])
                            .on_hover_text("Clear the live thinking buffer.")
                            .clicked()
                    {
                        state.live_thinking_buf.clear();
                    }
                });
                Frame::new()
                    .fill(p.bg_input)
                    .stroke(Stroke::new(1.0, p.border_subtle))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(8.0)
                    .show(ui, |ui| {
                        let box_w = ui.available_width().max(160.0);
                        ui.set_max_width(box_w);
                        ScrollArea::vertical()
                            .id_salt("her_live_thinking_scroll")
                            .max_height(155.0)
                            .min_scrolled_height(90.0)
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                ui.set_max_width((box_w - 12.0).max(120.0));
                                if state.live_thinking_buf.trim().is_empty() {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new("Model thinking tokens from 'Become & Train' and each study cycle stream here live.")
                                                .font(theme::stats_font(10.5))
                                                .color(p.text_muted),
                                        )
                                        .wrap(),
                                    );
                                } else {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&state.live_thinking_buf)
                                                .font(theme::stats_font(10.5))
                                                .color(p.text_secondary),
                                        )
                                        .wrap(),
                                    );
                                }
                            });
                    });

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
                    if theme::primary_blue_button(ui, "Save Soul File (.charnet)").clicked() {
                        save_charnet_file_dialog(state, persona.id, &persona.name);
                    }
                    if theme::outline_button_sized(ui, "Load Soul File (.charnet)", [164.0, 30.0]).clicked() {
                        open_charnet_file_loader(state);
                    }
                    if theme::outline_button_sized(ui, "Open Character Folder", [156.0, 30.0])
                        .on_hover_text("Opens this character's folder containing desk.md, vault artifacts, and synth scripts.")
                        .clicked()
                    {
                        open_character_folder(state);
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
                        if let Some(store) = state.store.clone() {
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
                            if let Some(store) = state.store.clone() {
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

fn render_four_module_memory(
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
    ui.horizontal_wrapped(|ui| {
        if theme::segmented_button(
            ui,
            &format!("Core Rules - Locked ({})", state.main_memories.len()),
            state.memory_tab == MemoryTabKind::MainLocked,
        )
        .on_hover_text("Immutable core worldview, voice, workflow rules, blind spots, and tool habits frozen at Zone 1.")
        .clicked()
        {
            state.memory_tab = MemoryTabKind::MainLocked;
        }
        if theme::segmented_button(
            ui,
            &format!("Notes & Writings ({})", state.additional_memories.len()),
            state.memory_tab == MemoryTabKind::AdditionalVault,
        )
        .on_hover_text("Fluid notes, open questions, artifacts, callbacks, scar residues, and 15 voice exemplars.")
        .clicked()
        {
            state.memory_tab = MemoryTabKind::AdditionalVault;
        }
        if theme::segmented_button(
            ui,
            &format!("Web Cache ({})", state.addresses.len()),
            state.memory_tab == MemoryTabKind::Addresses,
        )
        .on_hover_text("Pointer-only web index storing URIs, distilled impressions, and coverage tags.")
        .clicked()
        {
            state.memory_tab = MemoryTabKind::Addresses;
        }
        if theme::segmented_button(
            ui,
            &format!("Opinions ({})", state.opinions.len()),
            state.memory_tab == MemoryTabKind::Opinions,
        )
        .on_hover_text("Tracked convictions with reasoning provenance and manual conviction adjustment.")
        .clicked()
        {
            state.memory_tab = MemoryTabKind::Opinions;
        }
        if theme::segmented_button(
            ui,
            &format!("Hypotheses ({})", state.hypotheses.len()),
            state.memory_tab == MemoryTabKind::Hypotheses,
        )
        .on_hover_text("Falsifiable active, confirmed, and refuted theses tested with counter-evidence.")
        .clicked()
        {
            state.memory_tab = MemoryTabKind::Hypotheses;
        }
        if theme::segmented_button(
            ui,
            &format!("Skills & Synth ({}/{})", state.memory_skills.iter().filter(|s| s.active).count(), state.procedural_skills.len()),
            state.memory_tab == MemoryTabKind::SkillsAndSynth,
        )
        .on_hover_text("Inspect versioned memory digestion skills (with rollback) and sandboxed Python procedural tools.")
        .clicked()
        {
            state.memory_tab = MemoryTabKind::SkillsAndSynth;
        }
        if theme::segmented_button(
            ui,
            &format!("Feeds & Shelf ({})", state.feed_subs.iter().filter(|f| f.active).count()),
            state.memory_tab == MemoryTabKind::FeedsAndShelf,
        )
        .on_hover_text("Self-managed RSS/arXiv/Reddit feed subscriptions (max 5) and optional Read-Only Project Shelf.")
        .clicked()
        {
            state.memory_tab = MemoryTabKind::FeedsAndShelf;
        }
        if theme::segmented_button(
            ui,
            &format!("User Model ({})", state.user_beliefs.iter().filter(|b| b.valid_until.is_none()).count()),
            state.memory_tab == MemoryTabKind::UserModel,
        )
        .on_hover_text("Transparent Theory of Mind ledger showing what Her currently infers about your goals, skepticism, and interests.")
        .clicked()
        {
            state.memory_tab = MemoryTabKind::UserModel;
        }
        if let (Some(store), Some(persona)) = (state.store.clone(), state.active_persona().cloned()) {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if state.confirm_delete_persona == Some(persona.id) {
                    if theme::tinted_outline_button_sized(
                        ui,
                        "Confirm Delete",
                        p.accent_red_bg,
                        p.accent_red,
                        p.accent_red,
                        [114.0, 28.0],
                    )
                    .on_hover_text("Permanently deletes this persona and its folder from SQLite.")
                    .clicked()
                    {
                        state.shutdown_background();
                        let _ = store.delete_persona(persona.id);
                        state.confirm_delete_persona = None;
                        state.selected_persona_id = None;
                        state.chat_messages.clear();
                        state.activity_logs.clear();
                        state.refresh_all();
                        if let Some(new_pid) = state.selected_persona_id {
                            load_persona_chat_history(state, new_pid);
                        }
                        state.status_banner = Some(format!("Deleted persona '{}'", persona.name));
                    }
                    if theme::outline_button_sized(ui, "Cancel", [64.0, 28.0])
                        .on_hover_text("Cancels persona deletion.")
                        .clicked()
                    {
                        state.confirm_delete_persona = None;
                    }
                } else if theme::tinted_outline_button_sized(
                    ui,
                    "Delete Persona",
                    p.accent_red_bg,
                    p.accent_red,
                    p.accent_red,
                    [114.0, 28.0],
                )
                .on_hover_text("Removes this persona cleanly (asks for confirmation first).")
                .clicked()
                {
                    state.confirm_delete_persona = Some(persona.id);
                }
                if theme::outline_button_sized(ui, "Open desk.md", [118.0, 28.0])
                    .on_hover_text("Opens Her's bidirectional shared desk.md scratchpad file externally.")
                    .clicked()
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
        MemoryTabKind::Hypotheses => {
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut state.new_hypothesis_claim)
                        .hint_text("Enter a testable, falsifiable claim for Her to test with counter-evidence...")
                        .desired_width(f32::INFINITY),
                )
                .on_hover_text("Propose a falsifiable claim; idle study cycles actively search for refuting counter-evidence.");
                if theme::primary_blue_button(ui, "+ Add Hypothesis")
                    .on_hover_text("Adds an active hypothesis (50% starting confidence) tested chronologically from oldest to newest.")
                    .clicked()
                    && !state.new_hypothesis_claim.trim().is_empty()
                    && let Some(ref store) = state.store
                {
                    let _ = store.upsert_hypothesis(pid, &state.new_hypothesis_claim, "Manual", 0.55);
                    state.new_hypothesis_claim.clear();
                    state.refresh_selected();
                }
            });
            ui.add_space(6.0);
            let mut ev_action: Option<(i64, bool)> = None;
            ScrollArea::vertical().id_salt("her_mem_hypotheses").show(ui, |ui| {
                if state.hypotheses.is_empty() {
                    ui.label(RichText::new("No hypotheses yet. Add a testable thesis above.").color(p.text_muted));
                    return;
                }
                for h in &state.hypotheses {
                    theme::card_frame().show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            let (bg, fg) = match h.status.as_str() {
                                "confirmed" => (p.accent_green_bg, p.accent_green),
                                "refuted" => (p.accent_red_bg, p.accent_red),
                                _ => (p.accent_blue_pill_bg, p.accent_blue_pill_fg),
                            };
                            pill_hover(
                                ui,
                                &h.status.to_uppercase(),
                                bg,
                                fg,
                                "Status flips to REFUTED if confidence drops below 25% or CONFIRMED >= 88% with 2+ supporting refs.",
                            );
                            pill_hover(
                                ui,
                                &format!("Conf {:.0}%", h.confidence * 100.0),
                                p.tag_bg,
                                p.heading_fg,
                                "Current epistemic confidence adjusted by supporting vs falsifying evidence.",
                            );
                            pill_hover(
                                ui,
                                &format!("+{} / -{} refs", h.supporting_refs.len(), h.falsifying_refs.len()),
                                p.tag_bg,
                                p.text_secondary,
                                "Count of supporting vs falsifying references logged.",
                            );
                            if !h.drive_name.is_empty() {
                                theme::pill_badge(ui, &h.drive_name, p.tag_bg, p.text_muted);
                            }
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if theme::outline_button_sized(ui, "Counter -", [78.0, 22.0])
                                    .on_hover_text("Records manual counter-evidence (-0.18 confidence); marks Refuted below 25%.")
                                    .clicked()
                                {
                                    ev_action = Some((h.id, false));
                                }
                                if theme::outline_button_sized(ui, "Support +", [78.0, 22.0])
                                    .on_hover_text("Records manual supporting evidence (+0.15 confidence).")
                                    .clicked()
                                {
                                    ev_action = Some((h.id, true));
                                }
                            });
                        });
                        ui.label(RichText::new(&h.claim).color(p.text_primary));
                        render_prob_bar(ui, "Confidence", h.confidence, p.accent_blue_pill_fg);
                    });
                    ui.add_space(4.0);
                }
            });
            if let Some((hid, sup)) = ev_action
                && let Some(ref store) = state.store
            {
                let _ = store.record_hypothesis_evidence(
                    hid,
                    sup,
                    "manual://ui",
                    if sup { 0.15 } else { 0.18 },
                    if sup { "Confirmed manually" } else { "Challenged manually" },
                );
                state.refresh_selected();
            }
        }
        MemoryTabKind::SkillsAndSynth => {
            ui.columns(2, |cols| {
                // LEFT: Evolving Memory Skills + Failure Queue + SleepDigest
                theme::section_frame().show(&mut cols[0], |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("Memory Skills & Rollback Lock")
                                .font(theme::display_font(13.5))
                                .color(p.heading_fg),
                        )
                        .on_hover_text("Self-evolving memory digestion procedures protected by automatic 10-turn quality rollback.");
                        pill_hover(
                            ui,
                            &format!("Unresolved Failures: {}", state.unresolved_failures.len()),
                            if state.unresolved_failures.len() >= 3 { p.accent_amber_bg } else { p.tag_bg },
                            if state.unresolved_failures.len() >= 3 { p.accent_amber_fg } else { p.text_secondary },
                            "Off, Meh, and Audit Bluff turns queue here; >=3 trigger Designer skill mutation during SleepDigest.",
                        );
                        ui.add_enabled_ui(srv_status == ServerStatus::Ready, |ui| {
                            if theme::outline_button_sized(ui, "Run SleepDigest", [122.0, 24.0])
                                .on_hover_text("Runs consolidation, weekly belief decay, skill evolution, and silent cross-persona cross-examination now.")
                                .clicked()
                                && let Some(store) = state.store.clone()
                            {
                                let h_s = host.to_string();
                                let tx = state.tools_tx.clone();
                                rt.spawn(async move {
                                    let llm_c = build_llm_client(60);
                                    let msg = match run_sleep_digest_pass(&llm_c, &store, pid, &h_s, port).await {
                                        Ok((r, notes)) => format!(
                                            "SleepDigest finished (decayed {} beliefs). {}",
                                            r.decayed_beliefs,
                                            notes.join(" | ")
                                        ),
                                        Err(e) => format!("SleepDigest error: {e}"),
                                    };
                                    let _ = tx.send(ToolsUiEvent::SkillActionOutcome { message: msg });
                                });
                            }
                        });
                    });
                    ui.add_space(6.0);
                    let mut rollback_skill: Option<String> = None;
                    ScrollArea::vertical().id_salt("her_mem_skills_list").show(ui, |ui| {
                        for sk in state.memory_skills.iter().filter(|s| s.active) {
                            theme::card_frame().show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(RichText::new(&sk.skill_name).font(theme::display_font(12.5)).color(p.heading_fg));
                                    pill_hover(
                                        ui,
                                        &format!("v{}", sk.version),
                                        p.accent_blue_pill_bg,
                                        p.accent_blue_pill_fg,
                                        "Version incremented automatically when Designer tightens the skill from failure cases.",
                                    );
                                    theme::pill_badge(ui, &format!("uses {}", sk.uses), p.tag_bg, p.text_muted);
                                    if sk.version > 1 {
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            if theme::outline_button_sized(ui, "Rollback", [74.0, 22.0])
                                                .on_hover_text("Reverts this skill immediately back to v(n-1).")
                                                .clicked()
                                            {
                                                rollback_skill = Some(sk.skill_name.clone());
                                            }
                                        });
                                    }
                                });
                                ui.label(RichText::new(&sk.prompt_template).font(theme::stats_font(11.0)).color(p.text_secondary));
                            });
                            ui.add_space(4.0);
                        }
                    });
                    if let Some(sname) = rollback_skill
                        && let Some(ref store) = state.store
                    {
                        let _ = store.rollback_memory_skill(pid, &sname);
                        state.refresh_selected();
                    }
                });

                // RIGHT: Sandboxed Python Procedural Micro-Tools
                theme::section_frame().show(&mut cols[1], |ui| {
                    ui.label(
                        RichText::new("Sandboxed Python Micro-Tools")
                            .font(theme::display_font(13.5))
                            .color(p.heading_fg),
                    )
                    .on_hover_text("Scripts pass strict AST allowlisting, execute solely inside ./scratch with an 8s timeout, and persist only after exit code 0.");
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut state.synth_task_input)
                                .hint_text("Task for new sandboxed Python tool (e.g. compute compound inflation variance)...")
                                .desired_width(f32::INFINITY),
                        );
                        ui.add_enabled_ui(srv_status == ServerStatus::Ready && !state.synth_task_input.trim().is_empty(), |ui| {
                            if theme::primary_blue_button(ui, "Synth & Test")
                                .on_hover_text("Generates Python code via LLM, validates AST safety, and runs up to 3 repair tries inside scratch/.")
                                .clicked()
                                && let Some(store) = state.store.clone()
                            {
                                let task = state.synth_task_input.clone();
                                state.synth_task_input.clear();
                                let h_s = host.to_string();
                                let tx = state.tools_tx.clone();
                                rt.spawn(async move {
                                    let llm_c = build_llm_client(60);
                                    let msg = match synth::synthesize_and_run_microtool(&llm_c, &store, pid, &h_s, port, &task).await {
                                        Ok(res) => format!(
                                            "Saved '{}' ({}ms, {} attempt(s)): {}",
                                            res.skill.as_ref().map(|s| s.name.as_str()).unwrap_or("tool"),
                                            res.duration_ms,
                                            res.attempts_used,
                                            res.stdout.chars().take(160).collect::<String>()
                                        ),
                                        Err(e) => format!("Synth error: {e}"),
                                    };
                                    let _ = tx.send(ToolsUiEvent::SkillActionOutcome { message: msg });
                                });
                            }
                        });
                    });
                    ui.add_space(6.0);
                    let mut toggle_id: Option<(i64, String)> = None;
                    let mut del_id: Option<i64> = None;
                    let mut run_name: Option<String> = None;
                    ScrollArea::vertical().id_salt("her_proc_skills_list").show(ui, |ui| {
                        if state.procedural_skills.is_empty() {
                            ui.label(RichText::new("No synthesized tools yet. Ask an Investigate question or synthesize above.").color(p.text_muted));
                            return;
                        }
                        for ps in &state.procedural_skills {
                            theme::card_frame().show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(RichText::new(&ps.name).font(theme::display_font(12.5)).color(p.heading_fg));
                                    pill_hover(
                                        ui,
                                        &ps.status,
                                        if ps.status == "active" { p.accent_green_bg } else { p.accent_amber_bg },
                                        if ps.status == "active" { p.accent_green } else { p.accent_amber_fg },
                                        "Tool lifecycle status: active, disabled, or auto rolled_back.",
                                    );
                                    pill_hover(
                                        ui,
                                        &format!("ok:{} fail:{}", ps.success_count, ps.fail_count),
                                        p.tag_bg,
                                        p.text_secondary,
                                        "Observed sandbox execution counts.",
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        if theme::outline_button_sized(ui, "Delete", [58.0, 22.0])
                                            .on_hover_text("Deletes this script from SQLite and synth/.")
                                            .clicked()
                                        {
                                            del_id = Some(ps.id);
                                        }
                                        let next_st = if ps.status == "active" { "disabled" } else { "active" };
                                        let lbl = if ps.status == "active" { "Disable" } else { "Enable" };
                                        if theme::outline_button_sized(ui, lbl, [60.0, 22.0])
                                            .on_hover_text("Toggles whether Her may invoke this saved skill.")
                                            .clicked()
                                        {
                                            toggle_id = Some((ps.id, next_st.to_string()));
                                        }
                                        if ps.status == "active"
                                            && theme::outline_button_sized(ui, "Run", [46.0, 22.0])
                                                .on_hover_text("Re-validates AST and runs inside scratch/ with 8s timeout.")
                                                .clicked()
                                        {
                                            run_name = Some(ps.name.clone());
                                        }
                                    });
                                });
                                ui.label(RichText::new(&ps.description).font(theme::stats_font(11.0)).color(p.text_secondary));
                            });
                            ui.add_space(4.0);
                        }
                    });
                    if let Some((sid, st)) = toggle_id
                        && let Some(ref store) = state.store
                    {
                        let _ = store.set_procedural_skill_status(sid, &st);
                        state.refresh_selected();
                    }
                    if let Some(sid) = del_id
                        && let Some(ref store) = state.store
                    {
                        let _ = store.delete_procedural_skill(sid);
                        state.refresh_selected();
                    }
                    if let Some(sn) = run_name
                        && let Some(store) = state.store.clone()
                    {
                        let tx = state.tools_tx.clone();
                        rt.spawn(async move {
                            let msg = match synth::run_saved_procedural_skill(&store, pid, &sn).await {
                                Ok((_, out)) => format!("Ran '{}': {}", sn, out.stdout.chars().take(180).collect::<String>()),
                                Err(e) => format!("Skill '{}' error: {e}", sn),
                            };
                            let _ = tx.send(ToolsUiEvent::SkillActionOutcome { message: msg });
                        });
                    }
                });
            });
        }
        MemoryTabKind::FeedsAndShelf => {
            ui.columns(2, |cols| {
                // LEFT: Feed Radar (max 5 active)
                theme::section_frame().show(&mut cols[0], |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Self-Managed Feed Radar (Max 5 Active)").font(theme::display_font(13.5)).color(p.heading_fg))
                            .on_hover_text("Polls RSS/Atom/arXiv/Reddit feeds; auto-unsubscribes feeds whose novelty EMA stays < 0.18 across 3 polls.");
                        ui.add_enabled_ui(srv_status == ServerStatus::Ready, |ui| {
                            if theme::outline_button_sized(ui, "Poll Now", [82.0, 24.0])
                                .on_hover_text("Polls one due feed and scans Project Shelf immediately.")
                                .clicked()
                                && let Some(store) = state.store.clone()
                            {
                                let h_s = host.to_string();
                                let tx = state.tools_tx.clone();
                                rt.spawn(async move {
                                    let llm_c = build_llm_client(45);
                                    let web_c = web::build_client();
                                    let notes = poll_background_world_touch(&llm_c, &web_c, &store, pid, &h_s, port).await;
                                    let msg = if notes.is_empty() {
                                        "Feed/Shelf poll completed (no new due updates)".to_string()
                                    } else {
                                        notes.join(" | ")
                                    };
                                    let _ = tx.send(ToolsUiEvent::SkillActionOutcome { message: msg });
                                });
                            }
                        });
                    });
                    ui.add_space(6.0);
                    ui.horizontal_wrapped(|ui| {
                        egui::ComboBox::from_id_salt("her_feed_kind_box")
                            .selected_text(&state.new_feed_kind)
                            .width(72.0)
                            .show_ui(ui, |ui| {
                                for k in ["rss", "arxiv", "reddit"] {
                                    ui.selectable_value(&mut state.new_feed_kind, k.to_string(), k);
                                }
                            });
                        ui.add(egui::TextEdit::singleline(&mut state.new_feed_topic).hint_text("Topic tag").desired_width(90.0));
                        ui.add(egui::TextEdit::singleline(&mut state.new_feed_url).hint_text("https://export.arxiv.org/rss/cs.AI").desired_width(f32::INFINITY));
                        if theme::outline_button_sized(ui, "+ Feed", [64.0, 24.0])
                            .on_hover_text("Subscribes to a new RSS, Atom, arXiv, or Reddit .json feed (up to 5 active).")
                            .clicked()
                            && !state.new_feed_url.trim().is_empty()
                            && let Some(ref store) = state.store
                        {
                            match store.upsert_feed_subscription(pid, &state.new_feed_url, &state.new_feed_kind, &state.new_feed_topic) {
                                Ok(_) => {
                                    state.new_feed_url.clear();
                                    state.new_feed_topic.clear();
                                    state.refresh_selected();
                                }
                                Err(e) => state.status_banner = Some(e),
                            }
                        }
                    });
                    ui.add_space(6.0);
                    let mut toggle_feed: Option<(i64, bool)> = None;
                    let mut del_feed: Option<i64> = None;
                    ScrollArea::vertical().id_salt("her_feeds_list").show(ui, |ui| {
                        for f in &state.feed_subs {
                            theme::card_frame().show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    theme::pill_badge(ui, &f.feed_kind, p.accent_blue_pill_bg, p.accent_blue_pill_fg);
                                    if !f.topic_tag.is_empty() {
                                        theme::pill_badge(ui, &f.topic_tag, p.tag_bg, p.heading_fg);
                                    }
                                    pill_hover(
                                        ui,
                                        &format!("Novelty EMA {:.0}%", f.novelty_ema * 100.0),
                                        if f.active { p.accent_green_bg } else { p.tag_bg },
                                        if f.active { p.accent_green } else { p.text_muted },
                                        "Auto-deactivates if Novelty EMA falls below 18% for 3 polls.",
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        if theme::outline_button_sized(ui, "Delete", [58.0, 22.0])
                                            .on_hover_text("Removes feed subscription.")
                                            .clicked()
                                        {
                                            del_feed = Some(f.id);
                                        }
                                        if theme::outline_button_sized(ui, if f.active { "Pause" } else { "Resume" }, [62.0, 22.0])
                                            .on_hover_text("Pauses or reactivates polling for this feed.")
                                            .clicked()
                                        {
                                            toggle_feed = Some((f.id, !f.active));
                                        }
                                    });
                                });
                                ui.label(RichText::new(&f.feed_url).font(theme::stats_font(10.5)).color(p.text_muted));
                            });
                            ui.add_space(3.0);
                        }
                    });
                    if let Some((fid, act)) = toggle_feed
                        && let Some(ref store) = state.store
                    {
                        let _ = store.set_feed_active(fid, act);
                        state.refresh_selected();
                    }
                    if let Some(fid) = del_feed
                        && let Some(ref store) = state.store
                    {
                        let _ = store.delete_feed_subscription(fid);
                        state.refresh_selected();
                    }
                });

                // RIGHT: Scoped Read-Only Project Shelf
                theme::section_frame().show(&mut cols[1], |ui| {
                    ui.label(RichText::new("Scoped Read-Only Project Shelf").font(theme::display_font(13.5)).color(p.heading_fg))
                        .on_hover_text("Opt-in read-only folder scanner: detects file edits on top 25 recent text files, rejects symlinks, and never writes inside your folder.");
                    ui.add_space(4.0);
                    let cur_shelf = state
                        .active_persona()
                        .and_then(|pr| pr.shelf_path.clone())
                        .unwrap_or_else(|| "(None selected — strictly disabled)".to_string());
                    ui.label(RichText::new(format!("Active Shelf Path: {cur_shelf}")).font(theme::stats_font(11.0)).color(p.text_secondary));
                    ui.add_space(6.0);
                    ui.horizontal_wrapped(|ui| {
                        if theme::primary_blue_button(ui, "Choose Folder...")
                            .on_hover_text("Select one local project folder for read-only idle observation.")
                            .clicked()
                            && let Some(dir) = rfd::FileDialog::new().pick_folder()
                            && let Some(ref store) = state.store
                        {
                            let _ = store.set_persona_shelf_path(pid, Some(&dir.to_string_lossy()));
                            state.status_banner = Some(format!("Set read-only shelf -> {}", dir.display()));
                            state.refresh_selected();
                        }
                        if theme::outline_button_sized(ui, "Scan Now", [88.0, 28.0])
                            .on_hover_text("Hashes the 25 newest text/code files and records unseen changes cleanly.")
                            .clicked()
                            && let Some(ref store) = state.store
                        {
                            match crate::her::autotrain::poll_readonly_shelf_tick(store, pid) {
                                Ok(Some(m)) => state.status_banner = Some(m),
                                Ok(None) => state.status_banner = Some("Shelf checked: no new changes.".into()),
                                Err(e) => state.status_banner = Some(format!("Shelf blocked/error: {e}")),
                            }
                            state.refresh_selected();
                        }
                        if theme::outline_button_sized(ui, "Clear Shelf", [92.0, 28.0])
                            .on_hover_text("Detaches the Project Shelf folder from this persona.")
                            .clicked()
                            && let Some(ref store) = state.store
                        {
                            let _ = store.set_persona_shelf_path(pid, None);
                            state.status_banner = Some("Cleared Project Shelf path".into());
                            state.refresh_selected();
                        }
                    });
                });
            });
        }
        MemoryTabKind::UserModel => {
            ui.label(
                RichText::new("Dynamic Theory of Mind: transparent model of what Her believes about your goals, skepticism, interests, and habits (decays if unreinforced > 7 days).")
                    .font(theme::stats_font(11.5))
                    .color(p.text_muted),
            );
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("her_new_belief_kind")
                    .selected_text(&state.new_belief_kind)
                    .width(92.0)
                    .show_ui(ui, |ui| {
                        for k in ["goal", "skepticism", "interest", "blind_spot", "habit"] {
                            ui.selectable_value(&mut state.new_belief_kind, k.to_string(), k);
                        }
                    });
                ui.add(egui::TextEdit::singleline(&mut state.new_belief_key).hint_text("Key (e.g. rigor)").desired_width(130.0));
                ui.add(egui::TextEdit::singleline(&mut state.new_belief_value).hint_text("Observation about you...").desired_width(f32::INFINITY));
                if theme::outline_button_sized(ui, "+ Add", [60.0, 24.0])
                    .on_hover_text("Adds or updates a belief row in `user_mental_model` (closing conflicting values bi-temporally).")
                    .clicked()
                    && !state.new_belief_key.trim().is_empty()
                    && !state.new_belief_value.trim().is_empty()
                    && let Some(ref store) = state.store
                {
                    let _ = store.upsert_user_belief(pid, &state.new_belief_key, &state.new_belief_value, &state.new_belief_kind, 0.75);
                    state.new_belief_key.clear();
                    state.new_belief_value.clear();
                    state.refresh_selected();
                }
            });
            ui.add_space(6.0);
            let mut del_bid: Option<i64> = None;
            ScrollArea::vertical().id_salt("her_mem_user_model").show(ui, |ui| {
                if state.user_beliefs.is_empty() {
                    ui.label(RichText::new("No beliefs recorded about you yet.").color(p.text_muted));
                    return;
                }
                for b in &state.user_beliefs {
                    theme::card_frame().show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            theme::pill_badge(ui, &b.kind, p.accent_purple_bg, p.accent_purple_fg);
                            ui.label(RichText::new(&b.belief_key).font(theme::display_font(12.5)).color(p.heading_fg));
                            pill_hover(
                                ui,
                                &format!("Conf {:.0}%", b.confidence * 100.0),
                                if b.valid_until.is_none() { p.accent_green_bg } else { p.tag_bg },
                                if b.valid_until.is_none() { p.accent_green } else { p.text_muted },
                                "Confidence decays automatically after 7 unreinforced days and closes below 20%.",
                            );
                            if b.valid_until.is_some() {
                                theme::pill_badge(ui, "SUPERSEDED", p.tag_bg, p.text_muted);
                            }
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if theme::outline_button_sized(ui, "Delete", [60.0, 22.0])
                                    .on_hover_text("Permanently removes this belief row from Her's mental model.")
                                    .clicked()
                                {
                                    del_bid = Some(b.id);
                                }
                            });
                        });
                        ui.label(RichText::new(&b.belief_value).color(p.text_primary));
                    });
                    ui.add_space(4.0);
                }
            });
            if let Some(bid) = del_bid
                && let Some(ref store) = state.store
            {
                let _ = store.delete_user_belief(bid);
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
    )
    .on_hover_text("Transparent turn trace: Effort Tier, Think-Tool-Verify hops, Hostile Audit verdict, unseen notes, User Model cues, and friction flags.");
    let Some(ref gb) = state.glass_box else {
        ui.label(RichText::new("Send a chat message to inspect Effort Tier, tool verification hops, audit verdict, retrieved memories, and filter scores.").font(theme::stats_font(11.0)).color(p.text_muted));
        return;
    };
    ui.horizontal_wrapped(|ui| {
        theme::pill_badge(ui, &gb.persona_name, p.tag_bg, p.heading_fg);
        if !gb.effort_tier.is_empty() {
            let (ebg, efg) = match gb.effort_tier.as_str() {
                "Investigate" => (p.accent_amber_bg, p.accent_amber_fg),
                "Snap" => (p.accent_green_bg, p.accent_green),
                _ => (p.accent_purple_bg, p.accent_purple_fg),
            };
            pill_hover(
                ui,
                &format!("Effort: {}", gb.effort_tier),
                ebg,
                efg,
                "Effort Thermostat route: Snap (fast pass), Deliberate (filter + audit), or Investigate (3-hop verify loop + audit).",
            );
        }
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
    if !gb.friction_flags.is_empty() {
        ui.label(
            RichText::new(format!("Friction Flags: {}", gb.friction_flags.join(", ")))
                .font(theme::stats_font(11.0))
                .color(p.accent_amber_fg),
        )
        .on_hover_text("CPU evasion/fatigue sensors from word-count drops, reply gaps, or sudden topic jumps after tension.");
    }
    if let Some(ref audit) = gb.audit_verdict {
        let lbl = format!(
            "Maker-Checker Audit: {} ({}){}",
            if audit.bluff_detected { "BLUFF CAUGHT" } else { "PASS" },
            audit.fix_directive,
            if audit.unsupported_claim.trim().is_empty() {
                String::new()
            } else {
                format!(" — \"{}\"", audit.unsupported_claim)
            }
        );
        ui.label(
            RichText::new(lbl)
                .font(theme::stats_font(11.0))
                .color(if audit.bluff_detected { p.accent_amber_fg } else { p.accent_green }),
        )
        .on_hover_text("Hostile Auditor checks whether the drafted claim exceeds retrieved source coverage or tool observations.");
    }
    if !gb.verify_hops.is_empty() {
        ui.label(RichText::new("Interleaved Think-Tool-Verify Hops:").font(theme::display_font(11.5)).color(p.heading_fg))
            .on_hover_text("Bounded up to 3 internal hops before streaming; results wrapped in UNTRUSTED_WEB_DATA.");
        for h in &gb.verify_hops {
            ui.label(
                RichText::new(format!(
                    "  Hop {} [{}] '{}' ({}ms) -> {}",
                    h.hop, h.action, h.input, h.duration_ms, h.observation_preview
                ))
                .font(theme::stats_font(10.5))
                .color(p.text_secondary),
            )
            .on_hover_text(format!("Thought: {}", h.thought));
        }
    }
    if !gb.user_unaware_notes.is_empty() {
        ui.label(RichText::new("[USER_UNAWARE] Background Findings Surfaced:").font(theme::display_font(11.5)).color(p.heading_fg))
            .on_hover_text("Notes or readings learned asynchronously (`user_knows = 0`) that were newly surfaced to you on this turn.");
        for u in &gb.user_unaware_notes {
            ui.label(RichText::new(format!("  • {u}")).font(theme::stats_font(10.5)).color(p.accent_blue_pill_fg));
        }
    }
    if !gb.user_beliefs_used.is_empty() {
        ui.label(RichText::new("User Mental Model Cues Applied:").font(theme::display_font(11.5)).color(p.heading_fg))
            .on_hover_text("Active `user_mental_model` beliefs injected into the prompt tail.");
        for (k, v, c) in &gb.user_beliefs_used {
            ui.label(RichText::new(format!("  • {k}: {v} ({:.0}%)", c * 100.0)).font(theme::stats_font(10.5)).color(p.text_secondary));
        }
    }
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
        ui.label(RichText::new("Retrieved Notes:").font(theme::display_font(11.5)).color(p.heading_fg))
            .on_hover_text("Top semantically retrieved Module 3 notes/threads with cosine confidence.");
        for (title, sim) in &gb.retrieved_memories {
            ui.label(RichText::new(format!("  • [{sim:.2}] {title}")).font(theme::stats_font(11.0)).color(p.text_secondary));
        }
    }
    if !gb.retrieved_opinions.is_empty() {
        ui.label(RichText::new("Active Opinions:").font(theme::display_font(11.5)).color(p.heading_fg))
            .on_hover_text("Retrieved entries from Her's persistent opinion ledger.");
        for (top, st, conv) in &gb.retrieved_opinions {
            ui.label(RichText::new(format!("  • {top} ({:.0}%): {st}", conv * 100.0)).font(theme::stats_font(11.0)).color(p.text_secondary));
        }
    }
    if !gb.drafted_candidates.is_empty() {
        ui.label(RichText::new("Persona Filter Candidates (CPU Scoring):").font(theme::display_font(11.5)).color(p.heading_fg))
            .on_hover_text("Ranked 3 openings generated before streaming, scored by Bradley-Terry R_theta minus AI cliché penalty.");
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

// ------------------------------------------------------------------
// 5. FORENSIC LOGS (`her_logs` WITH CATEGORY FILTER PILLS)
// ------------------------------------------------------------------

fn render_forensic_logs_tab(ui: &mut egui::Ui, state: &mut HerUiState) {
    let p = theme::p();
    let Some(pid) = state.selected_persona_id else {
        return;
    };
    theme::section_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Forensic Activity Logs").font(theme::display_font(15.0)).color(p.heading_fg))
                .on_hover_text("Complete SQLite audit trail across verification, sandboxed tools, rollbacks, cross-exams, feeds, and errors.");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if theme::outline_button_sized(ui, "Clear Logs", [92.0, 26.0])
                    .on_hover_text("Clears all recorded log entries for the active persona.")
                    .clicked()
                    && let Some(ref store) = state.store
                {
                    let _ = store.clear_logs(pid);
                    state.refresh_selected();
                }
                if theme::outline_button_sized(ui, "Refresh", [76.0, 26.0])
                    .on_hover_text("Reloads the newest 200 log entries from SQLite.")
                    .clicked()
                {
                    state.refresh_selected();
                }
                if theme::outline_button_sized(ui, "Retry Embedder", [118.0, 26.0])
                    .on_hover_text("Retries loading fastembed AllMiniLML6V2Q from app_data_dir/fastembed_cache/.")
                    .clicked()
                    && let Some(ref store) = state.store
                {
                    state.logged_embedder_error = None;
                    store.retry_semantic_embedder();
                    state.status_banner = Some("Retrying fastembed AllMiniLML6V2Q initialization...".into());
                }
            });
        });
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            for (cat, hint) in [
                ("All", "Show all recorded categories"),
                ("Verify", "Interleaved Think-Tool-Verify hops & Hostile Auditor verdicts"),
                ("Synth", "Sandboxed Python tool validations, AST rejections, and executions"),
                ("Rollback", "Automatic misevolution rollbacks reverting skills after quality drops"),
                ("Cross-Exam", "Silent cross-persona axiom debates testing recent opinions"),
                ("Feed", "Feed Radar polling, novelty EMA updates, and auto-unsubscribe events"),
                ("Shelf", "Read-only Project Shelf file change scans and security blocks"),
                ("Scraper", "Web reader fetches, Academic/DOI lookups, and pointer distills"),
                ("Memory", "Skill evolutions, vault artifacts, and consolidation passes"),
                ("Filter", "Persona Voice Filter and contrastive exemplar calibration runs"),
                ("Drive", "Hypothesis refutations, reflections, and homeostatic drive triggers"),
                ("Error", "Errors and suppressed background task notices"),
            ] {
                let active = state.log_filter.eq_ignore_ascii_case(cat);
                if theme::segmented_button(ui, cat, active)
                    .on_hover_text(hint)
                    .clicked()
                {
                    state.log_filter = cat.to_string();
                    state.refresh_selected();
                }
            }
        });
        ui.add_space(8.0);
        ScrollArea::vertical().id_salt("her_forensic_logs_scroll").show(ui, |ui| {
            if state.forensic_logs.is_empty() {
                ui.label(RichText::new("No forensic logs matching this filter yet.").color(p.text_muted));
                return;
            }
            for row in &state.forensic_logs {
                theme::card_frame().show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        let (cbg, cfg) = match row.category.as_str() {
                            "Error" | "Rollback" => (p.accent_red_bg, p.accent_red),
                            "Verify" | "Cross-Exam" => (p.accent_purple_bg, p.accent_purple_fg),
                            "Synth" | "Feed" | "Shelf" => (p.accent_green_bg, p.accent_green),
                            _ => (p.accent_blue_pill_bg, p.accent_blue_pill_fg),
                        };
                        theme::pill_badge(ui, &row.category, cbg, cfg);
                        let ago = now_unix_secs().saturating_sub(row.created_at);
                        theme::pill_badge(ui, &format!("{ago}s ago"), p.tag_bg, p.text_muted);
                        ui.label(RichText::new(&row.summary).color(p.text_primary));
                    });
                    if !row.details_json.trim().is_empty() && row.details_json.trim() != "{}" {
                        ui.label(
                            RichText::new(&row.details_json)
                                .font(theme::stats_font(10.5))
                                .color(p.text_muted),
                        );
                    }
                });
                ui.add_space(3.0);
            }
        });
    });
}

fn load_persona_chat_history(state: &mut HerUiState, persona_id: i64) {
    state.chat_messages.clear();
    let Some(ref store) = state.store else {
        return;
    };
    let rows = store.list_chat_history(persona_id, 60).unwrap_or_default();
    for r in rows {
        let is_user = r.title.eq_ignore_ascii_case("User Turn");
        state.chat_messages.push(HerChatMsg::single(
            is_user,
            r.title.to_ascii_lowercase().contains("reached out"),
            r.content,
            Some(r.id),
        ));
    }
}

fn reset_persona_transient_state(state: &mut HerUiState, new_id: i64) {
    state.shutdown_background();
    state.selected_persona_id = Some(new_id);
    state.activity_logs.clear();
    state.chat_messages.clear();
    state.editing_msg_idx = None;
    state.editing_msg_draft.clear();
    state.expanded_think_msgs.clear();
    state.live_thinking_buf.clear();
    state.glass_box = None;
    state.pending_repair_note = None;
    state.paced_beats_queue.clear();
    state.confirm_delete_persona = None;
    state.arena_round = None;
    state.autotrain_finished = None;
    state.autotrain_progress = AutoTrainProgress::default();
    state.unlocked_main_ids.clear();
    state.main_drafts.clear();
    load_persona_chat_history(state, new_id);
}

fn default_character_dir(state: &HerUiState) -> Option<std::path::PathBuf> {
    let store = state.store.as_ref()?;
    let dir = state
        .active_persona()
        .map(|pr| store.persona_vault_dir(pr.id))
        .unwrap_or_else(|| store.vault_root_dir().to_path_buf());
    let _ = std::fs::create_dir_all(&dir);
    Some(dir)
}

fn open_charnet_file_loader(state: &mut HerUiState) {
    let Some(store) = state.store.clone() else {
        return;
    };
    let mut dialog =
        rfd::FileDialog::new().add_filter("Her Persona (.charnet / .json)", &["charnet", "json"]);
    if let Some(dir) = default_character_dir(state) {
        dialog = dialog.set_directory(dir);
    }
    let Some(path) = dialog.pick_file() else {
        return;
    };
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) => {
            state.status_banner = Some(format!("Failed to read character file: {e}"));
            return;
        }
    };
    let is_json = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
    let res = if is_json {
        store.import_epistemic_json(&bytes)
    } else {
        store.import_charnet_bundle(&bytes)
    };
    match res {
        Ok(imp) => {
            reset_persona_transient_state(state, imp.id);
            state.status_banner = Some(format!("Loaded '{}' from {}", imp.name, path.display()));
            state.refresh_all();
        }
        Err(e) => state.status_banner = Some(e),
    }
}

fn save_charnet_file_dialog(state: &mut HerUiState, persona_id: i64, persona_name: &str) {
    let Some(store) = state.store.clone() else {
        return;
    };
    let bytes = match store.export_charnet_bundle(persona_id) {
        Ok(b) => b,
        Err(e) => {
            state.status_banner = Some(format!("Failed to export character: {e}"));
            return;
        }
    };
    let mut dialog = rfd::FileDialog::new()
        .set_file_name(&format!("{}.charnet", persona_name.replace(' ', "_")))
        .add_filter("Her Character File", &["charnet"]);
    if let Some(dir) = default_character_dir(state) {
        dialog = dialog.set_directory(dir);
    }
    let Some(path) = dialog.save_file() else {
        return;
    };
    if let Err(e) = crate::storage::atomic_write_bytes(&path, &bytes, false) {
        state.status_banner = Some(format!("Failed to save character file: {e}"));
    } else {
        state.status_banner = Some(format!("Saved character file -> {}", path.display()));
    }
}

fn open_character_folder(state: &mut HerUiState) {
    let Some(dir) = default_character_dir(state) else {
        return;
    };
    if let Err(e) = open_file_externally(&dir) {
        state.status_banner = Some(format!("Could not open folder {}: {e}", dir.display()));
    } else {
        state.status_banner = Some(format!("Opened character folder: {}", dir.display()));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_her_ctx_fill_reports_exact_and_estimated_pct() {
        assert_eq!(format_her_ctx_fill(1024, 4096, false), "1024 / 4096 (25.0%)");
        assert_eq!(format_her_ctx_fill(512, 2048, true), "~512 / 2048 (25.0%)");
    }

    #[test]
    fn her_chat_msg_versions_switch_and_thinking_cap_preserves_utf8() {
        let mut msg = HerChatMsg::single(false, false, "v1".into(), Some(7));
        msg.versions.push(HerMsgVersion {
            text: "v2".into(),
            ..Default::default()
        });
        msg.active_version = 1;
        assert_eq!(msg.text(), "v2");
        msg.active_version = 0;
        assert_eq!(msg.text(), "v1");
        assert_eq!(msg.cur().db_id, Some(7));

        let mut buf = String::new();
        for _ in 0..700 {
            append_capped_thinking(&mut buf, "thinking — step\n");
        }
        assert!(buf.len() <= 12_000);
    }
}
