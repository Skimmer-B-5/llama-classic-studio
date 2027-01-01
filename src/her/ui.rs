//! Brand-new, decluttered 0%-GPU 4-Tab "Her" UI (`NavTab::Her`) — Orchord v3.0.0.
//!
//! 1. **Terminal** — Diegetic live persona chat with Main-Chat parity, optional Thinking cap,
//!    verbatim quote trace drawer, mind state gauges, and persistent System Prompt viewer.
//! 2. **Playground** — Jailed Virtual PC (`notes/`, `programs/`, `worlds/`, `data/`, `inbox/`),
//!    Dual-Hat coder/3D scene builder, 1-click loopback 3D world viewer & Python runner.
//! 3. **Create & LoRA Lab** — Real-footprint harvester (Two-Clock Era Lock / Live 2026 / Fictional),
//!    local document/subtitle drop, 1-click `.jsonl` + Unsloth `.ipynb` export & `.gguf` LoRA attach.
//! 4. **Footprint & Mind** — Verbatim Quotes + Stylometry, Core Identity & Era, Memories & Sources,
//!    and Virtual Network / Playground Logs.

use crate::her::benchmark::{
    BenchmarkConfig, BenchmarkEvent, BenchmarkPresetExport, BenchmarkProbeResult,
    DEFAULT_STRESS_PROMPT, export_preset_json, spawn_benchmark_job,
};
use crate::her::autotrain::{
    format_duration_hms, spawn_autotrain_session, AutoTrainConfig, AutoTrainEvent,
    AutoTrainProgress,
};
use crate::her::footprint::{stylometry_prompt_line, StylometricProfile};
use crate::her::forge::{
    ask_model_and_forge_persona_live, ForgeRequest, ForgedPersonaOutcome,
};
use crate::her::lora_lab::{estimate_lora_pair_count, export_persona_lora_pack};
use crate::her::memory::{
    AdditionalMemoryRow, AddressMemoryRow, HerLogRow, HerMindStore, MainMemoryRow, PersonaRow,
    UtteranceRow,
};
use crate::her::playground::{
    execute_playground_action, open_world_in_browser, run_vpc_python_script, PlaygroundActionKind,
    PlaygroundWorldServer, VirtualFileEntry, VirtualPc,
};
use crate::her::runner::{
    rolling_agreement_ratio, separate_thinking_and_answer,
    stream_her_chat_turn, zone1_diegetic_identity, ChatTurnContextMeta, GlassBoxSnapshot,
    HerActivityState, RunnerEvent, SharedActivityState,
};
use crate::markdown::render_message_body_styled;
use crate::server::ServerStatus;
use crate::theme;
use crate::types::OutputRenderMode;
use egui::{
    Align, CornerRadius, Frame, Layout, RichText, ScrollArea, Stroke,
};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HerTab {
    Terminal,
    Benchmark,
    CreateAndLora,
    FootprintAndMind,
}

impl HerTab {
    fn label(self) -> &'static str {
        match self {
            Self::Terminal => "Terminal",
            Self::Benchmark => "Benchmark",
            Self::CreateAndLora => "Create & LoRA Lab",
            Self::FootprintAndMind => "Footprint & Mind",
        }
    }

    fn hover(self) -> &'static str {
        match self {
            Self::Terminal => "Talk directly to the reconstructed persona with verbatim quote injection and full chat controls.",
            Self::Benchmark => "2-Egg Auto-Tuner: find largest stable context, fastest tok/s, recover from crashes/OOMs, and export presets.",
            Self::CreateAndLora => "Create any real/historical/fictional persona from web + documents, export standalone LoRA layers, and attach .gguf adapters.",
            Self::FootprintAndMind => "Inspect verbatim quotes, stylometric fingerprint, locked era identity, sources, and Virtual Network logs.",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MindInspectorTab {
    VerbatimQuotes,
    CoreAndEra,
    MemoriesAndSources,
    Logs,
}

#[derive(Debug, Clone)]
pub enum ForgeUiEvent {
    ThinkingClear,
    ThinkingDelta(String),
    Completed {
        outcome: ForgedPersonaOutcome,
        auto_start_hours: Option<f32>,
    },
    Error(String),
}

#[derive(Debug, Clone)]
pub enum PlaygroundUiEvent {
    StepDone {
        summary: String,
        console: String,
        created_rel: Option<String>,
        is_world: bool,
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

fn open_folder_in_explorer(path: &std::path::Path) {
    let _ = std::fs::create_dir_all(path);
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("explorer").arg(path).spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = std::process::Command::new("xdg-open").arg(path).spawn();
    }
}

pub struct HerUiState {
    pub store: Option<HerMindStore>,
    pub init_error: Option<String>,
    pub tab: HerTab,
    pub mind_tab: MindInspectorTab,

    pub personas: Vec<PersonaRow>,
    pub selected_persona_id: Option<i64>,
    pub main_memories: Vec<MainMemoryRow>,
    pub additional_memories: Vec<AdditionalMemoryRow>,
    pub addresses: Vec<AddressMemoryRow>,
    pub utterances: Vec<UtteranceRow>,
    pub forensic_logs: Vec<HerLogRow>,
    pub log_filter: String,

    // Terminal / Chat state
    pub trace_open: bool,
    pub show_system_prompt: bool,
    pub manual_live_lookup: bool,
    pub explicit_search_enabled: bool,
    pub confirm_clear_legacy: bool,
    pub chat_messages: Vec<HerChatMsg>,
    pub chat_input: String,
    pub chat_streaming: bool,
    pub streaming_msg_idx: Option<usize>,
    pub editing_msg_idx: Option<usize>,
    pub editing_msg_draft: String,
    pub expanded_think_msgs: HashSet<usize>,
    pub chat_abort: Option<tokio::task::AbortHandle>,
    pub chat_cancel: Option<crate::server::StreamCancelHandle>,
    pub runner_tx: mpsc::UnboundedSender<RunnerEvent>,
    pub runner_rx: mpsc::UnboundedReceiver<RunnerEvent>,
    pub shared_activity: SharedActivityState,
    pub live_activity_label: String,
    pub glass_box: Option<GlassBoxSnapshot>,
    pub pending_repair_note: Option<String>,
    pub agreement_samples: Vec<f32>,
    pub preempt_flag: Arc<AtomicBool>,

    // Playground / Virtual PC state
    pub vpc_files: Vec<VirtualFileEntry>,
    pub vpc_selected_rel: Option<String>,
    pub vpc_selected_preview: String,
    pub vpc_task_input: String,
    pub vpc_console_log: String,
    pub vpc_busy: bool,
    pub vpc_loop_running: bool,
    pub vpc_loop_stop: Arc<AtomicBool>,
    pub vpc_tx: mpsc::UnboundedSender<PlaygroundUiEvent>,
    pub vpc_rx: mpsc::UnboundedReceiver<PlaygroundUiEvent>,
    pub world_server: Option<PlaygroundWorldServer>,

    // Create / Footprint Harvester / Auto-Study / LoRA Lab state
    pub forge_name_input: String,
    pub forge_year_input: String,
    pub forge_is_fictional: bool,
    pub forge_features_input: String,
    pub forge_doc_paths: Vec<PathBuf>,
    pub forge_study_hours: f32,
    pub forge_loading: bool,
    pub live_thinking_buf: String,
    pub last_forge_summary: Option<String>,
    pub forge_tx: mpsc::UnboundedSender<ForgeUiEvent>,
    pub forge_rx: mpsc::UnboundedReceiver<ForgeUiEvent>,
    pub pending_autostudy: Option<(i64, AutoTrainConfig)>,
    pub autotrain_running: bool,
    pub autotrain_stop: Arc<AtomicBool>,
    pub autotrain_paused: Arc<AtomicBool>,
    pub autotrain_finish_now: Arc<AtomicBool>,
    pub autotrain_abort: Option<tokio::task::AbortHandle>,
    pub autotrain_tx: mpsc::UnboundedSender<AutoTrainEvent>,
    pub autotrain_rx: mpsc::UnboundedReceiver<AutoTrainEvent>,
    pub autotrain_progress: AutoTrainProgress,
    pub lora_status: String,
    pub lora_scale_draft: f32,
    /// Queues a server reload to mount (`Some(path)`) or unload (`None`) a standalone `.gguf` LoRA layer.
    pub pending_reload_lora: Option<(Option<String>, f32)>,

    // 2-Egg Benchmark Mode state
    pub bench_selected_model_path: String,
    pub bench_target_ctx_input: String,
    pub bench_max_ram_pct: f32,
    pub bench_stress_prompt: String,
    pub bench_running: bool,
    pub bench_stop: Arc<AtomicBool>,
    pub bench_abort: Option<tokio::task::AbortHandle>,
    pub bench_tx: mpsc::UnboundedSender<BenchmarkEvent>,
    pub bench_rx: mpsc::UnboundedReceiver<BenchmarkEvent>,
    pub bench_phase: String,
    pub bench_completed: usize,
    pub bench_total_est: usize,
    pub bench_logs: Vec<String>,
    pub bench_results: Vec<BenchmarkProbeResult>,
    pub bench_winner: Option<BenchmarkPresetExport>,
    pub pending_apply_benchmark: Option<BenchmarkPresetExport>,
    pub pending_stop_main_server: bool,

    // Footprint & Mind editor state
    pub new_quote_text: String,
    pub new_quote_trigger: String,
    pub new_main_kind: String,
    pub new_main_content: String,
    pub edit_era_year: String,
    pub edit_is_fictional: bool,
    pub confirm_delete_persona: Option<i64>,
    pub logged_embedder_error: Option<String>,
    pub status_banner: Option<String>,
}

impl HerUiState {
    pub fn new(store_res: Result<HerMindStore, String>) -> Self {
        let (runner_tx, runner_rx) = mpsc::unbounded_channel();
        let (forge_tx, forge_rx) = mpsc::unbounded_channel();
        let (vpc_tx, vpc_rx) = mpsc::unbounded_channel();
        let (autotrain_tx, autotrain_rx) = mpsc::unbounded_channel();
        let (bench_tx, bench_rx) = mpsc::unbounded_channel();

        let (store, init_error) = match store_res {
            Ok(s) => (Some(s), None),
            Err(e) => (None, Some(e)),
        };

        let mut st = Self {
            store,
            init_error,
            tab: HerTab::Terminal,
            mind_tab: MindInspectorTab::VerbatimQuotes,
            personas: Vec::new(),
            selected_persona_id: None,
            main_memories: Vec::new(),
            additional_memories: Vec::new(),
            addresses: Vec::new(),
            utterances: Vec::new(),
            forensic_logs: Vec::new(),
            log_filter: "All".to_string(),
            trace_open: false,
            show_system_prompt: false,
            manual_live_lookup: false,
            explicit_search_enabled: crate::her::tools::load_tools_config().explicit_search,
            confirm_clear_legacy: false,
            chat_messages: Vec::new(),
            chat_input: String::new(),
            chat_streaming: false,
            streaming_msg_idx: None,
            editing_msg_idx: None,
            editing_msg_draft: String::new(),
            expanded_think_msgs: HashSet::new(),
            chat_abort: None,
            chat_cancel: None,
            runner_tx,
            runner_rx,
            shared_activity: Arc::new(parking_lot::Mutex::new(HerActivityState::Idle)),
            live_activity_label: "idle".to_string(),
            glass_box: None,
            pending_repair_note: None,
            agreement_samples: Vec::new(),
            preempt_flag: Arc::new(AtomicBool::new(false)),
            vpc_files: Vec::new(),
            vpc_selected_rel: None,
            vpc_selected_preview: String::new(),
            vpc_task_input: String::new(),
            vpc_console_log: String::new(),
            vpc_busy: false,
            vpc_loop_running: false,
            vpc_loop_stop: Arc::new(AtomicBool::new(false)),
            vpc_tx,
            vpc_rx,
            world_server: None,
            forge_name_input: String::new(),
            forge_year_input: String::new(),
            forge_is_fictional: false,
            forge_features_input: String::new(),
            forge_doc_paths: Vec::new(),
            forge_study_hours: 0.5,
            forge_loading: false,
            live_thinking_buf: String::new(),
            last_forge_summary: None,
            forge_tx,
            forge_rx,
            pending_autostudy: None,
            autotrain_running: false,
            autotrain_stop: Arc::new(AtomicBool::new(false)),
            autotrain_paused: Arc::new(AtomicBool::new(false)),
            autotrain_finish_now: Arc::new(AtomicBool::new(false)),
            autotrain_abort: None,
            autotrain_tx,
            autotrain_rx,
            autotrain_progress: AutoTrainProgress::default(),
            lora_status: String::new(),
            lora_scale_draft: 1.0,
            pending_reload_lora: None,
            bench_selected_model_path: String::new(),
            bench_target_ctx_input: String::new(),
            bench_max_ram_pct: 90.0,
            bench_stress_prompt: DEFAULT_STRESS_PROMPT.to_string(),
            bench_running: false,
            bench_stop: Arc::new(AtomicBool::new(false)),
            bench_abort: None,
            bench_tx,
            bench_rx,
            bench_phase: String::new(),
            bench_completed: 0,
            bench_total_est: 12,
            bench_logs: Vec::new(),
            bench_results: Vec::new(),
            bench_winner: None,
            pending_apply_benchmark: None,
            pending_stop_main_server: false,
            new_quote_text: String::new(),
            new_quote_trigger: String::new(),
            new_main_kind: "axiom".to_string(),
            new_main_content: String::new(),
            edit_era_year: String::new(),
            edit_is_fictional: false,
            confirm_delete_persona: None,
            logged_embedder_error: None,
            status_banner: None,
        };

        st.refresh_all();
        if let Some(pid) = st.selected_persona_id {
            load_persona_chat_history(&mut st, pid);
        }
        st
    }

    pub fn active_persona(&self) -> Option<&PersonaRow> {
        let pid = self.selected_persona_id?;
        self.personas.iter().find(|p| p.id == pid)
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
    }

    pub fn shutdown_background(&mut self) {
        self.stop_chat_stream();
        self.vpc_loop_stop.store(true, Ordering::Release);
        self.vpc_loop_running = false;
        self.autotrain_stop.store(true, Ordering::Release);
        if let Some(h) = self.autotrain_abort.take() {
            h.abort();
        }
        self.autotrain_running = false;
        self.bench_stop.store(true, Ordering::Release);
        if let Some(h) = self.bench_abort.take() {
            h.abort();
        }
        self.bench_running = false;
        self.world_server = None;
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
            self.utterances.clear();
            self.forensic_logs.clear();
            self.vpc_files.clear();
            return;
        };
        if let Ok(Some(fresh)) = store.get_persona(pid) {
            self.lora_scale_draft = fresh.lora_scale;
            self.edit_era_year = fresh.anchor_year.map(|y| y.to_string()).unwrap_or_default();
            self.edit_is_fictional = fresh.is_fictional;
            if let Some(slot) = self.personas.iter_mut().find(|p| p.id == pid) {
                *slot = fresh;
            }
        }
        self.main_memories = store.list_main_memory(pid).unwrap_or_default();
        self.additional_memories = store.list_additional_memories(pid, None, 200).unwrap_or_default();
        self.addresses = store.list_addresses(pid, 200).unwrap_or_default();
        self.utterances = store.list_utterances(pid, 250).unwrap_or_default();
        self.forensic_logs = store.list_logs(pid, Some(&self.log_filter), 200).unwrap_or_default();

        if let Ok(vpc) = VirtualPc::ensure_for_persona(store, pid) {
            self.vpc_files = VirtualPc::list_virtual_files(&vpc.root);
            if let Some(ref srv) = self.world_server {
                srv.set_root(vpc.root.clone());
            }
            if let Some(ref rel) = self.vpc_selected_rel
                && let Ok(full) = VirtualPc::resolve_jailed_path(&vpc.root, rel)
            {
                self.vpc_selected_preview = std::fs::read_to_string(&full)
                    .unwrap_or_else(|_| "(binary or unreadable file)".into());
            }
        }
    }

    fn ensure_world_server_url(&mut self, rel_path: &str) -> Result<String, String> {
        let Some(ref store) = self.store else {
            return Err("Store unavailable".into());
        };
        let pid = self
            .selected_persona_id
            .ok_or_else(|| "Select a persona first".to_string())?;
        let vpc = VirtualPc::ensure_for_persona(store, pid)?;
        if let Some(ref srv) = self.world_server {
            srv.set_root(vpc.root);
            return Ok(srv.url_for(rel_path));
        }
        let srv = PlaygroundWorldServer::start(vpc.root)?;
        let url = srv.url_for(rel_path);
        self.world_server = Some(srv);
        Ok(url)
    }

    pub fn poll_background(&mut self, ctx: &egui::Context) {
        let mut need_refresh = false;

        while let Ok(bev) = self.bench_rx.try_recv() {
            match bev {
                BenchmarkEvent::Log(line) => {
                    self.bench_logs.push(line);
                    if self.bench_logs.len() > 200 {
                        let excess = self.bench_logs.len() - 200;
                        self.bench_logs.drain(..excess);
                    }
                    ctx.request_repaint();
                }
                BenchmarkEvent::Progress { phase, completed, total_est } => {
                    self.bench_phase = phase;
                    self.bench_completed = completed;
                    self.bench_total_est = total_est.max(1);
                    ctx.request_repaint();
                }
                BenchmarkEvent::ProbeRecorded(r) => {
                    self.bench_results.push(r);
                    ctx.request_repaint();
                }
                BenchmarkEvent::Finished(winner) => {
                    self.bench_running = false;
                    self.bench_abort = None;
                    if let Some(w) = winner {
                        self.bench_winner = Some(w);
                        self.bench_phase = "Complete".to_string();
                    } else {
                        self.bench_phase = "Stopped".to_string();
                    }
                    ctx.request_repaint();
                }
                BenchmarkEvent::Error(e) => {
                    self.bench_running = false;
                    self.bench_abort = None;
                    self.bench_logs.push(format!("[ERROR] {e}"));
                    self.bench_phase = format!("Error: {e}");
                    ctx.request_repaint();
                }
            }
        }

        while let Ok(ev) = self.runner_rx.try_recv() {
            match ev {
                RunnerEvent::LookupNotice(note) => {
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
                RunnerEvent::ChatReasoningDelta(tok) => {
                    if !self.chat_streaming {
                        continue;
                    }
                    let target = self
                        .streaming_msg_idx
                        .or_else(|| self.chat_messages.len().checked_sub(1));
                    if let Some(ti) = target
                        && let Some(m) = self.chat_messages.get_mut(ti)
                        && !m.is_user
                    {
                        m.cur_mut().reasoning.push_str(&tok);
                    }
                    ctx.request_repaint();
                }
                RunnerEvent::ChatDelta(tok) => {
                    if !self.chat_streaming {
                        continue;
                    }
                    let target = self
                        .streaming_msg_idx
                        .or_else(|| self.chat_messages.len().checked_sub(1));
                    if let Some(ti) = target
                        && let Some(m) = self.chat_messages.get_mut(ti)
                        && !m.is_user
                    {
                        m.cur_mut().text.push_str(&tok);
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
                    let target = self
                        .streaming_msg_idx
                        .or_else(|| self.chat_messages.len().checked_sub(1));
                    if let Some(ti) = target {
                        if let Some(uid) = user_db_id
                            && ti > 0
                            && let Some(um) = self.chat_messages.get_mut(ti - 1)
                            && um.is_user
                        {
                            um.cur_mut().db_id = Some(uid);
                        }
                        if let Some(m) = self.chat_messages.get_mut(ti)
                            && !m.is_user
                        {
                            let v = m.cur_mut();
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
                        let target = self
                            .streaming_msg_idx
                            .or_else(|| self.chat_messages.len().checked_sub(1));
                        if let Some(ti) = target
                            && let Some(m) = self.chat_messages.get_mut(ti)
                            && !m.is_user
                            && m.text().is_empty()
                        {
                            m.cur_mut().text = format!("[Error: {err}]");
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
                _ => {}
            }
        }

        while let Ok(pev) = self.vpc_rx.try_recv() {
            match pev {
                PlaygroundUiEvent::StepDone {
                    summary,
                    console,
                    created_rel,
                    is_world,
                } => {
                    self.vpc_busy = false;
                    self.status_banner = Some(summary.clone());
                    self.vpc_console_log = format!("{summary}\n{console}\n\n{}", self.vpc_console_log);
                    if self.vpc_console_log.len() > 16_000 {
                        let mut cut = 16_000;
                        while cut > 0 && !self.vpc_console_log.is_char_boundary(cut) {
                            cut -= 1;
                        }
                        self.vpc_console_log.truncate(cut);
                    }
                    if let Some(rel) = created_rel {
                        self.vpc_selected_rel = Some(rel.clone());
                        if is_world && let Ok(url) = self.ensure_world_server_url(&rel) {
                            self.vpc_console_log =
                                format!("3D World ready at {url}\n{}", self.vpc_console_log);
                        }
                    }
                    need_refresh = true;
                    ctx.request_repaint();
                }
                PlaygroundUiEvent::Error(e) => {
                    self.vpc_busy = false;
                    self.vpc_console_log = format!("[Error] {e}\n{}", self.vpc_console_log);
                    self.status_banner = Some(format!("Playground error: {e}"));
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
                    auto_start_hours,
                } => {
                    self.forge_loading = false;
                    self.shutdown_background();
                    self.selected_persona_id = Some(outcome.persona.id);
                    self.last_forge_summary = Some(outcome.summary.clone());
                    self.status_banner = Some(outcome.summary.clone());
                    if let Some(hrs) = auto_start_hours {
                        self.pending_autostudy = Some((
                            outcome.persona.id,
                            AutoTrainConfig {
                                target_hours: hrs,
                                pace_secs: 6,
                                feed_topics: outcome.blueprint.search_queries.clone(),
                                seed_urls: Vec::new(),
                                enable_web_exploration: true,
                                checkpoint_every_cycles: 10,
                            },
                        ));
                    }
                    self.refresh_all();
                    load_persona_chat_history(self, outcome.persona.id);
                    ctx.request_repaint();
                }
                ForgeUiEvent::Error(e) => {
                    self.forge_loading = false;
                    self.status_banner = Some(format!("Forge error: {e}"));
                    ctx.request_repaint();
                }
            }
        }

        while let Ok(aev) = self.autotrain_rx.try_recv() {
            match aev {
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
                    {
                        need_refresh = true;
                    }
                    self.autotrain_progress = p;
                    ctx.request_repaint();
                }
                AutoTrainEvent::Completed { result, progress } => {
                    self.autotrain_running = false;
                    self.autotrain_abort = None;
                    self.autotrain_progress = progress;
                    self.status_banner = Some(result.summary);
                    need_refresh = true;
                    ctx.request_repaint();
                }
                AutoTrainEvent::Stopped { progress } => {
                    self.autotrain_running = false;
                    self.autotrain_abort = None;
                    self.autotrain_progress = progress;
                    self.status_banner = Some("Auto-study stopped.".into());
                    need_refresh = true;
                    ctx.request_repaint();
                }
                AutoTrainEvent::Error(e) => {
                    self.autotrain_running = false;
                    self.autotrain_abort = None;
                    self.status_banner = Some(e);
                    ctx.request_repaint();
                }
            }
        }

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
    state.world_server = None;
    state.selected_persona_id = Some(new_id);
    state.chat_messages.clear();
    state.agreement_samples.clear();
    state.editing_msg_idx = None;
    state.editing_msg_draft.clear();
    state.expanded_think_msgs.clear();
    state.live_thinking_buf.clear();
    state.glass_box = None;
    state.pending_repair_note = None;
    state.lora_status.clear();
    state.last_forge_summary = None;
    state.status_banner = None;
    state.new_quote_text.clear();
    state.new_quote_trigger.clear();
    state.new_main_content.clear();
    state.vpc_selected_rel = None;
    state.vpc_selected_preview.clear();
    state.vpc_console_log.clear();
    state.confirm_delete_persona = None;
    load_persona_chat_history(state, new_id);
    state.refresh_selected();
}

fn era_badge_text(p: &PersonaRow) -> (String, bool) {
    if p.is_fictional {
        let lbl = match p.anchor_year {
            Some(y) => format!("Fictional · {y}"),
            None => "Fictional Canon".to_string(),
        };
        (lbl, false)
    } else if let Some(y) = p.anchor_year {
        (format!("{y} Historical"), false)
    } else {
        (format!("{} Live", chrono::Utc::now().format("%Y")), true)
    }
}

fn open_universal_file_loader(state: &mut HerUiState) {
    let Some(store) = state.store.clone() else {
        return;
    };
    let Some(files) = rfd::FileDialog::new()
        .add_filter(
            "Documents, Transcripts, JSON & LoRAs",
            &[
                "txt", "md", "pdf", "srt", "vtt", "html", "htm", "csv", "json", "jsonl", "gguf",
            ],
        )
        .add_filter("All Files", &["*"])
        .pick_files()
    else {
        return;
    };

    let mut docs_to_ingest: Vec<PathBuf> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let active_pid = state.selected_persona_id;

    for path in files {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let fname = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("file")
            .to_string();

        if ext == "gguf" {
            if let Some(pid) = active_pid
                && let Ok(Some(pr)) = store.get_persona(pid)
            {
                let ps = path.to_string_lossy().to_string();
                match store.set_persona_steering(
                    pid,
                    Some(&ps),
                    state.lora_scale_draft,
                    pr.cvec_path.as_deref(),
                    pr.cvec_scale,
                ) {
                    Ok(()) => {
                        state.pending_reload_lora = Some((Some(ps), state.lora_scale_draft));
                        notes.push(format!("Attached & loading LoRA '{fname}'"));
                    }
                    Err(e) => notes.push(format!("LoRA error ({fname}): {e}")),
                }
            } else {
                notes.push(format!("Create/select a persona first before attaching '{fname}'"));
            }
            continue;
        }

        if ext == "json"
            && let Ok(bytes) = std::fs::read(&path)
            && let Ok(pack) = serde_json::from_slice::<crate::her::memory::EpistemicPersonaPack>(&bytes)
            && !pack.name.trim().is_empty()
            && (!pack.system_spine.is_empty()
                || !pack.facts.is_empty()
                || !pack.anecdotes.is_empty()
                || !pack.rumours.is_empty()
                || !pack.voice_anchors.is_empty()
                || !pack.canon_lock.is_empty())
        {
            match store.import_epistemic_json(&bytes) {
                Ok(p) => {
                    let pname = p.name.clone();
                    let pid = p.id;
                    state.refresh_all();
                    reset_persona_transient_state(state, pid);
                    notes.push(format!("Imported persona '{pname}'"));
                }
                Err(e) => notes.push(format!("JSON import failed ({fname}): {e}")),
            }
            continue;
        }

        docs_to_ingest.push(path);
    }

    if !docs_to_ingest.is_empty() {
        if let Some(pid) = state.selected_persona_id
            && state.tab != HerTab::CreateAndLora
        {
            let anchor_year = state.active_persona().and_then(|pr| pr.anchor_year);
            let (docs_ok, quotes, _) =
                crate::her::footprint::ingest_local_documents_cpu(&store, pid, &docs_to_ingest, anchor_year);
            // Copy into virtual_pc/inbox so Playground scripts can also read them
            if let Ok(vpc) = VirtualPc::ensure_for_persona(&store, pid) {
                let inbox = vpc.root.join("inbox");
                let _ = std::fs::create_dir_all(&inbox);
                for dp in &docs_to_ingest {
                    if let Some(name) = dp.file_name() {
                        let _ = std::fs::copy(dp, inbox.join(name));
                    }
                }
            }
            // Refresh measured stylometric fingerprint from all persona quotes
            if let Ok(all_u) = store.list_utterances(pid, 200) {
                let qtexts: Vec<String> = all_u.into_iter().map(|u| u.quote).collect();
                let sp = crate::her::footprint::compute_stylometric_profile(&qtexts);
                if let Ok(sj) = serde_json::to_string(&sp) {
                    let _ = store.save_persona_stylometry(pid, &sj);
                }
            }
            let pname = state
                .active_persona()
                .map(|pr| pr.name.clone())
                .unwrap_or_else(|| "persona".into());
            state.refresh_selected();
            notes.push(format!(
                "Loaded {docs_ok} file(s) (+{} quotes) into '{pname}' & inbox/",
                quotes.len()
            ));
        } else {
            let count = docs_to_ingest.len();
            for dp in docs_to_ingest {
                if !state.forge_doc_paths.contains(&dp) {
                    state.forge_doc_paths.push(dp);
                }
            }
            state.tab = HerTab::CreateAndLora;
            notes.push(format!("Queued {count} file(s) for Create & Harvest"));
        }
    }

    if !notes.is_empty() {
        state.status_banner = Some(notes.join(" · "));
    }
}

fn set_explicit_search_pref(state: &mut HerUiState, enabled: bool) {
    state.explicit_search_enabled = enabled;
    let mut cfg = crate::her::tools::load_tools_config();
    cfg.explicit_search = enabled;
    let _ = crate::her::tools::save_tools_config(&cfg);
    state.status_banner = Some(if enabled {
        "Explicit Search ON (SafeSearch disabled: kp=-2 + Reddit NSFW discussions enabled)."
            .to_string()
    } else {
        "Explicit Search OFF (standard SafeSearch filtering enabled).".to_string()
    });
}

#[allow(clippy::too_many_arguments)]
pub fn render_her_view(
    ui: &mut egui::Ui,
    state: &mut HerUiState,
    rt: &tokio::runtime::Runtime,
    host: &str,
    port: u16,
    srv_status: ServerStatus,
    loaded_model_name: &str,
    active_n_ctx: u32,
    universal_thinking_enabled: bool,
    local_models: &[crate::types::LocalModelInfo],
    backend_kind: crate::types::BackendKind,
    custom_server_path: &str,
) -> Option<bool> {
    let mut toggle_think_out: Option<bool> = None;
    let ctx = ui.ctx().clone();
    state.poll_background(&ctx);

    if let Some((pid, cfg)) = state.pending_autostudy.take()
        && let Some(store) = state.store.clone()
        && srv_status == ServerStatus::Ready
    {
        state.autotrain_stop.store(false, Ordering::Release);
        state.autotrain_paused.store(false, Ordering::Release);
        state.autotrain_finish_now.store(false, Ordering::Release);
        state.autotrain_running = true;
        state.autotrain_abort = Some(spawn_autotrain_session(
            rt,
            store,
            pid,
            cfg,
            host.to_string(),
            port,
            Arc::clone(&state.autotrain_stop),
            Arc::clone(&state.autotrain_paused),
            Arc::clone(&state.preempt_flag),
            Arc::clone(&state.autotrain_finish_now),
            Arc::clone(&state.shared_activity),
            state.autotrain_tx.clone(),
        ));
    }

    if state.chat_streaming || state.forge_loading || state.vpc_busy || state.bench_running {
        ctx.request_repaint_after(std::time::Duration::from_millis(80));
    } else if state.autotrain_running || state.vpc_loop_running {
        ctx.request_repaint_after(std::time::Duration::from_millis(400));
    }

    let p = theme::p();
    if let Some(ref err) = state.init_error {
        theme::section_frame().show(ui, |ui| {
            ui.label(RichText::new(format!("Her storage error: {err}")).color(p.accent_red));
        });
        return None;
    }

    // ---------- TOP HEADER BAR ----------
    let hdr_w = ui.available_width().max(320.0);
    ui.allocate_ui_with_layout(
        egui::vec2(hdr_w, 34.0),
        Layout::left_to_right(Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            ui.label(
                RichText::new("Her")
                    .font(theme::display_font(18.0))
                    .color(p.heading_fg),
            );

            let selected_name = state
                .active_persona()
                .map(|pr| pr.name.clone())
                .unwrap_or_else(|| "Select Persona".into());
            let mut switch_to: Option<i64> = None;
            egui::ComboBox::from_id_salt("her_v3_persona_dd")
                .selected_text(selected_name)
                .width(168.0)
                .show_ui(ui, |ui| {
                    for pr in &state.personas {
                        let selected = Some(pr.id) == state.selected_persona_id;
                        if ui.selectable_label(selected, &pr.name).clicked() && !selected {
                            switch_to = Some(pr.id);
                        }
                    }
                });
            if let Some(nid) = switch_to {
                reset_persona_transient_state(state, nid);
            }

            if let Some(pr) = state.active_persona() {
                let (badge, is_live) = era_badge_text(pr);
                theme::pill_badge(
                    ui,
                    &badge,
                    if is_live { p.accent_green_bg } else { p.accent_purple_bg },
                    if is_live { p.accent_green } else { p.accent_purple_fg },
                );
            }

            if theme::outline_button_sized(ui, "Load File", [76.0, 26.0])
                .on_hover_text("Load any document (.txt, .md, .pdf, .srt, .vtt, .html, .csv, .jsonl), a persona .json pack, or a .gguf LoRA adapter.")
                .clicked()
            {
                open_universal_file_loader(state);
            }
            if theme::outline_button_sized(ui, "Vault", [56.0, 26.0])
                .on_hover_text("Open the persona vault folder in Windows Explorer.")
                .clicked()
                && let Some(ref store) = state.store
            {
                let target = state
                    .selected_persona_id
                    .map(|id| store.persona_vault_dir(id))
                    .unwrap_or_else(|| store.vault_root_dir().to_path_buf());
                open_folder_in_explorer(&target);
            }

            ui.separator();
            for t in [
                HerTab::Terminal,
                HerTab::Benchmark,
                HerTab::CreateAndLora,
                HerTab::FootprintAndMind,
            ] {
                if theme::segmented_button(ui, t.label(), state.tab == t)
                    .on_hover_text(t.hover())
                    .clicked()
                {
                    state.tab = t;
                }
            }

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                if theme::tinted_outline_button_sized(
                    ui,
                    if universal_thinking_enabled { "Think: ON" } else { "Think: OFF" },
                    if universal_thinking_enabled { p.accent_blue_pill_bg } else { p.bg_panel },
                    if universal_thinking_enabled { p.accent_blue_pill_fg } else { p.text_primary },
                    if universal_thinking_enabled { p.accent_blue } else { p.border_strong },
                    [82.0, 26.0],
                )
                .on_hover_text("Universal per-model Thinking switch (synced with the top model selector, Chat, and Summarizer).")
                .clicked()
                {
                    toggle_think_out = Some(!universal_thinking_enabled);
                }
                let model_short: String = if loaded_model_name.trim().is_empty() {
                    "No model".into()
                } else {
                    loaded_model_name.chars().take(18).collect()
                };
                let act_lbl = if state.chat_streaming {
                    "Speaking"
                } else if state.forge_loading {
                    "Harvesting"
                } else if state.vpc_busy {
                    "Building"
                } else if state.autotrain_running {
                    "Studying"
                } else {
                    "Idle"
                };
                let pill_txt = format!("{model_short} · {act_lbl}");
                let emb_lbl = state
                    .store
                    .as_ref()
                    .map(|s| s.embedder_label().to_string())
                    .unwrap_or_else(|| "unavailable".into());
                ui.horizontal(|ui| {
                    theme::pill_badge(
                        ui,
                        &pill_txt,
                        if srv_status == ServerStatus::Ready {
                            p.accent_green_bg
                        } else {
                            p.tag_bg
                        },
                        if srv_status == ServerStatus::Ready {
                            p.accent_green
                        } else {
                            p.text_muted
                        },
                    );
                })
                .response
                .on_hover_text(format!("Model: {loaded_model_name}\nEmbedder: {emb_lbl}\nState: {act_lbl}"));
            });
        },
    );

    if let Some(ref banner) = state.status_banner {
        ui.add_space(4.0);
        ui.add(
            egui::Label::new(
                RichText::new(banner)
                    .font(theme::stats_font(11.0))
                    .color(p.text_secondary),
            )
            .wrap(),
        );
    }

    ui.add_space(8.0);

    match state.tab {
        HerTab::Terminal => {
            if let Some(pid) = state.selected_persona_id {
                render_terminal_tab(ui, state, rt, pid, host, port, srv_status, loaded_model_name, active_n_ctx, universal_thinking_enabled);
            } else {
                theme::section_frame().show(ui, |ui| {
                    ui.label("No persona yet. Open 'Create & LoRA Lab' to harvest your first digital footprint.");
                });
            }
        }
        HerTab::Benchmark => {
            render_benchmark_tab(ui, state, rt, local_models, backend_kind, custom_server_path, universal_thinking_enabled);
        }
        HerTab::CreateAndLora => {
            render_create_and_lora_tab(ui, state, rt, host, port, srv_status, loaded_model_name);
        }
        HerTab::FootprintAndMind => {
            if let Some(pid) = state.selected_persona_id {
                render_footprint_and_mind_tab(ui, state, pid);
            } else {
                theme::section_frame().show(ui, |ui| {
                    ui.label("No persona selected. Open 'Create & LoRA Lab' to harvest or import a persona.");
                });
            }
        }
    }
    toggle_think_out
}

// ------------------------------------------------------------------
// TAB 1: TERMINAL (Diegetic Chat + Full Parity + Voice Trace Drawer)
// ------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn render_terminal_tab(
    ui: &mut egui::Ui,
    state: &mut HerUiState,
    rt: &tokio::runtime::Runtime,
    pid: i64,
    host: &str,
    port: u16,
    srv_status: ServerStatus,
    loaded_model_name: &str,
    active_n_ctx: u32,
    universal_thinking_enabled: bool,
) {
    let total_w = ui.available_width().max(320.0);
    let trace_w = if state.trace_open && total_w >= 760.0 {
        300.0
    } else {
        0.0
    };
    let chat_w = if trace_w > 0.0 {
        (total_w - trace_w - 12.0).max(300.0)
    } else {
        total_w
    };

    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(
            egui::vec2(chat_w, ui.available_height().max(260.0)),
            Layout::top_down(Align::LEFT),
            |ui| {
                ui.set_max_width(chat_w);
                render_terminal_chat(ui, state, rt, pid, host, port, srv_status, loaded_model_name, active_n_ctx, universal_thinking_enabled, chat_w);
            },
        );
        if trace_w > 0.0 {
            ui.add_space(12.0);
            ui.allocate_ui_with_layout(
                egui::vec2(trace_w, ui.available_height().max(260.0)),
                Layout::top_down(Align::LEFT),
                |ui| {
                    ui.set_max_width(trace_w);
                    render_voice_trace_drawer(ui, state, pid, trace_w);
                },
            );
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn render_terminal_chat(
    ui: &mut egui::Ui,
    state: &mut HerUiState,
    rt: &tokio::runtime::Runtime,
    pid: i64,
    host: &str,
    port: u16,
    srv_status: ServerStatus,
    loaded_model_name: &str,
    active_n_ctx: u32,
    universal_thinking_enabled: bool,
    col_w: f32,
) {
    let p = theme::p();
    let inner_w = (col_w - 22.0).max(200.0);
    theme::section_frame().show(ui, |ui| {
        ui.set_max_width(inner_w);

        // Clean header bar
        ui.horizontal_wrapped(|ui| {
            let pname = state
                .active_persona()
                .map(|pr| pr.name.clone())
                .unwrap_or_else(|| "Her".into());
            ui.label(
                RichText::new(&pname)
                    .font(theme::display_font(14.0))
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
                .on_hover_text("Energy · Trust · Irritation · Topic Fatigue");
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let opts = theme::outline_button_sized(ui, "Options", [74.0, 22.0])
                    .on_hover_text("Thinking toggle, web lookup toggle, undo turn, and embedder retry.");
                egui::Popup::menu(&opts)
                    .width(235.0)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .show(|ui| {
                        ui.checkbox(&mut state.manual_live_lookup, "Force Live Web Lookup")
                            .on_hover_text("Run an era-filtered web search on every turn instead of only explicit URLs/queries.");
                        let mut exp = state.explicit_search_enabled;
                        if ui
                            .checkbox(&mut exp, "Explicit / Unfiltered Search")
                            .on_hover_text("Turns off SafeSearch (DuckDuckGo kp=-2 + Reddit include_over_18=on) for adult biographical & real-life searches.")
                            .changed()
                        {
                            set_explicit_search_pref(state, exp);
                        }
                        ui.separator();
                        if ui.button("Undo Last Turn").clicked()
                            && !state.chat_streaming
                            && let Some(ref store) = state.store
                        {
                            let _ = store.rollback_last_turn(pid);
                            if state.chat_messages.last().is_some_and(|m| !m.is_user) {
                                state.chat_messages.pop();
                            }
                            if let Some(u) = state.chat_messages.last()
                                && u.is_user
                            {
                                state.chat_input = u.text().to_string();
                                state.chat_messages.pop();
                            }
                            state.refresh_selected();
                        }
                        if ui.button("Retry Semantic Embedder").clicked()
                            && let Some(ref store) = state.store
                        {
                            state.logged_embedder_error = None;
                            store.retry_semantic_embedder();
                            state.status_banner = Some("Retrying fastembed AllMiniLML6V2Q...".into());
                        }
                    });
                if theme::tinted_outline_button_sized(
                    ui,
                    if state.explicit_search_enabled {
                        "Explicit: ON"
                    } else {
                        "Explicit: OFF"
                    },
                    if state.explicit_search_enabled {
                        p.accent_green_bg
                    } else {
                        p.tag_bg
                    },
                    if state.explicit_search_enabled {
                        p.accent_green
                    } else {
                        p.text_muted
                    },
                    if state.explicit_search_enabled {
                        p.accent_green
                    } else {
                        p.border_subtle
                    },
                    [92.0, 22.0],
                )
                .on_hover_text("Toggle unfiltered explicit web search (SafeSearch OFF: kp=-2 + Reddit NSFW discussions) for real adult lives.")
                .clicked()
                {
                    let next = !state.explicit_search_enabled;
                    set_explicit_search_pref(state, next);
                }
                if theme::outline_button_sized(
                    ui,
                    if state.trace_open { "Hide Trace" } else { "Voice Trace" },
                    [88.0, 22.0],
                )
                .on_hover_text("Toggle the World & Voice Trace drawer showing retrieved verbatim quotes and active System Prompt.")
                .clicked()
                {
                    state.trace_open = !state.trace_open;
                }
                if theme::outline_button_sized(
                    ui,
                    if state.show_system_prompt { "Hide Prompt" } else { "System Prompt" },
                    [102.0, 22.0],
                )
                .on_hover_text("Inspect or copy the exact diegetic Zone 1 identity prompt.")
                .clicked()
                {
                    state.show_system_prompt = !state.show_system_prompt;
                }
            });
        });

        if state.show_system_prompt
            && let Some(pr) = state.active_persona()
        {
            let sys_txt = zone1_diegetic_identity(pr, &state.main_memories);
            ui.add_space(4.0);
            Frame::new()
                .fill(p.bg_input)
                .stroke(Stroke::new(1.0, p.border_subtle))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(8.0)
                .show(ui, |ui| {
                    ui.set_max_width((inner_w - 16.0).max(150.0));
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Diegetic Zone 1 Prompt")
                                .font(theme::display_font(11.5))
                                .color(p.accent_blue_pill_fg),
                        );
                        if theme::outline_button_sized(ui, "Copy", [52.0, 20.0]).clicked() {
                            ui.ctx().copy_text(sys_txt.clone());
                            state.status_banner = Some("Copied system prompt.".into());
                        }
                    });
                    ScrollArea::vertical()
                        .id_salt(("her_sys_prompt_v3", pid))
                        .max_height(100.0)
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&sys_txt)
                                        .font(theme::stats_font(10.5))
                                        .color(p.text_secondary),
                                )
                                .wrap(),
                            );
                        });
                });
        }

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(6.0);

        // Centered reading & composer column (eliminates ragged left-jammed bubbles & bottom void)
        let feed_col_w = (inner_w - 24.0).clamp(320.0, 780.0);
        let feed_pad = ((inner_w - feed_col_w) * 0.5).max(0.0);
        let reserve_h = 98.0;
        let chat_h = (ui.available_height() - reserve_h).max(180.0);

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
            .unwrap_or_else(|| "Her".into());
        let chat_streaming_now = state.chat_streaming;
        let streaming_idx_now = state.streaming_msg_idx;

        ScrollArea::vertical()
            .id_salt(("her_v3_chat_feed", pid))
            .max_height(chat_h)
            .min_scrolled_height(chat_h)
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                ui.set_width(inner_w);
                if state.chat_messages.is_empty() {
                    ui.add_space((chat_h * 0.34).max(32.0));
                    ui.vertical_centered(|ui| {
                        ui.label(
                            RichText::new(&persona_label)
                                .font(theme::display_font(22.0))
                                .color(p.heading_fg),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new("Speak directly — retrieved real quotes and era-locked memories guide their voice automatically.")
                                .size(12.5)
                                .color(p.text_muted),
                        );
                    });
                }
                for (i, msg) in state.chat_messages.iter().enumerate() {
                    let cur = msg.cur();
                    let is_this_streaming = chat_streaming_now && streaming_idx_now == Some(i);
                    let is_editing = state.editing_msg_idx == Some(i);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        ui.add_space(feed_pad);
                        ui.allocate_ui_with_layout(
                            egui::vec2(feed_col_w, 0.0),
                            Layout::top_down(Align::LEFT),
                            |ui| {
                                ui.set_width(feed_col_w);
                                ui.set_max_width(feed_col_w);

                                if msg.is_user && !is_editing {
                                    // Crisp user card aligned to the exact same feed_col_w rails as persona cards & composer
                                    Frame::new()
                                        .fill(p.bg_panel)
                                        .stroke(Stroke::new(1.0, p.border_subtle))
                                        .corner_radius(CornerRadius::same(12))
                                        .inner_margin(egui::Margin::symmetric(16, 11))
                                        .show(ui, |ui| {
                                            let card_inner_w = (feed_col_w - 32.0).max(200.0);
                                            ui.set_width(card_inner_w);
                                            ui.set_max_width(card_inner_w);
                                            ui.horizontal(|ui| {
                                                ui.label(
                                                    RichText::new("You")
                                                        .font(theme::display_font(12.0))
                                                        .color(p.accent_blue_pill_fg),
                                                );
                                                if !is_this_streaming {
                                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                        ui.spacing_mut().item_spacing.x = 3.0;
                                                        if !chat_streaming_now
                                                            && crate::icons::subtle_icon_button(ui, crate::icons::Icon::Delete, 13.0, p.text_muted, "Delete").clicked()
                                                        {
                                                            delete_idx = Some(i);
                                                        }
                                                        if crate::icons::subtle_icon_button(ui, crate::icons::Icon::Edit, 13.0, p.text_muted, "Edit").clicked() {
                                                            start_edit = Some((i, cur.text.clone()));
                                                        }
                                                        if crate::icons::subtle_icon_button(ui, crate::icons::Icon::Copy, 13.0, p.text_muted, "Copy").clicked() {
                                                            copy_msg = Some(cur.text.clone());
                                                        }
                                                    });
                                                }
                                            });
                                            ui.add_space(4.0);
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(&cur.text)
                                                        .size(14.0)
                                                        .color(p.text_primary),
                                                )
                                                .wrap()
                                                .selectable(true),
                                            );
                                        });
                                } else {
                                    // Full-column persona response card (or inline editor)
                                    let frame = if msg.is_user {
                                        Frame::new()
                                            .fill(p.bg_panel)
                                            .stroke(Stroke::new(1.0, p.border_subtle))
                                            .corner_radius(CornerRadius::same(10))
                                            .inner_margin(egui::Margin::symmetric(14, 10))
                                    } else {
                                        Frame::new()
                                            .fill(p.bg_input.gamma_multiply(0.55))
                                            .stroke(Stroke::new(1.0, p.border_subtle))
                                            .corner_radius(CornerRadius::same(12))
                                            .inner_margin(egui::Margin::symmetric(16, 12))
                                    };
                                    frame.show(ui, |ui| {
                                        let card_inner_w = (feed_col_w - 32.0).max(200.0);
                                        ui.set_width(card_inner_w);
                                        ui.set_max_width(card_inner_w);

                                        // Crisp single-row header: Name + stats on left, subtle monochrome icons on right
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(if msg.is_user { "You" } else { persona_label.as_str() })
                                                    .font(theme::display_font(12.5))
                                                    .color(if msg.is_user { p.accent_blue_pill_fg } else { p.heading_fg }),
                                            );
                                            if !msg.is_user {
                                                let mut stats = Vec::new();
                                                if let Some(pt) = cur.prompt_tokens {
                                                    stats.push(format!("{pt} in"));
                                                }
                                                if let Some(ct) = cur.completion_tokens {
                                                    stats.push(format!("{ct} out"));
                                                }
                                                if let Some(tps) = cur.tps {
                                                    stats.push(format!("{tps:.1} tok/s"));
                                                }
                                                if !stats.is_empty() {
                                                    ui.label(
                                                        RichText::new(stats.join(" · "))
                                                            .font(theme::stats_font(10.5))
                                                            .color(p.text_muted),
                                                    );
                                                }
                                            }
                                            if msg.versions.len() > 1 {
                                                ui.add_enabled_ui(msg.active_version > 0 && !is_this_streaming, |ui| {
                                                    if theme::outline_button_sized(ui, "<", [20.0, 18.0]).clicked() {
                                                        switch_ver = Some((i, -1));
                                                    }
                                                });
                                                ui.label(
                                                    RichText::new(format!("{}/{}", msg.active_version + 1, msg.versions.len()))
                                                        .font(theme::stats_font(10.5))
                                                        .color(p.text_muted),
                                                );
                                                ui.add_enabled_ui(msg.active_version + 1 < msg.versions.len() && !is_this_streaming, |ui| {
                                                    if theme::outline_button_sized(ui, ">", [20.0, 18.0]).clicked() {
                                                        switch_ver = Some((i, 1));
                                                    }
                                                });
                                            }

                                            if !is_editing && !is_this_streaming {
                                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                    ui.spacing_mut().item_spacing.x = 3.0;
                                                    if !chat_streaming_now
                                                        && crate::icons::subtle_icon_button(ui, crate::icons::Icon::Delete, 13.0, p.text_muted, "Delete").clicked()
                                                    {
                                                        delete_idx = Some(i);
                                                    }
                                                    if !msg.is_user && !chat_streaming_now && srv_status == ServerStatus::Ready {
                                                        if i + 1 == total_msgs
                                                            && crate::icons::subtle_icon_button(ui, crate::icons::Icon::Continue, 13.0, p.text_muted, "Continue").clicked()
                                                        {
                                                            continue_idx = Some(i);
                                                        }
                                                        if crate::icons::subtle_icon_button(ui, crate::icons::Icon::Replay, 13.0, p.text_muted, "Regenerate").clicked() {
                                                            regen_idx = Some(i);
                                                        }
                                                    }
                                                    if crate::icons::subtle_icon_button(ui, crate::icons::Icon::Edit, 13.0, p.text_muted, "Edit").clicked() {
                                                        start_edit = Some((i, cur.text.clone()));
                                                    }
                                                    if crate::icons::subtle_icon_button(ui, crate::icons::Icon::Copy, 13.0, p.text_muted, "Copy").clicked() {
                                                        copy_msg = Some(cur.text.clone());
                                                    }
                                                });
                                            }
                                        });

                                        let (emb_think, stripped) = separate_thinking_and_answer(
                                            &cur.text,
                                            if cur.reasoning.trim().is_empty() { None } else { Some(cur.reasoning.as_str()) },
                                        );
                                        if !msg.is_user && emb_think.is_some() {
                                            let t_txt = emb_think.unwrap_or_default();
                                            let auto_open = is_this_streaming && stripped.trim().is_empty();
                                            let is_open = auto_open || state.expanded_think_msgs.contains(&i);
                                            ui.add_space(4.0);
                                            Frame::new()
                                                .fill(p.bg_input)
                                                .stroke(Stroke::new(1.0, p.border_subtle))
                                                .corner_radius(CornerRadius::same(6))
                                                .inner_margin(6.0)
                                                .show(ui, |ui| {
                                                    if ui
                                                        .add(
                                                            egui::Button::new(
                                                                RichText::new(format!(
                                                                    "{} Thinking ({} chars)",
                                                                    if is_open { "v" } else { ">" },
                                                                    t_txt.len()
                                                                ))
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
                                                            .id_salt(("her_v3_th", pid, i))
                                                            .max_height(120.0)
                                                            .stick_to_bottom(is_this_streaming)
                                                            .show(ui, |ui| {
                                                                ui.add(
                                                                    egui::Label::new(
                                                                        RichText::new(t_txt.trim())
                                                                            .font(theme::stats_font(10.5))
                                                                            .color(p.text_muted),
                                                                    )
                                                                    .wrap(),
                                                                );
                                                            });
                                                    }
                                                });
                                        }

                                        ui.add_space(4.0);
                                        if is_editing {
                                            ui.add(
                                                egui::TextEdit::multiline(&mut state.editing_msg_draft)
                                                    .desired_width(card_inner_w)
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
                                                    &format!("her_v3_m_{i}_{}", msg.active_version),
                                                    !msg.is_user,
                                                );
                                            } else if is_this_streaming {
                                                ui.label(RichText::new("Speaking...").font(theme::stats_font(11.0)).color(p.text_muted));
                                            }
                                        }
                                    });
                                }
                            },
                        );
                    });
                    ui.add_space(10.0);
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
            msg.active_version = (msg.active_version as isize + dir)
                .clamp(0, msg.versions.len().saturating_sub(1) as isize) as usize;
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
        }

        // Composer (aligned strictly to the exact same feed_col_w / feed_pad as messages)
        ui.add_space(8.0);
        let mut send = false;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.add_space(feed_pad);
            ui.allocate_ui_with_layout(
                egui::vec2(feed_col_w, 52.0),
                Layout::left_to_right(Align::Center),
                |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    let w = (feed_col_w - 86.0).max(160.0);
                    let comp_id = ui.make_persistent_id(("her_v3_composer", pid));
                    let resp = ui.add_sized(
                        [w, 50.0],
                        egui::TextEdit::multiline(&mut state.chat_input)
                            .id(comp_id)
                            .desired_width(w)
                            .desired_rows(2)
                            .hint_text("Message persona (Enter sends, Shift+Enter new line)..."),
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
                            [76.0, 50.0],
                        )
                        .clicked()
                        {
                            state.stop_chat_stream();
                        }
                    } else {
                        ui.add_enabled_ui(
                            !state.chat_input.trim().is_empty() && srv_status == ServerStatus::Ready,
                            |ui| {
                                if theme::primary_blue_button_sized(ui, "Send", [76.0, 50.0]).clicked() {
                                    send = true;
                                }
                            },
                        );
                    }
                },
            );
        });

        // Bottom metrics strip (aligned with composer column)
        ui.add_space(6.0);
        let last_ai = state.chat_messages.iter().rev().find(|m| !m.is_user).map(|m| m.cur());
        let z1_len = state
            .active_persona()
            .map(|pr| zone1_diegetic_identity(pr, &state.main_memories).len())
            .unwrap_or(0);
        let est_toks = (z1_len + state.chat_messages.iter().map(|m| m.text().len() + 16).sum::<usize>()).div_ceil(4);
        let (ctx_used, is_est) = match last_ai.and_then(|v| {
            v.prompt_tokens
                .map(|pt| pt as usize + v.completion_tokens.unwrap_or(0) as usize)
        }) {
            Some(ex) => (ex, false),
            None => (est_toks, true),
        };
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.add_space(feed_pad);
            ui.allocate_ui_with_layout(
                egui::vec2(feed_col_w, 18.0),
                Layout::left_to_right(Align::Center),
                |ui| {
                    ui.spacing_mut().item_spacing.x = 14.0;
                    for (k, v) in [
                        ("ttft:", last_ai.and_then(|v| v.ttft_secs).map(|s| format!("{s:.2}s")).unwrap_or_else(|| "-".into())),
                        ("gen t:", last_ai.and_then(|v| v.gen_secs).map(|s| format!("{s:.2}s")).unwrap_or_else(|| "-".into())),
                        ("speed:", last_ai.and_then(|v| v.tps).map(|s| format!("{s:.1} tok/s")).unwrap_or_else(|| "-".into())),
                        ("stop:", last_ai.and_then(|v| v.stop_reason.clone()).unwrap_or_else(|| "-".into())),
                        ("ctx filled:", format_her_ctx_fill(ctx_used, active_n_ctx.max(2048), is_est)),
                    ] {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            ui.label(RichText::new(k).font(theme::stats_font(10.0)).color(p.text_muted));
                            ui.label(RichText::new(v).font(theme::stats_font(10.5)).color(p.text_secondary));
                        });
                    }
                },
            );
        });

        // Dispatch Send / Regenerate / Continue
        let mut launch: Option<(usize, Vec<(bool, String)>, String, Option<String>, Option<i64>)> = None;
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
            let hist: Vec<(bool, String)> = state.chat_messages[..=idx]
                .iter()
                .map(|m| (m.is_user, m.text().to_string()))
                .collect();
            launch = Some((idx, hist, String::new(), Some(msg.text().to_string()), msg.cur().db_id));
        } else if send {
            let user_text = state.chat_input.trim().to_string();
            state.chat_input.clear();
            let hist: Vec<(bool, String)> = state
                .chat_messages
                .iter()
                .map(|m| (m.is_user, m.text().to_string()))
                .collect();
            state.chat_messages.push(HerChatMsg::single(true, false, user_text.clone(), None));
            state.chat_messages.push(HerChatMsg::single(false, false, String::new(), None));
            launch = Some((state.chat_messages.len() - 1, hist, user_text, None, None));
        }

        if let Some((ai_idx, hist, user_text, continue_prefix, continue_db_id)) = launch
            && let Some(store) = state.store.clone()
        {
            // Stop any prior stream BEFORE setting preempt_flag so Auto-Study stays paused!
            state.stop_chat_stream();
            state.preempt_flag.store(true, Ordering::Release);
            let ctx_meta = ChatTurnContextMeta {
                loaded_model_name: loaded_model_name.to_string(),
                active_n_ctx: active_n_ctx.max(2048),
                persona_filter_enabled: false,
                manual_live_lookup: state.manual_live_lookup && continue_prefix.is_none(),
                pending_repair_note: state.pending_repair_note.clone(),
                rolling_agreement_ratio: rolling_agreement_ratio(&state.agreement_samples),
                interrupted_activity: None,
                friction_signals: Default::default(),
                continue_assistant_prefix: continue_prefix,
                continue_assistant_db_id: continue_db_id,
                thinking_enabled: universal_thinking_enabled,
                thinking_budget: 128,
            };
            let cancel = crate::server::StreamCancelHandle::new();
            state.chat_cancel = Some(cancel.clone());
            state.chat_streaming = true;
            state.streaming_msg_idx = Some(ai_idx);
            let h = rt.spawn(stream_her_chat_turn(
                store,
                pid,
                host.to_string(),
                port,
                hist,
                user_text,
                None,
                ctx_meta,
                cancel,
                state.runner_tx.clone(),
            ));
            state.chat_abort = Some(h.abort_handle());
        }
    });
}

fn render_voice_trace_drawer(ui: &mut egui::Ui, state: &HerUiState, pid: i64, width: f32) {
    let p = theme::p();
    theme::section_frame().show(ui, |ui| {
        ui.set_max_width((width - 20.0).max(160.0));
        ui.label(
            RichText::new("Voice & Memory Trace")
                .font(theme::display_font(13.5))
                .color(p.heading_fg),
        );
        ui.add_space(6.0);
        ScrollArea::vertical()
            .id_salt(("her_v3_trace_scroll", pid))
            .max_height((ui.available_height() - 12.0).max(140.0))
            .show(ui, |ui| {
                if let Some(ref gb) = state.glass_box {
                    ui.label(RichText::new("Retrieved Verbatim Quotes").font(theme::display_font(11.5)).color(p.accent_blue_pill_fg));
                    if gb.retrieved_quotes.is_empty() {
                        ui.label(RichText::new("(none yet — harvest quotes in Create & LoRA Lab)").font(theme::stats_font(10.5)).color(p.text_muted));
                    } else {
                        for (sim, q) in &gb.retrieved_quotes {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(format!("[{sim:.2}] \"{q}\""))
                                        .font(theme::stats_font(10.5))
                                        .color(p.text_secondary),
                                )
                                .wrap(),
                            );
                            ui.add_space(4.0);
                        }
                    }
                    ui.separator();
                    ui.label(RichText::new("Retrieved Memories").font(theme::display_font(11.5)).color(p.accent_purple_fg));
                    for (title, sim) in &gb.retrieved_memories {
                        ui.add(
                            egui::Label::new(
                                RichText::new(format!("[{sim:.2}] {title}"))
                                    .font(theme::stats_font(10.5))
                                    .color(p.text_secondary),
                            )
                            .wrap(),
                        );
                    }
                    ui.separator();
                    ui.label(
                        RichText::new(format!(
                            "Confidence: {:.2} · Hedge: {}",
                            gb.top_memory_confidence, gb.confidence_hedge_triggered
                        ))
                        .font(theme::stats_font(10.5))
                        .color(p.text_muted),
                    );
                } else {
                    ui.label(
                        RichText::new("Send a message in Terminal to inspect which real quotes and memories steered the reply.")
                            .font(theme::stats_font(11.0))
                            .color(p.text_muted),
                    );
                }
            });
    });
}

// ------------------------------------------------------------------
// TAB 2: PLAYGROUND (Jailed Virtual PC & 3D World Builder)
// ------------------------------------------------------------------

// ------------------------------------------------------------------
// TAB 2: BENCHMARK (2-Egg Auto-Tuner & Crash-Safe Stress Tester)
// ------------------------------------------------------------------

fn render_benchmark_tab(
    ui: &mut egui::Ui,
    state: &mut HerUiState,
    rt: &tokio::runtime::Runtime,
    local_models: &[crate::types::LocalModelInfo],
    backend_kind: crate::types::BackendKind,
    custom_server_path: &str,
    universal_thinking_enabled: bool,
) {
    let p = theme::p();
    let usable_models: Vec<&crate::types::LocalModelInfo> =
        local_models.iter().filter(|m| !m.is_mmproj && !m.is_embedding).collect();
    if state.bench_selected_model_path.is_empty()
        && let Some(first) = usable_models.first()
    {
        state.bench_selected_model_path = first.path.clone();
    }

    theme::section_frame().show(ui, |ui| {
        ui.label(
            RichText::new("2-Egg Auto-Tuner & Stress Benchmark")
                .font(theme::display_font(15.5))
                .color(p.heading_fg),
        );
        ui.label(
            RichText::new("Finds the largest stable context (or tunes your exact Target n_ctx), binary-searches GPU layers (0 -> max -> mid), automatically backs off on self-eject/RAM spikes, and benchmarks valid Flash Attention / KV / batch combos.")
                .font(theme::stats_font(11.0))
                .color(p.text_secondary),
        );
        ui.add_space(8.0);

        ui.add_enabled_ui(!state.bench_running, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Model:").color(p.text_muted));
                let cur_name = usable_models
                    .iter()
                    .find(|m| m.path == state.bench_selected_model_path)
                    .map(|m| m.display_name.clone())
                    .unwrap_or_else(|| "No local model".into());
                egui::ComboBox::from_id_salt("her_bench_model_dd")
                    .selected_text(cur_name)
                    .width(260.0)
                    .show_ui(ui, |ui| {
                        for m in &usable_models {
                            let lbl = format!("{} [{}]", m.display_name, m.quant);
                            ui.selectable_value(&mut state.bench_selected_model_path, m.path.clone(), lbl);
                        }
                    });
                ui.add_space(8.0);
                ui.label(RichText::new("Target n_ctx:").color(p.text_muted));
                ui.add(
                    egui::TextEdit::singleline(&mut state.bench_target_ctx_input)
                        .desired_width(82.0)
                        .hint_text("Auto"),
                )
                .on_hover_text("Leave blank to find the largest stable context (16384 -> 8192 -> 4096 -> 2048). Enter e.g. 8192 to tune strictly for your daily context size.");
                if theme::outline_button_sized(ui, "8192", [52.0, 22.0]).clicked() {
                    state.bench_target_ctx_input = "8192".to_string();
                }
                if theme::outline_button_sized(ui, "Auto", [48.0, 22.0]).clicked() {
                    state.bench_target_ctx_input.clear();
                }
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("RAM Safety Ceiling:").color(p.text_muted));
                ui.add(egui::Slider::new(&mut state.bench_max_ram_pct, 75.0..=96.0).suffix("%"));
            });
            ui.add_space(4.0);
            ui.label(RichText::new("Sample Stress Prompt:").font(theme::stats_font(10.5)).color(p.text_muted));
            ui.add(
                egui::TextEdit::multiline(&mut state.bench_stress_prompt)
                    .desired_rows(2)
                    .desired_width(f32::INFINITY),
            );
        });

        ui.add_space(8.0);
        ui.horizontal_wrapped(|ui| {
            if state.bench_running {
                if theme::tinted_outline_button_sized(
                    ui,
                    "Stop Benchmark",
                    p.accent_red_bg,
                    p.accent_red,
                    p.accent_red,
                    [130.0, 28.0],
                )
                .clicked()
                {
                    state.bench_stop.store(true, Ordering::Release);
                }
                let frac = (state.bench_completed as f32 / state.bench_total_est.max(1) as f32).clamp(0.0, 0.99);
                ui.add(egui::ProgressBar::new(frac).desired_width(220.0).text(&state.bench_phase));
            } else {
                let target_model = usable_models
                    .iter()
                    .find(|m| m.path == state.bench_selected_model_path)
                    .map(|m| (*m).clone());
                ui.add_enabled_ui(target_model.is_some(), |ui| {
                    if theme::primary_blue_button(ui, "Start 2-Egg Benchmark").clicked()
                        && let Some(model) = target_model
                    {
                        let target_ctx = state
                            .bench_target_ctx_input
                            .trim()
                            .parse::<u32>()
                            .ok()
                            .filter(|&v| v >= 512);
                        state.bench_stop.store(false, Ordering::Release);
                        state.bench_logs.clear();
                        state.bench_results.clear();
                        state.bench_winner = None;
                        state.bench_completed = 0;
                        state.bench_total_est = 12;
                        state.bench_phase = "Unloading active model & starting...".to_string();
                        state.bench_running = true;
                        state.pending_stop_main_server = true;
                        let cfg = BenchmarkConfig {
                            model,
                            backend_kind,
                            custom_server_path: custom_server_path.to_string(),
                            target_n_ctx: target_ctx,
                            max_ram_pct: state.bench_max_ram_pct,
                            stress_prompt: state.bench_stress_prompt.clone(),
                            stress_predict_tokens: 96,
                            enable_thinking: universal_thinking_enabled,
                        };
                        state.bench_abort = Some(spawn_benchmark_job(
                            rt,
                            cfg,
                            Arc::clone(&state.bench_stop),
                            state.bench_tx.clone(),
                        ));
                    }
                });
            }
        });

        if let Some(ref w) = state.bench_winner {
            ui.add_space(8.0);
            Frame::new()
                .fill(p.accent_green_bg)
                .stroke(Stroke::new(1.0, p.accent_green))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(10.0)
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "Winner: ctx={} · ngl={} · fa={:?} · kv={:?} · b={}/{} -> {:.1} tok/s (TTFT {}ms, peak RAM {:.1}%)",
                                w.n_ctx, w.n_gpu_layers, w.flash_attn, w.cache_type_k, w.n_batch, w.n_ubatch, w.decode_tps, w.ttft_ms, w.peak_ram_pct
                            ))
                            .font(theme::display_font(12.5))
                            .color(p.accent_green),
                        );
                        if theme::primary_blue_button(ui, "Apply & Load Preset").clicked() {
                            state.pending_apply_benchmark = Some(w.clone());
                        }
                        if theme::outline_button_sized(ui, "Export Preset JSON", [140.0, 26.0]).clicked()
                            && let Some(save) = rfd::FileDialog::new()
                                .set_file_name("orchord_benchmark_preset.json")
                                .add_filter("JSON Preset", &["json"])
                                .save_file()
                        {
                            match export_preset_json(w, &save) {
                                Ok(()) => state.status_banner = Some(format!("Exported preset to '{}'.", save.display())),
                                Err(e) => state.status_banner = Some(format!("Export failed: {e}")),
                            }
                        }
                    });
                });
        }

        ui.add_space(8.0);
        ui.label(
            RichText::new(format!("Live Check Log ({} entries)", state.bench_logs.len()))
                .font(theme::display_font(12.5))
                .color(p.accent_blue_pill_fg),
        );
        let log_h = (ui.available_height() - 16.0).max(180.0);
        Frame::new()
            .fill(p.bg_input)
            .stroke(Stroke::new(1.0, p.border_subtle))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(8.0)
            .show(ui, |ui| {
                ScrollArea::vertical()
                    .id_salt("her_bench_live_log")
                    .max_height(log_h)
                    .min_scrolled_height(log_h)
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        if state.bench_logs.is_empty() {
                            ui.label(
                                RichText::new("Pick a model (leave Target n_ctx blank for Auto or enter e.g. 8192) and click 'Start 2-Egg Benchmark'. Every active check streams here live.")
                                    .font(theme::stats_font(10.5))
                                    .color(p.text_muted),
                            );
                        } else {
                            for line in &state.bench_logs {
                                let col = if line.contains("WINNER") || line.contains("PASS") {
                                    p.accent_green
                                } else if line.contains("FAIL") || line.contains("ERROR") || line.contains("eject") {
                                    p.accent_red
                                } else {
                                    p.text_secondary
                                };
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(line)
                                            .font(theme::stats_font(10.5))
                                            .color(col),
                                    )
                                    .wrap(),
                                );
                            }
                        }
                    });
            });
    });
}

// ------------------------------------------------------------------
// TAB 2 (legacy helper retained for reference, unused)
// ------------------------------------------------------------------

#[allow(dead_code)]
fn render_playground_tab(
    ui: &mut egui::Ui,
    state: &mut HerUiState,
    rt: &tokio::runtime::Runtime,
    pid: i64,
    host: &str,
    port: u16,
    srv_status: ServerStatus,
) {
    let p = theme::p();
    theme::section_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            let can_run = srv_status == ServerStatus::Ready && !state.vpc_busy;
            ui.add_enabled_ui(can_run, |ui| {
                if theme::outline_button_sized(ui, "Do 1 Playground Step", [150.0, 28.0])
                    .on_hover_text("Lets the persona pick one autonomous note, Python tool, or 3D scene to build in virtual_pc/.")
                    .clicked()
                    && let Some(store) = state.store.clone()
                {
                    state.vpc_busy = true;
                    let tx = state.vpc_tx.clone();
                    let h = host.to_string();
                    rt.spawn(async move {
                        match execute_playground_action(&store, pid, &h, port, None).await {
                            Ok(res) => {
                                let is_world = matches!(res.kind, PlaygroundActionKind::Build3dWorld);
                                let _ = tx.send(PlaygroundUiEvent::StepDone {
                                    summary: res.persona_note,
                                    console: res.console_output,
                                    created_rel: res.created_rel_path,
                                    is_world,
                                });
                            }
                            Err(e) => {
                                let _ = tx.send(PlaygroundUiEvent::Error(e));
                            }
                        }
                    });
                }
            });

            if theme::outline_button_sized(ui, "Drop Files to Inbox...", [152.0, 28.0])
                .on_hover_text("Copy documents/data files into virtual_pc/inbox/ so the persona can read them.")
                .clicked()
                && let Some(ref store) = state.store
                && let Ok(vpc) = VirtualPc::ensure_for_persona(store, pid)
                && let Some(files) = rfd::FileDialog::new().pick_files()
            {
                let mut copied = 0usize;
                for src in files {
                    if let Some(name) = src.file_name() {
                        let dest = vpc.root.join("inbox").join(name);
                        if std::fs::copy(&src, &dest).is_ok() {
                            copied += 1;
                        }
                    }
                }
                state.status_banner = Some(format!("Copied {copied} file(s) into virtual_pc/inbox/."));
                state.refresh_selected();
            }

            if theme::outline_button_sized(ui, "Open Virtual PC Folder", [156.0, 28.0])
                .on_hover_text("Open this persona's isolated virtual_pc/ folder in Explorer.")
                .clicked()
                && let Some(ref store) = state.store
                && let Ok(vpc) = VirtualPc::ensure_for_persona(store, pid)
            {
                open_folder_in_explorer(&vpc.root);
            }

            if state.vpc_busy {
                theme::pill_badge(ui, "Dual-Hat Building...", p.accent_blue_pill_bg, p.accent_blue_pill_fg);
            }
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            let w = (ui.available_width() - 96.0).max(160.0);
            ui.add_sized(
                [w, 28.0],
                egui::TextEdit::singleline(&mut state.vpc_task_input)
                    .hint_text("Tell Her what to research, code in Python, or build as a 3D HTML world..."),
            );
            ui.add_enabled_ui(
                srv_status == ServerStatus::Ready && !state.vpc_busy && !state.vpc_task_input.trim().is_empty(),
                |ui| {
                    if theme::primary_blue_button_sized(ui, "Build", [84.0, 28.0])
                        .on_hover_text("Runs Hat 1 (persona intent) -> Hat 2 (Clean Coder, LoRA 0.0) inside virtual_pc/.")
                        .clicked()
                        && let Some(store) = state.store.clone()
                    {
                        let task = state.vpc_task_input.trim().to_string();
                        state.vpc_task_input.clear();
                        state.vpc_busy = true;
                        let tx = state.vpc_tx.clone();
                        let h = host.to_string();
                        rt.spawn(async move {
                            match execute_playground_action(&store, pid, &h, port, Some(&task)).await {
                                Ok(res) => {
                                    let is_world = matches!(res.kind, PlaygroundActionKind::Build3dWorld);
                                    let _ = tx.send(PlaygroundUiEvent::StepDone {
                                        summary: res.persona_note,
                                        console: res.console_output,
                                        created_rel: res.created_rel_path,
                                        is_world,
                                    });
                                }
                                Err(e) => {
                                    let _ = tx.send(PlaygroundUiEvent::Error(e));
                                }
                            }
                        });
                    }
                },
            );
        });
    });

    ui.add_space(8.0);
    let total_w = ui.available_width().max(400.0);
    let left_w = (total_w * 0.40).clamp(220.0, 380.0);
    let right_w = (total_w - left_w - 12.0).max(220.0);

    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(
            egui::vec2(left_w, ui.available_height().max(260.0)),
            Layout::top_down(Align::LEFT),
            |ui| {
                theme::section_frame().show(ui, |ui| {
                    ui.set_max_width((left_w - 20.0).max(160.0));
                    ui.label(RichText::new("Virtual Disk (virtual_pc/)").font(theme::display_font(13.5)).color(p.heading_fg));
                    ui.add_space(6.0);
                    let mut open_world_rel: Option<String> = None;
                    let mut run_py_rel: Option<String> = None;
                    ScrollArea::vertical()
                        .id_salt(("her_vpc_tree", pid))
                        .max_height((ui.available_height() - 16.0).max(180.0))
                        .show(ui, |ui| {
                            if state.vpc_files.is_empty() {
                                ui.label(
                                    RichText::new("Empty right now — try 'Build a 3D rotating solar system' or 'Write a Python word counter'.")
                                        .color(p.text_muted),
                                );
                            }
                            for cat in ["worlds", "programs", "notes", "data", "inbox"] {
                                let items: Vec<VirtualFileEntry> = state
                                    .vpc_files
                                    .iter()
                                    .filter(|f| f.category == cat)
                                    .cloned()
                                    .collect();
                                if items.is_empty() {
                                    continue;
                                }
                                let cat_hdr = match cat {
                                    "worlds" => "3D & Web Worlds (worlds/)",
                                    "programs" => "Programs (programs/)",
                                    "notes" => "Notes (notes/)",
                                    "data" => "Data (data/)",
                                    _ => "Inbox (inbox/)",
                                };
                                ui.label(RichText::new(cat_hdr).font(theme::display_font(11.5)).color(p.accent_blue_pill_fg));
                                for ent in items {
                                    let sel = state.vpc_selected_rel.as_deref() == Some(ent.rel_path.as_str());
                                    ui.horizontal_wrapped(|ui| {
                                        let short = ent.rel_path.split('/').nth(1).unwrap_or(&ent.rel_path);
                                        if ui.selectable_label(sel, format!("{short} ({}B)", ent.size_bytes)).clicked() {
                                            state.vpc_selected_rel = Some(ent.rel_path.clone());
                                            if let Some(ref store) = state.store
                                                && let Ok(vpc) = VirtualPc::ensure_for_persona(store, pid)
                                                && let Ok(full) = VirtualPc::resolve_jailed_path(&vpc.root, &ent.rel_path)
                                            {
                                                state.vpc_selected_preview = std::fs::read_to_string(&full)
                                                    .unwrap_or_else(|_| "(binary file)".into());
                                            }
                                        }
                                        if cat == "worlds"
                                            && ent.rel_path.ends_with(".html")
                                            && theme::primary_blue_button_sized(ui, "Open 3D", [66.0, 20.0]).clicked()
                                        {
                                            open_world_rel = Some(ent.rel_path.clone());
                                        }
                                        if cat == "programs"
                                            && ent.rel_path.ends_with(".py")
                                            && theme::outline_button_sized(ui, "Run", [42.0, 20.0]).clicked()
                                        {
                                            run_py_rel = Some(ent.rel_path.clone());
                                        }
                                    });
                                }
                                ui.add_space(6.0);
                            }
                        });

                    if let Some(rel) = open_world_rel {
                        match state.ensure_world_server_url(&rel) {
                            Ok(url) => {
                                open_world_in_browser(&url);
                                state.status_banner = Some(format!("Opened 3D World -> {url}"));
                            }
                            Err(e) => state.status_banner = Some(format!("World server error: {e}")),
                        }
                    }
                    if let Some(rel) = run_py_rel
                        && let Some(ref store) = state.store
                        && let Ok(vpc) = VirtualPc::ensure_for_persona(store, pid)
                    {
                        match run_vpc_python_script(&vpc.root, &rel) {
                            Ok((code, out, err)) => {
                                state.vpc_console_log = format!(
                                    "[Run {rel} -> exit {code}]\n{out}{}\n\n{}",
                                    if err.trim().is_empty() { String::new() } else { format!("stderr: {err}") },
                                    state.vpc_console_log
                                );
                            }
                            Err(e) => {
                                state.vpc_console_log = format!("[Run {rel} failed] {e}\n\n{}", state.vpc_console_log);
                            }
                        }
                    }
                });
            },
        );
        ui.add_space(12.0);
        ui.allocate_ui_with_layout(
            egui::vec2(right_w, ui.available_height().max(260.0)),
            Layout::top_down(Align::LEFT),
            |ui| {
                theme::section_frame().show(ui, |ui| {
                    ui.set_max_width((right_w - 20.0).max(160.0));
                    ui.label(
                        RichText::new(
                            state
                                .vpc_selected_rel
                                .clone()
                                .unwrap_or_else(|| "File Preview".into()),
                        )
                        .font(theme::display_font(13.0))
                        .color(p.heading_fg),
                    );
                    ScrollArea::vertical()
                        .id_salt(("her_vpc_preview", pid))
                        .max_height(200.0)
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(if state.vpc_selected_preview.is_empty() {
                                        "Select a file on the left to inspect its contents."
                                    } else {
                                        &state.vpc_selected_preview
                                    })
                                    .font(theme::stats_font(10.5))
                                    .color(p.text_secondary),
                                )
                                .wrap(),
                            );
                        });
                    ui.separator();
                    ui.label(RichText::new("Console & Dual-Hat Build Output").font(theme::display_font(12.5)).color(p.heading_fg));
                    ScrollArea::vertical()
                        .id_salt(("her_vpc_console", pid))
                        .max_height(180.0)
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(if state.vpc_console_log.is_empty() {
                                        "Program stdout/stderr and 3D world build logs appear here."
                                    } else {
                                        &state.vpc_console_log
                                    })
                                    .font(theme::stats_font(10.5))
                                    .color(p.text_muted),
                                )
                                .wrap(),
                            );
                        });
                });
            },
        );
    });
}

// ------------------------------------------------------------------
// TAB 3: CREATE & LORA LAB (Footprint Harvester + LoRA Pack Export)
// ------------------------------------------------------------------

fn render_create_and_lora_tab(
    ui: &mut egui::Ui,
    state: &mut HerUiState,
    rt: &tokio::runtime::Runtime,
    host: &str,
    port: u16,
    srv_status: ServerStatus,
    loaded_model_name: &str,
) {
    let p = theme::p();
    ScrollArea::vertical().id_salt("her_v3_create_scroll").show(ui, |ui| {
        ui.columns(2, |cols| {
            // LEFT: Create / Harvest Persona
            theme::section_frame().show(&mut cols[0], |ui| {
                ui.label(RichText::new("Harvest Digital Footprint & Create").font(theme::display_font(15.0)).color(p.heading_fg));
                ui.label(
                    RichText::new("Pulls real verbatim quotes (Wikiquote + web + local docs), applies Two-Clock Era Lock, and computes CPU stylometry.")
                        .font(theme::stats_font(11.0))
                        .color(p.text_secondary),
                );
                ui.add_space(8.0);

                ui.add_enabled_ui(!state.forge_loading, |ui| {
                    ui.label(RichText::new("Person Name").font(theme::stats_font(11.0)).color(p.text_muted));
                    ui.add(
                        egui::TextEdit::singleline(&mut state.forge_name_input)
                            .desired_width(f32::INFINITY)
                            .hint_text("e.g. George W. Bush, Ada Lovelace, Marcus Aurelius, or fictional character"),
                    );
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Year / Era Cutoff:").font(theme::stats_font(11.0)).color(p.text_muted));
                        ui.add(
                            egui::TextEdit::singleline(&mut state.forge_year_input)
                                .desired_width(90.0)
                                .hint_text("Latest"),
                        )
                        .on_hover_text("Blank = Live 2026. Setting e.g. 2000 locks world events to <= 2000 while allowing hindsight memoirs on private character truth.");
                        if theme::outline_button_sized(ui, "Latest (2026)", [96.0, 22.0]).clicked() {
                            state.forge_year_input.clear();
                        }
                    });
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if theme::segmented_button(ui, "Real Person", !state.forge_is_fictional).clicked() {
                            state.forge_is_fictional = false;
                        }
                        if theme::segmented_button(ui, "Fictional", state.forge_is_fictional).clicked() {
                            state.forge_is_fictional = true;
                        }
                    });
                    ui.add_space(6.0);
                    ui.label(RichText::new("Optional Traits / Focus").font(theme::stats_font(11.0)).color(p.text_muted));
                    ui.add(
                        egui::TextEdit::multiline(&mut state.forge_features_input)
                            .desired_rows(2)
                            .desired_width(f32::INFINITY)
                            .hint_text("e.g. private behind-closed-doors voice, blunt, obsessed with primary letters"),
                    );
                    ui.add_space(6.0);
                    ui.horizontal_wrapped(|ui| {
                        if theme::outline_button_sized(ui, "+ Attach Docs / .srt...", [164.0, 26.0])
                            .on_hover_text("Attach local .pdf, .txt, .md, .srt, .vtt, .html, .csv, .json, or any text file to mine real quotes and memories.")
                            .clicked()
                            && let Some(files) = rfd::FileDialog::new()
                                .add_filter("Documents & Transcripts", &["pdf", "txt", "md", "srt", "vtt", "html", "htm", "csv", "json", "jsonl"])
                                .add_filter("All Files", &["*"])
                                .pick_files()
                        {
                            for f in files {
                                if !state.forge_doc_paths.contains(&f) {
                                    state.forge_doc_paths.push(f);
                                }
                            }
                        }
                        if !state.forge_doc_paths.is_empty() {
                            theme::pill_badge(
                                ui,
                                &format!("{} doc(s)", state.forge_doc_paths.len()),
                                p.accent_blue_pill_bg,
                                p.accent_blue_pill_fg,
                            );
                            if theme::outline_button_sized(ui, "Clear", [52.0, 24.0]).clicked() {
                                state.forge_doc_paths.clear();
                            }
                        }
                    });
                    ui.add_space(6.0);
                    let mut exp = state.explicit_search_enabled;
                    if ui
                        .checkbox(&mut exp, "Explicit / Unfiltered Web Search (SafeSearch Off)")
                        .on_hover_text("Disables SafeSearch (DuckDuckGo kp=-2 + Reddit include_over_18=on) so biographical harvesting captures real adult lives, controversies, and relationships.")
                        .changed()
                    {
                        set_explicit_search_pref(state, exp);
                    }
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        for (hrs, lbl) in [(0.5_f32, "30m"), (2.0, "2h"), (8.0, "8h")] {
                            if theme::segmented_button(ui, lbl, (state.forge_study_hours - hrs).abs() < 0.05).clicked() {
                                state.forge_study_hours = hrs;
                            }
                        }
                    });
                });

                ui.add_space(8.0);
                let can_forge = srv_status == ServerStatus::Ready
                    && !state.forge_loading
                    && (!state.forge_name_input.trim().is_empty() || !state.forge_features_input.trim().is_empty());
                ui.horizontal_wrapped(|ui| {
                    ui.add_enabled_ui(can_forge, |ui| {
                        if theme::primary_blue_button(ui, if state.forge_loading { "Harvesting..." } else { "Harvest Footprint & Create" })
                            .clicked()
                            && let Some(store) = state.store.clone()
                        {
                            spawn_forge_job(state, store, rt, host, port, None);
                        }
                        if theme::outline_button_sized(ui, "Harvest + Auto-Study", [156.0, 28.0])
                            .clicked()
                            && let Some(store) = state.store.clone()
                        {
                            spawn_forge_job(state, store, rt, host, port, Some(state.forge_study_hours));
                        }
                    });
                });

                if let Some(ref sum) = state.last_forge_summary {
                    ui.add_space(6.0);
                    ui.add(egui::Label::new(RichText::new(sum).font(theme::stats_font(11.0)).color(p.accent_green)).wrap());
                }

                ui.add_space(8.0);
                ui.label(RichText::new("Live Harvest & Thinking").font(theme::display_font(12.5)).color(p.accent_blue_pill_fg));
                Frame::new()
                    .fill(p.bg_input)
                    .stroke(Stroke::new(1.0, p.border_subtle))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(8.0)
                    .show(ui, |ui| {
                        ScrollArea::vertical()
                            .id_salt("her_v3_forge_think")
                            .max_height(170.0)
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(if state.live_thinking_buf.is_empty() {
                                            "Harvest status and live reasoning stream here."
                                        } else {
                                            &state.live_thinking_buf
                                        })
                                        .font(theme::stats_font(10.5))
                                        .color(p.text_secondary),
                                    )
                                    .wrap(),
                                );
                            });
                    });

                if state.autotrain_running {
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "Auto-Study: {} ({} pages)",
                                format_duration_hms(state.autotrain_progress.elapsed_secs),
                                state.autotrain_progress.urls_read
                            ))
                            .font(theme::stats_font(11.0))
                            .color(p.accent_green),
                        );
                        if theme::outline_button_sized(ui, "Stop", [54.0, 22.0]).clicked() {
                            state.autotrain_stop.store(true, Ordering::Release);
                        }
                    });
                }
            });

            // RIGHT: Person LoRA & Adapter Lab
            theme::section_frame().show(&mut cols[1], |ui| {
                ui.label(RichText::new("Person LoRA & Adapter Lab").font(theme::display_font(15.0)).color(p.heading_fg));
                ui.label(
                    RichText::new("Trained standalone .gguf LoRA adapters run at ~20–80 MB extra VRAM on top of your base GGUF. Export a dataset + Colab notebook to train on a free T4 GPU, then attach the .gguf here.")
                        .font(theme::stats_font(11.0))
                        .color(p.text_secondary),
                );
                ui.add_space(10.0);

                if let (Some(store), Some(pid)) = (state.store.clone(), state.selected_persona_id) {
                    let (q_cnt, m_cnt, total) = estimate_lora_pair_count(&store, pid);
                    ui.horizontal_wrapped(|ui| {
                        theme::pill_badge(ui, &format!("Quotes: {q_cnt}"), p.accent_blue_pill_bg, p.accent_blue_pill_fg);
                        theme::pill_badge(ui, &format!("Memories: {m_cnt}"), p.accent_purple_bg, p.accent_purple_fg);
                        theme::pill_badge(ui, &format!("Training Pairs: {total}"), p.accent_green_bg, p.accent_green);
                    });
                    ui.add_space(8.0);
                    ui.horizontal_wrapped(|ui| {
                        if theme::primary_blue_button(ui, "Export LoRA Pack (.jsonl + .ipynb)")
                            .on_hover_text("Creates dataset_sharegpt.jsonl, train_unsloth_lora.ipynb, and README_LORA.md inside lora_pack/.")
                            .clicked()
                        {
                            match export_persona_lora_pack(&store, pid, loaded_model_name) {
                                Ok(sum) => {
                                    state.lora_status = format!(
                                        "Exported {} pairs -> {}",
                                        sum.example_count,
                                        sum.pack_dir.display()
                                    );
                                }
                                Err(e) => state.lora_status = format!("Export failed: {e}"),
                            }
                        }
                        if theme::outline_button_sized(ui, "Open LoRA Folder", [132.0, 28.0]).clicked() {
                            open_folder_in_explorer(&store.persona_vault_dir(pid).join("lora_pack"));
                        }
                    });
                    if !state.lora_status.is_empty() {
                        ui.add_space(4.0);
                        ui.add(egui::Label::new(RichText::new(&state.lora_status).font(theme::stats_font(10.5)).color(p.accent_green)).wrap());
                    }

                    ui.add_space(12.0);
                    ui.separator();
                    ui.add_space(8.0);
                    ui.label(RichText::new("Attach Trained .gguf LoRA Adapter").font(theme::display_font(13.0)).color(p.heading_fg));

                    if let Some(pr) = state.active_persona().cloned() {
                        let cur_lora = pr.lora_path.clone().unwrap_or_default();
                        ui.add(
                            egui::Label::new(
                                RichText::new(if cur_lora.is_empty() {
                                    "Active LoRA: (none)"
                                } else {
                                    &cur_lora
                                })
                                .font(theme::stats_font(10.5))
                                .color(p.text_secondary),
                            )
                            .wrap(),
                        );
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            if theme::outline_button_sized(ui, "Attach .gguf LoRA...", [148.0, 26.0])
                                .on_hover_text("Attach a standalone .gguf LoRA layer (like an SD1.5 LoRA) and automatically reload llama-server with --lora-scaled.")
                                .clicked()
                                && let Some(path) = rfd::FileDialog::new()
                                    .add_filter("GGUF LoRA", &["gguf"])
                                    .pick_file()
                            {
                                let ps = path.to_string_lossy().to_string();
                                let _ = store.set_persona_steering(pid, Some(&ps), state.lora_scale_draft, pr.cvec_path.as_deref(), pr.cvec_scale);
                                state.pending_reload_lora = Some((Some(ps), state.lora_scale_draft));
                                state.status_banner = Some("Reloading server with standalone LoRA layer...".into());
                                state.refresh_selected();
                            }
                            if !cur_lora.is_empty() {
                                if theme::primary_blue_button(ui, "Reload w/ LoRA")
                                    .on_hover_text("Restart llama-server now with this standalone .gguf LoRA layer mounted at the chosen scale.")
                                    .clicked()
                                {
                                    state.pending_reload_lora = Some((Some(cur_lora.clone()), state.lora_scale_draft));
                                    state.status_banner = Some("Reloading server with standalone LoRA layer...".into());
                                }
                                if theme::outline_button_sized(ui, "Unload", [64.0, 26.0])
                                    .on_hover_text("Detach this LoRA layer and reload the clean frozen base model.")
                                    .clicked()
                                {
                                    let _ = store.set_persona_steering(pid, None, state.lora_scale_draft, pr.cvec_path.as_deref(), pr.cvec_scale);
                                    state.pending_reload_lora = Some((None, 1.0));
                                    state.status_banner = Some("Unloading LoRA layer...".into());
                                    state.refresh_selected();
                                }
                            }
                        });
                        ui.add_space(6.0);
                        let sl = ui.add(egui::Slider::new(&mut state.lora_scale_draft, 0.0..=1.5).text("LoRA Strength"));
                        if sl.changed() {
                            let _ = store.set_persona_steering(pid, pr.lora_path.as_deref(), state.lora_scale_draft, pr.cvec_path.as_deref(), pr.cvec_scale);
                        }
                        if sl.drag_stopped() && !cur_lora.is_empty() && srv_status == ServerStatus::Ready {
                            let scale = state.lora_scale_draft;
                            let url = format!("http://{host}:{port}/lora-adapters");
                            rt.spawn(async move {
                                let client = reqwest::Client::new();
                                let _ = client
                                    .post(&url)
                                    .timeout(std::time::Duration::from_secs(2))
                                    .json(&serde_json::json!([{ "id": 0, "scale": scale }]))
                                    .send()
                                    .await;
                            });
                            state.status_banner = Some(format!("Applied live LoRA strength {scale:.2}x via /lora-adapters."));
                        }
                        ui.add_space(4.0);
                        theme::pill_badge(
                            ui,
                            &format!("Dual-Hat: Persona {:.2}x | Coder 0.00x (auto)", state.lora_scale_draft),
                            p.tag_bg,
                            p.text_secondary,
                        );
                        ui.add_space(4.0);
                        ui.add(
                            egui::Label::new(
                                RichText::new("Standalone SD1.5-style LoRA layer: sits on top of your frozen base model via --lora-scaled. Drag LoRA Strength to blend live (auto-drops to 0.0 when building Python or 3D Worlds).")
                                    .font(theme::stats_font(10.0))
                                    .color(p.text_muted),
                            )
                            .wrap(),
                        );
                    }
                }
            });
        });
    });
}

fn spawn_forge_job(
    state: &mut HerUiState,
    store: HerMindStore,
    rt: &tokio::runtime::Runtime,
    host: &str,
    port: u16,
    auto_start_hours: Option<f32>,
) {
    let year_opt = state
        .forge_year_input
        .trim()
        .parse::<i32>()
        .ok()
        .filter(|y| (1000..=2100).contains(y));
    let req = ForgeRequest {
        person_name: state.forge_name_input.clone(),
        features: state.forge_features_input.clone(),
        anchor_year: year_opt,
        is_fictional: state.forge_is_fictional,
        doc_paths: state.forge_doc_paths.clone(),
    };
    state.forge_loading = true;
    state.live_thinking_buf.clear();
    let tx = state.forge_tx.clone();
    let h = host.to_string();
    rt.spawn(async move {
        let _ = tx.send(ForgeUiEvent::ThinkingClear);
        let tx_th = tx.clone();
        match ask_model_and_forge_persona_live(&store, &h, port, req, move |chunk| {
            let _ = tx_th.send(ForgeUiEvent::ThinkingDelta(chunk.to_string()));
        })
        .await
        {
            Ok(outcome) => {
                let _ = tx.send(ForgeUiEvent::Completed {
                    outcome,
                    auto_start_hours,
                });
            }
            Err(e) => {
                let _ = tx.send(ForgeUiEvent::Error(e));
            }
        }
    });
}

// ------------------------------------------------------------------
// TAB 4: FOOTPRINT & MIND (Quotes, Core/Era, Memories, Logs)
// ------------------------------------------------------------------

fn render_footprint_and_mind_tab(ui: &mut egui::Ui, state: &mut HerUiState, pid: i64) {
    let p = theme::p();
    ui.horizontal_wrapped(|ui| {
        for (t, lbl) in [
            (MindInspectorTab::VerbatimQuotes, "Verbatim Quotes"),
            (MindInspectorTab::CoreAndEra, "Core Identity & Era"),
            (MindInspectorTab::MemoriesAndSources, "Memories & Sources"),
            (MindInspectorTab::Logs, "Network & Logs"),
        ] {
            if theme::segmented_button(ui, lbl, state.mind_tab == t).clicked() {
                state.mind_tab = t;
            }
        }
    });
    ui.add_space(6.0);

    match state.mind_tab {
        MindInspectorTab::VerbatimQuotes => {
            theme::section_frame().show(ui, |ui| {
                if let Some(pr) = state.active_persona()
                    && let Some(ref sj) = pr.stylometry_json
                    && let Ok(sp) = serde_json::from_str::<StylometricProfile>(sj)
                {
                    theme::card_frame().show(ui, |ui| {
                        ui.label(RichText::new("Measured Stylometric Fingerprint (CPU)").font(theme::display_font(12.5)).color(p.accent_blue_pill_fg));
                        ui.add(egui::Label::new(RichText::new(stylometry_prompt_line(&sp)).font(theme::stats_font(11.0)).color(p.text_primary)).wrap());
                        ui.label(
                            RichText::new(format!(
                                "Avg {:.1} words/sentence · Short clauses {:.0}% · Questions {:.0}%",
                                sp.avg_sentence_words,
                                sp.short_clause_ratio * 100.0,
                                sp.question_ratio * 100.0
                            ))
                            .font(theme::stats_font(10.5))
                            .color(p.text_muted),
                        );
                    });
                    ui.add_space(6.0);
                }

                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut state.new_quote_text).desired_width(340.0).hint_text("Add real verbatim quote..."));
                    ui.add(egui::TextEdit::singleline(&mut state.new_quote_trigger).desired_width(120.0).hint_text("trigger topic"));
                    if theme::primary_blue_button(ui, "Add").clicked()
                        && !state.new_quote_text.trim().is_empty()
                        && let Some(ref store) = state.store
                    {
                        let trig = if state.new_quote_trigger.trim().is_empty() { "general" } else { state.new_quote_trigger.trim() };
                        let yr = state.active_persona().and_then(|pr| pr.anchor_year);
                        let _ = store.add_utterance(pid, state.new_quote_text.trim(), trig, "manual", yr);
                        state.new_quote_text.clear();
                        state.new_quote_trigger.clear();
                        state.refresh_selected();
                    }
                });
                ui.add_space(6.0);
                let mut del_id: Option<i64> = None;
                ScrollArea::vertical().id_salt(("her_v3_quotes", pid)).show(ui, |ui| {
                    for u in &state.utterances {
                        theme::card_frame().show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                theme::pill_badge(ui, &u.context_trigger, p.accent_blue_pill_bg, p.accent_blue_pill_fg);
                                ui.label(RichText::new(&u.source_label).font(theme::stats_font(10.0)).color(p.text_muted));
                                if theme::outline_button_sized(ui, "Delete", [52.0, 18.0]).clicked() {
                                    del_id = Some(u.id);
                                }
                            });
                            ui.add(egui::Label::new(RichText::new(format!("\"{}\"", u.quote)).color(p.text_primary)).wrap());
                        });
                        ui.add_space(4.0);
                    }
                });
                if let Some(id) = del_id
                    && let Some(ref store) = state.store
                {
                    let _ = store.delete_utterance(id);
                    state.refresh_selected();
                }
            });
        }
        MindInspectorTab::CoreAndEra => {
            theme::section_frame().show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Era Year:").color(p.text_muted));
                    ui.add(egui::TextEdit::singleline(&mut state.edit_era_year).desired_width(80.0).hint_text("Live"));
                    ui.checkbox(&mut state.edit_is_fictional, "Fictional Canon");
                    if theme::primary_blue_button(ui, "Save Era").clicked()
                        && let Some(ref store) = state.store
                    {
                        let yr = state.edit_era_year.trim().parse::<i32>().ok().filter(|y| (1000..=2100).contains(y));
                        let _ = store.set_persona_era_and_mode(pid, yr, state.edit_is_fictional);
                        state.status_banner = Some("Updated persona era & mode.".into());
                        state.refresh_selected();
                    }
                    if theme::outline_button_sized(ui, "Export JSON", [94.0, 26.0])
                        .on_hover_text("Export this persona as a clean, readable .json pack (no legacy .charnet).")
                        .clicked()
                        && let Some(ref store) = state.store
                        && let Ok(bytes) = store.export_epistemic_json(pid)
                    {
                        let slug: String = state
                            .active_persona()
                            .map(|pr| pr.name.to_ascii_lowercase().replace(' ', "_"))
                            .unwrap_or_else(|| "persona".into());
                        if let Some(save_path) = rfd::FileDialog::new()
                            .set_file_name(format!("{slug}_persona.json"))
                            .add_filter("Persona JSON", &["json"])
                            .save_file()
                        {
                            match std::fs::write(&save_path, &bytes) {
                                Ok(()) => state.status_banner = Some(format!("Exported '{}'.", save_path.display())),
                                Err(e) => state.status_banner = Some(format!("Export failed: {e}")),
                            }
                        }
                    }
                    if state.confirm_clear_legacy {
                        if theme::tinted_outline_button_sized(ui, "Confirm Clear", p.accent_red_bg, p.accent_red, p.accent_red, [102.0, 26.0])
                            .on_hover_text("Deletes old legacy preset personas (Strategist, Wanderer, Margaret Thatcher).")
                            .clicked()
                            && let Some(store) = state.store.clone()
                        {
                            state.shutdown_background();
                            match store.delete_legacy_preset_personas() {
                                Ok(n) => {
                                    state.status_banner = Some(format!("Cleared {n} old preset persona(s)."));
                                }
                                Err(e) => state.status_banner = Some(format!("Cleanup failed: {e}")),
                            }
                            state.confirm_clear_legacy = false;
                            state.selected_persona_id = None;
                            state.chat_messages.clear();
                            state.refresh_all();
                            if let Some(np) = state.selected_persona_id {
                                load_persona_chat_history(state, np);
                            }
                        }
                        if theme::outline_button_sized(ui, "Cancel", [60.0, 26.0]).clicked() {
                            state.confirm_clear_legacy = false;
                        }
                    } else if theme::outline_button_sized(ui, "Clear Old Presets", [118.0, 26.0])
                        .on_hover_text("Remove legacy preset/test personas (Strategist, Wanderer, Margaret Thatcher) from your database.")
                        .clicked()
                    {
                        state.confirm_clear_legacy = true;
                    }
                    if state.confirm_delete_persona == Some(pid) {
                        if theme::tinted_outline_button_sized(ui, "Confirm Delete", p.accent_red_bg, p.accent_red, p.accent_red, [110.0, 26.0]).clicked()
                            && let Some(store) = state.store.clone()
                        {
                            state.shutdown_background();
                            let _ = store.delete_persona(pid);
                            state.confirm_delete_persona = None;
                            state.selected_persona_id = None;
                            state.chat_messages.clear();
                            state.refresh_all();
                            if let Some(np) = state.selected_persona_id {
                                load_persona_chat_history(state, np);
                            }
                        }
                        if theme::outline_button_sized(ui, "Cancel", [62.0, 26.0]).clicked() {
                            state.confirm_delete_persona = None;
                        }
                    } else if theme::outline_button_sized(ui, "Delete Persona", [112.0, 26.0]).clicked() {
                        state.confirm_delete_persona = Some(pid);
                    }
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut state.new_main_content).desired_width(380.0).hint_text("Add locked first-person rule/memory..."));
                    if theme::outline_button_sized(ui, "Add Rule", [82.0, 26.0]).clicked()
                        && !state.new_main_content.trim().is_empty()
                        && let Some(ref store) = state.store
                    {
                        let _ = store.ui_add_main_memory(pid, &state.new_main_kind, state.new_main_content.trim());
                        state.new_main_content.clear();
                        state.refresh_selected();
                    }
                });
                ui.add_space(6.0);
                let mut del_m: Option<i64> = None;
                ScrollArea::vertical().id_salt(("her_v3_main", pid)).show(ui, |ui| {
                    for m in &state.main_memories {
                        theme::card_frame().show(ui, |ui| {
                            ui.horizontal(|ui| {
                                theme::pill_badge(ui, &m.slot_kind, p.accent_purple_bg, p.accent_purple_fg);
                                if theme::outline_button_sized(ui, "Delete", [52.0, 18.0]).clicked() {
                                    del_m = Some(m.id);
                                }
                            });
                            ui.add(egui::Label::new(RichText::new(&m.content).color(p.text_primary)).wrap());
                        });
                        ui.add_space(4.0);
                    }
                });
                if let Some(id) = del_m
                    && let Some(ref store) = state.store
                {
                    let _ = store.ui_delete_main_memory(id);
                    state.refresh_selected();
                }
            });
        }
        MindInspectorTab::MemoriesAndSources => {
            theme::section_frame().show(ui, |ui| {
                if theme::outline_button_sized(ui, "Open desk.md", [112.0, 26.0]).clicked()
                    && let Some(ref store) = state.store
                    && let Ok(desk) = store.ensure_desk_file(pid, state.active_persona().map(|pr| pr.name.as_str()).unwrap_or("Her"))
                {
                    open_world_in_browser(&desk.to_string_lossy());
                }
                ui.add_space(6.0);
                ScrollArea::vertical().id_salt(("her_v3_mems", pid)).show(ui, |ui| {
                    ui.label(RichText::new(format!("Web & Source Links ({})", state.addresses.len())).font(theme::display_font(12.5)).color(p.accent_blue_pill_fg));
                    for a in &state.addresses {
                        ui.add(egui::Label::new(RichText::new(format!("• {} ({}) — {}", a.title, a.uri, a.impression)).font(theme::stats_font(10.5)).color(p.text_secondary)).wrap());
                    }
                    ui.add_space(8.0);
                    let non_chat_count = state
                        .additional_memories
                        .iter()
                        .filter(|n| n.kind != "chat")
                        .count();
                    ui.label(RichText::new(format!("Facts & Notes ({non_chat_count})")).font(theme::display_font(12.5)).color(p.accent_purple_fg));
                    for n in &state.additional_memories {
                        if n.kind == "chat" {
                            continue;
                        }
                        ui.add(egui::Label::new(RichText::new(format!("[{}] {}: {}", n.kind, n.title, n.content)).font(theme::stats_font(10.5)).color(p.text_secondary)).wrap());
                    }
                });
            });
        }
        MindInspectorTab::Logs => {
            theme::section_frame().show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    for cat in ["All", "Net", "Playground", "Memory", "Error"] {
                        if theme::segmented_button(ui, cat, state.log_filter == cat).clicked() {
                            state.log_filter = cat.to_string();
                            state.refresh_selected();
                        }
                    }
                });
                ui.add_space(6.0);
                ScrollArea::vertical().id_salt(("her_v3_logs", pid)).show(ui, |ui| {
                    for l in &state.forensic_logs {
                        ui.add(
                            egui::Label::new(
                                RichText::new(format!("[{}] {}", l.category, l.summary))
                                    .font(theme::stats_font(10.5))
                                    .color(if l.category.eq_ignore_ascii_case("Error") {
                                        p.accent_red
                                    } else {
                                        p.text_secondary
                                    }),
                            )
                            .wrap(),
                        );
                    }
                });
            });
        }
    }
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
