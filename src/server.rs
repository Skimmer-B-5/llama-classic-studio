use crate::storage::app_data_dir;
use crate::types::*;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use parking_lot::Mutex;
use std::sync::Arc;
use tokio::sync::{mpsc, watch};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Level-triggered cooperative cancellation signal paired with Tokio abort so stopping or
/// regenerating drops the active HTTP stream immediately with zero lost wakeups.
#[derive(Clone)]
pub struct StreamCancelHandle {
    tx: Arc<watch::Sender<bool>>,
    rx: watch::Receiver<bool>,
}

impl Default for StreamCancelHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamCancelHandle {
    pub fn new() -> Self {
        let (tx, rx) = watch::channel(false);
        Self {
            tx: Arc::new(tx),
            rx,
        }
    }

    pub fn cancel(&self) {
        let _ = self.tx.send(true);
    }

    pub fn is_cancelled(&self) -> bool {
        *self.rx.borrow()
    }

    pub async fn notified(&self) {
        let mut rx = self.rx.clone();
        while !*rx.borrow_and_update() {
            if rx.changed().await.is_err() {
                break;
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServerStatus {
    Stopped,
    Starting,
    Ready,
    Error,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Delta {
        stream_id: u64,
        chat_id: String,
        msg_id: u64,
        content: String,
        reasoning: String,
    },
    Done {
        stream_id: u64,
        chat_id: String,
        msg_id: u64,
        tokens_per_sec: Option<f32>,
        ttft_secs: Option<f32>,
        gen_secs: f32,
        stop_reason: Option<String>,
    },
    Error {
        stream_id: u64,
        chat_id: String,
        msg_id: u64,
        message: String,
    },
}

pub struct ServerHandle {
    pub child: Option<Child>,
    pub status: ServerStatus,
    pub loaded_model_path: String,
    pub loaded_model_name: String,
    pub port: u16,
    pub host: String,
    pub logs: VecDeque<String>,
    pub last_error: Option<String>,
    pub last_tok_per_sec: Option<f32>,
    pub loading_stage: Option<String>,
    pub launch_gen: u64,
    pub active_backend_label: String,
    pub active_fa_label: String,
    pub active_kv_label: String,
}

impl Default for ServerHandle {
    fn default() -> Self {
        Self {
            child: None,
            status: ServerStatus::Stopped,
            loaded_model_path: String::new(),
            loaded_model_name: String::new(),
            port: 1234,
            host: "127.0.0.1".to_string(),
            logs: VecDeque::with_capacity(600),
            last_error: None,
            last_tok_per_sec: None,
            loading_stage: None,
            launch_gen: 0,
            active_backend_label: String::new(),
            active_fa_label: String::new(),
            active_kv_label: String::new(),
        }
    }
}

/// Maps bind-all listener hosts (`0.0.0.0`, `::`, empty) to loopback `127.0.0.1` for outbound HTTP client calls
/// (connecting directly to `0.0.0.0` fails on Windows Winsock with `WSAADDRNOTAVAIL`).
pub fn client_connect_host(host: &str) -> &str {
    let trimmed = host.trim();
    if trimmed.is_empty() || trimmed == "0.0.0.0" || trimmed == "::" || trimmed == "[::]" {
        "127.0.0.1"
    } else {
        trimmed
    }
}

fn parse_loading_stage(line: &str) -> Option<String> {
    let lower = line.to_ascii_lowercase();
    if lower.contains("model loaded")
        || lower.contains("server is listening")
        || lower.contains("listening on http")
    {
        return Some("Model loaded, finalizing...".to_string());
    }
    if lower.contains("load_tensors:") && lower.contains("offload") {
        let trimmed = line.split("load_tensors:").nth(1).unwrap_or(line).trim();
        return Some(trimmed.to_string());
    }
    if lower.contains("assigned to device")
        && let Some(pos) = lower.find("layer")
    {
        let sub = line[pos..].trim();
        return Some(format!("Loading {sub}"));
    }
    if lower.contains("sched_reserve:") {
        return Some("Reserving compute buffers...".to_string());
    }
    if lower.contains("llama_context:") || lower.contains("kv_cache") || lower.contains("allocating")
    {
        return Some("Allocating KV cache & context...".to_string());
    }
    if lower.contains("llama_model_load") || lower.contains("llm_load_print_meta") {
        return Some("Reading model metadata & tensors...".to_string());
    }
    if lower.contains("loading model") {
        return Some("Loading model into memory...".to_string());
    }
    None
}

impl ServerHandle {
    pub fn push_log(&mut self, line: String) {
        if let Some(stage) = parse_loading_stage(&line) {
            self.loading_stage = Some(stage);
        }
        if self.logs.len() >= 500 {
            self.logs.pop_front();
        }
        self.logs.push_back(line);
    }

    pub fn stop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        // Automatically purge HorizonKV session .blk files whenever a server session closes
        let _ = clear_hkv_disk_cache();
        self.status = ServerStatus::Stopped;
        self.loaded_model_path.clear();
        self.loaded_model_name.clear();
        self.last_error = None;
        self.loading_stage = None;
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

pub fn hkv_cache_dir() -> PathBuf {
    app_data_dir().join("hkv_cache")
}

pub fn hkv_disk_cache_bytes() -> u64 {
    let dir = hkv_cache_dir();
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return 0;
    };
    rd.flatten()
        .filter_map(|e| e.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .sum()
}

/// Computes the pinned attention-sink size for HorizonKV so long character role cards /
/// system prompts are NEVER evicted into cold blocks (preventing role amnesia & hallucination).
pub fn effective_hkv_sink(load: &LoadParams, effective_sys_prompt: &str) -> u32 {
    let sys_toks = if effective_sys_prompt.trim().is_empty() {
        0
    } else {
        estimate_tokens(effective_sys_prompt) as u32
    };
    let needed = if sys_toks > 0 {
        sys_toks.saturating_add(64)
    } else {
        0
    };
    load.hkv_sink.max(needed).clamp(128, 1024)
}

pub fn clear_hkv_disk_cache() -> (usize, u64) {
    let dir = hkv_cache_dir();
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return (0, 0);
    };
    let mut removed = 0usize;
    let mut freed = 0u64;
    for entry in rd.flatten() {
        let p = entry.path();
        if let Ok(meta) = entry.metadata()
            && meta.is_file()
            && std::fs::remove_file(&p).is_ok()
        {
            removed += 1;
            freed += meta.len();
        }
    }
    (removed, freed)
}

pub fn resolve_hkv_backend_exe(kind: BackendKind, custom_path: &str) -> Option<PathBuf> {
    if kind == BackendKind::Custom {
        let p = PathBuf::from(custom_path.trim());
        return p.exists().then_some(p);
    }

    let mut search_roots = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        search_roots.push(dir.to_path_buf());
        if let Some(p1) = dir.parent() {
            search_roots.push(p1.to_path_buf());
            if let Some(p2) = p1.parent() {
                search_roots.push(p2.to_path_buf());
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        search_roots.push(cwd);
    }
    search_roots.push(crate::storage::app_data_dir());

    for root in search_roots {
        let cand = root.join("backends").join("vulkan-hkv").join("llama-server.exe");
        if cand.exists() {
            return Some(cand);
        }
    }
    None
}

pub fn resolve_backend_exe(kind: BackendKind, custom_path: &str) -> Option<PathBuf> {
    if kind == BackendKind::Custom {
        let p = PathBuf::from(custom_path.trim());
        return p.exists().then_some(p);
    }

    let sub_order: &[&str] = match kind {
        BackendKind::Vulkan => &["vulkan"],
        BackendKind::Cuda12 => &["cuda"],
        BackendKind::Cpu => &["cpu", "vulkan", "cuda"],
        BackendKind::Custom => return None,
    };

    let mut search_roots = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        search_roots.push(dir.to_path_buf());
        if let Some(p1) = dir.parent() {
            search_roots.push(p1.to_path_buf());
            if let Some(p2) = p1.parent() {
                search_roots.push(p2.to_path_buf());
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        search_roots.push(cwd);
    }
    search_roots.push(crate::storage::app_data_dir());

    for sub in sub_order {
        for root in &search_roots {
            let cand = root.join("backends").join(sub).join("llama-server.exe");
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    None
}

/// Enforces low-VRAM KV-cache quantization (`q8_0` for K and V unless already `q4_0`)
/// whenever the detected GPU has <= 4 GB VRAM, reserving GPU headroom for `llama-server`.
pub fn enforce_low_vram_load_params(load: &mut LoadParams, detected_vram_mb: f32) {
    if detected_vram_mb > 0.0 && detected_vram_mb <= 4096.0 {
        if matches!(load.cache_type_k, KvCacheType::F16 | KvCacheType::F32) {
            load.cache_type_k = KvCacheType::Q8_0;
        }
        if matches!(load.cache_type_v, KvCacheType::F16 | KvCacheType::F32) {
            load.cache_type_v = KvCacheType::Q8_0;
        }
    }
}

pub fn build_server_args(
    model: &LocalModelInfo,
    load: &LoadParams,
    inf: &InferenceParams,
    host: &str,
    port: u16,
    cors: bool,
) -> Vec<String> {
    let use_hkv = load.kv_cache_mode == KvCacheMode::HorizonKv;
    let eff_fa = if use_hkv {
        FlashAttnMode::On
    } else {
        load.flash_attn
    };
    let eff_kv_k = if use_hkv && matches!(load.cache_type_k, KvCacheType::F16 | KvCacheType::F32) {
        KvCacheType::Q8_0
    } else {
        load.cache_type_k
    };
    let eff_kv_v = if use_hkv && matches!(load.cache_type_v, KvCacheType::F16 | KvCacheType::F32) {
        KvCacheType::Q8_0
    } else {
        load.cache_type_v
    };

    let mut args = vec![
        "-m".to_string(),
        model.path.clone(),
        "--host".to_string(),
        host.to_string(),
        "--port".to_string(),
        port.to_string(),
        "-c".to_string(),
        load.n_ctx.to_string(),
        "-b".to_string(),
        load.n_batch.to_string(),
        "-ub".to_string(),
        load.n_ubatch.max(32).to_string(),
        "-t".to_string(),
        inf.n_threads.max(1).to_string(),
        // Single active conversation slot avoids llama-server's default 4x KV-cache allocation
        // and prevents multi-slot VRAM oversubscription that forces Flash Attention to disable.
        "-np".to_string(),
        "1".to_string(),
        "-fit".to_string(),
        "off".to_string(),
        "--flash-attn".to_string(),
        eff_fa.as_cli().to_string(),
        "--cache-type-k".to_string(),
        eff_kv_k.as_cli().to_string(),
        "--cache-type-v".to_string(),
        eff_kv_v.as_cli().to_string(),
    ];

    let ngl = if load.backend_kind == BackendKind::Cpu || !load.gpu_offload_enabled {
        0
    } else {
        load.n_gpu_layers
    };
    args.push("-ngl".to_string());
    args.push(ngl.to_string());

    if load.use_mlock {
        args.push("--mlock".to_string());
    }
    if !load.use_mmap {
        args.push("--no-mmap".to_string());
    }
    if load.no_warmup {
        args.push("--no-warmup".to_string());
    }
    if load.cont_batching {
        args.push("--cont-batching".to_string());
    } else {
        args.push("--no-cont-batching".to_string());
    }
    if use_hkv {
        // Mutually exclusive HorizonKV O(1) sparse paging mode (disables standard KV shift/reuse)
        args.push("--hkv".to_string());
        if load.hkv_use_disk {
            let dir = hkv_cache_dir();
            args.push("--hkv-dir".to_string());
            args.push(dir.to_string_lossy().to_string());
        }
        args.push("--hkv-sink".to_string());
        args.push(load.hkv_sink.max(16).to_string());
        args.push("--hkv-hot".to_string());
        args.push(load.hkv_hot.max(128).to_string());
        args.push("--hkv-ret".to_string());
        args.push(load.hkv_ret.max(128).to_string());
        args.push("--hkv-block-size".to_string());
        args.push("16".to_string());
        args.push("--hkv-ram-mb".to_string());
        args.push(load.hkv_ram_mb.clamp(32, 4096).to_string());
        args.push("--hkv-refresh-n".to_string());
        args.push(load.hkv_refresh_n.clamp(1, 16).to_string());
        args.push("--hkv-drift-tau".to_string());
        args.push(format!("{:.2}", load.hkv_drift_tau.clamp(0.05, 0.95)));
    } else {
        if load.context_shift {
            args.push("--context-shift".to_string());
        } else {
            args.push("--no-context-shift".to_string());
        }
        if load.cache_reuse > 0 {
            args.push("--cache-reuse".to_string());
            args.push(load.cache_reuse.to_string());
        }
    }
    let slots_dir = app_data_dir().join("slots");
    args.push("--slot-save-path".to_string());
    args.push(slots_dir.to_string_lossy().to_string());

    if load.n_cpu_moe > 0 {
        args.push("--n-cpu-moe".to_string());
        args.push(load.n_cpu_moe.to_string());
    }
    if load.rope_freq_base > 0.0 {
        args.push("--rope-freq-base".to_string());
        args.push(format!("{}", load.rope_freq_base));
    }
    if load.rope_freq_scale > 0.0 {
        args.push("--rope-freq-scale".to_string());
        args.push(format!("{}", load.rope_freq_scale));
    }
    if load.main_gpu > 0 {
        args.push("--main-gpu".to_string());
        args.push(load.main_gpu.to_string());
    }
    if load.jinja_auto {
        args.push("--jinja".to_string());
        // Avoid re-injecting multi-hundred-token prior reasoning traces into every subsequent turn.
        args.push("--no-reasoning-preserve".to_string());
    } else {
        args.push("--no-jinja".to_string());
    }
    if model.is_embedding {
        args.push("--embeddings".to_string());
    }
    if !load.mmproj_path.trim().is_empty() && Path::new(load.mmproj_path.trim()).exists() {
        args.push("--mmproj".to_string());
        args.push(load.mmproj_path.trim().to_string());
    }
    if !load.draft_model_path.trim().is_empty() && Path::new(load.draft_model_path.trim()).exists() {
        args.push("--spec-draft-model".to_string());
        args.push(load.draft_model_path.trim().to_string());
        args.push("--spec-draft-n-max".to_string());
        args.push(load.draft_max.max(1).to_string());
        args.push("--spec-draft-ngl".to_string());
        args.push(load.n_gpu_layers_draft.to_string());
    }
    if !load.active_lora_path.trim().is_empty() && Path::new(load.active_lora_path.trim()).exists() {
        let lp = load.active_lora_path.trim();
        let sc = load.active_lora_scale.clamp(0.0, 2.0);
        args.push("--lora-scaled".to_string());
        args.push(format!("{lp}:{sc:.3}"));
    }
    if cors {
        args.push("--cors".to_string());
        args.push("*".to_string());
    }
    args
}

pub fn launch_server(
    handle: Arc<Mutex<ServerHandle>>,
    rt: &tokio::runtime::Runtime,
    model: LocalModelInfo,
    load: LoadParams,
    inf: InferenceParams,
    host: String,
    port: u16,
    cors: bool,
) {
    let use_hkv = load.kv_cache_mode == KvCacheMode::HorizonKv;
    let exe_opt = if use_hkv {
        resolve_hkv_backend_exe(load.backend_kind, &load.custom_server_path)
    } else {
        resolve_backend_exe(load.backend_kind, &load.custom_server_path)
    };
    let Some(exe) = exe_opt else {
        let mut g = handle.lock();
        g.status = ServerStatus::Error;
        g.last_error = Some(if use_hkv {
            "Could not locate HorizonKV llama-server.exe in backends/vulkan-hkv/. Switch back to Standard KV or restore backends/vulkan-hkv/.".to_string()
        } else {
            format!(
                "Could not locate llama-server.exe for {:?}. Check backends/ folder or set Custom Binary path.",
                load.backend_kind
            )
        });
        return;
    };

    let args = build_server_args(&model, &load, &inf, &host, port, cors);
    let my_gen = {
        let mut g = handle.lock();
        // Stop any running llama-server FIRST so Windows releases file locks on HKV .blk files!
        g.stop();
        g.launch_gen = g.launch_gen.wrapping_add(1);
        g.status = ServerStatus::Starting;
        g.loading_stage = Some(if use_hkv {
            "Starting HorizonKV (Rust O(1)) llama-server...".to_string()
        } else {
            "Starting llama-server...".to_string()
        });
        g.loaded_model_path = model.path.clone();
        g.loaded_model_name = model.display_name.clone();
        g.port = port;
        g.host = host.clone();
        g.last_error = None;
        g.active_backend_label = if use_hkv {
            "Vulkan HorizonKV (Rust)".to_string()
        } else {
            match load.backend_kind {
                BackendKind::Cuda12 => "CUDA 12.4".to_string(),
                BackendKind::Vulkan => "Vulkan".to_string(),
                BackendKind::Cpu => "CPU".to_string(),
                BackendKind::Custom => "Custom".to_string(),
            }
        };
        g.active_fa_label = if use_hkv {
            "on".to_string()
        } else {
            load.flash_attn.as_cli().to_string()
        };
        g.active_kv_label = format!(
            "{}/{}",
            load.cache_type_k.as_cli(),
            load.cache_type_v.as_cli()
        );
        g.push_log(format!("> {} {}", exe.display(), args.join(" ")));
        g.launch_gen
    };

    if use_hkv && load.hkv_use_disk {
        let _ = std::fs::create_dir_all(hkv_cache_dir());
        let _ = clear_hkv_disk_cache();
    }

    let mut cmd = Command::new(&exe);
    if let Some(dir) = exe.parent() {
        cmd.current_dir(dir);
    }
    if use_hkv {
        cmd.env("LLAMA_HKV_ENGINE", "rust");
    }
    cmd.args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW);

    match cmd.spawn() {
        Ok(mut child) => {
            if let Some(stdout) = child.stdout.take() {
                let h_out = Arc::clone(&handle);
                std::thread::spawn(move || {
                    let reader = BufReader::new(stdout);
                    for line in reader.lines().map_while(Result::ok) {
                        h_out.lock().push_log(line);
                    }
                });
            }
            if let Some(stderr) = child.stderr.take() {
                let h_err = Arc::clone(&handle);
                std::thread::spawn(move || {
                    let reader = BufReader::new(stderr);
                    for line in reader.lines().map_while(Result::ok) {
                        h_err.lock().push_log(line);
                    }
                });
            }
            {
                let mut g = handle.lock();
                if g.launch_gen != my_gen || g.status == ServerStatus::Stopped {
                    let _ = child.kill();
                    let _ = child.wait();
                    return;
                }
                if let Some(mut prev) = g.child.replace(child) {
                    let _ = prev.kill();
                    let _ = prev.wait();
                }
            }

            // Poll /health until ready or exited (strictly guarded by launch_gen)
            let h_health = Arc::clone(&handle);
            let connect_host = client_connect_host(&host).to_string();
            rt.spawn(async move {
                let client = reqwest::Client::builder()
                    .timeout(std::time::Duration::from_secs(2))
                    .build()
                    .unwrap_or_else(|_| reqwest::Client::new());
                let url = format!("http://{connect_host}:{port}/health");
                for _ in 0..180 {
                    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                    let still_same = {
                        let mut g = h_health.lock();
                        if g.launch_gen != my_gen || g.status == ServerStatus::Stopped {
                            return;
                        }
                        if let Some(child) = &mut g.child
                            && let Ok(Some(exit)) = child.try_wait()
                        {
                            g.status = ServerStatus::Error;
                            g.last_error = Some(format!("llama-server exited with {exit}"));
                            g.child = None;
                            return;
                        }
                        true
                    };
                    if !still_same {
                        return;
                    }
                    if let Ok(resp) = client.get(&url).send().await
                        && resp.status().is_success()
                    {
                        let mut g = h_health.lock();
                        if g.launch_gen == my_gen && g.status == ServerStatus::Starting {
                            g.status = ServerStatus::Ready;
                            g.loading_stage = None;
                        }
                        return;
                    }
                }
                let mut g = h_health.lock();
                if g.launch_gen == my_gen && g.status == ServerStatus::Starting {
                    if let Some(mut c) = g.child.take() {
                        let _ = c.kill();
                        let _ = c.wait();
                    }
                    g.status = ServerStatus::Error;
                    g.last_error = Some("Timed out waiting for llama-server /health".to_string());
                }
            });
        }
        Err(e) => {
            let mut g = handle.lock();
            if g.launch_gen == my_gen {
                g.status = ServerStatus::Error;
                g.last_error = Some(format!("Failed to launch llama-server: {e}"));
            }
        }
    }
}

pub fn estimate_tokens(text: &str) -> usize {
    (text.chars().count() + 3) / 4
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ServerKvStats {
    pub used_tokens: Option<usize>,
    pub total_tokens: Option<usize>,
}

pub async fn tokenize_text(
    client: &reqwest::Client,
    host: &str,
    port: u16,
    content: &str,
) -> Option<usize> {
    let connect_host = client_connect_host(host);
    let url = format!("http://{connect_host}:{port}/tokenize");
    let resp = client
        .post(&url)
        .timeout(std::time::Duration::from_secs(2))
        .json(&serde_json::json!({ "content": content }))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let val: serde_json::Value = resp.json().await.ok()?;
    val.get("tokens")
        .and_then(|t| t.as_array())
        .map(|arr| arr.len())
}

pub async fn fetch_kv_cache_usage(
    client: &reqwest::Client,
    host: &str,
    port: u16,
) -> Option<ServerKvStats> {
    let mut stats = ServerKvStats::default();
    let connect_host = client_connect_host(host);
    let slots_url = format!("http://{connect_host}:{port}/slots");
    if let Ok(resp) = client
        .get(&slots_url)
        .timeout(std::time::Duration::from_secs(2))
        .send()
        .await
        && resp.status().is_success()
        && let Ok(val) = resp.json::<serde_json::Value>().await
        && let Some(slot0) = val.as_array().and_then(|a| a.first())
    {
        stats.total_tokens = slot0.get("n_ctx").and_then(|v| v.as_u64()).map(|n| n as usize);
        stats.used_tokens = slot0
            .get("n_past")
            .and_then(|v| v.as_u64())
            .or_else(|| {
                slot0
                    .get("next_token")
                    .and_then(|nt| nt.get("n_past"))
                    .and_then(|v| v.as_u64())
            })
            .map(|n| n as usize);
    }

    if stats.total_tokens.is_none() {
        let props_url = format!("http://{connect_host}:{port}/props");
        if let Ok(resp) = client
            .get(&props_url)
            .timeout(std::time::Duration::from_secs(2))
            .send()
            .await
            && resp.status().is_success()
            && let Ok(val) = resp.json::<serde_json::Value>().await
        {
            stats.total_tokens = val
                .get("default_generation_settings")
                .and_then(|g| g.get("n_ctx"))
                .and_then(|v| v.as_u64())
                .or_else(|| val.get("n_ctx").and_then(|v| v.as_u64()))
                .map(|n| n as usize);
        }
    }

    (stats.used_tokens.is_some() || stats.total_tokens.is_some()).then_some(stats)
}

fn trim_messages_for_policy(
    messages: &[ChatMessage],
    system_prompt: &str,
    n_ctx: u32,
    n_predict: i32,
    policy: ContextOverflowPolicy,
) -> Result<Vec<(Role, String, Vec<ChatAttachment>)>, String> {
    let reserve = if n_predict > 0 { n_predict as usize } else { 512 };
    let budget = (n_ctx as usize).saturating_sub(reserve.min(n_ctx as usize / 2));

    let mut list: Vec<(Role, String, Vec<ChatAttachment>)> = messages
        .iter()
        .filter_map(|m| {
            m.current()
                .map(|v| (m.role, v.content.clone(), v.attachments.clone()))
        })
        .collect();

    let count_all = |items: &[(Role, String, Vec<ChatAttachment>)]| -> usize {
        let sys_t = if system_prompt.trim().is_empty() {
            0
        } else {
            estimate_tokens(system_prompt) + 8
        };
        sys_t
            + items
                .iter()
                .map(|(_, c, att)| estimate_tokens(c) + att.len() * 256 + 6)
                .sum::<usize>()
    };

    if count_all(&list) <= budget {
        return Ok(list);
    }

    match policy {
        ContextOverflowPolicy::StopAtLimit => Err(format!(
            "Conversation (~{} tokens) exceeds context budget (~{} tokens) under 'Stop at limit' policy.",
            count_all(&list),
            budget
        )),
        ContextOverflowPolicy::RollingWindow => {
            while list.len() > 1 && count_all(&list) > budget {
                list.remove(0);
            }
            Ok(list)
        }
        ContextOverflowPolicy::KeepSystemAndFirstTruncateMiddle => {
            while list.len() > 2 && count_all(&list) > budget {
                list.remove(1);
            }
            Ok(list)
        }
    }
}

/// Gently modulates temperature according to the 7-stage magnetic Response Depth slider
/// so minimal levels stay focused while higher levels offer richer expressive variety
/// (preserves exact greedy decoding when `inf.temp <= 0.0`).
pub fn effective_temperature(inf: &InferenceParams) -> f32 {
    if inf.temp <= 0.0 {
        return 0.0;
    }
    (inf.temp + inf.response_depth.temperature_delta()).clamp(0.05, 1.5)
}

/// Formats conversation messages into a single raw prompt string using the chat's template prefixes/suffixes.
pub fn effective_system_prompt(chat: &ChatSession) -> String {
    let base = chat.system_prompt.trim();
    let cont = chat.continuation_context.trim();
    let mut parts: Vec<String> = Vec::new();
    if !base.is_empty() {
        parts.push(base.to_string());
    }
    if let Some(style_dir) = chat.inference_params.response_depth.prompt_directive() {
        parts.push(format!("[RESPONSE STYLE]\n{style_dir}"));
    }
    if !cont.is_empty() {
        parts.push(format!(
            "[STORY CONTINUATION BACKGROUND]\n\
The following summary captures the established story canon, characters, writing style, and exact pause point from the previous conversation. Continue the story naturally from the CURRENT SCENE — CONTINUATION POINT without repeating the summary or concluding unresolved conflicts.\n\n\
{cont}"
        ));
    }
    if parts.is_empty() {
        chat.system_prompt.clone()
    } else {
        parts.join("\n\n")
    }
}

pub fn format_raw_prompt(
    chat: &ChatSession,
    messages: &[(Role, String, Vec<ChatAttachment>)],
    continue_last: bool,
) -> String {
    let inf = &chat.inference_params;
    let mut prompt = String::new();
    let eff_sys = effective_system_prompt(chat);
    if !eff_sys.trim().is_empty() {
        prompt.push_str(&inf.pre_prompt_prefix);
        prompt.push_str(&eff_sys);
        prompt.push_str(&inf.pre_prompt_suffix);
    }
    let total = messages.len();
    for (i, (role, content, _)) in messages.iter().enumerate() {
        let is_last_continue = continue_last && i + 1 == total && *role == Role::Assistant;
        match role {
            Role::User => {
                prompt.push_str(&inf.input_prefix);
                prompt.push_str(content);
                prompt.push_str(&inf.input_suffix);
            }
            Role::Assistant => {
                prompt.push_str(content);
                if !is_last_continue {
                    prompt.push('\n');
                }
            }
            Role::System => {
                prompt.push_str(content);
            }
        }
    }
    prompt
}

/// Builds the OpenAI-compatible `/v1/chat/completions` JSON payload for this chat.
pub fn validate_structured_output(
    mode: StructuredOutputMode,
    spec: &str,
) -> Result<(), String> {
    let trimmed = spec.trim();
    match mode {
        StructuredOutputMode::None => Ok(()),
        StructuredOutputMode::JsonSchema => {
            if trimmed.is_empty() {
                return Err("JSON Schema cannot be empty when JSON Schema mode is selected.".into());
            }
            let val: Value = serde_json::from_str(trimmed)
                .map_err(|e| format!("Invalid JSON Schema: {e}"))?;
            if !val.is_object() && !val.is_boolean() {
                return Err("JSON Schema must be a JSON object or boolean schema.".into());
            }
            Ok(())
        }
        StructuredOutputMode::Gbnf => {
            if trimmed.is_empty() {
                return Err("GBNF grammar cannot be empty when GBNF mode is selected.".into());
            }
            if !trimmed.contains("::=") {
                return Err("GBNF grammar must contain at least one `::=` rule (e.g. root ::= ...).".into());
            }
            Ok(())
        }
    }
}

/// Computes the effective per-request thinking token budget so reasoning models
/// never think longer than the generation itself (capped at <= 50% of `n_predict`).
pub fn effective_reasoning_budget(inf: &InferenceParams) -> i32 {
    if !inf.thinking_enabled || inf.reasoning_budget == 0 {
        return 0;
    }
    let half_cap = if inf.n_predict >= 128 {
        (inf.n_predict / 2).max(64)
    } else if inf.n_predict > 0 {
        (inf.n_predict / 2).max(16)
    } else {
        512
    };
    if inf.reasoning_budget < 0 {
        half_cap
    } else {
        inf.reasoning_budget.min(half_cap)
    }
}

pub fn build_chat_api_payload(
    chat: &ChatSession,
    messages: &[(Role, String, Vec<ChatAttachment>)],
    continue_last: bool,
) -> Value {
    let inf = &chat.inference_params;
    let mut payload_msgs: Vec<Value> = Vec::new();
    let eff_sys = effective_system_prompt(chat);
    if !eff_sys.trim().is_empty() {
        payload_msgs.push(json!({
            "role": "system",
            "content": eff_sys,
        }));
    }

    let mut normalized: Vec<(Role, String, Vec<ChatAttachment>)> = Vec::with_capacity(messages.len());
    for (role, content, attachments) in messages {
        let norm_role = match role {
            Role::System => Role::User,
            other => *other,
        };
        if let Some((last_role, last_content, last_atts)) = normalized.last_mut()
            && *last_role == norm_role
        {
            if !content.is_empty() {
                if !last_content.is_empty() {
                    last_content.push_str("\n\n");
                }
                last_content.push_str(content);
            }
            last_atts.extend(attachments.iter().cloned());
        } else {
            normalized.push((norm_role, content.clone(), attachments.clone()));
        }
    }
    if normalized.first().is_some_and(|(r, _, _)| *r == Role::Assistant) {
        normalized.insert(0, (Role::User, "Continue.".to_string(), Vec::new()));
    }
    if normalized.is_empty() {
        normalized.push((Role::User, "Hello.".to_string(), Vec::new()));
    }

    for (role, content, attachments) in &normalized {
        let role_str = match role {
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::System => "system",
        };
        if attachments.is_empty() {
            payload_msgs.push(json!({
                "role": role_str,
                "content": content,
            }));
        } else {
            let mut parts = Vec::new();
            if !content.is_empty() {
                parts.push(json!({ "type": "text", "text": content }));
            }
            for att in attachments {
                parts.push(json!({
                    "type": "image_url",
                    "image_url": { "url": att.data_url }
                }));
            }
            payload_msgs.push(json!({
                "role": role_str,
                "content": parts,
            }));
        }
    }

    let mut b = json!({
        "messages": payload_msgs,
        "stream": true,
        "stream_options": { "include_usage": true },
        "temperature": effective_temperature(inf),
        "top_k": inf.top_k,
        "max_tokens": if inf.n_predict <= 0 { Value::Null } else { json!(inf.n_predict) },
        "presence_penalty": inf.presence_penalty,
        "frequency_penalty": inf.frequency_penalty,
    });

    if let Some(obj) = b.as_object_mut() {
        if inf.top_p_enabled {
            obj.insert("top_p".to_string(), json!(inf.top_p));
        } else {
            obj.insert("top_p".to_string(), json!(1.0));
        }
        if inf.min_p_enabled {
            obj.insert("min_p".to_string(), json!(inf.min_p));
        }
        if inf.repeat_penalty_enabled {
            obj.insert("repeat_penalty".to_string(), json!(inf.repeat_penalty));
            obj.insert("repeat_last_n".to_string(), json!(inf.repeat_last_n));
        } else {
            obj.insert("repeat_penalty".to_string(), json!(1.0));
        }
        if inf.dry_multiplier > 0.0 {
            obj.insert("dry_multiplier".to_string(), json!(inf.dry_multiplier));
        }
        if inf.seed >= 0 {
            obj.insert("seed".to_string(), json!(inf.seed));
        }
        let eff_budget = effective_reasoning_budget(inf);
        if eff_budget == 0 {
            obj.insert("enable_thinking".to_string(), json!(false));
            obj.insert("reasoning_budget".to_string(), json!(0));
            obj.insert("reasoning_budget_tokens".to_string(), json!(0));
            obj.insert("thinking_budget_tokens".to_string(), json!(0));
            obj.insert(
                "chat_template_kwargs".to_string(),
                json!({ "enable_thinking": false }),
            );
        } else {
            obj.insert("enable_thinking".to_string(), json!(true));
            obj.insert(
                "chat_template_kwargs".to_string(),
                json!({ "enable_thinking": true }),
            );
            obj.insert("reasoning_budget".to_string(), json!(eff_budget));
            obj.insert("reasoning_budget_tokens".to_string(), json!(eff_budget));
            obj.insert("thinking_budget_tokens".to_string(), json!(eff_budget));
            obj.insert(
                "reasoning_budget_message".to_string(),
                json!("\nFinal answer:"),
            );
        }
        if continue_last {
            obj.insert("continue_final_message".to_string(), json!(true));
            obj.insert("add_generation_prompt".to_string(), json!(false));
        }
        match inf.structured_output_mode {
            StructuredOutputMode::None => {}
            StructuredOutputMode::JsonSchema => {
                if let Ok(schema_val) = serde_json::from_str::<Value>(inf.structured_output_spec.trim()) {
                    obj.insert(
                        "response_format".to_string(),
                        json!({
                            "type": "json_schema",
                            "json_schema": {
                                "name": "structured_output",
                                "strict": true,
                                "schema": schema_val,
                            }
                        }),
                    );
                }
            }
            StructuredOutputMode::Gbnf => {
                let g = inf.structured_output_spec.trim();
                if !g.is_empty() {
                    obj.insert("grammar".to_string(), json!(g));
                }
            }
        }
    }
    b
}

/// Builds isolated conversation turns for `Regenerate from Prompt`, including ONLY context strictly
/// preceding `target_idx` plus the original response and rewrite instructions.
pub fn build_rewrite_messages(
    chat: &ChatSession,
    target_idx: usize,
    original_response: &str,
    custom_instruction: &str,
    preset: Option<CustomRewritePreset>,
) -> Result<Vec<(Role, String, Vec<ChatAttachment>)>, String> {
    let preceding_slice = chat.messages.get(..target_idx).unwrap_or(&chat.messages);
    let eff_sys = effective_system_prompt(chat);
    let mut trimmed = trim_messages_for_policy(
        preceding_slice,
        &eff_sys,
        chat.load_params.n_ctx,
        chat.inference_params.n_predict,
        chat.overflow_policy,
    )?;

    let mut directive = String::from(
        "Rewrite the following assistant response based strictly on the conversation context above.\n\n",
    );
    directive.push_str("[Original assistant response to rewrite]\n");
    directive.push_str(original_response.trim());
    directive.push_str("\n\n[Rewrite instructions]");
    if let Some(p) = preset {
        directive.push('\n');
        if p.instruction.trim().is_empty() {
            directive.push_str(&format!("Style preset ({})", p.label));
        } else {
            directive.push_str(&p.instruction);
        }
    }
    let custom_clean = custom_instruction.trim();
    if !custom_clean.is_empty() {
        directive.push_str("\nCustom instruction: ");
        directive.push_str(custom_clean);
    }
    directive.push_str(
        "\n\nReturn only the rewritten assistant response without commentary or meta-explanation.",
    );

    trimmed.push((Role::User, directive, Vec::new()));
    Ok(trimmed)
}

#[allow(clippy::too_many_arguments)]
pub fn stream_chat_completion(
    rt: &tokio::runtime::Runtime,
    host: String,
    port: u16,
    chat: ChatSession,
    target_msg_id: u64,
    continue_last: bool,
    stream_id: u64,
    cancel: StreamCancelHandle,
    tx: mpsc::UnboundedSender<StreamEvent>,
) -> tokio::task::AbortHandle {
    stream_prepared_completion(
        rt,
        host,
        port,
        chat,
        target_msg_id,
        continue_last,
        false,
        None,
        stream_id,
        cancel,
        tx,
    )
}

/// Same as `stream_chat_completion`, but disables KV prefix reuse (`cache_prompt: false`) when
/// HorizonKV is active so mid-conversation regenerations never hit a cold-block straddle hole.
#[allow(clippy::too_many_arguments)]
pub fn stream_chat_completion_fresh(
    rt: &tokio::runtime::Runtime,
    host: String,
    port: u16,
    chat: ChatSession,
    target_msg_id: u64,
    continue_last: bool,
    stream_id: u64,
    cancel: StreamCancelHandle,
    tx: mpsc::UnboundedSender<StreamEvent>,
) -> tokio::task::AbortHandle {
    stream_prepared_completion(
        rt,
        host,
        port,
        chat,
        target_msg_id,
        continue_last,
        true,
        None,
        stream_id,
        cancel,
        tx,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn stream_rewrite_completion(
    rt: &tokio::runtime::Runtime,
    host: String,
    port: u16,
    chat: ChatSession,
    target_idx: usize,
    target_msg_id: u64,
    original_response: String,
    custom_instruction: String,
    preset: Option<CustomRewritePreset>,
    stream_id: u64,
    cancel: StreamCancelHandle,
    tx: mpsc::UnboundedSender<StreamEvent>,
) -> tokio::task::AbortHandle {
    let prepared = build_rewrite_messages(
        &chat,
        target_idx,
        &original_response,
        &custom_instruction,
        preset,
    );
    stream_prepared_completion(
        rt,
        host,
        port,
        chat,
        target_msg_id,
        false,
        true,
        Some(prepared),
        stream_id,
        cancel,
        tx,
    )
}

#[allow(clippy::too_many_arguments)]
fn stream_prepared_completion(
    rt: &tokio::runtime::Runtime,
    host: String,
    port: u16,
    chat: ChatSession,
    target_msg_id: u64,
    continue_last: bool,
    force_fresh_cache: bool,
    explicit_messages: Option<Result<Vec<(Role, String, Vec<ChatAttachment>)>, String>>,
    stream_id: u64,
    cancel: StreamCancelHandle,
    tx: mpsc::UnboundedSender<StreamEvent>,
) -> tokio::task::AbortHandle {
    let join = rt.spawn(async move {
        if cancel.is_cancelled() {
            return;
        }
        let req_started = std::time::Instant::now();
        let trimmed_res = match explicit_messages {
            Some(res) => res,
            None => {
                let eff_sys = effective_system_prompt(&chat);
                trim_messages_for_policy(
                    &chat.messages,
                    &eff_sys,
                    chat.load_params.n_ctx,
                    chat.inference_params.n_predict,
                    chat.overflow_policy,
                )
            }
        };
        let trimmed = match trimmed_res {
            Ok(t) => t,
            Err(err) => {
                if !cancel.is_cancelled() {
                    let _ = tx.send(StreamEvent::Error {
                        stream_id,
                        chat_id: chat.id,
                        msg_id: target_msg_id,
                        message: err,
                    });
                }
                return;
            }
        };

        let has_images = trimmed.iter().any(|(_, _, att)| !att.is_empty());
        let use_raw_completion = !chat.load_params.jinja_auto && !has_images;
        let inf = &chat.inference_params;
        let disable_prefix_cache =
            force_fresh_cache && chat.load_params.kv_cache_mode == KvCacheMode::HorizonKv;
        let client = reqwest::Client::new();

        let connect_host = client_connect_host(&host);
        let (url, body) = if use_raw_completion {
            let prompt = format_raw_prompt(&chat, &trimmed, continue_last);
            let mut b = json!({
                "prompt": prompt,
                "stream": true,
                "temperature": effective_temperature(inf),
                "top_k": inf.top_k,
                "n_predict": inf.n_predict,
                "presence_penalty": inf.presence_penalty,
                "frequency_penalty": inf.frequency_penalty,
                "top_p": if inf.top_p_enabled { inf.top_p } else { 1.0 },
                "min_p": if inf.min_p_enabled { inf.min_p } else { 0.0 },
                "repeat_penalty": if inf.repeat_penalty_enabled { inf.repeat_penalty } else { 1.0 },
                "repeat_last_n": inf.repeat_last_n,
            });
            if let Some(obj) = b.as_object_mut() {
                if disable_prefix_cache {
                    obj.insert("cache_prompt".to_string(), json!(false));
                }
                if inf.dry_multiplier > 0.0 {
                    obj.insert("dry_multiplier".to_string(), json!(inf.dry_multiplier));
                }
                if inf.seed >= 0 {
                    obj.insert("seed".to_string(), json!(inf.seed));
                }
                if !inf.antiprompt.is_empty() {
                    obj.insert("stop".to_string(), json!(inf.antiprompt));
                }
                match inf.structured_output_mode {
                    StructuredOutputMode::None => {}
                    StructuredOutputMode::Gbnf => {
                        let g = inf.structured_output_spec.trim();
                        if !g.is_empty() {
                            obj.insert("grammar".to_string(), json!(g));
                        }
                    }
                    StructuredOutputMode::JsonSchema => {
                        if let Ok(schema) =
                            serde_json::from_str::<Value>(inf.structured_output_spec.trim())
                        {
                            obj.insert("json_schema".to_string(), schema);
                        }
                    }
                }
                let eff_b = effective_reasoning_budget(inf);
                obj.insert("reasoning_budget".to_string(), json!(eff_b));
                obj.insert("reasoning_budget_tokens".to_string(), json!(eff_b));
                obj.insert("thinking_budget_tokens".to_string(), json!(eff_b));
            }
            (format!("http://{connect_host}:{port}/completion"), b)
        } else {
            let mut b = build_chat_api_payload(&chat, &trimmed, continue_last);
            if disable_prefix_cache
                && let Some(obj) = b.as_object_mut()
            {
                obj.insert("cache_prompt".to_string(), json!(false));
            }
            (format!("http://{connect_host}:{port}/v1/chat/completions"), b)
        };

        if cancel.is_cancelled() {
            return;
        }
        let resp_res = tokio::select! {
            biased;
            _ = cancel.notified() => return,
            res = client.post(&url).json(&body).send() => res,
        };
        let resp = match resp_res {
            Ok(r) => r,
            Err(e) => {
                if !cancel.is_cancelled() {
                    let _ = tx.send(StreamEvent::Error {
                        stream_id,
                        chat_id: chat.id,
                        msg_id: target_msg_id,
                        message: format!("Request failed: {e}"),
                    });
                }
                return;
            }
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            if !cancel.is_cancelled() {
                let _ = tx.send(StreamEvent::Error {
                    stream_id,
                    chat_id: chat.id,
                    msg_id: target_msg_id,
                    message: format!("llama-server returned {status}: {text}"),
                });
            }
            return;
        }

        let eff_budget_for_guard = effective_reasoning_budget(inf);
        let max_think_guard_toks: usize = if eff_budget_for_guard <= 0 {
            72
        } else {
            (eff_budget_for_guard as usize).saturating_add(32)
        };
        let mut stream = resp;
        let mut raw_line_buf: Vec<u8> = Vec::with_capacity(1024);
        let mut last_tps: Option<f32> = None;
        let mut ttft_secs: Option<f32> = None;
        let mut stop_reason: Option<String> = None;
        let mut emitted_tokens: usize = 0;
        let mut accum_content = String::new();
        let mut accum_reasoning = String::new();
        let mut broke_for_runaway_think = false;
        let mut stream_err: Option<String> = None;

        'primary_stream: loop {
            if cancel.is_cancelled() {
                return;
            }
            let next_chunk = tokio::select! {
                biased;
                _ = cancel.notified() => return,
                res = stream.chunk() => res,
            };
            let chunk = match next_chunk {
                Ok(Some(c)) => c,
                Ok(None) => break,
                Err(e) => {
                    stream_err = Some(format!("Stream disconnected: {e}"));
                    break;
                }
            };
            if cancel.is_cancelled() {
                return;
            }
            raw_line_buf.extend_from_slice(&chunk);
            while let Some(pos) = raw_line_buf.iter().position(|&b| b == b'\n') {
                if cancel.is_cancelled() {
                    return;
                }
                let line_bytes: Vec<u8> = raw_line_buf.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&line_bytes).trim().to_string();
                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data == "[DONE]" {
                    break 'primary_stream;
                }
                if let Ok(val) = serde_json::from_str::<Value>(data) {
                    if let Some(tps) = val
                        .get("timings")
                        .and_then(|t| t.get("predicted_per_second"))
                        .and_then(|v| v.as_f64())
                    {
                        last_tps = Some(tps as f32);
                    }
                    if use_raw_completion {
                        let content = val
                            .get("content")
                            .and_then(|c| c.as_str())
                            .unwrap_or("")
                            .to_string();
                        if !content.is_empty() {
                            if ttft_secs.is_none() {
                                ttft_secs = Some(req_started.elapsed().as_secs_f32());
                            }
                            emitted_tokens += 1;
                            accum_content.push_str(&content);
                            if !cancel.is_cancelled() {
                                let _ = tx.send(StreamEvent::Delta {
                                    stream_id,
                                    chat_id: chat.id.clone(),
                                    msg_id: target_msg_id,
                                    content,
                                    reasoning: String::new(),
                                });
                            }
                        }
                        if val.get("stop").and_then(|s| s.as_bool()) == Some(true) {
                            let reason = if val.get("stopped_word").and_then(|b| b.as_bool()) == Some(true) {
                                "stopStringFound"
                            } else if val.get("stopped_eos").and_then(|b| b.as_bool()) == Some(true) {
                                "eosFound"
                            } else if val.get("stopped_limit").and_then(|b| b.as_bool()) == Some(true) {
                                "maxTokens"
                            } else {
                                "stopped"
                            };
                            stop_reason = Some(reason.to_string());
                            break 'primary_stream;
                        }
                    } else if let Some(choice) = val.get("choices").and_then(|c| c.get(0)) {
                        if let Some(fr) = choice.get("finish_reason").and_then(|s| s.as_str()) {
                            stop_reason = Some(match fr {
                                "stop" => "eosFound".to_string(),
                                "length" => "maxTokens".to_string(),
                                other => other.to_string(),
                            });
                        }
                        let delta = choice.get("delta").unwrap_or(&Value::Null);
                        let content = delta
                            .get("content")
                            .and_then(|c| c.as_str())
                            .unwrap_or("")
                            .to_string();
                        let reasoning = delta
                            .get("reasoning_content")
                            .and_then(|c| c.as_str())
                            .unwrap_or("")
                            .to_string();
                        if !content.is_empty() || !reasoning.is_empty() {
                            if ttft_secs.is_none() {
                                ttft_secs = Some(req_started.elapsed().as_secs_f32());
                            }
                            emitted_tokens += 1;
                            accum_content.push_str(&content);
                            accum_reasoning.push_str(&reasoning);
                            if !cancel.is_cancelled() {
                                let _ = tx.send(StreamEvent::Delta {
                                    stream_id,
                                    chat_id: chat.id.clone(),
                                    msg_id: target_msg_id,
                                    content,
                                    reasoning,
                                });
                            }
                            // Circuit breaker: if a stubborn reasoning model ignores budget (e.g. un-tagged
                            // "Thinking Process:") and emits zero answer tokens past the cap, cut thinking
                            // early and jump straight into forced answer completion below.
                            if emitted_tokens > max_think_guard_toks {
                                let exp_r = if accum_reasoning.trim().is_empty() {
                                    None
                                } else {
                                    Some(accum_reasoning.as_str())
                                };
                                let (_, visible_ans) = extract_think_blocks(&accum_content, exp_r);
                                if visible_ans.trim().is_empty() {
                                    broke_for_runaway_think = true;
                                    break 'primary_stream;
                                }
                            }
                        }
                    }
                }
            }
        }
        drop(stream);

        if let Some(err_msg) = stream_err {
            if !cancel.is_cancelled() {
                let _ = tx.send(StreamEvent::Error {
                    stream_id,
                    chat_id: chat.id,
                    msg_id: target_msg_id,
                    message: err_msg,
                });
            }
            return;
        }

        // Auto-recovery if thinking exhausted the budget / max_tokens and produced zero visible answer!
        if !cancel.is_cancelled() && !use_raw_completion {
            let exp_r = if accum_reasoning.trim().is_empty() {
                None
            } else {
                Some(accum_reasoning.as_str())
            };
            let (had_thoughts, visible_ans) = extract_think_blocks(&accum_content, exp_r);
            if visible_ans.trim().is_empty()
                && (broke_for_runaway_think || had_thoughts.is_some())
            {
                if !accum_content.trim().is_empty() && !accum_content.contains("</think>") {
                    let _ = tx.send(StreamEvent::Delta {
                        stream_id,
                        chat_id: chat.id.clone(),
                        msg_id: target_msg_id,
                        content: "\n</think>\n\n".to_string(),
                        reasoning: String::new(),
                    });
                }
                let mut follow_body = build_chat_api_payload(&chat, &trimmed, false);
                if let Some(obj) = follow_body.as_object_mut() {
                    let thought_clip: String = had_thoughts
                        .unwrap_or_default()
                        .chars()
                        .take(600)
                        .collect();
                    let think_prefix = format!("<think>\n{thought_clip}\n</think>\n\n");
                    if let Some(msgs) = obj.get_mut("messages").and_then(|m| m.as_array_mut()) {
                        let last_is_assistant = msgs
                            .last()
                            .and_then(|m| m.get("role"))
                            .and_then(|r| r.as_str())
                            == Some("assistant");
                        if last_is_assistant {
                            if let Some(last_obj) = msgs.last_mut().and_then(|m| m.as_object_mut()) {
                                let prev = last_obj
                                    .get("content")
                                    .and_then(|c| c.as_str())
                                    .unwrap_or("")
                                    .to_string();
                                last_obj.insert(
                                    "content".to_string(),
                                    json!(format!("{prev}\n{think_prefix}")),
                                );
                            }
                        } else {
                            msgs.push(json!({
                                "role": "assistant",
                                "content": think_prefix
                            }));
                        }
                    }
                    if chat.load_params.kv_cache_mode == KvCacheMode::HorizonKv {
                        obj.insert("cache_prompt".to_string(), json!(false));
                    }
                    obj.insert("continue_final_message".to_string(), json!(true));
                    obj.insert("add_generation_prompt".to_string(), json!(false));
                    obj.insert("enable_thinking".to_string(), json!(false));
                    obj.insert(
                        "chat_template_kwargs".to_string(),
                        json!({ "enable_thinking": false }),
                    );
                    obj.insert("reasoning_budget".to_string(), json!(0));
                    obj.insert("reasoning_budget_tokens".to_string(), json!(0));
                    obj.insert("thinking_budget_tokens".to_string(), json!(0));
                    let ans_max = if inf.n_predict > 0 {
                        inf.n_predict.max(256)
                    } else {
                        512
                    };
                    obj.insert("max_tokens".to_string(), json!(ans_max));
                }
                let follow_res = tokio::select! {
                    biased;
                    _ = cancel.notified() => return,
                    res = client.post(&url).json(&follow_body).send() => res,
                };
                if let Ok(mut f_resp) = follow_res
                    && f_resp.status().is_success()
                {
                    let mut f_raw: Vec<u8> = Vec::with_capacity(512);
                    'follow_stream: loop {
                        if cancel.is_cancelled() {
                            return;
                        }
                        let next_c = tokio::select! {
                            biased;
                            _ = cancel.notified() => return,
                            res = f_resp.chunk() => res,
                        };
                        let Ok(Some(c_bytes)) = next_c else {
                            break;
                        };
                        f_raw.extend_from_slice(&c_bytes);
                        while let Some(pos) = f_raw.iter().position(|&b| b == b'\n') {
                            let lb: Vec<u8> = f_raw.drain(..=pos).collect();
                            let line = String::from_utf8_lossy(&lb).trim().to_string();
                            let Some(data) = line.strip_prefix("data:") else {
                                continue;
                            };
                            let data = data.trim();
                            if data == "[DONE]" {
                                break 'follow_stream;
                            }
                            if let Ok(val) = serde_json::from_str::<Value>(data)
                                && let Some(choice) = val.get("choices").and_then(|c| c.get(0))
                            {
                                if let Some(fr) = choice.get("finish_reason").and_then(|s| s.as_str()) {
                                    stop_reason = Some(match fr {
                                        "stop" => "eosFound".to_string(),
                                        "length" => "maxTokens".to_string(),
                                        other => other.to_string(),
                                    });
                                }
                                if let Some(dc) = choice
                                    .get("delta")
                                    .and_then(|d| d.get("content"))
                                    .and_then(|s| s.as_str())
                                    && !dc.is_empty()
                                {
                                    emitted_tokens += 1;
                                    if !cancel.is_cancelled() {
                                        let _ = tx.send(StreamEvent::Delta {
                                            stream_id,
                                            chat_id: chat.id.clone(),
                                            msg_id: target_msg_id,
                                            content: dc.to_string(),
                                            reasoning: String::new(),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let gen_secs = req_started.elapsed().as_secs_f32();
        if last_tps.is_none() && emitted_tokens > 0 && gen_secs > 0.05 {
            last_tps = Some(emitted_tokens as f32 / gen_secs);
        }
        if !cancel.is_cancelled() {
            let _ = tx.send(StreamEvent::Done {
                stream_id,
                chat_id: chat.id,
                msg_id: target_msg_id,
                tokens_per_sec: last_tps,
                ttft_secs,
                gen_secs,
                stop_reason,
            });
        }
    });

    join.abort_handle()
}

/// Splits `<think>...</think>`, orphan closing `</think>` (when `<think>` was pre-opened in the
/// GGUF Jinja template), and un-tagged `"Thinking Process:"` preambles cleanly into `(thoughts, answer)`.
pub fn extract_think_blocks(raw: &str, explicit_reasoning: Option<&str>) -> (Option<String>, String) {
    let mut thoughts = explicit_reasoning.unwrap_or("").to_string();
    let mut answer = String::new();
    let mut rest = raw;

    // Handle orphan closing `</think>` before any opening `<think>` (common in Qwen3/DeepSeek Jinja templates).
    if let Some(orphan_end) = rest.find("</think>")
        && rest.find("<think>").is_none_or(|s| orphan_end < s)
    {
        let pre = rest[..orphan_end].trim();
        if !pre.is_empty() {
            if !thoughts.is_empty() {
                thoughts.push('\n');
            }
            thoughts.push_str(pre);
        }
        rest = &rest[orphan_end + 8..];
    }

    while let Some(start) = rest.find("<think>") {
        answer.push_str(&rest[..start]);
        let after_start = &rest[start + 7..];
        if let Some(end) = after_start.find("</think>") {
            if !thoughts.is_empty() {
                thoughts.push('\n');
            }
            thoughts.push_str(after_start[..end].trim());
            rest = &after_start[end + 8..];
        } else {
            if !thoughts.is_empty() {
                thoughts.push('\n');
            }
            thoughts.push_str(after_start.trim());
            rest = "";
            break;
        }
    }
    answer.push_str(rest);

    // Handle un-tagged Claude-distill preambles ("Thinking Process:", "Thought Process:", "Reasoning Process:").
    let trimmed_ans = answer.trim_start();
    let low_ans = trimmed_ans.to_ascii_lowercase();
    if low_ans.starts_with("thinking process:")
        || low_ans.starts_with("thought process:")
        || low_ans.starts_with("reasoning process:")
    {
        let markers = [
            "\n\nfinal answer:",
            "\nfinal answer:",
            "\n\nfinal response:",
            "\nfinal response:",
            "\n\nresponse:",
            "\nresponse:",
            "\n\nanswer:",
            "\nanswer:",
            "\n---\n",
        ];
        let mut split_at: Option<(usize, usize)> = None;
        for m in markers {
            if let Some(pos) = low_ans.find(m) {
                split_at = Some((pos, m.len()));
                break;
            }
        }
        if let Some((pos, mlen)) = split_at {
            let t_part = trimmed_ans[..pos].trim();
            if !t_part.is_empty() {
                if !thoughts.is_empty() {
                    thoughts.push('\n');
                }
                thoughts.push_str(t_part);
            }
            answer = trimmed_ans[pos + mlen..].to_string();
        } else if let Some(qpos) = low_ans.find("\n\nquery:").or_else(|| low_ans.find("\nquery:")) {
            let t_part = trimmed_ans[..qpos].trim();
            if !t_part.is_empty() {
                if !thoughts.is_empty() {
                    thoughts.push('\n');
                }
                thoughts.push_str(t_part);
            }
            answer = trimmed_ans[qpos..].to_string();
        } else {
            if !thoughts.is_empty() {
                thoughts.push('\n');
            }
            thoughts.push_str(trimmed_ans.trim());
            answer.clear();
        }
    }

    let think_opt = if thoughts.trim().is_empty() {
        None
    } else {
        Some(thoughts.trim().to_string())
    };
    (think_opt, answer.trim_start().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_deepseek_think_blocks() {
        let raw = "<think>step 1\nstep 2</think>\nFinal answer here.";
        let (thoughts, answer) = extract_think_blocks(raw, None);
        assert_eq!(thoughts.as_deref(), Some("step 1\nstep 2"));
        assert_eq!(answer, "Final answer here.");

        // Orphan closing `</think>` when `<think>` was in prompt prefix
        let orphan = "1. Analyze request\n2. Formulate reply</think>\nHello from after think.";
        let (t_orph, a_orph) = extract_think_blocks(orphan, None);
        assert_eq!(t_orph.as_deref(), Some("1. Analyze request\n2. Formulate reply"));
        assert_eq!(a_orph, "Hello from after think.");

        // Un-tagged Claude-distill "Thinking Process:" preamble
        let untagged = "Thinking Process:\n1. Check persona.\n\nFinal Answer: Here is the crisp reply.";
        let (t_un, a_un) = extract_think_blocks(untagged, None);
        assert_eq!(t_un.as_deref(), Some("Thinking Process:\n1. Check persona."));
        assert_eq!(a_un, "Here is the crisp reply.");
    }

    #[test]
    fn builds_speed_and_vl_flags() {
        let model = LocalModelInfo {
            id: "m".into(),
            display_name: "gemma3".into(),
            repo_tag: "gemma3".into(),
            file_name: "gemma3.gguf".into(),
            path: "C:\\models\\gemma3.gguf".into(),
            shard_paths: vec![],
            size_bytes: 1000,
            modified_secs: 0,
            arch: "Gemma".into(),
            quant: "Q4_K_M".into(),
            is_embedding: false,
            is_vision: true,
            is_mmproj: false,
            mmproj_candidates: vec![],
            fit_status: FitStatus::FullGpuOffload,
            gguf: GgufSummary::default(),
            default_preset: "Auto (GGUF Jinja)".into(),
        };
        let mut load = LoadParams::default();
        load.flash_attn = FlashAttnMode::On;
        load.cache_type_k = KvCacheType::Q8_0;
        load.cache_type_v = KvCacheType::Q4_0;
        load.n_cpu_moe = 12;
        load.cache_reuse = 256;
        let inf = InferenceParams::default();
        let args = build_server_args(&model, &load, &inf, "127.0.0.1", 1234, true);

        assert!(args.windows(2).any(|w| w == ["-np", "1"]));
        assert!(args.windows(2).any(|w| w == ["-fit", "off"]));
        assert!(args.windows(2).any(|w| w == ["--flash-attn", "on"]));
        assert!(args.windows(2).any(|w| w == ["--cache-type-k", "q8_0"]));
        assert!(args.windows(2).any(|w| w == ["--cache-type-v", "q4_0"]));
        assert!(args.windows(2).any(|w| w == ["--n-cpu-moe", "12"]));
        assert!(args.windows(2).any(|w| w == ["--cache-reuse", "256"]));
        assert!(args.iter().any(|a| a == "--no-warmup"));
        assert!(args.iter().any(|a| a == "--jinja"));
        assert!(args.windows(2).any(|w| w == ["--cors", "*"]));

        load.jinja_auto = false;
        let args_no_jinja = build_server_args(&model, &load, &inf, "127.0.0.1", 1234, false);
        assert!(args_no_jinja.iter().any(|a| a == "--no-jinja"));
    }

    #[test]
    fn rewrite_context_excludes_subsequent_messages() {
        let mk_msg = |id: u64, role: Role, text: &str| ChatMessage {
            id,
            role,
            versions: vec![MessageVersion {
                content: text.to_string(),
                reasoning: None,
                attachments: Vec::new(),
                tokens_per_sec: None,
                ttft_secs: None,
                gen_secs: None,
                stop_reason: None,
                created_at: 0,
            }],
            selected_version: 0,
        };

        let mut chat = ChatSession::default();
        chat.system_prompt = "ACTIVE_SYSTEM_PROMPT".into();
        chat.messages = vec![
            mk_msg(1, Role::User, "EARLIER_USER_TURN"),
            mk_msg(2, Role::Assistant, "TARGET_ORIGINAL_ANSWER"),
            mk_msg(3, Role::User, "SUBSEQUENT_SECRET_USER_TURN"),
            mk_msg(4, Role::Assistant, "SUBSEQUENT_SECRET_AI_TURN"),
        ];

        let prepared = build_rewrite_messages(
            &chat,
            1,
            "TARGET_ORIGINAL_ANSWER",
            "Make it shorter.",
            Some(CustomRewritePreset {
                id: "concise".into(),
                label: "Concise".into(),
                instruction: "Style preset (Concise): Keep dialogue tight and direct.".into(),
            }),
        )
        .expect("rewrite messages");

        let payload = build_chat_api_payload(&chat, &prepared, false);
        let serialized = payload.to_string();

        assert!(serialized.contains("ACTIVE_SYSTEM_PROMPT"));
        assert!(serialized.contains("EARLIER_USER_TURN"));
        assert!(serialized.contains("TARGET_ORIGINAL_ANSWER"));
        assert!(serialized.contains("Make it shorter."));
        assert!(serialized.contains("Concise"));
        assert!(!serialized.contains("SUBSEQUENT_SECRET_USER_TURN"));
        assert!(!serialized.contains("SUBSEQUENT_SECRET_AI_TURN"));
    }

    #[test]
    fn continuation_context_injects_single_system_block_for_chatml_gemma_and_jinja() {
        let mut chat = ChatSession::default();
        chat.id = "cont_chat".into();
        chat.system_prompt = "Maintain third-person past tense.".into();
        chat.continuation_of = Some("orig_chat".into());
        chat.continuation_context = "### Story Overview\nElena recovered the compass.\n\n### CURRENT SCENE — CONTINUATION POINT\nWaiting beside the dock.".into();

        // Only 1 new user turn in the new continuation chat (no historical turns copied)
        let new_turn = vec![(Role::User, "I step onto the gangplank.".to_string(), Vec::new())];

        // 1. Jinja / OpenAI chat completions payload (must contain exactly ONE system message at index 0 — Gemma & ChatML safe)
        let api_payload = build_chat_api_payload(&chat, &new_turn, false);
        let msgs = api_payload["messages"].as_array().expect("messages array");
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["role"], "user");
        let sys_content = msgs[0]["content"].as_str().unwrap();
        assert!(sys_content.contains("Maintain third-person past tense."));
        assert!(sys_content.contains("Elena recovered the compass."));
        assert!(sys_content.contains("Waiting beside the dock."));

        // 2. Raw /completion ChatML prompt must embed effective system prompt inside a single header block
        let raw = format_raw_prompt(&chat, &new_turn, false);
        assert_eq!(raw.matches("<|im_start|>system").count(), 1);
        assert!(raw.contains("Maintain third-person past tense."));
        assert!(raw.contains("Waiting beside the dock."));
        assert!(raw.contains("I step onto the gangplank."));
    }

    #[test]
    fn low_vram_guard_enforces_q8_kv_and_single_slot() {
        let model = LocalModelInfo {
            id: "qwen".into(),
            display_name: "qwen".into(),
            repo_tag: "qwen".into(),
            file_name: "qwen.gguf".into(),
            path: "C:\\models\\qwen.gguf".into(),
            shard_paths: vec![],
            size_bytes: 1000,
            modified_secs: 0,
            arch: "Qwen2".into(),
            quant: "Q4_K_M".into(),
            is_embedding: false,
            is_vision: false,
            is_mmproj: false,
            mmproj_candidates: vec![],
            fit_status: FitStatus::PartialGpuOffload,
            gguf: GgufSummary::default(),
            default_preset: "Auto (GGUF Jinja)".into(),
        };
        let mut load = LoadParams::default();
        load.cache_type_k = KvCacheType::F16;
        load.cache_type_v = KvCacheType::F32;
        enforce_low_vram_load_params(&mut load, 4096.0);
        let args = build_server_args(&model, &load, &InferenceParams::default(), "127.0.0.1", 1234, false);
        assert!(args.windows(2).any(|w| w == ["--port", "1234"]));
        assert!(args.windows(2).any(|w| w == ["-np", "1"]));
        assert!(args.windows(2).any(|w| w == ["--cache-type-k", "q8_0"]));
        assert!(args.windows(2).any(|w| w == ["--cache-type-v", "q8_0"]));
    }

    #[test]
    fn api_payload_merges_consecutive_roles_for_strict_jinja_alternation() {
        let chat = ChatSession::default();
        let turns = vec![
            (Role::Assistant, "Opening narration.".to_string(), Vec::new()),
            (Role::User, "First user line.".to_string(), Vec::new()),
            (Role::User, "Second user line.".to_string(), Vec::new()),
            (Role::Assistant, "Reply A.".to_string(), Vec::new()),
            (Role::Assistant, "Reply B.".to_string(), Vec::new()),
        ];
        let payload = build_chat_api_payload(&chat, &turns, false);
        let msgs = payload["messages"].as_array().expect("messages array");
        // system + user("Continue.") + assistant("Opening narration.") + user(merged) + assistant(merged)
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["role"], "user");
        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(msgs[3]["role"], "user");
        assert_eq!(msgs[3]["content"], "First user line.\n\nSecond user line.");
        assert_eq!(msgs[4]["role"], "assistant");
        assert_eq!(msgs[4]["content"], "Reply A.\n\nReply B.");
    }

    #[test]
    fn stream_cancel_handle_wakes_waiter_immediately() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let cancel = StreamCancelHandle::new();
        assert!(!cancel.is_cancelled());
        let cancel_bg = cancel.clone();
        let res = rt.block_on(async move {
            let fut = tokio::spawn(async move {
                cancel_bg.notified().await;
                cancel_bg.is_cancelled()
            });
            tokio::task::yield_now().await;
            cancel.cancel();
            tokio::time::timeout(std::time::Duration::from_millis(200), fut)
                .await
                .unwrap()
                .unwrap()
        });
        assert!(res);
    }

    #[test]
    fn effective_reasoning_budget_caps_thinking_to_half_of_generation() {
        let mut inf = InferenceParams::default();
        inf.n_predict = 1024;
        inf.thinking_enabled = true;
        inf.reasoning_budget = 256;
        assert_eq!(effective_reasoning_budget(&inf), 256);

        // High budget or legacy -1 (unlimited) never exceeds 50% of n_predict
        inf.reasoning_budget = 2048;
        assert_eq!(effective_reasoning_budget(&inf), 512);
        inf.reasoning_budget = -1;
        assert_eq!(effective_reasoning_budget(&inf), 512);

        // Disabled thinking always sends 0
        inf.thinking_enabled = false;
        inf.reasoning_budget = 512;
        assert_eq!(effective_reasoning_budget(&inf), 0);
    }

    #[test]
    fn build_server_args_includes_lora_when_file_exists() {
        let tmp = std::env::temp_dir().join(format!("orchord_lora_arg_{}.gguf", std::process::id()));
        std::fs::write(&tmp, b"GGUF").unwrap();
        let model = LocalModelInfo {
            id: "m".into(),
            display_name: "qwen".into(),
            repo_tag: "qwen".into(),
            file_name: "qwen.gguf".into(),
            path: "C:\\models\\qwen.gguf".into(),
            shard_paths: vec![],
            size_bytes: 1000,
            modified_secs: 0,
            arch: "Qwen".into(),
            quant: "Q4_K_M".into(),
            is_embedding: false,
            is_vision: false,
            is_mmproj: false,
            mmproj_candidates: vec![],
            fit_status: FitStatus::FullGpuOffload,
            gguf: GgufSummary::default(),
            default_preset: "Auto (GGUF Jinja)".into(),
        };
        let mut load = LoadParams::default();
        load.active_lora_path = tmp.to_string_lossy().to_string();
        load.active_lora_scale = 0.75;
        let args = build_server_args(&model, &load, &InferenceParams::default(), "127.0.0.1", 8080, false);
        let expected = format!("{}:0.750", load.active_lora_path);
        assert!(args.windows(2).any(|w| w[0] == "--lora-scaled" && w[1] == expected));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn kv_cache_modes_are_strictly_mutually_exclusive() {
        let model = LocalModelInfo {
            id: "m".into(),
            display_name: "qwen".into(),
            repo_tag: "qwen".into(),
            file_name: "qwen.gguf".into(),
            path: "C:\\models\\qwen.gguf".into(),
            shard_paths: vec![],
            size_bytes: 1000,
            modified_secs: 0,
            arch: "Qwen".into(),
            quant: "IQ4_NL".into(),
            is_embedding: false,
            is_vision: false,
            is_mmproj: false,
            mmproj_candidates: vec![],
            fit_status: FitStatus::FullGpuOffload,
            gguf: GgufSummary::default(),
            default_preset: "Auto (GGUF Jinja)".into(),
        };

        // 1. Standard KV mode: zero --hkv flags, classic shift/reuse enabled
        let mut std_load = LoadParams::default();
        std_load.kv_cache_mode = KvCacheMode::Standard;
        let std_args = build_server_args(&model, &std_load, &InferenceParams::default(), "127.0.0.1", 1234, false);
        assert!(!std_args.iter().any(|a| a.starts_with("--hkv")));
        assert!(std_args.iter().any(|a| a == "--context-shift"));

        // 2. HorizonKV mode: --hkv flags present, standard --context-shift / --cache-reuse omitted, FA forced on
        let mut hkv_load = LoadParams::default();
        hkv_load.kv_cache_mode = KvCacheMode::HorizonKv;
        hkv_load.flash_attn = FlashAttnMode::Off;
        hkv_load.cache_type_k = KvCacheType::F16;
        let hkv_args = build_server_args(&model, &hkv_load, &InferenceParams::default(), "127.0.0.1", 1234, false);
        assert!(hkv_args.iter().any(|a| a == "--hkv"));
        assert!(hkv_args.windows(2).any(|w| w[0] == "--flash-attn" && w[1] == "on"));
        assert!(hkv_args.windows(2).any(|w| w[0] == "--cache-type-k" && w[1] == "q8_0"));
        assert!(!hkv_args.iter().any(|a| a == "--context-shift" || a == "--cache-reuse"));
    }

    #[test]
    fn seven_stage_response_depth_guides_via_prompt_without_truncating_max_tokens() {
        assert_eq!(ResponseDepthLevel::ALL.len(), 7);
        for (i, &lvl) in ResponseDepthLevel::ALL.iter().enumerate() {
            assert_eq!(lvl.index() as usize, i);
            assert_eq!(ResponseDepthLevel::from_index(i as u8), lvl);
        }

        let mut chat = ChatSession::default();
        chat.inference_params.n_predict = 1024;
        chat.inference_params.temp = 0.8;

        // Minimal asks the model to be brief via system directive while keeping max_tokens intact
        chat.inference_params.response_depth = ResponseDepthLevel::Minimal;
        let sys_min = effective_system_prompt(&chat);
        assert!(sys_min.contains("[RESPONSE STYLE]"));
        assert!(sys_min.contains("minimal"));
        let payload_min = build_chat_api_payload(&chat, &[(Role::User, "hi".into(), vec![])], false);
        assert_eq!(payload_min["max_tokens"], 1024);
        let t_min = payload_min["temperature"].as_f64().unwrap();

        // Balanced adds zero extra style block and keeps exact temperature
        chat.inference_params.response_depth = ResponseDepthLevel::Balanced;
        assert!(!effective_system_prompt(&chat).contains("[RESPONSE STYLE]"));
        let payload_bal = build_chat_api_payload(&chat, &[(Role::User, "hi".into(), vec![])], false);
        let t_bal = payload_bal["temperature"].as_f64().unwrap();

        // Maximum boosts variety (temperature) and injects deep-dive prompt directive
        chat.inference_params.response_depth = ResponseDepthLevel::Maximum;
        assert!(effective_system_prompt(&chat).contains("high-variety deep-dive"));
        let payload_max = build_chat_api_payload(&chat, &[(Role::User, "hi".into(), vec![])], false);
        let t_max = payload_max["temperature"].as_f64().unwrap();

        assert!(t_min < t_bal && t_bal < t_max);

        // Greedy temp=0.0 stays strictly 0.0 at every level
        chat.inference_params.temp = 0.0;
        assert_eq!(effective_temperature(&chat.inference_params), 0.0);
    }

    #[test]
    fn effective_hkv_sink_pins_long_character_role_cards() {
        let lp = LoadParams::default();
        assert_eq!(effective_hkv_sink(&lp, "Short prompt"), 128);
        let long_role = "You are Captain Helena Vance, Chief Archivist of Sector 7. ".repeat(30);
        let sink = effective_hkv_sink(&lp, &long_role);
        assert!(
            sink >= (estimate_tokens(&long_role) as u32) + 64,
            "sink {sink} must pin full role card"
        );
        assert!(sink <= 1024);
    }
}
