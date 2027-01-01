//! Orchord Mobile Remote Server & PC Hibernate Mode (`src/remote.rs`).
//!
//! Pure-Rust, zero-new-crate bounded HTTP/1.1 + SSE server serving the embedded React 19 +
//! Tailwind CSS v4 Material 3 Expressive single-file bundle (`mobile-web/dist/index.html`).
//!
//! - Works completely independently of `eframe::App::ui` via `Arc<Mutex<RemoteCore>>` + Tokio
//!   handle, so mobile chats continue streaming cleanly even if the PC window is minimized or
//!   the monitor sleeps.
//! - 100% Cross-Play with PC (`chats`, `story_folders`, `summaries`, `local_models`,
//!   `model_thinking_enabled`) — zero Her routes or data exposed.
//! - Mandatory session token / 6-digit PIN auth with constant-time compare + 5-fail/60s lockout.
//! - Optional `ngrok` internet tunnel manager with `CREATE_NO_WINDOW` and guaranteed cleanup.

use crate::server::{
    effective_hkv_sink, effective_system_prompt, enforce_low_vram_load_params, launch_server,
    stream_chat_completion, stream_chat_completion_fresh, ServerHandle, ServerStatus,
    StreamCancelHandle, StreamEvent,
};
use crate::storage::{delete_chat_file, save_chat, save_preferences, save_summary_record};
use crate::types::{
    AppPreferences, ChatMessage, ChatSession, ConversationSummaryRecord, LocalModelInfo,
    MessageVersion, Role, StoryFolder, SummaryMode,
};
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const MOBILE_INDEX_HTML: &str = include_str!("../mobile-web/dist/index.html");
const FONT_DM_SANS_REG: &[u8] = include_bytes!("../assets/fonts/DMSans-Regular.ttf");
const FONT_DM_SANS_ITALIC: &[u8] = include_bytes!("../assets/fonts/DMSans-Italic.ttf");
const FONT_SOURCE_SERIF_REG: &[u8] = include_bytes!("../assets/fonts/SourceSerif4-Text.ttf");
const FONT_SOURCE_SERIF_ITALIC: &[u8] = include_bytes!("../assets/fonts/SourceSerif4-TextItalic.ttf");
const FONT_FRAUNCES: &[u8] = include_bytes!("../assets/fonts/Fraunces-Soft72.ttf");
const FONT_IBM_MONO: &[u8] = include_bytes!("../assets/fonts/IBMPlexMono-Regular.ttf");
const MAX_ACTIVE_CONNS: usize = 16;
const MAX_BODY_BYTES: usize = 2 * 1024 * 1024;
const MAX_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_HEADER_COUNT: usize = 64;
const MAX_PIN_FAILURES: u32 = 5;
const PIN_LOCKOUT_SECS: u64 = 60;

#[derive(Debug, Clone)]
pub struct RemoteConfig {
    pub port: u16,
    /// If true, binds `0.0.0.0` (LAN + ngrok). If false, binds `127.0.0.1` (ngrok-only, avoids firewall prompt).
    pub allow_lan: bool,
    pub enable_ngrok: bool,
}

impl Default for RemoteConfig {
    fn default() -> Self {
        Self {
            port: 8787,
            allow_lan: true,
            enable_ngrok: false,
        }
    }
}

pub struct RemoteCore {
    pub prefs: AppPreferences,
    pub chats: Vec<ChatSession>,
    pub story_folders: Vec<StoryFolder>,
    pub summaries: HashMap<String, ConversationSummaryRecord>,
    pub local_models: Vec<LocalModelInfo>,
    pub server: Arc<Mutex<ServerHandle>>,
    pub active_chat_gen_flag: Arc<AtomicBool>,
    pub active_cancel: Option<StreamCancelHandle>,
    pub active_abort: Option<tokio::task::AbortHandle>,
    pub active_stream_chat_id: Option<String>,
    pub next_stream_id: u64,
    pub telemetry_vram_total_mb: f32,
    pub logs: VecDeque<String>,
    pub dirty_for_pc: bool,
    pub connected_clients: u64,
}

impl RemoteCore {
    fn push_log(&mut self, msg: impl AsRef<str>) {
        let ts = chrono::Local::now().format("%H:%M:%S");
        if self.logs.len() >= 80 {
            self.logs.pop_front();
        }
        self.logs.push_back(format!("[{ts}] {}", msg.as_ref()));
    }

    fn active_chat_index(&self) -> usize {
        self.chats
            .iter()
            .position(|c| c.id == self.prefs.active_chat_id)
            .unwrap_or(0)
    }

    fn is_model_thinking_enabled(&self, path: &str, name: &str) -> bool {
        let key = path.trim().to_ascii_lowercase();
        if !key.is_empty()
            && let Some(&v) = self.prefs.model_thinking_enabled.get(&key)
        {
            return v;
        }
        crate::summarizer::model_likely_thinks(if name.trim().is_empty() { path } else { name })
    }

    fn cancel_stream(&mut self) {
        if let Some(c) = self.active_cancel.take() {
            c.cancel();
        }
        if let Some(h) = self.active_abort.take() {
            h.abort();
        }
        self.active_stream_chat_id = None;
        self.active_chat_gen_flag.store(false, Ordering::Release);
    }

    fn chat_detail_json(&self, chat: &ChatSession) -> Value {
        let sum_rec = chat
            .latest_summary_id
            .as_deref()
            .and_then(|id| self.summaries.get(id));
        let messages: Vec<Value> = chat
            .messages
            .iter()
            .map(|m| {
                let role_s = match m.role {
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::System => "system",
                };
                let versions: Vec<Value> = m
                    .versions
                    .iter()
                    .map(|v| {
                        json!({
                            "content": v.content,
                            "reasoning": v.reasoning,
                            "tokens_per_sec": v.tokens_per_sec,
                            "ttft_ms": v.ttft_secs.map(|s| (s * 1000.0).round() as u64),
                            "stop_reason": v.stop_reason,
                        })
                    })
                    .collect();
                json!({
                    "id": m.id,
                    "role": role_s,
                    "versions": versions,
                    "selected_version": m.selected_version.min(versions.len().saturating_sub(1)),
                })
            })
            .collect();

        json!({
            "id": chat.id,
            "title": chat.title,
            "system_prompt": chat.system_prompt,
            "last_model_path": chat.last_model_path,
            "n_ctx": chat.load_params.n_ctx,
            "temp": chat.inference_params.temp,
            "n_predict": chat.inference_params.n_predict,
            "reasoning_budget": chat.inference_params.reasoning_budget,
            "messages": messages,
            "summary_content": sum_rec.map(|s| s.content.clone()),
            "summary_tokens": sum_rec.map(|s| s.summary_token_count).unwrap_or(0),
        })
    }

    fn bootstrap_json(&self) -> Value {
        let (status, loaded_path, loaded_name, err) = {
            let s = self.server.lock();
            let st = match s.status {
                ServerStatus::Stopped => "stopped",
                ServerStatus::Starting => "starting",
                ServerStatus::Ready => "ready",
                ServerStatus::Error => "error",
            };
            (
                st,
                s.loaded_model_path.clone(),
                s.loaded_model_name.clone(),
                s.last_error.clone(),
            )
        };
        let think_key = if !loaded_path.is_empty() {
            loaded_path.clone()
        } else {
            self.chats
                .get(self.active_chat_index())
                .map(|c| c.last_model_path.clone())
                .unwrap_or_default()
        };
        let thinking_enabled = self.is_model_thinking_enabled(&think_key, &loaded_name);

        let models: Vec<Value> = self
            .local_models
            .iter()
            .filter(|m| !m.is_mmproj && !m.is_embedding)
            .map(|m| {
                json!({
                    "id": m.id,
                    "display_name": m.display_name,
                    "path": m.path,
                    "quant": m.quant,
                    "size_bytes": m.size_bytes,
                    "thinking_enabled": self.is_model_thinking_enabled(&m.path, &m.display_name),
                })
            })
            .collect();

        let folders: Vec<Value> = self
            .story_folders
            .iter()
            .map(|f| json!({ "id": f.id, "name": f.name }))
            .collect();

        let chats: Vec<Value> = self
            .chats
            .iter()
            .map(|c| {
                let sum = c
                    .latest_summary_id
                    .as_deref()
                    .and_then(|id| self.summaries.get(id));
                json!({
                    "id": c.id,
                    "title": c.title,
                    "story_folder_id": c.story_folder_id,
                    "message_count": c.messages.len(),
                    "last_model_path": c.last_model_path,
                    "has_summary": sum.is_some_and(|s| !s.content.trim().is_empty()),
                    "summary_tokens": sum.map(|s| s.summary_token_count).unwrap_or(0),
                    "created_at": c.created_at,
                })
            })
            .collect();

        json!({
            "version": env!("CARGO_PKG_VERSION"),
            "server": {
                "status": status,
                "loaded_model_path": loaded_path,
                "loaded_model_name": loaded_name,
                "thinking_enabled": thinking_enabled,
                "error_msg": err,
            },
            "models": models,
            "folders": folders,
            "chats": chats,
            "active_chat_id": self.prefs.active_chat_id,
            "is_generating": self.active_stream_chat_id.is_some(),
            "active_stream_chat_id": self.active_stream_chat_id,
        })
    }
}

struct AuthState {
    pin: String,
    token: String,
    /// Per-client-IP failure counters & lockouts (prevents global internet-scanner DoS).
    failures_by_client: HashMap<String, (u32, Option<Instant>)>,
}

pub struct RemoteSnapshotForPc {
    pub prefs: AppPreferences,
    pub chats: Vec<ChatSession>,
    pub story_folders: Vec<StoryFolder>,
    pub summaries: HashMap<String, ConversationSummaryRecord>,
}

pub struct RemoteHandle {
    running: Arc<AtomicBool>,
    pub config: RemoteConfig,
    pub pin: String,
    pub token: String,
    pub lan_url: String,
    pub public_url: Arc<Mutex<Option<String>>>,
    pub ngrok_error: Arc<Mutex<Option<String>>>,
    core: Option<Arc<Mutex<RemoteCore>>>,
    ngrok_child: Option<Child>,
    listener_thread: Option<std::thread::JoinHandle<()>>,
    active_conns: Arc<AtomicUsize>,
}

impl Default for RemoteHandle {
    fn default() -> Self {
        Self {
            running: Arc::new(AtomicBool::new(false)),
            config: RemoteConfig::default(),
            pin: String::new(),
            token: String::new(),
            lan_url: String::new(),
            public_url: Arc::new(Mutex::new(None)),
            ngrok_error: Arc::new(Mutex::new(None)),
            core: None,
            ngrok_child: None,
            listener_thread: None,
            active_conns: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl Drop for RemoteHandle {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Release);
        if let Some(mut c) = self.ngrok_child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// Constant-time byte slice equality check to prevent timing leaks on PIN/Bearer token verification.
pub fn constant_time_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[cfg(windows)]
fn os_csprng_bytes(buf: &mut [u8]) -> bool {
    #[link(name = "bcrypt")]
    unsafe extern "system" {
        fn BCryptGenRandom(
            h_algorithm: *mut std::ffi::c_void,
            pb_buffer: *mut u8,
            cb_buffer: u32,
            dw_flags: u32,
        ) -> i32;
    }
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
    let status = unsafe {
        BCryptGenRandom(
            std::ptr::null_mut(),
            buf.as_mut_ptr(),
            buf.len() as u32,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    status >= 0
}

#[cfg(not(windows))]
fn os_csprng_bytes(buf: &mut [u8]) -> bool {
    use std::io::Read;
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(buf))
        .is_ok()
}

fn generate_pin_and_token() -> (String, String) {
    let mut entropy = [0u8; 40];
    if !os_csprng_bytes(&mut entropy) {
        // Emergency fallback mixed with SHA-256 if OS RNG call ever fails
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        h.update(nanos.to_le_bytes());
        h.update(std::process::id().to_le_bytes());
        h.update((&entropy as *const _ as usize).to_le_bytes());
        let d1 = h.finalize();
        entropy[..32].copy_from_slice(&d1);
        let d2 = Sha256::digest(d1);
        entropy[32..40].copy_from_slice(&d2[..8]);
    }
    let pin_raw = u64::from_le_bytes(entropy[0..8].try_into().unwrap_or([0; 8]));
    let pin = format!("{:06}", pin_raw % 1_000_000);
    let mut tok = String::with_capacity(64);
    for b in &entropy[8..40] {
        use std::fmt::Write;
        let _ = write!(&mut tok, "{b:02x}");
    }
    (pin, tok)
}

fn detect_lan_ip() -> String {
    if let Ok(sock) = UdpSocket::bind("0.0.0.0:0")
        && sock.connect("8.8.8.8:80").is_ok()
        && let Ok(addr) = sock.local_addr()
    {
        return addr.ip().to_string();
    }
    "127.0.0.1".to_string()
}

pub fn resolve_ngrok_exe() -> Option<std::path::PathBuf> {
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(profile) = std::env::var("USERPROFILE") {
        candidates.push(
            std::path::PathBuf::from(&profile)
                .join(".gemini")
                .join("antigravity")
                .join("shared")
                .join("tools")
                .join("ngrok")
                .join("ngrok.exe"),
        );
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        candidates.push(
            std::path::PathBuf::from(&local)
                .join("Microsoft")
                .join("WinGet")
                .join("Links")
                .join("ngrok.exe"),
        );
        candidates.push(
            std::path::PathBuf::from(&local)
                .join("Microsoft")
                .join("WindowsApps")
                .join("ngrok.exe"),
        );
    }
    if let Ok(pf) = std::env::var("ProgramFiles") {
        candidates.push(std::path::PathBuf::from(pf).join("ngrok").join("ngrok.exe"));
    }
    for c in candidates {
        if c.exists() {
            return Some(c);
        }
    }
    // Check PATH for native ngrok.exe
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let p = dir.join("ngrok.exe");
            if p.exists() {
                return Some(p);
            }
        }
    }
    None
}

fn spawn_ngrok_tunnel(
    port: u16,
    running: Arc<AtomicBool>,
    public_url: Arc<Mutex<Option<String>>>,
    ngrok_error: Arc<Mutex<Option<String>>>,
) -> Result<Child, String> {
    let exe = resolve_ngrok_exe().unwrap_or_else(|| std::path::PathBuf::from("ngrok.exe"));
    let mut cmd = Command::new(&exe);
    cmd.args(["http", &port.to_string(), "--log=stdout"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .stdin(Stdio::null());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let child = cmd
        .spawn()
        .map_err(|e| format!("Could not launch ngrok ({}): {e}", exe.display()))?;

    let pub_u = Arc::clone(&public_url);
    let err_u = Arc::clone(&ngrok_error);
    std::thread::spawn(move || {
        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(2))
            .build()
            .ok();
        let Some(c) = client else {
            return;
        };
        for _ in 0..30 {
            if !running.load(Ordering::Acquire) {
                return;
            }
            if let Ok(resp) = c.get("http://127.0.0.1:4040/api/tunnels").send()
                && let Ok(v) = resp.json::<Value>()
                && let Some(arr) = v.get("tunnels").and_then(|t| t.as_array())
            {
                let port_suffix = format!(":{port}");
                let matches_our_port = |t: &Value| -> bool {
                    let addr = t
                        .get("config")
                        .and_then(|c| c.get("addr"))
                        .and_then(|a| a.as_str())
                        .unwrap_or("");
                    addr.ends_with(&port_suffix) || addr == port.to_string()
                };
                if let Some(u) = arr
                    .iter()
                    .filter(|t| matches_our_port(t))
                    .find_map(|t| {
                        let pu = t.get("public_url").and_then(|s| s.as_str())?;
                        pu.starts_with("https://").then(|| pu.to_string())
                    })
                {
                    *pub_u.lock() = Some(u);
                    return;
                }
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        if running.load(Ordering::Acquire) && pub_u.lock().is_none() {
            *err_u.lock() = Some("ngrok did not return a public tunnel URL (check `ngrok config add-authtoken`).".to_string());
        }
    });

    Ok(child)
}

impl RemoteHandle {
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    pub fn logs_snapshot(&self) -> Vec<String> {
        self.core
            .as_ref()
            .map(|c| c.lock().logs.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub fn connected_clients(&self) -> u64 {
        self.core
            .as_ref()
            .map(|c| c.lock().connected_clients)
            .unwrap_or(0)
    }

    pub fn start(
        &mut self,
        cfg: RemoteConfig,
        rt_handle: tokio::runtime::Handle,
        core: Arc<Mutex<RemoteCore>>,
    ) -> Result<(), String> {
        self.stop_and_take_snapshot();

        let bind_host = if cfg.allow_lan { "0.0.0.0" } else { "127.0.0.1" };
        let listener = TcpListener::bind(format!("{bind_host}:{}", cfg.port))
            .map_err(|e| format!("Failed to bind {bind_host}:{}: {e}", cfg.port))?;
        let _ = listener.set_nonblocking(true);

        let (pin, token) = generate_pin_and_token();
        let lan_ip = if cfg.allow_lan {
            detect_lan_ip()
        } else {
            "127.0.0.1".to_string()
        };
        // Embed token in URL fragment (#token=...) so it is NEVER transmitted to HTTP proxies/ngrok logs!
        self.lan_url = format!("http://{lan_ip}:{}/#token={token}", cfg.port);
        self.pin = pin.clone();
        self.token = token.clone();
        self.config = cfg.clone();
        *self.public_url.lock() = None;
        *self.ngrok_error.lock() = None;

        self.running.store(true, Ordering::Release);
        {
            let mut g = core.lock();
            g.logs.clear();
            g.push_log(format!("Listening on {bind_host}:{}", cfg.port));
            g.push_log(format!("Pairing PIN active (LAN: http://{lan_ip}:{})", cfg.port));
        }

        if cfg.enable_ngrok {
            match spawn_ngrok_tunnel(
                cfg.port,
                Arc::clone(&self.running),
                Arc::clone(&self.public_url),
                Arc::clone(&self.ngrok_error),
            ) {
                Ok(child) => {
                    self.ngrok_child = Some(child);
                    core.lock().push_log("Starting ngrok public HTTPS tunnel...");
                }
                Err(e) => {
                    *self.ngrok_error.lock() = Some(e.clone());
                    core.lock().push_log(format!("ngrok unavailable: {e}"));
                }
            }
        }

        let auth = Arc::new(Mutex::new(AuthState {
            pin,
            token,
            failures_by_client: HashMap::new(),
        }));
        let active_conns = Arc::clone(&self.active_conns);
        active_conns.store(0, Ordering::Release);
        let running = Arc::clone(&self.running);
        let core_srv = Arc::clone(&core);

        let handle = std::thread::spawn(move || {
            struct ConnGuard(Arc<AtomicUsize>);
            impl Drop for ConnGuard {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::Release);
                }
            }
            while running.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, addr)) => {
                        // CRITICAL on Windows: accepted sockets inherit FIONBIO nonblocking mode from listener!
                        let _ = stream.set_nonblocking(false);
                        if active_conns.load(Ordering::Acquire) >= MAX_ACTIVE_CONNS {
                            let _ = write_json_response(
                                &mut { stream },
                                "503 Service Unavailable",
                                &json!({ "error": "Too many active mobile connections" }),
                            );
                            continue;
                        }
                        active_conns.fetch_add(1, Ordering::AcqRel);
                        let c_ref = Arc::clone(&core_srv);
                        let a_ref = Arc::clone(&auth);
                        let r_ref = rt_handle.clone();
                        let guard = ConnGuard(Arc::clone(&active_conns));
                        std::thread::spawn(move || {
                            let _guard = guard;
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
                            let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));
                            handle_http_client(stream, addr.ip().to_string(), c_ref, a_ref, r_ref);
                        });
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(45));
                    }
                    Err(_) => {
                        std::thread::sleep(Duration::from_millis(80));
                    }
                }
            }
        });

        self.core = Some(core);
        self.listener_thread = Some(handle);
        Ok(())
    }

    /// Stops the HTTP server + ngrok tunnel, waits briefly for in-flight workers to drain,
    /// and returns the latest cross-play state for PC.
    pub fn stop_and_take_snapshot(&mut self) -> Option<RemoteSnapshotForPc> {
        self.running.store(false, Ordering::Release);
        if let Some(mut c) = self.ngrok_child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        if let Some(core_arc) = self.core.as_ref() {
            core_arc.lock().cancel_stream();
        }
        if let Some(th) = self.listener_thread.take() {
            let _ = th.join();
        }
        // Drain active HTTP client workers briefly so no post-stop disk mutations race PC resume.
        let drain_start = Instant::now();
        while self.active_conns.load(Ordering::Acquire) > 0
            && drain_start.elapsed() < Duration::from_secs(2)
        {
            std::thread::sleep(Duration::from_millis(20));
        }
        *self.public_url.lock() = None;
        if let Some(core_arc) = self.core.take() {
            let mut g = core_arc.lock();
            g.cancel_stream();
            return Some(RemoteSnapshotForPc {
                prefs: g.prefs.clone(),
                chats: g.chats.clone(),
                story_folders: g.story_folders.clone(),
                summaries: g.summaries.clone(),
            });
        }
        None
    }
}

fn write_http_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nReferrer-Policy: no-referrer\r\nContent-Security-Policy: default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; font-src 'self' data:; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn write_json_response(stream: &mut TcpStream, status: &str, val: &Value) -> std::io::Result<()> {
    let body = serde_json::to_vec(val).unwrap_or_else(|_| b"{}".to_vec());
    write_http_response(stream, status, "application/json; charset=utf-8", &body)
}

fn write_sse_event(stream: &mut TcpStream, val: &Value) -> std::io::Result<()> {
    let line = format!("data: {}\n\n", serde_json::to_string(val).unwrap_or_default());
    stream.write_all(line.as_bytes())?;
    stream.flush()
}

fn is_bearer_authorized(headers: &HashMap<String, String>, auth: &AuthState) -> bool {
    let Some(raw) = headers.get("authorization") else {
        return false;
    };
    let Some(tok) = raw.strip_prefix("Bearer ").or_else(|| raw.strip_prefix("bearer ")) else {
        return false;
    };
    constant_time_eq(tok.trim(), &auth.token)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> Option<String> {
    let mut buf = Vec::with_capacity(256);
    let mut limited = reader.take((max_bytes + 1) as u64);
    let n = limited.read_until(b'\n', &mut buf).ok()?;
    if n == 0 || buf.len() > max_bytes {
        return None;
    }
    Some(String::from_utf8_lossy(&buf).into_owned())
}

fn handle_http_client(
    mut stream: TcpStream,
    peer_ip: String,
    core: Arc<Mutex<RemoteCore>>,
    auth: Arc<Mutex<AuthState>>,
    rt_handle: tokio::runtime::Handle,
) {
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });
    let Some(req_line) = read_bounded_line(&mut reader, MAX_HEADER_LINE_BYTES) else {
        return;
    };
    let parts: Vec<&str> = req_line.trim().split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0].to_string();
    let raw_target = parts[1].to_string();
    let path_only = raw_target.split('?').next().unwrap_or("/").to_string();

    let mut headers: HashMap<String, String> = HashMap::new();
    let mut content_length = 0usize;
    let mut header_count = 0usize;
    loop {
        let Some(line) = read_bounded_line(&mut reader, MAX_HEADER_LINE_BYTES) else {
            return;
        };
        let t = line.trim();
        if t.is_empty() {
            break;
        }
        header_count += 1;
        if header_count > MAX_HEADER_COUNT {
            let _ = write_json_response(
                &mut stream,
                "431 Request Header Fields Too Large",
                &json!({ "error": "Too many headers" }),
            );
            return;
        }
        if let Some((k, v)) = t.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim().to_string();
            if kl == "content-length" {
                let parsed_len = match vl.parse::<usize>() {
                    Ok(n) => n,
                    Err(_) => {
                        let _ = write_json_response(
                            &mut stream,
                            "400 Bad Request",
                            &json!({ "error": "Invalid Content-Length" }),
                        );
                        return;
                    }
                };
                if parsed_len > MAX_BODY_BYTES {
                    let _ = write_json_response(
                        &mut stream,
                        "413 Payload Too Large",
                        &json!({ "error": "Request body exceeds 2 MB limit" }),
                    );
                    return;
                }
                content_length = parsed_len;
            }
            headers.insert(kl, vl);
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body).is_err() {
        return;
    }

    // Serve the embedded React 19 + Tailwind v4 Material 3 SPA (zero Her content)
    if method == "GET" && (path_only == "/" || path_only == "/index.html") {
        let _ = write_http_response(
            &mut stream,
            "200 OK",
            "text/html; charset=utf-8",
            MOBILE_INDEX_HTML.as_bytes(),
        );
        return;
    }

    // Serve exact Orchord PC editorial fonts (public static assets, immutable cache)
    if method == "GET" && path_only.starts_with("/fonts/") {
        let bytes_opt: Option<&[u8]> = match path_only.as_str() {
            "/fonts/DMSans-Regular.ttf" => Some(FONT_DM_SANS_REG),
            "/fonts/DMSans-Italic.ttf" => Some(FONT_DM_SANS_ITALIC),
            "/fonts/SourceSerif4-Text.ttf" => Some(FONT_SOURCE_SERIF_REG),
            "/fonts/SourceSerif4-TextItalic.ttf" => Some(FONT_SOURCE_SERIF_ITALIC),
            "/fonts/Fraunces-Soft72.ttf" => Some(FONT_FRAUNCES),
            "/fonts/IBMPlexMono-Regular.ttf" => Some(FONT_IBM_MONO),
            _ => None,
        };
        if let Some(b) = bytes_opt {
            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: font/ttf\r\nContent-Length: {}\r\nCache-Control: public, max-age=604800\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
                b.len()
            );
            let _ = stream.write_all(hdr.as_bytes());
            let _ = stream.write_all(b);
            let _ = stream.flush();
            return;
        }
    }

    // PIN Pairing endpoint with per-client 5-attempt / 60s lockout + JSON Content-Type/Origin CSRF check
    if method == "POST" && path_only == "/api/auth/pin" {
        let ct = headers
            .get("content-type")
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if !ct.starts_with("application/json") {
            let _ = write_json_response(
                &mut stream,
                "415 Unsupported Media Type",
                &json!({ "error": "application/json required" }),
            );
            return;
        }
        if let (Some(origin), Some(host_hdr)) = (headers.get("origin"), headers.get("host")) {
            let origin_host = origin
                .strip_prefix("https://")
                .or_else(|| origin.strip_prefix("http://"))
                .unwrap_or(origin)
                .trim_end_matches('/');
            if !origin_host.eq_ignore_ascii_case(host_hdr.trim()) {
                let _ = write_json_response(
                    &mut stream,
                    "403 Forbidden",
                    &json!({ "error": "Cross-origin PIN request rejected" }),
                );
                return;
            }
        }
        let client_key = if peer_ip == "127.0.0.1" || peer_ip == "::1" {
            headers
                .get("x-forwarded-for")
                .and_then(|v| v.split(',').next())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| peer_ip.clone())
        } else {
            peer_ip.clone()
        };
        let parsed: Value = serde_json::from_slice(&body).unwrap_or_default();
        let submitted = parsed.get("pin").and_then(|v| v.as_str()).unwrap_or("").trim();
        let mut ag = auth.lock();
        if ag.failures_by_client.len() > 256 {
            let now = Instant::now();
            ag.failures_by_client
                .retain(|_, (_, until)| until.is_some_and(|u| u > now));
        }
        let (fails, locked_until) = ag
            .failures_by_client
            .get(&client_key)
            .copied()
            .unwrap_or((0, None));
        if let Some(until) = locked_until {
            if Instant::now() < until {
                let _ = write_json_response(
                    &mut stream,
                    "429 Too Many Requests",
                    &json!({ "error": "Too many wrong PIN attempts. Wait 60s." }),
                );
                return;
            }
            ag.failures_by_client.remove(&client_key);
        }
        if constant_time_eq(submitted, &ag.pin) {
            ag.failures_by_client.remove(&client_key);
            let tok = ag.token.clone();
            drop(ag);
            {
                let mut cg = core.lock();
                cg.connected_clients = cg.connected_clients.saturating_add(1);
                cg.push_log(format!("Phone paired from {client_key}"));
            }
            let _ = write_json_response(&mut stream, "200 OK", &json!({ "token": tok }));
        } else {
            let next_fails = fails + 1;
            let next_lock = if next_fails >= MAX_PIN_FAILURES {
                Some(Instant::now() + Duration::from_secs(PIN_LOCKOUT_SECS))
            } else {
                None
            };
            ag.failures_by_client
                .insert(client_key.clone(), (next_fails, next_lock));
            core.lock()
                .push_log(format!("Rejected bad PIN from {client_key}"));
            let _ = write_json_response(
                &mut stream,
                "401 Unauthorized",
                &json!({ "error": "Wrong PIN" }),
            );
        }
        return;
    }

    // Hard auth gate for all remaining /api/* routes (strictly NO /api/her/* endpoints exist)
    if path_only.starts_with("/api/") {
        if !is_bearer_authorized(&headers, &auth.lock()) {
            let _ = write_json_response(
                &mut stream,
                "401 Unauthorized",
                &json!({ "error": "Unauthorized" }),
            );
            return;
        }
    } else {
        let _ = write_json_response(&mut stream, "404 Not Found", &json!({ "error": "Not found" }));
        return;
    }

    // ---------- REST API Routes ----------
    if method == "GET" && path_only == "/api/bootstrap" {
        let payload = core.lock().bootstrap_json();
        let _ = write_json_response(&mut stream, "200 OK", &payload);
        return;
    }

    if method == "POST" && path_only == "/api/stream/stop" {
        core.lock().cancel_stream();
        let _ = write_json_response(&mut stream, "200 OK", &json!({ "ok": true }));
        return;
    }

    if method == "POST" && path_only == "/api/models/eject" {
        let mut cg = core.lock();
        cg.cancel_stream();
        cg.server.lock().stop();
        cg.push_log("Model ejected from mobile");
        let _ = write_json_response(&mut stream, "200 OK", &json!({ "ok": true }));
        return;
    }

    if method == "POST" && path_only == "/api/models/thinking" {
        let parsed: Value = serde_json::from_slice(&body).unwrap_or_default();
        let enabled = parsed.get("enabled").and_then(|v| v.as_bool()).unwrap_or(false);
        let mut cg = core.lock();
        let loaded_path = cg.server.lock().loaded_model_path.clone();
        let idx = cg.active_chat_index();
        let key = if !loaded_path.is_empty() {
            loaded_path
        } else {
            cg.chats.get(idx).map(|c| c.last_model_path.clone()).unwrap_or_default()
        };
        let norm = key.trim().to_ascii_lowercase();
        if !norm.is_empty() {
            cg.prefs.model_thinking_enabled.insert(norm, enabled);
            save_preferences(&cg.prefs);
        }
        if let Some(chat) = cg.chats.get_mut(idx) {
            chat.inference_params.thinking_enabled = enabled;
            save_chat(chat);
        }
        cg.dirty_for_pc = true;
        cg.push_log(format!("Mobile set Thinking {}", if enabled { "ON" } else { "OFF" }));
        let _ = write_json_response(&mut stream, "200 OK", &json!({ "ok": true, "enabled": enabled }));
        return;
    }

    if method == "POST" && path_only == "/api/models/load" {
        let parsed: Value = serde_json::from_slice(&body).unwrap_or_default();
        let target_path = parsed.get("path").and_then(|v| v.as_str()).unwrap_or("");
        let (model_opt, load, inf, host, port, cors, srv_arc) = {
            let mut cg = core.lock();
            cg.cancel_stream();
            let Some(m) = cg.local_models.iter().find(|x| x.path == target_path).cloned() else {
                let _ = write_json_response(&mut stream, "404 Not Found", &json!({ "error": "Model not found" }));
                return;
            };
            let idx = cg.active_chat_index();
            let think = cg.is_model_thinking_enabled(&m.path, &m.display_name);
            let vram_mb = cg.telemetry_vram_total_mb;
            let host = cg.prefs.server_host.clone();
            let port = cg.prefs.server_port;
            let cors = cg.prefs.server_cors;
            let Some(chat) = cg.chats.get_mut(idx) else {
                let _ = write_json_response(
                    &mut stream,
                    "400 Bad Request",
                    &json!({ "error": "No active chat" }),
                );
                return;
            };
            if m.gguf.block_count > 0 {
                chat.load_params.max_model_layers = m.gguf.block_count;
                if chat.load_params.n_gpu_layers > m.gguf.block_count as i32 {
                    chat.load_params.n_gpu_layers = m.gguf.block_count as i32;
                }
            }
            if chat.load_params.mmproj_path.is_empty() && !m.mmproj_candidates.is_empty() {
                chat.load_params.mmproj_path = m.mmproj_candidates[0].clone();
            }
            chat.last_model_path = m.path.clone();
            chat.inference_params.thinking_enabled = think;
            save_chat(chat);
            let mut lp = chat.load_params.clone();
            let eff_sys = effective_system_prompt(chat);
            enforce_low_vram_load_params(&mut lp, vram_mb);
            effective_hkv_sink(&mut lp, &eff_sys);
            let ip = chat.inference_params.clone();
            cg.dirty_for_pc = true;
            cg.push_log(format!("Mobile loading '{}'", m.display_name));
            (Some(m), lp, ip, host, port, cors, Arc::clone(&cg.server))
        };
        if let Some(m) = model_opt {
            let _guard = rt_handle.enter();
            let rt_dummy = tokio::runtime::Handle::current();
            // launch_server expects &Runtime; spawn blocking helper via dedicated task
            launch_server_with_handle(srv_arc, rt_dummy, m, load, inf, host, port, cors);
        }
        let _ = write_json_response(&mut stream, "200 OK", &json!({ "ok": true }));
        return;
    }

    // Create new chat
    if method == "POST" && path_only == "/api/chats" {
        let parsed: Value = serde_json::from_slice(&body).unwrap_or_default();
        let title = parsed
            .get("title")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Untitled Chat");
        let detail = {
            let mut cg = core.lock();
            let mut c = ChatSession::default();
            c.title = title.to_string();
            let lp = cg.server.lock().loaded_model_path.clone();
            let ln = cg.server.lock().loaded_model_name.clone();
            if !lp.is_empty() {
                c.last_model_path = lp.clone();
                c.inference_params.thinking_enabled = cg.is_model_thinking_enabled(&lp, &ln);
            }
            save_chat(&c);
            cg.prefs.active_chat_id = c.id.clone();
            save_preferences(&cg.prefs);
            let d = cg.chat_detail_json(&c);
            cg.chats.insert(0, c);
            cg.dirty_for_pc = true;
            cg.push_log(format!("Mobile created chat '{title}'"));
            d
        };
        let _ = write_json_response(&mut stream, "200 OK", &detail);
        return;
    }

    // /api/chats/<id>/...
    if let Some(rest) = path_only.strip_prefix("/api/chats/") {
        let segs: Vec<&str> = rest.split('/').collect();
        let chat_id = percent_decode(segs[0]);

        // GET /api/chats/:id
        if method == "GET" && segs.len() == 1 {
            let mut cg = core.lock();
            if let Some(pos) = cg.chats.iter().position(|c| c.id == chat_id) {
                cg.prefs.active_chat_id = chat_id.clone();
                save_preferences(&cg.prefs);
                cg.dirty_for_pc = true;
                let detail = cg.chat_detail_json(&cg.chats[pos]);
                let _ = write_json_response(&mut stream, "200 OK", &detail);
            } else {
                let _ = write_json_response(&mut stream, "404 Not Found", &json!({ "error": "Chat not found" }));
            }
            return;
        }

        // DELETE /api/chats/:id
        if method == "DELETE" && segs.len() == 1 {
            let mut cg = core.lock();
            if cg.active_stream_chat_id.as_deref() == Some(chat_id.as_str()) {
                cg.cancel_stream();
            }
            delete_chat_file(&chat_id);
            cg.chats.retain(|c| c.id != chat_id);
            if cg.chats.is_empty() {
                let fresh = ChatSession::default();
                save_chat(&fresh);
                cg.chats.push(fresh);
            }
            let next_active = cg.chats[0].id.clone();
            cg.prefs.active_chat_id = next_active.clone();
            save_preferences(&cg.prefs);
            cg.dirty_for_pc = true;
            cg.push_log("Mobile deleted a chat");
            let _ = write_json_response(&mut stream, "200 OK", &json!({ "active_chat_id": next_active }));
            return;
        }

        // POST /api/chats/:id/rename
        if method == "POST" && segs.len() == 2 && segs[1] == "rename" {
            let parsed: Value = serde_json::from_slice(&body).unwrap_or_default();
            let new_title = parsed.get("title").and_then(|v| v.as_str()).unwrap_or("").trim();
            let mut cg = core.lock();
            if let Some(c) = cg.chats.iter_mut().find(|c| c.id == chat_id) {
                if !new_title.is_empty() {
                    c.title = new_title.to_string();
                    c.auto_title = false;
                    save_chat(c);
                    cg.dirty_for_pc = true;
                }
                let _ = write_json_response(&mut stream, "200 OK", &json!({ "ok": true }));
            } else {
                let _ = write_json_response(&mut stream, "404 Not Found", &json!({ "error": "Chat not found" }));
            }
            return;
        }

        // POST /api/chats/:id/settings (System Prompt, Temp, Max Tokens, Thinking Budget)
        if method == "POST" && segs.len() == 2 && segs[1] == "settings" {
            let parsed: Value = serde_json::from_slice(&body).unwrap_or_default();
            let mut cg = core.lock();
            let Some(pos) = cg.chats.iter().position(|c| c.id == chat_id) else {
                let _ = write_json_response(&mut stream, "404 Not Found", &json!({ "error": "Chat not found" }));
                return;
            };
            if let Some(sp) = parsed.get("system_prompt").and_then(|v| v.as_str()) {
                cg.chats[pos].system_prompt = sp.to_string();
            }
            if let Some(t) = parsed.get("temp").and_then(|v| v.as_f64()) {
                cg.chats[pos].inference_params.temp = (t as f32).clamp(0.0, 2.0);
            }
            if let Some(np) = parsed.get("n_predict").and_then(|v| v.as_i64()) {
                cg.chats[pos].inference_params.n_predict = (np as i32).clamp(64, 8192);
            }
            if let Some(rb) = parsed.get("reasoning_budget").and_then(|v| v.as_i64()) {
                cg.chats[pos].inference_params.reasoning_budget = (rb as i32).clamp(0, 4096);
            }
            save_chat(&cg.chats[pos]);
            cg.dirty_for_pc = true;
            cg.push_log("Mobile updated chat settings");
            let detail = cg.chat_detail_json(&cg.chats[pos]);
            let _ = write_json_response(&mut stream, "200 OK", &detail);
            return;
        }

        // POST /api/chats/:id/branch (Duplicate / Branch Chat)
        if method == "POST" && segs.len() == 2 && segs[1] == "branch" {
            let mut cg = core.lock();
            let Some(orig) = cg.chats.iter().find(|c| c.id == chat_id).cloned() else {
                let _ = write_json_response(&mut stream, "404 Not Found", &json!({ "error": "Chat not found" }));
                return;
            };
            let mut copy = orig.clone();
            copy.id = format!("{}", chrono::Utc::now().timestamp_millis());
            copy.created_at = chrono::Utc::now().timestamp_millis();
            copy.title = format!("Branched from {}", orig.title);
            copy.branched_from = Some(orig.id.clone());
            copy.auto_title = false;
            save_chat(&copy);
            cg.prefs.active_chat_id = copy.id.clone();
            save_preferences(&cg.prefs);
            let detail = cg.chat_detail_json(&copy);
            cg.chats.insert(0, copy);
            cg.dirty_for_pc = true;
            cg.push_log("Mobile branched chat");
            let _ = write_json_response(&mut stream, "200 OK", &detail);
            return;
        }

        // POST /api/chats/:id/summary/generate (Live LLM Summary using PC's fixed summarizer!)
        if method == "POST" && segs.len() == 3 && segs[1] == "summary" && segs[2] == "generate" {
            let (chat_snap, host, port, gen_flag) = {
                let cg = core.lock();
                if cg.server.lock().status != ServerStatus::Ready {
                    let _ = write_json_response(
                        &mut stream,
                        "409 Conflict",
                        &json!({ "error": "Load a model first to generate a summary" }),
                    );
                    return;
                }
                let Some(c) = cg.chats.iter().find(|c| c.id == chat_id).cloned() else {
                    let _ = write_json_response(&mut stream, "404 Not Found", &json!({ "error": "Chat not found" }));
                    return;
                };
                (
                    c,
                    cg.prefs.server_host.clone(),
                    cg.prefs.server_port,
                    Arc::clone(&cg.active_chat_gen_flag),
                )
            };
            let (stx, mut srx) = mpsc::unbounded_channel();
            let tmp_res = std::thread::spawn(move || {
                let Ok(rt_s) = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                else {
                    return Err("Runtime init failed".to_string());
                };
                let _h = crate::summarizer::spawn_summarization_job(
                    &rt_s,
                    1,
                    host,
                    port,
                    chat_snap,
                    None,
                    0,
                    Vec::new(),
                    SummaryMode::Balanced,
                    None,
                    gen_flag,
                    stx,
                );
                rt_s.block_on(async {
                    while let Some(msg) = srx.recv().await {
                        match msg {
                            crate::summarizer::SummaryProgressMsg::Completed { record, .. } => {
                                return Ok(record);
                            }
                            crate::summarizer::SummaryProgressMsg::Failed { error, .. } => {
                                return Err(error);
                            }
                            _ => {}
                        }
                    }
                    Err("Summary job ended without result".to_string())
                })
            })
            .join()
            .unwrap_or_else(|_| Err("Summary worker panicked".to_string()));

            match tmp_res {
                Ok(record) => {
                    let mut cg = core.lock();
                    if let Some(pos) = cg.chats.iter().position(|c| c.id == chat_id) {
                        save_summary_record(&record);
                        let sid = record.summary_id.clone();
                        cg.summaries.insert(sid.clone(), record);
                        cg.chats[pos].latest_summary_id = Some(sid);
                        save_chat(&cg.chats[pos]);
                        cg.dirty_for_pc = true;
                        cg.push_log("Mobile generated LLM summary");
                        let detail = cg.chat_detail_json(&cg.chats[pos]);
                        let _ = write_json_response(&mut stream, "200 OK", &detail);
                    } else {
                        let _ = write_json_response(
                            &mut stream,
                            "404 Not Found",
                            &json!({ "error": "Chat was deleted during summarization" }),
                        );
                    }
                }
                Err(e) => {
                    let _ = write_json_response(
                        &mut stream,
                        "500 Internal Server Error",
                        &json!({ "error": e }),
                    );
                }
            }
            return;
        }

        // POST /api/chats/:id/summary
        if method == "POST" && segs.len() == 2 && segs[1] == "summary" {
            let parsed: Value = serde_json::from_slice(&body).unwrap_or_default();
            let content = parsed.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let mut cg = core.lock();
            let Some(pos) = cg.chats.iter().position(|c| c.id == chat_id) else {
                let _ = write_json_response(&mut stream, "404 Not Found", &json!({ "error": "Chat not found" }));
                return;
            };
            let now = chrono::Utc::now().timestamp_millis();
            let sid = cg.chats[pos]
                .latest_summary_id
                .clone()
                .unwrap_or_else(|| crate::types::next_unique_id("sum"));
            let tok_est = (content.len() / 4).max(1);
            let rec = ConversationSummaryRecord {
                summary_id: sid.clone(),
                source_chat_id: chat_id.clone(),
                content,
                version: 1,
                mode: SummaryMode::Balanced,
                target_summary_tokens: None,
                original_token_count: 0,
                summary_token_count: tok_est,
                tokenizer_source: "mobile_edit".to_string(),
                created_at: now,
                updated_at: now,
                destination_chat_ids: Vec::new(),
                intermediate_chunk_summaries: Vec::new(),
                synthesis_passes: 0,
                completed: true,
                last_error: None,
            };
            save_summary_record(&rec);
            cg.summaries.insert(sid.clone(), rec);
            cg.chats[pos].latest_summary_id = Some(sid);
            save_chat(&cg.chats[pos]);
            cg.dirty_for_pc = true;
            let detail = cg.chat_detail_json(&cg.chats[pos]);
            let _ = write_json_response(&mut stream, "200 OK", &detail);
            return;
        }

        // POST /api/chats/:id/summary/continue
        if method == "POST" && segs.len() == 3 && segs[1] == "summary" && segs[2] == "continue" {
            let parsed: Value = serde_json::from_slice(&body).unwrap_or_default();
            let content = parsed.get("content").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
            if content.is_empty() {
                let _ = write_json_response(&mut stream, "400 Bad Request", &json!({ "error": "Summary empty" }));
                return;
            }
            let mut cg = core.lock();
            let Some(orig) = cg.chats.iter().find(|c| c.id == chat_id).cloned() else {
                let _ = write_json_response(&mut stream, "404 Not Found", &json!({ "error": "Chat not found" }));
                return;
            };
            let mut next = ChatSession::default();
            next.title = format!("{} (cont.)", orig.title);
            next.system_prompt = orig.system_prompt.clone();
            next.load_params = orig.load_params.clone();
            next.inference_params = orig.inference_params.clone();
            next.last_model_path = orig.last_model_path.clone();
            next.story_folder_id = orig.story_folder_id.clone();
            next.continuation_of = Some(orig.id.clone());
            next.continuation_context = content;
            save_chat(&next);
            cg.prefs.active_chat_id = next.id.clone();
            save_preferences(&cg.prefs);
            let detail = cg.chat_detail_json(&next);
            cg.chats.insert(0, next);
            cg.dirty_for_pc = true;
            let _ = write_json_response(&mut stream, "200 OK", &detail);
            return;
        }

        // Message mutations: edit / delete / version
        if segs.len() >= 3 && segs[1] == "messages" {
            let msg_id = match segs[2].parse::<u64>() {
                Ok(v) => v,
                Err(_) => {
                    let _ = write_json_response(&mut stream, "400 Bad Request", &json!({ "error": "Bad msg id" }));
                    return;
                }
            };
            let mut cg = core.lock();
            let Some(pos) = cg.chats.iter().position(|c| c.id == chat_id) else {
                let _ = write_json_response(&mut stream, "404 Not Found", &json!({ "error": "Chat not found" }));
                return;
            };
            if method == "DELETE" && segs.len() == 3 {
                cg.cancel_stream();
                cg.chats[pos].messages.retain(|m| m.id != msg_id);
                save_chat(&cg.chats[pos]);
                cg.dirty_for_pc = true;
                let detail = cg.chat_detail_json(&cg.chats[pos]);
                let _ = write_json_response(&mut stream, "200 OK", &detail);
                return;
            }
            if method == "POST" && segs.len() == 4 && segs[3] == "edit" {
                let parsed: Value = serde_json::from_slice(&body).unwrap_or_default();
                let new_txt = parsed.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
                if let Some(m) = cg.chats[pos].messages.iter_mut().find(|m| m.id == msg_id)
                    && let Some(v) = m.current_mut()
                {
                    v.content = new_txt;
                }
                save_chat(&cg.chats[pos]);
                cg.dirty_for_pc = true;
                let detail = cg.chat_detail_json(&cg.chats[pos]);
                let _ = write_json_response(&mut stream, "200 OK", &detail);
                return;
            }
            if method == "POST" && segs.len() == 4 && segs[3] == "version" {
                let parsed: Value = serde_json::from_slice(&body).unwrap_or_default();
                let delta = parsed.get("delta").and_then(|v| v.as_i64()).unwrap_or(0) as isize;
                if let Some(m) = cg.chats[pos].messages.iter_mut().find(|m| m.id == msg_id) {
                    let max_i = m.versions.len().saturating_sub(1) as isize;
                    m.selected_version = (m.selected_version as isize)
                        .saturating_add(delta)
                        .clamp(0, max_i) as usize;
                }
                save_chat(&cg.chats[pos]);
                cg.dirty_for_pc = true;
                let detail = cg.chat_detail_json(&cg.chats[pos]);
                let _ = write_json_response(&mut stream, "200 OK", &detail);
                return;
            }
        }

        // Streaming endpoints: send / regenerate / continue
        if method == "POST"
            && segs.len() == 2
            && matches!(segs[1], "send" | "regenerate" | "continue")
        {
            let parsed: Value = serde_json::from_slice(&body).unwrap_or_default();
            stream_action_sse(
                &mut stream,
                core,
                rt_handle,
                &chat_id,
                segs[1],
                &parsed,
            );
            return;
        }
    }

    let _ = write_json_response(&mut stream, "404 Not Found", &json!({ "error": "Unknown route" }));
}

fn stream_action_sse(
    stream: &mut TcpStream,
    core: Arc<Mutex<RemoteCore>>,
    rt_handle: tokio::runtime::Handle,
    chat_id: &str,
    action: &str,
    parsed: &Value,
) {
    let (
        chat_clone,
        target_msg_id,
        continue_last,
        force_fresh,
        host,
        port,
        stream_id,
        cancel,
        gen_flag,
        init_json,
    ) = {
        let mut cg = core.lock();
        if cg.server.lock().status != ServerStatus::Ready {
            let _ = write_json_response(
                stream,
                "409 Conflict",
                &json!({ "error": "No model loaded on PC" }),
            );
            return;
        }
        cg.cancel_stream();
        let Some(pos) = cg.chats.iter().position(|c| c.id == chat_id) else {
            let _ = write_json_response(stream, "404 Not Found", &json!({ "error": "Chat not found" }));
            return;
        };
        let host = cg.prefs.server_host.clone();
        let port = cg.prefs.server_port;
        let now = chrono::Utc::now().timestamp_millis();

        let (prompt_chat, t_id, cont_last, force_fresh) = match action {
            "send" => {
                let text = parsed
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if text.is_empty() {
                    let _ = write_json_response(stream, "400 Bad Request", &json!({ "error": "Empty message" }));
                    return;
                }
                let next_u = cg.chats[pos].messages.iter().map(|m| m.id).max().unwrap_or(0) + 1;
                if cg.chats[pos].auto_title && cg.chats[pos].messages.is_empty() {
                    let short: String = text.chars().take(42).collect();
                    cg.chats[pos].title = short;
                }
                cg.chats[pos].messages.push(ChatMessage {
                    id: next_u,
                    role: Role::User,
                    versions: vec![MessageVersion {
                        content: text,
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
                // Clone prompt snapshot BEFORE pushing empty assistant placeholder!
                let prompt_snap = cg.chats[pos].clone();
                let next_a = next_u + 1;
                cg.chats[pos].messages.push(ChatMessage {
                    id: next_a,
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
                (prompt_snap, next_a, false, false)
            }
            "regenerate" => {
                let req_id = parsed.get("msg_id").and_then(|v| v.as_u64()).unwrap_or(0);
                let Some(mi) = cg.chats[pos]
                    .messages
                    .iter()
                    .position(|m| m.id == req_id && m.role == Role::Assistant)
                else {
                    let _ = write_json_response(stream, "404 Not Found", &json!({ "error": "Assistant msg not found" }));
                    return;
                };
                // Slice prompt snapshot strictly to turns BEFORE `mi` (zero future-turn or blank-msg leakage!)
                let mut prompt_snap = cg.chats[pos].clone();
                prompt_snap.messages.truncate(mi);
                cg.chats[pos].messages[mi].versions.push(MessageVersion {
                    content: String::new(),
                    reasoning: None,
                    attachments: Vec::new(),
                    tokens_per_sec: None,
                    ttft_secs: None,
                    gen_secs: None,
                    stop_reason: None,
                    created_at: now,
                });
                let nv = cg.chats[pos].messages[mi].versions.len() - 1;
                cg.chats[pos].messages[mi].selected_version = nv;
                (prompt_snap, req_id, false, true)
            }
            "continue" => {
                let Some(last_ai) = cg.chats[pos]
                    .messages
                    .iter()
                    .rev()
                    .find(|m| m.role == Role::Assistant)
                else {
                    let _ = write_json_response(stream, "400 Bad Request", &json!({ "error": "No assistant message to continue" }));
                    return;
                };
                (cg.chats[pos].clone(), last_ai.id, true, false)
            }
            _ => return,
        };

        // Always keep chat's thinking flag synced with universal per-model setting
        let lp = cg.server.lock().loaded_model_path.clone();
        let ln = cg.server.lock().loaded_model_name.clone();
        let mut prompt_chat = prompt_chat;
        if !lp.is_empty() {
            let tk = cg.is_model_thinking_enabled(&lp, &ln);
            cg.chats[pos].inference_params.thinking_enabled = tk;
            prompt_chat.inference_params.thinking_enabled = tk;
        }
        save_chat(&cg.chats[pos]);

        cg.next_stream_id += 1;
        let sid = cg.next_stream_id;
        let cancel = StreamCancelHandle::new();
        cg.active_cancel = Some(cancel.clone());
        cg.active_stream_chat_id = Some(chat_id.to_string());
        cg.active_chat_gen_flag.store(true, Ordering::Release);
        cg.dirty_for_pc = true;
        let log_title = cg.chats[pos].title.clone();
        cg.push_log(format!("Mobile stream ({action}) on '{log_title}'"));

        let init = cg.chat_detail_json(&cg.chats[pos]);
        (
            prompt_chat,
            t_id,
            cont_last,
            force_fresh,
            host,
            port,
            sid,
            cancel,
            Arc::clone(&cg.active_chat_gen_flag),
            init,
        )
    };

    // Disable Nagle's algorithm so every SSE token flushes immediately word-by-word like ChatGPT/Gemini
    let _ = stream.set_nodelay(true);
    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache, no-transform\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n";
    if stream.write_all(hdr.as_bytes()).is_err() {
        core.lock().cancel_stream();
        return;
    }
    let _ = write_sse_event(stream, &json!({ "type": "snapshot", "chat": init_json }));

    let (tx, mut rx) = mpsc::unbounded_channel::<StreamEvent>();
    let abort = {
        let _guard = rt_handle.enter();
        spawn_remote_stream_task(
            rt_handle.clone(),
            host,
            port,
            chat_clone,
            target_msg_id,
            continue_last,
            force_fresh,
            stream_id,
            cancel.clone(),
            tx,
        )
    };
    core.lock().active_abort = Some(abort);

    loop {
        match rx.blocking_recv() {
            Some(StreamEvent::Delta {
                chat_id: ev_cid,
                msg_id,
                content,
                reasoning,
                ..
            }) => {
                {
                    let mut cg = core.lock();
                    if let Some(c) = cg.chats.iter_mut().find(|c| c.id == ev_cid)
                        && let Some(m) = c.messages.iter_mut().find(|m| m.id == msg_id)
                        && let Some(v) = m.current_mut()
                    {
                        // StreamEvent::Delta emits incremental token chunks — APPEND, never overwrite!
                        if !content.is_empty() {
                            v.content.push_str(&content);
                        }
                        if !reasoning.is_empty() {
                            v.reasoning.get_or_insert_with(String::new).push_str(&reasoning);
                        }
                    }
                    cg.dirty_for_pc = true;
                }
                if write_sse_event(
                    stream,
                    &json!({
                        "type": "delta",
                        "chat_id": ev_cid,
                        "msg_id": msg_id,
                        "content_delta": content,
                        "reasoning_delta": reasoning,
                    }),
                )
                .is_err()
                {
                    core.lock().cancel_stream();
                    break;
                }
            }
            Some(StreamEvent::Done {
                chat_id: ev_cid,
                msg_id,
                tokens_per_sec,
                ttft_secs,
                gen_secs,
                stop_reason,
                ..
            }) => {
                let done_json = {
                    let mut cg = core.lock();
                    let mut out = Value::Null;
                    if let Some(c) = cg.chats.iter_mut().find(|c| c.id == ev_cid) {
                        if let Some(m) = c.messages.iter_mut().find(|m| m.id == msg_id)
                            && let Some(v) = m.current_mut()
                        {
                            // Extract any inline `<think>...</think>` blocks cleanly just like PC
                            let (th, clean) = crate::server::extract_think_blocks(
                                &v.content,
                                v.reasoning.as_deref(),
                            );
                            v.content = clean;
                            v.reasoning = th;
                            v.tokens_per_sec = tokens_per_sec;
                            v.ttft_secs = ttft_secs;
                            v.gen_secs = Some(gen_secs);
                            v.stop_reason = stop_reason;
                        }
                        save_chat(c);
                        let snap = c.clone();
                        out = cg.chat_detail_json(&snap);
                    }
                    if cg.next_stream_id == stream_id {
                        cg.active_stream_chat_id = None;
                        cg.active_cancel = None;
                        cg.active_abort = None;
                        gen_flag.store(false, Ordering::Release);
                    }
                    cg.dirty_for_pc = true;
                    out
                };
                let _ = write_sse_event(stream, &json!({ "type": "done", "chat": done_json }));
                break;
            }
            Some(StreamEvent::Error { message, .. }) => {
                {
                    let mut cg = core.lock();
                    if cg.next_stream_id == stream_id {
                        cg.cancel_stream();
                    }
                }
                let _ = write_sse_event(stream, &json!({ "type": "error", "message": message }));
                break;
            }
            None => break,
        }
    }

    {
        let cg = core.lock();
        if cg.next_stream_id == stream_id {
            gen_flag.store(false, Ordering::Release);
        }
    }
    let _ = stream.write_all(b"data: [DONE]\n\n");
    let _ = stream.flush();
}

/// Runs `launch_server` on a dedicated lightweight OS thread with its own Tokio runtime so it
/// never nests inside `rt_handle` or depends on `eframe::App::ui` staying awake.
#[allow(clippy::too_many_arguments)]
fn launch_server_with_handle(
    srv: Arc<Mutex<ServerHandle>>,
    _rt_handle: tokio::runtime::Handle,
    model: LocalModelInfo,
    load: crate::types::LoadParams,
    inf: crate::types::InferenceParams,
    host: String,
    port: u16,
    cors: bool,
) {
    std::thread::spawn(move || {
        if let Ok(tmp_rt) = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            launch_server(Arc::clone(&srv), &tmp_rt, model, load, inf, host, port, cors);
            tmp_rt.block_on(async {
                for _ in 0..180 {
                    if srv.lock().status != ServerStatus::Starting {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
            });
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn spawn_remote_stream_task(
    _rt_handle: tokio::runtime::Handle,
    host: String,
    port: u16,
    chat: ChatSession,
    target_msg_id: u64,
    continue_last: bool,
    force_fresh: bool,
    stream_id: u64,
    cancel: StreamCancelHandle,
    tx: mpsc::UnboundedSender<StreamEvent>,
) -> tokio::task::AbortHandle {
    let abort_cancel = cancel.clone();
    std::thread::spawn(move || {
        let Ok(tmp_rt) = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        else {
            let _ = tx.send(StreamEvent::Error {
                stream_id,
                chat_id: chat.id,
                msg_id: target_msg_id,
                message: "Runtime init failed".into(),
            });
            return;
        };
        let h = if force_fresh {
            stream_chat_completion_fresh(
                &tmp_rt,
                host,
                port,
                chat,
                target_msg_id,
                continue_last,
                stream_id,
                abort_cancel,
                tx,
            )
        } else {
            stream_chat_completion(
                &tmp_rt,
                host,
                port,
                chat,
                target_msg_id,
                continue_last,
                stream_id,
                abort_cancel,
                tx,
            )
        };
        tmp_rt.block_on(async {
            while !h.is_finished() {
                tokio::time::sleep(Duration::from_millis(60)).await;
            }
        });
    });
    // Cancellation is driven immediately by `cancel.cancel()`; return a harmless no-op abort handle
    _rt_handle.spawn(async {}).abort_handle()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_time_eq_checks_exact_bytes() {
        assert!(constant_time_eq("123456", "123456"));
        assert!(!constant_time_eq("123456", "123457"));
        assert!(!constant_time_eq("12345", "123456"));
    }

    #[test]
    fn embedded_react_tailwind_mobile_bundle_is_present() {
        assert!(MOBILE_INDEX_HTML.contains("Orchord Lite"));
        assert!(MOBILE_INDEX_HTML.len() > 20_000);
    }

    #[test]
    fn bootstrap_json_exposes_no_her_fields() {
        let core = RemoteCore {
            prefs: AppPreferences::default(),
            chats: vec![ChatSession::default()],
            story_folders: Vec::new(),
            summaries: HashMap::new(),
            local_models: Vec::new(),
            server: Arc::new(Mutex::new(ServerHandle::default())),
            active_chat_gen_flag: Arc::new(AtomicBool::new(false)),
            active_cancel: None,
            active_abort: None,
            active_stream_chat_id: None,
            next_stream_id: 0,
            telemetry_vram_total_mb: 4096.0,
            logs: VecDeque::new(),
            dirty_for_pc: false,
            connected_clients: 0,
        };
        let s = serde_json::to_string(&core.bootstrap_json()).unwrap().to_ascii_lowercase();
        assert!(!s.contains("her_minds"));
        assert!(!s.contains("persona_id"));
    }

    #[test]
    fn pc_fonts_embedded_and_full_http_crossplay_endpoints_work() {
        assert!(FONT_DM_SANS_REG.len() > 10_000);
        assert!(FONT_SOURCE_SERIF_REG.len() > 10_000);
        assert!(FONT_FRAUNCES.len() > 10_000);
        assert!(FONT_IBM_MONO.len() > 10_000);

        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let core = Arc::new(Mutex::new(RemoteCore {
            prefs: AppPreferences::default(),
            chats: vec![ChatSession::default()],
            story_folders: Vec::new(),
            summaries: HashMap::new(),
            local_models: Vec::new(),
            server: Arc::new(Mutex::new(ServerHandle::default())),
            active_chat_gen_flag: Arc::new(AtomicBool::new(false)),
            active_cancel: None,
            active_abort: None,
            active_stream_chat_id: None,
            next_stream_id: 1,
            telemetry_vram_total_mb: 4096.0,
            logs: VecDeque::new(),
            dirty_for_pc: false,
            connected_clients: 0,
        }));
        let mut handle = RemoteHandle::default();
        handle
            .start(
                RemoteConfig {
                    port,
                    allow_lan: false,
                    enable_ngrok: false,
                },
                rt.handle().clone(),
                Arc::clone(&core),
            )
            .unwrap();

        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();
        let base = format!("http://127.0.0.1:{port}");

        // 1. HTML + PC fonts served cleanly
        let idx = client.get(&base).send().unwrap();
        assert_eq!(idx.status(), 200);
        assert!(idx.text().unwrap().contains("Orchord Lite"));
        for f in [
            "/fonts/DMSans-Regular.ttf",
            "/fonts/SourceSerif4-Text.ttf",
            "/fonts/Fraunces-Soft72.ttf",
            "/fonts/IBMPlexMono-Regular.ttf",
        ] {
            let r = client.get(format!("{base}{f}")).send().unwrap();
            assert_eq!(r.status(), 200, "font {f} must return 200");
            assert!(r.bytes().unwrap().len() > 10_000);
        }

        // 2. Auth gate (401 without token, 401 wrong PIN, 200 valid PIN)
        assert_eq!(
            client.get(format!("{base}/api/bootstrap")).send().unwrap().status(),
            401
        );
        assert_eq!(
            client
                .post(format!("{base}/api/auth/pin"))
                .json(&json!({ "pin": "000000" }))
                .send()
                .unwrap()
                .status(),
            401
        );
        let pin_resp: Value = client
            .post(format!("{base}/api/auth/pin"))
            .json(&json!({ "pin": handle.pin }))
            .send()
            .unwrap()
            .json()
            .unwrap();
        let tok = pin_resp["token"].as_str().unwrap().to_string();
        let auth_hdr = format!("Bearer {tok}");

        // 3. Bootstrap, Thinking toggle, Create/Rename/Settings/Branch/Summary/Delete chat
        let boot: Value = client
            .get(format!("{base}/api/bootstrap"))
            .header("Authorization", &auth_hdr)
            .send()
            .unwrap()
            .json()
            .unwrap();
        assert!(boot["chats"].as_array().unwrap().len() >= 1);

        assert_eq!(
            client
                .post(format!("{base}/api/models/thinking"))
                .header("Authorization", &auth_hdr)
                .json(&json!({ "enabled": false }))
                .send()
                .unwrap()
                .status(),
            200
        );

        let created: Value = client
            .post(format!("{base}/api/chats"))
            .header("Authorization", &auth_hdr)
            .json(&json!({ "title": "Mobile Smoke Test" }))
            .send()
            .unwrap()
            .json()
            .unwrap();
        let cid = created["id"].as_str().unwrap().to_string();

        assert_eq!(
            client
                .post(format!("{base}/api/chats/{cid}/rename"))
                .header("Authorization", &auth_hdr)
                .json(&json!({ "title": "Renamed Mobile Chat" }))
                .send()
                .unwrap()
                .status(),
            200
        );
        let updated_cfg: Value = client
            .post(format!("{base}/api/chats/{cid}/settings"))
            .header("Authorization", &auth_hdr)
            .json(&json!({ "system_prompt": "Be crisp.", "temp": 0.4, "n_predict": 512, "reasoning_budget": 128 }))
            .send()
            .unwrap()
            .json()
            .unwrap();
        assert_eq!(updated_cfg["system_prompt"].as_str(), Some("Be crisp."));
        assert_eq!(updated_cfg["n_predict"].as_i64(), Some(512));

        let branched: Value = client
            .post(format!("{base}/api/chats/{cid}/branch"))
            .header("Authorization", &auth_hdr)
            .send()
            .unwrap()
            .json()
            .unwrap();
        let bid = branched["id"].as_str().unwrap().to_string();
        assert_ne!(bid, cid);

        let sum_saved: Value = client
            .post(format!("{base}/api/chats/{cid}/summary"))
            .header("Authorization", &auth_hdr)
            .json(&json!({ "content": "Key continuity notes." }))
            .send()
            .unwrap()
            .json()
            .unwrap();
        assert_eq!(sum_saved["summary_content"].as_str(), Some("Key continuity notes."));

        let cont_chat: Value = client
            .post(format!("{base}/api/chats/{cid}/summary/continue"))
            .header("Authorization", &auth_hdr)
            .json(&json!({ "content": "Key continuity notes." }))
            .send()
            .unwrap()
            .json()
            .unwrap();
        let cont_id = cont_chat["id"].as_str().unwrap().to_string();

        // Clean up test chats from disk
        for id in [cid, bid, cont_id] {
            let _ = client
                .delete(format!("{base}/api/chats/{id}"))
                .header("Authorization", &auth_hdr)
                .send();
        }
        let _ = handle.stop_and_take_snapshot();
    }

    #[test]
    fn percent_decode_handles_multibyte_after_percent_without_panicking() {
        assert_eq!(percent_decode("/api/chats/%€"), "/api/chats/%€");
        assert_eq!(percent_decode("hello%20world+ok"), "hello world+ok");
        assert_eq!(percent_decode("a%2Fb%"), "a/b%");
    }
}
