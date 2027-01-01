//! Isolated Virtual PC Playground, Era-Aware Virtual Network, Dual-Hat Coder/3D Builder
//! & Loopback World HTTP Server (`src/her/playground.rs`).
//!
//! 0 MB extra VRAM: uses the single loaded `llama-server` with Dual-Hat LoRA switching
//! (Hat 1: Persona Intent at `persona.lora_scale`; Hat 2: Clean Coder at `lora_scale = 0.0`).
//! No extra crates (`std::net::TcpListener` strictly bound to `127.0.0.1`).

use crate::her::footprint::passes_world_event_cutoff;
use crate::her::memory::{HerMindStore, PersonaRow, now_unix_secs};
use crate::her::runner::{build_llm_client, free_text_llm_call, set_hat_lora_scale, zone1_diegetic_identity};
use crate::her::tools;
use crate::her::web;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const MAX_STDOUT_STDERR_BYTES: usize = 64 * 1024;
const PROGRAM_TIMEOUT_SECS: u64 = 10;

const FORBIDDEN_VPC_IMPORTS: &[&str] = &[
    "subprocess",
    "ctypes",
    "winreg",
    "socket",
    "http",
    "urllib",
    "requests",
    "shutil",
    "importlib",
    "multiprocessing",
];

const FORBIDDEN_VPC_CALLS: &[&str] = &["eval(", "exec(", "__import__(", "os.system", "os.popen"];

#[derive(Debug, Clone)]
pub struct VirtualFileEntry {
    pub rel_path: String,
    pub category: String, // "worlds" | "programs" | "notes" | "data" | "inbox"
    pub size_bytes: u64,
    pub modified_unix: i64,
}

#[derive(Debug, Clone)]
pub enum PlaygroundActionKind {
    ResearchNote,
    WriteProgram,
    Build3dWorld,
}

#[derive(Debug, Clone)]
pub struct PlaygroundActionResult {
    pub kind: PlaygroundActionKind,
    pub title: String,
    pub created_rel_path: Option<String>,
    pub console_output: String,
    pub persona_note: String,
}

pub struct VirtualPc {
    pub root: PathBuf,
}

impl VirtualPc {
    pub fn ensure_for_persona(store: &HerMindStore, persona_id: i64) -> Result<Self, String> {
        let root = store.persona_vault_dir(persona_id).join("virtual_pc");
        for sub in ["notes", "programs", "worlds", "data", "inbox"] {
            std::fs::create_dir_all(root.join(sub))
                .map_err(|e| format!("Create virtual_pc/{sub} failed: {e}"))?;
        }
        Ok(Self { root })
    }

    pub fn open_existing(root: PathBuf) -> Self {
        Self { root }
    }

    /// Strict path jail: rejects empty paths, `..`, NUL bytes, drive letters, leading slashes,
    /// and symlinks resolving outside `root`.
    pub fn resolve_jailed_path(root: &Path, rel: &str) -> Result<PathBuf, String> {
        let cleaned = rel.trim().replace('\\', "/");
        if cleaned.is_empty() || cleaned.contains('\0') {
            return Err("Invalid empty or NUL virtual path.".to_string());
        }
        if cleaned.starts_with('/') || cleaned.contains(':') {
            return Err(format!("Absolute or drive path rejected: '{rel}'"));
        }
        let mut normalized = PathBuf::new();
        for comp in Path::new(&cleaned).components() {
            match comp {
                Component::Normal(seg) => normalized.push(seg),
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(format!("Path traversal rejected: '{rel}'"));
                }
            }
        }
        if normalized.as_os_str().is_empty() {
            return Err("Path resolves to jail root.".to_string());
        }
        let full = root.join(&normalized);
        let root_canon = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
        // Walk up ancestors until the first existing directory to prevent multi-level symlink escape!
        let mut probe = full.as_path();
        while !probe.exists() {
            let Some(parent) = probe.parent() else {
                break;
            };
            probe = parent;
        }
        if probe.exists() {
            let probe_canon = std::fs::canonicalize(probe).map_err(|e| e.to_string())?;
            if !probe_canon.starts_with(&root_canon) {
                return Err(format!("Symlink/ancestor escape rejected: '{rel}'"));
            }
        }
        Ok(full)
    }

    pub fn list_virtual_files(root: &Path) -> Vec<VirtualFileEntry> {
        let mut out = Vec::new();
        for cat in ["worlds", "programs", "notes", "data", "inbox"] {
            let dir = root.join(cat);
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for ent in entries.flatten() {
                let path = ent.path();
                if !path.is_file() {
                    continue;
                }
                let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                let meta = ent.metadata().ok();
                let size_bytes = meta.as_ref().map(|m| m.len()).unwrap_or(0);
                let modified_unix = meta
                    .and_then(|m| m.modified().ok())
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_secs() as i64)
                    .unwrap_or(0);
                out.push(VirtualFileEntry {
                    rel_path: format!("{cat}/{fname}"),
                    category: cat.to_string(),
                    size_bytes,
                    modified_unix,
                });
            }
        }
        out.sort_by(|a, b| b.modified_unix.cmp(&a.modified_unix));
        out
    }
}

/// Static safety check for Virtual PC Python scripts.
pub fn validate_vpc_python_code(code: &str) -> Result<(), String> {
    let trimmed = code.trim();
    if trimmed.is_empty() {
        return Err("Empty Python script.".to_string());
    }
    if trimmed.len() > 36 * 1024 {
        return Err("Script exceeds 36 KB safety limit.".to_string());
    }
    let low = trimmed.to_ascii_lowercase();
    if low.contains("..") {
        return Err("Parent path escape ('..') rejected inside Virtual PC script.".to_string());
    }
    for call in FORBIDDEN_VPC_CALLS {
        if low.contains(call) {
            return Err(format!("Forbidden unsafe call '{call}' rejected."));
        }
    }
    for line in low.lines() {
        let t = line.trim();
        if t.starts_with('#') {
            continue;
        }
        for bad in FORBIDDEN_VPC_IMPORTS {
            let p1 = format!("import {bad}");
            let p2 = format!("from {bad} ");
            let p3 = format!("from {bad}.");
            if t == p1
                || t.starts_with(&format!("{p1} "))
                || t.starts_with(&format!("{p1},"))
                || t.starts_with(&p2)
                || t.starts_with(&p3)
            {
                return Err(format!("Forbidden network/system module '{bad}' rejected."));
            }
        }
    }
    // Reject obvious Windows drive paths (e.g., C:\ or D:/)
    let bytes = trimmed.as_bytes();
    for i in 0..bytes.len().saturating_sub(2) {
        if bytes[i].is_ascii_alphabetic()
            && bytes[i + 1] == b':'
            && (bytes[i + 2] == b'\\' || bytes[i + 2] == b'/')
        {
            return Err("Absolute host drive path rejected inside Virtual PC script.".to_string());
        }
    }
    Ok(())
}

/// Quarantined: host Python execution without an OS AppContainer/Job sandbox is disabled.
pub fn run_vpc_python_script(vpc_root: &Path, rel_path: &str) -> Result<(i32, String, String), String> {
    let full = VirtualPc::resolve_jailed_path(vpc_root, rel_path)?;
    let code = std::fs::read_to_string(&full).map_err(|e| format!("Read script failed: {e}"))?;
    validate_vpc_python_code(&code)?;
    Err("Virtual PC host Python execution is disabled for security (requires OS-level sandboxing).".to_string())
}

#[allow(dead_code)]
fn _unused_vpc_python_runner_placeholder(vpc_root: &Path, full: &Path) -> Result<(i32, String, String), String> {
    let py = tools::preferred_python_command();
    let mut cmd = Command::new(&py);
    cmd.arg(&full)
        .current_dir(vpc_root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Spawn Python '{py}' failed: {e}"))?;

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let out_h = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut s) = stdout_pipe {
            let _ = s.by_ref().take(MAX_STDOUT_STDERR_BYTES as u64).read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).into_owned()
    });
    let err_h = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut s) = stderr_pipe {
            let _ = s.by_ref().take(MAX_STDOUT_STDERR_BYTES as u64).read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).into_owned()
    });

    let start = Instant::now();
    let timeout = Duration::from_secs(PROGRAM_TIMEOUT_SECS);
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    timed_out = true;
                    break None;
                }
                std::thread::sleep(Duration::from_millis(30));
            }
            Err(_) => break None,
        }
    };
    let out = out_h.join().unwrap_or_default();
    let err = err_h.join().unwrap_or_default();
    if timed_out {
        return Err(format!("Program timed out after {PROGRAM_TIMEOUT_SECS}s."));
    }
    let code_i32 = status.and_then(|s| s.code()).unwrap_or(-1);
    Ok((code_i32, out, err))
}

/// Era-aware Virtual Network Gateway: logs every search to `her_logs` (`category = "Net"`)
/// and filters out post-`anchor_year` hits for historical personas.
pub async fn virtual_network_search(
    store: &HerMindStore,
    persona: &PersonaRow,
    query: &str,
    max_hits: usize,
) -> Vec<web::SearchResult> {
    let web_client = web::build_client();
    let eff_q = if let Some(y) = persona.anchor_year {
        format!("{query} {y}")
    } else {
        query.to_string()
    };
    let raw = web::search_web(&web_client, &eff_q, max_hits)
        .await
        .unwrap_or_default();
    let filtered: Vec<web::SearchResult> = raw
        .into_iter()
        .filter(|h| passes_world_event_cutoff(&h.snippet, persona.anchor_year))
        .collect();
    let _ = store.append_log(
        persona.id,
        "Net",
        &format!(
            "VirtualNet query '{}' -> {} era-valid hit(s) [cutoff: {}]",
            eff_q,
            filtered.len(),
            persona
                .anchor_year
                .map(|y| y.to_string())
                .unwrap_or_else(|| "live".into())
        ),
        &serde_json::json!({ "ts": now_unix_secs() }).to_string(),
    );
    filtered
}

fn slugify(raw: &str) -> String {
    let s: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    let t = s.trim_matches('_');
    let clipped: String = t.chars().take(32).collect();
    if clipped.is_empty() {
        format!("item_{}", now_unix_secs())
    } else {
        clipped
    }
}

fn strip_code_fences(raw: &str) -> String {
    let t = raw.trim();
    if let Some(after_open) = t.strip_prefix("```") {
        let after_lang = after_open
            .find('\n')
            .map(|i| &after_open[i + 1..])
            .unwrap_or(after_open);
        if let Some(end) = after_lang.rfind("```") {
            return after_lang[..end].trim().to_string();
        }
        return after_lang.trim().to_string();
    }
    t.to_string()
}

fn infer_playground_kind(task: &str) -> PlaygroundActionKind {
    let low = task.to_ascii_lowercase();
    if ["3d", "three.js", "threejs", "world", "scene", "planet", "globe", "html", "canvas", "visual", "shader", "map"]
        .iter()
        .any(|k| low.contains(k))
    {
        PlaygroundActionKind::Build3dWorld
    } else if ["script", "python", "program", "tool", "parse", "calc", "simulate", "analyze", "chart", "code"]
        .iter()
        .any(|k| low.contains(k))
    {
        PlaygroundActionKind::WriteProgram
    } else {
        PlaygroundActionKind::ResearchNote
    }
}

fn wrap_fallback_3d_html(title: &str, generated_body: &str) -> String {
    let low = generated_body.to_ascii_lowercase();
    if low.contains("<!doctype html") || low.contains("<html") {
        return generated_body.to_string();
    }
    format!(
        r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{title}</title>
<style>
  html, body {{ margin:0; padding:0; width:100%; height:100%; background:#060912; color:#dce6f8; font-family:system-ui,sans-serif; overflow:hidden; }}
  #hud {{ position:fixed; top:14px; left:16px; z-index:10; background:rgba(10,14,26,0.78); padding:8px 14px; border:1px solid #2b3854; border-radius:8px; font-size:13px; }}
  canvas {{ display:block; width:100%; height:100%; cursor:grab; }}
  canvas:active {{ cursor:grabbing; }}
</style>
</head>
<body>
<div id="hud"><strong>{title}</strong> — Drag to orbit · Scroll to zoom (offline 3D engine)</div>
<canvas id="c"></canvas>
<script>
const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');
let W=0, H=0, yaw=0.6, pitch=0.35, zoom=1.0, drag=false, lx=0, ly=0;
function resize(){{ W=canvas.width=innerWidth; H=canvas.height=innerHeight; }}
addEventListener('resize', resize); resize();
canvas.onmousedown=e=>{{ drag=true; lx=e.clientX; ly=e.clientY; }};
addEventListener('mouseup', ()=>drag=false);
addEventListener('mousemove', e=>{{ if(!drag)return; yaw+=(e.clientX-lx)*0.008; pitch=Math.max(-1.3,Math.min(1.3,pitch+(e.clientY-ly)*0.008)); lx=e.clientX; ly=e.clientY; }});
canvas.onwheel=e=>{{ zoom=Math.max(0.4,Math.min(3.5,zoom*(e.deltaY>0?0.92:1.08))); }};
const pts=[];
for(let i=0;i<280;i++){{
  const a=i*0.39, r=0.35+((i*17)%100)/100*1.45, y=Math.sin(i*0.21)*0.85;
  pts.push([Math.cos(a)*r, y, Math.sin(a)*r, 180+(i*13)%70]);
}}
function proj(x,y,z){{
  const cy=Math.cos(yaw), sy=Math.sin(yaw), cx=Math.cos(pitch), sx=Math.sin(pitch);
  let x1=x*cy-z*sy, z1=x*sy+z*cy;
  let y2=y*cx-z1*sx, z2=y*sx+z1*cx+4.2;
  const f=Math.min(W,H)*0.68*zoom/Math.max(0.4,z2);
  return [W/2+x1*f, H/2-y2*f, z2, f];
}}
let t=0;
function frame(){{
  t+=0.008; yaw+=drag?0:0.0025;
  ctx.fillStyle='#060912'; ctx.fillRect(0,0,W,H);
  const grid=[];
  for(let g=-2;g<=2;g+=0.5){{
    const a=proj(g,-1,-2), b=proj(g,-1,2), c=proj(-2,-1,g), d=proj(2,-1,g);
    ctx.strokeStyle='rgba(70,115,190,0.22)'; ctx.beginPath(); ctx.moveTo(a[0],a[1]); ctx.lineTo(b[0],b[1]); ctx.moveTo(c[0],c[1]); ctx.lineTo(d[0],d[1]); ctx.stroke();
  }}
  for(const [x,y,z,h] of pts){{
    const p=proj(x,y+Math.sin(t*2+x*2)*0.08,z);
    const sz=Math.max(1.2,p[3]*0.018);
    ctx.fillStyle=`hsla(${{h}},85%,68%,${{Math.max(0.18,1-p[2]/8)}})`;
    ctx.beginPath(); ctx.arc(p[0],p[1],sz,0,Math.PI*2); ctx.fill();
  }}
  requestAnimationFrame(frame);
}}
frame();
</script>
</body>
</html>"##,
        title = title.replace('<', "&lt;").replace('>', "&gt;")
    )
}

/// Dual-Hat Virtual PC Executor:
/// Hat 1 (Persona LoRA ON) states intent & researches via Virtual Network.
/// Hat 2 (Clean Coder, LoRA scale = 0.0) writes & self-repairs code or 3D HTML scenes.
pub async fn execute_playground_action(
    store: &HerMindStore,
    persona_id: i64,
    host: &str,
    port: u16,
    user_task: Option<&str>,
) -> Result<PlaygroundActionResult, String> {
    let persona = store
        .get_persona(persona_id)?
        .ok_or_else(|| "Persona not found".to_string())?;
    let vpc = VirtualPc::ensure_for_persona(store, persona_id)?;
    let mains = store.list_main_memory(persona_id).unwrap_or_default();
    let client = build_llm_client(90);

    // Determine task from explicit prompt or persona's own curiosity
    let task_text = if let Some(t) = user_task.map(str::trim).filter(|s| !s.is_empty()) {
        t.to_string()
    } else {
        set_hat_lora_scale(&client, host, port, &persona, false).await;
        let z1 = zone1_diegetic_identity(&persona, &mains);
        let (_, idea) = free_text_llm_call(
            &client,
            host,
            port,
            &z1,
            "I'm alone at my desk on my computer. In one short sentence, name ONE concrete thing I want to research, write a small Python program for, or build as an interactive 3D HTML scene right now.",
            false,
            0.75,
            80,
        )
        .await
        .unwrap_or((None, "Write a Python note organizer for my files.".to_string()));
        idea.trim().to_string()
    };

    let kind = infer_playground_kind(&task_text);
    let slug = slugify(&task_text);
    let mut console_log = String::new();

    // Virtual Network lookup for grounding
    let hits = virtual_network_search(store, &persona, &task_text, 3).await;
    let net_ctx = hits
        .iter()
        .map(|h| format!("- {} ({}): {}", h.title, h.url, h.snippet.chars().take(240).collect::<String>()))
        .collect::<Vec<_>>()
        .join("\n");

    let result = match kind {
        PlaygroundActionKind::ResearchNote => {
            set_hat_lora_scale(&client, host, port, &persona, false).await;
            let z1 = zone1_diegetic_identity(&persona, &mains);
            let (_, note_body) = free_text_llm_call(
                &client,
                host,
                port,
                &z1,
                &format!(
                    "Write a crisp private journal/research note in my own voice about: {task_text}\nNotes gathered:\n{net_ctx}"
                ),
                false,
                0.65,
                320,
            )
            .await?;
            let rel = format!("notes/{slug}.md");
            let full = VirtualPc::resolve_jailed_path(&vpc.root, &rel)?;
            std::fs::write(&full, format!("# {task_text}\n\n{}\n", note_body.trim()))
                .map_err(|e| e.to_string())?;
            console_log.push_str(&format!("Saved research note -> {rel} ({} bytes)", note_body.len()));
            PlaygroundActionResult {
                kind,
                title: task_text.clone(),
                created_rel_path: Some(rel),
                console_output: console_log,
                persona_note: note_body,
            }
        }
        PlaygroundActionKind::WriteProgram => {
            // Hat 2: Clean Coder Mode (`lora_scale = 0.0`, low temp, zero thinking)
            set_hat_lora_scale(&client, host, port, &persona, true).await;
            let coder_sys = "You are a concise expert Python 3 developer. Output ONLY raw runnable Python code with NO markdown explanation. Only use safe stdlib modules (math, statistics, json, csv, re, datetime, collections, itertools, random, pathlib relative inside ./). NEVER import subprocess, socket, http, urllib, requests, shutil, ctypes, or winreg.";
            let mut last_err = String::new();
            let rel = format!("programs/{slug}.py");
            let full = VirtualPc::resolve_jailed_path(&vpc.root, &rel)?;
            let mut passed = false;

            for attempt in 1..=3usize {
                let prompt = if attempt == 1 {
                    format!("Task: {task_text}\nContext:\n{net_ctx}\nWrite clean self-contained Python printing concise useful output.")
                } else {
                    format!("Fix the previous Python error for task '{task_text}':\n{last_err}\nOutput ONLY corrected raw Python code.")
                };
                let (_, raw_code) =
                    free_text_llm_call(&client, host, port, coder_sys, &prompt, false, 0.18, 520)
                        .await?;
                let code = strip_code_fences(&raw_code);
                if let Err(v_err) = validate_vpc_python_code(&code) {
                    last_err = v_err;
                    console_log.push_str(&format!("[Attempt {attempt} rejected] {last_err}\n"));
                    continue;
                }
                std::fs::write(&full, code.as_bytes()).map_err(|e| e.to_string())?;
                match run_vpc_python_script(&vpc.root, &rel) {
                    Ok((0, out, _)) => {
                        console_log.push_str(&format!("[Attempt {attempt} OK -> {rel}]\n{out}"));
                        passed = true;
                        break;
                    }
                    Ok((ec, out, err)) => {
                        last_err = format!("Exit {ec}\nstderr: {err}\nstdout: {out}");
                        console_log.push_str(&format!("[Attempt {attempt} failed exit {ec}] {err}\n"));
                    }
                    Err(e) => {
                        last_err = e;
                        console_log.push_str(&format!("[Attempt {attempt} runtime err] {last_err}\n"));
                    }
                }
            }
            // Restore Persona Hat
            set_hat_lora_scale(&client, host, port, &persona, false).await;
            let status_note = if passed {
                format!("Built and ran {rel}.")
            } else {
                format!("Drafted {rel} with unresolved errors: {last_err}")
            };
            PlaygroundActionResult {
                kind,
                title: task_text.clone(),
                created_rel_path: Some(rel),
                console_output: console_log,
                persona_note: status_note,
            }
        }
        PlaygroundActionKind::Build3dWorld => {
            // Hat 2: Clean Coder Mode (`lora_scale = 0.0`)
            set_hat_lora_scale(&client, host, port, &persona, true).await;
            let coder_sys = "You are a WebGL/Three.js creative coder. Output ONLY one complete self-contained HTML5 document (<!DOCTYPE html>...) featuring an interactive 3D orbitable scene using pure Canvas 3D projection (so it works 100% offline with zero broken CDN links), dark moody lighting, mouse drag-to-orbit, scroll-to-zoom, and clean HUD title. NO markdown commentary.";
            let (_, raw_html) = free_text_llm_call(
                &client,
                host,
                port,
                coder_sys,
                &format!("Build an interactive 3D HTML scene for: {task_text}\nNotes:\n{net_ctx}"),
                false,
                0.22,
                920,
            )
            .await
            .unwrap_or((None, String::new()));
            let stripped = strip_code_fences(&raw_html);
            let final_html = wrap_fallback_3d_html(&task_text, &stripped);
            let rel = format!("worlds/{slug}.html");
            let full = VirtualPc::resolve_jailed_path(&vpc.root, &rel)?;
            std::fs::write(&full, final_html.as_bytes()).map_err(|e| e.to_string())?;
            let note_rel = format!("notes/{slug}_world.md");
            if let Ok(nf) = VirtualPc::resolve_jailed_path(&vpc.root, &note_rel) {
                let _ = std::fs::write(
                    &nf,
                    format!("# 3D World: {task_text}\n\nSaved interactive scene to `{rel}`.\n"),
                );
            }
            // Restore Persona Hat
            set_hat_lora_scale(&client, host, port, &persona, false).await;
            console_log.push_str(&format!(
                "Built interactive 3D/Web world -> {rel} ({} bytes). Click 'Open 3D World' to view.",
                final_html.len()
            ));
            PlaygroundActionResult {
                kind,
                title: task_text.clone(),
                created_rel_path: Some(rel),
                console_output: console_log,
                persona_note: format!("Built 3D scene '{task_text}'."),
            }
        }
    };

    let _ = store.append_log(
        persona_id,
        "Playground",
        &format!(
            "{:?}: {} -> {}",
            result.kind,
            result.title,
            result.created_rel_path.as_deref().unwrap_or("(none)")
        ),
        &serde_json::json!({ "ts": now_unix_secs() }).to_string(),
    );
    Ok(result)
}

/// Lightweight loopback HTTP server (`127.0.0.1:0`) serving ONLY jailed files inside a persona's
/// `virtual_pc/` directory so 3D/HTML worlds open cleanly in any browser.
pub struct PlaygroundWorldServer {
    pub port: u16,
    stop: Arc<AtomicBool>,
    root: Arc<parking_lot::Mutex<PathBuf>>,
}

impl PlaygroundWorldServer {
    pub fn start(initial_root: PathBuf) -> Result<Self, String> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .map_err(|e| format!("World server bind failed: {e}"))?;
        let port = listener
            .local_addr()
            .map_err(|e| e.to_string())?
            .port();
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("World server nonblock failed: {e}"))?;

        let stop = Arc::new(AtomicBool::new(false));
        let root = Arc::new(parking_lot::Mutex::new(initial_root));
        let stop_bg = Arc::clone(&stop);
        let root_bg = Arc::clone(&root);

        std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
                        let mut buf = [0u8; 4096];
                        let n = stream.read(&mut buf).unwrap_or(0);
                        if n == 0 {
                            continue;
                        }
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let first_line = req.lines().next().unwrap_or("");
                        let raw_path = first_line
                            .split_whitespace()
                            .nth(1)
                            .unwrap_or("/")
                            .split('?')
                            .next()
                            .unwrap_or("/");
                        let rel = raw_path.trim_start_matches('/');
                        let cur_root = root_bg.lock().clone();
                        match VirtualPc::resolve_jailed_path(&cur_root, rel) {
                            Ok(full) if full.is_file() => {
                                let body = std::fs::read(&full).unwrap_or_default();
                                let ctype = match full
                                    .extension()
                                    .and_then(|e| e.to_str())
                                    .unwrap_or("")
                                    .to_ascii_lowercase()
                                    .as_str()
                                {
                                    "html" | "htm" => "text/html; charset=utf-8",
                                    "js" | "mjs" => "application/javascript; charset=utf-8",
                                    "css" => "text/css; charset=utf-8",
                                    "json" => "application/json; charset=utf-8",
                                    "png" => "image/png",
                                    "svg" => "image/svg+xml",
                                    _ => "text/plain; charset=utf-8",
                                };
                                let hdr = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                    body.len()
                                );
                                let _ = stream.write_all(hdr.as_bytes());
                                let _ = stream.write_all(&body);
                            }
                            Ok(_) => {
                                let _ = stream.write_all(
                                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nNot Found",
                                );
                            }
                            Err(_) => {
                                let _ = stream.write_all(
                                    b"HTTP/1.1 403 Forbidden\r\nContent-Length: 9\r\nConnection: close\r\n\r\nForbidden",
                                );
                            }
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(30));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self { port, stop, root })
    }

    pub fn set_root(&self, new_root: PathBuf) {
        *self.root.lock() = new_root;
    }

    pub fn url_for(&self, rel_path: &str) -> String {
        format!("http://127.0.0.1:{}/{}", self.port, rel_path.trim_start_matches('/'))
    }
}

impl Drop for PlaygroundWorldServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
    }
}

/// Safely opens a local file or `http(s)://` URL WITHOUT passing through `cmd.exe /C start`
/// (prevents Windows shell metacharacter injection on `&`, `|`, `^`, `%VAR%`).
pub fn open_world_in_browser(url: &str) {
    let trimmed = url.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return;
    }
    #[cfg(windows)]
    {
        #[link(name = "shell32")]
        unsafe extern "system" {
            fn ShellExecuteW(
                hwnd: isize,
                lp_operation: *const u16,
                lp_file: *const u16,
                lp_parameters: *const u16,
                lp_directory: *const u16,
                n_show_cmd: i32,
            ) -> isize;
        }
        let op: Vec<u16> = "open\0".encode_utf16().collect();
        let target: Vec<u16> = trimmed.encode_utf16().chain(std::iter::once(0)).collect();
        unsafe {
            ShellExecuteW(
                0,
                op.as_ptr(),
                target.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                1, // SW_SHOWNORMAL
            );
        }
    }
    #[cfg(not(windows))]
    {
        let _ = Command::new("xdg-open").arg(trimmed).spawn();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_pc_jail_and_world_server_block_traversal() {
        let dir = std::env::temp_dir().join(format!(
            "orchord_vpc_test_{}_{}",
            std::process::id(),
            now_unix_secs()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let worlds = dir.join("worlds");
        std::fs::create_dir_all(&worlds).unwrap();
        let html_file = worlds.join("mars.html");
        std::fs::write(&html_file, b"<!DOCTYPE html><html><body>Mars 3D</body></html>").unwrap();

        assert!(VirtualPc::resolve_jailed_path(&dir, "worlds/mars.html").is_ok());
        assert!(VirtualPc::resolve_jailed_path(&dir, "../secret.txt").is_err());
        assert!(VirtualPc::resolve_jailed_path(&dir, "C:\\Windows\\system.ini").is_err());
        assert!(VirtualPc::resolve_jailed_path(&dir, "/etc/passwd").is_err());

        assert!(validate_vpc_python_code("import math\nprint(math.pi)").is_ok());
        assert!(validate_vpc_python_code("import subprocess\nsubprocess.run(['dir'])").is_err());
        assert!(validate_vpc_python_code("open('C:\\\\Windows\\\\win.ini')").is_err());

        // Start loopback HTTP server and verify 200 OK + 403 traversal block
        let srv = PlaygroundWorldServer::start(dir.clone()).unwrap();
        let ok_url = srv.url_for("worlds/mars.html");
        let resp_ok = reqwest::blocking::get(&ok_url).unwrap();
        assert_eq!(resp_ok.status().as_u16(), 200);
        assert!(resp_ok.text().unwrap().contains("Mars 3D"));

        // Send raw HTTP GET with traversal path (`..`) directly over TCP
        let mut sock = std::net::TcpStream::connect(("127.0.0.1", srv.port)).unwrap();
        sock.write_all(b"GET /../secret.txt HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").unwrap();
        let mut raw_res = String::new();
        let _ = sock.read_to_string(&mut raw_res);
        assert!(
            raw_res.contains("403 Forbidden") || raw_res.contains("404 Not Found"),
            "Expected traversal rejection, got: {raw_res}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
