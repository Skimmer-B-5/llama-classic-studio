//! 2-Egg / Midpoint-Subdivision Auto-Tuner & Stress Benchmark (`src/her/benchmark.rs`).
//!
//! Launches isolated `llama-server.exe` probes on a free ephemeral port (`127.0.0.1`)
//! to find:
//! 1. The **largest stable `n_ctx`** (or optimizes strictly for the user's explicit Target `n_ctx`).
//! 2. The **maximum stable `n_gpu_layers`** using a **2-Egg midpoint search** (`0`, `max`, `mid`...)
//!    instead of linear `0..=40` probing — automatically backing off to a lower midpoint and
//!    re-running the exact same stress prompt whenever a model self-ejects, crashes, times out,
//!    or pushes System RAM above the safety ceiling.
//! 3. The **fastest valid `(flash_attn, cache_type_k/v, n_batch/n_ubatch)` combination**
//!    (never pairing `flash_attn: Off` with quantized KV caches).
//!
//! Streams live step-by-step logs over an unbounded channel so the UI never feels stuck,
//! and exports the winning config as a reusable JSON preset (or applies it straight to active chat).

use crate::server::resolve_backend_exe;
use crate::types::{BackendKind, FlashAttnMode, KvCacheType, LocalModelInfo};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::Write;
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use sysinfo::System;
use tokio::sync::mpsc;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub const DEFAULT_STRESS_PROMPT: &str = "Write a detailed, realistic paragraph describing a bustling midnight train station in the rain, noting sounds, lights, and two travelers passing each other.";

#[derive(Debug, Clone)]
pub struct BenchmarkConfig {
    pub model: LocalModelInfo,
    pub backend_kind: BackendKind,
    pub custom_server_path: String,
    /// `None` = discover largest stable `n_ctx` from `[16384, 8192, 4096, 2048]`.
    /// `Some(ctx)` = tune specifically for that target context size.
    pub target_n_ctx: Option<u32>,
    /// System RAM safety threshold (%) — exceeding this aborts the probe and backs off.
    pub max_ram_pct: f32,
    pub stress_prompt: String,
    pub stress_predict_tokens: u32,
    pub enable_thinking: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkProbeResult {
    pub n_ctx: u32,
    pub n_gpu_layers: i32,
    pub flash_attn: FlashAttnMode,
    pub kv_type: KvCacheType,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub passed: bool,
    pub ttft_ms: u64,
    pub decode_tps: f32,
    pub prompt_tps: f32,
    pub peak_ram_pct: f32,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkPresetExport {
    pub model_name: String,
    pub model_path: String,
    pub n_ctx: u32,
    pub n_gpu_layers: i32,
    pub flash_attn: FlashAttnMode,
    pub cache_type_k: KvCacheType,
    pub cache_type_v: KvCacheType,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub decode_tps: f32,
    pub prompt_tps: f32,
    pub ttft_ms: u64,
    pub peak_ram_pct: f32,
    pub tested_at: String,
}

#[derive(Debug, Clone)]
pub enum BenchmarkEvent {
    Log(String),
    Progress { phase: String, completed: usize, total_est: usize },
    ProbeRecorded(BenchmarkProbeResult),
    Finished(Option<BenchmarkPresetExport>),
    Error(String),
}

struct KillChildGuard(Option<Child>);
impl Drop for KillChildGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// Computes the next midpoint for the 2-Egg / binary search over `[low_ok, high_unknown]`.
/// Returns `None` once the interval is exhausted.
pub fn next_egg_midpoint(low_ok: i32, high_fail_or_max: i32) -> Option<i32> {
    if high_fail_or_max <= low_ok + 1 {
        return None;
    }
    Some(low_ok + (high_fail_or_max - low_ok) / 2)
}

/// Valid `(flash_attn, kv_type, n_batch, n_ubatch)` tuples tested after finding stable `n_gpu_layers`.
/// Never pairs `flash_attn: Off` with quantized KV caches (which llama.cpp rejects for V-cache).
pub fn valid_tuning_tuples() -> Vec<(FlashAttnMode, KvCacheType, u32, u32)> {
    vec![
        (FlashAttnMode::On, KvCacheType::Q8_0, 512, 256),
        (FlashAttnMode::On, KvCacheType::Q4_0, 512, 256),
        (FlashAttnMode::On, KvCacheType::Q8_0, 256, 128),
        (FlashAttnMode::Off, KvCacheType::F16, 512, 256),
    ]
}

fn pick_free_local_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(18890)
}

fn current_ram_pct(sys: &mut Option<System>) -> f32 {
    let Some(s) = sys.as_mut() else {
        return 0.0;
    };
    s.refresh_memory();
    let total = s.total_memory().max(1) as f64;
    let used = s.used_memory() as f64;
    ((used / total) * 100.0) as f32
}

fn kv_flag(kv: KvCacheType) -> &'static str {
    match kv {
        KvCacheType::F16 => "f16",
        KvCacheType::Q8_0 => "q8_0",
        KvCacheType::Q4_0 => "q4_0",
        KvCacheType::F32 => "f32",
    }
}

fn fa_flag(fa: FlashAttnMode) -> &'static str {
    match fa {
        FlashAttnMode::Auto => "auto",
        FlashAttnMode::On => "on",
        FlashAttnMode::Off => "off",
    }
}

fn now_ts() -> String {
    chrono::Local::now().format("%H:%M:%S").to_string()
}

fn send_log(tx: &mpsc::UnboundedSender<BenchmarkEvent>, msg: impl AsRef<str>) {
    let _ = tx.send(BenchmarkEvent::Log(format!("[{}] {}", now_ts(), msg.as_ref())));
}

/// Runs ONE isolated `llama-server.exe` probe with crash, exit, and RAM-ceiling monitoring.
#[allow(clippy::too_many_arguments)]
async fn run_single_probe(
    exe: &PathBuf,
    client: &Client,
    cfg: &BenchmarkConfig,
    n_ctx: u32,
    n_gpu_layers: i32,
    flash_attn: FlashAttnMode,
    kv_type: KvCacheType,
    n_batch: u32,
    n_ubatch: u32,
    stop_flag: &AtomicBool,
    tx: &mpsc::UnboundedSender<BenchmarkEvent>,
) -> BenchmarkProbeResult {
    let port = pick_free_local_port();
    let mut sys = System::new().ok();
    let mut peak_ram = current_ram_pct(&mut sys);

    let fa_s = fa_flag(flash_attn);
    let kv_s = kv_flag(kv_type);
    let args = vec![
        "-m".to_string(),
        cfg.model.path.clone(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
        "-c".to_string(),
        n_ctx.to_string(),
        "-ngl".to_string(),
        n_gpu_layers.to_string(),
        "-fa".to_string(),
        fa_s.to_string(),
        "-ctk".to_string(),
        kv_s.to_string(),
        "-ctv".to_string(),
        kv_s.to_string(),
        "-b".to_string(),
        n_batch.to_string(),
        "-ub".to_string(),
        n_ubatch.to_string(),
        "-np".to_string(),
        "1".to_string(),
        "--jinja".to_string(),
        "--no-reasoning-preserve".to_string(),
        "--no-warmup".to_string(),
    ];

    send_log(
        tx,
        format!(
            "PROBE ctx={n_ctx} ngl={n_gpu_layers} fa={fa_s} kv={kv_s} b={n_batch}/{n_ubatch} (port {port}) | RAM {peak_ram:.1}%"
        ),
    );

    let mut cmd = Command::new(exe);
    cmd.args(&args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .stdin(Stdio::null());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return BenchmarkProbeResult {
                n_ctx,
                n_gpu_layers,
                flash_attn,
                kv_type,
                n_batch,
                n_ubatch,
                passed: false,
                ttft_ms: 0,
                decode_tps: 0.0,
                prompt_tps: 0.0,
                peak_ram_pct: peak_ram,
                reason: format!("spawn failed: {e}"),
            };
        }
    };
    let mut guard = KillChildGuard(Some(child));

    // Wait up to 45s for /health, checking process exit & RAM ceiling every 600ms
    let health_url = format!("http://127.0.0.1:{port}/health");
    let wait_start = Instant::now();
    let mut ready = false;
    while wait_start.elapsed() < Duration::from_secs(45) {
        if stop_flag.load(Ordering::Acquire) {
            return BenchmarkProbeResult {
                n_ctx,
                n_gpu_layers,
                flash_attn,
                kv_type,
                n_batch,
                n_ubatch,
                passed: false,
                ttft_ms: 0,
                decode_tps: 0.0,
                prompt_tps: 0.0,
                peak_ram_pct: peak_ram,
                reason: "cancelled".to_string(),
            };
        }
        if let Some(ref mut c) = guard.0
            && let Ok(Some(st)) = c.try_wait()
        {
            return BenchmarkProbeResult {
                n_ctx,
                n_gpu_layers,
                flash_attn,
                kv_type,
                n_batch,
                n_ubatch,
                passed: false,
                ttft_ms: 0,
                decode_tps: 0.0,
                prompt_tps: 0.0,
                peak_ram_pct: peak_ram,
                reason: format!("server exited early ({st}) — likely VRAM/RAM OOM"),
            };
        }
        let ram = current_ram_pct(&mut sys);
        if ram > peak_ram {
            peak_ram = ram;
        }
        if ram >= cfg.max_ram_pct {
            return BenchmarkProbeResult {
                n_ctx,
                n_gpu_layers,
                flash_attn,
                kv_type,
                n_batch,
                n_ubatch,
                passed: false,
                ttft_ms: 0,
                decode_tps: 0.0,
                prompt_tps: 0.0,
                peak_ram_pct: peak_ram,
                reason: format!("RAM safety ceiling hit ({ram:.1}% >= {:.0}%)", cfg.max_ram_pct),
            };
        }
        if let Ok(resp) = client
            .get(&health_url)
            .timeout(Duration::from_millis(800))
            .send()
            .await
            && resp.status().is_success()
        {
            ready = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(550)).await;
    }
    if !ready {
        return BenchmarkProbeResult {
            n_ctx,
            n_gpu_layers,
            flash_attn,
            kv_type,
            n_batch,
            n_ubatch,
            passed: false,
            ttft_ms: 0,
            decode_tps: 0.0,
            prompt_tps: 0.0,
            peak_ram_pct: peak_ram,
            reason: "load timed out (45s) — likely spilled VRAM/commit limit".to_string(),
        };
    }

    // Fire the EXACT same sample stress prompt on every probe
    let is_think = crate::summarizer::model_likely_thinks(&cfg.model.path)
        || crate::summarizer::model_likely_thinks(&cfg.model.display_name);
    let mut messages = vec![
        json!({ "role": "system", "content": "Reply directly and concisely." }),
        json!({ "role": "user", "content": cfg.stress_prompt }),
    ];
    let use_prefill = !cfg.enable_thinking && is_think;
    if use_prefill {
        messages.push(json!({ "role": "assistant", "content": "<think>\n\n</think>\n\n" }));
    }
    let mut body = json!({
        "messages": messages,
        "stream": false,
        "temperature": 0.2,
        "max_tokens": cfg.stress_predict_tokens.max(32),
        "enable_thinking": cfg.enable_thinking,
        "reasoning_budget": if cfg.enable_thinking { 64 } else { 0 },
        "chat_template_kwargs": { "enable_thinking": cfg.enable_thinking },
    });
    if use_prefill
        && let Some(m) = body.as_object_mut()
    {
        m.insert("continue_final_message".to_string(), json!(true));
        m.insert("add_generation_prompt".to_string(), json!(false));
    }

    let req_url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let gen_start = Instant::now();
    let resp_res = tokio::select! {
        res = client
            .post(&req_url)
            .timeout(Duration::from_secs(60))
            .json(&body)
            .send() => Some(res),
        _ = async {
            while !stop_flag.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        } => None,
    };
    let Some(resp_res) = resp_res else {
        return BenchmarkProbeResult {
            n_ctx,
            n_gpu_layers,
            flash_attn,
            kv_type,
            n_batch,
            n_ubatch,
            passed: false,
            ttft_ms: 0,
            decode_tps: 0.0,
            prompt_tps: 0.0,
            peak_ram_pct: peak_ram,
            reason: "cancelled".to_string(),
        };
    };
    let ram_after = current_ram_pct(&mut sys);
    if ram_after > peak_ram {
        peak_ram = ram_after;
    }

    let resp = match resp_res {
        Ok(r) => r,
        Err(e) => {
            return BenchmarkProbeResult {
                n_ctx,
                n_gpu_layers,
                flash_attn,
                kv_type,
                n_batch,
                n_ubatch,
                passed: false,
                ttft_ms: 0,
                decode_tps: 0.0,
                prompt_tps: 0.0,
                peak_ram_pct: peak_ram,
                reason: format!("stress request dropped/ejected: {e}"),
            };
        }
    };
    if !resp.status().is_success() {
        let st = resp.status();
        return BenchmarkProbeResult {
            n_ctx,
            n_gpu_layers,
            flash_attn,
            kv_type,
            n_batch,
            n_ubatch,
            passed: false,
            ttft_ms: 0,
            decode_tps: 0.0,
            prompt_tps: 0.0,
            peak_ram_pct: peak_ram,
            reason: format!("HTTP {st} during stress test"),
        };
    }

    let val: Value = match resp.json().await {
        Ok(v) => v,
        Err(e) => {
            return BenchmarkProbeResult {
                n_ctx,
                n_gpu_layers,
                flash_attn,
                kv_type,
                n_batch,
                n_ubatch,
                passed: false,
                ttft_ms: 0,
                decode_tps: 0.0,
                prompt_tps: 0.0,
                peak_ram_pct: peak_ram,
                reason: format!("JSON parse error: {e}"),
            };
        }
    };
    let total_ms = gen_start.elapsed().as_millis() as u64;
    let timings = val.get("timings");
    let decode_tps = timings
        .and_then(|t| t.get("predicted_per_second"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or_else(|| {
            let ct = val
                .get("usage")
                .and_then(|u| u.get("completion_tokens"))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            if total_ms > 0 && ct > 0.0 {
                (ct / (total_ms as f64 / 1000.0)) as f32
            } else {
                0.0
            }
        });
    let prompt_tps = timings
        .and_then(|t| t.get("prompt_per_second"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as f32;
    let ttft_ms = timings
        .and_then(|t| t.get("prompt_ms"))
        .and_then(|v| v.as_f64())
        .map(|v| v as u64)
        .unwrap_or(total_ms / 4);

    if ram_after >= cfg.max_ram_pct {
        return BenchmarkProbeResult {
            n_ctx,
            n_gpu_layers,
            flash_attn,
            kv_type,
            n_batch,
            n_ubatch,
            passed: false,
            ttft_ms,
            decode_tps,
            prompt_tps,
            peak_ram_pct: peak_ram,
            reason: format!("post-gen RAM spike ({ram_after:.1}% >= {:.0}%)", cfg.max_ram_pct),
        };
    }

    BenchmarkProbeResult {
        n_ctx,
        n_gpu_layers,
        flash_attn,
        kv_type,
        n_batch,
        n_ubatch,
        passed: decode_tps > 0.1,
        ttft_ms,
        decode_tps,
        prompt_tps,
        peak_ram_pct: peak_ram,
        reason: "ok".to_string(),
    }
}

/// Spawns the full 2-Egg Auto-Tuner benchmark on the Tokio runtime.
pub fn spawn_benchmark_job(
    rt: &tokio::runtime::Runtime,
    cfg: BenchmarkConfig,
    stop_flag: Arc<AtomicBool>,
    tx: mpsc::UnboundedSender<BenchmarkEvent>,
) -> tokio::task::AbortHandle {
    rt.spawn(async move {
        let Some(exe) = resolve_backend_exe(cfg.backend_kind, &cfg.custom_server_path) else {
            let _ = tx.send(BenchmarkEvent::Error(
                "Could not locate llama-server.exe for the selected backend.".to_string(),
            ));
            return;
        };
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .build()
            .unwrap_or_else(|_| Client::new());

        let max_layers = cfg.model.gguf.block_count.max(8) as i32;
        let ctx_tiers: Vec<u32> = match cfg.target_n_ctx {
            Some(explicit) if explicit >= 512 => vec![explicit],
            _ => vec![16384, 8192, 4096, 2048],
        };

        send_log(
            &tx,
            format!(
                "Starting 2-Egg Auto-Tuner on '{}' ({} layers) | ctx tiers: {:?} | RAM cap: {:.0}%",
                cfg.model.display_name, max_layers, ctx_tiers, cfg.max_ram_pct
            ),
        );

        let mut completed = 0usize;
        let total_est = 12usize;
        let mut winning_ctx: Option<u32> = None;
        let mut best_for_ctx: Option<BenchmarkProbeResult> = None;

        // Phase 1: Largest stable n_ctx + 2-Egg midpoint search for max stable n_gpu_layers
        for ctx in &ctx_tiers {
            if stop_flag.load(Ordering::Acquire) {
                send_log(&tx, "Benchmark cancelled by user.");
                let _ = tx.send(BenchmarkEvent::Finished(None));
                return;
            }
            let _ = tx.send(BenchmarkEvent::Progress {
                phase: format!("Testing ctx={ctx} (2-Egg layer search)"),
                completed,
                total_est,
            });

            // 1a. Egg 1: test floor (0 layers) and ceiling (all layers)
            let p_zero = run_single_probe(
                &exe,
                &client,
                &cfg,
                *ctx,
                0,
                FlashAttnMode::On,
                KvCacheType::Q8_0,
                512,
                256,
                &stop_flag,
                &tx,
            )
            .await;
            completed += 1;
            log_probe_outcome(&tx, &p_zero);
            let _ = tx.send(BenchmarkEvent::ProbeRecorded(p_zero.clone()));
            if !p_zero.passed {
                send_log(&tx, format!("ctx={ctx} failed even at ngl=0 ({}) — dropping to lower ctx tier.", p_zero.reason));
                continue;
            }

            let mut best = p_zero.clone();
            let mut low_ok = 0i32;
            let mut high_fail: Option<i32> = None;

            let p_max = run_single_probe(
                &exe,
                &client,
                &cfg,
                *ctx,
                max_layers,
                FlashAttnMode::On,
                KvCacheType::Q8_0,
                512,
                256,
                &stop_flag,
                &tx,
            )
            .await;
            completed += 1;
            log_probe_outcome(&tx, &p_max);
            let _ = tx.send(BenchmarkEvent::ProbeRecorded(p_max.clone()));
            if p_max.passed {
                low_ok = max_layers;
                if p_max.decode_tps >= best.decode_tps {
                    best = p_max;
                }
            } else {
                send_log(
                    &tx,
                    format!("Self-eject / limit hit at ngl={max_layers} ({}) — running 2-Egg midpoint search.", p_max.reason),
                );
                high_fail = Some(max_layers);
            }

            // 1b. Egg 2: Midpoint subdivision between low_ok and high_fail (max ~6 steps)
            let mut steps = 0usize;
            while let Some(hi) = high_fail
                && let Some(mid) = next_egg_midpoint(low_ok, hi)
                && steps < 6
            {
                if stop_flag.load(Ordering::Acquire) {
                    send_log(&tx, "Benchmark cancelled by user.");
                    let _ = tx.send(BenchmarkEvent::Finished(None));
                    return;
                }
                steps += 1;
                let pm = run_single_probe(
                    &exe,
                    &client,
                    &cfg,
                    *ctx,
                    mid,
                    FlashAttnMode::On,
                    KvCacheType::Q8_0,
                    512,
                    256,
                    &stop_flag,
                    &tx,
                )
                .await;
                completed += 1;
                log_probe_outcome(&tx, &pm);
                let _ = tx.send(BenchmarkEvent::ProbeRecorded(pm.clone()));
                if pm.passed {
                    low_ok = mid;
                    if pm.decode_tps >= best.decode_tps {
                        best = pm;
                    }
                } else {
                    send_log(&tx, format!("Retrying lower midpoint with same stress prompt ({}).", pm.reason));
                    high_fail = Some(mid);
                }
            }

            if low_ok == 0 && max_layers > 0 && ctx_tiers.len() > 1 && *ctx > 4096 {
                send_log(
                    &tx,
                    format!("ctx={ctx} fell back to pure CPU (ngl=0) — trying smaller ctx for GPU offload."),
                );
                if winning_ctx.is_none() {
                    winning_ctx = Some(*ctx);
                    best_for_ctx = Some(best);
                }
                continue;
            }
            winning_ctx = Some(*ctx);
            best_for_ctx = Some(best);
            send_log(&tx, format!("LOCKED ctx={ctx} with stable max ngl={low_ok}."));
            break;
        }

        let (Some(win_ctx), Some(mut winner)) = (winning_ctx, best_for_ctx) else {
            send_log(&tx, "No stable configuration found within RAM ceiling.");
            let _ = tx.send(BenchmarkEvent::Finished(None));
            return;
        };

        // Phase 2: Sweep valid (flash_attn, kv, n_batch/n_ubatch) tuples for fastest tok/s
        for (fa, kv, nb, nub) in valid_tuning_tuples() {
            if stop_flag.load(Ordering::Acquire) {
                break;
            }
            if fa == winner.flash_attn
                && kv == winner.kv_type
                && nb == winner.n_batch
                && nub == winner.n_ubatch
            {
                continue; // already measured
            }
            let _ = tx.send(BenchmarkEvent::Progress {
                phase: format!("Speed tuning ctx={win_ctx} ngl={} fa={:?} kv={:?}", winner.n_gpu_layers, fa, kv),
                completed,
                total_est: total_est.max(completed + 1),
            });
            let pr = run_single_probe(
                &exe,
                &client,
                &cfg,
                win_ctx,
                winner.n_gpu_layers,
                fa,
                kv,
                nb,
                nub,
                &stop_flag,
                &tx,
            )
            .await;
            completed += 1;
            log_probe_outcome(&tx, &pr);
            let _ = tx.send(BenchmarkEvent::ProbeRecorded(pr.clone()));
            if pr.passed && pr.decode_tps > winner.decode_tps {
                winner = pr;
            }
        }

        let preset = BenchmarkPresetExport {
            model_name: cfg.model.display_name.clone(),
            model_path: cfg.model.path.clone(),
            n_ctx: winner.n_ctx,
            n_gpu_layers: winner.n_gpu_layers,
            flash_attn: winner.flash_attn,
            cache_type_k: winner.kv_type,
            cache_type_v: winner.kv_type,
            n_batch: winner.n_batch,
            n_ubatch: winner.n_ubatch,
            decode_tps: winner.decode_tps,
            prompt_tps: winner.prompt_tps,
            ttft_ms: winner.ttft_ms,
            peak_ram_pct: winner.peak_ram_pct,
            tested_at: chrono::Local::now().to_rfc3339(),
        };
        send_log(
            &tx,
            format!(
                "WINNER: ctx={} | ngl={} | fa={} | kv={} | b={}/{} | {:.1} tok/s | TTFT {}ms | peak RAM {:.1}%",
                preset.n_ctx,
                preset.n_gpu_layers,
                fa_flag(preset.flash_attn),
                kv_flag(preset.cache_type_k),
                preset.n_batch,
                preset.n_ubatch,
                preset.decode_tps,
                preset.ttft_ms,
                preset.peak_ram_pct
            ),
        );
        let _ = tx.send(BenchmarkEvent::Finished(Some(preset)));
    })
    .abort_handle()
}

fn log_probe_outcome(tx: &mpsc::UnboundedSender<BenchmarkEvent>, r: &BenchmarkProbeResult) {
    if r.passed {
        send_log(
            tx,
            format!(
                "  PASS -> {:.1} tok/s (prompt {:.1} tok/s, TTFT {}ms, peak RAM {:.1}%)",
                r.decode_tps, r.prompt_tps, r.ttft_ms, r.peak_ram_pct
            ),
        );
    } else {
        send_log(tx, format!("  FAIL/BACKOFF -> {} (peak RAM {:.1}%)", r.reason, r.peak_ram_pct));
    }
}

pub fn export_preset_json(preset: &BenchmarkPresetExport, path: &std::path::Path) -> Result<(), String> {
    let bytes = serde_json::to_vec_pretty(preset).map_err(|e| e.to_string())?;
    let mut f = std::fs::File::create(path).map_err(|e| e.to_string())?;
    f.write_all(&bytes).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn egg_midpoint_subdivision_converges_cleanly() {
        assert_eq!(next_egg_midpoint(0, 40), Some(20));
        assert_eq!(next_egg_midpoint(20, 40), Some(30));
        assert_eq!(next_egg_midpoint(20, 30), Some(25));
        assert_eq!(next_egg_midpoint(20, 21), None);
        assert_eq!(next_egg_midpoint(10, 10), None);
    }

    #[test]
    fn valid_tuning_tuples_never_pair_fa_off_with_quantized_kv() {
        for (fa, kv, b, ub) in valid_tuning_tuples() {
            if fa == FlashAttnMode::Off {
                assert_eq!(kv, KvCacheType::F16);
            }
            assert!(b >= ub);
        }
    }
}
