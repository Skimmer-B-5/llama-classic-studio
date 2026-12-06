use crate::types::SystemTelemetry;
use std::os::windows::process::CommandExt;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn query_nvidia_smi() -> Option<(String, f32, f32, Option<f32>)> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let first_line = text.lines().next()?.trim();
    let parts: Vec<&str> = first_line.split(',').map(str::trim).collect();
    if parts.len() < 3 {
        return None;
    }
    let name = parts[0].to_string();
    let used = parts[1].parse::<f32>().ok()?;
    let total = parts[2].parse::<f32>().ok()?;
    let util = parts
        .get(3)
        .and_then(|s| s.parse::<f32>().ok())
        .map(|v| v.clamp(0.0, 100.0));
    Some((name, used, total, util))
}

fn query_windows_gpu_util() -> Option<f32> {
    let out = Command::new("typeperf")
        .args([r"\GPU Engine(*engtype_3D)\Utilization Percentage", "-sc", "1"])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let data_line = text
        .lines()
        .rev()
        .find(|l| {
            let t = l.trim();
            t.starts_with('"') && t.contains(',') && !t.contains("PDH-CSV")
        })?;
    let mut sum = 0.0f32;
    let mut found = false;
    for cell in data_line.split(',').skip(1) {
        let trimmed = cell.trim().trim_matches('"');
        if let Ok(v) = trimmed.parse::<f32>()
            && v.is_finite()
        {
            sum += v.max(0.0);
            found = true;
        }
    }
    found.then_some(sum.clamp(0.0, 100.0))
}

pub fn spawn_telemetry_poller(state: Arc<Mutex<SystemTelemetry>>) {
    std::thread::spawn(move || {
        let Ok(mut sys) = System::new_all() else {
            return;
        };
        let pid = Pid::from_u32(std::process::id());
        let mut tick = 0u32;
        let mut has_nvidia = true;
        let mut cached_gpu = query_nvidia_smi();
        if cached_gpu.is_none() {
            has_nvidia = false;
        }
        let mut cached_win_gpu_util = if has_nvidia {
            None
        } else {
            query_windows_gpu_util()
        };

        loop {
            sys.refresh_memory();
            sys.refresh_cpu_usage();
            sys.refresh_processes_specifics(
                ProcessesToUpdate::Some(&[pid]),
                true,
                ProcessRefreshKind::nothing().with_memory(),
            );

            // Poll GPU every 2 ticks (~3s) via nvidia-smi, or typeperf fallback on non-NVIDIA hosts every 3 ticks.
            if has_nvidia && tick % 2 == 0 {
                if let Some(gpu) = query_nvidia_smi() {
                    cached_gpu = Some(gpu);
                }
            } else if !has_nvidia && tick % 3 == 0 {
                if let Some(util) = query_windows_gpu_util() {
                    cached_win_gpu_util = Some(util);
                }
            }
            tick = tick.wrapping_add(1);

            let ram_total_gb = (sys.total_memory() as f32) / (1024.0 * 1024.0 * 1024.0);
            let ram_used_gb = (sys.used_memory() as f32) / (1024.0 * 1024.0 * 1024.0);
            let app_ram_mb = sys
                .process(pid)
                .map(|p| (p.memory() as f32) / (1024.0 * 1024.0))
                .unwrap_or(0.0);
            let cpu_percent = sys.global_cpu_usage();

            if let Ok(mut guard) = state.lock() {
                guard.ram_total_gb = ram_total_gb;
                guard.ram_used_gb = ram_used_gb;
                guard.app_ram_mb = app_ram_mb;
                guard.cpu_percent = cpu_percent;
                if let Some((name, used, total, util)) = &cached_gpu {
                    guard.gpu_name = name.clone();
                    guard.vram_used_mb = *used;
                    guard.vram_total_mb = *total;
                    guard.gpu_load_percent = *util;
                } else if cached_win_gpu_util.is_some() {
                    guard.gpu_load_percent = cached_win_gpu_util;
                }
            }

            std::thread::sleep(Duration::from_millis(1500));
        }
    });
}
