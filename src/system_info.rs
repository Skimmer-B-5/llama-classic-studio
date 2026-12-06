use crate::types::SystemTelemetry;
use std::os::windows::process::CommandExt;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn query_nvidia_smi() -> Option<(String, f32, f32)> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.used,memory.total",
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
    Some((name, used, total))
}

pub fn spawn_telemetry_poller(state: Arc<Mutex<SystemTelemetry>>) {
    std::thread::spawn(move || {
        let Ok(mut sys) = System::new_all() else {
            return;
        };
        let pid = Pid::from_u32(std::process::id());
        let mut tick = 0u32;
        let mut cached_gpu = query_nvidia_smi();

        loop {
            sys.refresh_memory();
            sys.refresh_cpu_usage();
            sys.refresh_processes_specifics(
                ProcessesToUpdate::Some(&[pid]),
                true,
                ProcessRefreshKind::nothing().with_memory(),
            );

            // Poll nvidia-smi every 2 ticks (~3 seconds) to stay very lightweight.
            if tick % 2 == 0 {
                if let Some(gpu) = query_nvidia_smi() {
                    cached_gpu = Some(gpu);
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
                if let Some((name, used, total)) = &cached_gpu {
                    guard.gpu_name = name.clone();
                    guard.vram_used_mb = *used;
                    guard.vram_total_mb = *total;
                }
            }

            std::thread::sleep(Duration::from_millis(1500));
        }
    });
}
