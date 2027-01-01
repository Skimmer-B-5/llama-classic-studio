use crate::types::SystemTelemetry;
use std::os::windows::process::CommandExt;
use std::process::Command;
use parking_lot::Mutex;
use std::sync::Arc;
use std::time::Duration;
use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn query_nvml(nvml: &nvml_wrapper::Nvml) -> Option<(String, f32, f32, Option<f32>)> {
    let dev = nvml.device_by_index(0).ok()?;
    let name = dev.name().unwrap_or_else(|_| "NVIDIA GPU".to_string());
    let mem = dev.memory_info().ok()?;
    let used_mb = (mem.used as f32) / (1024.0 * 1024.0);
    let total_mb = (mem.total as f32) / (1024.0 * 1024.0);
    let util = dev
        .utilization_rates()
        .ok()
        .map(|u| (u.gpu as f32).clamp(0.0, 100.0));
    Some((name, used_mb, total_mb, util))
}

fn parse_nvidia_smi_output(text: &str) -> Option<(String, f32, f32, Option<f32>)> {
    let first_line = text.lines().next()?.trim();
    if first_line.is_empty() {
        return None;
    }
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

fn system32_tool(name: &str) -> std::path::PathBuf {
    let windir = std::env::var_os("WINDIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Windows"));
    windir.join("System32").join(name)
}

fn run_cmd_with_timeout(exe: &std::path::Path, args: &[&str], timeout: Duration) -> Option<String> {
    if !exe.exists() {
        return None;
    }
    let mut child = Command::new(exe)
        .args(args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .ok()?;
    let start = std::time::Instant::now();
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            if !status.success() {
                return None;
            }
            let mut out = String::new();
            if let Some(mut stdout) = child.stdout.take() {
                use std::io::Read;
                let _ = stdout.read_to_string(&mut out);
            }
            return Some(out);
        }
        if start.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

fn query_nvidia_smi() -> Option<(String, f32, f32, Option<f32>)> {
    let s32 = system32_tool("nvidia-smi.exe");
    let exe = if s32.exists() {
        s32
    } else if let Some(pf) = std::env::var_os("ProgramFiles") {
        std::path::PathBuf::from(pf)
            .join("NVIDIA Corporation")
            .join("NVSMI")
            .join("nvidia-smi.exe")
    } else {
        return None;
    };
    let text = run_cmd_with_timeout(
        &exe,
        &[
            "--query-gpu=name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        Duration::from_secs(3),
    )?;
    parse_nvidia_smi_output(&text)
}

fn parse_typeperf_gpu_util(text: &str) -> Option<f32> {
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

fn query_windows_gpu_util() -> Option<f32> {
    let exe = system32_tool("typeperf.exe");
    let text = run_cmd_with_timeout(
        &exe,
        &[r"\GPU Engine(*engtype_3D)\Utilization Percentage", "-sc", "1"],
        Duration::from_secs(4),
    )?;
    parse_typeperf_gpu_util(&text)
}

/// Probes total GPU VRAM (in MB) synchronously once for startup configuration.
pub fn probe_gpu_vram_mb() -> (Option<String>, f32) {
    if let Ok(nvml) = nvml_wrapper::Nvml::init()
        && let Some((name, _used, total, _util)) = query_nvml(&nvml)
    {
        return (Some(name), total);
    }
    if let Some((name, _used, total, _util)) = query_nvidia_smi() {
        return (Some(name), total);
    }
    (None, 0.0)
}

pub fn spawn_telemetry_poller(state: Arc<Mutex<SystemTelemetry>>) {
    std::thread::spawn(move || {
        let Ok(mut sys) = System::new_all() else {
            return;
        };
        let pid = Pid::from_u32(std::process::id());
        let mut tick = 0u32;
        let nvml = nvml_wrapper::Nvml::init().ok();
        let mut has_nvml = nvml.as_ref().and_then(query_nvml).is_some();
        let mut has_nvidia_smi = !has_nvml && query_nvidia_smi().is_some();
        let mut cached_gpu = if has_nvml {
            nvml.as_ref().and_then(query_nvml)
        } else if has_nvidia_smi {
            query_nvidia_smi()
        } else {
            None
        };
        let mut cached_win_gpu_util = if has_nvml || has_nvidia_smi {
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

            // Poll GPU via NVML (in-process, zero subprocess overhead), falling back to nvidia-smi or typeperf.
            if has_nvml && tick % 2 == 0 {
                if let Some(gpu) = nvml.as_ref().and_then(query_nvml) {
                    cached_gpu = Some(gpu);
                } else {
                    has_nvml = false;
                    has_nvidia_smi = query_nvidia_smi().is_some();
                }
            } else if has_nvidia_smi && tick % 2 == 0 {
                if let Some(gpu) = query_nvidia_smi() {
                    cached_gpu = Some(gpu);
                }
            } else if !has_nvml && !has_nvidia_smi && tick % 3 == 0 {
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

            let mut guard = state.lock();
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
            drop(guard);

            std::thread::sleep(Duration::from_millis(1500));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvidia_smi_and_typeperf_outputs_with_fallbacks() {
        let smi = "NVIDIA GeForce RTX 3050, 1024, 4096, 37\n";
        let parsed = parse_nvidia_smi_output(smi).expect("valid smi line");
        assert_eq!(parsed.0, "NVIDIA GeForce RTX 3050");
        assert_eq!(parsed.1, 1024.0);
        assert_eq!(parsed.2, 4096.0);
        assert_eq!(parsed.3, Some(37.0));
        assert!(parse_nvidia_smi_output("").is_none());
        assert!(parse_nvidia_smi_output("bad,line").is_none());

        let tp = "\"(PDH-CSV 4.0)\",\"\\\\HOST\\GPU Engine\\Utilization Percentage\"\n\"12/06/2026 23:00:00.000\",\"12.5\",\"4.5\"\n";
        assert_eq!(parse_typeperf_gpu_util(tp), Some(17.0));
        assert!(parse_typeperf_gpu_util("\"(PDH-CSV 4.0)\",\"col\"\n").is_none());
    }
}
