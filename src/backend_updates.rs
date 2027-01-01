use crate::server::{resolve_backend_exe, ServerHandle, ServerStatus};
use crate::storage::app_data_dir;
use crate::types::{
    BackendKind, BackendReleaseInfo, BackendTarget, DetectedBackendInfo, ReleaseAssetSpec,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{Read, Write};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use parking_lot::Mutex;
use std::sync::Arc;
use tokio::sync::mpsc;

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Deserialize)]
struct GhAsset {
    name: String,
    #[serde(default)]
    browser_download_url: String,
    #[serde(default)]
    digest: Option<String>,
}

#[derive(Deserialize)]
struct GhRelease {
    tag_name: String,
    #[serde(default)]
    published_at: String,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    assets: Vec<GhAsset>,
}

pub enum UpdateProgressMsg {
    Status { target: BackendTarget, msg: String },
    Finished {
        target: BackendTarget,
        ok: bool,
        msg: String,
        new_version: Option<String>,
    },
    ChecksReady {
        llama_release: Result<BackendReleaseInfo, String>,
        ollama_release: Result<BackendReleaseInfo, String>,
    },
}

pub fn parse_llama_build_number(version: &str) -> Option<u64> {
    let low = version.to_ascii_lowercase();
    if let Some(idx) = low.find("build ") {
        let rest = &low[idx + 6..];
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(n) = digits.parse::<u64>() {
            return Some(n);
        }
    }
    if let Some(rest) = low.strip_prefix('b') {
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(n) = digits.parse::<u64>() {
            return Some(n);
        }
    }
    None
}

fn target_backup_dir(target: BackendTarget) -> PathBuf {
    let slug = match target {
        BackendTarget::LlamaCppCuda => "llama_cuda",
        BackendTarget::LlamaCppVulkan => "llama_vulkan",
        BackendTarget::LlamaCppCpu => "llama_cpu",
        BackendTarget::LlamaCppCustom => "llama_custom",
        BackendTarget::Ollama => "ollama",
    };
    app_data_dir().join("backups").join("backends").join(slug)
}

fn target_staging_dir(target: BackendTarget) -> PathBuf {
    let slug = match target {
        BackendTarget::LlamaCppCuda => "llama_cuda",
        BackendTarget::LlamaCppVulkan => "llama_vulkan",
        BackendTarget::LlamaCppCpu => "llama_cpu",
        BackendTarget::LlamaCppCustom => "llama_custom",
        BackendTarget::Ollama => "ollama",
    };
    app_data_dir().join("staging").join("backends").join(slug)
}

pub fn probe_exe_version(exe: &Path) -> Result<String, String> {
    let out = Command::new(exe)
        .arg("--version")
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| format!("Failed to execute {}: {e}", exe.display()))?;
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let line = combined
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("")
        .to_string();
    if !out.status.success() && line.is_empty() {
        return Err(format!("Exited with status {}", out.status));
    }
    Ok(if line.is_empty() {
        "Installed (version string unavailable)".to_string()
    } else {
        line
    })
}

fn system32_exe(name: &str) -> PathBuf {
    let windir = std::env::var_os("WINDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
    windir.join("System32").join(name)
}

fn resolve_nvidia_smi_exe() -> Option<PathBuf> {
    let s32 = system32_exe("nvidia-smi.exe");
    if s32.exists() {
        return Some(s32);
    }
    if let Some(pf) = std::env::var_os("ProgramFiles") {
        let p = PathBuf::from(pf)
            .join("NVIDIA Corporation")
            .join("NVSMI")
            .join("nvidia-smi.exe");
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn detect_ollama_path() -> Option<PathBuf> {
    let where_exe = system32_exe("where.exe");
    if where_exe.exists()
        && let Ok(out) = Command::new(&where_exe)
            .arg("ollama")
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        && out.status.success()
        && let Some(first) = String::from_utf8_lossy(&out.stdout).lines().next()
    {
        let p = PathBuf::from(first.trim());
        if p.exists() {
            return Some(p);
        }
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        let p = PathBuf::from(local).join("Programs").join("Ollama").join("ollama.exe");
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn is_ollama_running() -> bool {
    let tasklist_exe = system32_exe("tasklist.exe");
    if tasklist_exe.exists()
        && let Ok(out) = Command::new(&tasklist_exe)
            .args(["/FI", "IMAGENAME eq ollama.exe", "/NH"])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        && out.status.success()
    {
        let txt = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
        return txt.contains("ollama.exe");
    }
    false
}

fn find_exact_bundled_exe(sub: &str) -> Option<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        roots.push(dir.to_path_buf());
        if let Some(p1) = dir.parent() {
            roots.push(p1.to_path_buf());
            if let Some(p2) = p1.parent() {
                roots.push(p2.to_path_buf());
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    roots.push(crate::storage::app_data_dir());
    roots
        .into_iter()
        .map(|r| r.join("backends").join(sub).join("llama-server.exe"))
        .find(|p| p.exists())
}

pub fn detect_all_backends(
    server: &Arc<Mutex<ServerHandle>>,
    custom_server_path: &str,
) -> Vec<DetectedBackendInfo> {
    let (srv_running, active_backend) = {
        let g = server.lock();
        let running = g.status != ServerStatus::Stopped;
        (running, g.active_backend_label.to_ascii_lowercase())
    };

    let mut list = Vec::new();

    for (target, name, sub, source_lbl) in [
        (
            BackendTarget::LlamaCppCuda,
            "llama.cpp (CUDA 12.4)",
            "cuda",
            "Bundled (backends\\cuda)",
        ),
        (
            BackendTarget::LlamaCppVulkan,
            "llama.cpp (Vulkan)",
            "vulkan",
            "Bundled (backends\\vulkan)",
        ),
        (
            BackendTarget::LlamaCppCpu,
            "llama.cpp (CPU x64)",
            "cpu",
            "Bundled (backends\\cpu)",
        ),
    ] {
        let exe_opt = find_exact_bundled_exe(sub);
        let installed = exe_opt.is_some();
        let exe_path = exe_opt
            .as_ref()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|| format!("backends\\{sub}\\llama-server.exe (not installed)"));
        let installed_version = exe_opt
            .as_deref()
            .map(|p| probe_exe_version(p).unwrap_or_else(|e| e))
            .unwrap_or_else(|| "Not installed".to_string());
        let has_backup = target_backup_dir(target).join("llama-server.exe").exists();
        let this_running = srv_running
            && match target {
                BackendTarget::LlamaCppCuda => active_backend.contains("cuda"),
                BackendTarget::LlamaCppVulkan => active_backend.contains("vulkan"),
                BackendTarget::LlamaCppCpu => active_backend == "cpu",
                _ => false,
            };
        list.push(DetectedBackendInfo {
            target,
            name: name.to_string(),
            installed,
            installed_version,
            exe_path,
            install_source: source_lbl.to_string(),
            is_running: installed && this_running,
            latest_version: None,
            update_available: None,
            update_status: "Idle".to_string(),
            update_busy: false,
            can_auto_update: true,
            can_rollback: has_backup,
            release: None,
        });
    }

    if !custom_server_path.trim().is_empty() {
        let custom_exe = resolve_backend_exe(BackendKind::Custom, custom_server_path);
        let installed = custom_exe.is_some();
        let ver = custom_exe
            .as_deref()
            .map(|p| probe_exe_version(p).unwrap_or_else(|e| e))
            .unwrap_or_else(|| "Executable missing".to_string());
        list.push(DetectedBackendInfo {
            target: BackendTarget::LlamaCppCustom,
            name: "Custom llama-server.exe".to_string(),
            installed,
            installed_version: ver,
            exe_path: custom_server_path.trim().to_string(),
            install_source: "User-configured path".to_string(),
            is_running: installed && srv_running && active_backend.contains("custom"),
            latest_version: None,
            update_available: None,
            update_status: "Managed externally by user".to_string(),
            update_busy: false,
            can_auto_update: false,
            can_rollback: false,
            release: None,
        });
    }

    let ollama_exe = detect_ollama_path();
    let ollama_installed = ollama_exe.is_some();
    let ollama_ver = ollama_exe
        .as_deref()
        .map(|p| probe_exe_version(p).unwrap_or_else(|e| e))
        .unwrap_or_else(|| "Not detected".to_string());
    list.push(DetectedBackendInfo {
        target: BackendTarget::Ollama,
        name: "Ollama (External)".to_string(),
        installed: ollama_installed,
        installed_version: ollama_ver,
        exe_path: ollama_exe
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|| "Not in PATH or %LOCALAPPDATA%\\Programs\\Ollama".to_string()),
        install_source: "External System Installer".to_string(),
        is_running: ollama_installed && is_ollama_running(),
        latest_version: None,
        update_available: None,
        update_status: if ollama_installed {
            "Ready (requires confirmation before upgrade)".to_string()
        } else {
            "Not installed".to_string()
        },
        update_busy: false,
        can_auto_update: false,
        can_rollback: false,
        release: None,
    });

    list
}

fn convert_gh_release(r: GhRelease) -> BackendReleaseInfo {
    BackendReleaseInfo {
        tag: r.tag_name,
        published_at: r.published_at,
        html_url: r.html_url,
        release_notes: r.body.unwrap_or_else(|| "No release notes provided.".to_string()),
        assets: r
            .assets
            .into_iter()
            .map(|a| ReleaseAssetSpec {
                name: a.name,
                download_url: a.browser_download_url,
                sha256_hex: a.digest.and_then(|d| {
                    d.strip_prefix("sha256:")
                        .map(|s| s.trim().to_ascii_lowercase())
                }),
            })
            .collect(),
    }
}

pub async fn fetch_official_releases() -> (
    Result<BackendReleaseInfo, String>,
    Result<BackendReleaseInfo, String>,
) {
    let client = match reqwest::Client::builder()
        .user_agent("LlamaClassicStudio/0.2")
        .build()
    {
        Ok(c) => c,
        Err(e) => return (Err(e.to_string()), Err(e.to_string())),
    };

    let llama_fut = async {
        let rels: Vec<GhRelease> = client
            .get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10")
            .send()
            .await
            .map_err(|e| e.to_string())?
            .error_for_status()
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        let found = rels
            .into_iter()
            .find(|r| {
                !r.draft
                    && r.assets
                        .iter()
                        .any(|a| a.name.contains("-bin-win-") && a.name.ends_with(".zip"))
            })
            .ok_or_else(|| "No Windows llama.cpp release archive found in recent GitHub releases".to_string())?;
        Ok(convert_gh_release(found))
    };

    let ollama_fut = async {
        let rel: GhRelease = client
            .get("https://api.github.com/repos/ollama/ollama/releases/latest")
            .send()
            .await
            .map_err(|e| e.to_string())?
            .error_for_status()
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        Ok(convert_gh_release(rel))
    };

    tokio::join!(llama_fut, ollama_fut)
}

pub fn select_llama_asset<'a>(
    release: &'a BackendReleaseInfo,
    target: BackendTarget,
) -> Option<&'a ReleaseAssetSpec> {
    let tag = &release.tag;
    let suffix = match target {
        BackendTarget::LlamaCppCuda => "bin-win-cuda-12.4-x64.zip",
        BackendTarget::LlamaCppVulkan => "bin-win-vulkan-x64.zip",
        BackendTarget::LlamaCppCpu => "bin-win-cpu-x64.zip",
        _ => return None,
    };
    release
        .assets
        .iter()
        .find(|a| a.name == format!("llama-{tag}-{suffix}") || a.name.ends_with(suffix))
}

pub fn verify_file_sha256(path: &Path, expected_hex: &str) -> Result<String, String> {
    let mut file = fs::File::open(path).map_err(|e| format!("Cannot read {} for SHA-256: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual = format!("{:x}", hasher.finalize());
    let expected = expected_hex.trim().to_ascii_lowercase();
    if actual != expected {
        return Err(format!(
            "SHA-256 verification failed for {}: expected {expected}, got {actual}",
            path.display()
        ));
    }
    Ok(actual)
}

pub fn is_needed_llama_server_file(file_name: &str) -> bool {
    let lower = file_name.to_ascii_lowercase();
    if lower.ends_with(".exe") {
        return lower == "llama-server.exe";
    }
    if lower.ends_with("-impl.dll") && lower != "llama-server-impl.dll" {
        return false;
    }
    true
}

pub fn stage_and_extract_zip(zip_path: &Path, extract_dir: &Path) -> Result<(), String> {
    if extract_dir.exists() {
        let _ = fs::remove_dir_all(extract_dir);
    }
    fs::create_dir_all(extract_dir).map_err(|e| e.to_string())?;

    let f = fs::File::open(zip_path).map_err(|e| format!("Open archive failed: {e}"))?;
    let mut archive = zip::ZipArchive::new(f).map_err(|e| format!("Invalid ZIP archive: {e}"))?;

    const MAX_ZIP_ENTRIES: usize = 256;
    const MAX_ENTRY_BYTES: u64 = 512 * 1024 * 1024;
    const MAX_TOTAL_BYTES: u64 = 2 * 1024 * 1024 * 1024;

    if archive.len() > MAX_ZIP_ENTRIES {
        return Err(format!(
            "Archive rejected: too many entries ({} > {MAX_ZIP_ENTRIES})",
            archive.len()
        ));
    }
    let mut total_extracted: u64 = 0;

    for i in 0..archive.len() {
        let entry = archive.by_index(i).map_err(|e| e.to_string())?;
        let Some(rel) = entry.enclosed_name().map(|p| p.to_path_buf()) else {
            continue;
        };
        if !entry.is_dir()
            && let Some(fname) = rel.file_name().and_then(|n| n.to_str())
            && !is_needed_llama_server_file(fname)
        {
            continue;
        }
        let out_path = extract_dir.join(rel);
        if entry.is_dir() {
            fs::create_dir_all(&out_path).map_err(|e| e.to_string())?;
        } else {
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let mut out_file = fs::File::create(&out_path).map_err(|e| e.to_string())?;
            let mut limited = entry.take(MAX_ENTRY_BYTES + 1);
            let copied = std::io::copy(&mut limited, &mut out_file).map_err(|e| e.to_string())?;
            if copied > MAX_ENTRY_BYTES {
                return Err("Archive entry exceeds 512 MiB safety limit (possible zip bomb)".to_string());
            }
            total_extracted = total_extracted.saturating_add(copied);
            if total_extracted > MAX_TOTAL_BYTES {
                return Err("Archive exceeds 2 GiB total extraction safety limit".to_string());
            }
        }
    }

    // Locate llama-server.exe either at root or nested inside a single subdirectory and normalize.
    if !extract_dir.join("llama-server.exe").exists() {
        let mut found_dir: Option<PathBuf> = None;
        if let Ok(entries) = fs::read_dir(extract_dir) {
            for ent in entries.flatten() {
                let p = ent.path();
                if p.is_dir() && p.join("llama-server.exe").exists() {
                    found_dir = Some(p);
                    break;
                }
            }
        }
        let Some(nested) = found_dir else {
            return Err("Archive validation failed: llama-server.exe not found in extracted package".to_string());
        };
        for ent in fs::read_dir(&nested).map_err(|e| e.to_string())?.flatten() {
            let dst = extract_dir.join(ent.file_name());
            fs::rename(ent.path(), dst).map_err(|e| format!("Flatten unpack failed: {e}"))?;
        }
        let _ = fs::remove_dir_all(&nested);
    }

    if !extract_dir.join("llama-server.exe").exists() {
        return Err("Archive validation failed: llama-server.exe missing after unpack".to_string());
    }
    Ok(())
}

fn copy_dir_contents(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| e.to_string())?;
    for entry in fs::read_dir(src).map_err(|e| e.to_string())?.flatten() {
        let p = entry.path();
        let target = dst.join(entry.file_name());
        if p.is_dir() {
            copy_dir_contents(&p, &target)?;
        } else {
            fs::copy(&p, &target)
                .map_err(|e| format!("Failed copying {}: {e}", target.display()))?;
        }
    }
    Ok(())
}

fn clear_dir_files(dir: &Path) {
    if let Ok(entries) = fs::read_dir(dir) {
        for ent in entries.flatten() {
            let p = ent.path();
            if p.is_dir() {
                let _ = fs::remove_dir_all(&p);
            } else {
                let _ = fs::remove_file(&p);
            }
        }
    }
}

/// Safely backs up `target_dir` into `backup_dir`, clears stale DLLs in `target_dir`, copies
/// `staged_dir` into `target_dir`, runs `health_check`, and automatically rolls back on failure.
pub fn replace_dir_with_backup_and_verify<F>(
    target_dir: &Path,
    staged_dir: &Path,
    backup_dir: &Path,
    health_check: F,
) -> Result<String, String>
where
    F: FnOnce(&Path) -> Result<String, String>,
{
    if target_dir.exists() {
        if backup_dir.exists() {
            let _ = fs::remove_dir_all(backup_dir);
        }
        copy_dir_contents(target_dir, backup_dir)?;
        clear_dir_files(target_dir);
    }

    let install_res = copy_dir_contents(staged_dir, target_dir).and_then(|_| health_check(target_dir));
    match install_res {
        Ok(ver) => Ok(ver),
        Err(err) => {
            if backup_dir.exists() {
                let _ = rollback_backend_dir(target_dir, backup_dir);
                Err(format!("{err} — restored previous version from backup."))
            } else {
                Err(err)
            }
        }
    }
}

pub fn rollback_backend_dir(target_dir: &Path, backup_dir: &Path) -> Result<String, String> {
    if !backup_dir.join("llama-server.exe").exists() {
        return Err("No valid backup found for rollback.".to_string());
    }
    if target_dir.exists() {
        clear_dir_files(target_dir);
    }
    copy_dir_contents(backup_dir, target_dir)?;
    probe_exe_version(&target_dir.join("llama-server.exe"))
}

pub fn detect_gpu_backend_target() -> BackendTarget {
    if nvml_wrapper::Nvml::init()
        .and_then(|n| n.device_by_index(0).map(|_| ()))
        .is_ok()
    {
        return BackendTarget::LlamaCppCuda;
    }
    let has_nvidia_smi = resolve_nvidia_smi_exe().is_some_and(|exe| {
        Command::new(&exe)
            .arg("-L")
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .is_ok_and(|o| o.status.success())
    });
    if has_nvidia_smi {
        return BackendTarget::LlamaCppCuda;
    }
    let windir = std::env::var_os("WINDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
    if windir.join("System32").join("vulkan-1.dll").exists() {
        return BackendTarget::LlamaCppVulkan;
    }
    BackendTarget::LlamaCppCpu
}

pub fn spawn_first_run_backend_install(
    rt: &tokio::runtime::Runtime,
    target: BackendTarget,
    server: Arc<Mutex<ServerHandle>>,
    tx: mpsc::UnboundedSender<UpdateProgressMsg>,
) {
    rt.spawn(async move {
        let _ = tx.send(UpdateProgressMsg::Status {
            target,
            msg: "Fetching latest llama.cpp release...".to_string(),
        });
        let (llama_rel, _) = fetch_official_releases().await;
        match llama_rel {
            Ok(release) => {
                run_llama_backend_update(target, release, server, tx).await;
            }
            Err(err) => {
                let _ = tx.send(UpdateProgressMsg::Finished {
                    target,
                    ok: false,
                    msg: format!("First-run backend check failed: {err}"),
                    new_version: None,
                });
            }
        }
    });
}

pub fn spawn_llama_backend_update(
    rt: &tokio::runtime::Runtime,
    target: BackendTarget,
    release: BackendReleaseInfo,
    server: Arc<Mutex<ServerHandle>>,
    tx: mpsc::UnboundedSender<UpdateProgressMsg>,
) {
    rt.spawn(run_llama_backend_update(target, release, server, tx));
}

async fn run_llama_backend_update(
    target: BackendTarget,
    release: BackendReleaseInfo,
    server: Arc<Mutex<ServerHandle>>,
    tx: mpsc::UnboundedSender<UpdateProgressMsg>,
) {
    let sub = match target {
        BackendTarget::LlamaCppCuda => "cuda",
        BackendTarget::LlamaCppVulkan => "vulkan",
        BackendTarget::LlamaCppCpu => "cpu",
        _ => return,
    };
    let install_dir = find_exact_bundled_exe(sub)
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| crate::storage::app_data_dir().join("backends").join(sub));
    let backup_dir = target_backup_dir(target);
    let stage_dir = target_staging_dir(target);

    {
        let send_status = |msg: &str| {
            let _ = tx.send(UpdateProgressMsg::Status {
                target,
                msg: msg.to_string(),
            });
        };

        let Some(asset) = select_llama_asset(&release, target).cloned() else {
            let _ = tx.send(UpdateProgressMsg::Finished {
                target,
                ok: false,
                msg: format!("No Windows archive asset found in release {}", release.tag),
                new_version: None,
            });
            return;
        };

        let safe_asset_name = Path::new(&asset.name)
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|n| !n.is_empty() && !n.contains("..") && !n.contains(':'))
            .map(|n| n.to_string());
        let Some(safe_asset_name) = safe_asset_name else {
            let _ = tx.send(UpdateProgressMsg::Finished {
                target,
                ok: false,
                msg: format!("Rejected unsafe release asset filename: {}", asset.name),
                new_version: None,
            });
            return;
        };
        let url_ok = asset.download_url.starts_with("https://github.com/")
            || asset
                .download_url
                .starts_with("https://objects.githubusercontent.com/")
            || asset
                .download_url
                .starts_with("https://release-assets.githubusercontent.com/");
        if !url_ok {
            let _ = tx.send(UpdateProgressMsg::Finished {
                target,
                ok: false,
                msg: "Rejected non-GitHub HTTPS backend download URL".to_string(),
                new_version: None,
            });
            return;
        }

        send_status(&format!("Downloading {safe_asset_name}..."));
        let _ = fs::create_dir_all(&stage_dir);
        let zip_path = stage_dir.join(&safe_asset_name);

        let client = match reqwest::Client::builder()
            .user_agent("LlamaClassicStudio/0.2")
            .build()
        {
            Ok(c) => c,
            Err(e) => {
                let _ = tx.send(UpdateProgressMsg::Finished {
                    target,
                    ok: false,
                    msg: e.to_string(),
                    new_version: None,
                });
                return;
            }
        };

        let resp = match client.get(&asset.download_url).send().await {
            Ok(r) if r.status().is_success() => r,
            Ok(r) => {
                let _ = tx.send(UpdateProgressMsg::Finished {
                    target,
                    ok: false,
                    msg: format!("Download failed with HTTP {}", r.status()),
                    new_version: None,
                });
                return;
            }
            Err(e) => {
                let _ = tx.send(UpdateProgressMsg::Finished {
                    target,
                    ok: false,
                    msg: e.to_string(),
                    new_version: None,
                });
                return;
            }
        };

        let mut out_file = match fs::File::create(&zip_path) {
            Ok(f) => f,
            Err(e) => {
                let _ = tx.send(UpdateProgressMsg::Finished {
                    target,
                    ok: false,
                    msg: e.to_string(),
                    new_version: None,
                });
                return;
            }
        };
        let mut stream = resp;
        loop {
            match stream.chunk().await {
                Ok(Some(chunk)) => {
                    if let Err(e) = out_file.write_all(&chunk) {
                        let _ = tx.send(UpdateProgressMsg::Finished {
                            target,
                            ok: false,
                            msg: e.to_string(),
                            new_version: None,
                        });
                        return;
                    }
                }
                Ok(None) => break,
                Err(e) => {
                    drop(out_file);
                    let _ = fs::remove_file(&zip_path);
                    let _ = tx.send(UpdateProgressMsg::Finished {
                        target,
                        ok: false,
                        msg: format!("Download interrupted: {e}"),
                        new_version: None,
                    });
                    return;
                }
            }
        }
        drop(out_file);

        if let Some(expected_sha) = &asset.sha256_hex {
            send_status("Verifying SHA-256 checksum...");
            if let Err(e) = verify_file_sha256(&zip_path, expected_sha) {
                let _ = tx.send(UpdateProgressMsg::Finished {
                    target,
                    ok: false,
                    msg: e,
                    new_version: None,
                });
                return;
            }
        }

        send_status("Extracting & validating staged binaries...");
        let unpack_dir = stage_dir.join("unpacked");
        if let Err(e) = stage_and_extract_zip(&zip_path, &unpack_dir) {
            let _ = tx.send(UpdateProgressMsg::Finished {
                target,
                ok: false,
                msg: e,
                new_version: None,
            });
            return;
        }

        send_status("Stopping running backend & creating backup...");
        server.lock().stop();
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;

        send_status("Installing & running health check...");
        let res = replace_dir_with_backup_and_verify(&install_dir, &unpack_dir, &backup_dir, |dir| {
            probe_exe_version(&dir.join("llama-server.exe"))
        });

        match res {
            Ok(ver) => {
                let _ = tx.send(UpdateProgressMsg::Finished {
                    target,
                    ok: true,
                    msg: format!("Updated cleanly to {} ({ver})", release.tag),
                    new_version: Some(ver),
                });
            }
            Err(err) => {
                let _ = tx.send(UpdateProgressMsg::Finished {
                    target,
                    ok: false,
                    msg: err,
                    new_version: None,
                });
            }
        }
    }
}

pub fn spawn_ollama_winget_upgrade(
    rt: &tokio::runtime::Runtime,
    tx: mpsc::UnboundedSender<UpdateProgressMsg>,
) {
    rt.spawn(async move {
        let target = BackendTarget::Ollama;
        let _ = tx.send(UpdateProgressMsg::Status {
            target,
            msg: "Running official `winget upgrade --id Ollama.Ollama` (models preserved)...".to_string(),
        });

        let run_res = tokio::task::spawn_blocking(|| {
            let out = Command::new("winget")
                .args([
                    "upgrade",
                    "--id",
                    "Ollama.Ollama",
                    "-e",
                    "--accept-package-agreements",
                    "--accept-source-agreements",
                ])
                .creation_flags(CREATE_NO_WINDOW)
                .output();
            match out {
                Ok(o) => {
                    let stdout = String::from_utf8_lossy(&o.stdout);
                    let stderr = String::from_utf8_lossy(&o.stderr);
                    let exe = detect_ollama_path();
                    let new_ver = exe.as_deref().and_then(|p| probe_exe_version(p).ok());
                    if o.status.success() {
                        (
                            true,
                            format!(
                                "Ollama upgrade command completed. Verified: {}",
                                new_ver.as_deref().unwrap_or("check ollama --version")
                            ),
                            new_ver,
                        )
                    } else {
                        (
                            false,
                            format!(
                                "winget upgrade exited {} ({} {}). Download official OllamaSetup.exe from release page instead.",
                                o.status,
                                stdout.trim(),
                                stderr.trim()
                            ),
                            new_ver,
                        )
                    }
                }
                Err(e) => (
                    false,
                    format!(
                        "Could not run winget ({e}). Please use the official OllamaSetup.exe installer on the release page."
                    ),
                    None,
                ),
            }
        })
        .await
        .unwrap_or((false, "Task panicked".to_string(), None));

        let _ = tx.send(UpdateProgressMsg::Finished {
            target,
            ok: run_res.0,
            msg: run_res.1,
            new_version: run_res.2,
        });
    });
}

pub fn spawn_rollback_backend(
    rt: &tokio::runtime::Runtime,
    target: BackendTarget,
    server: Arc<Mutex<ServerHandle>>,
    tx: mpsc::UnboundedSender<UpdateProgressMsg>,
) {
    let sub = match target {
        BackendTarget::LlamaCppCuda => "cuda",
        BackendTarget::LlamaCppVulkan => "vulkan",
        BackendTarget::LlamaCppCpu => "cpu",
        _ => return,
    };
    let install_dir = find_exact_bundled_exe(sub)
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| crate::storage::app_data_dir().join("backends").join(sub));
    let backup_dir = target_backup_dir(target);

    rt.spawn(async move {
        server.lock().stop();
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        match rollback_backend_dir(&install_dir, &backup_dir) {
            Ok(ver) => {
                let _ = tx.send(UpdateProgressMsg::Finished {
                    target,
                    ok: true,
                    msg: format!("Rolled back cleanly ({ver})"),
                    new_version: Some(ver),
                });
            }
            Err(e) => {
                let _ = tx.send(UpdateProgressMsg::Finished {
                    target,
                    ok: false,
                    msg: e,
                    new_version: None,
                });
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_llama_build_numbers_and_selects_windows_assets() {
        assert_eq!(
            parse_llama_build_number("version: 1.1.1-dev (build 13007, commit 8f50b1db9)"),
            Some(13007)
        );
        assert_eq!(parse_llama_build_number("b13023"), Some(13023));

        let rel = BackendReleaseInfo {
            tag: "b13023".into(),
            published_at: "2026-12-05T22:51:14Z".into(),
            html_url: "https://github.com/ggml-org/llama.cpp/releases/tag/b13023".into(),
            release_notes: "notes".into(),
            assets: vec![
                ReleaseAssetSpec {
                    name: "llama-b13023-bin-win-cuda-12.4-x64.zip".into(),
                    download_url: "https://example/cuda.zip".into(),
                    sha256_hex: Some("abc".into()),
                },
                ReleaseAssetSpec {
                    name: "llama-b13023-bin-win-vulkan-x64.zip".into(),
                    download_url: "https://example/vulkan.zip".into(),
                    sha256_hex: None,
                },
            ],
        };
        assert_eq!(
            select_llama_asset(&rel, BackendTarget::LlamaCppCuda).map(|a| a.name.as_str()),
            Some("llama-b13023-bin-win-cuda-12.4-x64.zip")
        );
        assert_eq!(
            select_llama_asset(&rel, BackendTarget::LlamaCppVulkan).map(|a| a.name.as_str()),
            Some("llama-b13023-bin-win-vulkan-x64.zip")
        );
    }

    #[test]
    fn sha256_verification_and_automatic_rollback_work() {
        let base = std::env::temp_dir().join(format!("lcs_upd_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let target_dir = base.join("target");
        let staged_dir = base.join("staged");
        let backup_dir = base.join("backup");
        fs::create_dir_all(&target_dir).unwrap();
        fs::create_dir_all(&staged_dir).unwrap();

        fs::write(target_dir.join("llama-server.exe"), b"OLD_WORKING_BINARY").unwrap();
        fs::write(staged_dir.join("llama-server.exe"), b"CORRUPT_NEW_BINARY").unwrap();

        // Check SHA-256 of "OLD_WORKING_BINARY"
        let expected_old_sha = {
            let mut h = Sha256::new();
            h.update(b"OLD_WORKING_BINARY");
            format!("{:x}", h.finalize())
        };
        verify_file_sha256(&target_dir.join("llama-server.exe"), &expected_old_sha).unwrap();
        assert!(verify_file_sha256(&staged_dir.join("llama-server.exe"), &expected_old_sha).is_err());

        // Simulate failed health check after staging copy -> automatic rollback must restore OLD_WORKING_BINARY.
        let res = replace_dir_with_backup_and_verify(&target_dir, &staged_dir, &backup_dir, |_d| {
            Err("Health check failed cleanly".to_string())
        });
        assert!(res.is_err());
        let restored = fs::read(target_dir.join("llama-server.exe")).unwrap();
        assert_eq!(restored, b"OLD_WORKING_BINARY");

        let _ = fs::remove_dir_all(&base);
    }
}
