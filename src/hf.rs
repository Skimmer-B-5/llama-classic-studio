use crate::gguf::{estimate_fit, infer_quant_from_name, pretty_arch_badge};
use crate::types::{DownloadState, DownloadTask, HfModelFile, HfRepoSummary, HomeDiscoveryData};
use chrono::{DateTime, Utc};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use parking_lot::Mutex;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepoFreshness {
    New,
    UpdatedRecently,
}

#[derive(Deserialize, Default)]
struct HfGgufMeta {
    #[serde(default)]
    total: Option<u64>,
    #[serde(default)]
    architecture: Option<String>,
}

#[derive(Deserialize, Default)]
struct HfSafetensorsMeta {
    #[serde(default)]
    total: Option<u64>,
    #[serde(default)]
    parameters: Option<BTreeMap<String, u64>>,
}

#[derive(Deserialize, Default)]
struct HfCardData {
    #[serde(default)]
    base_model: Option<serde_json::Value>,
}

#[derive(Deserialize, Default)]
struct HfSibling {
    #[serde(default)]
    rfilename: String,
}

#[derive(Deserialize)]
struct HfApiModel {
    id: String,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
    #[serde(default, rename = "lastModified")]
    last_modified: String,
    #[serde(default, rename = "createdAt")]
    created_at: String,
    #[serde(default, rename = "trendingScore")]
    trending_score: f64,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    gguf: Option<HfGgufMeta>,
    #[serde(default)]
    safetensors: Option<HfSafetensorsMeta>,
    #[serde(default, rename = "cardData")]
    card_data: Option<HfCardData>,
    #[serde(default)]
    siblings: Vec<HfSibling>,
}

#[derive(Deserialize)]
struct HfTreeEntry {
    path: String,
    #[serde(default)]
    size: u64,
    #[serde(rename = "type")]
    entry_type: String,
    #[serde(default)]
    lfs: Option<HfLfsInfo>,
}

#[derive(Deserialize)]
struct HfLfsInfo {
    size: u64,
}

pub fn normalize_hf_sort(sort: &str) -> &'static str {
    match sort {
        "downloads" => "downloads",
        "likes" => "likes",
        "createdAt" => "createdAt",
        "lastModified" => "lastModified",
        "trendingScore" => "trendingScore",
        _ => "downloads",
    }
}

pub fn build_hf_search_url(query: &str, sort: &str, limit: usize) -> String {
    let sort_key = normalize_hf_sort(sort);
    let mut url = format!(
        "https://huggingface.co/api/models?filter=gguf&limit={limit}&sort={sort_key}&direction=-1\
         &expand[]=createdAt&expand[]=lastModified&expand[]=downloads&expand[]=likes\
         &expand[]=trendingScore&expand[]=tags&expand[]=gguf&expand[]=cardData\
         &expand[]=safetensors&expand[]=siblings"
    );
    let trimmed = query.trim();
    if !trimmed.is_empty() {
        let encoded: String = trimmed
            .bytes()
            .map(|b| match b {
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                    (b as char).to_string()
                }
                b' ' => "+".to_string(),
                _ => format!("%{:02X}", b),
            })
            .collect();
        url.push_str(&format!("&search={encoded}"));
    }
    url
}

fn parse_active_moe_token(tok: &str) -> Option<f64> {
    let low = tok.to_ascii_lowercase();
    let rest = low.strip_prefix('a')?;
    if let Some(num) = rest.strip_suffix('b')
        && let Ok(v) = num.parse::<f64>()
        && (0.05..=200.0).contains(&v)
    {
        return Some(v);
    }
    if let Some(num) = rest.strip_suffix('m')
        && let Ok(v) = num.parse::<f64>()
        && (20.0..=2000.0).contains(&v)
    {
        return Some(v / 1000.0);
    }
    None
}

fn parse_total_param_token(tok: &str) -> Option<f64> {
    let low = tok.to_ascii_lowercase();
    if low.starts_with('a') {
        return None;
    }
    if let Some((a, b)) = low.split_once('x')
        && let Some(b_num) = b.strip_suffix('b')
        && let (Ok(experts), Ok(per)) = (a.parse::<f64>(), b_num.parse::<f64>())
        && (2.0..=128.0).contains(&experts)
        && (0.2..=200.0).contains(&per)
    {
        return Some(experts * per);
    }
    if let Some(num) = low.strip_suffix('b')
        && !num.is_empty()
        && num.chars().all(|c| c.is_ascii_digit() || c == '.')
        && let Ok(v) = num.parse::<f64>()
        && (0.1..=2000.0).contains(&v)
    {
        return Some(v);
    }
    if let Some(num) = low.strip_suffix('m')
        && !num.is_empty()
        && num.chars().all(|c| c.is_ascii_digit() || c == '.')
        && let Ok(v) = num.parse::<f64>()
        && (50.0..=9999.0).contains(&v)
    {
        return Some(v / 1000.0);
    }
    None
}

/// Parses `(estimated_total_B, active_moe_B)` from repo identifiers or base model names.
pub fn parse_params_from_text(text: &str) -> (Option<f64>, Option<f64>) {
    let mut total_b: Option<f64> = None;
    let mut active_b: Option<f64> = None;

    for raw_tok in text.split(|c: char| matches!(c, '-' | '_' | '/' | ' ' | ':' | '(' | ')')) {
        let tok = raw_tok.trim();
        if tok.is_empty() {
            continue;
        }
        if active_b.is_none()
            && let Some(act) = parse_active_moe_token(tok)
        {
            active_b = Some(act);
            continue;
        }
        if total_b.is_none()
            && let Some(tot) = parse_total_param_token(tok)
        {
            total_b = Some(tot);
        }
    }

    (total_b, active_b)
}

fn card_base_model_hint(card: Option<&HfCardData>) -> String {
    let Some(c) = card else {
        return String::new();
    };
    match &c.base_model {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str())
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    }
}

fn api_model_to_summary(m: HfApiModel) -> HfRepoSummary {
    let mut parts = m.id.splitn(2, '/');
    let author = parts.next().unwrap_or("").to_string();
    let name = parts.next().unwrap_or(&m.id).to_string();
    let gguf_arch = m
        .gguf
        .as_ref()
        .and_then(|g| g.architecture.as_deref())
        .unwrap_or("");
    let arch_hint = pretty_arch_badge(gguf_arch, &format!("{} {}", m.id, m.tags.join(" ")));

    let base_hint = card_base_model_hint(m.card_data.as_ref());
    let text_for_parse = format!("{} {}", m.id, base_hint);
    let (inferred_total_b, active_moe_b) = parse_params_from_text(&text_for_parse);

    let exact_total_params = m
        .gguf
        .as_ref()
        .and_then(|g| g.total)
        .filter(|&v| v >= 100_000_000)
        .or_else(|| {
            m.safetensors
                .as_ref()
                .and_then(|s| s.total)
                .filter(|&v| v >= 100_000_000)
        })
        .or_else(|| {
            m.safetensors
                .as_ref()
                .and_then(|s| s.parameters.as_ref())
                .map(|map| map.values().copied().sum::<u64>())
                .filter(|&v| v >= 100_000_000)
        });

    let (mut param_count_b, param_is_estimated) = if let Some(exact) = exact_total_params {
        let exact_b = exact as f64 / 1e9;
        if let Some(est) = inferred_total_b
            && est >= 12.0
            && exact_b < 12.0
        {
            (Some(est), true)
        } else {
            (Some(exact_b), false)
        }
    } else if let Some(est) = inferred_total_b {
        (Some(est), true)
    } else {
        (None, false)
    };

    let mut gguf_file_count = 0usize;
    let mut quants = Vec::new();
    for sib in &m.siblings {
        let lower = sib.rfilename.to_ascii_lowercase();
        if lower.ends_with(".gguf") {
            gguf_file_count += 1;
            if !lower.contains("mmproj") {
                let q = infer_quant_from_name(&sib.rfilename);
                if q != "GGUF" && !quants.contains(&q) && quants.len() < 4 {
                    quants.push(q);
                }
            }
        }
    }
    // Guard against Hugging Face reporting a single tiny shard/mmproj tensor count (<1B) on huge
    // multi-file frontier/MoE repos with IQ1/IQ2 quants (e.g., DeepSeek-V4/Hy4.1) that omit size from name.
    if let Some(b) = param_count_b
        && b < 1.2
        && inferred_total_b.is_none()
        && (gguf_file_count >= 8
            || quants.iter().any(|q| q.starts_with("IQ1") || q.starts_with("IQ2")))
    {
        param_count_b = None;
    }
    let has_gguf_files = gguf_file_count > 0
        || (m.siblings.is_empty() && m.tags.iter().any(|t| t.eq_ignore_ascii_case("gguf")));

    // Estimate a conservative Q4_K_M footprint (~0.62 bytes/param) when parameters are known.
    let estimated_min_bytes = param_count_b.map(|b| (b * 1e9 * 0.62) as u64);

    HfRepoSummary {
        id: m.id,
        author,
        name,
        downloads: m.downloads,
        likes: m.likes,
        last_modified: m.last_modified,
        created_at: m.created_at,
        trending_score: m.trending_score,
        tags: m.tags,
        arch_hint,
        param_count_b,
        param_is_estimated,
        active_params_b: active_moe_b,
        has_gguf_files,
        gguf_file_count,
        quant_summary: quants,
        estimated_min_bytes,
    }
}

pub fn parse_rfc3339_ts(raw: &str) -> i64 {
    DateTime::parse_from_rfc3339(raw)
        .map(|d| d.timestamp())
        .unwrap_or(0)
}

pub fn repo_freshness_at(
    created_at: &str,
    last_modified: &str,
    now: DateTime<Utc>,
) -> Option<RepoFreshness> {
    if let Ok(created) = DateTime::parse_from_rfc3339(created_at) {
        let age_days = (now - created.with_timezone(&Utc)).num_days();
        if age_days <= 30 {
            return Some(RepoFreshness::New);
        }
    }
    if let Ok(modified) = DateTime::parse_from_rfc3339(last_modified) {
        let mod_days = (now - modified.with_timezone(&Utc)).num_days();
        if mod_days <= 30 {
            return Some(RepoFreshness::UpdatedRecently);
        }
    }
    None
}

/// Returns true strictly for GGUF repositories whose confirmed/parsed TOTAL parameters are `< 12.0B`.
pub fn is_usable_under_12b(repo: &HfRepoSummary) -> bool {
    if !repo.has_gguf_files {
        return false;
    }
    matches!(repo.param_count_b, Some(p) if p >= 0.1 && p < 12.0)
}

/// Sorts repositories numerically or chronologically matching Hugging Face sort semantics.
pub fn sort_repos(repos: &mut [HfRepoSummary], sort: &str) {
    match normalize_hf_sort(sort) {
        "downloads" => repos.sort_by(|a, b| b.downloads.cmp(&a.downloads)),
        "likes" => repos.sort_by(|a, b| b.likes.cmp(&a.likes)),
        "createdAt" => repos.sort_by(|a, b| {
            parse_rfc3339_ts(&b.created_at)
                .cmp(&parse_rfc3339_ts(&a.created_at))
                .then_with(|| b.created_at.cmp(&a.created_at))
        }),
        "lastModified" => repos.sort_by(|a, b| {
            parse_rfc3339_ts(&b.last_modified)
                .cmp(&parse_rfc3339_ts(&a.last_modified))
                .then_with(|| b.last_modified.cmp(&a.last_modified))
        }),
        "trendingScore" => repos.sort_by(|a, b| {
            b.trending_score
                .partial_cmp(&a.trending_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.likes.cmp(&a.likes))
        }),
        _ => {}
    }
}

pub async fn search_gguf_models(query: &str, sort: &str) -> Result<Vec<HfRepoSummary>, String> {
    let client = reqwest::Client::builder()
        .user_agent("LlamaClassicStudio/0.2")
        .build()
        .map_err(|e| e.to_string())?;

    let url = build_hf_search_url(query, sort, 50);
    let items: Vec<HfApiModel> = client
        .get(&url)
        .send()
        .await
        .map_err(|e| e.to_string())?
        .error_for_status()
        .map_err(|e| e.to_string())?
        .json()
        .await
        .map_err(|e| e.to_string())?;

    let mut results: Vec<HfRepoSummary> = items.into_iter().map(api_model_to_summary).collect();
    sort_repos(&mut results, sort);
    Ok(results)
}

async fn fetch_discovery_slice(
    client: &reqwest::Client,
    sort: &str,
) -> Result<Vec<HfRepoSummary>, String> {
    let url = build_hf_search_url("", sort, 60);
    let items: Vec<HfApiModel> = client
        .get(&url)
        .send()
        .await
        .map_err(|e| e.to_string())?
        .error_for_status()
        .map_err(|e| e.to_string())?
        .json()
        .await
        .map_err(|e| e.to_string())?;

    let mut list: Vec<HfRepoSummary> = items
        .into_iter()
        .map(api_model_to_summary)
        .filter(is_usable_under_12b)
        .collect();
    sort_repos(&mut list, sort);
    list.truncate(8);
    Ok(list)
}

pub async fn fetch_home_discovery() -> Result<HomeDiscoveryData, String> {
    let client = reqwest::Client::builder()
        .user_agent("LlamaClassicStudio/0.2")
        .build()
        .map_err(|e| e.to_string())?;

    let (trending, popular, added, updated) = tokio::join!(
        fetch_discovery_slice(&client, "trendingScore"),
        fetch_discovery_slice(&client, "downloads"),
        fetch_discovery_slice(&client, "createdAt"),
        fetch_discovery_slice(&client, "lastModified"),
    );

    let trending_under_12b = trending?;
    let popular_under_12b = popular.unwrap_or_default();
    let recently_added = added.unwrap_or_default();
    let recently_updated = updated.unwrap_or_default();

    Ok(HomeDiscoveryData {
        fetched_at: Utc::now().to_rfc3339(),
        trending_under_12b,
        popular_under_12b,
        recently_added,
        recently_updated,
    })
}

pub async fn fetch_repo_details(
    repo_id: &str,
    vram_total_mb: f32,
    ram_total_gb: f32,
) -> Result<(String, Vec<HfModelFile>), String> {
    let client = reqwest::Client::builder()
        .user_agent("LlamaClassicStudio/0.2")
        .build()
        .map_err(|e| e.to_string())?;

    let readme_url = format!("https://huggingface.co/{repo_id}/raw/main/README.md");
    let readme = match client.get(&readme_url).send().await {
        Ok(resp) if resp.status().is_success() => resp.text().await.unwrap_or_default(),
        _ => "README.md not available.".to_string(),
    };

    let tree_url = format!("https://huggingface.co/api/models/{repo_id}/tree/main?recursive=true");
    let entries: Vec<HfTreeEntry> = client
        .get(&tree_url)
        .send()
        .await
        .map_err(|e| e.to_string())?
        .error_for_status()
        .map_err(|e| e.to_string())?
        .json()
        .await
        .map_err(|e| e.to_string())?;

    let mut grouped: BTreeMap<String, Vec<(String, u64)>> = BTreeMap::new();
    for e in entries {
        if e.entry_type != "file" || !e.path.to_ascii_lowercase().ends_with(".gguf") {
            continue;
        }
        let size = e.lfs.map(|l| l.size).unwrap_or(e.size);
        let stem = e
            .path
            .strip_suffix(".gguf")
            .or_else(|| e.path.strip_suffix(".GGUF"))
            .unwrap_or(&e.path);
        let group_key = if let Some(of_pos) = stem.rfind("-of-")
            && let Some(part_start) = stem[..of_pos].rfind('-')
            && stem[part_start + 1..of_pos].parse::<u32>().is_ok()
            && stem[of_pos + 4..].parse::<u32>().is_ok()
        {
            format!("{}.gguf", &stem[..part_start])
        } else {
            e.path.clone()
        };
        grouped.entry(group_key).or_default().push((e.path, size));
    }

    let mut files = Vec::new();
    for (label, mut shards) in grouped {
        shards.sort_by(|a, b| a.0.cmp(&b.0));
        let total_size: u64 = shards.iter().map(|s| s.1).sum();
        let is_mmproj = label.to_ascii_lowercase().contains("mmproj");
        let quant = if is_mmproj {
            "VISION".to_string()
        } else {
            infer_quant_from_name(&label)
        };
        let fit_status = estimate_fit(total_size, vram_total_mb, ram_total_gb);
        let shard_filenames: Vec<String> = shards.iter().map(|s| s.0.clone()).collect();
        let shard_sizes: Vec<u64> = shards.iter().map(|s| s.1).collect();
        let download_urls: Vec<String> = shard_filenames
            .iter()
            .map(|f| format!("https://huggingface.co/{repo_id}/resolve/main/{f}?download=true"))
            .collect();
        files.push(HfModelFile {
            label,
            shard_filenames,
            shard_sizes,
            download_urls,
            size_bytes: total_size,
            quant,
            is_mmproj,
            fit_status,
        });
    }
    files.sort_by_key(|f| f.size_bytes);
    Ok((readme, files))
}

pub fn part_path_for(dest: &Path) -> PathBuf {
    let mut os = dest.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

fn finalize_part_file(part_path: &Path, dest: &Path) -> std::io::Result<()> {
    if dest.exists() {
        let _ = fs::remove_file(dest);
    }
    fs::rename(part_path, dest)
}

pub fn start_model_download(
    rt: &tokio::runtime::Runtime,
    tasks: Arc<Mutex<Vec<DownloadTask>>>,
    task_id: u64,
    repo_id: String,
    file: HfModelFile,
    models_root: String,
) -> u64 {
    let repo_dir: PathBuf = repo_id
        .split('/')
        .fold(PathBuf::from(&models_root), |acc, seg| acc.join(seg));

    // Reuse an existing matching task instead of spawning duplicate concurrent writers to the same file.
    let mut existing_action: Option<(u64, u64, String, HfModelFile, String, Arc<tokio::sync::Mutex<()>>)> = None;
    let mut already_active_id: Option<u64> = None;
    {
        let mut guard = tasks.lock();
        if let Some(existing) = guard
            .iter_mut()
            .find(|t| t.repo_id == repo_id && t.label == file.label && t.models_root == models_root)
        {
            match existing.state {
                DownloadState::Downloading => {
                    already_active_id = Some(existing.id);
                }
                DownloadState::Paused | DownloadState::Failed | DownloadState::Cancelled => {
                    existing.worker_gen = existing.worker_gen.wrapping_add(1);
                    existing.state = DownloadState::Downloading;
                    existing.error = None;
                    existing.speed_bps = 0.0;
                    existing.file_spec = file.clone();
                    existing_action = Some((
                        existing.id,
                        existing.worker_gen,
                        existing.repo_id.clone(),
                        existing.file_spec.clone(),
                        existing.models_root.clone(),
                        Arc::clone(&existing.io_lock),
                    ));
                }
                DownloadState::Completed => {
                    // Verify files are actually still on disk; if user deleted them, re-download cleanly.
                    let all_present = existing
                        .file_spec
                        .shard_filenames
                        .iter()
                        .all(|rel| PathBuf::from(&existing.dest_dir).join(rel).exists());
                    if all_present {
                        already_active_id = Some(existing.id);
                    } else {
                        existing.worker_gen = existing.worker_gen.wrapping_add(1);
                        existing.state = DownloadState::Downloading;
                        existing.downloaded_bytes = 0;
                        existing.error = None;
                        existing.speed_bps = 0.0;
                        existing_action = Some((
                            existing.id,
                            existing.worker_gen,
                            existing.repo_id.clone(),
                            existing.file_spec.clone(),
                            existing.models_root.clone(),
                            Arc::clone(&existing.io_lock),
                        ));
                    }
                }
            }
        }
        if already_active_id.is_none() && existing_action.is_none() {
            let mut task = DownloadTask::new(
                task_id,
                repo_id.clone(),
                file.label.clone(),
                file.size_bytes,
                0,
                DownloadState::Downloading,
                None,
                repo_dir.to_string_lossy().to_string(),
                models_root.clone(),
                file.clone(),
            );
            task.worker_gen = 1;
            let lock = Arc::clone(&task.io_lock);
            guard.push(task);
            existing_action = Some((task_id, 1, repo_id, file, models_root, lock));
        }
    }

    if let Some(id) = already_active_id {
        return id;
    }
    if let Some((tid, wgen, r, f, root, lock)) = existing_action {
        spawn_download_worker(rt, tasks, tid, wgen, r, f, root, lock);
        return tid;
    }
    task_id
}

pub fn resume_model_download(
    rt: &tokio::runtime::Runtime,
    tasks: Arc<Mutex<Vec<DownloadTask>>>,
    task_id: u64,
) {
    let info = {
        let mut guard = tasks.lock();
        let Some(task) = guard.iter_mut().find(|t| t.id == task_id) else {
            return;
        };
        if task.state == DownloadState::Downloading || task.state == DownloadState::Completed {
            return;
        }
        task.worker_gen = task.worker_gen.wrapping_add(1);
        task.state = DownloadState::Downloading;
        task.error = None;
        task.speed_bps = 0.0;
        (
            task.worker_gen,
            task.repo_id.clone(),
            task.file_spec.clone(),
            task.models_root.clone(),
            Arc::clone(&task.io_lock),
        )
    };
    spawn_download_worker(rt, tasks, task_id, info.0, info.1, info.2, info.3, info.4);
}

pub fn pause_model_download(tasks: &Arc<Mutex<Vec<DownloadTask>>>, task_id: u64) {
    let mut guard = tasks.lock();
    if let Some(t) = guard.iter_mut().find(|t| t.id == task_id)
        && t.state == DownloadState::Downloading
    {
        t.state = DownloadState::Paused;
        t.speed_bps = 0.0;
    }
}

pub fn stop_model_download(tasks: &Arc<Mutex<Vec<DownloadTask>>>, task_id: u64) {
    let cleanup = {
        let mut guard = tasks.lock();
        let Some(t) = guard.iter_mut().find(|t| t.id == task_id) else {
            return;
        };
        let was_downloading = t.state == DownloadState::Downloading;
        t.worker_gen = t.worker_gen.wrapping_add(1);
        t.state = DownloadState::Cancelled;
        t.speed_bps = 0.0;
        t.error = None;
        t.downloaded_bytes = 0;
        if was_downloading {
            None
        } else {
            Some((t.dest_dir.clone(), t.file_spec.shard_filenames.clone()))
        }
    };
    // If paused/failed/not actively writing, remove leftover .part files immediately.
    if let Some((dest_dir, shards)) = cleanup {
        for rel in shards {
            let _ = fs::remove_file(part_path_for(&PathBuf::from(&dest_dir).join(rel)));
        }
    }
}

pub fn remove_download_task(tasks: &Arc<Mutex<Vec<DownloadTask>>>, task_id: u64) {
    stop_model_download(tasks, task_id);
    tasks.lock().retain(|t| t.id != task_id);
}

pub fn clear_inactive_downloads(tasks: &Arc<Mutex<Vec<DownloadTask>>>) {
    tasks
        .lock()
        .retain(|t| matches!(t.state, DownloadState::Downloading | DownloadState::Paused));
}

#[allow(clippy::too_many_arguments)]
fn safe_join_relative(base: &Path, untrusted_rel: &str) -> Result<PathBuf, String> {
    let mut out = base.to_path_buf();
    let mut had_component = false;
    for seg in untrusted_rel.split(['/', '\\']) {
        let s = seg.trim();
        if s.is_empty() || s == "." {
            continue;
        }
        if s == ".." || s.contains(':') || s.contains('\0') {
            return Err(format!("Unsafe path segment rejected: {untrusted_rel}"));
        }
        out.push(s);
        had_component = true;
    }
    if !had_component {
        return Err("Empty relative path rejected".to_string());
    }
    Ok(out)
}

fn spawn_download_worker(
    rt: &tokio::runtime::Runtime,
    tasks: Arc<Mutex<Vec<DownloadTask>>>,
    task_id: u64,
    worker_gen: u64,
    repo_id: String,
    file: HfModelFile,
    models_root: String,
    io_lock: Arc<tokio::sync::Mutex<()>>,
) {
    let repo_dir = match safe_join_relative(Path::new(&models_root), &repo_id) {
        Ok(d) => d,
        Err(e) => {
            mark_failed_if_gen(&tasks, task_id, worker_gen, e);
            return;
        }
    };

    rt.spawn(async move {
        // Ensure any previous worker on this task has completely flushed & closed its file handle.
        let _io_guard = io_lock.lock().await;
        if !worker_is_active(&tasks, task_id, worker_gen) {
            return;
        }

        let client = match reqwest::Client::builder()
            .user_agent("Orchord/1.0")
            .connect_timeout(std::time::Duration::from_secs(20))
            .build()
        {
            Ok(c) => c,
            Err(e) => {
                mark_failed_if_gen(&tasks, task_id, worker_gen, e.to_string());
                return;
            }
        };

        let mut pre_existing: u64 = 0;
        for rel_path in &file.shard_filenames {
            let Ok(dest) = safe_join_relative(&repo_dir, rel_path) else {
                mark_failed_if_gen(&tasks, task_id, worker_gen, format!("Unsafe shard path: {rel_path}"));
                return;
            };
            let part_path = part_path_for(&dest);
            if dest.exists() {
                pre_existing += fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);
            } else if part_path.exists() {
                pre_existing += fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
            }
        }
        let mut cumulative_done: u64 = 0;
        if pre_existing > 0 {
            let mut guard = tasks.lock();
            if let Some(t) = guard
                .iter_mut()
                .find(|x| x.id == task_id && x.worker_gen == worker_gen)
            {
                t.downloaded_bytes = pre_existing;
            }
        }
        let mut speed_window_start = Instant::now();
        let mut speed_window_bytes: u64 = 0;
        let mut ewma_speed_bps: f64 = 0.0;

        for (shard_idx, (rel_path, url)) in file
            .shard_filenames
            .iter()
            .zip(file.download_urls.iter())
            .enumerate()
        {
            let dest = match safe_join_relative(&repo_dir, rel_path) {
                Ok(p) => p,
                Err(e) => {
                    mark_failed_if_gen(&tasks, task_id, worker_gen, e);
                    return;
                }
            };
            match poll_worker_control(&tasks, task_id, worker_gen) {
                WorkerControl::Continue => {}
                WorkerControl::Paused | WorkerControl::Superseded => return,
                WorkerControl::Cancelled => {
                    let _ = fs::remove_file(part_path_for(&dest));
                    return;
                }
            }

            if let Some(parent) = dest.parent()
                && let Err(e) = fs::create_dir_all(parent)
            {
                mark_failed_if_gen(&tasks, task_id, worker_gen, e.to_string());
                return;
            }
            let expected_shard = file.shard_sizes.get(shard_idx).copied().unwrap_or(0);
            // Skip shards already completed on disk during resume/retry.
            if dest.exists() {
                let len = fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);
                if expected_shard == 0 || len == expected_shard {
                    cumulative_done += len;
                    continue;
                }
                // Corrupt/partial final file on disk from older bug: move to .part or remove before retrying.
                let _ = fs::remove_file(&dest);
            }

            let part_path = part_path_for(&dest);
            let mut existing = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
            if expected_shard > 0 && existing == expected_shard {
                if let Err(e) = finalize_part_file(&part_path, &dest) {
                    mark_failed_if_gen(&tasks, task_id, worker_gen, e.to_string());
                    return;
                }
                cumulative_done += expected_shard;
                continue;
            }
            if expected_shard > 0 && existing > expected_shard {
                let _ = fs::remove_file(&part_path);
                existing = 0;
            }

            let mut req = client.get(url);
            if existing > 0 {
                req = req.header("Range", format!("bytes={existing}-"));
            }

            let mut resp = match tokio::time::timeout(
                std::time::Duration::from_secs(30),
                req.send(),
            )
            .await
            {
                Ok(Ok(r)) => r,
                Ok(Err(e)) => {
                    mark_failed_if_gen(&tasks, task_id, worker_gen, e.to_string());
                    return;
                }
                Err(_) => {
                    mark_failed_if_gen(
                        &tasks,
                        task_id,
                        worker_gen,
                        "Connection timed out waiting for server".to_string(),
                    );
                    return;
                }
            };

            // On 416, check Content-Range `bytes */TOTAL` — if `.part` ALREADY matches TOTAL, promote it instead of wiping!
            if resp.status().as_u16() == 416 && existing > 0 {
                let server_total = resp
                    .headers()
                    .get("content-range")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.rsplit('/').next())
                    .and_then(|n| n.trim().parse::<u64>().ok())
                    .unwrap_or(expected_shard);
                if server_total > 0 && existing == server_total {
                    if let Err(e) = finalize_part_file(&part_path, &dest) {
                        mark_failed_if_gen(&tasks, task_id, worker_gen, e.to_string());
                        return;
                    }
                    cumulative_done += server_total;
                    continue;
                }
                let _ = fs::remove_file(&part_path);
                existing = 0;
                resp = match tokio::time::timeout(
                    std::time::Duration::from_secs(30),
                    client.get(url).send(),
                )
                .await
                {
                    Ok(Ok(r)) => r,
                    Ok(Err(e)) => {
                        mark_failed_if_gen(&tasks, task_id, worker_gen, e.to_string());
                        return;
                    }
                    Err(_) => {
                        mark_failed_if_gen(
                            &tasks,
                            task_id,
                            worker_gen,
                            "Connection timed out waiting for server".to_string(),
                        );
                        return;
                    }
                };
            }

            let append = resp.status().as_u16() == 206;
            if !resp.status().is_success() {
                mark_failed_if_gen(
                    &tasks,
                    task_id,
                    worker_gen,
                    format!("HTTP {}", resp.status()),
                );
                return;
            }
            if append {
                // Verify Content-Range starts at our exact existing byte offset before appending!
                let range_ok = resp
                    .headers()
                    .get("content-range")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.strip_prefix("bytes "))
                    .and_then(|s| s.split('-').next())
                    .and_then(|n| n.trim().parse::<u64>().ok())
                    .is_some_and(|start| start == existing);
                if !range_ok {
                    mark_failed_if_gen(
                        &tasks,
                        task_id,
                        worker_gen,
                        "Server returned mismatched Content-Range offset on resume".to_string(),
                    );
                    return;
                }
            }
            let expected_final_shard_bytes = if expected_shard > 0 {
                expected_shard
            } else if let Some(clen) = resp.content_length() {
                if append { existing + clen } else { clen }
            } else {
                0
            };

            if file.shard_filenames.len() == 1
                && let Some(clen) = resp.content_length()
            {
                let real_total = if append { existing + clen } else { clen };
                let mut guard = tasks.lock();
                if let Some(t) = guard
                    .iter_mut()
                    .find(|x| x.id == task_id && x.worker_gen == worker_gen)
                    && t.total_bytes == 0
                {
                    t.total_bytes = real_total;
                }
            }

            let mut file_handle = match OpenOptions::new()
                .create(true)
                .write(true)
                .append(append)
                .truncate(!append)
                .open(&part_path)
            {
                Ok(f) => f,
                Err(e) => {
                    mark_failed_if_gen(&tasks, task_id, worker_gen, e.to_string());
                    return;
                }
            };

            if append {
                cumulative_done += existing;
            }

            let mut stream = resp;
            loop {
                match poll_worker_control(&tasks, task_id, worker_gen) {
                    WorkerControl::Continue => {}
                    WorkerControl::Paused | WorkerControl::Superseded => {
                        let _ = file_handle.flush();
                        return;
                    }
                    WorkerControl::Cancelled => {
                        drop(file_handle);
                        let _ = fs::remove_file(&part_path);
                        return;
                    }
                }
                let next_chunk = tokio::time::timeout(
                    std::time::Duration::from_secs(45),
                    stream.chunk(),
                )
                .await;
                match next_chunk {
                    Ok(Ok(Some(chunk))) => {
                        if let Err(e) = file_handle.write_all(&chunk) {
                            mark_failed_if_gen(&tasks, task_id, worker_gen, e.to_string());
                            return;
                        }
                        let chunk_len = chunk.len() as u64;
                        cumulative_done += chunk_len;
                        speed_window_bytes += chunk_len;
                        let win_secs = speed_window_start.elapsed().as_secs_f64();
                        if win_secs >= 0.35 || ewma_speed_bps == 0.0 {
                            let inst = (speed_window_bytes as f64) / win_secs.max(0.05);
                            ewma_speed_bps = if ewma_speed_bps == 0.0 {
                                inst
                            } else {
                                ewma_speed_bps * 0.65 + inst * 0.35
                            };
                            if win_secs >= 0.5 {
                                speed_window_start = Instant::now();
                                speed_window_bytes = 0;
                            }
                        }
                        let mut guard = tasks.lock();
                        if let Some(t) = guard
                            .iter_mut()
                            .find(|x| x.id == task_id && x.worker_gen == worker_gen)
                        {
                            t.downloaded_bytes = cumulative_done;
                            t.speed_bps = ewma_speed_bps;
                        }
                    }
                    Ok(Ok(None)) => break,
                    Ok(Err(e)) => {
                        let _ = file_handle.flush();
                        mark_failed_if_gen(&tasks, task_id, worker_gen, e.to_string());
                        return;
                    }
                    Err(_) => {
                        let _ = file_handle.flush();
                        mark_failed_if_gen(
                            &tasks,
                            task_id,
                            worker_gen,
                            "Download stream stalled (45s idle timeout)".to_string(),
                        );
                        return;
                    }
                }
            }

            if let Err(e) = file_handle.flush() {
                mark_failed_if_gen(&tasks, task_id, worker_gen, e.to_string());
                return;
            }
            drop(file_handle);
            let actual_part_len = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
            if expected_final_shard_bytes > 0 && actual_part_len != expected_final_shard_bytes {
                mark_failed_if_gen(
                    &tasks,
                    task_id,
                    worker_gen,
                    format!(
                        "Truncated download ({actual_part_len} / {expected_final_shard_bytes} bytes) — click Resume to continue"
                    ),
                );
                return;
            }
            if let Err(e) = finalize_part_file(&part_path, &dest) {
                mark_failed_if_gen(&tasks, task_id, worker_gen, e.to_string());
                return;
            }
        }

        {
            let mut guard = tasks.lock();
            if let Some(t) = guard
                .iter_mut()
                .find(|x| x.id == task_id && x.worker_gen == worker_gen)
                && t.state == DownloadState::Downloading
            {
                t.state = DownloadState::Completed;
                t.downloaded_bytes = t.total_bytes.max(cumulative_done);
                t.speed_bps = 0.0;
            }
        }
    });
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WorkerControl {
    Continue,
    Paused,
    Cancelled,
    Superseded,
}

fn poll_worker_control(
    tasks: &Arc<Mutex<Vec<DownloadTask>>>,
    id: u64,
    worker_gen: u64,
) -> WorkerControl {
    let guard = tasks.lock();
    let Some(t) = guard.iter().find(|t| t.id == id) else {
        return WorkerControl::Cancelled;
    };
    if t.worker_gen != worker_gen {
        return WorkerControl::Superseded;
    }
    match t.state {
        DownloadState::Downloading => WorkerControl::Continue,
        DownloadState::Paused => WorkerControl::Paused,
        DownloadState::Cancelled => WorkerControl::Cancelled,
        DownloadState::Completed | DownloadState::Failed => WorkerControl::Superseded,
    }
}

fn worker_is_active(tasks: &Arc<Mutex<Vec<DownloadTask>>>, id: u64, worker_gen: u64) -> bool {
    poll_worker_control(tasks, id, worker_gen) == WorkerControl::Continue
}

fn mark_failed_if_gen(
    tasks: &Arc<Mutex<Vec<DownloadTask>>>,
    id: u64,
    worker_gen: u64,
    msg: String,
) {
    let mut g = tasks.lock();
    if let Some(t) = g.iter_mut().find(|t| t.id == id && t.worker_gen == worker_gen) {
        t.state = DownloadState::Failed;
        t.speed_bps = 0.0;
        t.error = Some(msg);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeric_and_date_sorts_rank_accurately() {
        let mut repos = vec![
            HfRepoSummary {
                id: "a/nine-hundred".into(),
                downloads: 900,
                likes: 9,
                created_at: "2026-10-01T00:00:00.000Z".into(),
                last_modified: "2026-12-05T00:00:00.000Z".into(),
                trending_score: 5.0,
                ..Default::default()
            },
            HfRepoSummary {
                id: "b/two-thousand".into(),
                downloads: 2000,
                likes: 120,
                created_at: "2026-12-01T00:00:00.000Z".into(),
                last_modified: "2026-12-01T00:00:00.000Z".into(),
                trending_score: 42.5,
                ..Default::default()
            },
        ];

        sort_repos(&mut repos, "downloads");
        assert_eq!(repos[0].id, "b/two-thousand");

        sort_repos(&mut repos, "likes");
        assert_eq!(repos[0].id, "b/two-thousand");

        sort_repos(&mut repos, "createdAt");
        assert_eq!(repos[0].id, "b/two-thousand");

        // lastModified must rank a/nine-hundred (Dec 5) ahead of b/two-thousand (Dec 1).
        sort_repos(&mut repos, "lastModified");
        assert_eq!(repos[0].id, "a/nine-hundred");

        sort_repos(&mut repos, "trendingScore");
        assert_eq!(repos[0].id, "b/two-thousand");
    }

    #[test]
    fn under_12b_filter_rejects_large_moe_and_unknown_params() {
        let moe_35b_active_3b = HfRepoSummary {
            id: "unsloth/Qwen4-35B-A3B-GGUF".into(),
            has_gguf_files: true,
            param_count_b: Some(35.0),
            active_params_b: Some(3.0),
            ..Default::default()
        };
        assert!(!is_usable_under_12b(&moe_35b_active_3b));

        let unknown_params = HfRepoSummary {
            id: "org/mystery-model-GGUF".into(),
            has_gguf_files: true,
            param_count_b: None,
            ..Default::default()
        };
        assert!(!is_usable_under_12b(&unknown_params));

        let moe_8b_active_1_3b = HfRepoSummary {
            id: "org/LingLoop-8B-A1.3B-GGUF".into(),
            has_gguf_files: true,
            param_count_b: Some(7.9),
            active_params_b: Some(1.3),
            ..Default::default()
        };
        assert!(is_usable_under_12b(&moe_8b_active_1_3b));

        assert_eq!(parse_params_from_text("Mixtral-8x7B-GGUF"), (Some(56.0), None));
        assert_eq!(
            parse_params_from_text("Qwen3-30B-A3B-GGUF"),
            (Some(30.0), Some(3.0))
        );
    }

    #[test]
    fn utc_new_vs_updated_recently_distinction() {
        let now = DateTime::parse_from_rfc3339("2026-12-06T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        // Created 5 days ago -> NEW
        assert_eq!(
            repo_freshness_at("2026-12-01T00:00:00Z", "2026-12-05T00:00:00Z", now),
            Some(RepoFreshness::New)
        );
        // Created 200 days ago, modified 2 days ago -> Updated Recently (NOT New)
        assert_eq!(
            repo_freshness_at("2026-05-01T00:00:00Z", "2026-12-04T00:00:00Z", now),
            Some(RepoFreshness::UpdatedRecently)
        );
        // Both old -> None
        assert_eq!(
            repo_freshness_at("2025-01-01T00:00:00Z", "2025-06-01T00:00:00Z", now),
            None
        );
    }

    #[test]
    fn download_pause_stop_and_http_range_resume_work() {
        use crate::types::FitStatus;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let dir = std::env::temp_dir().join(format!(
            "lcs_dl_test_{}",
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(1)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let repo_dir = dir.join("org").join("demo");
        fs::create_dir_all(&repo_dir).unwrap();
        let part_path = repo_dir.join("model.gguf.part");
        fs::write(&part_path, b"HELLO_").unwrap();

        let rt = tokio::runtime::Runtime::new().unwrap();
        let listener = rt.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = rt.spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 2048];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                assert!(
                    req.to_ascii_lowercase().contains("range: bytes=6-"),
                    "Expected Range resume header, got: {req}"
                );
                let body = b"WORLD";
                let resp = format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 6-10/11\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.write_all(body).await;
            }
        });

        let tasks = Arc::new(Mutex::new(Vec::new()));
        let spec = HfModelFile {
            label: "Q4".into(),
            shard_filenames: vec!["model.gguf".into()],
            shard_sizes: vec![11],
            download_urls: vec![format!("http://127.0.0.1:{port}/model.gguf")],
            size_bytes: 11,
            quant: "Q4_K_M".into(),
            is_mmproj: false,
            fit_status: FitStatus::FullGpuOffload,
        };
        {
            let mut g = tasks.lock();
            g.push(DownloadTask::new(
                1,
                "org/demo".into(),
                "Q4".into(),
                11,
                6,
                DownloadState::Paused,
                None,
                repo_dir.to_string_lossy().to_string(),
                dir.to_string_lossy().to_string(),
                spec.clone(),
            ));
        }

        // Resume paused task via Range request -> completes cleanly & merges HELLO_ + WORLD
        resume_model_download(&rt, Arc::clone(&tasks), 1);
        for _ in 0..80 {
            if tasks.lock()[0].state == DownloadState::Completed {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        assert_eq!(tasks.lock()[0].state, DownloadState::Completed);
        let merged = fs::read(repo_dir.join("model.gguf")).unwrap();
        assert_eq!(&merged, b"HELLO_WORLD");
        let _ = rt.block_on(srv);

        // Verify pause, stop, dedup & .part naming cleanup
        let part2 = part_path_for(&repo_dir.join("other.v1.5.gguf"));
        assert_eq!(part2.file_name().unwrap().to_str().unwrap(), "other.v1.5.gguf.part");
        fs::write(&part2, b"PARTIAL").unwrap();
        {
            let mut g = tasks.lock();
            g.push(DownloadTask::new(
                2,
                "org/demo".into(),
                "Q5".into(),
                100,
                7,
                DownloadState::Downloading,
                None,
                repo_dir.to_string_lossy().to_string(),
                dir.to_string_lossy().to_string(),
                HfModelFile {
                    label: "Q5".into(),
                    shard_filenames: vec!["other.v1.5.gguf".into()],
                    shard_sizes: vec![100],
                    download_urls: vec!["http://127.0.0.1:1/other.v1.5.gguf".into()],
                    size_bytes: 100,
                    quant: "Q5_K_M".into(),
                    is_mmproj: false,
                    fit_status: crate::types::FitStatus::FullGpuOffload,
                },
            ));
        }
        pause_model_download(&tasks, 2);
        assert_eq!(tasks.lock()[1].state, DownloadState::Paused);
        assert!(part2.exists());

        stop_model_download(&tasks, 2);
        assert_eq!(tasks.lock()[1].state, DownloadState::Cancelled);
        assert!(!part2.exists());

        // Deduplicated start_model_download returns existing task id rather than cloning
        let returned_id = start_model_download(
            &rt,
            Arc::clone(&tasks),
            99,
            "org/demo".into(),
            spec,
            dir.to_string_lossy().to_string(),
        );
        assert_eq!(returned_id, 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn downloads_drawer_clear_inactive_and_remove_task() {
        let tasks = Arc::new(Mutex::new(vec![
            DownloadTask::new(
                10,
                "a/b".into(),
                "Q4".into(),
                100,
                100,
                DownloadState::Completed,
                None,
                "C:\\tmp".into(),
                "C:\\tmp".into(),
                HfModelFile {
                    label: "Q4".into(),
                    shard_filenames: vec!["a.gguf".into()],
                    shard_sizes: vec![100],
                    download_urls: vec!["http://127.0.0.1:1/a.gguf".into()],
                    size_bytes: 100,
                    quant: "Q4_K_M".into(),
                    is_mmproj: false,
                    fit_status: crate::types::FitStatus::FullGpuOffload,
                },
            ),
            DownloadTask::new(
                11,
                "c/d".into(),
                "Q5".into(),
                100,
                10,
                DownloadState::Paused,
                None,
                "C:\\tmp".into(),
                "C:\\tmp".into(),
                HfModelFile {
                    label: "Q5".into(),
                    shard_filenames: vec!["b.gguf".into()],
                    shard_sizes: vec![100],
                    download_urls: vec!["http://127.0.0.1:1/b.gguf".into()],
                    size_bytes: 100,
                    quant: "Q5_K_M".into(),
                    is_mmproj: false,
                    fit_status: crate::types::FitStatus::FullGpuOffload,
                },
            ),
        ]));
        clear_inactive_downloads(&tasks);
        assert_eq!(tasks.lock().len(), 1);
        assert_eq!(tasks.lock()[0].id, 11);
        remove_download_task(&tasks, 11);
        assert!(tasks.lock().is_empty());
    }
}
