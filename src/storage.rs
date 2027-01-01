use crate::gguf::{estimate_fit, inspect_gguf, infer_quant_from_name, pretty_arch_badge};
use crate::types::*;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use parking_lot::Mutex;
use std::time::UNIX_EPOCH;

static RECOVERY_NOTICES: Mutex<Vec<String>> = parking_lot::const_mutex(Vec::new());

pub fn record_recovery_notice(msg: impl Into<String>) {
    RECOVERY_NOTICES.lock().push(msg.into());
}

pub fn take_recovery_notices() -> Vec<String> {
    std::mem::take(&mut *RECOVERY_NOTICES.lock())
}

pub fn bak_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".bak");
    PathBuf::from(os)
}

pub fn tmp_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

fn unique_tmp_path_for(path: &Path) -> PathBuf {
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let pid = std::process::id();
    let mut os = path.as_os_str().to_os_string();
    os.push(format!(".{pid}.{seq}.tmp"));
    PathBuf::from(os)
}

fn sanitize_storage_stem(raw: &str) -> String {
    let mut safe: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if safe.is_empty() {
        safe.push_str("item");
    }
    let upper = safe.to_ascii_uppercase();
    let is_reserved = matches!(
        upper.as_str(),
        "CON" | "PRN" | "AUX" | "NUL"
            | "COM1" | "COM2" | "COM3" | "COM4" | "COM5" | "COM6" | "COM7" | "COM8" | "COM9"
            | "LPT1" | "LPT2" | "LPT3" | "LPT4" | "LPT5" | "LPT6" | "LPT7" | "LPT8" | "LPT9"
    );
    if is_reserved {
        safe.insert(0, '_');
    }
    safe
}

fn collect_canonical_json_paths(dir: &Path) -> Vec<PathBuf> {
    let mut canonical: std::collections::BTreeSet<PathBuf> = std::collections::BTreeSet::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
            if name.ends_with(".json") {
                canonical.insert(p);
            } else if let Some(base_json) = name.strip_suffix(".bak")
                && base_json.ends_with(".json")
            {
                // Discover .bak-only files left behind if a crash occurred mid-replace!
                canonical.insert(dir.join(base_json));
            }
        }
    }
    canonical.into_iter().collect()
}

pub fn atomic_write_bytes(path: &Path, bytes: &[u8], verify_existing_json: bool) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let tmp = unique_tmp_path_for(path);
    {
        let mut f = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }

    if path.exists() {
        let should_backup = if verify_existing_json {
            fs::read(path)
                .ok()
                .is_some_and(|raw| serde_json::from_slice::<serde::de::IgnoredAny>(&raw).is_ok())
        } else {
            fs::metadata(path).map(|m| m.len() > 0).unwrap_or(false)
        };
        if should_backup {
            let bak = bak_path_for(path);
            let bak_tmp = unique_tmp_path_for(&bak);
            if let Ok(existing_bytes) = fs::read(path)
                && let Ok(mut bf) = fs::OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&bak_tmp)
                && bf.write_all(&existing_bytes).is_ok()
                && bf.sync_all().is_ok()
            {
                drop(bf);
                if fs::rename(&bak_tmp, &bak).is_err() {
                    let _ = fs::remove_file(&bak);
                    let _ = fs::rename(&bak_tmp, &bak);
                }
            }
            let _ = fs::remove_file(&bak_tmp);
        }
    }

    // Retry transient Windows AV/Indexer sharing locks before falling back to replace.
    let mut last_err = None;
    for attempt in 0..4u32 {
        match fs::rename(&tmp, path) {
            Ok(()) => return Ok(()),
            Err(err) => {
                last_err = Some(err);
                if attempt < 3 {
                    std::thread::sleep(std::time::Duration::from_millis(12 * (attempt as u64 + 1)));
                }
            }
        }
    }

    // On Windows fs::rename may fail if destination exists on older filesystems; only replace after backup is written.
    if path.exists() {
        let _ = fs::remove_file(path);
        if fs::rename(&tmp, path).is_ok() {
            return Ok(());
        }
    }
    let _ = fs::remove_file(&tmp);
    Err(last_err.unwrap_or_else(|| std::io::Error::other("atomic rename failed")))
}

pub fn atomic_write_json_pretty<T: Serialize + ?Sized>(path: &Path, value: &T) -> std::io::Result<()> {
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    atomic_write_bytes(path, &bytes, true)
}

pub fn atomic_write_json_compact<T: Serialize + ?Sized>(path: &Path, value: &T) -> std::io::Result<()> {
    let bytes = serde_json::to_vec(value)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    atomic_write_bytes(path, &bytes, true)
}

pub fn load_json_with_bak_fallback<T: DeserializeOwned>(path: &Path) -> Option<T> {
    let bak = bak_path_for(path);
    let label = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("data file");

    match fs::read_to_string(path) {
        Ok(raw) => match serde_json::from_str::<T>(&raw) {
            Ok(val) => Some(val),
            Err(err) => {
                if let Ok(bak_raw) = fs::read_to_string(&bak)
                    && let Ok(bak_val) = serde_json::from_str::<T>(&bak_raw)
                {
                    record_recovery_notice(format!(
                        "Recovered {label} from .bak after parse error ({err})"
                    ));
                    return Some(bak_val);
                }
                record_recovery_notice(format!(
                    "Failed to load {label}: parse error ({err}) and no valid .bak"
                ));
                None
            }
        },
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            if let Ok(bak_raw) = fs::read_to_string(&bak)
                && let Ok(bak_val) = serde_json::from_str::<T>(&bak_raw)
            {
                record_recovery_notice(format!(
                    "Recovered {label} from .bak (primary file missing)"
                ));
                return Some(bak_val);
            }
            None
        }
        Err(err) => {
            if let Ok(bak_raw) = fs::read_to_string(&bak)
                && let Ok(bak_val) = serde_json::from_str::<T>(&bak_raw)
            {
                record_recovery_notice(format!(
                    "Recovered {label} from .bak after read error ({err})"
                ));
                return Some(bak_val);
            }
            record_recovery_notice(format!("Failed to read {label}: {err}"));
            None
        }
    }
}

pub fn app_data_dir() -> PathBuf {
    let base = std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let dir = base.join("LlamaClassicStudio");
    let _ = fs::create_dir_all(dir.join("chats"));
    let _ = fs::create_dir_all(dir.join("presets"));
    let _ = fs::create_dir_all(dir.join("slots"));
    dir
}

pub fn lm_studio_cache_dir() -> PathBuf {
    let home = std::env::var_os("USERPROFILE")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".cache").join("lm-studio")
}

pub fn load_preferences() -> AppPreferences {
    let path = app_data_dir().join("preferences.json");
    load_json_with_bak_fallback::<AppPreferences>(&path).unwrap_or_default()
}

pub fn save_preferences(prefs: &AppPreferences) {
    let path = app_data_dir().join("preferences.json");
    let _ = atomic_write_json_pretty(&path, prefs);
}

pub fn load_home_discovery_cache() -> Option<HomeDiscoveryData> {
    let path = app_data_dir().join("discovery_cache.json");
    load_json_with_bak_fallback(&path)
}

pub fn save_home_discovery_cache(data: &HomeDiscoveryData) {
    let path = app_data_dir().join("discovery_cache.json");
    let _ = atomic_write_json_compact(&path, data);
}

pub fn load_search_cache() -> Option<SearchCacheData> {
    let path = app_data_dir().join("search_cache.json");
    load_json_with_bak_fallback(&path)
}

pub fn save_search_cache(data: &SearchCacheData) {
    let path = app_data_dir().join("search_cache.json");
    let _ = atomic_write_json_compact(&path, data);
}

pub fn clear_hf_caches() {
    for name in ["discovery_cache.json", "search_cache.json"] {
        let p = app_data_dir().join(name);
        let _ = fs::remove_file(&p);
        let _ = fs::remove_file(bak_path_for(&p));
        let _ = fs::remove_file(tmp_path_for(&p));
    }
}

pub fn builtin_presets() -> Vec<PresetConfig> {
    let mut list = Vec::new();

    // 1. Auto (GGUF Jinja) - recommended default for Gemma, DeepSeek, Qwen, Llama 3/4, VL
    let mut auto_load = LoadParams::default();
    auto_load.jinja_auto = true;
    list.push(PresetConfig {
        name: "Auto (GGUF Jinja)".to_string(),
        file_stem: "auto_jinja".to_string(),
        is_builtin: true,
        jinja_auto: true,
        load_params: auto_load,
        inference_params: InferenceParams::default(),
    });

    // 2. ChatML (classic 0.2.28 default)
    let mut chatml_load = LoadParams::default();
    chatml_load.jinja_auto = false;
    list.push(PresetConfig {
        name: "ChatML".to_string(),
        file_stem: "chatml".to_string(),
        is_builtin: true,
        jinja_auto: false,
        load_params: chatml_load,
        inference_params: InferenceParams::default(),
    });

    // 3. Gemma Instruct
    let mut gemma_inf = InferenceParams::default();
    gemma_inf.input_prefix = "<start_of_turn>user\n".to_string();
    gemma_inf.input_suffix = "<end_of_turn>\n<start_of_turn>model\n".to_string();
    gemma_inf.pre_prompt_prefix = String::new();
    gemma_inf.pre_prompt_suffix = String::new();
    gemma_inf.antiprompt = vec!["<end_of_turn>".to_string(), "<start_of_turn>user".to_string()];
    list.push(PresetConfig {
        name: "Google Gemma Instruct".to_string(),
        file_stem: "google_gemma_instruct".to_string(),
        is_builtin: true,
        jinja_auto: true,
        load_params: LoadParams::default(),
        inference_params: gemma_inf,
    });

    // 4. DeepSeek R1 / Chat
    let mut ds_inf = InferenceParams::default();
    ds_inf.temp = 0.6;
    ds_inf.top_p = 0.95;
    list.push(PresetConfig {
        name: "DeepSeek R1 / V3 (Jinja)".to_string(),
        file_stem: "deepseek_r1".to_string(),
        is_builtin: true,
        jinja_auto: true,
        load_params: LoadParams::default(),
        inference_params: ds_inf,
    });

    list
}

#[derive(Deserialize)]
struct LmPresetFile {
    name: Option<String>,
    #[serde(default)]
    load_params: Option<serde_json::Value>,
    #[serde(default)]
    inference_params: Option<serde_json::Value>,
}

fn apply_lm_load_params(dst: &mut LoadParams, v: &serde_json::Value) {
    if let Some(n) = v.get("n_ctx").and_then(|x| x.as_u64()) {
        dst.n_ctx = n as u32;
    }
    if let Some(n) = v.get("n_batch").and_then(|x| x.as_u64()) {
        dst.n_batch = n as u32;
    }
    if let Some(n) = v.get("n_gpu_layers").and_then(|x| x.as_i64()) {
        dst.n_gpu_layers = n as i32;
        dst.gpu_offload_enabled = n != 0;
    }
    if let Some(b) = v.get("use_mlock").and_then(|x| x.as_bool()) {
        dst.use_mlock = b;
    }
    if let Some(b) = v.get("use_mmap").and_then(|x| x.as_bool()) {
        dst.use_mmap = b;
    }
    if let Some(f) = v.get("rope_freq_base").and_then(|x| x.as_f64()) {
        dst.rope_freq_base = f as f32;
    }
    if let Some(f) = v.get("rope_freq_scale").and_then(|x| x.as_f64()) {
        dst.rope_freq_scale = f as f32;
    }
}

fn apply_lm_inference_params(dst: &mut InferenceParams, v: &serde_json::Value) {
    if let Some(n) = v.get("n_threads").and_then(|x| x.as_u64()) {
        dst.n_threads = n as u32;
    }
    if let Some(n) = v.get("n_predict").and_then(|x| x.as_i64()) {
        dst.n_predict = n as i32;
    }
    if let Some(n) = v.get("top_k").and_then(|x| x.as_i64()) {
        dst.top_k = n as i32;
    }
    if let Some(f) = v.get("min_p").and_then(|x| x.as_f64()) {
        dst.min_p = f as f32;
    }
    if let Some(f) = v.get("top_p").and_then(|x| x.as_f64()) {
        dst.top_p = f as f32;
    }
    if let Some(f) = v.get("temp").and_then(|x| x.as_f64()) {
        dst.temp = f as f32;
    }
    if let Some(f) = v.get("repeat_penalty").and_then(|x| x.as_f64()) {
        dst.repeat_penalty = f as f32;
    }
    if let Some(f) = v.get("presence_penalty").and_then(|x| x.as_f64()) {
        dst.presence_penalty = f as f32;
    }
    if let Some(f) = v.get("frequency_penalty").and_then(|x| x.as_f64()) {
        dst.frequency_penalty = f as f32;
    }
    if let Some(n) = v.get("repeat_last_n").and_then(|x| x.as_i64()) {
        dst.repeat_last_n = n as i32;
    }
    if let Some(s) = v.get("input_prefix").and_then(|x| x.as_str()) {
        dst.input_prefix = s.to_string();
    }
    if let Some(s) = v.get("input_suffix").and_then(|x| x.as_str()) {
        dst.input_suffix = s.to_string();
    }
    if let Some(s) = v.get("pre_prompt").and_then(|x| x.as_str()) {
        dst.pre_prompt = s.to_string();
    }
    if let Some(s) = v.get("pre_prompt_prefix").and_then(|x| x.as_str()) {
        dst.pre_prompt_prefix = s.to_string();
    }
    if let Some(s) = v.get("pre_prompt_suffix").and_then(|x| x.as_str()) {
        dst.pre_prompt_suffix = s.to_string();
    }
    if let Some(arr) = v.get("antiprompt").and_then(|x| x.as_array()) {
        dst.antiprompt = arr
            .iter()
            .filter_map(|i| i.as_str().map(str::to_string))
            .collect();
    }
}

pub fn load_presets() -> Vec<PresetConfig> {
    let mut presets = builtin_presets();
    let mut seen: HashSet<String> = presets.iter().map(|p| p.name.to_lowercase()).collect();

    let dir = app_data_dir().join("presets");
    for p in collect_canonical_json_paths(&dir) {
        if let Some(preset) = load_json_with_bak_fallback::<PresetConfig>(&p) {
            let key = preset.name.to_lowercase();
            if seen.contains(&key) {
                if let Some(existing) = presets.iter_mut().find(|x| x.name.to_lowercase() == key) {
                    *existing = preset;
                }
            } else {
                seen.insert(key);
                presets.push(preset);
            }
        }
    }
    presets
}

pub fn save_preset(preset: &PresetConfig) {
    let safe_stem = sanitize_storage_stem(&preset.file_stem);
    let path = app_data_dir().join("presets").join(format!("{safe_stem}.json"));
    let _ = atomic_write_json_pretty(&path, preset);
}

pub fn save_chat(chat: &ChatSession) {
    let safe_id = sanitize_storage_stem(&chat.id);
    let path = app_data_dir().join("chats").join(format!("{safe_id}.json"));
    let _ = atomic_write_json_pretty(&path, chat);
}

pub fn delete_summary_file_in(base: &Path, summary_id: &str) {
    let path = summary_record_path_in(base, summary_id);
    let _ = fs::remove_file(&path);
    let _ = fs::remove_file(bak_path_for(&path));
    let _ = fs::remove_file(tmp_path_for(&path));
}

pub fn delete_chat_file(chat_id: &str) {
    let safe_id = sanitize_storage_stem(chat_id);
    let base = app_data_dir();
    let path = base.join("chats").join(format!("{safe_id}.json"));
    let _ = fs::remove_file(&path);
    let _ = fs::remove_file(bak_path_for(&path));
    let _ = fs::remove_file(tmp_path_for(&path));
    // Also prune any orphaned summary files belonging to this deleted chat.
    let sums = load_all_summaries_from(&base);
    for (sid, rec) in sums {
        if rec.source_chat_id == chat_id {
            delete_summary_file_in(&base, &sid);
        }
    }
}

pub fn load_chats() -> Vec<ChatSession> {
    let mut chats = Vec::new();
    let dir = app_data_dir().join("chats");
    for p in collect_canonical_json_paths(&dir) {
        if let Some(chat) = load_json_with_bak_fallback::<ChatSession>(&p) {
            chats.push(chat);
        }
    }
    chats.sort_by(|a, b| b.created_at.cmp(&a.created_at));
    if chats.is_empty() {
        let c = ChatSession::default();
        save_chat(&c);
        chats.push(c);
    }
    chats
}

pub fn story_folders_path_in(base: &Path) -> PathBuf {
    base.join("story_folders.json")
}

pub fn summaries_dir_in(base: &Path) -> PathBuf {
    let dir = base.join("summaries");
    let _ = fs::create_dir_all(&dir);
    dir
}

pub fn load_story_folders_from(base: &Path) -> Vec<crate::types::StoryFolder> {
    let path = story_folders_path_in(base);
    let mut folders: Vec<crate::types::StoryFolder> =
        load_json_with_bak_fallback(&path).unwrap_or_default();
    folders.sort_by(|a, b| b.created_at.cmp(&a.created_at));
    folders
}

pub fn save_story_folders_to(base: &Path, folders: &[crate::types::StoryFolder]) {
    let _ = fs::create_dir_all(base);
    let _ = atomic_write_json_pretty(&story_folders_path_in(base), folders);
}

pub fn load_story_folders() -> Vec<crate::types::StoryFolder> {
    load_story_folders_from(&app_data_dir())
}

pub fn save_story_folders(folders: &[crate::types::StoryFolder]) {
    save_story_folders_to(&app_data_dir(), folders);
}

pub fn summary_record_path_in(base: &Path, summary_id: &str) -> PathBuf {
    let safe_id: String = summary_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    summaries_dir_in(base).join(format!("{safe_id}.json"))
}

pub fn save_summary_record_to(base: &Path, record: &crate::types::ConversationSummaryRecord) {
    let path = summary_record_path_in(base, &record.summary_id);
    let _ = atomic_write_json_pretty(&path, record);
}

pub fn load_summary_record_from(
    base: &Path,
    summary_id: &str,
) -> Option<crate::types::ConversationSummaryRecord> {
    load_json_with_bak_fallback(&summary_record_path_in(base, summary_id))
}

pub fn load_all_summaries_from(
    base: &Path,
) -> std::collections::HashMap<String, crate::types::ConversationSummaryRecord> {
    let mut map = std::collections::HashMap::new();
    let dir = summaries_dir_in(base);
    for path in collect_canonical_json_paths(&dir) {
        if let Some(rec) =
            load_json_with_bak_fallback::<crate::types::ConversationSummaryRecord>(&path)
        {
            map.insert(rec.summary_id.clone(), rec);
        }
    }
    map
}

pub fn save_summary_record(record: &crate::types::ConversationSummaryRecord) {
    save_summary_record_to(&app_data_dir(), record);
}

pub fn load_all_summaries(
) -> std::collections::HashMap<String, crate::types::ConversationSummaryRecord> {
    load_all_summaries_from(&app_data_dir())
}

pub fn load_historical_models_from(base: &Path) -> Vec<crate::types::HistoricalModelEntry> {
    let path = base.join("historical_models.json");
    let mut list: Vec<crate::types::HistoricalModelEntry> =
        load_json_with_bak_fallback(&path).unwrap_or_default();
    list.sort_by(|a, b| b.last_used_at.cmp(&a.last_used_at));
    list
}

pub fn save_historical_models_to(base: &Path, entries: &[crate::types::HistoricalModelEntry]) {
    let _ = fs::create_dir_all(base);
    let _ = atomic_write_json_pretty(&base.join("historical_models.json"), entries);
}

pub fn load_historical_models() -> Vec<crate::types::HistoricalModelEntry> {
    load_historical_models_from(&app_data_dir())
}

pub fn save_historical_models(entries: &[crate::types::HistoricalModelEntry]) {
    save_historical_models_to(&app_data_dir(), entries);
}

pub fn user_stats_path_in(base: &Path) -> PathBuf {
    base.join("user_stats.json")
}

/// Imports presets and conversations from C:\Users\<user>\.cache\lm-studio.
pub fn import_from_lm_studio() -> (usize, usize) {
    let cache = lm_studio_cache_dir();
    let mut imported_presets = 0usize;
    let mut imported_chats = 0usize;

    // 1. Import config-presets/*.preset.json
    let preset_dir = cache.join("config-presets");
    if let Ok(entries) = fs::read_dir(&preset_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !name.ends_with(".preset.json") {
                continue;
            }
            if let Ok(raw) = fs::read_to_string(&path)
                && let Ok(parsed) = serde_json::from_str::<LmPresetFile>(&raw)
            {
                let stem = name.trim_end_matches(".preset.json").to_string();
                let mut preset = PresetConfig {
                    name: parsed.name.unwrap_or_else(|| stem.clone()),
                    file_stem: format!("lm_{stem}"),
                    is_builtin: false,
                    jinja_auto: false,
                    load_params: LoadParams::default(),
                    inference_params: InferenceParams::default(),
                };
                preset.load_params.jinja_auto = false;
                if let Some(lp) = &parsed.load_params {
                    apply_lm_load_params(&mut preset.load_params, lp);
                }
                if let Some(ip) = &parsed.inference_params {
                    apply_lm_inference_params(&mut preset.inference_params, ip);
                }
                save_preset(&preset);
                imported_presets += 1;
            }
        }
    }

    // 2. Import conversations/*.conversation.json (preserves branches/versions & notes)
    let mut seen_ids: HashSet<String> = fs::read_dir(app_data_dir().join("chats"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            e.path()
                .file_stem()
                .and_then(|s| s.to_str())
                .map(str::to_string)
        })
        .collect();
    let conv_dir = cache.join("conversations");
    if let Ok(entries) = fs::read_dir(&conv_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !fname.ends_with(".conversation.json") {
                continue;
            }
            let chat_id = format!("lm_{}", fname.trim_end_matches(".conversation.json"));
            if seen_ids.contains(&chat_id) {
                continue;
            }
            if let Ok(raw) = fs::read_to_string(&path)
                && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
            {
                let mut chat = ChatSession::default();
                chat.id = chat_id.clone();
                chat.title = val
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("Imported Chat")
                    .to_string();
                chat.created_at = val
                    .get("createdAt")
                    .and_then(|v| v.as_i64())
                    .unwrap_or_else(|| chrono::Utc::now().timestamp_millis());
                chat.system_prompt = val
                    .get("systemPrompt")
                    .and_then(|v| v.as_str())
                    .unwrap_or(&chat.system_prompt)
                    .to_string();
                chat.notes = val
                    .get("notes")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if let Some(preset) = val.get("preset").and_then(|v| v.as_str())
                    && !preset.is_empty()
                {
                    chat.preset_name = preset.to_string();
                }

                if let Some(lm) = val.get("lastUsedModel") {
                    if let Some(s) = lm.as_str() {
                        chat.last_model_path = s.to_string();
                    } else if let Some(s) = lm.get("path").and_then(|p| p.as_str()) {
                        chat.last_model_path = s.to_string();
                    } else if let Some(s) = lm.get("indexedModelIdentifier").and_then(|p| p.as_str()) {
                        let base = cache.join("models").join(s);
                        if base.exists() {
                            chat.last_model_path = base.to_string_lossy().to_string();
                        }
                    }
                }
                let mut next_msg_id = 1u64;
                if let Some(msgs) = val.get("messages").and_then(|m| m.as_array()) {
                    for m in msgs {
                        if let Some(versions) = m.get("versions").and_then(|v| v.as_array()) {
                            let mut parsed_versions = Vec::new();
                            let mut role = Role::User;
                            for ver in versions {
                                let r_str = ver.get("role").and_then(|r| r.as_str()).unwrap_or("user");
                                role = match r_str {
                                    "assistant" => Role::Assistant,
                                    "system" => Role::System,
                                    _ => Role::User,
                                };
                                let text = if let Some(arr) = ver.get("content").and_then(|c| c.as_array()) {
                                    arr.iter()
                                        .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                                        .collect::<Vec<_>>()
                                        .join("\n")
                                } else if let Some(s) = ver.get("content").and_then(|c| c.as_str()) {
                                    s.to_string()
                                } else {
                                    String::new()
                                };
                                parsed_versions.push(MessageVersion {
                                    content: text,
                                    reasoning: None,
                                    attachments: Vec::new(),
                                    tokens_per_sec: None,
                                    ttft_secs: None,
                                    gen_secs: None,
                                    stop_reason: None,
                                    created_at: chat.created_at,
                                });
                            }
                            if !parsed_versions.is_empty() {
                                let sel = m
                                    .get("currentlySelected")
                                    .and_then(|s| s.as_u64())
                                    .unwrap_or(0) as usize;
                                chat.messages.push(ChatMessage {
                                    id: next_msg_id,
                                    role,
                                    selected_version: sel.min(parsed_versions.len() - 1),
                                    versions: parsed_versions,
                                });
                                next_msg_id += 1;
                            }
                        }
                    }
                }

                save_chat(&chat);
                seen_ids.insert(chat_id);
                imported_chats += 1;
            }
        }
    }

    // 3. Import legacy pre-0.3 chats/*.chat.json if not empty
    let chats_dir = cache.join("chats");
    if let Ok(entries) = fs::read_dir(&chats_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !fname.ends_with(".chat.json")
                || fname.ends_with(".config.chat.json")
                || fname.ends_with(".metadata.chat.json")
            {
                continue;
            }
            let stem = fname.trim_end_matches(".chat.json");
            let chat_id = format!("lm_legacy_{stem}");
            if seen_ids.contains(&chat_id) {
                continue;
            }
            if let Ok(raw) = fs::read_to_string(&path)
                && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
            {
                let mut chat = ChatSession::default();
                chat.id = chat_id.clone();
                chat.created_at = stem.parse::<i64>().unwrap_or(chat.created_at);
                if let Some(msgs) = val.get("messages").and_then(|m| m.as_array()) {
                    for (idx, m) in msgs.iter().enumerate() {
                        let role = match m.get("role").and_then(|r| r.as_str()).unwrap_or("user") {
                            "assistant" => Role::Assistant,
                            "system" => Role::System,
                            _ => Role::User,
                        };
                        let content = m.get("content").and_then(|c| c.as_str()).unwrap_or("").to_string();
                        if idx == 0 && role == Role::User && !content.is_empty() {
                            let preview: String = content.chars().take(40).collect();
                            chat.title = preview.replace('\n', " ");
                        }
                        chat.messages.push(ChatMessage {
                            id: (idx + 1) as u64,
                            role,
                            versions: vec![MessageVersion {
                                content,
                                reasoning: None,
                                attachments: Vec::new(),
                                tokens_per_sec: None,
                                ttft_secs: None,
                                gen_secs: None,
                                stop_reason: None,
                                created_at: chat.created_at,
                            }],
                            selected_version: 0,
                        });
                    }
                }
                if !chat.messages.is_empty() {
                    save_chat(&chat);
                    seen_ids.insert(chat_id);
                    imported_chats += 1;
                }
            }
        }
    }

    (imported_presets, imported_chats)
}

fn collect_ggufs(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut visited = HashSet::new();
    collect_ggufs_bounded(dir, 0, &mut visited, out);
}

fn collect_ggufs_bounded(
    dir: &Path,
    depth: usize,
    visited: &mut HashSet<PathBuf>,
    out: &mut Vec<PathBuf>,
) {
    if depth > 12 {
        return;
    }
    let canon = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    if !visited.insert(canon) {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_ggufs_bounded(&p, depth + 1, visited, out);
        } else if p
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false)
        {
            out.push(p);
        }
    }
}

fn split_shard_key(file_name: &str) -> Option<(String, u32)> {
    // Matches Foo-00001-of-00003.gguf -> ("Foo", 1)
    let stem = file_name.strip_suffix(".gguf").or_else(|| file_name.strip_suffix(".GGUF"))?;
    let of_pos = stem.rfind("-of-")?;
    let part_start = stem[..of_pos].rfind('-')?;
    let part_num: u32 = stem[part_start + 1..of_pos].parse().ok()?;
    let _total_num: u32 = stem[of_pos + 4..].parse().ok()?;
    Some((stem[..part_start].to_string(), part_num))
}

pub fn scan_local_models(
    root: &str,
    vram_total_mb: f32,
    ram_total_gb: f32,
    default_presets: &BTreeMap<String, String>,
) -> Vec<LocalModelInfo> {
    let root_path = Path::new(root);
    let mut all_paths = Vec::new();
    collect_ggufs(root_path, &mut all_paths);
    all_paths.sort();

    // Group split shards by folder + base stem
    let mut grouped: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
    for p in all_paths {
        let parent = p.parent().map(|d| d.to_string_lossy().to_string()).unwrap_or_default();
        let fname = p.file_name().and_then(|f| f.to_str()).unwrap_or_default();
        let key = if let Some((base, _)) = split_shard_key(fname) {
            format!("{parent}::{base}")
        } else {
            p.to_string_lossy().to_string()
        };
        grouped.entry(key).or_default().push(p);
    }

    // Index all mmproj files per directory
    let mut mmprojs_by_dir: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for paths in grouped.values() {
        if let Some(first) = paths.first() {
            let fname = first.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            if fname.contains("mmproj") {
                let dir = first.parent().map(|d| d.to_string_lossy().to_string()).unwrap_or_default();
                mmprojs_by_dir
                    .entry(dir)
                    .or_default()
                    .push(first.to_string_lossy().to_string());
            }
        }
    }

    let mut models = Vec::new();
    for (_, mut paths) in grouped {
        paths.sort();
        let primary = &paths[0];
        let size_bytes: u64 = paths
            .iter()
            .filter_map(|p| fs::metadata(p).ok().map(|m| m.len()))
            .sum();
        let modified_secs = fs::metadata(primary)
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        let gguf = inspect_gguf(primary);
        let file_name = primary
            .file_name()
            .and_then(|f| f.to_str())
            .unwrap_or("model.gguf")
            .to_string();
        let rel = primary
            .strip_prefix(root_path)
            .unwrap_or(primary)
            .to_string_lossy()
            .replace('\\', "/");
        let lower_rel = rel.to_ascii_lowercase();

        let dir_key = primary.parent().map(|d| d.to_string_lossy().to_string()).unwrap_or_default();
        let mmproj_candidates = mmprojs_by_dir.get(&dir_key).cloned().unwrap_or_default();

        let is_mmproj = gguf.is_vision_projector || lower_rel.contains("mmproj");
        let is_embedding = !is_mmproj
            && (gguf.arch.eq_ignore_ascii_case("nomic-bert")
                || gguf.arch.eq_ignore_ascii_case("bert")
                || lower_rel.contains("embed"));
        let is_vision = !is_mmproj
            && (!mmproj_candidates.is_empty()
                || lower_rel.contains("-vl")
                || lower_rel.contains("vision")
                || lower_rel.contains("gemma-3"));

        let arch = pretty_arch_badge(&gguf.arch, &rel);
        let quant = infer_quant_from_name(&file_name);
        let fit_status = estimate_fit(size_bytes, vram_total_mb, ram_total_gb);
        let path_str = primary.to_string_lossy().to_string();
        let default_preset = default_presets
            .get(&path_str)
            .cloned()
            .unwrap_or_else(|| "Auto (GGUF Jinja)".to_string());

        models.push(LocalModelInfo {
            id: path_str.clone(),
            display_name: rel.clone(),
            repo_tag: rel,
            file_name,
            path: path_str,
            shard_paths: paths.into_iter().map(|p| p.to_string_lossy().to_string()).collect(),
            size_bytes,
            modified_secs,
            arch,
            quant,
            is_embedding,
            is_vision,
            is_mmproj,
            mmproj_candidates,
            fit_status,
            gguf,
            default_preset,
        });
    }
    models.sort_by(|a, b| a.display_name.to_lowercase().cmp(&b.display_name.to_lowercase()));
    models
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ConversationSummaryRecord, StoryFolder, SummaryChunkRecord, SummaryMode};

    #[test]
    fn story_folders_and_summaries_persist_across_reload() {
        let dir = std::env::temp_dir().join(format!(
            "lcs_sum_test_{}",
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(1)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let folder = StoryFolder {
            id: "fld_1".into(),
            name: "Obsidian Crown Saga".into(),
            created_at: 1000,
            collapsed: true,
        };
        save_story_folders_to(&dir, &[folder.clone()]);

        let rec = ConversationSummaryRecord {
            summary_id: "sum_42".into(),
            source_chat_id: "chat_orig".into(),
            content: "### Story Overview\nHero fled.\n\n### CURRENT SCENE — CONTINUATION POINT\nAt harbor.".into(),
            version: 2,
            mode: SummaryMode::Detailed,
            target_summary_tokens: Some(1800),
            original_token_count: 14500,
            summary_token_count: 640,
            tokenizer_source: "Backend /tokenize".into(),
            created_at: 2000,
            updated_at: 2100,
            destination_chat_ids: vec!["chat_cont_2".into()],
            intermediate_chunk_summaries: vec![SummaryChunkRecord {
                chunk_index: 0,
                start_msg_idx: 0,
                end_msg_idx: 19,
                input_tokens: 3200,
                summary_text: "Chunk 1 notes.".into(),
            }],
            synthesis_passes: 2,
            completed: true,
            last_error: None,
        };
        save_summary_record_to(&dir, &rec);

        let loaded_folders = load_story_folders_from(&dir);
        assert_eq!(loaded_folders.len(), 1);
        assert_eq!(loaded_folders[0].id, "fld_1");
        assert_eq!(loaded_folders[0].name, "Obsidian Crown Saga");
        assert!(loaded_folders[0].collapsed);

        let single = load_summary_record_from(&dir, "sum_42").expect("load summary by id");
        assert_eq!(single.version, 2);
        assert_eq!(single.mode, SummaryMode::Detailed);
        assert_eq!(single.destination_chat_ids, vec!["chat_cont_2".to_string()]);
        assert_eq!(single.intermediate_chunk_summaries.len(), 1);

        let all = load_all_summaries_from(&dir);
        assert!(all.contains_key("sum_42"));

        let hist = vec![crate::types::HistoricalModelEntry {
            path: "C:\\missing\\old_model.gguf".into(),
            display_name: "old_model".into(),
            file_name: "old_model.gguf".into(),
            arch: "Llama".into(),
            quant: "Q4_K_M".into(),
            size_bytes: 2_500_000_000,
            last_used_at: 1733400000000,
        }];
        save_historical_models_to(&dir, &hist);
        let reloaded_hist = load_historical_models_from(&dir);
        assert_eq!(reloaded_hist.len(), 1);
        assert_eq!(reloaded_hist[0].file_name, "old_model.gguf");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_write_and_bak_recovery_survives_corrupt_primary() {
        let dir = std::env::temp_dir().join(format!(
            "orchord_atomic_test_{}",
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        fs::create_dir_all(&dir).unwrap();
        let target = dir.join("prefs.json");

        let mut p1 = crate::types::AppPreferences::default();
        p1.active_chat_id = "first_good".into();
        atomic_write_json_pretty(&target, &p1).expect("first atomic write");

        let mut p2 = crate::types::AppPreferences::default();
        p2.active_chat_id = "second_good".into();
        atomic_write_json_pretty(&target, &p2).expect("second atomic write");

        let bak = bak_path_for(&target);
        assert!(bak.exists());

        // Simulate crash-during-save leaving truncated/corrupt JSON in primary file
        fs::write(&target, b"{corrupt json").unwrap();
        let _ = take_recovery_notices();
        let recovered: crate::types::AppPreferences =
            load_json_with_bak_fallback(&target).expect("recover from .bak");
        assert_eq!(recovered.active_chat_id, "first_good");
        let notices = take_recovery_notices();
        assert!(!notices.is_empty());

        // Also verify .bak-only discovery when primary file was deleted/missing
        fs::remove_file(&target).unwrap();
        let canonical = collect_canonical_json_paths(&dir);
        assert_eq!(canonical, vec![target.clone()]);
        let recovered2: crate::types::AppPreferences =
            load_json_with_bak_fallback(&target).expect("recover from .bak-only");
        assert_eq!(recovered2.active_chat_id, "first_good");

        let _ = fs::remove_dir_all(&dir);
    }
}
