use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum NavTab {
    Home,
    Search,
    #[default]
    Chat,
    Her,
    MobileRemote,
    MultiModel,
    LocalServer,
    MyModels,
    Settings,
    Stats,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum UiLayoutMode {
    #[default]
    Classic,
    Minimal,
}

impl UiLayoutMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Classic => "Classic Studio",
            Self::Minimal => "Minimal Material (Decluttered)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum AppTheme {
    #[default]
    OrchordMidnight,
    OrchordLight,
    OrchordMidnightBlue,
    #[serde(alias = "LmStudioClassic")]
    Classic,
    #[serde(alias = "ClaudeLight")]
    Paper,
    #[serde(alias = "ClaudeDark")]
    Charcoal,
}

impl AppTheme {
    pub fn label(self) -> &'static str {
        match self {
            Self::OrchordMidnight => "Orchord Dark",
            Self::OrchordLight => "Orchord Light",
            Self::OrchordMidnightBlue => "Orchord Midnight Blue",
            Self::Classic => "Classic",
            Self::Paper => "Paper",
            Self::Charcoal => "Charcoal",
        }
    }
}

#[cfg(test)]
mod theme_migration_tests {
    use super::AppTheme;

    #[test]
    fn migrates_legacy_theme_ids() {
        assert_eq!(serde_json::from_str::<AppTheme>("\"ClaudeDark\"").unwrap(), AppTheme::Charcoal);
        assert_eq!(serde_json::from_str::<AppTheme>("\"ClaudeLight\"").unwrap(), AppTheme::Paper);
        assert_eq!(serde_json::from_str::<AppTheme>("\"LmStudioClassic\"").unwrap(), AppTheme::Classic);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SettingsTab {
    General,
    Appearance,
    BackendsUpdates,
    DownloadsStorage,
    Advanced,
    About,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomRewritePreset {
    pub id: String,
    pub label: String,
    pub instruction: String,
}

impl CustomRewritePreset {
    pub fn new(label: impl Into<String>, instruction: impl Into<String>) -> Self {
        let lbl = label.into().trim().to_string();
        let slug: String = lbl
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .take(8)
            .collect();
        Self {
            id: format!("rw_{}_{}", chrono::Utc::now().timestamp_millis(), slug),
            label: lbl,
            instruction: instruction.into().trim().to_string(),
        }
    }
}

pub fn default_quick_rewrite_presets() -> Vec<CustomRewritePreset> {
    vec![
        CustomRewritePreset {
            id: "concise".to_string(),
            label: "Concise".to_string(),
            instruction: "Rewrite to be clearer, tighter, and more concise while preserving all story beats and facts.".to_string(),
        },
        CustomRewritePreset {
            id: "vivid".to_string(),
            label: "Vivid".to_string(),
            instruction: "Rewrite with richer sensory detail, atmosphere, and emotional clarity while preserving existing context.".to_string(),
        },
    ]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutputRenderMode {
    Plaintext,
    Markdown,
    Monospace,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Role {
    User,
    Assistant,
    System,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatAttachment {
    pub path: String,
    pub file_name: String,
    pub mime: String,
    pub data_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageVersion {
    pub content: String,
    pub reasoning: Option<String>,
    #[serde(default)]
    pub attachments: Vec<ChatAttachment>,
    pub tokens_per_sec: Option<f32>,
    #[serde(default)]
    pub ttft_secs: Option<f32>,
    #[serde(default)]
    pub gen_secs: Option<f32>,
    #[serde(default)]
    pub stop_reason: Option<String>,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub id: u64,
    pub role: Role,
    pub versions: Vec<MessageVersion>,
    pub selected_version: usize,
}

impl ChatMessage {
    pub fn current(&self) -> Option<&MessageVersion> {
        self.versions.get(self.selected_version)
    }

    pub fn current_mut(&mut self) -> Option<&mut MessageVersion> {
        self.versions.get_mut(self.selected_version)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContextOverflowPolicy {
    StopAtLimit,
    KeepSystemAndFirstTruncateMiddle,
    RollingWindow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvCacheType {
    F16,
    Q8_0,
    Q4_0,
    F32,
}

impl KvCacheType {
    pub fn as_cli(&self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::F32 => "f32",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::F16 => "f16 (default)",
            Self::Q8_0 => "q8_0 (fast + ~50% less VRAM)",
            Self::Q4_0 => "q4_0 (max VRAM savings)",
            Self::F32 => "f32 (unquantized)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlashAttnMode {
    On,
    Off,
    Auto,
}

impl FlashAttnMode {
    pub fn as_cli(&self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Off => "off",
            Self::Auto => "auto",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackendKind {
    Cuda12,
    Vulkan,
    Cpu,
    Custom,
}

impl BackendKind {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Cuda12 => "CUDA 12.4 llama.cpp",
            Self::Vulkan => "Vulkan llama.cpp",
            Self::Cpu => "CPU llama.cpp",
            Self::Custom => "Custom llama-server.exe",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum KvCacheMode {
    #[default]
    Standard,
    HorizonKv,
}

#[allow(dead_code)]
impl KvCacheMode {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Standard => "Standard KV",
            Self::HorizonKv => "HorizonKV (O(1) Rust)",
        }
    }

    pub fn short_badge(&self) -> &'static str {
        match self {
            Self::Standard => "Std KV",
            Self::HorizonKv => "HorizonKV",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ResponseDepthLevel {
    Minimal = 0,
    Brief = 1,
    Concise = 2,
    #[default]
    Balanced = 3,
    Detailed = 4,
    Expansive = 5,
    Maximum = 6,
}

impl ResponseDepthLevel {
    pub const ALL: [ResponseDepthLevel; 7] = [
        Self::Minimal,
        Self::Brief,
        Self::Concise,
        Self::Balanced,
        Self::Detailed,
        Self::Expansive,
        Self::Maximum,
    ];

    pub fn index(self) -> u8 {
        self as u8
    }

    pub fn from_index(idx: u8) -> Self {
        match idx {
            0 => Self::Minimal,
            1 => Self::Brief,
            2 => Self::Concise,
            3 => Self::Balanced,
            4 => Self::Detailed,
            5 => Self::Expansive,
            _ => Self::Maximum,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Minimal => "Minimal",
            Self::Brief => "Brief",
            Self::Concise => "Concise",
            Self::Balanced => "Balanced",
            Self::Detailed => "Detailed",
            Self::Expansive => "Expansive",
            Self::Maximum => "Maximum",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Minimal => "Min",
            Self::Brief => "Brf",
            Self::Concise => "Con",
            Self::Balanced => "Bal",
            Self::Detailed => "Det",
            Self::Expansive => "Exp",
            Self::Maximum => "Max",
        }
    }

    pub fn target_hint(self) -> &'static str {
        match self {
            Self::Minimal => "1-2 sentences · tightest",
            Self::Brief => "2-4 sentences · punchy",
            Self::Concise => "1-2 short paragraphs",
            Self::Balanced => "Natural default",
            Self::Detailed => "Thorough + examples",
            Self::Expansive => "Multi-angle · high variety",
            Self::Maximum => "Deep-dive · max variety",
        }
    }

    /// Soft prompt instruction asking the model to write less or explore more naturally,
    /// rather than truncating tokens mid-sentence.
    pub fn prompt_directive(self) -> Option<&'static str> {
        match self {
            Self::Minimal => Some(
                "Keep your response minimal: answer in 1 to 2 short, direct sentences only. Lead with the core answer immediately and omit filler, preamble, and elaboration.",
            ),
            Self::Brief => Some(
                "Keep your response brief and compact: 2 to 4 crisp sentences focused directly on the main point, avoiding unnecessary background.",
            ),
            Self::Concise => Some(
                "Keep your response concise: 1 to 2 tight, well-focused paragraphs covering only the most useful information.",
            ),
            Self::Balanced => None,
            Self::Detailed => Some(
                "Give a detailed, well-structured response with concrete reasoning, useful examples, and clear nuance.",
            ),
            Self::Expansive => Some(
                "Give an expansive, richly varied response exploring multiple angles, vivid phrasing, concrete examples, and deeper context.",
            ),
            Self::Maximum => Some(
                "Give a comprehensive, high-variety deep-dive covering full reasoning, alternative perspectives, subtle edge cases, rich examples, and expressive detail.",
            ),
        }
    }

    /// Gentle temperature offset so lower levels stay tighter/focused and higher levels
    /// produce richer lexical & conceptual variety (never breaks greedy temp == 0.0).
    pub fn temperature_delta(self) -> f32 {
        match self {
            Self::Minimal => -0.18,
            Self::Brief => -0.10,
            Self::Concise => -0.04,
            Self::Balanced => 0.0,
            Self::Detailed => 0.05,
            Self::Expansive => 0.10,
            Self::Maximum => 0.16,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LoadParams {
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub gpu_offload_enabled: bool,
    pub n_gpu_layers: i32,
    pub max_model_layers: u32,
    pub use_mlock: bool,
    pub use_mmap: bool,
    pub no_warmup: bool,
    pub flash_attn: FlashAttnMode,
    pub cache_type_k: KvCacheType,
    pub cache_type_v: KvCacheType,
    #[serde(default)]
    pub kv_cache_mode: KvCacheMode,
    #[serde(default = "default_hkv_sink")]
    pub hkv_sink: u32,
    #[serde(default = "default_hkv_hot")]
    pub hkv_hot: u32,
    #[serde(default = "default_hkv_ret")]
    pub hkv_ret: u32,
    #[serde(default = "default_hkv_ram_mb")]
    pub hkv_ram_mb: u32,
    #[serde(default = "default_hkv_refresh_n")]
    pub hkv_refresh_n: u32,
    #[serde(default = "default_hkv_drift_tau")]
    pub hkv_drift_tau: f32,
    #[serde(default = "default_true")]
    pub hkv_use_disk: bool,
    pub n_cpu_moe: u32,
    pub cache_reuse: u32,
    pub cont_batching: bool,
    pub context_shift: bool,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub main_gpu: u32,
    pub mmproj_path: String,
    pub draft_model_path: String,
    pub draft_max: u32,
    pub n_gpu_layers_draft: i32,
    pub backend_kind: BackendKind,
    pub custom_server_path: String,
    pub jinja_auto: bool,
    #[serde(default)]
    pub active_lora_path: String,
    #[serde(default = "default_lora_scale")]
    pub active_lora_scale: f32,
}

fn default_lora_scale() -> f32 {
    1.0
}
fn default_hkv_sink() -> u32 {
    128
}
fn default_hkv_hot() -> u32 {
    2048
}
fn default_hkv_ret() -> u32 {
    1024
}
fn default_hkv_ram_mb() -> u32 {
    256
}
fn default_hkv_refresh_n() -> u32 {
    4
}
fn default_hkv_drift_tau() -> f32 {
    0.38
}

impl Default for LoadParams {
    fn default() -> Self {
        Self {
            n_ctx: 8192,
            n_batch: 512,
            n_ubatch: 256,
            gpu_offload_enabled: true,
            n_gpu_layers: 22,
            max_model_layers: 40,
            use_mlock: false,
            use_mmap: true,
            no_warmup: true,
            flash_attn: FlashAttnMode::On,
            cache_type_k: KvCacheType::Q8_0,
            cache_type_v: KvCacheType::Q8_0,
            kv_cache_mode: KvCacheMode::Standard,
            hkv_sink: default_hkv_sink(),
            hkv_hot: default_hkv_hot(),
            hkv_ret: default_hkv_ret(),
            hkv_ram_mb: default_hkv_ram_mb(),
            hkv_refresh_n: default_hkv_refresh_n(),
            hkv_drift_tau: default_hkv_drift_tau(),
            hkv_use_disk: true,
            n_cpu_moe: 0,
            cache_reuse: 256,
            cont_batching: true,
            context_shift: true,
            rope_freq_base: 0.0,
            rope_freq_scale: 0.0,
            main_gpu: 0,
            mmproj_path: String::new(),
            draft_model_path: String::new(),
            draft_max: 8,
            n_gpu_layers_draft: 99,
            backend_kind: BackendKind::Cuda12,
            custom_server_path: String::new(),
            jinja_auto: true,
            active_lora_path: String::new(),
            active_lora_scale: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum StructuredOutputMode {
    #[default]
    None,
    JsonSchema,
    Gbnf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct InferenceParams {
    pub n_threads: u32,
    pub n_predict: i32,
    pub temp: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub top_p_enabled: bool,
    pub min_p: f32,
    pub min_p_enabled: bool,
    pub repeat_penalty: f32,
    pub repeat_penalty_enabled: bool,
    pub repeat_last_n: i32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub dry_multiplier: f32,
    pub seed: i64,
    pub reasoning_budget: i32,
    pub input_prefix: String,
    pub input_suffix: String,
    pub pre_prompt: String,
    pub pre_prompt_prefix: String,
    pub pre_prompt_suffix: String,
    pub antiprompt: Vec<String>,
    pub structured_output_mode: StructuredOutputMode,
    pub structured_output_spec: String,
    #[serde(default = "default_true")]
    pub thinking_enabled: bool,
    #[serde(default)]
    pub thinking_one_shot: bool,
    #[serde(default)]
    pub response_depth: ResponseDepthLevel,
}

fn default_true() -> bool {
    true
}

impl Default for InferenceParams {
    fn default() -> Self {
        Self {
            n_threads: 8,
            n_predict: 1024,
            temp: 0.8,
            top_k: 40,
            top_p: 0.95,
            top_p_enabled: true,
            min_p: 0.05,
            min_p_enabled: true,
            repeat_penalty: 1.1,
            repeat_penalty_enabled: true,
            repeat_last_n: 64,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            dry_multiplier: 0.0,
            seed: -1,
            reasoning_budget: 256,
            input_prefix: "<|im_end|>\n<|im_start|>user\n".to_string(),
            input_suffix: "<|im_end|>\n<|im_start|>assistant\n".to_string(),
            pre_prompt: "Perform the task to the best of your ability.".to_string(),
            pre_prompt_prefix: "<|im_start|>system\n".to_string(),
            pre_prompt_suffix: "".to_string(),
            antiprompt: vec!["<|im_start|>".to_string(), "<|im_end|>".to_string()],
            structured_output_mode: StructuredOutputMode::None,
            structured_output_spec: String::new(),
            thinking_enabled: true,
            thinking_one_shot: false,
            response_depth: ResponseDepthLevel::Balanced,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PresetConfig {
    pub name: String,
    pub file_stem: String,
    pub is_builtin: bool,
    #[serde(default)]
    pub jinja_auto: bool,
    #[serde(default)]
    pub load_params: LoadParams,
    #[serde(default)]
    pub inference_params: InferenceParams,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum SummaryMode {
    Concise,
    #[default]
    Balanced,
    Detailed,
}

impl SummaryMode {
    pub fn label(&self) -> &'static str {
        match self {
            SummaryMode::Concise => "Concise",
            SummaryMode::Balanced => "Balanced",
            SummaryMode::Detailed => "Detailed",
        }
    }

    pub fn default_target_tokens(&self) -> usize {
        match self {
            SummaryMode::Concise => 750,
            SummaryMode::Balanced => 1400,
            SummaryMode::Detailed => 2400,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StoryFolder {
    pub id: String,
    pub name: String,
    pub created_at: i64,
    pub collapsed: bool,
}

static ID_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub fn next_unique_id(prefix: &str) -> String {
    let now = chrono::Utc::now().timestamp_millis();
    let seq = ID_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if prefix.is_empty() {
        format!("{now}_{seq}")
    } else {
        format!("{prefix}_{now}_{seq}")
    }
}

impl Default for StoryFolder {
    fn default() -> Self {
        Self {
            id: next_unique_id("folder"),
            name: "Story Folder".to_string(),
            created_at: chrono::Utc::now().timestamp_millis(),
            collapsed: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SummaryChunkRecord {
    pub chunk_index: usize,
    pub start_msg_idx: usize,
    pub end_msg_idx: usize,
    pub input_tokens: usize,
    pub summary_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ConversationSummaryRecord {
    pub summary_id: String,
    pub source_chat_id: String,
    pub content: String,
    pub version: u32,
    pub mode: SummaryMode,
    pub target_summary_tokens: Option<usize>,
    pub original_token_count: usize,
    pub summary_token_count: usize,
    pub tokenizer_source: String,
    pub created_at: i64,
    pub updated_at: i64,
    pub destination_chat_ids: Vec<String>,
    pub intermediate_chunk_summaries: Vec<SummaryChunkRecord>,
    pub synthesis_passes: usize,
    pub completed: bool,
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ChatSession {
    pub id: String,
    pub title: String,
    pub created_at: i64,
    pub preset_name: String,
    pub system_prompt: String,
    pub notes: String,
    pub rtl: bool,
    pub overflow_policy: ContextOverflowPolicy,
    pub last_model_path: String,
    pub messages: Vec<ChatMessage>,
    pub load_params: LoadParams,
    pub inference_params: InferenceParams,
    pub story_folder_id: Option<String>,
    pub branched_from: Option<String>,
    pub continuation_of: Option<String>,
    pub continuation_summary_id: Option<String>,
    pub continuation_context: String,
    pub latest_summary_id: Option<String>,
    #[serde(default)]
    pub auto_title: bool,
}

impl Default for ChatSession {
    fn default() -> Self {
        static CHAT_ID_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let now = chrono::Utc::now().timestamp_millis();
        let seq = CHAT_ID_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self {
            id: format!("{now}_{seq}"),
            title: "Untitled Chat".to_string(),
            created_at: now,
            preset_name: "Auto (GGUF Jinja)".to_string(),
            system_prompt: "Perform the task to the best of your ability.".to_string(),
            notes: String::new(),
            rtl: false,
            overflow_policy: ContextOverflowPolicy::RollingWindow,
            last_model_path: String::new(),
            messages: Vec::new(),
            load_params: LoadParams::default(),
            inference_params: InferenceParams::default(),
            story_folder_id: None,
            branched_from: None,
            continuation_of: None,
            continuation_summary_id: None,
            continuation_context: String::new(),
            latest_summary_id: None,
            auto_title: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FitStatus {
    FullGpuOffload,
    PartialGpuOffload,
    CpuRamOnly,
    TooLarge,
}

impl FitStatus {
    pub fn label(&self) -> &'static str {
        match self {
            Self::FullGpuOffload => "Full GPU Offload",
            Self::PartialGpuOffload => "Partial GPU Offload",
            Self::CpuRamOnly => "Possibly Supported (RAM)",
            Self::TooLarge => "Exceeds RAM",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GgufSummary {
    pub arch: String,
    pub name: String,
    pub block_count: u32,
    pub context_length: u32,
    pub embedding_length: u32,
    pub expert_count: u32,
    pub rope_freq_base: Option<f64>,
    pub rope_scaling_factor: Option<f64>,
    pub has_chat_template: bool,
    pub is_vision_projector: bool,
    pub extra_kv: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalModelInfo {
    pub id: String,
    pub display_name: String,
    pub repo_tag: String,
    pub file_name: String,
    pub path: String,
    pub shard_paths: Vec<String>,
    pub size_bytes: u64,
    pub modified_secs: i64,
    pub arch: String,
    pub quant: String,
    pub is_embedding: bool,
    pub is_vision: bool,
    pub is_mmproj: bool,
    pub mmproj_candidates: Vec<String>,
    pub fit_status: FitStatus,
    pub gguf: GgufSummary,
    pub default_preset: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HfRepoSummary {
    pub id: String,
    pub author: String,
    pub name: String,
    pub downloads: u64,
    pub likes: u64,
    pub last_modified: String,
    pub created_at: String,
    pub trending_score: f64,
    pub tags: Vec<String>,
    pub arch_hint: String,
    pub param_count_b: Option<f64>,
    pub param_is_estimated: bool,
    pub active_params_b: Option<f64>,
    pub has_gguf_files: bool,
    pub gguf_file_count: usize,
    pub quant_summary: Vec<String>,
    pub estimated_min_bytes: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HomeDiscoveryData {
    pub fetched_at: String,
    pub trending_under_12b: Vec<HfRepoSummary>,
    pub popular_under_12b: Vec<HfRepoSummary>,
    pub recently_added: Vec<HfRepoSummary>,
    pub recently_updated: Vec<HfRepoSummary>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SearchCacheData {
    pub query: String,
    pub sort: String,
    pub fetched_at: String,
    pub repos: Vec<HfRepoSummary>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendTarget {
    LlamaCppCuda,
    LlamaCppVulkan,
    LlamaCppCpu,
    LlamaCppCustom,
    Ollama,
}

#[derive(Debug, Clone, Default)]
pub struct ReleaseAssetSpec {
    pub name: String,
    pub download_url: String,
    pub sha256_hex: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct BackendReleaseInfo {
    pub tag: String,
    pub published_at: String,
    pub html_url: String,
    pub release_notes: String,
    pub assets: Vec<ReleaseAssetSpec>,
}

#[derive(Debug, Clone)]
pub struct DetectedBackendInfo {
    pub target: BackendTarget,
    pub name: String,
    pub installed: bool,
    pub installed_version: String,
    pub exe_path: String,
    pub install_source: String,
    pub is_running: bool,
    pub latest_version: Option<String>,
    pub update_available: Option<bool>,
    pub update_status: String,
    pub update_busy: bool,
    pub can_auto_update: bool,
    pub can_rollback: bool,
    pub release: Option<BackendReleaseInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfModelFile {
    pub label: String,
    pub shard_filenames: Vec<String>,
    #[serde(default)]
    pub shard_sizes: Vec<u64>,
    pub download_urls: Vec<String>,
    pub size_bytes: u64,
    pub quant: String,
    pub is_mmproj: bool,
    pub fit_status: FitStatus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadState {
    Downloading,
    Paused,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct DownloadTask {
    pub id: u64,
    pub repo_id: String,
    pub label: String,
    pub total_bytes: u64,
    pub downloaded_bytes: u64,
    pub speed_bps: f64,
    pub state: DownloadState,
    pub error: Option<String>,
    pub dest_dir: String,
    pub models_root: String,
    pub file_spec: HfModelFile,
    pub worker_gen: u64,
    pub io_lock: Arc<tokio::sync::Mutex<()>>,
}

impl DownloadTask {
    pub fn new(
        id: u64,
        repo_id: String,
        label: String,
        total_bytes: u64,
        downloaded_bytes: u64,
        state: DownloadState,
        error: Option<String>,
        dest_dir: String,
        models_root: String,
        file_spec: HfModelFile,
    ) -> Self {
        Self {
            id,
            repo_id,
            label,
            total_bytes,
            downloaded_bytes,
            speed_bps: 0.0,
            state,
            error,
            dest_dir,
            models_root,
            file_spec,
            worker_gen: 1,
            io_lock: Arc::new(tokio::sync::Mutex::new(())),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct HistoricalModelEntry {
    pub path: String,
    pub display_name: String,
    pub file_name: String,
    pub arch: String,
    pub quant: String,
    pub size_bytes: u64,
    pub last_used_at: i64,
}

#[derive(Debug, Clone, Default)]
pub struct SystemTelemetry {
    pub ram_used_gb: f32,
    pub ram_total_gb: f32,
    pub app_ram_mb: f32,
    pub cpu_percent: f32,
    pub gpu_load_percent: Option<f32>,
    pub vram_used_mb: f32,
    pub vram_total_mb: f32,
    pub gpu_name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppPreferences {
    pub models_dir: String,
    pub server_port: u16,
    pub server_host: String,
    pub server_cors: bool,
    pub render_mode: OutputRenderMode,
    pub active_chat_id: String,
    pub default_presets_by_model: BTreeMap<String, String>,
    pub imported_from_lm_studio: bool,
    pub theme: AppTheme,
    pub startup_page: NavTab,
    pub search_query: String,
    pub search_sort: String,
    pub search_filter_mode: String,
    pub search_arch_filter: String,
    pub search_quant_filter: String,
    pub search_selected_repo: Option<String>,
    pub search_files_compat_only: bool,
    #[serde(default = "default_quick_rewrite_presets")]
    pub quick_rewrite_presets: Vec<CustomRewritePreset>,
    #[serde(default)]
    pub claude_easter_egg_unlocked: bool,
    #[serde(default = "default_chat_font_size")]
    pub chat_font_size: f32,
    #[serde(default = "default_chat_line_height_mult")]
    pub chat_line_height_mult: f32,
    #[serde(default)]
    pub model_thinking_enabled: BTreeMap<String, bool>,
    #[serde(default)]
    pub ui_layout_mode: UiLayoutMode,
}

fn default_chat_font_size() -> f32 {
    18.0
}

fn default_chat_line_height_mult() -> f32 {
    1.65
}

impl Default for AppPreferences {
    fn default() -> Self {
        let user_profile = std::env::var("USERPROFILE").unwrap_or_else(|_| ".".to_string());
        let lm_models = std::path::PathBuf::from(&user_profile)
            .join(".cache")
            .join("lm-studio")
            .join("models");
        let models_dir = if lm_models.exists() {
            lm_models.to_string_lossy().to_string()
        } else {
            std::path::PathBuf::from(&user_profile)
                .join("llama-models")
                .to_string_lossy()
                .to_string()
        };
        Self {
            models_dir,
            server_port: 1234,
            server_host: "127.0.0.1".to_string(),
            server_cors: false,
            render_mode: OutputRenderMode::Markdown,
            active_chat_id: String::new(),
            default_presets_by_model: BTreeMap::new(),
            imported_from_lm_studio: false,
            theme: AppTheme::OrchordMidnight,
            startup_page: NavTab::Chat,
            search_query: String::new(),
            search_sort: "downloads".to_string(),
            search_filter_mode: "compat".to_string(),
            search_arch_filter: String::new(),
            search_quant_filter: String::new(),
            search_selected_repo: None,
            search_files_compat_only: true,
            quick_rewrite_presets: default_quick_rewrite_presets(),
            claude_easter_egg_unlocked: false,
            chat_font_size: default_chat_font_size(),
            chat_line_height_mult: default_chat_line_height_mult(),
            model_thinking_enabled: BTreeMap::new(),
            ui_layout_mode: UiLayoutMode::Classic,
        }
    }
}
