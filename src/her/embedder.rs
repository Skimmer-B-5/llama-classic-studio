//! CPU 384-Dim Embeddings (`fastembed` AllMiniLML6V2Q on CPU with explicit cache dir,
//! exact error retention, retry support, and FallbackHashEmbedder fallback)
//! + Fixed-Seed `RandomProjector` (`384 -> 64`).

use crate::her::nn::{l2_normalize, SplitMix64};
use parking_lot::RwLock;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const EMBED_DIM: usize = 384;
pub const PROJ_DIM: usize = 64;

pub trait CpuEmbedder: Send + Sync {
    fn embed(&self, text: &str) -> Vec<f32>;
    fn label(&self) -> &str;
    fn last_error(&self) -> Option<String> {
        None
    }
    fn retry_semantic(&self) {}
}

/// Normalized 384-dim character 3-gram + whole-word FNV-1a hash fallback (instant, offline).
#[derive(Clone, Default)]
pub struct FallbackHashEmbedder;

impl CpuEmbedder for FallbackHashEmbedder {
    fn embed(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0_f32; EMBED_DIM];
        let lower = text.to_lowercase();
        let bytes = lower.as_bytes();
        if bytes.is_empty() {
            vec[0] = 1.0;
            return vec;
        }
        for win in bytes.windows(3) {
            let mut h: u64 = 14695981039346656037;
            for &b in win {
                h ^= b as u64;
                h = h.wrapping_mul(1099511628211);
            }
            let idx = (h as usize) % EMBED_DIM;
            let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
            vec[idx] += sign;
        }
        for word in lower.split_whitespace() {
            let mut h: u64 = 14695981039346656037;
            for &b in word.as_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(1099511628211);
            }
            let idx = (h as usize) % EMBED_DIM;
            vec[idx] += 2.2;
        }
        l2_normalize(&mut vec);
        vec
    }

    fn label(&self) -> &str {
        "FallbackHash (384d CPU)"
    }
}

/// CPU-only ONNX INT8 (`AllMiniLML6V2Q`) embedder backed by `fastembed`.
pub struct FastCpuEmbedder {
    model: parking_lot::Mutex<fastembed::TextEmbedding>,
}

impl FastCpuEmbedder {
    pub fn try_new(cache_dir: &Path) -> Result<Self, String> {
        std::fs::create_dir_all(cache_dir).map_err(|e| {
            format!(
                "fastembed cache_dir '{}' create failed: {e}",
                cache_dir.display()
            )
        })?;
        if !has_onnxruntime_dylib(cache_dir) {
            return Err(format!(
                "onnxruntime.dll not found (searched ORT_DYLIB_PATH, exe dir, '{}', PATH)",
                cache_dir.parent().unwrap_or(cache_dir).display()
            ));
        }
        let cache = cache_dir.to_path_buf();
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            fastembed::TextEmbedding::try_new(
                fastembed::TextInitOptions::new(fastembed::EmbeddingModel::AllMiniLML6V2Q)
                    .with_cache_dir(cache)
                    .with_show_download_progress(false),
            )
        }));
        match res {
            Ok(Ok(model)) => Ok(Self {
                model: parking_lot::Mutex::new(model),
            }),
            Ok(Err(e)) => Err(format!(
                "fastembed init error (cache={}): {e}",
                cache_dir.display()
            )),
            Err(_) => Err(format!(
                "fastembed ONNX init panicked (cache={})",
                cache_dir.display()
            )),
        }
    }
}

impl CpuEmbedder for FastCpuEmbedder {
    fn embed(&self, text: &str) -> Vec<f32> {
        let mut guard = self.model.lock();
        match guard.embed(vec![text], None) {
            Ok(mut vecs) if !vecs.is_empty() => {
                let mut v = vecs.swap_remove(0);
                if v.len() != EMBED_DIM {
                    v.resize(EMBED_DIM, 0.0);
                }
                l2_normalize(&mut v);
                v
            }
            _ => FallbackHashEmbedder.embed(text),
        }
    }

    fn label(&self) -> &str {
        "AllMiniLML6V2Q (CPU INT8)"
    }
}

fn has_onnxruntime_dylib(cache_dir: &Path) -> bool {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH")
        && Path::new(&p).is_file()
    {
        return true;
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
        && dir.join("onnxruntime.dll").is_file()
    {
        return true;
    }
    if let Some(parent) = cache_dir.parent()
        && parent.join("onnxruntime.dll").is_file()
    {
        return true;
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            if dir.join("onnxruntime.dll").is_file() {
                return true;
            }
        }
    }
    false
}

/// Non-blocking CPU embedder that starts immediately with `FallbackHashEmbedder`
/// and upgrades in the background to `AllMiniLML6V2Q` using `<app_data_dir>/fastembed_cache/`.
/// Retains exact init errors instead of failing silently.
#[derive(Clone)]
pub struct HotCpuEmbedder {
    inner: Arc<RwLock<Box<dyn CpuEmbedder>>>,
    label: Arc<RwLock<&'static str>>,
    last_error: Arc<RwLock<Option<String>>>,
    cache_dir: PathBuf,
}

impl HotCpuEmbedder {
    pub fn spawn(cache_dir: &Path, enable_onnx: bool) -> Self {
        let _ = std::fs::create_dir_all(cache_dir);
        let holder = Self {
            inner: Arc::new(RwLock::new(Box::new(FallbackHashEmbedder))),
            label: Arc::new(RwLock::new("FallbackHash (384d CPU)")),
            last_error: Arc::new(RwLock::new(None)),
            cache_dir: cache_dir.to_path_buf(),
        };
        if enable_onnx {
            holder.spawn_init_attempt();
        }
        holder
    }

    pub fn spawn_init_attempt(&self) {
        let slot = Arc::clone(&self.inner);
        let lbl = Arc::clone(&self.label);
        let err_slot = Arc::clone(&self.last_error);
        let dir = self.cache_dir.clone();
        let _ = std::thread::Builder::new()
            .name("her-fastembed".to_string())
            .spawn(move || match FastCpuEmbedder::try_new(&dir) {
                Ok(fe) => {
                    *slot.write() = Box::new(fe);
                    *lbl.write() = "AllMiniLML6V2Q (CPU INT8)";
                    *err_slot.write() = None;
                }
                Err(err) => {
                    *err_slot.write() = Some(err);
                }
            });
    }

    #[cfg(test)]
    pub fn fallback_only() -> Self {
        Self {
            inner: Arc::new(RwLock::new(Box::new(FallbackHashEmbedder))),
            label: Arc::new(RwLock::new("FallbackHash (384d CPU)")),
            last_error: Arc::new(RwLock::new(None)),
            cache_dir: std::env::temp_dir().join("orchord_fastembed_test_cache"),
        }
    }
}

impl CpuEmbedder for HotCpuEmbedder {
    fn embed(&self, text: &str) -> Vec<f32> {
        self.inner.read().embed(text)
    }

    fn label(&self) -> &str {
        let current = *self.label.read();
        current
    }

    fn last_error(&self) -> Option<String> {
        self.last_error.read().clone()
    }

    fn retry_semantic(&self) {
        self.spawn_init_attempt();
    }
}

/// Fixed-seed random linear projection matrix (`384 -> 64`) for fast real-time CPU state/action compression.
#[derive(Debug, Clone)]
pub struct RandomProjector {
    matrix: Vec<f32>, // [PROJ_DIM * EMBED_DIM]
}

impl RandomProjector {
    pub fn new(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed ^ 0x3840_6400_5EED);
        let scale = 1.0 / (PROJ_DIM as f32).sqrt();
        let mut matrix = Vec::with_capacity(PROJ_DIM * EMBED_DIM);
        for _ in 0..(PROJ_DIM * EMBED_DIM) {
            matrix.push(rng.next_normal() * scale);
        }
        Self { matrix }
    }

    pub fn project(&self, emb_384: &[f32]) -> Vec<f32> {
        let mut fixed = [0.0_f32; EMBED_DIM];
        let n = emb_384.len().min(EMBED_DIM);
        fixed[..n].copy_from_slice(&emb_384[..n]);

        let mut out = vec![0.0_f32; PROJ_DIM];
        for (o, dst) in out.iter_mut().enumerate() {
            let row = &self.matrix[o * EMBED_DIM..(o + 1) * EMBED_DIM];
            let mut dot = 0.0_f32;
            for (&m, &x) in row.iter().zip(fixed.iter()) {
                dot += m * x;
            }
            *dst = dot;
        }
        l2_normalize(&mut out);
        out
    }
}

impl Default for RandomProjector {
    fn default() -> Self {
        Self::new(0xC4A7_4E70_0001)
    }
}
