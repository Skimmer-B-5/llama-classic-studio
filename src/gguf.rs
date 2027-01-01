use crate::types::{FitStatus, GgufSummary};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

#[derive(Debug, Clone, Copy)]
#[repr(u32)]
enum GgufType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl TryFrom<u32> for GgufType {
    type Error = ();
    fn try_from(v: u32) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::Uint8),
            1 => Ok(Self::Int8),
            2 => Ok(Self::Uint16),
            3 => Ok(Self::Int16),
            4 => Ok(Self::Uint32),
            5 => Ok(Self::Int32),
            6 => Ok(Self::Float32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::Uint64),
            11 => Ok(Self::Int64),
            12 => Ok(Self::Float64),
            _ => Err(()),
        }
    }
}

fn read_u8<R: Read>(r: &mut R) -> std::io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> std::io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32<R: Read>(r: &mut R) -> std::io::Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32<R: Read>(r: &mut R) -> std::io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_f64<R: Read>(r: &mut R) -> std::io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

fn read_string<R: Read + Seek>(r: &mut R) -> std::io::Result<String> {
    let len = read_u64(r)?;
    if len > 16 * 1024 * 1024 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "GGUF string too long",
        ));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

const MAX_GGUF_ARRAY_DEPTH: u8 = 8;

fn bounded_seek_forward<R: Seek>(r: &mut R, delta: u64, file_len: u64) -> std::io::Result<()> {
    let pos = r.stream_position()?;
    let target = pos
        .checked_add(delta)
        .filter(|&t| t <= file_len)
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "gguf seek exceeds file bounds",
            )
        })?;
    r.seek(SeekFrom::Start(target))?;
    Ok(())
}

fn skip_scalar<R: Read + Seek>(
    r: &mut R,
    ty: GgufType,
    file_len: u64,
    depth: u8,
) -> std::io::Result<()> {
    if depth > MAX_GGUF_ARRAY_DEPTH {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "gguf array nesting depth exceeded",
        ));
    }
    match ty {
        GgufType::Uint8 | GgufType::Int8 | GgufType::Bool => bounded_seek_forward(r, 1, file_len),
        GgufType::Uint16 | GgufType::Int16 => bounded_seek_forward(r, 2, file_len),
        GgufType::Uint32 | GgufType::Int32 | GgufType::Float32 => {
            bounded_seek_forward(r, 4, file_len)
        }
        GgufType::Uint64 | GgufType::Int64 | GgufType::Float64 => {
            bounded_seek_forward(r, 8, file_len)
        }
        GgufType::String => {
            let len = read_u64(r)?;
            bounded_seek_forward(r, len, file_len)
        }
        GgufType::Array => {
            let elem_raw = read_u32(r)?;
            let elem_ty = GgufType::try_from(elem_raw)
                .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "bad array elem"))?;
            let count = read_u64(r)?;
            let scalar_width: Option<u64> = match elem_ty {
                GgufType::Uint8 | GgufType::Int8 | GgufType::Bool => Some(1),
                GgufType::Uint16 | GgufType::Int16 => Some(2),
                GgufType::Uint32 | GgufType::Int32 | GgufType::Float32 => Some(4),
                GgufType::Uint64 | GgufType::Int64 | GgufType::Float64 => Some(8),
                _ => None,
            };
            if let Some(w) = scalar_width {
                let bytes = count.checked_mul(w).ok_or_else(|| {
                    std::io::Error::new(std::io::ErrorKind::InvalidData, "gguf array size overflow")
                })?;
                bounded_seek_forward(r, bytes, file_len)?;
            } else {
                // Each non-scalar element consumes at least 8 bytes (String length or Array header).
                let pos = r.stream_position()?;
                let remaining = file_len.saturating_sub(pos);
                if count > remaining / 8 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "gguf array count exceeds remaining file bytes",
                    ));
                }
                for _ in 0..count {
                    skip_scalar(r, elem_ty, file_len, depth + 1)?;
                }
            }
            Ok(())
        }
    }
}

fn read_value_summary<R: Read + Seek>(
    r: &mut R,
    ty: GgufType,
    key: &str,
    file_len: u64,
) -> std::io::Result<Option<String>> {
    // Skip huge tokenizer vocab arrays quickly without allocating.
    if key.starts_with("tokenizer.ggml.tokens")
        || key.starts_with("tokenizer.ggml.scores")
        || key.starts_with("tokenizer.ggml.token_type")
        || key.starts_with("tokenizer.ggml.merges")
    {
        skip_scalar(r, ty, file_len, 0)?;
        return Ok(None);
    }

    let val = match ty {
        GgufType::Uint8 => Some(read_u8(r)?.to_string()),
        GgufType::Int8 => Some((read_u8(r)? as i8).to_string()),
        GgufType::Uint16 => Some(read_u16(r)?.to_string()),
        GgufType::Int16 => Some((read_u16(r)? as i16).to_string()),
        GgufType::Uint32 => Some(read_u32(r)?.to_string()),
        GgufType::Int32 => Some(read_i32(r)?.to_string()),
        GgufType::Float32 => Some(format!("{}", read_f32(r)?)),
        GgufType::Bool => Some((read_u8(r)? != 0).to_string()),
        GgufType::String => Some(read_string(r)?),
        GgufType::Uint64 => Some(read_u64(r)?.to_string()),
        GgufType::Int64 => Some((read_u64(r)? as i64).to_string()),
        GgufType::Float64 => Some(format!("{}", read_f64(r)?)),
        GgufType::Array => {
            skip_scalar(r, ty, file_len, 0)?;
            None
        }
    };
    Ok(val)
}

/// Reads key GGUF metadata headers directly from disk in under a millisecond.
pub fn inspect_gguf(path: &Path) -> GgufSummary {
    let mut out = GgufSummary::default();
    let Ok(file) = File::open(path) else {
        return out;
    };
    let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 4];
    if r.read_exact(&mut magic).is_err() || &magic != GGUF_MAGIC {
        return out;
    }
    let Ok(version) = read_u32(&mut r) else {
        return out;
    };
    if version < 2 || version > 3 {
        return out;
    }
    let Ok(_tensor_count) = read_u64(&mut r) else {
        return out;
    };
    let Ok(kv_count) = read_u64(&mut r) else {
        return out;
    };

    let mut raw_kv: BTreeMap<String, String> = BTreeMap::new();
    for _ in 0..kv_count.min(2048) {
        let Ok(key) = read_string(&mut r) else {
            break;
        };
        let Ok(raw_ty) = read_u32(&mut r) else {
            break;
        };
        let Ok(ty) = GgufType::try_from(raw_ty) else {
            break;
        };
        match read_value_summary(&mut r, ty, &key, file_len) {
            Ok(Some(v)) => {
                if v.len() <= 512 {
                    raw_kv.insert(key, v);
                } else if key == "tokenizer.chat_template" {
                    raw_kv.insert(key, "<embedded jinja template>".to_string());
                }
            }
            Ok(None) => {}
            Err(_) => break,
        }
    }

    let arch = raw_kv
        .get("general.architecture")
        .cloned()
        .unwrap_or_default();
    out.arch = arch.clone();
    out.name = raw_kv
        .get("general.name")
        .cloned()
        .unwrap_or_else(|| path.file_stem().and_then(|s| s.to_str()).unwrap_or("Model").to_string());

    if !arch.is_empty() {
        out.block_count = raw_kv
            .get(&format!("{arch}.block_count"))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        out.context_length = raw_kv
            .get(&format!("{arch}.context_length"))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        out.embedding_length = raw_kv
            .get(&format!("{arch}.embedding_length"))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        out.expert_count = raw_kv
            .get(&format!("{arch}.expert_count"))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        out.rope_freq_base = raw_kv
            .get(&format!("{arch}.rope.freq_base"))
            .and_then(|s| s.parse().ok());
        out.rope_scaling_factor = raw_kv
            .get(&format!("{arch}.rope.scaling.factor"))
            .and_then(|s| s.parse().ok());
    }

    out.has_chat_template = raw_kv.contains_key("tokenizer.chat_template");
    out.is_vision_projector = arch.eq_ignore_ascii_case("clip")
        || raw_kv.contains_key("clip.has_vision_encoder")
        || path
            .file_name()
            .and_then(|n| n.to_str())
            .map(|n| n.to_ascii_lowercase().contains("mmproj"))
            .unwrap_or(false);

    out.extra_kv.extend(raw_kv);
    out
}

pub fn infer_quant_from_name(name: &str) -> String {
    let upper = name.to_ascii_uppercase();
    for pat in [
        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XXS", "IQ3_XS", "IQ3_S",
        "IQ3_M", "IQ4_XS", "IQ4_NL", "Q2_K_L", "Q2_K_S", "Q2_K", "Q3_K_XL", "Q3_K_L", "Q3_K_M",
        "Q3_K_S", "Q4_K_M", "Q4_K_S", "Q4_0", "Q4_1", "Q5_K_M", "Q5_K_S", "Q5_0", "Q5_1",
        "Q6_K_L", "Q6_K", "Q8_0", "BF16", "F16", "F32", "MXFP4", "NVFP4",
    ] {
        if upper.contains(pat) {
            return pat.to_string();
        }
    }
    "GGUF".to_string()
}

fn contains_word_token(haystack: &str, needle_prefixes: &[&str]) -> bool {
    haystack
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| needle_prefixes.iter().any(|p| tok == *p))
}

pub fn pretty_arch_badge(arch: &str, name: &str) -> String {
    let lower_arch = arch.to_ascii_lowercase();
    let lower_name = name.to_ascii_lowercase();
    if lower_arch.contains("gemma") || lower_name.contains("gemma") {
        "Gemma".to_string()
    } else if lower_arch.contains("deepseek") || lower_name.contains("deepseek") {
        "DeepSeek".to_string()
    } else if lower_arch.contains("qwen") || lower_name.contains("qwen") {
        "Qwen".to_string()
    } else if lower_arch.contains("phi")
        || contains_word_token(&lower_name, &["phi", "phi2", "phi3", "phi4"])
    {
        "Phi".to_string()
    } else if lower_arch.contains("nomic") || lower_arch.contains("bert") {
        "BERT".to_string()
    } else if lower_arch.contains("mistral") || lower_name.contains("mistral") {
        "Mistral".to_string()
    } else if lower_arch.contains("llama") || lower_name.contains("llama") {
        "Llama".to_string()
    } else if !arch.is_empty() {
        let mut chars = arch.chars();
        match chars.next() {
            Some(c) => c.to_uppercase().collect::<String>() + chars.as_str(),
            None => "GGUF".to_string(),
        }
    } else {
        "GGUF".to_string()
    }
}

pub fn estimate_fit(size_bytes: u64, vram_total_mb: f32, ram_total_gb: f32) -> FitStatus {
    let size_gb = size_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let vram_gb = (vram_total_mb as f64) / 1024.0;
    let ram_gb = ram_total_gb as f64;
    // Account for ~0.55 GB KV cache + runtime overhead when judging GPU/RAM fit.
    if vram_gb > 0.5 && size_gb + 0.55 <= vram_gb {
        FitStatus::FullGpuOffload
    } else if size_gb + 1.2 <= ram_gb + (vram_gb * 0.65) {
        if vram_gb > 0.5 {
            FitStatus::PartialGpuOffload
        } else {
            FitStatus::CpuRamOnly
        }
    } else if size_gb + 0.8 <= ram_gb {
        FitStatus::CpuRamOnly
    } else {
        FitStatus::TooLarge
    }
}

pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.2} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn parses_synthetic_gguf_header() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor count
        buf.extend_from_slice(&4u64.to_le_bytes()); // kv count

        push_gguf_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes()); // string
        push_gguf_str(&mut buf, "gemma3");

        push_gguf_str(&mut buf, "general.name");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_str(&mut buf, "Gemma 3 4B");

        push_gguf_str(&mut buf, "gemma3.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes()); // u32
        buf.extend_from_slice(&34u32.to_le_bytes());

        push_gguf_str(&mut buf, "tokenizer.chat_template");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_str(&mut buf, "{{ bos_token }}");

        let tmp = std::env::temp_dir().join("test_synthetic_gemma3.gguf");
        std::fs::write(&tmp, &buf).unwrap();
        let summary = inspect_gguf(&tmp);
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(summary.arch, "gemma3");
        assert_eq!(summary.name, "Gemma 3 4B");
        assert_eq!(summary.block_count, 34);
        assert!(summary.has_chat_template);
        assert_eq!(pretty_arch_badge(&summary.arch, &summary.name), "Gemma");
    }

    #[test]
    fn infers_quant_and_fit() {
        assert_eq!(infer_quant_from_name("model-Q4_K_M.gguf"), "Q4_K_M");
        assert_eq!(infer_quant_from_name("MN-Violet-Lotus-i1-IQ3_M.gguf"), "IQ3_M");
        assert_eq!(
            estimate_fit(2_500_000_000, 4096.0, 7.36),
            FitStatus::FullGpuOffload
        );
        assert_eq!(
            estimate_fit(5_800_000_000, 4096.0, 7.36),
            FitStatus::PartialGpuOffload
        );
    }

    #[test]
    fn malformed_gguf_negative_string_or_deep_array_does_not_hang_or_overflow() {
        // Craft a GGUF header with a string length = u64::MAX (would wrap/seek backwards if unchecked)
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 KV
        buf.extend_from_slice(&u64::MAX.to_le_bytes()); // bogus key length
        let tmp = std::env::temp_dir().join("test_malformed_seek_gguf.gguf");
        std::fs::write(&tmp, &buf).unwrap();
        let summary = inspect_gguf(&tmp);
        let _ = std::fs::remove_file(&tmp);
        assert!(summary.arch.is_empty());

        // Craft a GGUF with deeply nested arrays (depth 16 > MAX_GGUF_ARRAY_DEPTH)
        let mut nested = Vec::new();
        nested.extend_from_slice(b"GGUF");
        nested.extend_from_slice(&3u32.to_le_bytes());
        nested.extend_from_slice(&0u64.to_le_bytes());
        nested.extend_from_slice(&1u64.to_le_bytes());
        push_gguf_str(&mut nested, "evil.nested");
        nested.extend_from_slice(&9u32.to_le_bytes()); // array
        for _ in 0..16 {
            nested.extend_from_slice(&9u32.to_le_bytes()); // elem_type = array
            nested.extend_from_slice(&1u64.to_le_bytes()); // count = 1
        }
        let tmp2 = std::env::temp_dir().join("test_malformed_nested_gguf.gguf");
        std::fs::write(&tmp2, &nested).unwrap();
        let summary2 = inspect_gguf(&tmp2);
        let _ = std::fs::remove_file(&tmp2);
        assert!(summary2.arch.is_empty());
    }
}
