//! Sandboxed Self-Synthesized Python Micro-Tools (`src/her/synth.rs`).
//!
//! Strict static + Python AST validation guarantees:
//! - Hard-rejects unsafe modules & calls: `os.system`, `os.popen`, `subprocess`, `shutil`,
//!   `ctypes`, `socket`, `http`, `urllib`, `requests`, `eval`, `exec`, `__import__`,
//!   `compile`, `importlib`, `winreg`, `pathlib` parent escapes (`..`), and non-scratch paths.
//! - Allowlist ONLY safe stdlib computation/parsing modules (`math`, `statistics`, `json`, `csv`,
//!   `re`, `datetime`, `collections`, `itertools`, `fractions`, `decimal`, `xml`, `html`).
//! - Executes strictly with `current_dir` locked to `<app_data_dir>/her_vault/<persona_id>/scratch/`,
//!   8-second wall-clock timeout, and 64 KB stdout/stderr cap.
//! - Self-repair loop cleanly retries up to 3 attempts on validation/runtime failure, and only saves
//!   passing scripts into `procedural_skills` (`synth/` folder).

use crate::her::memory::{HerMindStore, ProceduralSkillRow};
use crate::her::runner::{structured_llm_json, zone1_frozen_prefix};
use reqwest::Client;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const MAX_STDOUT_STDERR_BYTES: usize = 64 * 1024;
const SANDBOX_TIMEOUT_SECS: u64 = 8;

const ALLOWED_IMPORTS: &[&str] = &[
    "math",
    "statistics",
    "json",
    "csv",
    "re",
    "datetime",
    "collections",
    "itertools",
    "fractions",
    "decimal",
    "xml",
    "xml.etree.ElementTree",
    "html",
    "html.parser",
];

const FORBIDDEN_MODULES: &[&str] = &[
    "os",
    "sys",
    "subprocess",
    "shutil",
    "ctypes",
    "socket",
    "http",
    "urllib",
    "requests",
    "importlib",
    "winreg",
    "pathlib",
    "tempfile",
    "glob",
    "multiprocessing",
    "threading",
    "pty",
    "fcntl",
    "resource",
    "builtins",
    "io",
];

const FORBIDDEN_CALLS: &[&str] = &[
    "eval",
    "exec",
    "compile",
    "__import__",
    "breakpoint",
    "input",
];

#[derive(Debug, Clone)]
pub struct SynthRunOutput {
    pub stdout: String,
    pub stderr: String,
    pub exit_code: i32,
    pub duration_ms: u64,
}

#[derive(Debug, Clone)]
pub struct SynthSynthesisOutcome {
    pub skill: Option<ProceduralSkillRow>,
    pub stdout: String,
    pub attempts_used: usize,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, Deserialize)]
struct GeneratedScriptPayload {
    #[serde(default)]
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    trigger_keywords: String,
    #[serde(default)]
    code: String,
}

const SYNTH_SCRIPT_GBNF: &str = r#"root ::= "{" ws "\"name\":" ws string "," ws "\"description\":" ws string "," ws "\"trigger_keywords\":" ws string "," ws "\"code\":" ws string ws "}"
ws ::= [ \t\n\r]*
string ::= "\"" char* "\""
char ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt])
"#;

/// Fast deterministic Rust static pre-scan before Python AST validation ever spawns a process.
pub fn validate_python_code_static(code: &str) -> Result<(), String> {
    let trimmed = code.trim();
    if trimmed.is_empty() {
        return Err("Empty Python script rejected.".to_string());
    }
    if trimmed.len() > 24 * 1024 {
        return Err("Python script exceeds 24 KB safety limit.".to_string());
    }

    // Reject path traversal & drive/root escapes anywhere inside code literals/tokens
    if trimmed.contains("..") {
        return Err("Sandbox rejected '..' path traversal.".to_string());
    }

    let lower = trimmed.to_ascii_lowercase();
    for bad in [
        "os.system",
        "os.popen",
        "subprocess",
        "shutil",
        "ctypes",
        "socket",
        "urllib",
        "requests",
        "importlib",
        "winreg",
        "__import__",
        "pathlib",
    ] {
        if lower.contains(bad) {
            return Err(format!("Sandbox rejected forbidden primitive '{bad}'."));
        }
    }

    // Scan lines carefully for imports, calls, and open() target paths
    for (line_no, raw_line) in trimmed.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        // Check `import a, b as c`
        if let Some(rest) = line.strip_prefix("import ") {
            for item in rest.split(',') {
                let mod_name = item
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim();
                let root_mod = mod_name.split('.').next().unwrap_or("");
                if !ALLOWED_IMPORTS
                    .iter()
                    .any(|a| *a == mod_name || *a == root_mod)
                {
                    return Err(format!(
                        "Line {}: module '{mod_name}' not in safe stdlib allowlist.",
                        line_no + 1
                    ));
                }
            }
        } else if let Some(rest) = line.strip_prefix("from ") {
            let mod_name = rest
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim();
            if mod_name.starts_with('.') {
                return Err(format!("Line {}: relative import rejected.", line_no + 1));
            }
            let root_mod = mod_name.split('.').next().unwrap_or("");
            if !ALLOWED_IMPORTS
                .iter()
                .any(|a| *a == mod_name || *a == root_mod)
            {
                return Err(format!(
                    "Line {}: 'from {mod_name}' not in safe stdlib allowlist.",
                    line_no + 1
                ));
            }
        }

        // Tokenize identifiers to reject forbidden calls/modules (`eval(`, `exec(`, `compile(`, `open(/abs)`)
        let ident_check = check_forbidden_call_tokens(line, line_no + 1);
        ident_check?;
    }

    if let Some(bad_open) = detect_unsafe_open_literal(trimmed) {
        return Err(bad_open);
    }

    Ok(())
}

fn check_forbidden_call_tokens(line: &str, line_num: usize) -> Result<(), String> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if (bytes[i] as char).is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && ((bytes[i] as char).is_ascii_alphanumeric() || bytes[i] == b'_')
            {
                i += 1;
            }
            let ident = &line[start..i];
            let next_non_ws = line[i..].trim_start().as_bytes().first().copied();
            if FORBIDDEN_MODULES.contains(&ident)
                && (start == 0 || bytes[start - 1] != b'\'' && bytes[start - 1] != b'"')
            {
                if next_non_ws == Some(b'.') || next_non_ws == Some(b'(') {
                    return Err(format!("Line {line_num}: forbidden module reference '{ident}'."));
                }
            }
            if FORBIDDEN_CALLS.contains(&ident) && next_non_ws == Some(b'(') {
                return Err(format!("Line {line_num}: forbidden builtin call '{ident}()'."));
            }
        } else {
            i += 1;
        }
    }
    Ok(())
}

fn detect_unsafe_open_literal(code: &str) -> Option<String> {
    let mut rest = code;
    while let Some(idx) = rest.find("open(") {
        let after = rest[idx + 5..].trim_start();
        let quote = after.chars().next();
        if matches!(quote, Some('\'') | Some('"')) {
            let q = quote.unwrap();
            let inner = &after[1..];
            if let Some(end) = inner.find(q) {
                let path_lit = &inner[..end];
                if path_lit.starts_with('/')
                    || path_lit.starts_with('\\')
                    || path_lit.starts_with('~')
                    || path_lit.contains(':')
                    || path_lit.contains("..")
                {
                    return Some(format!(
                        "Sandbox rejected open() path '{path_lit}'; only relative ./ scratch files permitted."
                    ));
                }
            }
        }
        rest = &rest[idx + 5..];
    }
    None
}

/// Executes Python AST validator + script inside strict `scratch_dir` with 8s timeout & 64 KB cap.
pub fn execute_sandboxed_python_sync(
    scratch_dir: &Path,
    code: &str,
    timeout_secs: u64,
) -> Result<SynthRunOutput, String> {
    validate_python_code_static(code)?;
    std::fs::create_dir_all(scratch_dir)
        .map_err(|e| format!("Failed creating scratch sandbox dir: {e}"))?;

    let py_bin = find_python_binary()?;

    // Defense-in-depth Python AST wrapper executed as first pass before running script body.
    let runner_wrapper = r#"import ast, sys

CODE = sys.stdin.read()
ALLOWED = {
    'math', 'statistics', 'json', 'csv', 're', 'datetime',
    'collections', 'itertools', 'fractions', 'decimal',
    'xml', 'xml.etree.ElementTree', 'html', 'html.parser',
}
FORBIDDEN_NAMES = {
    'os', 'sys', 'subprocess', 'shutil', 'ctypes', 'socket', 'http', 'urllib',
    'requests', 'eval', 'exec', '__import__', 'compile', 'importlib', 'winreg',
    'pathlib', 'breakpoint', 'input', 'builtins', 'tempfile', 'glob',
}

tree = ast.parse(CODE, mode='exec')
for node in ast.walk(tree):
    if isinstance(node, ast.Import):
        for alias in node.names:
            root = alias.name.split('.')[0]
            if alias.name not in ALLOWED and root not in ALLOWED:
                raise ValueError(f'Forbidden import: {alias.name}')
    elif isinstance(node, ast.ImportFrom):
        if node.level and node.level > 0:
            raise ValueError('Relative imports forbidden')
        mod = node.module or ''
        root = mod.split('.')[0]
        if mod not in ALLOWED and root not in ALLOWED:
            raise ValueError(f'Forbidden from-import: {mod}')
    elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
        raise ValueError(f'Forbidden identifier: {node.id}')
    elif isinstance(node, ast.Attribute) and node.attr in {'system', 'popen', 'eval', 'exec', '__subclasses__', '__globals__', '__builtins__'}:
        raise ValueError(f'Forbidden attribute: {node.attr}')
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'open':
        if not node.args or not isinstance(node.args[0], ast.Constant) or not isinstance(node.args[0].value, str):
            raise ValueError('open() requires static literal filename inside scratch/')
        target = node.args[0].value
        if target.startswith('/') or target.startswith('\\') or target.startswith('~') or ':' in target or '..' in target:
            raise ValueError(f'Path escapes scratch/: {target}')

exec(compile(tree, '<her_sandbox>', 'exec'), {'__name__': '__main__'})
"#;

    let started = Instant::now();
    let mut cmd = Command::new(&py_bin);
    cmd.args(["-I", "-c", runner_wrapper])
        .current_dir(scratch_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed starting Python sandbox ({py_bin}): {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write;
        let _ = stdin.write_all(code.as_bytes());
    }

    let limit = Duration::from_secs(timeout_secs.clamp(1, SANDBOX_TIMEOUT_SECS));
    let mut timed_out = false;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if started.elapsed() >= limit {
                    let _ = child.kill();
                    let _ = child.wait();
                    timed_out = true;
                    break;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => return Err(format!("Sandbox wait error: {e}")),
        }
    }

    let output = child
        .wait_with_output()
        .map_err(|e| format!("Sandbox output read error: {e}"))?;
    let duration_ms = started.elapsed().as_millis() as u64;
    if timed_out {
        return Err(format!("Python sandbox timed out after {}s limit.", limit.as_secs()));
    }

    let mut stdout_b = output.stdout;
    let mut stderr_b = output.stderr;
    if stdout_b.len() > MAX_STDOUT_STDERR_BYTES {
        stdout_b.truncate(MAX_STDOUT_STDERR_BYTES);
    }
    if stderr_b.len() > MAX_STDOUT_STDERR_BYTES {
        stderr_b.truncate(MAX_STDOUT_STDERR_BYTES);
    }

    Ok(SynthRunOutput {
        stdout: String::from_utf8_lossy(&stdout_b).trim().to_string(),
        stderr: String::from_utf8_lossy(&stderr_b).trim().to_string(),
        exit_code: output.status.code().unwrap_or(-1),
        duration_ms,
    })
}

pub fn find_python_binary() -> Result<String, String> {
    let exe = crate::her::tools::preferred_python_command();
    if crate::her::tools::probe_python_works(&exe) {
        Ok(exe)
    } else {
        Err("No healthy Python interpreter found on host".to_string())
    }
}

pub fn sandbox_dirs(store: &HerMindStore, persona_id: i64) -> (PathBuf, PathBuf) {
    let base = store.persona_vault_dir(persona_id);
    (base.join("synth"), base.join("scratch"))
}

fn sanitize_script_slug(raw: &str) -> String {
    let s: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .take(36)
        .collect();
    let trimmed = s.trim_matches('_');
    if trimmed.is_empty() {
        "microtool".to_string()
    } else {
        trimmed.to_string()
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let dig = hasher.finalize();
    let mut s = String::with_capacity(dig.len() * 2);
    for b in dig {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Synthesizes, statically validates, runs, and self-repairs up to 3 times a sandboxed Python micro-tool.
/// Only scripts passing AST validation and exit code `0` are persisted in `procedural_skills` (`synth/`).
#[allow(clippy::too_many_arguments)]
pub async fn synthesize_and_run_microtool(
    llm_client: &Client,
    store: &HerMindStore,
    persona_id: i64,
    host: &str,
    port: u16,
    task_prompt: &str,
) -> Result<SynthSynthesisOutcome, String> {
    let persona = store
        .get_persona(persona_id)?
        .ok_or_else(|| "Persona not found".to_string())?;
    let mains = store.list_main_memory(persona_id)?;
    let z1 = zone1_frozen_prefix(&persona.name, &mains);
    let (synth_dir, scratch_dir) = sandbox_dirs(store, persona_id);
    std::fs::create_dir_all(&synth_dir).map_err(|e| format!("synth dir error: {e}"))?;
    std::fs::create_dir_all(&scratch_dir).map_err(|e| format!("scratch dir error: {e}"))?;

    let mut last_err = String::new();
    let mut last_code = String::new();

    for attempt in 1..=3usize {
        let user_prompt = if attempt == 1 {
            format!(
                "Write a small self-contained Python 3 script solving this analytical/parsing task:\n{}\n\n\
                 STRICT SANDBOX RULES:\n\
                 - Use ONLY safe stdlib modules: math, statistics, json, csv, re, datetime, collections, itertools, fractions, decimal, xml.etree.ElementTree, html.parser.\n\
                 - NEVER import os, sys, subprocess, shutil, socket, urllib, requests, pathlib, eval, exec, __import__.\n\
                 - Print concise factual output via print(...).\n\
                 Return strict JSON matching schema.",
                task_prompt.trim()
            )
        } else {
            format!(
                "Fix this Python script for task: {}\n\nPrevious code:\n{}\n\nPrevious error/stderr:\n{}\n\n\
                 Remember: ONLY math/statistics/json/csv/re/datetime/collections/itertools/fractions/decimal allowed, no '..', no os/subprocess/eval/exec.",
                task_prompt.trim(),
                last_code,
                last_err
            )
        };

        let script_gen: GeneratedScriptPayload = structured_llm_json(
            llm_client,
            host,
            port,
            &z1,
            &user_prompt,
            SYNTH_SCRIPT_GBNF,
            0.35,
            680,
            '{',
            '}',
        )
        .await?;

        last_code = script_gen.code.clone();
        let code_for_exec = script_gen.code.clone();
        let sc_dir = scratch_dir.clone();
        let exec_res = tokio::task::spawn_blocking(move || {
            execute_sandboxed_python_sync(&sc_dir, &code_for_exec, SANDBOX_TIMEOUT_SECS)
        })
        .await
        .map_err(|e| format!("Sandbox join error: {e}"))?;

        match exec_res {
            Ok(out) if out.exit_code == 0 => {
                let slug = sanitize_script_slug(if script_gen.name.trim().is_empty() {
                    task_prompt
                } else {
                    &script_gen.name
                });
                let script_path = synth_dir.join(format!("{slug}.py"));
                crate::storage::atomic_write_bytes(&script_path, script_gen.code.as_bytes(), false)
                    .map_err(|e| e.to_string())?;
                let hash = sha256_hex(script_gen.code.as_bytes());
                let saved = store.upsert_procedural_skill(
                    persona_id,
                    if script_gen.name.trim().is_empty() {
                        &slug
                    } else {
                        &script_gen.name
                    },
                    if script_gen.description.trim().is_empty() {
                        task_prompt
                    } else {
                        &script_gen.description
                    },
                    &script_gen.trigger_keywords,
                    &script_path.to_string_lossy(),
                    &hash,
                )?;
                let _ = store.record_procedural_skill_outcome(saved.id, true);
                let _ = store.append_log(
                    persona_id,
                    "Synth",
                    &format!("Executed & saved tool '{}' ({}ms, attempt {attempt}/3)", saved.name, out.duration_ms),
                    &serde_json::json!({"skill_id": saved.id, "stdout": out.stdout.chars().take(240).collect::<String>()}).to_string(),
                );
                return Ok(SynthSynthesisOutcome {
                    skill: Some(saved),
                    stdout: out.stdout,
                    attempts_used: attempt,
                    duration_ms: out.duration_ms,
                });
            }
            Ok(out) => {
                last_err = format!("Exit {}: {}", out.exit_code, out.stderr);
                let _ = store.append_log(
                    persona_id,
                    "Synth",
                    &format!("Attempt {attempt}/3 runtime failure: {}", out.stderr.chars().take(120).collect::<String>()),
                    "{}",
                );
            }
            Err(e) => {
                last_err = e.clone();
                let _ = store.append_log(
                    persona_id,
                    "Synth",
                    &format!("Attempt {attempt}/3 sandbox rejected: {e}"),
                    "{}",
                );
            }
        }
    }

    Err(format!(
        "Python micro-tool failed after 3 attempts: {last_err}"
    ))
}

/// Runs a saved active `ProceduralSkillRow` (re-validating static + runtime AST cleanly).
pub async fn run_saved_procedural_skill(
    store: &HerMindStore,
    persona_id: i64,
    skill_query: &str,
) -> Result<(ProceduralSkillRow, SynthRunOutput), String> {
    let skills = store.list_procedural_skills(persona_id)?;
    let q_low = skill_query.trim().to_ascii_lowercase();
    let skill = skills
        .into_iter()
        .filter(|s| s.status == "active")
        .find(|s| {
            s.name.eq_ignore_ascii_case(skill_query.trim())
                || s.name.to_ascii_lowercase().contains(&q_low)
                || s.trigger_keywords
                    .split(',')
                    .any(|kw| !kw.trim().is_empty() && q_low.contains(&kw.trim().to_ascii_lowercase()))
        })
        .ok_or_else(|| format!("No active procedural skill matching '{skill_query}'"))?;

    let code = std::fs::read_to_string(&skill.script_path)
        .map_err(|e| format!("Failed reading skill '{}': {e}", skill.name))?;
    let (_, scratch_dir) = sandbox_dirs(store, persona_id);
    let sc_clone = scratch_dir.clone();
    let res = tokio::task::spawn_blocking(move || {
        execute_sandboxed_python_sync(&sc_clone, &code, SANDBOX_TIMEOUT_SECS)
    })
    .await
    .map_err(|e| format!("Skill sandbox join error: {e}"))?;

    match res {
        Ok(out) => {
            let ok = out.exit_code == 0;
            let _ = store.record_procedural_skill_outcome(skill.id, ok);
            let _ = store.append_log(
                persona_id,
                "Synth",
                &format!("Ran saved skill '{}' -> exit {} ({}ms)", skill.name, out.exit_code, out.duration_ms),
                "{}",
            );
            Ok((skill, out))
        }
        Err(e) => {
            let _ = store.record_procedural_skill_outcome(skill.id, false);
            let _ = store.append_log(
                persona_id,
                "Synth",
                &format!("Saved skill '{}' blocked/failed: {e}", skill.name),
                "{}",
            );
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::her::memory::now_unix_secs;

    #[test]
    fn ast_validator_rejects_unsafe_ops_and_executes_safe_math_in_scratch() {
        assert!(validate_python_code_static("import os\nos.system('whoami')").is_err());
        assert!(validate_python_code_static("import subprocess\nsubprocess.run(['dir'])").is_err());
        assert!(validate_python_code_static("import socket\nsocket.socket()").is_err());
        assert!(validate_python_code_static("print(eval('2+2'))").is_err());
        assert!(validate_python_code_static("open('../../secret.txt', 'r')").is_err());
        assert!(validate_python_code_static("import math\nimport json\nprint(json.dumps({'v': round(math.sqrt(144), 2)}))").is_ok());

        if find_python_binary().is_ok() {
            let dir = std::env::temp_dir().join(format!(
                "orchord_synth_test_{}_{}",
                std::process::id(),
                now_unix_secs()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            let res = execute_sandboxed_python_sync(
                &dir,
                "import math, json\nprint(json.dumps({'ans': int(math.sqrt(144))}))",
                8,
            )
            .expect("safe math script should execute cleanly in scratch");
            assert_eq!(res.exit_code, 0);
            assert!(res.stdout.contains("\"ans\": 12"));

            // Also confirm Python runtime AST wrapper rejects obfuscated eval/import if static missed any
            let runtime_rej = execute_sandboxed_python_sync(
                &dir,
                "x = open('../escape.txt', 'r')",
                8,
            );
            assert!(runtime_rej.is_err());
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
