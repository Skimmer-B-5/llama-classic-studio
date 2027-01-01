//! Custom Scripts, MCP Servers (stdio & HTTP JSON-RPC 2.0), and Live Lookup Orchestrator.
//!
//! Persists configuration in `<app_data_dir>/her_tools.json` and starter scripts in
//! `<app_data_dir>/her_scripts/`. Zero extra VRAM usage.

use crate::her::web::{self, CleanPageExcerpt};
use crate::storage::{app_data_dir, atomic_write_json_pretty};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const MAX_TOOL_OUTPUT_CHARS: usize = 4000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomScriptTool {
    pub id: String,
    pub name: String,
    pub description: String,
    pub enabled: bool,
    /// Comma-separated keywords that trigger in chat (`*` = run on any live query).
    pub trigger_keywords: String,
    pub command: String,
    /// Space-separated arguments template; supports `{query}` and `{url}` placeholders.
    pub args_template: String,
    pub timeout_secs: u64,
    #[serde(default)]
    pub last_status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum McpTransportKind {
    Stdio,
    Http,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolInfo {
    pub name: String,
    pub description: String,
    #[serde(default)]
    pub param_keys: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub id: String,
    pub name: String,
    pub description: String,
    pub enabled: bool,
    pub transport: McpTransportKind,
    /// For Stdio: executable (`python`, `npx`, `node`, etc.). For Http: endpoint URL.
    pub endpoint_or_command: String,
    /// For Stdio: CLI arguments (quoted spaces respected).
    pub args: String,
    #[serde(default)]
    pub bearer_token: String,
    #[serde(default)]
    pub env_vars: BTreeMap<String, String>,
    #[serde(default)]
    pub discovered_tools: Vec<McpToolInfo>,
    #[serde(default)]
    pub last_status: String,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HerToolsConfig {
    pub live_web_in_chat: bool,
    pub live_tools_in_autotrain: bool,
    pub include_builtin_search: bool,
    /// Disables SafeSearch (`kp=-2` on DuckDuckGo, `include_over_18=on` on Reddit) so real adult
    /// biographical/historical/controversial queries return unfiltered results. Default: ON.
    #[serde(default = "default_true")]
    pub explicit_search: bool,
    #[serde(default)]
    pub custom_scripts: Vec<CustomScriptTool>,
    #[serde(default)]
    pub mcp_servers: Vec<McpServerConfig>,
}

impl Default for HerToolsConfig {
    fn default() -> Self {
        Self {
            live_web_in_chat: true,
            live_tools_in_autotrain: true,
            include_builtin_search: true,
            explicit_search: true,
            custom_scripts: Vec::new(),
            mcp_servers: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct LiveSourceItem {
    pub title: String,
    pub uri: String,
    pub snippet: String,
    pub provider: String,
}

#[derive(Debug, Clone, Default)]
pub struct LiveLookupBundle {
    pub sources: Vec<LiveSourceItem>,
    pub logs: Vec<String>,
}

pub fn tools_config_path() -> PathBuf {
    app_data_dir().join("her_tools.json")
}

pub fn her_scripts_dir() -> PathBuf {
    app_data_dir().join("her_scripts")
}

pub fn load_tools_config() -> HerToolsConfig {
    let path = tools_config_path();
    let Ok(bytes) = std::fs::read(&path) else {
        return HerToolsConfig::default();
    };
    serde_json::from_slice(&bytes).unwrap_or_default()
}

pub fn save_tools_config(cfg: &HerToolsConfig) -> Result<(), String> {
    atomic_write_json_pretty(&tools_config_path(), cfg)
        .map_err(|e| format!("Save her_tools.json failed: {e}"))
}

/// Writes a self-contained starter Python web/scraper script (`orchord_web_tool.py`)
/// using Python stdlib + optional `trafilatura`/`bs4`/`langchain` if installed.
pub fn ensure_starter_python_scraper_file() -> Result<PathBuf, String> {
    let dir = her_scripts_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("Create her_scripts failed: {e}"))?;
    let path = dir.join("orchord_web_tool.py");
    let script = r##"#!/usr/bin/env python3
"""Orchord Her Starter Web Scraper & Search Custom Script.
Receives --query / --url (and optional JSON via stdin) and prints clean UTF-8 text/JSON.
Automatically upgrades extraction if beautifulsoup4 or trafilatura is installed.
"""
import argparse, html, json, re, sys, urllib.parse, urllib.request

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"

def fetch_url(url: str, max_bytes: int = 240000) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Only http:// and https:// URLs are permitted")
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
    with urllib.request.urlopen(req, timeout=8) as r:
        raw = r.read(max_bytes)
    text = raw.decode("utf-8", errors="replace")
    try:
        import trafilatura
        extracted = trafilatura.extract(text)
        if extracted and len(extracted) > 80:
            return extracted[:2500]
    except Exception:
        pass
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
            tag.decompose()
        return " ".join(soup.get_text(" ").split())[:2500]
    except Exception:
        pass
    cleaned = re.sub(r"<(script|style|nav|footer)[^>]*>.*?</\1>", " ", text, flags=re.I | re.S)
    cleaned = html.unescape(re.sub(r"<[^>]+>", " ", cleaned))
    return re.sub(r"\s+", " ", cleaned).strip()[:2500]

def search_multi(query: str) -> str:
    out = []
    # 1. DuckDuckGo Lite with SafeSearch OFF (kp=-2) for unfiltered biographical/adult research
    try:
        q = urllib.parse.urlencode({"q": query, "kp": "-2"})
        req = urllib.request.Request(
            f"https://lite.duckduckgo.com/lite/?{q}",
            headers={"User-Agent": UA, "Cookie": "p=-2"},
        )
        with urllib.request.urlopen(req, timeout=6) as r:
            body = r.read(200000).decode("utf-8", errors="replace")
        if len(body) > 600:
            links = re.findall(r'<a[^>]+href=[\'"]([^\'"]+)[\'"][^>]*>(.*?)</a>', body, flags=re.I | re.S)
            for href, title in links:
                if "duckduckgo.com" in href or href.startswith("#") or href.startswith("/"):
                    continue
                t = html.unescape(re.sub(r"<[^>]+>", "", title)).strip()
                if len(t) > 4:
                    out.append(f"- [DDG] {t} ({href})")
                if len(out) >= 3:
                    break
    except Exception:
        pass
    # 2. Reddit public JSON search (include_over_18=on) for candid adult/controversy discussions
    if len(out) < 4:
        try:
            rq = urllib.parse.quote_plus(query)
            req = urllib.request.Request(
                f"https://www.reddit.com/search.json?q={rq}&limit=3&sort=relevance&include_over_18=on",
                headers={"User-Agent": "OrchordResearch/3.1 (local desktop studio)"},
            )
            with urllib.request.urlopen(req, timeout=6) as r:
                data = json.loads(r.read(160000).decode("utf-8", errors="replace"))
            for ch in (data.get("data") or {}).get("children", [])[:3]:
                d = ch.get("data") or {}
                t = (d.get("title") or "").strip()
                pl = d.get("permalink") or ""
                if t and pl:
                    out.append(f"- [Reddit] {t} (https://www.reddit.com{pl})")
        except Exception:
            pass
    # 3. Wikipedia OpenSearch API
    try:
        wq = urllib.parse.quote_plus(query)
        req = urllib.request.Request(
            f"https://en.wikipedia.org/w/api.php?action=opensearch&search={wq}&limit=3&namespace=0&format=json",
            headers={"User-Agent": UA},
        )
        with urllib.request.urlopen(req, timeout=6) as r:
            data = json.loads(r.read(120000).decode("utf-8", errors="replace"))
        if isinstance(data, list) and len(data) >= 4:
            for t, d, u in zip(data[1], data[2], data[3]):
                out.append(f"- [Wiki] {t}: {d} ({u})")
    except Exception:
        pass
    # 3. OpenAlex scholarly works fallback
    if len(out) < 3:
        try:
            oq = urllib.parse.quote_plus(query)
            req = urllib.request.Request(
                f"https://api.openalex.org/works?search={oq}&per-page=3",
                headers={"User-Agent": UA},
            )
            with urllib.request.urlopen(req, timeout=6) as r:
                data = json.loads(r.read(160000).decode("utf-8", errors="replace"))
            for w in data.get("results", [])[:3]:
                out.append(f"- [OpenAlex] {w.get('title','')} ({w.get('publication_year','')}) [{w.get('doi') or w.get('id','')}]")
        except Exception:
            pass
    return "\n".join(out[:6])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", nargs="?", const="", default="")
    ap.add_argument("--url", nargs="?", const="", default="")
    args = ap.parse_args()
    query, url = (args.query or "").strip(), (args.url or "").strip()
    if not query and not url and not sys.stdin.isatty():
        try:
            payload = json.loads(sys.stdin.read() or "{}")
            query = (payload.get("query") or "").strip()
            url = (payload.get("url") or "").strip()
        except Exception:
            pass
    parts = []
    if url:
        try:
            parts.append(f"[URL Scrape: {url}]\n" + fetch_url(url))
        except Exception as e:
            parts.append(f"[URL Error: {e}]")
    if query:
        try:
            res = search_multi(query)
            if res:
                parts.append(f"[Script Search: {query}]\n" + res)
        except Exception as e:
            parts.append(f"[Search Error: {e}]")
    print("\n\n".join(parts))

if __name__ == "__main__":
    main()
"##;
    std::fs::write(&path, script.as_bytes()).map_err(|e| format!("Write script failed: {e}"))?;
    Ok(path)
}

/// Writes a full working standard-MCP (`2024-11-05` stdio JSON-RPC 2.0) server script (`orchord_mcp_web.py`)
/// exposing `web_search` and `fetch_url` tools.
pub fn ensure_starter_mcp_server_file() -> Result<PathBuf, String> {
    let dir = her_scripts_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("Create her_scripts failed: {e}"))?;
    let path = dir.join("orchord_mcp_web.py");
    let script = r##"#!/usr/bin/env python3
"""Minimal standard MCP 2024-11-05 stdio JSON-RPC 2.0 Web Research Server for Orchord."""
import html, json, re, sys, urllib.parse, urllib.request

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"

def http_get(url: str, max_bytes: int = 200000) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Only http:// and https:// URLs are permitted")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=8) as r:
        return r.read(max_bytes).decode("utf-8", errors="replace")

def tool_web_search(query: str) -> str:
    lines = []
    # 1. DuckDuckGo Lite (SafeSearch off: kp=-2)
    try:
        dq = urllib.parse.urlencode({"q": query, "kp": "-2"})
        req = urllib.request.Request(
            f"https://lite.duckduckgo.com/lite/?{dq}",
            headers={"User-Agent": UA, "Cookie": "p=-2"},
        )
        with urllib.request.urlopen(req, timeout=6) as r:
            body = r.read(180000).decode("utf-8", errors="replace")
        for href, title in re.findall(r'<a[^>]+href=[\'"]([^\'"]+)[\'"][^>]*>(.*?)</a>', body, flags=re.I | re.S):
            if "duckduckgo.com" in href or href.startswith("#") or href.startswith("/"):
                continue
            t = html.unescape(re.sub(r"<[^>]+>", "", title)).strip()
            if len(t) > 4:
                lines.append(f"- [DDG] {t} ({href})")
            if len(lines) >= 3:
                break
    except Exception:
        pass
    # 2. Reddit public JSON search (include_over_18=on)
    if len(lines) < 3:
        try:
            rq = urllib.parse.quote_plus(query)
            req = urllib.request.Request(
                f"https://www.reddit.com/search.json?q={rq}&limit=2&sort=relevance&include_over_18=on",
                headers={"User-Agent": "OrchordResearch/3.1 (local desktop studio)"},
            )
            with urllib.request.urlopen(req, timeout=6) as r:
                data = json.loads(r.read(140000).decode("utf-8", errors="replace"))
            for ch in (data.get("data") or {}).get("children", [])[:2]:
                d = ch.get("data") or {}
                t = (d.get("title") or "").strip()
                pl = d.get("permalink") or ""
                if t and pl:
                    lines.append(f"- [Reddit] {t} (https://www.reddit.com{pl})")
        except Exception:
            pass
    # 3. OpenAlex scholarly fallback
    try:
        q = urllib.parse.quote_plus(query)
        raw = http_get(f"https://api.openalex.org/works?search={q}&per-page=3", 180000)
        data = json.loads(raw)
        for w in data.get("results", [])[:3]:
            title = w.get("title") or ""
            yr = w.get("publication_year") or ""
            doi = w.get("doi") or w.get("id") or ""
            lines.append(f"- {title} ({yr}) [{doi}]")
    except Exception:
        pass
    return "\n".join(lines[:6]) or f"No hits for {query}"

def tool_fetch_url(url: str) -> str:
    raw = http_get(url, 220000)
    cleaned = re.sub(r"<(script|style|nav|footer)[^>]*>.*?</\1>", " ", raw, flags=re.I | re.S)
    cleaned = html.unescape(re.sub(r"<[^>]+>", " ", cleaned))
    return re.sub(r"\s+", " ", cleaned).strip()[:2400]

TOOLS = [
    {
        "name": "web_search",
        "description": "Search OpenAlex live scholarly index by topic or question.",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"]
        }
    },
    {
        "name": "fetch_url",
        "description": "Fetch and clean HTML page text from a URL.",
        "inputSchema": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"]
        }
    }
]

def respond(req_id, result=None, error=None):
    msg = {"jsonrpc": "2.0", "id": req_id}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
    except Exception:
        continue
    method = req.get("method", "")
    req_id = req.get("id")
    if method == "initialize":
        respond(req_id, {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "orchord-starter-mcp-web", "version": "1.0.0"}
        })
    elif method.startswith("notifications/"):
        continue
    elif method == "tools/list":
        respond(req_id, {"tools": TOOLS})
    elif method == "tools/call":
        params = req.get("params") or {}
        name = params.get("name", "")
        args = params.get("arguments") or {}
        try:
            if name == "web_search":
                txt = tool_web_search(args.get("query", ""))
            elif name == "fetch_url":
                txt = tool_fetch_url(args.get("url", ""))
            else:
                txt = f"Unknown tool: {name}"
            respond(req_id, {"content": [{"type": "text", "text": txt}]})
        except Exception as e:
            respond(req_id, {"content": [{"type": "text", "text": f"Tool error: {e}"}], "isError": True})
    elif req_id is not None:
        respond(req_id, {})
"##;
    std::fs::write(&path, script.as_bytes()).map_err(|e| format!("Write MCP script failed: {e}"))?;
    Ok(path)
}

/// Splits shell-like argument strings while preserving double/single quoted tokens.
pub fn split_args_preserving_quotes(raw: &str) -> Vec<String> {
    let mut args = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        match quote {
            Some(q) if c == q => {
                quote = None;
            }
            Some(_) => cur.push(c),
            None if c == '"' || c == '\'' => {
                quote = Some(c);
            }
            None if c.is_whitespace() => {
                if !cur.is_empty() {
                    args.push(std::mem::take(&mut cur));
                }
            }
            None => cur.push(c),
        }
    }
    if !cur.is_empty() {
        args.push(cur);
    }
    args
}

fn configure_hidden(cmd: &mut Command) {
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    #[cfg(not(windows))]
    let _ = cmd;
}

pub fn probe_python_works(exe: &str) -> bool {
    let mut cmd = Command::new(exe);
    cmd.args(["-c", "import encodings, json, sys"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    configure_hidden(&mut cmd);
    cmd.status().map(|s| s.success()).unwrap_or(false)
}

/// Resolves a healthy working Python interpreter, working around broken global `python.exe` stubs
/// (e.g. missing `encodings` in an old `Python310` install while `%LOCALAPPDATA%\Python\bin\python.exe` works).
pub fn preferred_python_command() -> String {
    static CACHED_PY: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    CACHED_PY
        .get_or_init(|| {
            let mut candidates: Vec<String> = vec!["python".to_string(), "python3".to_string()];
            if let Ok(local) = std::env::var("LOCALAPPDATA") {
                let base = PathBuf::from(local).join("Python");
                candidates.push(base.join("bin").join("python.exe").to_string_lossy().into_owned());
                if let Ok(entries) = std::fs::read_dir(&base) {
                    for e in entries.flatten() {
                        let p = e.path().join("python.exe");
                        if p.is_file() {
                            candidates.push(p.to_string_lossy().into_owned());
                        }
                    }
                }
            }
            for cand in &candidates {
                if probe_python_works(cand) {
                    return cand.clone();
                }
            }
            "python".to_string()
        })
        .clone()
}

fn resolve_command_executable(raw_cmd: &str) -> String {
    let trimmed = raw_cmd.trim();
    if trimmed.eq_ignore_ascii_case("python") || trimmed.eq_ignore_ascii_case("python3") {
        preferred_python_command()
    } else {
        trimmed.to_string()
    }
}

/// Substitutes `{query}` / `{url}` into a custom script's argument template while
/// omitting optional `--url` / `--query` flag pairs when their value is empty.
pub fn build_custom_script_args(args_template: &str, query: &str, url: Option<&str>) -> Vec<String> {
    let q_str = query.trim();
    let u_str = url.unwrap_or("").trim();
    let raw_tokens = split_args_preserving_quotes(args_template);
    let mut out = Vec::with_capacity(raw_tokens.len());
    let mut i = 0;
    while i < raw_tokens.len() {
        let tok = &raw_tokens[i];
        let low = tok.to_ascii_lowercase();
        if let Some(next) = raw_tokens.get(i + 1) {
            if (low == "--url" || low == "-u")
                && next.contains("{url}")
                && next.replace("{url}", "").trim().is_empty()
                && u_str.is_empty()
            {
                i += 2;
                continue;
            }
            if (low == "--query" || low == "-q")
                && next.contains("{query}")
                && next.replace("{query}", "").trim().is_empty()
                && q_str.is_empty()
            {
                i += 2;
                continue;
            }
        }
        if low.starts_with("--url=")
            && tok[6..].contains("{url}")
            && tok[6..].replace("{url}", "").trim().is_empty()
            && u_str.is_empty()
        {
            i += 1;
            continue;
        }
        if low.starts_with("--query=")
            && tok[8..].contains("{query}")
            && tok[8..].replace("{query}", "").trim().is_empty()
            && q_str.is_empty()
        {
            i += 1;
            continue;
        }
        let replaced = tok.replace("{query}", query).replace("{url}", url.unwrap_or(""));
        out.push(replaced);
        i += 1;
    }
    out
}

/// Executes a custom CLI/Python/Node/PowerShell script tool with timeout & capped output.
pub async fn run_custom_script(
    tool: &CustomScriptTool,
    query: &str,
    url: Option<&str>,
) -> Result<String, String> {
    let tool = tool.clone();
    let query = query.to_string();
    let url_str = url.unwrap_or("").to_string();

    tokio::task::spawn_blocking(move || {
        let parsed_args = build_custom_script_args(
            &tool.args_template,
            &query,
            if url_str.is_empty() {
                None
            } else {
                Some(url_str.as_str())
            },
        );
        let exe = resolve_command_executable(&tool.command);
        let mut cmd = Command::new(&exe);
        cmd.args(&parsed_args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        configure_hidden(&mut cmd);

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Spawn script '{exe}' failed: {e}"))?;

        if let Some(mut stdin) = child.stdin.take() {
            let payload = json!({ "query": query, "url": url_str }).to_string();
            let _ = stdin.write_all(payload.as_bytes());
        }

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let out_handle = std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut s) = stdout {
                let _ = s.by_ref().take(32 * 1024).read_to_end(&mut buf);
            }
            String::from_utf8_lossy(&buf).into_owned()
        });
        let err_handle = std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut s) = stderr {
                let _ = s.by_ref().take(8 * 1024).read_to_end(&mut buf);
            }
            String::from_utf8_lossy(&buf).into_owned()
        });

        let timeout = Duration::from_secs(tool.timeout_secs.clamp(3, 45));
        let start = Instant::now();
        let mut timed_out = false;
        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break Some(st),
                Ok(None) => {
                    if start.elapsed() >= timeout {
                        let _ = child.kill();
                        let _ = child.wait();
                        timed_out = true;
                        break None;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
                Err(_) => break None,
            }
        };

        let out_txt = out_handle.join().unwrap_or_default().trim().to_string();
        let err_txt = err_handle.join().unwrap_or_default().trim().to_string();
        if timed_out {
            return Err(format!("Script '{}' timed out after {}s", tool.name, timeout.as_secs()));
        }
        if let Some(st) = status
            && !st.success()
            && out_txt.is_empty()
        {
            return Err(format!(
                "Script '{}' exited {}: {}",
                tool.name,
                st.code().unwrap_or(-1),
                err_txt
            ));
        }
        if out_txt.is_empty() {
            Err(format!("Script '{}' produced empty output", tool.name))
        } else {
            Ok(out_txt.chars().take(MAX_TOOL_OUTPUT_CHARS).collect())
        }
    })
    .await
    .map_err(|e| format!("Script join error: {e}"))?
}

fn parse_mcp_tool_list(val: &Value) -> Vec<McpToolInfo> {
    let Some(arr) = val.pointer("/result/tools").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|t| {
            let name = t.get("name").and_then(|v| v.as_str())?.trim().to_string();
            let description = t
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let param_keys = t
                .pointer("/inputSchema/properties")
                .and_then(|p| p.as_object())
                .map(|m| m.keys().cloned().collect())
                .unwrap_or_default();
            Some(McpToolInfo {
                name,
                description,
                param_keys,
            })
        })
        .collect()
}

fn extract_mcp_call_text(val: &Value) -> String {
    if let Some(arr) = val.pointer("/result/content").and_then(|v| v.as_array()) {
        let mut texts = Vec::new();
        for item in arr {
            if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                texts.push(t.trim().to_string());
            }
        }
        let joined = texts.join("\n");
        if !joined.is_empty() {
            return joined.chars().take(MAX_TOOL_OUTPUT_CHARS).collect();
        }
    }
    val.get("result")
        .map(|r| r.to_string().chars().take(MAX_TOOL_OUTPUT_CHARS).collect())
        .unwrap_or_default()
}

fn recv_json_rpc_id(
    rx: &std::sync::mpsc::Receiver<String>,
    expected_id: u64,
    deadline: Instant,
) -> Result<Value, String> {
    loop {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(format!("MCP stdio timeout waiting for response id={expected_id}"));
        }
        let line = rx
            .recv_timeout(rem)
            .map_err(|_| format!("MCP stdio closed/timed out waiting for id={expected_id}"))?;
        if let Ok(v) = serde_json::from_str::<Value>(line.trim())
            && v.get("id").and_then(|id| id.as_u64()) == Some(expected_id)
        {
            if let Some(err) = v.get("error") {
                return Err(format!("MCP error: {err}"));
            }
            return Ok(v);
        }
    }
}

fn run_mcp_stdio_session(
    cfg: &McpServerConfig,
    invoke_tool: Option<(&str, Value)>,
) -> Result<(Vec<McpToolInfo>, Option<String>), String> {
    let parsed_args = split_args_preserving_quotes(&cfg.args);
    let exe = resolve_command_executable(&cfg.endpoint_or_command);
    let mut cmd = Command::new(&exe);
    cmd.args(&parsed_args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in &cfg.env_vars {
        cmd.env(k, v);
    }
    configure_hidden(&mut cmd);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Spawn MCP '{exe}' failed: {e}"))?;
    let mut stdin = child.stdin.take().ok_or("MCP stdin missing")?;
    let stdout = child.stdout.take().ok_or("MCP stdout missing")?;
    let stderr = child.stderr.take();

    let err_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut s) = stderr {
            let _ = s.by_ref().take(4 * 1024).read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).into_owned()
    });

    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines().map_while(Result::ok) {
            if !line.trim().is_empty() && tx.send(line).is_err() {
                break;
            }
        }
    });

    let res = (|| -> Result<(Vec<McpToolInfo>, Option<String>), String> {
        let init = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "orchord-her", "version": "3.0.0" }
            }
        });
        stdin
            .write_all(format!("{init}\n").as_bytes())
            .and_then(|_| stdin.flush())
            .map_err(|e| format!("MCP write initialize: {e}"))?;
        let _ = recv_json_rpc_id(&rx, 1, Instant::now() + Duration::from_secs(10))?;

        let notif = json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
            "params": {}
        });
        stdin
            .write_all(format!("{notif}\n").as_bytes())
            .and_then(|_| stdin.flush())
            .map_err(|e| format!("MCP write initialized: {e}"))?;

        let list_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        });
        stdin
            .write_all(format!("{list_req}\n").as_bytes())
            .and_then(|_| stdin.flush())
            .map_err(|e| format!("MCP write tools/list: {e}"))?;
        let list_resp = recv_json_rpc_id(&rx, 2, Instant::now() + Duration::from_secs(10))?;
        let tools = parse_mcp_tool_list(&list_resp);

        let mut call_out = None;
        if let Some((tool_name, args_obj)) = invoke_tool {
            let call_req = json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": tool_name,
                    "arguments": args_obj,
                }
            });
            stdin
                .write_all(format!("{call_req}\n").as_bytes())
                .and_then(|_| stdin.flush())
                .map_err(|e| format!("MCP write tools/call: {e}"))?;
            let call_resp = recv_json_rpc_id(&rx, 3, Instant::now() + Duration::from_secs(12))?;
            call_out = Some(extract_mcp_call_text(&call_resp));
        }
        Ok((tools, call_out))
    })();

    drop(stdin);
    let _ = child.kill();
    let _ = child.wait();
    let err_txt = err_handle.join().unwrap_or_default().trim().to_string();
    res.map_err(|e| {
        if err_txt.is_empty() {
            e
        } else {
            format!("{e} | stderr: {err_txt}")
        }
    })
}

fn parse_http_json_or_sse(text: &str) -> Option<Value> {
    let trimmed = text.trim();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            return Some(v);
        }
    }
    for line in trimmed.lines() {
        let t = line.trim();
        if let Some(data) = t.strip_prefix("data:")
            && let Ok(v) = serde_json::from_str::<Value>(data.trim())
            && (v.get("result").is_some() || v.get("error").is_some())
        {
            return Some(v);
        }
    }
    None
}

async fn post_mcp_http(
    client: &Client,
    cfg: &McpServerConfig,
    session_id: Option<&str>,
    payload: &Value,
) -> Result<(Option<String>, Option<Value>), String> {
    let mut req = client
        .post(cfg.endpoint_or_command.trim())
        .header("Accept", "application/json, text/event-stream")
        .header("Content-Type", "application/json");
    if !cfg.bearer_token.trim().is_empty() {
        req = req.bearer_auth(cfg.bearer_token.trim());
    }
    if let Some(sid) = session_id {
        req = req.header("Mcp-Session-Id", sid);
    }
    let resp = req
        .json(payload)
        .send()
        .await
        .map_err(|e| format!("MCP HTTP error: {e}"))?;
    let next_sid = resp
        .headers()
        .get("mcp-session-id")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
        .or_else(|| session_id.map(|s| s.to_string()));
    if !resp.status().is_success() {
        let st = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("MCP HTTP {st}: {body}"));
    }
    let txt = resp.text().await.unwrap_or_default();
    if txt.trim().is_empty() {
        return Ok((next_sid, None));
    }
    let val = parse_http_json_or_sse(&txt);
    if let Some(ref v) = val
        && let Some(err) = v.get("error")
    {
        return Err(format!("MCP error: {err}"));
    }
    Ok((next_sid, val))
}

async fn run_mcp_http_session(
    client: &Client,
    cfg: &McpServerConfig,
    invoke_tool: Option<(&str, Value)>,
) -> Result<(Vec<McpToolInfo>, Option<String>), String> {
    let init = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": { "name": "orchord-her", "version": "3.0.0" }
        }
    });
    let (sid, _) = post_mcp_http(client, cfg, None, &init).await?;
    let _ = post_mcp_http(
        client,
        cfg,
        sid.as_deref(),
        &json!({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}),
    )
    .await;
    let (sid, list_val) = post_mcp_http(
        client,
        cfg,
        sid.as_deref(),
        &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
    )
    .await?;
    let tools = list_val.as_ref().map(parse_mcp_tool_list).unwrap_or_default();

    let mut out = None;
    if let Some((tool_name, args_obj)) = invoke_tool {
        let (_, call_val) = post_mcp_http(
            client,
            cfg,
            sid.as_deref(),
            &json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": { "name": tool_name, "arguments": args_obj }
            }),
        )
        .await?;
        if let Some(v) = call_val {
            out = Some(extract_mcp_call_text(&v));
        }
    }
    Ok((tools, out))
}

/// Discovers tools from a configured MCP server (stdio or HTTP).
pub async fn mcp_discover_tools(
    client: &Client,
    cfg: &McpServerConfig,
) -> Result<Vec<McpToolInfo>, String> {
    match cfg.transport {
        McpTransportKind::Stdio => {
            let cfg_c = cfg.clone();
            tokio::task::spawn_blocking(move || run_mcp_stdio_session(&cfg_c, None).map(|(t, _)| t))
                .await
                .map_err(|e| format!("MCP task error: {e}"))?
        }
        McpTransportKind::Http => run_mcp_http_session(client, cfg, None).await.map(|(t, _)| t),
    }
}

/// Calls a named MCP tool cleanly over stdio or HTTP.
pub async fn mcp_call_tool(
    client: &Client,
    cfg: &McpServerConfig,
    tool_name: &str,
    arguments: Value,
) -> Result<(Vec<McpToolInfo>, String), String> {
    let (tools, out) = match cfg.transport {
        McpTransportKind::Stdio => {
            let cfg_c = cfg.clone();
            let tname = tool_name.to_string();
            tokio::task::spawn_blocking(move || run_mcp_stdio_session(&cfg_c, Some((&tname, arguments))))
                .await
                .map_err(|e| format!("MCP task error: {e}"))??
        }
        McpTransportKind::Http => run_mcp_http_session(client, cfg, Some((tool_name, arguments))).await?,
    };
    Ok((tools, out.unwrap_or_default()))
}

pub fn extract_urls_from_text(text: &str) -> Vec<String> {
    let mut urls = Vec::new();
    for tok in text.split_whitespace() {
        let trimmed = tok.trim_matches(|c: char| matches!(c, '"' | '\'' | '(' | ')' | '[' | ']' | '<' | '>' | ',' | ';'));
        if (trimmed.starts_with("https://") || trimmed.starts_with("http://"))
            && trimmed.len() > 10
            && !urls.iter().any(|u| u == trimmed)
        {
            urls.push(trimmed.to_string());
        }
    }
    urls
}

pub fn should_trigger_live_lookup_in_chat(user_text: &str, cfg: &HerToolsConfig) -> bool {
    if !cfg.live_web_in_chat {
        return false;
    }
    if !extract_urls_from_text(user_text).is_empty() {
        return true;
    }
    let low = user_text.to_ascii_lowercase();
    for script in &cfg.custom_scripts {
        if script.enabled {
            let kw = script.trigger_keywords.trim();
            // Wildcard `*` means the script can service any lookup query once triggered,
            // NEVER that every single casual chat turn should spawn a live web scrape.
            if kw.is_empty() || kw == "*" {
                continue;
            }
            if kw
                .split(',')
                .map(|k| k.trim().to_ascii_lowercase())
                .filter(|k| !k.is_empty() && k != "*")
                .any(|k| low.contains(&k))
            {
                return true;
            }
        }
    }
    let explicit_triggers = [
        "search online",
        "search the web",
        "search web",
        "search for ",
        "look up ",
        "lookup ",
        "find online",
        "check online",
        "browse ",
        "scrape ",
        "wikipedia",
        "latest news",
        "current news",
    ];
    explicit_triggers.iter().any(|t| low.contains(t))
}

fn select_best_mcp_tool<'a>(tools: &'a [McpToolInfo], has_url: bool) -> Option<&'a McpToolInfo> {
    if tools.is_empty() {
        return None;
    }
    let desired: &[&str] = if has_url {
        &["fetch", "scrape", "read", "url", "get", "page"]
    } else {
        &["search", "query", "find", "lookup", "web", "wiki", "arxiv"]
    };
    tools
        .iter()
        .find(|t| {
            let low = format!("{} {}", t.name, t.description).to_ascii_lowercase();
            desired.iter().any(|d| low.contains(d))
        })
        .or_else(|| tools.first())
}

fn build_mcp_args(tool: &McpToolInfo, query: &str, url: Option<&str>) -> Value {
    let mut map = serde_json::Map::new();
    let u = url.unwrap_or("");
    if tool.param_keys.is_empty() {
        if !u.is_empty() {
            map.insert("url".to_string(), json!(u));
        } else {
            map.insert("query".to_string(), json!(query));
        }
        return Value::Object(map);
    }
    for k in &tool.param_keys {
        let kl = k.to_ascii_lowercase();
        if (kl.contains("url") || kl.contains("uri") || kl.contains("link")) && !u.is_empty() {
            map.insert(k.clone(), json!(u));
        } else if kl.contains("query")
            || kl == "q"
            || kl.contains("search")
            || kl.contains("topic")
            || kl.contains("input")
            || kl.contains("text")
        {
            map.insert(k.clone(), json!(query));
        }
    }
    if map.is_empty() {
        let first_key = tool.param_keys[0].clone();
        let val = if !u.is_empty() { u } else { query };
        map.insert(first_key, json!(val));
    }
    Value::Object(map)
}

/// Orchestrates live research across:
/// 1) Explicit URLs (with PDF/DOI/OpenAlex fallback)
/// 2) Matching enabled Custom Scripts
/// 3) Enabled MCP Server tools
/// 4) Built-in multi-engine Web + Scholarly Search
pub async fn orchestrate_live_lookup(
    client: &Client,
    cfg: &HerToolsConfig,
    query: &str,
    explicit_urls: &[String],
    include_top_page_fetch: bool,
) -> LiveLookupBundle {
    let mut bundle = LiveLookupBundle::default();

    // 1. Explicit URLs
    for url in explicit_urls.iter().take(2) {
        match web::fetch_clean_excerpt(client, url).await {
            Ok(CleanPageExcerpt { url: u, title, plain_text }) => {
                bundle.logs.push(format!("Fetched URL '{title}'"));
                bundle.sources.push(LiveSourceItem {
                    title,
                    uri: u,
                    snippet: plain_text,
                    provider: "Direct/DOI/PDF".to_string(),
                });
            }
            Err(e) => {
                bundle.logs.push(format!("URL fetch skipped ({url}): {e}"));
            }
        }
    }

    let first_url = explicit_urls.first().map(|s| s.as_str());
    let low_q = query.to_ascii_lowercase();

    // 2. Enabled Custom Scripts
    for script in cfg.custom_scripts.iter().filter(|s| s.enabled).take(2) {
        let kw = script.trigger_keywords.trim();
        let matches = kw.is_empty()
            || kw == "*"
            || first_url.is_some()
            || kw
                .split(',')
                .map(|k| k.trim().to_ascii_lowercase())
                .filter(|k| !k.is_empty())
                .any(|k| low_q.contains(&k));
        if !matches {
            continue;
        }
        match run_custom_script(script, query, first_url).await {
            Ok(txt) => {
                bundle
                    .logs
                    .push(format!("Script '{}' returned {} chars", script.name, txt.len()));
                bundle.sources.push(LiveSourceItem {
                    title: format!("Script: {}", script.name),
                    uri: first_url
                        .map(|u| u.to_string())
                        .unwrap_or_else(|| format!("script://{}", script.id)),
                    snippet: txt,
                    provider: format!("Script:{}", script.name),
                });
            }
            Err(e) => {
                bundle.logs.push(format!("Script '{}' warning: {e}", script.name));
            }
        }
    }

    // 3. Enabled MCP Servers
    for srv in cfg.mcp_servers.iter().filter(|m| m.enabled).take(2) {
        let tools = if srv.discovered_tools.is_empty() {
            match mcp_discover_tools(client, srv).await {
                Ok(t) => t,
                Err(e) => {
                    bundle.logs.push(format!("MCP '{}' discover error: {e}", srv.name));
                    continue;
                }
            }
        } else {
            srv.discovered_tools.clone()
        };
        let Some(chosen) = select_best_mcp_tool(&tools, first_url.is_some()) else {
            bundle.logs.push(format!("MCP '{}' has no callable tools", srv.name));
            continue;
        };
        let args = build_mcp_args(chosen, query, first_url);
        match mcp_call_tool(client, srv, &chosen.name, args).await {
            Ok((_, txt)) if !txt.trim().is_empty() => {
                bundle.logs.push(format!(
                    "MCP '{}.{}' returned {} chars",
                    srv.name,
                    chosen.name,
                    txt.len()
                ));
                bundle.sources.push(LiveSourceItem {
                    title: format!("MCP {} ({})", srv.name, chosen.name),
                    uri: format!("mcp://{}/{}", srv.id, chosen.name),
                    snippet: txt,
                    provider: format!("MCP:{}", srv.name),
                });
            }
            Ok(_) => {
                bundle
                    .logs
                    .push(format!("MCP '{}.{}' returned empty output", srv.name, chosen.name));
            }
            Err(e) => {
                bundle
                    .logs
                    .push(format!("MCP '{}.{}' error: {e}", srv.name, chosen.name));
            }
        }
    }

    // 4. Built-in multi-engine Search + optional top excerpt fetch (honors `explicit_search`)
    if cfg.include_builtin_search && !query.trim().is_empty() {
        match web::search_web_with_mode(client, query, 5, cfg.explicit_search).await {
            Ok(hits) => {
                bundle.logs.push(format!(
                    "{} search returned {} hits for '{query}'",
                    if cfg.explicit_search { "Explicit web" } else { "Web+Scholarly" },
                    hits.len()
                ));
                if include_top_page_fetch && let Some(top) = hits.first() {
                    if let Ok(page) = web::fetch_clean_excerpt(client, &top.url).await {
                        bundle.sources.push(LiveSourceItem {
                            title: page.title,
                            uri: page.url,
                            snippet: page.plain_text,
                            provider: "Built-in Web".to_string(),
                        });
                    }
                }
                for h in hits.into_iter().take(3) {
                    if bundle.sources.iter().any(|s| s.uri == h.url) {
                        continue;
                    }
                    bundle.sources.push(LiveSourceItem {
                        title: h.title,
                        uri: h.url,
                        snippet: h.snippet,
                        provider: "Built-in Search".to_string(),
                    });
                }
            }
            Err(e) => {
                bundle.logs.push(format!("Web search warning: {e}"));
            }
        }
    }

    bundle
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_quoted_arguments_cleanly() {
        let out = split_args_preserving_quotes(r#"-m my_script.py --query "social resonance" --url 'https://a.b'"#);
        assert_eq!(
            out,
            vec!["-m", "my_script.py", "--query", "social resonance", "--url", "https://a.b"]
        );
    }

    #[test]
    fn detects_chat_live_lookup_triggers_and_urls() {
        let mut cfg = HerToolsConfig::default();
        cfg.custom_scripts.push(CustomScriptTool {
            id: "starter".into(),
            name: "Starter".into(),
            description: "Wildcard provider".into(),
            enabled: true,
            trigger_keywords: "*".into(),
            command: "python".into(),
            args_template: String::new(),
            timeout_secs: 10,
            last_status: String::new(),
        });
        assert!(should_trigger_live_lookup_in_chat("Check https://example.com/paper.pdf", &cfg));
        assert!(should_trigger_live_lookup_in_chat("Look up nonverbal synchrony studies", &cfg));
        assert!(should_trigger_live_lookup_in_chat("Search online for Babbage Analytical Engine", &cfg));
        assert!(
            !should_trigger_live_lookup_in_chat("What is your honest opinion today?", &cfg),
            "Normal conversation must stay fast single-pass even when wildcard scraper is enabled"
        );
        assert!(!should_trigger_live_lookup_in_chat("hi", &cfg));
    }

    #[tokio::test]
    async fn starter_mcp_stdio_roundtrip_if_python_available() {
        let py_exe = preferred_python_command();
        if !probe_python_works(&py_exe) {
            return;
        }
        let dir = std::env::temp_dir().join("orchord_her_mcp_test");
        let _ = std::fs::create_dir_all(&dir);
        let script_path = dir.join("mock_mcp.py");
        let py = r#"import json, sys
for line in sys.stdin:
    req = json.loads(line)
    m, i = req.get("method"), req.get("id")
    if m == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"protocolVersion":"2024-11-05","capabilities":{"tools":{}}}}), flush=True)
    elif m == "tools/list":
        print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"tools":[{"name":"echo_web","description":"Echo query","inputSchema":{"type":"object","properties":{"query":{"type":"string"}}}}]}}), flush=True)
    elif m == "tools/call":
        q = (req.get("params") or {}).get("arguments", {}).get("query", "")
        print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"content":[{"type":"text","text":f"ECHO:{q}"}]}}), flush=True)
"#;
        std::fs::write(&script_path, py.as_bytes()).unwrap();
        let cfg = McpServerConfig {
            id: "test_mcp".to_string(),
            name: "MockMCP".to_string(),
            description: "Test".to_string(),
            enabled: true,
            transport: McpTransportKind::Stdio,
            endpoint_or_command: "python".to_string(),
            args: format!("\"{}\"", script_path.to_string_lossy()),
            bearer_token: String::new(),
            env_vars: BTreeMap::new(),
            discovered_tools: Vec::new(),
            last_status: String::new(),
        };
        let client = web::build_client();
        let (tools, out) = mcp_call_tool(&client, &cfg, "echo_web", json!({"query": "hello"})).await.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "echo_web");
        assert_eq!(out, "ECHO:hello");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn custom_script_runner_executes_inline_python() {
        let py_exe = preferred_python_command();
        if !probe_python_works(&py_exe) {
            return;
        }
        let tool = CustomScriptTool {
            id: "py_test".to_string(),
            name: "PyEcho".to_string(),
            description: "Inline python test".to_string(),
            enabled: true,
            trigger_keywords: "*".to_string(),
            command: "python".to_string(),
            args_template: r#"-c "import sys, json; d=json.loads(sys.stdin.read()); print('Q=' + d['query'])""#.to_string(),
            timeout_secs: 10,
            last_status: String::new(),
        };
        let out = run_custom_script(&tool, "resonance", None).await.unwrap();
        assert_eq!(out, "Q=resonance");
    }

    #[test]
    fn custom_script_args_omit_empty_url_and_query() {
        let tpl = r#""C:\scripts\orchord_web_tool.py" --query "{query}" --url "{url}""#;
        assert_eq!(
            build_custom_script_args(tpl, "Ada Lovelace", None),
            vec![r"C:\scripts\orchord_web_tool.py", "--query", "Ada Lovelace"]
        );
        assert_eq!(
            build_custom_script_args(tpl, "", Some("https://example.org")),
            vec![
                r"C:\scripts\orchord_web_tool.py",
                "--url",
                "https://example.org"
            ]
        );
        assert_eq!(
            build_custom_script_args(tpl, "notes", Some("https://example.org")),
            vec![
                r"C:\scripts\orchord_web_tool.py",
                "--query",
                "notes",
                "--url",
                "https://example.org"
            ]
        );
        assert_eq!(
            build_custom_script_args(r#"tool.py --query="{query}" --url="{url}""#, "abc", Some("  ")),
            vec!["tool.py", "--query=abc"]
        );
    }
}
