<p align="center">
  <img src="assets/icon_256.png" width="128" alt="Orchord Logo" />
</p>

<h1 align="center">Orchord</h1>

<p align="center">
  A lightweight native Rust local LLM studio built with <code>eframe</code> / <code>egui</code> (<code>0.38.0</code>), combining a fast desktop workflow with editorial typography, Hugging Face GGUF discovery, resumable downloads, AI story continuation, and local activity telemetry powered by <code>llama.cpp</code>.
</p>

---

## Themes & Typography

- **Orchord Midnight (Default):** Obsidian-midnight surfaces (`#0D1017`) paired with indigo-cyan accents (`#467BF6`).
- **Orchord White:** Clean gallery-white light workspace (`#FFFFFF`) with crisp cobalt-indigo accents (`#2563EB`).
- **Orchord Midnight Blue:** Multi-stop gradient midnight blue canvas (`#050C1F` → `#11265A` → `#142254`) with translucent glass cards.
- **LM Studio Classic:** Classic slate blue-grey workspace (`#161B25`) preserved as an optional theme under **Application Settings → Appearance**.
- **Typography Stack (SIL OFL 1.1):**
  - `--font-reading`: **Newsreader** (17.5pt / 1.6 line-height / ~65ch column width for assistant replies; **Newsreader Italic** at 70% opacity for reasoning `<think>` blocks)
  - `--font-ui`: **Instrument Sans**
  - `--font-code`: **Commit Mono** (code blocks, telemetry, token counts, and stats counters)
  - `--font-display`: **Fraunces** (`SOFT=80`, `opsz=72` baked static display font for greetings and page headings)

## Implemented Features

### Chat Workspace & Controls
- **Direct-Typing, Upward-Expanding Composer:** Start typing immediately on the Chat screen without clicking into the input box; multi-line prompts expand smoothly upward up to 34% of viewport height before scrolling.
- **Global Middle-Mouse Autoscroll:** Press and drag the middle mouse button up or down to scroll any panel smoothly.
- **Copy Chime Feedback:** Copying any message triggers a brief 60% → 100% opacity chime across that message's text.
- **Customizable Quick Rewrite Popover (`Rewrite from Prompt`):** Floating popover beside assistant messages uses only earlier conversation history up to the selected turn, with hover `×` chip removal, `+` custom prompt creation, and faint ghost hints.

### Model Discovery, Downloads & Inventory
- **Home & Search Views:** Queries Hugging Face GGUF repositories with architecture/quantization tags, `< 12B` compatibility filters, RAM/VRAM offload estimates, and debounced cached search.
- **Resumable Downloads:** Per-download **Pause**, **Play/Resume** (HTTP `Range` resume on `.gguf.part` partial files), and **Stop** actions, plus a bottom progress fill bar.
- **My Models & Historical Models Dropdown:** Scans local GGUF shards, inspects GGUF metadata, saves per-model presets, and tracks previously used models in a **Historical Models** dropdown.

### AI Conversation Summarization & Story Continuation
- **Summarize & Summarize & Continue:** Hierarchical `/tokenize`-aware map/reduce summarization for long conversations exceeding model context windows, preserving *Story Overview*, *Characters*, *Relationships*, *Established Facts*, *Narrative Continuity*, *Writing Style*, and `CURRENT SCENE — CONTINUATION POINT` inside non-destructive **Story Folders**.

### Backends & Passive Stats
- **Backends & Updates:** Orchestrates `llama-server.exe` (`CUDA`, `Vulkan`, `CPU`, or custom binary) with Flash Attention, KV cache quantization (`Q8_0`/`Q4_0`/`F16`), multimodal `--mmproj`, and SHA-256 verified backend updates with rollback.
- **Stats & Passive Memory (`NavTab::Stats`):** Lightweight local tracking for hours spent, frequent words, themes, favorite workflows, and models loaded.

---

## Scope & Requirements

- **Inference backend required:** Orchord is a native desktop frontend and orchestrator; live model loading, `/tokenize` queries, and text generation require a compatible `llama-server.exe` binary (`llama.cpp`), configurable in **Application Settings → Backends & Updates**.
- **Windows-first:** Embeds Windows `.ico` resources via `build.rs` and queries Windows hardware telemetry (`sysinfo` / `nvidia-smi`).

---

## Building on Windows

### Prerequisites
- Rust toolchain (`x86_64-pc-windows-gnu` or MSVC)
- For MinGW-w64 (`WinLibs`) environments: ensure `windres.exe` and `libpthread.a` are available.

### Build & Test

```powershell
cargo test --release
cargo build --release
```

With the WinLibs MinGW-w64 toolchain (linking `libpthread.a` explicitly):

```powershell
cargo rustc --release --bin orchord -- -C "link-arg=<path-to>\libpthread.a"
```

### CLI Options

```powershell
# Open directly on Chat, Home, Search, MyModels, Settings, or Stats
orchord.exe --page chat

# Override theme (midnight, white, midnight-blue, classic)
orchord.exe --page chat --theme midnight-blue

# Capture an automated UI screenshot
orchord.exe --page chat --theme midnight --screenshot 1440x900 preview.png
```
