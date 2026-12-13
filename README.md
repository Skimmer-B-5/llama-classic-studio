<p align="center">
  <img src="assets/icon_256.png" width="128" alt="Orchord Logo" />
</p>

<h1 align="center">Orchord</h1>

<p align="center">
  A lightweight native Rust local LLM studio built with <code>eframe</code> / <code>egui</code> (<code>0.38.0</code>), combining a fast desktop workflow with editorial typography, Hugging Face GGUF discovery, resumable downloads, full-text search, AI story continuation, and local hardware telemetry powered by <code>llama.cpp</code>.
</p>

---

## Themes & Typography

- **Orchord Dark (Default):** Warm charcoal workspace (`#1C1B19` canvas, `#161513` rail, `#242320` cards) with `#8A93F0` accents and neutral status chips.
- **Orchord Light:** Warm paper light workspace (`#F5F2EB` canvas, `#EDE9E0` sidebar, `#FAF8F3` cards) with `#4B55C8` accents.
- **Orchord Midnight Blue:** Multi-stop gradient midnight blue canvas (`#050C1F` → `#11265A` → `#142254`) with translucent cards.
- **Classic / Charcoal / Paper:** Optional additional themes available under **Application Settings → Appearance**.
- **Typography Stack:**
  - **Reading / Replies:** **Source Serif 4** (`Text` cut on light, `SmText` on dark, real italic family, `18px` / `1.65` line height / `~64ch` reading column)
  - **UI & User Messages:** **DM Sans**
  - **Code & Telemetry:** **IBM Plex Mono** (code blocks, KV-cache counters, token speeds, and stats)

## Implemented Features

### Chat Workspace & Controls
- **Direct-Typing, Upward-Expanding Composer:** Start typing immediately on the Chat screen; press `Enter` to send or save edits and `Shift+Enter` for a newline.
- **Double-Tap Message Editing & Copy Chime:** Double-tap any chat bubble to edit inline; copying any message triggers a brief 60% → 100% opacity chime.
- **Global Middle-Mouse Autoscroll:** Press and drag the middle mouse button up or down to scroll any panel smoothly.
- **Virtualized Chat & Sidebar Rendering:** Chats sidebar uses `ScrollArea::show_rows` for uniform rows, and the chat viewport caches measured message heights and lays out only visible turns.
- **Full-Text Search (`Ctrl+K`):** Incremental SQLite FTS5 index across all chats and story summaries with snippet previews and jump-to-message highlighting.
- **Structured Output:** Optional **JSON Schema** or **GBNF Grammar** constraints under **Parameters & Sampling**, validated before sending to `llama-server`.
- **Accurate Token & KV-Cache Telemetry:** Debounced `/tokenize` input token counts and live `/slots` / `/props` KV-cache usage with graceful estimate fallbacks.

### Model Discovery, Downloads & Inventory
- **Home & Search Views:** Queries Hugging Face GGUF repositories with architecture/quantization tags, `< 12B` compatibility filters, RAM/VRAM offload estimates, and debounced cached search.
- **Resumable Downloads:** Per-download **Pause**, **Play/Resume** (HTTP `Range` resume on `.gguf.part` partial files), and **Stop** actions, plus a bottom progress fill bar.
- **My Models & Historical Models Dropdown:** Scans local GGUF shards, inspects GGUF metadata, saves per-model presets, and tracks previously used models in a **Historical Models** dropdown.

### AI Conversation Summarization & Story Continuation
- **Summarize & Summarize & Continue:** Hierarchical `/tokenize`-aware map/reduce summarization for long conversations exceeding model context windows, preserving *Story Overview*, *Characters*, *Relationships*, *Established Facts*, *Narrative Continuity*, *Writing Style*, and `CURRENT SCENE — CONTINUATION POINT` inside non-destructive **Story Folders**.

### Reliability, Backends & Telemetry
- **Atomic Persistence:** Every JSON settings, chat, summary, preset, and stats write stages to a temp file, flushes with `sync_all`, preserves a `.bak` of the last good file, and falls back to `.bak` on parse failure with a non-blocking toast notice.
- **Backends on Demand:** Detects NVIDIA CUDA, Vulkan, or CPU on first run and downloads only `llama-server` with SHA-256 verification and automatic rollback if a backend isn't already installed.
- **Hardware Telemetry:** Queries GPU load and VRAM in-process via NVML (`nvml-wrapper`), falling back to `nvidia-smi` or Windows `typeperf` when needed.
- **Stats & Passive Memory (`NavTab::Stats`):** Lightweight local tracking for hours spent, frequent non-speaker words, recurring & similar phrase clusters, themes, favorite workflows, and models loaded.
- **Hover Guidance & Smooth Motion:** Directional increase/decrease tooltips across parameters, aligned composer & rewrite controls, always-available Regenerate from the latest user turn, single-slot Flash Attention memory tuning (`-np 1 -fit off`), and eased sidebar/drawer transitions.

---

## Building on Windows

### Prerequisites
- Rust toolchain (`x86_64-pc-windows-gnu` or MSVC)
- For MinGW-w64 (`WinLibs`) environments: ensure `windres.exe`, `gcc`, and `libpthread.a` are available.

### Build & Test

```powershell
cargo test --release
cargo clippy --all-targets
cargo build --release
```

### CLI Options

```powershell
# Open directly on Chat, Home, Search, MyModels, Settings, or Stats
orchord.exe --page chat

# Override theme (midnight, white, midnight-blue, classic, charcoal, paper) and UI scale
orchord.exe --page chat --theme midnight --scale 1.25

# Capture an automated UI screenshot
orchord.exe --page chat --theme midnight --screenshot 1440x900 preview.png

# Run synthetic benchmark profile (500 chats, 300 messages)
orchord.exe --bench-profile --bench-out bench.txt
```

## License

Licensed under the MIT License — see [LICENSE](LICENSE).
