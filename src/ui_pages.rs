use crate::gguf::{estimate_fit, format_bytes, pretty_arch_badge};
use crate::hf::{repo_freshness_at, sort_repos, RepoFreshness};
use crate::icons::{self, Icon};
use crate::markdown::render_message_body;
use crate::server::ServerStatus;
use crate::theme;
use crate::types::*;
use chrono::{DateTime, Datelike, NaiveDate, Utc};
use egui::{
    vec2, Align, Color32, CornerRadius, Frame, Layout, Margin, Pos2, Rect, RichText, ScrollArea,
    Sense, Stroke, TextEdit, Ui, UiBuilder,
};
use std::collections::BTreeMap;
use std::sync::OnceLock;

pub struct PagesState {
    pub search_query: String,
    pub search_sort: String,
    pub search_filter_mode: SearchFilterMode,
    pub search_arch_filter: String,
    pub search_quant_filter: String,
    pub search_loading: bool,
    pub search_error: Option<String>,
    pub repos: Vec<HfRepoSummary>,
    pub selected_repo: Option<String>,
    pub details_loading: bool,
    pub repo_readme: String,
    pub repo_files: Vec<HfModelFile>,
    pub files_compat_only: bool,
    pub readme_expanded: bool,
    pub learn_more_expanded: bool,
    pub last_search_input_at: Option<std::time::Instant>,
    pub search_debounce_dirty: bool,

    pub home_discovery: HomeDiscoveryData,
    pub home_loading: bool,
    pub home_error: Option<String>,

    pub my_models_filter: String,
    pub pending_delete_model: Option<LocalModelInfo>,
    pub inspected_model: Option<LocalModelInfo>,

    pub multi_prompt: String,
    pub multi_model_a_path: String,
    pub multi_model_b_path: String,
    pub multi_resp_a: String,
    pub multi_resp_b: String,
    pub multi_tps_a: Option<f32>,
    pub multi_tps_b: Option<f32>,
    pub multi_running: bool,
}

impl Default for PagesState {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SearchFilterMode {
    #[default]
    CompatibilityGuess,
    Fits4GbVram,
    VisionVl,
    ShowAll,
}

impl SearchFilterMode {
    pub fn as_key(self) -> &'static str {
        match self {
            Self::CompatibilityGuess => "compat",
            Self::Fits4GbVram => "fits4gb",
            Self::VisionVl => "vision",
            Self::ShowAll => "all",
        }
    }

    pub fn from_key(k: &str) -> Self {
        match k {
            "fits4gb" => Self::Fits4GbVram,
            "vision" => Self::VisionVl,
            "all" => Self::ShowAll,
            _ => Self::CompatibilityGuess,
        }
    }
}

impl PagesState {
    pub fn new() -> Self {
        Self {
            search_query: String::new(),
            search_sort: "downloads".to_string(),
            search_filter_mode: SearchFilterMode::default(),
            search_arch_filter: String::new(),
            search_quant_filter: String::new(),
            search_loading: false,
            search_error: None,
            repos: Vec::new(),
            selected_repo: None,
            details_loading: false,
            repo_readme: String::new(),
            repo_files: Vec::new(),
            files_compat_only: true,
            readme_expanded: true,
            learn_more_expanded: false,
            last_search_input_at: None,
            search_debounce_dirty: false,
            home_discovery: HomeDiscoveryData::default(),
            home_loading: false,
            home_error: None,
            my_models_filter: String::new(),
            pending_delete_model: None,
            inspected_model: None,
            multi_prompt: String::new(),
            multi_model_a_path: String::new(),
            multi_model_b_path: String::new(),
            multi_resp_a: String::new(),
            multi_resp_b: String::new(),
            multi_tps_a: None,
            multi_tps_b: None,
            multi_running: false,
        }
    }
}

pub enum PageAction {
    None,
    Navigate(NavTab),
    SearchQueryEdited,
    ClearSearch,
    ChangeSearchSort(String),
    SearchFiltersChanged,
    RefreshHomeDiscovery,
    RunSearch(String, String),
    SelectRepo(String),
    DownloadFile(String, HfModelFile),
    OpenUrl(String),
    LoadModel(LocalModelInfo),
    ChangeModelsDir,
    OpenModelsDirInExplorer,
    RescanModels,
    ImportFromLmStudio,
    SetModelDefaultPreset(String, String),
    DeleteLocalModel(LocalModelInfo),
    StartLocalServer,
    StopLocalServer,
    ClearServerLogs,
    RunMultiModelCompare,
    RemoveHistoricalModel(String),
}

// ---------------------------------------------------------------------------
// Shared visual helpers, formatting, and vector brand artwork
// ---------------------------------------------------------------------------

fn format_naive_date_with_ago(date: NaiveDate, today: NaiveDate) -> String {
    let days = (today - date).num_days();
    let ago = if days <= 0 {
        "today".to_string()
    } else if days == 1 {
        "1 day ago".to_string()
    } else {
        format!("{days} days ago")
    };
    format!("{} {}, {} ({ago})", date.format("%B"), date.day(), date.year())
}

pub fn format_hf_date(iso: &str) -> String {
    let trimmed = iso.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let today = Utc::now().date_naive();
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return format_naive_date_with_ago(dt.date_naive(), today);
    }
    if let Some(prefix) = trimmed.get(..10)
        && let Ok(nd) = NaiveDate::parse_from_str(prefix, "%Y-%m-%d")
    {
        return format_naive_date_with_ago(nd, today);
    }
    trimmed.chars().take(10).collect()
}

fn format_unix_date(secs: i64) -> String {
    if secs <= 0 {
        return String::new();
    }
    let Some(dt) = DateTime::from_timestamp(secs, 0) else {
        return String::new();
    };
    format_naive_date_with_ago(dt.date_naive(), Utc::now().date_naive())
}

fn arch_pill_style(arch: &str) -> (Color32, Color32, Color32) {
    theme::arch_badge_colors(arch)
}

fn fit_status_style(status: FitStatus) -> (Color32, Color32, Color32, &'static str) {
    let (bg, border, fg) = theme::fit_badge_colors(status);
    let label = match status {
        FitStatus::FullGpuOffload => "FULL GPU OFFLOAD",
        FitStatus::PartialGpuOffload => "PARTIAL GPU OFFLOAD POSSIBLE",
        FitStatus::CpuRamOnly => "CPU / RAM OFFLOAD",
        FitStatus::TooLarge => "EXCEEDS RAM",
    };
    (bg, border, fg, label)
}

fn paint_studio_icon(painter: &egui::Painter, rect: Rect) {
    let radius = CornerRadius::same((rect.width() * 0.22).round() as u8);
    let (base, glow, border, bar_fg) = if theme::is_claude_theme() {
        let p = theme::p();
        (p.accent_blue, p.accent_blue_hover, p.accent_purple_border, p.text_on_accent)
    } else {
        (
            Color32::from_rgb(0x47, 0x3D, 0xCE),
            Color32::from_rgb(0x63, 0x58, 0xF5),
            Color32::from_rgb(0x7E, 0x76, 0xFF),
            Color32::from_rgb(0xF3, 0xF6, 0xFF),
        )
    };
    painter.rect_filled(rect, radius, base);
    let top_glow = Rect::from_min_max(
        rect.min,
        Pos2::new(rect.max.x, rect.min.y + rect.height() * 0.56),
    );
    painter.rect_filled(top_glow, radius, glow);
    painter.rect_stroke(
        rect,
        radius,
        Stroke::new(1.0, border),
        egui::StrokeKind::Inside,
    );

    let bar_h = (rect.height() * 0.088).max(1.8);
    let w = rect.width();
    let h = rect.height();
    let bars: [(f32, f32, f32); 5] = [
        (0.22, 0.72, 0.22),
        (0.28, 0.80, 0.35),
        (0.18, 0.66, 0.48),
        (0.32, 0.82, 0.61),
        (0.22, 0.64, 0.74),
    ];
    for (x0, x1, yc) in bars {
        let r = Rect::from_min_max(
            Pos2::new(rect.left() + w * x0, rect.top() + h * yc - bar_h * 0.5),
            Pos2::new(rect.left() + w * x1, rect.top() + h * yc + bar_h * 0.5),
        );
        painter.rect_filled(r, CornerRadius::same(2), bar_fg);
    }
}

fn paint_heart_icon(painter: &egui::Painter, center: Pos2, size: f32, color: Color32) {
    let s = size * 0.5;
    let pts = [
        Pos2::new(center.x, center.y + s * 0.88),
        Pos2::new(center.x - s * 0.95, center.y - s * 0.08),
        Pos2::new(center.x - s * 0.90, center.y - s * 0.56),
        Pos2::new(center.x - s * 0.48, center.y - s * 0.82),
        Pos2::new(center.x, center.y - s * 0.36),
        Pos2::new(center.x + s * 0.48, center.y - s * 0.82),
        Pos2::new(center.x + s * 0.90, center.y - s * 0.56),
        Pos2::new(center.x + s * 0.95, center.y - s * 0.08),
    ];
    painter.add(egui::Shape::closed_line(pts.to_vec(), Stroke::new(1.25, color)));
}

fn paint_external_arrow(painter: &egui::Painter, rect: Rect, color: Color32) {
    let s = Stroke::new(1.3, color);
    let pad = 2.0;
    let bl = Pos2::new(rect.left() + pad, rect.bottom() - pad);
    let tr = Pos2::new(rect.right() - pad, rect.top() + pad);
    painter.line_segment([bl, tr], s);
    painter.line_segment([tr, Pos2::new(tr.x - rect.width() * 0.45, tr.y)], s);
    painter.line_segment([tr, Pos2::new(tr.x, tr.y + rect.height() * 0.45)], s);
}

fn dist_to_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let dx = bx - ax;
    let dy = by - ay;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-6 {
        return ((px - ax).powi(2) + (py - ay).powi(2)).sqrt();
    }
    let t = (((px - ax) * dx + (py - ay) * dy) / len_sq).clamp(0.0, 1.0);
    let cx = ax + t * dx;
    let cy = ay + t * dy;
    ((px - cx).powi(2) + (py - cy).powi(2)).sqrt()
}

fn point_in_glyph(ch: char, x: f32, y: f32) -> bool {
    if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
        return false;
    }
    let r = 0.115;
    let seg = |ax: f32, ay: f32, bx: f32, by: f32| dist_to_segment(x, y, ax, ay, bx, by) <= r;
    match ch {
        'L' => seg(0.14, 0.08, 0.14, 0.90) || seg(0.14, 0.89, 0.88, 0.89),
        'A' => {
            seg(0.10, 0.92, 0.44, 0.10)
                || seg(0.90, 0.92, 0.56, 0.10)
                || seg(0.42, 0.10, 0.58, 0.10)
                || seg(0.24, 0.64, 0.76, 0.64)
        }
        'M' => {
            seg(0.12, 0.92, 0.12, 0.10)
                || seg(0.88, 0.92, 0.88, 0.10)
                || seg(0.14, 0.12, 0.50, 0.62)
                || seg(0.86, 0.12, 0.50, 0.62)
        }
        'S' => {
            seg(0.16, 0.11, 0.86, 0.11)
                || seg(0.14, 0.14, 0.14, 0.48)
                || seg(0.16, 0.50, 0.84, 0.50)
                || seg(0.86, 0.52, 0.86, 0.88)
                || seg(0.14, 0.89, 0.84, 0.89)
        }
        'T' => seg(0.06, 0.11, 0.94, 0.11) || seg(0.50, 0.12, 0.50, 0.92),
        'U' => {
            seg(0.13, 0.08, 0.13, 0.82)
                || seg(0.87, 0.08, 0.87, 0.82)
                || seg(0.18, 0.89, 0.82, 0.89)
        }
        'D' => {
            seg(0.13, 0.10, 0.13, 0.90)
                || seg(0.15, 0.11, 0.70, 0.11)
                || seg(0.70, 0.12, 0.88, 0.30)
                || seg(0.88, 0.30, 0.88, 0.70)
                || seg(0.88, 0.70, 0.70, 0.89)
                || seg(0.15, 0.89, 0.70, 0.89)
        }
        'I' => {
            seg(0.20, 0.11, 0.80, 0.11)
                || seg(0.50, 0.12, 0.50, 0.88)
                || seg(0.20, 0.89, 0.80, 0.89)
        }
        'O' => {
            seg(0.16, 0.11, 0.84, 0.11)
                || seg(0.16, 0.89, 0.84, 0.89)
                || seg(0.13, 0.16, 0.13, 0.84)
                || seg(0.87, 0.16, 0.87, 0.84)
        }
        _ => false,
    }
}

fn glyph_wireframe_segments(ch: char) -> Vec<(f32, f32, f32, f32)> {
    let mut segs = Vec::new();
    // Diagonal lines y - x = c running top-left to bottom-right across the glyph silhouette.
    let mut c = -0.98_f32;
    while c <= 0.98 {
        let mut inside = false;
        let mut start = (0.0_f32, 0.0_f32);
        let mut last = (0.0_f32, 0.0_f32);
        let steps = 120;
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let x = t;
            let y = x + c;
            let hit = point_in_glyph(ch, x, y);
            if hit {
                if !inside {
                    inside = true;
                    start = (x, y);
                }
                last = (x, y);
            } else if inside {
                if (last.0 - start.0).abs() > 0.025 {
                    segs.push((start.0, start.1, last.0, last.1));
                }
                inside = false;
            }
        }
        if inside && (last.0 - start.0).abs() > 0.025 {
            segs.push((start.0, start.1, last.0, last.1));
        }
        c += 0.125;
    }
    segs
}

fn wireframe_wordmark_table() -> &'static Vec<(usize, char, Vec<(f32, f32, f32, f32)>)> {
    static CACHE: OnceLock<Vec<(usize, char, Vec<(f32, f32, f32, f32)>)>> = OnceLock::new();
    CACHE.get_or_init(|| {
        "LLAMA STUDIO"
            .chars()
            .enumerate()
            .filter(|(_, ch)| *ch != ' ')
            .map(|(idx, ch)| (idx, ch, glyph_wireframe_segments(ch)))
            .collect()
    })
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    Color32::from_rgb(
        (a.r() as f32 + (b.r() as f32 - a.r() as f32) * t) as u8,
        (a.g() as f32 + (b.g() as f32 - a.g() as f32) * t) as u8,
        (a.b() as f32 + (b.b() as f32 - a.b() as f32) * t) as u8,
    )
}

fn paint_wireframe_wordmark(ui: &mut Ui, max_w: f32) {
    let char_count = 11.0_f32;
    let scale = ((max_w - 32.0) / 348.0).clamp(0.70, 1.05);
    let char_w = 24.0 * scale;
    let char_h = 34.0 * scale;
    let gap = 6.5 * scale;
    let space_w = 15.0 * scale;
    let total_w = char_count * char_w + 9.0 * gap + space_w;

    let (rect, _) = ui.allocate_exact_size(vec2(total_w, char_h), Sense::hover());
    let painter = ui.painter();
    let (left_col, right_col) = if theme::is_claude_theme() {
        let p = theme::p();
        (p.accent_blue, p.accent_teal)
    } else {
        (
            Color32::from_rgb(0x4A, 0xDF, 0xAD),
            Color32::from_rgb(0x63, 0x8F, 0xFA),
        )
    };

    for (idx, _ch, segs) in wireframe_wordmark_table() {
        let i = *idx;
        let x_off = if i < 5 {
            i as f32 * (char_w + gap)
        } else {
            5.0 * (char_w + gap) - gap + space_w + (i - 6) as f32 * (char_w + gap)
        };
        let gx = rect.left() + x_off;
        let gy = rect.top();
        for &(x0, y0, x1, y1) in segs {
            let p0 = Pos2::new(gx + x0 * char_w, gy + y0 * char_h);
            let p1 = Pos2::new(gx + x1 * char_w, gy + y1 * char_h);
            let mid_t = ((p0.x + p1.x) * 0.5 - rect.left()) / total_w.max(1.0);
            let col = lerp_color(left_col, right_col, mid_t);
            painter.line_segment([p0, p1], Stroke::new(1.35 * scale, col));
        }
    }
}

fn render_search_input_group(
    ui: &mut Ui,
    state: &mut PagesState,
    total_w: f32,
    height: f32,
    hint: &str,
) -> PageAction {
    let mut action = PageAction::None;
    let clear_w = 92.0;
    let go_w = 42.0;
    let inner_h = (height - 6.0).max(24.0);
    let input_w = (total_w - clear_w - go_w - 28.0).max(90.0);

    Frame::new()
        .fill(theme::p().bg_input)
        .stroke(Stroke::new(1.0, theme::p().border))
        .corner_radius(5.0)
        .inner_margin(Margin::symmetric(6, 3))
        .show(ui, |ui| {
            ui.set_max_width(total_w);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
                let resp = ui.add_sized(
                    [input_w, inner_h],
                    TextEdit::singleline(&mut state.search_query)
                        .frame(Frame::NONE)
                        .hint_text(RichText::new(hint).color(theme::p().text_muted)),
                );
                if resp.changed() {
                    state.last_search_input_at = Some(std::time::Instant::now());
                    state.search_debounce_dirty = true;
                    action = PageAction::SearchQueryEdited;
                }
                if resp.has_focus() && enter {
                    state.search_debounce_dirty = false;
                    action = PageAction::RunSearch(
                        state.search_query.clone(),
                        state.search_sort.clone(),
                    );
                }
                if theme::outline_button_sized(ui, "Clear Results", [clear_w, inner_h]).clicked() {
                    state.search_query.clear();
                    state.repos.clear();
                    state.selected_repo = None;
                    state.repo_readme.clear();
                    state.repo_files.clear();
                    state.search_arch_filter.clear();
                    state.search_quant_filter.clear();
                    state.search_error = None;
                    state.search_debounce_dirty = false;
                    action = PageAction::ClearSearch;
                }
                if theme::primary_blue_button_sized(ui, "Go", [go_w, inner_h]).clicked() {
                    state.search_debounce_dirty = false;
                    action = PageAction::RunSearch(
                        state.search_query.clone(),
                        state.search_sort.clone(),
                    );
                }
            });
        });

    action
}

fn split_readme_frontmatter(raw: &str) -> (Vec<(String, String)>, &str) {
    let trimmed_start = raw.trim_start_matches('\u{feff}');
    let after_open = if let Some(rest) = trimmed_start.strip_prefix("---\r\n") {
        rest
    } else if let Some(rest) = trimmed_start.strip_prefix("---\n") {
        rest
    } else {
        return (Vec::new(), raw);
    };

    let mut offset = 0usize;
    let mut end_pos = None;
    let mut header_end = 0usize;
    for line in after_open.split_inclusive('\n') {
        let stripped = line.trim_end_matches(&['\r', '\n'][..]).trim();
        if stripped == "---" {
            end_pos = Some(offset);
            header_end = offset + line.len();
            break;
        }
        offset += line.len();
    }

    let Some(fm_end) = end_pos else {
        return (Vec::new(), raw);
    };

    let fm_text = &after_open[..fm_end];
    let body = after_open[header_end..].trim_start_matches(&['\r', '\n'][..]);
    let mut pairs: Vec<(String, String)> = Vec::new();
    let mut current_list_key: Option<usize> = None;

    for line in fm_text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some(item) = t.strip_prefix("- ") {
            if let Some(idx) = current_list_key {
                let item = item.trim().trim_matches(&['"', '\''][..]);
                if !item.is_empty() {
                    if pairs[idx].1.is_empty() {
                        pairs[idx].1.push_str(item);
                    } else {
                        pairs[idx].1.push_str(", ");
                        pairs[idx].1.push_str(item);
                    }
                }
            }
        } else if let Some((k, v)) = t.split_once(':') {
            let key = k.trim().to_string();
            let val = v.trim().trim_matches(&['"', '\''][..]).to_string();
            if val.is_empty() {
                pairs.push((key, String::new()));
                current_list_key = Some(pairs.len() - 1);
            } else {
                pairs.push((key, val));
                current_list_key = None;
            }
        }
    }

    pairs.retain(|(_, v)| !v.is_empty());
    (pairs, body)
}

fn strip_html_comments(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find("<!--") {
        out.push_str(&rest[..start]);
        if let Some(end) = rest[start + 4..].find("-->") {
            rest = &rest[start + 4 + end + 3..];
        } else {
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out
}

fn render_readme_markdown(ui: &mut Ui, raw_readme: &str, repo_id: &str) {
    let trimmed = raw_readme.trim();
    if trimmed.is_empty() {
        ui.label(
            RichText::new("README.md is empty.")
                .size(12.0)
                .color(theme::p().text_muted),
        );
        return;
    }
    if trimmed == "README.md not available." {
        ui.label(
            RichText::new("README.md not available for this repository.")
                .size(12.0)
                .color(theme::p().text_muted),
        );
        return;
    }

    let (frontmatter, body) = split_readme_frontmatter(raw_readme);
    if !frontmatter.is_empty() {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(6.0, 5.0);
            for (k, v) in frontmatter.iter().take(8) {
                let short_v: String = if v.chars().count() > 48 {
                    let s: String = v.chars().take(46).collect();
                    format!("{s}...")
                } else {
                    v.clone()
                };
                theme::kv_pill_badge(
                    ui,
                    k,
                    &short_v,
                    theme::p().bg_history,
                    theme::p().border_subtle,
                    theme::p().text_muted,
                    theme::p().text_secondary,
                );
            }
        });
        ui.add_space(6.0);
        ui.separator();
        ui.add_space(4.0);
    }

    let clean_body = strip_html_comments(body);
    let body_trimmed = clean_body.trim();
    if !body_trimmed.is_empty() {
        render_message_body(
            ui,
            body_trimmed,
            OutputRenderMode::Markdown,
            false,
            &format!("hf_readme_{repo_id}"),
        );
    }
}

// ---------------------------------------------------------------------------
// Search Global Top Toolbar (rendered by app.rs for NavTab::Search)
// ---------------------------------------------------------------------------

pub fn render_search_toolbar(
    ui: &mut Ui,
    state: &mut PagesState,
    telemetry: &SystemTelemetry,
) -> PageAction {
    let mut action = PageAction::None;
    let total_w = ui.available_width();
    let compact = total_w < 1080.0;

    ui.horizontal_centered(|ui| {
        ui.spacing_mut().item_spacing.x = if compact { 6.0 } else { 10.0 };

        // Left app brand: [icon] Orchord / Llama Classic / Ollama
        if theme::is_orchord_theme() {
            ui.add(icons::orchord_logo(26.0));
            ui.label(
                RichText::new("Orchord")
                    .font(theme::display_font(16.5))
                    .color(theme::p().heading_fg),
            );
        } else if theme::is_claude_theme() {
            ui.add(icons::claude_fluffy_logo(24.0));
            ui.label(
                RichText::new("Ollama")
                    .font(theme::display_font(16.0))
                    .color(theme::p().heading_fg),
            );
        } else {
            let (icon_rect, _) = ui.allocate_exact_size(vec2(26.0, 26.0), Sense::hover());
            paint_studio_icon(ui.painter(), icon_rect);
            ui.label(
                RichText::new("Llama Classic")
                    .size(14.5)
                    .strong()
                    .color(theme::p().text_primary),
            );
        }

        let ram_text = if compact {
            format!("Est. RAM: {:.2} GB", telemetry.ram_total_gb)
        } else {
            format!("Estimated RAM capacity: {:.2} GB", telemetry.ram_total_gb)
        };
        let vram_gb = telemetry.vram_total_mb / 1024.0;
        let vram_text = if compact {
            format!("Est. VRAM: {:.2} GB", vram_gb)
        } else {
            format!("Estimated VRAM capacity: {:.2} GB", vram_gb)
        };

        let right_fixed_w = if compact { 420.0 } else { 632.0 };
        let search_w = (total_w - 150.0 - right_fixed_w).clamp(180.0, 580.0);

        let search_act = render_search_input_group(
            ui,
            state,
            search_w,
            32.0,
            "Search Hugging Face GGUF models...",
        );
        if !matches!(search_act, PageAction::None) {
            action = search_act;
        }

        // Capacity pills with subtle info hover
        for (text, tip) in [
            (
                ram_text,
                "Detected total system physical RAM capacity used for CPU/RAM fit guesses.",
            ),
            (
                vram_text,
                "Detected dedicated GPU VRAM capacity used for GPU offload fit guesses.",
            ),
        ] {
            Frame::new()
                .fill(theme::p().bg_history)
                .stroke(Stroke::new(1.0, theme::p().border))
                .corner_radius(5.0)
                .inner_margin(Margin::symmetric(if compact { 7 } else { 10 }, 5))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        ui.label(
                            RichText::new(text)
                                .font(theme::stats_font(11.5))
                                .color(theme::p().text_secondary),
                        );
                        ui.add(icons::svg_image(Icon::Info, 12.0, theme::p().text_muted))
                            .on_hover_text(tip);
                    });
                });
        }

        // Far right: Community link/button opening HF discussions safely
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let comm_resp = icons::icon_text_button(
                ui,
                Icon::ChatAlt,
                "Community",
                14.0,
                12.0,
                [if compact { 92.0 } else { 104.0 }, 30.0],
                theme::p().bg_panel,
                Stroke::new(1.0, theme::p().border),
                theme::p().text_primary,
                theme::p().accent_blue_pill_fg,
                5,
            )
            .on_hover_text("Open Hugging Face GGUF discussions");
            if comm_resp.clicked() {
                let url = if let Some(repo) = &state.selected_repo {
                    format!("https://huggingface.co/{repo}/discussions")
                } else {
                    "https://huggingface.co/models?library=gguf".to_string()
                };
                action = PageAction::OpenUrl(url);
            }
        });
    });

    action
}

// ---------------------------------------------------------------------------
// Home Page
// ---------------------------------------------------------------------------

pub fn render_home(
    ui: &mut Ui,
    state: &mut PagesState,
    telemetry: &SystemTelemetry,
) -> PageAction {
    let mut action = PageAction::None;

    ScrollArea::vertical()
        .id_salt("home_page_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            let full_w = ui.available_width();
            let compact = full_w < 1060.0;
            let h_pad = if compact { 14.0 } else { 24.0 };

            // Upper hero region (transparent-tinted under Midnight Blue gradient so the sweep shines through)
            let hero_fill = if theme::active_theme() == AppTheme::OrchordMidnightBlue {
                Color32::from_rgba_unmultiplied(0x0B, 0x1A, 0x42, 165)
            } else {
                theme::p().bg_hero
            };
            Frame::new()
                .fill(hero_fill)
                .inner_margin(Margin::symmetric(h_pad as i8, if compact { 8 } else { 12 }))
                .show(ui, |ui| {
                    ui.set_width((full_w - h_pad * 2.0).max(300.0));

                    // Top hero header bar
                    ui.horizontal(|ui| {
                        let gpu_label = if telemetry.gpu_name.is_empty() {
                            "Local Hardware".to_string()
                        } else {
                            telemetry.gpu_name.clone()
                        };
                        let badge_label = if theme::is_classic_theme() {
                            "Llama Classic Studio v0.2.28"
                        } else {
                            "Orchord v1.0.0"
                        };
                        if theme::tinted_outline_button_sized(
                            ui,
                            badge_label,
                            theme::p().accent_blue_pill_bg,
                            theme::p().accent_blue_border,
                            theme::p().text_primary,
                            [if theme::is_classic_theme() { 165.0 } else { 132.0 }, 24.0],
                        )
                        .on_hover_text(format!(
                            "{gpu_label} • {:.0} MB VRAM / {:.2} GB RAM",
                            telemetry.vram_total_mb, telemetry.ram_total_gb
                        ))
                        .clicked()
                        {
                            action = PageAction::Navigate(NavTab::MyModels);
                        }

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let links = [
                                ("Hugging Face GGUF", "https://huggingface.co/models?library=gguf"),
                                ("llama.cpp", "https://github.com/ggml-org/llama.cpp"),
                                ("GGUF Spec", "https://huggingface.co/docs/hub/gguf"),
                            ];
                            for (idx, (lbl, url)) in links.iter().rev().enumerate() {
                                if idx > 0 {
                                    ui.label(RichText::new("|").size(11.0).color(theme::p().text_muted));
                                }
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(*lbl)
                                                .size(11.5)
                                                .color(theme::p().accent_blue_pill_fg),
                                        )
                                        .fill(Color32::TRANSPARENT)
                                        .stroke(Stroke::NONE),
                                    )
                                    .clicked()
                                {
                                    action = PageAction::OpenUrl((*url).to_string());
                                }
                            }
                        });
                    });

                    ui.add_space(if compact { 10.0 } else { 18.0 });
                    ui.vertical_centered(|ui| {
                        if theme::is_orchord_theme() {
                            let icon_sz = if compact { 58.0 } else { 70.0 };
                            ui.add(icons::orchord_logo(icon_sz));
                            ui.add_space(if compact { 6.0 } else { 8.0 });
                            ui.label(
                                RichText::new("Orchord")
                                    .font(theme::display_font(if compact { 30.0 } else { 36.0 }))
                                    .color(theme::p().heading_fg),
                            );
                        } else if theme::is_claude_theme() {
                            let icon_sz = if compact { 44.0 } else { 54.0 };
                            ui.add(icons::claude_fluffy_logo(icon_sz));
                            ui.add_space(if compact { 6.0 } else { 8.0 });
                            ui.label(
                                RichText::new("Ollama")
                                    .font(theme::display_font(if compact { 28.0 } else { 32.0 }))
                                    .color(theme::p().heading_fg),
                            );
                        } else {
                            let icon_sz = if compact { 42.0 } else { 48.0 };
                            let (icon_rect, _) =
                                ui.allocate_exact_size(vec2(icon_sz, icon_sz), Sense::hover());
                            paint_studio_icon(ui.painter(), icon_rect);
                            ui.add_space(if compact { 6.0 } else { 10.0 });
                            paint_wireframe_wordmark(ui, ui.available_width());
                        }
                        ui.add_space(if compact { 12.0 } else { 18.0 });

                        let search_w = (ui.available_width() * 0.62).clamp(320.0, 620.0);
                        let search_act = render_search_input_group(
                            ui,
                            state,
                            search_w,
                            36.0,
                            "Search Hugging Face GGUF models (gemma, deepseek, qwen, llama...)",
                        );
                        if !matches!(search_act, PageAction::None) {
                            action = search_act;
                        }
                    });

                    ui.add_space(if compact { 8.0 } else { 12.0 });
                    // Centered architecture pills row
                    let pills: [(&str, &str); 7] = [
                        ("Llama", "llama gguf"),
                        ("Mistral", "mistral gguf"),
                        ("Phi", "phi gguf"),
                        ("Qwen", "qwen gguf"),
                        ("Gemma", "gemma gguf"),
                        ("DeepSeek", "deepseek r1 gguf"),
                        ("Vision", "vl gguf"),
                    ];
                    let row_est_w = if compact { 580.0 } else { 660.0 };
                    let left_pad = ((ui.available_width() - row_est_w) * 0.5).max(0.0);
                    ui.horizontal_wrapped(|ui| {
                        if left_pad > 0.0 {
                            ui.add_space(left_pad);
                        }
                        ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                        ui.label(
                            RichText::new("Supports any")
                                .size(12.0)
                                .color(theme::p().text_secondary),
                        );
                        for (label, query) in pills {
                            let (bg, border, fg) = arch_pill_style(label);
                            if theme::tinted_outline_button(ui, label, bg, border, fg).clicked() {
                                state.search_query = query.to_string();
                                action = PageAction::RunSearch(
                                    query.to_string(),
                                    state.search_sort.clone(),
                                );
                            }
                        }
                        ui.label(
                            RichText::new("gguf model file on Hugging Face")
                                .size(12.0)
                                .color(theme::p().text_secondary),
                        );
                    });
                    ui.add_space(if compact { 4.0 } else { 10.0 });
                });

            // Subtle hairline divider between hero and 3-column lower section
            let sep_rect = ui.allocate_exact_size(vec2(full_w, 1.0), Sense::hover()).0;
            ui.painter().rect_filled(sep_rect, CornerRadius::ZERO, theme::p().border);

            // Lower workspace: left Welcome card + right Live HF Discovery (< 12B Total Params)
            Frame::new()
                .fill(theme::p().bg_main)
                .inner_margin(Margin::symmetric(h_pad as i8, if compact { 12 } else { 18 }))
                .show(ui, |ui| {
                    let body_w = (full_w - h_pad * 2.0).max(280.0);
                    let welcome_w = if body_w >= 920.0 {
                        310.0
                    } else {
                        body_w
                    };
                    if body_w >= 920.0 {
                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = 16.0;
                            ui.vertical(|ui| {
                                ui.set_width(welcome_w);
                                ui.set_max_width(welcome_w);
                                let act = render_home_welcome_card(ui, welcome_w, compact);
                                if !matches!(act, PageAction::None) {
                                    action = act;
                                }
                            });
                            let disc_w = (body_w - welcome_w - 16.0).max(320.0);
                            ui.vertical(|ui| {
                                ui.set_width(disc_w);
                                ui.set_max_width(disc_w);
                                let act = render_home_discovery_panel(ui, state, telemetry, disc_w);
                                if !matches!(act, PageAction::None) {
                                    action = act;
                                }
                            });
                        });
                    } else {
                        let act = render_home_welcome_card(ui, body_w, compact);
                        if !matches!(act, PageAction::None) {
                            action = act;
                        }
                        ui.add_space(12.0);
                        let act = render_home_discovery_panel(ui, state, telemetry, body_w);
                        if !matches!(act, PageAction::None) {
                            action = act;
                        }
                    }
                });
        });

    action
}

fn render_home_welcome_card(ui: &mut Ui, card_w: f32, compact: bool) -> PageAction {
    let mut action = PageAction::None;
    Frame::new()
        .fill(theme::p().bg_history)
        .stroke(Stroke::new(1.0, theme::p().border))
        .corner_radius(6.0)
        .inner_margin(if compact { 12.0 } else { 16.0 })
        .show(ui, |ui| {
            let col0_w = (card_w - if compact { 24.0 } else { 32.0 }).max(200.0);
            ui.set_width(col0_w);
            ui.set_max_width(col0_w);
            ui.horizontal(|ui| {
                ui.set_width(col0_w);
                ui.add(icons::svg_image(
                    Icon::Bolt,
                    15.0,
                    theme::p().accent_blue_pill_fg,
                ));
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(if theme::is_classic_theme() {
                                                "Welcome to Llama Classic!"
                                            } else {
                                                "Welcome to Orchord!"
                                            })
                                            .font(theme::display_font(if col0_w < 300.0 {
                                                15.0
                                            } else {
                                                17.0
                                            }))
                                            .color(theme::p().heading_fg),
                                        )
                                        .truncate(),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(
                                            RichText::new(if theme::is_classic_theme() {
                                                "v0.2.28"
                                            } else {
                                                "v1.0.0"
                                            })
                                            .font(theme::stats_font(11.5))
                                            .color(theme::p().text_muted),
                                        );
                                    });
                                });
                                ui.add_space(6.0);
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(
                                            "Run local LLMs offline with Flash Attention, KV cache quantization, VL vision, and DeepSeek reasoning.",
                                        )
                                        .size(12.0)
                                        .color(theme::p().text_secondary),
                                    )
                                    .wrap(),
                                );
                                ui.add_space(12.0);

                                let shortcuts = [
                                    (
                                        NavTab::Search,
                                        Icon::Search,
                                        "Search",
                                        "Search and download compatible model files",
                                        theme::p().accent_blue_pill_bg,
                                        theme::p().accent_blue_border,
                                        theme::p().accent_blue_pill_fg,
                                    ),
                                    (
                                        NavTab::Chat,
                                        Icon::Chat,
                                        "AI Chat",
                                        "Chat with local LLMs fully offline",
                                        theme::p().accent_amber_bg,
                                        theme::p().accent_amber,
                                        theme::p().accent_amber,
                                    ),
                                    (
                                        NavTab::MultiModel,
                                        Icon::MultiModel,
                                        "Multi Model",
                                        "Compare two local LLMs side-by-side",
                                        theme::p().accent_purple_bg,
                                        theme::p().accent_purple_border,
                                        theme::p().accent_purple_fg,
                                    ),
                                    (
                                        NavTab::LocalServer,
                                        Icon::LocalServer,
                                        "Local Server",
                                        "Run an OpenAI-like HTTP server on localhost",
                                        theme::p().accent_teal_bg,
                                        theme::p().accent_teal,
                                        theme::p().accent_teal_fg,
                                    ),
                                    (
                                        NavTab::MyModels,
                                        Icon::MyModels,
                                        "My Models",
                                        "Manage your downloaded models",
                                        theme::p().accent_green_bg,
                                        theme::p().accent_green,
                                        theme::p().accent_green,
                                    ),
                                ];

                                for (nav, icon, name, desc, bg, border, fg) in shortcuts {
                                    ui.horizontal(|ui| {
                                        ui.set_width(col0_w);
                                        if icons::icon_text_button(
                                            ui,
                                            icon,
                                            name,
                                            13.5,
                                            12.0,
                                            [114.0, 28.0],
                                            bg,
                                            Stroke::new(1.0, border),
                                            theme::p().text_primary,
                                            fg,
                                            4,
                                        )
                                        .clicked()
                                        {
                                            action = PageAction::Navigate(nav);
                                        }
                                        ui.vertical(|ui| {
                                            ui.set_max_width((col0_w - 122.0).max(100.0));
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(desc)
                                                        .size(11.5)
                                                        .color(theme::p().text_muted),
                                                )
                                                .wrap(),
                                            );
                                        });
                                    });
                                    ui.add_space(6.0);
                                }

            ui.add_space(6.0);
            if theme::green_outline_button(
                ui,
                "Import LM Studio 0.2.28 Chats & Presets",
            )
            .clicked()
            {
                action = PageAction::ImportFromLmStudio;
            }
        });
    action
}

fn render_home_discovery_panel(
    ui: &mut Ui,
    state: &mut PagesState,
    telemetry: &SystemTelemetry,
    disc_w: f32,
) -> PageAction {
    let mut action = PageAction::None;
    Frame::new()
        .fill(theme::p().bg_panel)
        .stroke(Stroke::new(1.0, theme::p().border))
        .corner_radius(6.0)
        .inner_margin(12.0)
        .show(ui, |ui| {
            ui.set_width((disc_w - 24.0).max(220.0));
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Discover GGUF Models (< 12B Total Parameters)")
                        .font(theme::display_font(15.0))
                        .color(theme::p().heading_fg),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if theme::outline_button_sized(ui, "Refresh", [68.0, 24.0]).clicked() {
                        action = PageAction::RefreshHomeDiscovery;
                    }
                    if state.home_loading {
                        ui.add(egui::Spinner::new().size(13.0));
                    } else if !state.home_discovery.fetched_at.is_empty() {
                        let ts_lbl = if state.home_error.is_some() {
                            format!(
                                "Cached (offline) • {}",
                                format_hf_date(&state.home_discovery.fetched_at)
                            )
                        } else {
                            format!(
                                "Live Hub • {}",
                                format_hf_date(&state.home_discovery.fetched_at)
                            )
                        };
                        ui.label(
                            RichText::new(ts_lbl)
                                .size(11.0)
                                .color(theme::p().text_muted),
                        );
                    }
                });
            });
            if let Some(err) = &state.home_error {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!(
                        "Hub refresh unavailable (showing cached data if present): {err}"
                    ))
                    .size(11.5)
                    .color(theme::p().accent_amber),
                );
            }
        });

    ui.add_space(10.0);

    let sections: [(&str, &[HfRepoSummary]); 4] = [
        ("Trending Models Under 12B", &state.home_discovery.trending_under_12b),
        ("Popular Models Under 12B", &state.home_discovery.popular_under_12b),
        ("Recently Added Models", &state.home_discovery.recently_added),
        ("Recently Updated Models", &state.home_discovery.recently_updated),
    ];

    let now_utc = Utc::now();
    let cols_per_row = if disc_w >= 620.0 { 2 } else { 1 };
    let mut select_repo_id: Option<String> = None;

    for (sec_title, list) in sections {
        ui.label(
            RichText::new(sec_title)
                .size(13.5)
                .strong()
                .color(theme::p().heading_fg),
        );
        ui.add_space(5.0);
        if list.is_empty() {
            Frame::new()
                .fill(theme::p().bg_history)
                .stroke(Stroke::new(1.0, theme::p().border_subtle))
                .corner_radius(5.0)
                .inner_margin(10.0)
                .show(ui, |ui| {
                    let msg = if state.home_loading {
                        "Fetching live Hugging Face metadata..."
                    } else {
                        "No verified GGUF models under 12B loaded yet. Click Refresh when online."
                    };
                    ui.label(RichText::new(msg).size(12.0).color(theme::p().text_muted));
                });
            ui.add_space(10.0);
            continue;
        }

        let card_gap = 10.0;
        let card_w = if cols_per_row == 2 {
            ((disc_w - card_gap) * 0.5).max(200.0)
        } else {
            disc_w
        };
        for row_chunk in list.chunks(cols_per_row) {
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = card_gap;
                for repo in row_chunk {
                    ui.vertical(|ui| {
                        ui.set_width(card_w);
                        ui.set_max_width(card_w);
                        Frame::new()
                            .fill(theme::p().bg_panel)
                            .stroke(Stroke::new(1.0, theme::p().border))
                            .corner_radius(6.0)
                            .inner_margin(12.0)
                            .show(ui, |ui| {
                                let inner = (card_w - 24.0).max(160.0);
                                ui.set_width(inner);
                                ui.set_max_width(inner);

                                ui.vertical(|ui| {
                                    ui.set_width(inner);
                                    ui.set_max_width(inner);

                                    ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing = vec2(5.0, 4.0);
                                        ui.label(
                                            RichText::new(&repo.author)
                                                .size(11.5)
                                                .color(theme::p().text_secondary),
                                        );
                                        if let Some(p_b) = repo.param_count_b {
                                            let lbl = if repo.param_is_estimated {
                                                format!("{p_b:.1}B est.")
                                            } else {
                                                format!("{p_b:.1}B")
                                            };
                                            theme::pill_badge_bordered(
                                                ui,
                                                &lbl,
                                                theme::p().bg_input,
                                                theme::p().border,
                                                theme::p().text_primary,
                                            );
                                        }
                                        if let Some(act_b) = repo.active_params_b {
                                            theme::pill_badge_bordered(
                                                ui,
                                                &format!("{act_b:.1}B active"),
                                                theme::p().bg_input,
                                                theme::p().border,
                                                theme::p().text_secondary,
                                            );
                                        }
                                        let (abg, aborder, afg) = arch_pill_style(&repo.arch_hint);
                                        theme::pill_badge_bordered(ui, &repo.arch_hint, abg, aborder, afg);
                                        match repo_freshness_at(
                                            &repo.created_at,
                                            &repo.last_modified,
                                            now_utc,
                                        ) {
                                            Some(RepoFreshness::New) => {
                                                theme::pill_badge_bordered(
                                                    ui,
                                                    "NEW",
                                                    theme::p().accent_green_bg,
                                                    theme::p().accent_green,
                                                    theme::p().accent_green,
                                                );
                                            }
                                            Some(RepoFreshness::UpdatedRecently) => {
                                                theme::pill_badge_bordered(
                                                    ui,
                                                    "Updated Recently",
                                                    theme::p().accent_blue_pill_bg,
                                                    theme::p().accent_blue_border,
                                                    theme::p().accent_blue_pill_fg,
                                                );
                                            }
                                            None => {}
                                        }
                                    });

                                    ui.add_space(6.0);
                                    let title_resp = ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new(&repo.name)
                                                    .size(14.0)
                                                    .color(theme::p().accent_blue_pill_fg),
                                            )
                                            .fill(Color32::TRANSPARENT)
                                            .stroke(Stroke::NONE)
                                            .frame(false)
                                            .wrap(),
                                        )
                                        .on_hover_cursor(egui::CursorIcon::PointingHand);
                                    if title_resp.clicked() {
                                        select_repo_id = Some(repo.id.clone());
                                    }

                                    ui.add_space(4.0);
                                    let created_lbl = if repo.created_at.is_empty() {
                                        "N/A".to_string()
                                    } else {
                                        format_hf_date(&repo.created_at)
                                    };
                                    let upd_lbl = if repo.last_modified.is_empty() {
                                        "N/A".to_string()
                                    } else {
                                        format_hf_date(&repo.last_modified)
                                    };
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(format!(
                                                "{} downloads  •  {} likes\nCreated: {}  •  Updated: {}",
                                                format_compact_count(repo.downloads),
                                                format_compact_count(repo.likes),
                                                created_lbl,
                                                upd_lbl
                                            ))
                                            .size(11.0)
                                            .color(theme::p().text_muted),
                                        )
                                        .wrap(),
                                    );

                                    ui.add_space(5.0);
                                    ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
                                        let gguf_lbl = if repo.gguf_file_count > 0 {
                                            format!("{} GGUF", repo.gguf_file_count)
                                        } else {
                                            "GGUF".to_string()
                                        };
                                        theme::pill_badge_bordered(
                                            ui,
                                            &gguf_lbl,
                                            theme::p().accent_purple_bg,
                                            theme::p().accent_purple_border,
                                            theme::p().accent_purple_fg,
                                        );
                                        for q in repo.quant_summary.iter().take(2) {
                                            theme::pill_badge(
                                                ui,
                                                q,
                                                theme::p().bg_input,
                                                theme::p().text_secondary,
                                            );
                                        }
                                        if let Some(est_b) = repo.estimated_min_bytes {
                                            let fit = estimate_fit(
                                                est_b,
                                                telemetry.vram_total_mb,
                                                telemetry.ram_total_gb,
                                            );
                                            let (fbg, fborder, ffg, flbl) = fit_status_style(fit);
                                            theme::pill_badge_bordered(ui, flbl, fbg, fborder, ffg);
                                        }
                                    });

                                    ui.add_space(8.0);
                                    ui.horizontal(|ui| {
                                        ui.set_width(inner);
                                        if theme::outline_button_sized(
                                            ui,
                                            "Model Card",
                                            [92.0, 26.0],
                                        )
                                        .clicked()
                                        {
                                            action = PageAction::OpenUrl(format!(
                                                "https://huggingface.co/{}",
                                                repo.id
                                            ));
                                        }
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            if icons::icon_text_button(
                                                ui,
                                                Icon::Download,
                                                "Download",
                                                13.0,
                                                12.0,
                                                [104.0, 26.0],
                                                theme::p().accent_blue,
                                                Stroke::new(1.0, theme::p().accent_blue_hover),
                                                theme::p().text_on_accent,
                                                theme::p().text_on_accent,
                                                4,
                                            )
                                            .clicked()
                                            {
                                                select_repo_id = Some(repo.id.clone());
                                            }
                                        });
                                    });
                                });
                            });
                    });
                }
            });
            ui.add_space(8.0);
        }
        ui.add_space(6.0);
    }

    if let Some(repo_id) = select_repo_id {
        state.search_query = repo_id.clone();
        action = PageAction::SelectRepo(repo_id);
    }
    action
}

fn repo_matches_filters(
    repo: &HfRepoSummary,
    mode: SearchFilterMode,
    arch_filter: &str,
    quant_filter: &str,
) -> bool {
    if mode == SearchFilterMode::VisionVl {
        let low = repo.id.to_ascii_lowercase();
        if !low.contains("vl")
            && !low.contains("vision")
            && !low.contains("gemma-3")
            && !low.contains("llava")
            && !low.contains("pixtral")
        {
            return false;
        }
    } else if mode == SearchFilterMode::Fits4GbVram
        && let Some(est_b) = repo.estimated_min_bytes
        && est_b > 5_200_000_000
    {
        return false;
    }
    if !arch_filter.is_empty() && !repo.arch_hint.eq_ignore_ascii_case(arch_filter) {
        return false;
    }
    if !quant_filter.is_empty()
        && !repo.quant_summary.is_empty()
        && !repo
            .quant_summary
            .iter()
            .any(|q| q.eq_ignore_ascii_case(quant_filter))
    {
        return false;
    }
    true
}

fn format_compact_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

// ---------------------------------------------------------------------------
// Search Page (37% / 63% split, compact repo list, Markdown README, File rows)
// ---------------------------------------------------------------------------

pub fn render_search(
    ui: &mut Ui,
    state: &mut PagesState,
    _telemetry: &SystemTelemetry,
) -> PageAction {
    let mut action = PageAction::None;

    let avail = ui.available_rect_before_wrap();
    let total_w = avail.width().max(640.0);
    let left_w = (total_w * 0.37).clamp(320.0, 560.0);
    let divider_x = avail.left() + left_w;
    let left_rect = Rect::from_min_max(avail.min, Pos2::new(divider_x, avail.bottom()));
    let right_rect = Rect::from_min_max(Pos2::new(divider_x + 1.0, avail.min.y), avail.max);

    // Left Results Panel (37%)
    ui.scope_builder(
        UiBuilder::new()
            .max_rect(left_rect)
            .layout(Layout::top_down(Align::Min)),
        |ui| {
            Frame::new()
                .fill(if theme::active_theme() == AppTheme::OrchordMidnightBlue {
                    Color32::TRANSPARENT
                } else {
                    theme::p().bg_main
                })
                .inner_margin(Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    let inner_w = ui.available_width();
                    let render_controls = |ui: &mut Ui, state: &mut PagesState, action: &mut PageAction| {
                        egui::ComboBox::from_id_salt("hf_sort_mode")
                            .width(124.0)
                            .selected_text(match state.search_sort.as_str() {
                                "likes" => "Sort: Likes",
                                "createdAt" => "Sort: Newest",
                                "lastModified" => "Sort: Updated",
                                "trendingScore" => "Sort: Trending",
                                _ => "Sort: Downloads",
                            })
                            .show_ui(ui, |ui| {
                                for (val, label) in [
                                    ("downloads", "Downloads"),
                                    ("likes", "Likes"),
                                    ("createdAt", "Recently Created"),
                                    ("lastModified", "Recently Updated"),
                                    ("trendingScore", "Trending"),
                                ] {
                                    if ui
                                        .selectable_value(
                                            &mut state.search_sort,
                                            val.to_string(),
                                            label,
                                        )
                                        .changed()
                                    {
                                        sort_repos(&mut state.repos, &state.search_sort);
                                        *action = PageAction::ChangeSearchSort(state.search_sort.clone());
                                    }
                                }
                            });

                        egui::ComboBox::from_id_salt("hf_filter_mode")
                            .width(114.0)
                            .selected_text(match state.search_filter_mode {
                                SearchFilterMode::CompatibilityGuess => "Compat",
                                SearchFilterMode::Fits4GbVram => "Fits 4GB",
                                SearchFilterMode::VisionVl => "Vision/VL",
                                SearchFilterMode::ShowAll => "Show All",
                            })
                            .show_ui(ui, |ui| {
                                for (m, lbl) in [
                                    (SearchFilterMode::CompatibilityGuess, "Compatibility Guess"),
                                    (SearchFilterMode::Fits4GbVram, "Fits 4GB VRAM"),
                                    (SearchFilterMode::VisionVl, "Vision / VL"),
                                    (SearchFilterMode::ShowAll, "Show All"),
                                ] {
                                    if ui
                                        .selectable_value(&mut state.search_filter_mode, m, lbl)
                                        .changed()
                                    {
                                        *action = PageAction::SearchFiltersChanged;
                                    }
                                }
                            });
                    };

                    let visible_count = state
                        .repos
                        .iter()
                        .filter(|r| {
                            repo_matches_filters(
                                r,
                                state.search_filter_mode,
                                &state.search_arch_filter,
                                &state.search_quant_filter,
                            )
                        })
                        .count();
                    let count_str = if visible_count == state.repos.len() {
                        state.repos.len().to_string()
                    } else {
                        format!("{visible_count}/{}", state.repos.len())
                    };

                    if inner_w >= 470.0 {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Found").size(12.0).color(theme::p().text_secondary));
                            theme::pill_badge_bordered(
                                ui,
                                &count_str,
                                theme::p().bg_input,
                                theme::p().border,
                                theme::p().text_primary,
                            );
                            ui.label(
                                RichText::new("results on Hugging Face Hub")
                                    .size(12.0)
                                    .color(theme::p().text_secondary),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                render_controls(ui, state, &mut action);
                            });
                        });
                    } else {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Found").size(12.0).color(theme::p().text_secondary));
                            theme::pill_badge_bordered(
                                ui,
                                &count_str,
                                theme::p().bg_input,
                                theme::p().border,
                                theme::p().text_primary,
                            );
                            ui.label(
                                RichText::new("results on Hugging Face Hub")
                                    .size(12.0)
                                    .color(theme::p().text_secondary),
                            );
                        });
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            render_controls(ui, state, &mut action);
                        });
                    }

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        egui::ComboBox::from_id_salt("hf_arch_filter")
                            .width(96.0)
                            .selected_text(if state.search_arch_filter.is_empty() {
                                "Arch: All".to_string()
                            } else {
                                state.search_arch_filter.clone()
                            })
                            .show_ui(ui, |ui| {
                                for (val, lbl) in [
                                    ("", "All Architectures"),
                                    ("Llama", "Llama"),
                                    ("Qwen", "Qwen"),
                                    ("DeepSeek", "DeepSeek"),
                                    ("Gemma", "Gemma"),
                                    ("Mistral", "Mistral"),
                                    ("Phi", "Phi"),
                                ] {
                                    if ui
                                        .selectable_value(
                                            &mut state.search_arch_filter,
                                            val.to_string(),
                                            lbl,
                                        )
                                        .changed()
                                    {
                                        action = PageAction::SearchFiltersChanged;
                                    }
                                }
                            });
                        egui::ComboBox::from_id_salt("hf_quant_filter")
                            .width(102.0)
                            .selected_text(if state.search_quant_filter.is_empty() {
                                "Quant: All".to_string()
                            } else {
                                state.search_quant_filter.clone()
                            })
                            .show_ui(ui, |ui| {
                                for (val, lbl) in [
                                    ("", "All Quantisations"),
                                    ("Q4_K_M", "Q4_K_M"),
                                    ("Q5_K_M", "Q5_K_M"),
                                    ("Q8_0", "Q8_0"),
                                    ("IQ4_XS", "IQ4_XS"),
                                    ("Q3_K_M", "Q3_K_M"),
                                ] {
                                    if ui
                                        .selectable_value(
                                            &mut state.search_quant_filter,
                                            val.to_string(),
                                            lbl,
                                        )
                                        .changed()
                                    {
                                        action = PageAction::SearchFiltersChanged;
                                    }
                                }
                            });
                    });

                    ui.add_space(6.0);
                    ui.separator();

                    if state.search_loading {
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.add(egui::Spinner::new().size(14.0));
                            ui.label(
                                RichText::new("Searching Hugging Face Hub...")
                                    .size(12.0)
                                    .color(theme::p().accent_blue_pill_fg),
                            );
                        });
                        ui.add_space(4.0);
                    }
                    if let Some(err) = &state.search_error {
                        ui.label(RichText::new(err).size(12.0).color(theme::p().accent_red));
                    }

                    let list_w = ui.available_width();
                    ScrollArea::vertical()
                        .id_salt("hf_repo_list")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.set_width(list_w);
                            ui.set_max_width(list_w);
                            if state.repos.is_empty() && !state.search_loading {
                                ui.add_space(28.0);
                                ui.vertical_centered(|ui| {
                                    ui.label(
                                        RichText::new(
                                            "Start typing above to search GGUF models dynamically on Hugging Face.",
                                        )
                                        .size(12.5)
                                        .color(theme::p().text_muted),
                                    );
                                });
                            }

                            for repo in &state.repos {
                                if !repo_matches_filters(
                                    repo,
                                    state.search_filter_mode,
                                    &state.search_arch_filter,
                                    &state.search_quant_filter,
                                ) {
                                    continue;
                                }

                                let selected = state.selected_repo.as_deref() == Some(repo.id.as_str());
                                let row_hover_id = ui.make_persistent_id(("hf_repo_hover", &repo.id));
                                let prev_hovered =
                                    ui.data(|d| d.get_temp::<bool>(row_hover_id).unwrap_or(false));
                                let bg = if selected {
                                    theme::p().selected_blue
                                } else if prev_hovered {
                                    theme::p().bg_hover
                                } else {
                                    theme::p().bg_history
                                };
                                let border = if selected {
                                    theme::p().accent_blue
                                } else if prev_hovered {
                                    theme::p().border_strong
                                } else {
                                    theme::p().border
                                };

                                let resp = Frame::new()
                                    .fill(bg)
                                    .stroke(Stroke::new(1.0, border))
                                    .corner_radius(5.0)
                                    .inner_margin(Margin::symmetric(10, 8))
                                    .show(ui, |ui| {
                                        let row_w = ui.available_width();
                                        let stats_text = format!(
                                            "{} | {}",
                                            format_compact_count(repo.likes),
                                            format_compact_count(repo.downloads)
                                        );
                                        let pill_est_w =
                                            (stats_text.len() as f32 * 6.5 + 46.0).clamp(84.0, 148.0);
                                        let left_text_w = (row_w - pill_est_w - 10.0).max(120.0);

                                        ui.horizontal(|ui| {
                                            ui.vertical(|ui| {
                                                ui.set_width(left_text_w);
                                                ui.spacing_mut().item_spacing.y = 3.0;
                                                ui.horizontal(|ui| {
                                                    ui.spacing_mut().item_spacing.x = 6.0;
                                                    ui.add(icons::svg_image(
                                                        Icon::MyModels,
                                                        13.5,
                                                        if selected {
                                                            theme::p().text_primary
                                                        } else {
                                                            theme::p().text_secondary
                                                        },
                                                    ));
                                                    ui.add(
                                                        egui::Label::new(
                                                            RichText::new(&repo.id)
                                                                .size(12.5)
                                                                .color(theme::p().text_primary),
                                                        )
                                                        .truncate()
                                                        .selectable(false),
                                                    );
                                                });

                                                let date_raw = if state.search_sort == "createdAt" && !repo.created_at.is_empty() {
                                                    &repo.created_at
                                                } else {
                                                    &repo.last_modified
                                                };
                                                let date_prefix = if state.search_sort == "createdAt" && !repo.created_at.is_empty() {
                                                    "Created"
                                                } else {
                                                    "Updated"
                                                };
                                                let date_str = format_hf_date(date_raw);
                                                let meta_line = if date_str.is_empty() {
                                                    repo.author.clone()
                                                } else {
                                                    format!("{}  •  {date_prefix} {date_str}", repo.author)
                                                };
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(meta_line)
                                                            .size(11.0)
                                                            .color(if selected {
                                                                theme::p().text_secondary
                                                            } else {
                                                                theme::p().text_muted
                                                            }),
                                                    )
                                                    .truncate()
                                                    .selectable(false),
                                                );
                                            });

                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                Frame::new()
                                                    .fill(if selected {
                                                        theme::p().bg_active_row
                                                    } else {
                                                        theme::p().bg_input
                                                    })
                                                    .stroke(Stroke::new(
                                                        1.0,
                                                        if selected {
                                                            theme::p().accent_blue
                                                        } else {
                                                            theme::p().border
                                                        },
                                                    ))
                                                    .corner_radius(4.0)
                                                    .inner_margin(Margin::symmetric(8, 4))
                                                    .show(ui, |ui| {
                                                        ui.spacing_mut().item_spacing.x = 5.0;
                                                        let (heart_rect, _) = ui.allocate_exact_size(
                                                            vec2(11.0, 11.0),
                                                            Sense::hover(),
                                                        );
                                                        paint_heart_icon(
                                                            ui.painter(),
                                                            heart_rect.center(),
                                                            9.5,
                                                            theme::p().text_secondary,
                                                        );
                                                        ui.add(
                                                            egui::Label::new(
                                                                RichText::new(format_compact_count(repo.likes))
                                                                    .size(11.0)
                                                                    .color(theme::p().text_primary),
                                                            )
                                                            .selectable(false),
                                                        );
                                                        ui.add(
                                                            egui::Label::new(
                                                                RichText::new("|")
                                                                    .size(11.0)
                                                                    .color(theme::p().border_strong),
                                                            )
                                                            .selectable(false),
                                                        );
                                                        ui.add(icons::svg_image(
                                                            Icon::Download,
                                                            11.0,
                                                            theme::p().text_secondary,
                                                        ));
                                                        ui.add(
                                                            egui::Label::new(
                                                                RichText::new(format_compact_count(
                                                                    repo.downloads,
                                                                ))
                                                                .size(11.0)
                                                                .color(theme::p().text_primary),
                                                            )
                                                            .selectable(false),
                                                        );
                                                    });
                                            });
                                        });
                                    });

                                let click_resp = resp
                                    .response
                                    .interact(Sense::click())
                                    .on_hover_cursor(egui::CursorIcon::PointingHand);
                                let is_hovered = click_resp.hovered();
                                ui.data_mut(|d| d.insert_temp(row_hover_id, is_hovered));
                                if click_resp.clicked() {
                                    action = PageAction::SelectRepo(repo.id.clone());
                                }
                                ui.add_space(5.0);
                            }
                        });
                });
        },
    );

    // Clean vertical divider between left 37% and right 63%
    ui.painter().line_segment(
        [
            Pos2::new(divider_x, avail.top()),
            Pos2::new(divider_x, avail.bottom()),
        ],
        Stroke::new(1.0, theme::p().border),
    );

    // Right Details Panel (63%, independently scrollable)
    ui.scope_builder(
        UiBuilder::new()
            .max_rect(right_rect)
            .layout(Layout::top_down(Align::Min)),
        |ui| {
            Frame::new()
                .fill(if theme::active_theme() == AppTheme::OrchordMidnightBlue {
                    Color32::TRANSPARENT
                } else {
                    theme::p().bg_main
                })
                .inner_margin(Margin::symmetric(16, 12))
                .show(ui, |ui| {
                    let details_w = ui.available_width().max(260.0);
                    ui.set_width(details_w);
                    ui.set_max_width(details_w);
                    let Some(repo_id) = state.selected_repo.clone() else {
                        ui.centered_and_justified(|ui| {
                            ui.label(
                                RichText::new(
                                    "Select a Hugging Face repository on the left to view README.md, architecture, and compatible GGUF files.",
                                )
                                .size(13.0)
                                .color(theme::p().text_muted),
                            );
                        });
                        return;
                    };

                    let arch = state
                        .repos
                        .iter()
                        .find(|r| r.id == repo_id)
                        .map(|r| r.arch_hint.clone())
                        .unwrap_or_else(|| pretty_arch_badge("", &repo_id));

                    // Header: blue repo ID (16px), [GGUF] + [Architecture <arch>] below, right [Open Model Card in Browser ↗]
                    ui.horizontal(|ui| {
                        ui.set_width(details_w);
                        let left_hdr_w = (details_w - 210.0).max(160.0);
                        ui.vertical(|ui| {
                            ui.set_width(left_hdr_w);
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&repo_id)
                                        .size(16.0)
                                        .color(theme::p().accent_blue_pill_fg),
                                )
                                .truncate()
                                .selectable(true),
                            );
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                theme::pill_badge_bordered(
                                    ui,
                                    "GGUF",
                                    theme::p().accent_purple_bg,
                                    theme::p().accent_purple_border,
                                    theme::p().accent_purple_fg,
                                );
                                if !arch.eq_ignore_ascii_case("GGUF") {
                                    theme::kv_pill_badge(
                                        ui,
                                        "Architecture",
                                        &arch,
                                        theme::p().bg_panel,
                                        theme::p().border,
                                        theme::p().text_muted,
                                        theme::p().text_primary,
                                    );
                                }
                            });
                        });

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let card_btn_id = ui.make_persistent_id(("open_model_card_btn", &repo_id));
                            let card_hovered =
                                ui.data(|d| d.get_temp::<bool>(card_btn_id).unwrap_or(false));
                            let btn_resp = Frame::new()
                                .fill(if card_hovered {
                                    theme::p().bg_hover
                                } else {
                                    theme::p().bg_panel
                                })
                                .stroke(Stroke::new(
                                    1.0,
                                    if card_hovered {
                                        theme::p().border_strong
                                    } else {
                                        theme::p().border
                                    },
                                ))
                                .corner_radius(5.0)
                                .inner_margin(Margin::symmetric(10, 6))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 6.0;
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new("Open Model Card in Browser")
                                                    .size(12.0)
                                                    .color(theme::p().text_primary),
                                            )
                                            .selectable(false),
                                        );
                                        let (arr_rect, _) =
                                            ui.allocate_exact_size(vec2(12.0, 12.0), Sense::hover());
                                        paint_external_arrow(
                                            ui.painter(),
                                            arr_rect,
                                            theme::p().text_secondary,
                                        );
                                    });
                                })
                                .response
                                .interact(Sense::click())
                                .on_hover_cursor(egui::CursorIcon::PointingHand);
                            let is_hovered = btn_resp.hovered();
                            ui.data_mut(|d| d.insert_temp(card_btn_id, is_hovered));
                            if btn_resp.clicked() {
                                action = PageAction::OpenUrl(format!("https://huggingface.co/{repo_id}"));
                            }
                        });
                    });

                    ui.add_space(10.0);

                    if state.details_loading {
                        ui.horizontal(|ui| {
                            ui.add(egui::Spinner::new().size(14.0));
                            ui.label(
                                RichText::new("Loading README.md & GGUF file list...")
                                    .size(12.0)
                                    .color(theme::p().accent_blue_pill_fg),
                            );
                        });
                        ui.add_space(6.0);
                    }

                    let scroll_content_w = (details_w - 8.0).max(240.0);
                    ScrollArea::vertical()
                        .id_salt("hf_repo_details")
                        .max_width(details_w)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.set_width(scroll_content_w);
                            ui.set_max_width(scroll_content_w);

                            // Collapsible README.md elevated dark card (#111821 inside #20262D)
                            let card_inner_w = (scroll_content_w - 24.0).max(200.0);
                            Frame::new()
                                .fill(theme::p().bg_panel)
                                .stroke(Stroke::new(1.0, theme::p().border))
                                .corner_radius(6.0)
                                .inner_margin(Margin::symmetric(12, 8))
                                .show(ui, |ui| {
                                    ui.set_width(card_inner_w);
                                    ui.set_max_width(card_inner_w);
                                    let hdr_resp = ui
                                        .horizontal(|ui| {
                                            ui.set_width(card_inner_w);
                                            ui.add(icons::svg_image(
                                                Icon::Description,
                                                14.0,
                                                theme::p().text_secondary,
                                            ));
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new("README.md")
                                                        .size(12.5)
                                                        .strong()
                                                        .color(theme::p().text_primary),
                                                )
                                                .selectable(false),
                                            );
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                let chev = if state.readme_expanded {
                                                    Icon::ChevronDown
                                                } else {
                                                    Icon::ChevronRight
                                                };
                                                ui.add(icons::svg_image(
                                                    chev,
                                                    15.0,
                                                    theme::p().text_secondary,
                                                ));
                                            });
                                        })
                                        .response
                                        .interact(Sense::click())
                                        .on_hover_cursor(egui::CursorIcon::PointingHand);
                                    if hdr_resp.clicked() {
                                        state.readme_expanded = !state.readme_expanded;
                                    }

                                    if state.readme_expanded {
                                        ui.add_space(6.0);
                                        let readme_inner_w = (card_inner_w - 20.0).max(180.0);
                                        Frame::new()
                                            .fill(theme::p().bg_input)
                                            .stroke(Stroke::new(1.0, theme::p().border_subtle))
                                            .corner_radius(5.0)
                                            .inner_margin(10.0)
                                            .show(ui, |ui| {
                                                ui.set_width(readme_inner_w);
                                                ui.set_max_width(readme_inner_w);
                                                ScrollArea::vertical()
                                                    .id_salt("hf_readme_scroll")
                                                    .max_width(readme_inner_w)
                                                    .max_height(210.0)
                                                    .auto_shrink([false, false])
                                                    .show(ui, |ui| {
                                                        let md_w = (readme_inner_w - 8.0).max(160.0);
                                                        ui.set_width(md_w);
                                                        ui.set_max_width(md_w);
                                                        render_readme_markdown(
                                                            ui,
                                                            &state.repo_readme,
                                                            &repo_id,
                                                        );
                                                    });
                                            });
                                    }
                                });

                            ui.add_space(12.0);

                            // Available Files header + segmented toggle
                            let render_files_filter_toggles =
                                |ui: &mut Ui, state: &mut PagesState| {
                                    if theme::segmented_button(
                                        ui,
                                        "Compatibility Guess",
                                        state.files_compat_only,
                                    )
                                    .clicked()
                                    {
                                        state.files_compat_only = true;
                                    }
                                    if theme::segmented_button(
                                        ui,
                                        "Show All",
                                        !state.files_compat_only,
                                    )
                                    .clicked()
                                    {
                                        state.files_compat_only = false;
                                    }
                                };

                            if scroll_content_w >= 460.0 {
                                ui.horizontal(|ui| {
                                    ui.set_width(scroll_content_w);
                                    ui.label(
                                        RichText::new(format!(
                                            "{} Available Files",
                                            state.repo_files.len()
                                        ))
                                        .size(14.0)
                                        .color(theme::p().text_primary),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        if theme::segmented_button(
                                            ui,
                                            "Show All",
                                            !state.files_compat_only,
                                        )
                                        .clicked()
                                        {
                                            state.files_compat_only = false;
                                        }
                                        if theme::segmented_button(
                                            ui,
                                            "Compatibility Guess",
                                            state.files_compat_only,
                                        )
                                        .clicked()
                                        {
                                            state.files_compat_only = true;
                                        }
                                        ui.label(
                                            RichText::new("Filter by:")
                                                .size(11.5)
                                                .color(theme::p().text_muted),
                                        );
                                    });
                                });
                            } else {
                                ui.label(
                                    RichText::new(format!(
                                        "{} Available Files",
                                        state.repo_files.len()
                                    ))
                                    .size(14.0)
                                    .color(theme::p().text_primary),
                                );
                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("Filter by:")
                                            .size(11.5)
                                            .color(theme::p().text_muted),
                                    );
                                    render_files_filter_toggles(ui, state);
                                });
                            }
                            ui.add_space(6.0);

                            let mut rendered_count = 0usize;
                            for file in &state.repo_files {
                                if state.files_compat_only && file.fit_status == FitStatus::TooLarge {
                                    continue;
                                }
                                if state.search_filter_mode == SearchFilterMode::Fits4GbVram
                                    && file.fit_status != FitStatus::FullGpuOffload
                                    && !file.is_mmproj
                                {
                                    continue;
                                }
                                if !state.search_quant_filter.is_empty()
                                    && !file.is_mmproj
                                    && !file.quant.eq_ignore_ascii_case(&state.search_quant_filter)
                                {
                                    continue;
                                }
                                rendered_count += 1;

                                Frame::new()
                                    .fill(theme::p().bg_panel)
                                    .stroke(Stroke::new(1.0, theme::p().border))
                                    .corner_radius(5.0)
                                    .inner_margin(Margin::symmetric(12, 9))
                                    .show(ui, |ui| {
                                        let row_w = card_inner_w;
                                        ui.set_width(row_w);
                                        ui.set_max_width(row_w);
                                        let (fit_bg, fit_border, fit_fg, fit_lbl) =
                                            fit_status_style(file.fit_status);

                                        let render_left_info = |ui: &mut Ui| {
                                            ui.horizontal(|ui| {
                                                ui.spacing_mut().item_spacing.x = 6.0;
                                                ui.add(icons::svg_image(
                                                    Icon::Description,
                                                    14.0,
                                                    theme::p().accent_blue_pill_fg,
                                                ));
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(&file.label)
                                                            .size(12.5)
                                                            .color(theme::p().accent_blue_pill_fg),
                                                    )
                                                    .truncate(),
                                                );
                                            });
                                            ui.add_space(4.0);
                                            ui.horizontal_wrapped(|ui| {
                                                ui.spacing_mut().item_spacing = vec2(6.0, 4.0);
                                                if file.is_mmproj {
                                                    theme::pill_badge_bordered(
                                                        ui,
                                                        "VISION MMPROJ",
                                                        theme::p().accent_green_bg,
                                                        theme::p().accent_green,
                                                        theme::p().accent_green,
                                                    );
                                                } else {
                                                    theme::pill_badge_bordered(
                                                        ui,
                                                        "MODEL FILE",
                                                        theme::p().accent_purple_bg,
                                                        theme::p().accent_purple_border,
                                                        theme::p().accent_purple_fg,
                                                    );
                                                }
                                                theme::pill_badge_bordered(
                                                    ui,
                                                    &file.quant,
                                                    theme::p().bg_input,
                                                    theme::p().border,
                                                    theme::p().text_secondary,
                                                );
                                                if file.shard_filenames.len() > 1 {
                                                    theme::pill_badge_bordered(
                                                        ui,
                                                        &format!(
                                                            "{} shards",
                                                            file.shard_filenames.len()
                                                        ),
                                                        theme::p().bg_input,
                                                        theme::p().border,
                                                        theme::p().text_muted,
                                                    );
                                                }
                                            });
                                        };

                                        let render_download_btn =
                                            |ui: &mut Ui, action: &mut PageAction| {
                                                if icons::text_icon_button(
                                                    ui,
                                                    "Download",
                                                    Icon::Download,
                                                    13.0,
                                                    11.5,
                                                    [96.0, 27.0],
                                                    theme::p().bg_card,
                                                    Stroke::new(1.0, theme::p().border_strong),
                                                    theme::p().text_primary,
                                                    theme::p().text_primary,
                                                    4,
                                                )
                                                .clicked()
                                                {
                                                    *action = PageAction::DownloadFile(
                                                        repo_id.clone(),
                                                        file.clone(),
                                                    );
                                                }
                                            };

                                        if row_w >= 620.0 {
                                            ui.horizontal(|ui| {
                                                ui.set_width(row_w);
                                                let right_cluster_w = 395.0;
                                                let left_col_w =
                                                    (row_w - right_cluster_w - 10.0).max(180.0);
                                                ui.vertical(|ui| {
                                                    ui.set_width(left_col_w);
                                                    ui.set_max_width(left_col_w);
                                                    render_left_info(ui);
                                                });
                                                ui.with_layout(
                                                    Layout::right_to_left(Align::Center),
                                                    |ui| {
                                                        render_download_btn(ui, &mut action);
                                                        theme::pill_badge_bordered(
                                                            ui,
                                                            &format_bytes(file.size_bytes),
                                                            theme::p().bg_input,
                                                            theme::p().border,
                                                            theme::p().text_primary,
                                                        );
                                                        theme::pill_badge_bordered(
                                                            ui, fit_lbl, fit_bg, fit_border, fit_fg,
                                                        );
                                                    },
                                                );
                                            });
                                        } else {
                                            ui.vertical(|ui| {
                                                ui.set_width(row_w);
                                                ui.set_max_width(row_w);
                                                render_left_info(ui);
                                            });
                                            ui.add_space(6.0);
                                            ui.horizontal_wrapped(|ui| {
                                                ui.spacing_mut().item_spacing = vec2(6.0, 4.0);
                                                theme::pill_badge_bordered(
                                                    ui, fit_lbl, fit_bg, fit_border, fit_fg,
                                                );
                                                theme::pill_badge_bordered(
                                                    ui,
                                                    &format_bytes(file.size_bytes),
                                                    theme::p().bg_input,
                                                    theme::p().border,
                                                    theme::p().text_primary,
                                                );
                                                render_download_btn(ui, &mut action);
                                            });
                                        }
                                    });
                                ui.add_space(5.0);
                            }

                            if rendered_count == 0 && !state.details_loading {
                                Frame::new()
                                    .fill(theme::p().bg_history)
                                    .stroke(Stroke::new(1.0, theme::p().border_subtle))
                                    .corner_radius(5.0)
                                    .inner_margin(10.0)
                                    .show(ui, |ui| {
                                        ui.set_width((scroll_content_w - 20.0).max(180.0));
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(if state.repo_files.is_empty() {
                                                    "No .gguf files found in this repository."
                                                } else {
                                                    "All GGUF files were filtered out by the active compatibility filter. Switch to 'Show All' to inspect every file."
                                                })
                                                .size(12.0)
                                                .color(theme::p().text_muted),
                                            )
                                            .wrap(),
                                        );
                                    });
                            }

                            ui.add_space(10.0);
                            ui.label(
                                RichText::new("Learn more")
                                    .size(12.5)
                                    .color(theme::p().text_secondary),
                            );
                            ui.add_space(4.0);
                            Frame::new()
                                .fill(theme::p().bg_panel)
                                .stroke(Stroke::new(1.0, theme::p().border))
                                .corner_radius(5.0)
                                .inner_margin(Margin::symmetric(12, 9))
                                .show(ui, |ui| {
                                    ui.set_width(card_inner_w);
                                    ui.set_max_width(card_inner_w);
                                    let faq_resp = ui
                                        .horizontal(|ui| {
                                            ui.set_width(card_inner_w);
                                            ui.add(icons::svg_image(
                                                Icon::Info,
                                                14.0,
                                                theme::p().text_secondary,
                                            ));
                                            ui.vertical(|ui| {
                                                ui.set_max_width((card_inner_w - 44.0).max(120.0));
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(
                                                            "What's the difference between all these files? Which one should I download?",
                                                        )
                                                        .size(12.0)
                                                        .color(theme::p().text_primary),
                                                    )
                                                    .wrap()
                                                    .selectable(false),
                                                );
                                            });
                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    let chev = if state.learn_more_expanded {
                                                        Icon::ChevronDown
                                                    } else {
                                                        Icon::ChevronRight
                                                    };
                                                    ui.add(icons::svg_image(
                                                        chev,
                                                        14.0,
                                                        theme::p().text_secondary,
                                                    ));
                                                },
                                            );
                                        })
                                        .response
                                        .interact(Sense::click())
                                        .on_hover_cursor(egui::CursorIcon::PointingHand);
                                    if faq_resp.clicked() {
                                        state.learn_more_expanded = !state.learn_more_expanded;
                                    }

                                    if state.learn_more_expanded {
                                        ui.add_space(6.0);
                                        ui.separator();
                                        ui.add_space(4.0);
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(
                                                    "• Q4_K_M is the recommended balance of quality, speed, and memory usage.\n\
                                                     • Q5_K_M, Q6_K, and Q8_0 offer higher fidelity when you have extra VRAM/RAM.\n\
                                                     • IQ3_M / IQ4_XS shrink large models so they fit on 4 GB VRAM GPUs.\n\
                                                     • VISION MMPROJ files are vision encoders required alongside multimodal VL models.\n\
                                                     • Multi-part sharded models are grouped automatically into one download.",
                                                )
                                                .size(11.5)
                                                .color(theme::p().text_secondary),
                                            )
                                            .wrap(),
                                        );
                                    }
                                });
                        });
                });
        },
    );

    ui.advance_cursor_after_rect(avail);
    action
}

// ---------------------------------------------------------------------------
// My Models Page (matches My Models Ref composition on unified theme tokens)
// ---------------------------------------------------------------------------

pub fn render_my_models(
    ui: &mut Ui,
    state: &mut PagesState,
    models: &[LocalModelInfo],
    historical_missing: &[HistoricalModelEntry],
    models_dir: &str,
    presets: &[PresetConfig],
) -> PageAction {
    let mut action = PageAction::None;

    let total_bytes: u64 = models.iter().map(|m| m.size_bytes).sum();
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("My Models")
                .font(theme::display_font(22.0))
                .color(theme::p().heading_fg),
        );
        ui.label(
            RichText::new(format!(
                "You have {} models, taking up {} of disk space.",
                models.len(),
                format_bytes(total_bytes)
            ))
            .size(12.5)
            .color(theme::p().text_muted),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            Frame::new()
                .fill(theme::p().bg_input)
                .stroke(Stroke::new(1.0, theme::p().border))
                .corner_radius(5.0)
                .inner_margin(Margin::symmetric(8, 3))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.add(icons::svg_image(Icon::Search, 13.0, theme::p().text_muted));
                        ui.add_sized(
                            [170.0, 20.0],
                            TextEdit::singleline(&mut state.my_models_filter)
                                .frame(Frame::NONE)
                                .hint_text(RichText::new("Filter").color(theme::p().text_muted)),
                        );
                    });
                });

            if icons::icon_text_button(
                ui,
                Icon::Refresh,
                "Refresh",
                14.0,
                11.5,
                [82.0, 28.0],
                theme::p().bg_panel,
                Stroke::new(1.0, theme::p().border),
                theme::p().text_primary,
                theme::p().text_secondary,
                4,
            )
            .clicked()
            {
                action = PageAction::RescanModels;
            }
            if theme::green_outline_button(ui, "Import LM Studio Chats/Presets").clicked() {
                action = PageAction::ImportFromLmStudio;
            }
        });
    });

    ui.add_space(8.0);
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("Local models folder")
                .size(12.0)
                .color(theme::p().text_secondary),
        );
        let mut dir_ro = models_dir.to_string();
        ui.add_enabled(
            false,
            TextEdit::singleline(&mut dir_ro).desired_width(310.0),
        );
        if theme::outline_button_sized(ui, "Change", [68.0, 26.0]).clicked() {
            action = PageAction::ChangeModelsDir;
        }
        if theme::outline_button_sized(ui, "Show in File Explorer", [145.0, 26.0]).clicked() {
            action = PageAction::OpenModelsDirInExplorer;
        }

        // Compact dropdown for historical models used in the past but no longer on disk
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let hist_lbl = format!("Historical Models ({})", historical_missing.len());
            let hist_resp = icons::text_icon_button(
                ui,
                &hist_lbl,
                Icon::ChevronDown,
                13.0,
                11.5,
                [162.0, 26.0],
                theme::p().bg_panel,
                Stroke::new(1.0, theme::p().border_strong),
                theme::p().text_primary,
                theme::p().text_secondary,
                4,
            )
            .on_hover_text(
                "Previously used models no longer present on this system",
            );
            let hist_popup = egui::Popup::menu(&hist_resp)
                .width(380.0)
                .gap(4.0)
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                .frame(
                    Frame::new()
                        .fill(theme::p().bg_panel)
                        .stroke(Stroke::new(1.0, theme::p().border_strong))
                        .corner_radius(6)
                        .inner_margin(8),
                );
            hist_popup.show(|ui| {
                ui.label(
                    RichText::new("Previously Used Models (Not on Disk)")
                        .size(12.0)
                        .strong()
                        .color(theme::p().text_primary),
                );
                ui.add_space(4.0);
                if historical_missing.is_empty() {
                    ui.label(
                        RichText::new(
                            "No missing historical models recorded yet. Past models from chats or deleted local models appear here.",
                        )
                        .size(11.0)
                        .color(theme::p().text_muted),
                    );
                } else {
                    ScrollArea::vertical()
                        .id_salt("historical_models_dropdown_scroll")
                        .max_height(260.0)
                        .show(ui, |ui| {
                            for entry in historical_missing {
                                Frame::new()
                                    .fill(theme::p().bg_input)
                                    .stroke(Stroke::new(1.0, theme::p().border_subtle))
                                    .corner_radius(4.0)
                                    .inner_margin(Margin::symmetric(8, 6))
                                    .show(ui, |ui| {
                                        ui.set_width(344.0);
                                        ui.horizontal(|ui| {
                                            ui.vertical(|ui| {
                                                ui.set_max_width(210.0);
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(&entry.display_name)
                                                            .size(12.0)
                                                            .color(theme::p().text_primary),
                                                    )
                                                    .truncate(),
                                                );
                                                let mut meta_parts = Vec::new();
                                                if !entry.quant.is_empty() && entry.quant != "GGUF" {
                                                    meta_parts.push(entry.quant.clone());
                                                }
                                                if entry.size_bytes > 0 {
                                                    meta_parts.push(format_bytes(entry.size_bytes));
                                                }
                                                if let Some(dt) = DateTime::from_timestamp_millis(
                                                    entry.last_used_at,
                                                ) {
                                                    meta_parts.push(
                                                        dt.format("%Y-%m-%d").to_string(),
                                                    );
                                                }
                                                if !meta_parts.is_empty() {
                                                    ui.label(
                                                        RichText::new(meta_parts.join(" • "))
                                                            .size(10.5)
                                                            .color(theme::p().text_muted),
                                                    );
                                                }
                                            });
                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    if icons::subtle_icon_button(
                                                        ui,
                                                        Icon::Close,
                                                        11.5,
                                                        theme::p().text_muted,
                                                        "Remove from history",
                                                    )
                                                    .clicked()
                                                    {
                                                        action = PageAction::RemoveHistoricalModel(
                                                            entry.path.clone(),
                                                        );
                                                    }
                                                    if ui
                                                        .small_button("Find on HF")
                                                        .on_hover_text(
                                                            "Search Hugging Face for this model",
                                                        )
                                                        .clicked()
                                                    {
                                                        let stem = entry
                                                            .display_name
                                                            .split(['/', '\\'])
                                                            .next_back()
                                                            .unwrap_or(&entry.display_name)
                                                            .trim_end_matches(".gguf")
                                                            .to_string();
                                                        action = PageAction::RunSearch(
                                                            stem,
                                                            "downloads".to_string(),
                                                        );
                                                        ui.close();
                                                    }
                                                },
                                            );
                                        });
                                    });
                                ui.add_space(4.0);
                            }
                        });
                }
            });
        });
    });
    ui.add_space(6.0);
    ui.separator();

    let filter = state.my_models_filter.trim().to_ascii_lowercase();
    let matches_filter = |m: &LocalModelInfo| {
        filter.is_empty()
            || m.display_name.to_ascii_lowercase().contains(&filter)
            || m.arch.to_ascii_lowercase().contains(&filter)
            || m.quant.to_ascii_lowercase().contains(&filter)
    };

    let vision_models: Vec<&LocalModelInfo> = models
        .iter()
        .filter(|m| m.is_vision && !m.is_mmproj && !m.is_embedding && matches_filter(m))
        .collect();
    let llm_models: Vec<&LocalModelInfo> = models
        .iter()
        .filter(|m| !m.is_vision && !m.is_mmproj && !m.is_embedding && matches_filter(m))
        .collect();
    let embed_models: Vec<&LocalModelInfo> = models
        .iter()
        .filter(|m| m.is_embedding && matches_filter(m))
        .collect();
    let mmproj_models: Vec<&LocalModelInfo> = models
        .iter()
        .filter(|m| m.is_mmproj && matches_filter(m))
        .collect();

    ScrollArea::vertical()
        .id_salt("my_models_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let mut render_group = |title: &str, group: &[&LocalModelInfo]| {
                if group.is_empty() {
                    return;
                }
                ui.add_space(10.0);
                ui.label(RichText::new(title).size(14.0).color(theme::p().text_secondary));
                ui.add_space(5.0);
                for m in group {
                    Frame::new()
                        .fill(theme::p().bg_panel)
                        .stroke(Stroke::new(1.0, theme::p().border))
                        .corner_radius(5.0)
                        .inner_margin(Margin::symmetric(12, 8))
                        .show(ui, |ui| {
                            let row_w = ui.available_width();
                            let compact_row = row_w < 920.0;
                            ui.horizontal(|ui| {
                                let left_w = if compact_row {
                                    (row_w * 0.44).max(180.0)
                                } else {
                                    (row_w - 540.0).max(220.0)
                                };
                                ui.horizontal(|ui| {
                                    ui.set_width(left_w);
                                    theme::pill_badge_bordered(
                                        ui,
                                        &m.quant,
                                        theme::p().bg_input,
                                        theme::p().border,
                                        theme::p().text_secondary,
                                    );
                                    let (abg, aborder, afg) = arch_pill_style(&m.arch);
                                    theme::pill_badge_bordered(ui, &m.arch, abg, aborder, afg);
                                    if m.is_vision {
                                        theme::pill_badge_bordered(
                                            ui,
                                            "VL",
                                            theme::p().accent_green_bg,
                                            theme::p().accent_green,
                                            theme::p().accent_green,
                                        );
                                    }
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&m.display_name)
                                                .size(12.5)
                                                .monospace()
                                                .color(theme::p().text_primary),
                                        )
                                        .truncate(),
                                    );
                                });

                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if icons::icon_button(
                                        ui,
                                        Icon::Delete,
                                        14.0,
                                        [28.0, 26.0],
                                        theme::p().bg_input,
                                        Stroke::new(1.0, theme::p().border),
                                        theme::p().accent_red,
                                        4,
                                    )
                                    .on_hover_text("Delete model file")
                                    .clicked()
                                    {
                                        state.pending_delete_model = Some((*m).clone());
                                    }

                                    if icons::icon_button(
                                        ui,
                                        Icon::Info,
                                        14.0,
                                        [28.0, 26.0],
                                        theme::p().bg_input,
                                        Stroke::new(1.0, theme::p().border),
                                        theme::p().accent_blue_pill_fg,
                                        4,
                                    )
                                    .on_hover_text("Inspect GGUF headers")
                                    .clicked()
                                    {
                                        state.inspected_model = Some((*m).clone());
                                    }

                                    if !m.is_mmproj
                                        && theme::primary_blue_button_sized(ui, "Load", [54.0, 26.0])
                                            .clicked()
                                    {
                                        action = PageAction::LoadModel((*m).clone());
                                    }

                                    ui.label(
                                        RichText::new(format_bytes(m.size_bytes))
                                            .size(12.0)
                                            .strong()
                                            .color(theme::p().text_primary),
                                    );

                                    if !compact_row {
                                        let mod_str = format_unix_date(m.modified_secs);
                                        if !mod_str.is_empty() {
                                            ui.label(
                                                RichText::new(mod_str)
                                                    .size(11.5)
                                                    .color(theme::p().text_muted),
                                            );
                                        }
                                    }

                                    let fit_fg = match m.fit_status {
                                        FitStatus::FullGpuOffload => theme::p().accent_green,
                                        FitStatus::PartialGpuOffload => theme::p().accent_blue_pill_fg,
                                        FitStatus::CpuRamOnly => theme::p().accent_amber,
                                        FitStatus::TooLarge => theme::p().accent_red,
                                    };
                                    ui.label(
                                        RichText::new(m.fit_status.label())
                                            .size(11.5)
                                            .color(fit_fg),
                                    );

                                    if !m.is_mmproj && !m.is_embedding {
                                        let mut chosen = m.default_preset.clone();
                                        egui::ComboBox::from_id_salt(format!("def_preset_{}", m.id))
                                            .width(156.0)
                                            .selected_text(&chosen)
                                            .show_ui(ui, |ui| {
                                                for p in presets {
                                                    if ui
                                                        .selectable_value(
                                                            &mut chosen,
                                                            p.name.clone(),
                                                            &p.name,
                                                        )
                                                        .changed()
                                                    {
                                                        action = PageAction::SetModelDefaultPreset(
                                                            m.path.clone(),
                                                            p.name.clone(),
                                                        );
                                                    }
                                                }
                                            });
                                    } else if m.is_embedding {
                                        ui.label(
                                            RichText::new("Use through the Local Server")
                                                .size(11.5)
                                                .color(theme::p().text_muted),
                                        );
                                    }
                                });
                            });
                        });
                    ui.add_space(5.0);
                }
            };

            render_group("Vision / Multimodal (VL) Models", &vision_models);
            render_group("LLMs", &llm_models);
            render_group("Text Embedding Models", &embed_models);
            render_group("Vision Projectors (mmproj)", &mmproj_models);

            if models.is_empty() {
                ui.add_space(36.0);
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new("No .gguf models found in this directory yet.")
                            .size(14.0)
                            .color(theme::p().text_muted),
                    );
                });
            }
        });

    if let Some(target) = state.pending_delete_model.clone() {
        egui::Window::new("Confirm Delete Model")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ui.ctx(), |ui| {
                ui.label(
                    RichText::new(format!("Delete '{}' from disk?", target.display_name))
                        .color(theme::p().text_primary),
                );
                ui.label(
                    RichText::new(format!("Frees {}", format_bytes(target.size_bytes)))
                        .color(theme::p().text_muted),
                );
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new(RichText::new("Delete").color(theme::p().text_primary))
                                .fill(theme::p().accent_red),
                        )
                        .clicked()
                    {
                        action = PageAction::DeleteLocalModel(target);
                        state.pending_delete_model = None;
                    }
                    if theme::outline_button(ui, "Cancel").clicked() {
                        state.pending_delete_model = None;
                    }
                });
            });
    }

    if let Some(m) = state.inspected_model.clone() {
        egui::Window::new(format!("Model Inspector — {}", m.file_name))
            .default_size([520.0, 420.0])
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ui.ctx(), |ui| {
                let mut map: BTreeMap<String, String> = BTreeMap::new();
                map.insert("path".into(), m.path.clone());
                map.insert("architecture".into(), m.gguf.arch.clone());
                map.insert("layers".into(), m.gguf.block_count.to_string());
                map.insert("train_context".into(), m.gguf.context_length.to_string());
                map.insert("embedding_dim".into(), m.gguf.embedding_length.to_string());
                map.insert("expert_count".into(), m.gguf.expert_count.to_string());
                map.insert(
                    "has_jinja_template".into(),
                    m.gguf.has_chat_template.to_string(),
                );
                for (k, v) in &m.gguf.extra_kv {
                    map.insert(k.clone(), v.clone());
                }
                let json_str = serde_json::to_string_pretty(&map).unwrap_or_default();
                theme::input_frame().show(ui, |ui| {
                    ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(&json_str)
                                    .monospace()
                                    .size(12.0)
                                    .color(theme::p().text_primary),
                            )
                            .selectable(true),
                        );
                    });
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if icons::icon_text_button(
                        ui,
                        Icon::Copy,
                        "Copy JSON",
                        14.0,
                        12.0,
                        [96.0, 26.0],
                        theme::p().bg_input,
                        Stroke::new(1.0, theme::p().border),
                        theme::p().text_primary,
                        theme::p().text_secondary,
                        4,
                    )
                    .clicked()
                    {
                        ui.ctx().copy_text(json_str);
                    }
                    if theme::outline_button(ui, "Close").clicked() {
                        state.inspected_model = None;
                    }
                });
            });
    }

    action
}

// ---------------------------------------------------------------------------
// Local Server Page
// ---------------------------------------------------------------------------

pub fn render_local_server(
    ui: &mut Ui,
    prefs: &mut AppPreferences,
    server_status: ServerStatus,
    loaded_model_name: &str,
    logs: &[String],
    last_error: Option<&str>,
) -> PageAction {
    let mut action = PageAction::None;

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Local Server (OpenAI-Compatible)")
                .font(theme::display_font(20.0))
                .color(theme::p().heading_fg),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let (lbl, bg, col) = match server_status {
                ServerStatus::Stopped => ("Stopped", theme::p().bg_input, theme::p().text_muted),
                ServerStatus::Starting => ("Starting...", theme::p().accent_amber_bg, theme::p().accent_amber),
                ServerStatus::Ready => ("Running", theme::p().accent_green_bg, theme::p().accent_green),
                ServerStatus::Error => ("Error", theme::p().accent_red_bg, theme::p().accent_red),
            };
            theme::pill_badge(ui, lbl, bg, col);
        });
    });
    ui.separator();

    ui.columns(2, |cols| {
        theme::section_frame().show(&mut cols[0], |ui| {
            ui.spacing_mut().item_spacing.y = 9.0;
            ui.label(
                RichText::new("Server Configuration")
                    .size(13.5)
                    .strong()
                    .color(theme::p().text_primary),
            );
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Host:").color(theme::p().text_secondary));
                ui.add(TextEdit::singleline(&mut prefs.server_host).desired_width(120.0));
                ui.label(RichText::new("Port:").color(theme::p().text_secondary));
                ui.add(egui::DragValue::new(&mut prefs.server_port).range(1024..=65535));
            });
            ui.checkbox(&mut prefs.server_cors, "Enable CORS (*)");
            ui.add_space(8.0);
            ui.label(
                RichText::new(if loaded_model_name.is_empty() {
                    "Active Model: None selected (select a model in the top bar first)"
                } else {
                    loaded_model_name
                })
                .size(12.0)
                .color(theme::p().text_secondary),
            );
            if let Some(err) = last_error {
                ui.label(RichText::new(err).size(12.0).color(theme::p().accent_red));
            }
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if server_status == ServerStatus::Stopped || server_status == ServerStatus::Error {
                    if icons::icon_text_button(
                        ui,
                        Icon::Play,
                        "Start / Reload Server",
                        15.0,
                        12.0,
                        [156.0, 28.0],
                        theme::p().accent_blue,
                        Stroke::new(1.0, theme::p().accent_blue_hover),
                        theme::p().text_on_accent,
                        theme::p().text_on_accent,
                        5,
                    )
                    .clicked()
                    {
                        action = PageAction::StartLocalServer;
                    }
                } else if icons::icon_text_button(
                    ui,
                    Icon::Stop,
                    "Stop Server",
                    15.0,
                    12.0,
                    [112.0, 28.0],
                    theme::p().accent_red,
                    Stroke::NONE,
                    theme::p().text_on_accent,
                    theme::p().text_on_accent,
                    5,
                )
                .clicked()
                {
                    action = PageAction::StopLocalServer;
                }
            });
        });

        cols[0].add_space(14.0);

        let endpoint = format!("http://{}:{}/v1", prefs.server_host, prefs.server_port);
        let curl_snip = format!(
            "curl {endpoint}/chat/completions \\\n  -H \"Content-Type: application/json\" \\\n  -d '{{\"model\":\"local\",\"messages\":[{{\"role\":\"user\",\"content\":\"Hello\"}}]}}'"
        );
        let py_snip = format!(
            "from openai import OpenAI\nclient = OpenAI(base_url=\"{endpoint}\", api_key=\"local\")\nresp = client.chat.completions.create(model=\"local\", messages=[{{\"role\":\"user\",\"content\":\"Hello\"}}])\nprint(resp.choices[0].message.content)"
        );

        for (title, code) in [("cURL Example", curl_snip), ("Python OpenAI SDK", py_snip)] {
            theme::section_frame().show(&mut cols[0], |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(title)
                            .size(12.5)
                            .strong()
                            .color(theme::p().text_primary),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if icons::subtle_icon_button(
                            ui,
                            Icon::Copy,
                            14.0,
                            theme::p().text_muted,
                            "Copy",
                        )
                        .clicked()
                        {
                            ui.ctx().copy_text(code.clone());
                        }
                    });
                });
                ui.add_space(4.0);
                theme::input_frame().show(ui, |ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new(&code)
                                .monospace()
                                .size(11.5)
                                .color(theme::p().text_secondary),
                        )
                        .wrap()
                        .selectable(true),
                    );
                });
            });
            cols[0].add_space(6.0);
        }

        theme::section_frame().show(&mut cols[1], |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("llama-server Live Logs")
                        .size(13.0)
                        .strong()
                        .color(theme::p().text_primary),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if theme::outline_button(ui, "Clear").clicked() {
                        action = PageAction::ClearServerLogs;
                    }
                    if icons::subtle_icon_button(
                        ui,
                        Icon::Copy,
                        14.0,
                        theme::p().text_muted,
                        "Copy all logs",
                    )
                    .clicked()
                    {
                        ui.ctx().copy_text(logs.join("\n"));
                    }
                });
            });
            ui.separator();
            theme::input_frame().show(ui, |ui| {
                ScrollArea::vertical()
                    .id_salt("server_logs_scroll")
                    .stick_to_bottom(true)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for line in logs {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(line)
                                        .monospace()
                                        .size(11.5)
                                        .color(theme::p().text_secondary),
                                )
                                .wrap()
                                .selectable(true),
                            );
                        }
                    });
            });
        });
    });

    action
}

// ---------------------------------------------------------------------------
// Multi Model Page
// ---------------------------------------------------------------------------

pub fn render_multi_model(
    ui: &mut Ui,
    state: &mut PagesState,
    models: &[LocalModelInfo],
) -> PageAction {
    let mut action = PageAction::None;

    ui.add_space(4.0);
    ui.label(
        RichText::new("Multi Model Playground (Compare Side-by-Side)")
            .font(theme::display_font(20.0))
            .color(theme::p().heading_fg),
    );
    ui.label(
        RichText::new(
            "Run one prompt across two models sequentially and compare output quality + tokens/sec.",
        )
        .size(12.0)
        .color(theme::p().text_muted),
    );
    ui.separator();

    ui.columns(2, |cols| {
        for (idx, (label, path, resp, tps)) in [
            (
                "Model A",
                &mut state.multi_model_a_path,
                &state.multi_resp_a,
                state.multi_tps_a,
            ),
            (
                "Model B",
                &mut state.multi_model_b_path,
                &state.multi_resp_b,
                state.multi_tps_b,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            theme::section_frame().show(&mut cols[idx], |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(label)
                            .size(13.0)
                            .strong()
                            .color(theme::p().text_primary),
                    );
                    egui::ComboBox::from_id_salt(format!("multi_pick_{idx}"))
                        .width((ui.available_width() - 125.0).max(110.0))
                        .truncate()
                        .selected_text(
                            models
                                .iter()
                                .find(|m| m.path == *path)
                                .map(|m| m.display_name.as_str())
                                .unwrap_or("Select GGUF model..."),
                        )
                        .show_ui(ui, |ui| {
                            for m in models.iter().filter(|m| !m.is_mmproj && !m.is_embedding) {
                                ui.selectable_value(path, m.path.clone(), &m.display_name);
                            }
                        });
                    if let Some(t) = tps {
                        theme::pill_badge_bordered(
                            ui,
                            &format!("{t:.1} tok/s"),
                            theme::p().accent_green_bg,
                            theme::p().accent_green,
                            theme::p().accent_green,
                        );
                    }
                });
                ui.separator();
                theme::input_frame().show(ui, |ui| {
                    ScrollArea::vertical()
                        .id_salt(format!("multi_out_{idx}"))
                        .max_height((ui.available_height() - 140.0).max(160.0))
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(if resp.is_empty() {
                                        "Waiting for prompt..."
                                    } else {
                                        resp
                                    })
                                    .font(theme::prose_font(theme::chat_prose_size(), !resp.is_empty()))
                                    .color(if resp.is_empty() {
                                        theme::p().text_muted
                                    } else {
                                        theme::p().text_primary
                                    }),
                                )
                                .wrap()
                                .selectable(true),
                            );
                        });
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if icons::subtle_icon_button(
                        ui,
                        Icon::Copy,
                        14.0,
                        theme::p().text_muted,
                        "Copy output",
                    )
                    .clicked()
                    {
                        ui.ctx().copy_text(resp.clone());
                    }
                });
            });
        }
    });

    ui.add_space(8.0);
    ui.horizontal(|ui| {
        ui.add_sized(
            [(ui.available_width() - 140.0).max(200.0), 36.0],
            TextEdit::multiline(&mut state.multi_prompt)
                .hint_text("Prompt to compare across Model A and Model B...")
                .desired_rows(2),
        );
        let can_run = !state.multi_running
            && !state.multi_prompt.trim().is_empty()
            && !state.multi_model_a_path.is_empty()
            && !state.multi_model_b_path.is_empty();
        if ui
            .add_enabled(
                can_run,
                egui::Button::new(
                    RichText::new(if state.multi_running {
                        "Running..."
                    } else {
                        "Compare Both"
                    })
                    .color(theme::p().text_on_accent),
                )
                .fill(theme::p().accent_blue)
                .stroke(Stroke::new(1.0, theme::p().accent_blue_hover))
                .corner_radius(5.0)
                .min_size(vec2(128.0, 36.0)),
            )
            .clicked()
        {
            action = PageAction::RunMultiModelCompare;
        }
    });

    action
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_yaml_frontmatter_cleanly() {
        let raw = "---\nbase_model: meta-llama/Llama-3.1-8B\nquantized_by: bartowski\ntags:\n- merge\n- gguf\n---\n\n# Heading\nHello **world**!";
        let (fm, body) = split_readme_frontmatter(raw);
        assert_eq!(fm.len(), 3);
        assert_eq!(fm[0], ("base_model".into(), "meta-llama/Llama-3.1-8B".into()));
        assert_eq!(fm[1], ("quantized_by".into(), "bartowski".into()));
        assert_eq!(fm[2], ("tags".into(), "merge, gguf".into()));
        assert!(body.starts_with("# Heading"));

        let (empty_fm, plain) = split_readme_frontmatter("# Just Markdown\nBody");
        assert!(empty_fm.is_empty());
        assert_eq!(plain, "# Just Markdown\nBody");
    }

    #[test]
    fn formats_hf_dates_with_relative_days() {
        let s = format_hf_date("2024-08-22T14:32:00.000Z");
        assert!(s.starts_with("August 22, 2024 ("));
        assert!(s.ends_with(")"));
        assert_eq!(format_hf_date(""), "");
    }

    #[test]
    fn wireframe_wordmark_table_builds_valid_segments() {
        let table = wireframe_wordmark_table();
        assert_eq!(table.len(), 11);
        for (_, _, segs) in table {
            assert!(!segs.is_empty());
            for &(x0, y0, x1, y1) in segs {
                assert!((0.0..=1.0).contains(&x0));
                assert!((0.0..=1.0).contains(&y0));
                assert!((0.0..=1.0).contains(&x1));
                assert!((0.0..=1.0).contains(&y1));
            }
        }
    }
}
