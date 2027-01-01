use crate::icons::{self, Icon};
use crate::theme;
use crate::types::OutputRenderMode;
use egui::{FontId, Frame, Margin, RichText, ScrollArea, Stroke, Ui, WidgetText};
use pulldown_cmark::{BlockQuoteKind, CodeBlockKind, Event, Options, Parser, Tag, TagEnd};
use std::ops::Range;
use std::sync::Arc;

#[derive(Clone, Debug)]
struct LinkSpan {
    char_range: Range<usize>,
    url: String,
}

struct ProseBlock {
    job: egui::text::LayoutJob,
    char_len: usize,
    links: Vec<LinkSpan>,
    prefer_serif: bool,
}

impl ProseBlock {
    fn new(max_width: f32, rtl: bool, prefer_serif: bool) -> Self {
        let mut job = egui::text::LayoutJob::default();
        job.wrap.max_width = max_width;
        if rtl {
            job.halign = egui::Align::RIGHT;
        }
        Self {
            job,
            char_len: 0,
            links: Vec::new(),
            prefer_serif,
        }
    }

    fn is_empty(&self) -> bool {
        self.job.text.is_empty()
    }

    fn append_formatted(
        &mut self,
        text: &str,
        style: InlineStyle,
    ) {
        if text.is_empty() {
            return;
        }
        let base = theme::chat_prose_size();
        let size = match style.heading {
            1 => base + 5.0,
            2 => base + 2.5,
            3 => base + 1.0,
            4..=6 => base,
            _ => base,
        };
        let is_link = style.link_url.is_some();
        let p = theme::p();
        let color = if is_link {
            p.accent_blue_pill_fg
        } else if style.mono {
            p.code_fg
        } else if style.bold || style.heading > 0 {
            p.heading_fg
        } else if style.quote {
            p.text_secondary
        } else {
            p.text_primary
        };

        let (font_id, use_synthetic_slant) = if style.mono {
            (
                FontId::monospace((base * 0.78).round().max(11.5)),
                false,
            )
        } else if style.heading > 0 {
            (theme::display_font(size), false)
        } else if style.italic && theme::is_orchord_theme() {
            let fam = if self.prefer_serif {
                theme::reading_italic_family()
            } else {
                theme::ui_italic_family()
            };
            // Real italic static font registered per family; never apply synthetic slant.
            (FontId::new(size, fam), false)
        } else if self.prefer_serif && theme::has_reading_serif() {
            let fam = theme::reading_serif_family();
            (FontId::new(size, fam), style.italic && theme::is_claude_theme())
        } else {
            (
                FontId::proportional(size),
                style.italic && theme::is_classic_theme(),
            )
        };

        let mut fmt = egui::TextFormat {
            font_id,
            line_height: if style.heading == 0 {
                Some(theme::chat_line_height())
            } else {
                None
            },
            color,
            italics: use_synthetic_slant,
            ..Default::default()
        };
        if style.mono {
            fmt.background = p.code_bg;
        }
        if is_link {
            fmt.underline = Stroke::new(1.0, theme::p().accent_blue_pill_fg);
        }
        if style.strikethrough {
            fmt.strikethrough = Stroke::new(1.0, color);
        }

        // Preserve leading and trailing whitespace verbatim across span transitions.
        self.job.append(text, 0.0, fmt);
        self.char_len += text.chars().count();
    }

    fn ensure_trailing_newlines(&mut self, count: usize) {
        let existing = self
            .job
            .text
            .chars()
            .rev()
            .take_while(|&c| c == '\n')
            .count();
        if existing < count && !self.job.text.is_empty() {
            let needed = "\n".repeat(count - existing);
            self.append_formatted(&needed, InlineStyle::default());
        }
    }

    fn finalize(mut self) -> Option<FinalizedProse> {
        while self.job.text.ends_with('\n') {
            self.job.text.pop();
            self.char_len = self.char_len.saturating_sub(1);
        }
        if self.job.text.is_empty() {
            return None;
        }
        let byte_len = egui::text::ByteIndex(self.job.text.len());
        self.job.sections.retain_mut(|sec| {
            sec.byte_range.start = sec.byte_range.start.min(byte_len);
            sec.byte_range.end = sec.byte_range.end.min(byte_len);
            sec.byte_range.start < sec.byte_range.end
        });
        let max_chars = self.char_len;
        self.links.retain_mut(|l| {
            l.char_range.start = l.char_range.start.min(max_chars);
            l.char_range.end = l.char_range.end.min(max_chars);
            l.char_range.start < l.char_range.end && !l.url.is_empty()
        });
        Some(FinalizedProse {
            job: self.job,
            links: self.links,
        })
    }
}

#[derive(Clone)]
struct FinalizedProse {
    job: egui::text::LayoutJob,
    links: Vec<LinkSpan>,
}

#[derive(Clone, Copy, Default)]
struct InlineStyle<'a> {
    bold: bool,
    italic: bool,
    strikethrough: bool,
    heading: u8,
    quote: bool,
    mono: bool,
    link_url: Option<&'a str>,
}

#[derive(Clone)]
enum MdElement {
    Prose(FinalizedProse),
    Code { lang: String, code: String },
    Metadata(String),
    Table { headers: Vec<FinalizedProse>, rows: Vec<Vec<FinalizedProse>> },
    Rule,
}

fn append_text_with_autolinks(prose: &mut ProseBlock, text: &str, style: InlineStyle<'_>) {
    if style.link_url.is_some() || style.mono {
        prose.append_formatted(text, style);
        return;
    }

    let mut rest = text;
    while let Some(idx) = find_next_url_start(rest) {
        if idx > 0 {
            prose.append_formatted(&rest[..idx], style);
        }
        let after = &rest[idx..];
        let raw_end = after
            .find(|c: char| c.is_whitespace() || matches!(c, '<' | '>' | '"' | '\''))
            .unwrap_or(after.len());
        let mut url_slice = &after[..raw_end];
        while let Some(last) = url_slice.chars().last() {
            if matches!(last, '.' | ',' | ';' | ':' | '!' | '?') {
                url_slice = &url_slice[..url_slice.len() - last.len_utf8()];
            } else if last == ')'
                && url_slice.matches(')').count() > url_slice.matches('(').count()
            {
                url_slice = &url_slice[..url_slice.len() - 1];
            } else {
                break;
            }
        }

        if url_slice.len() > "https://".len() {
            let start_char = prose.char_len;
            let mut link_style = style;
            link_style.link_url = Some(url_slice);
            prose.append_formatted(url_slice, link_style);
            let end_char = prose.char_len;
            prose.links.push(LinkSpan {
                char_range: start_char..end_char,
                url: url_slice.to_string(),
            });
            rest = &after[url_slice.len()..];
        } else {
            let step = "http://".len().min(after.len());
            prose.append_formatted(&after[..step], style);
            rest = &after[step..];
        }
    }
    if !rest.is_empty() {
        prose.append_formatted(rest, style);
    }
}

fn find_next_url_start(s: &str) -> Option<usize> {
    let h1 = s.find("https://");
    let h2 = s.find("http://");
    match (h1, h2) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

#[allow(dead_code)]
fn parse_markdown_elements(md: &str, max_width: f32, rtl: bool) -> Vec<MdElement> {
    parse_markdown_elements_styled(md, max_width, rtl, false)
}

fn parse_markdown_elements_styled(
    md: &str,
    max_width: f32,
    rtl: bool,
    prefer_serif: bool,
) -> Vec<MdElement> {
    let opts = Options::ENABLE_TABLES
        | Options::ENABLE_STRIKETHROUGH
        | Options::ENABLE_TASKLISTS
        | Options::ENABLE_YAML_STYLE_METADATA_BLOCKS
        | Options::ENABLE_GFM;
    let parser = Parser::new_ext(md, opts);

    let mut elements = Vec::new();
    let mut prose = ProseBlock::new(max_width, rtl, prefer_serif);

    let mut bold_depth: usize = 0;
    let mut italic_depth: usize = 0;
    let mut strikethrough = false;
    let mut heading: u8 = 0;
    let mut quote_depth: usize = 0;
    let mut list_stack: Vec<Option<u64>> = Vec::new();
    let mut link_stack: Vec<(usize, String)> = Vec::new();
    let mut in_image = false;

    let mut in_code_block = false;
    let mut code_lang = String::new();
    let mut code_buf = String::new();

    let mut in_metadata = false;
    let mut metadata_buf = String::new();

    let mut in_table = false;
    let mut in_table_head = false;
    let mut table_headers: Vec<FinalizedProse> = Vec::new();
    let mut table_rows: Vec<Vec<FinalizedProse>> = Vec::new();
    let mut current_row: Vec<FinalizedProse> = Vec::new();
    let mut cell_prose = ProseBlock::new(260.0, rtl, prefer_serif);
    let mut in_table_cell = false;

    let flush_prose = |prose: &mut ProseBlock, elements: &mut Vec<MdElement>| {
        let finished = std::mem::replace(prose, ProseBlock::new(max_width, rtl, prefer_serif));
        if let Some(p) = finished.finalize() {
            elements.push(MdElement::Prose(p));
        }
    };

    for ev in parser {
        match ev {
            Event::Start(tag) => match tag {
                Tag::MetadataBlock(_) => {
                    flush_prose(&mut prose, &mut elements);
                    in_metadata = true;
                    metadata_buf.clear();
                }
                Tag::CodeBlock(kind) => {
                    flush_prose(&mut prose, &mut elements);
                    in_code_block = true;
                    code_lang = match kind {
                        CodeBlockKind::Fenced(lang) => lang.trim().to_string(),
                        CodeBlockKind::Indented => String::new(),
                    };
                    code_buf.clear();
                }
                Tag::Table(_) => {
                    flush_prose(&mut prose, &mut elements);
                    in_table = true;
                    table_headers.clear();
                    table_rows.clear();
                }
                Tag::TableHead => {
                    in_table_head = true;
                    current_row.clear();
                }
                Tag::TableRow => {
                    current_row.clear();
                }
                Tag::TableCell => {
                    in_table_cell = true;
                    cell_prose = ProseBlock::new(260.0, rtl, prefer_serif);
                }
                Tag::Heading { level, .. } => {
                    if !prose.is_empty() {
                        flush_prose(&mut prose, &mut elements);
                    }
                    heading = level as u8;
                }
                Tag::Paragraph => {
                    if !in_table_cell
                        && list_stack.is_empty()
                        && quote_depth == 0
                        && !prose.is_empty()
                    {
                        flush_prose(&mut prose, &mut elements);
                    }
                }
                Tag::BlockQuote(kind) => {
                    if !prose.is_empty() {
                        prose.ensure_trailing_newlines(if quote_depth == 0 { 2 } else { 1 });
                    }
                    quote_depth += 1;
                    let prefix = "| ".repeat(quote_depth);
                    prose.append_formatted(
                        &prefix,
                        InlineStyle {
                            quote: true,
                            ..Default::default()
                        },
                    );
                    if let Some(k) = kind {
                        let tag_lbl = match k {
                            BlockQuoteKind::Note => "Note: ",
                            BlockQuoteKind::Tip => "Tip: ",
                            BlockQuoteKind::Important => "Important: ",
                            BlockQuoteKind::Warning => "Warning: ",
                            BlockQuoteKind::Caution => "Caution: ",
                        };
                        prose.append_formatted(
                            tag_lbl,
                            InlineStyle {
                                bold: true,
                                quote: true,
                                ..Default::default()
                            },
                        );
                    }
                }
                Tag::List(start_num) => {
                    if !prose.is_empty() {
                        prose.ensure_trailing_newlines(if list_stack.is_empty() { 2 } else { 1 });
                    }
                    list_stack.push(start_num);
                }
                Tag::Item => {
                    if !prose.is_empty() {
                        prose.ensure_trailing_newlines(1);
                    }
                    let indent = "  ".repeat(list_stack.len().saturating_sub(1));
                    let marker = match list_stack.last_mut() {
                        Some(Some(num)) => {
                            let m = format!("{indent}{num}. ");
                            *num += 1;
                            m
                        }
                        _ => format!("{indent}• "),
                    };
                    prose.append_formatted(
                        &marker,
                        InlineStyle {
                            bold: true,
                            ..Default::default()
                        },
                    );
                }
                Tag::Strong => bold_depth += 1,
                Tag::Emphasis => italic_depth += 1,
                Tag::Strikethrough => strikethrough = true,
                Tag::Link { dest_url, .. } => {
                    let target = if in_table_cell { &cell_prose } else { &prose };
                    link_stack.push((target.char_len, dest_url.to_string()));
                }
                Tag::Image { .. } => {
                    in_image = true;
                }
                _ => {}
            },
            Event::End(tag) => match tag {
                TagEnd::MetadataBlock(_) => {
                    in_metadata = false;
                    let meta = std::mem::take(&mut metadata_buf);
                    if !meta.trim().is_empty() {
                        elements.push(MdElement::Metadata(meta));
                    }
                }
                TagEnd::CodeBlock => {
                    in_code_block = false;
                    elements.push(MdElement::Code {
                        lang: std::mem::take(&mut code_lang),
                        code: std::mem::take(&mut code_buf),
                    });
                }
                TagEnd::Table => {
                    in_table = false;
                    elements.push(MdElement::Table {
                        headers: std::mem::take(&mut table_headers),
                        rows: std::mem::take(&mut table_rows),
                    });
                }
                TagEnd::TableHead => {
                    in_table_head = false;
                    table_headers = std::mem::take(&mut current_row);
                }
                TagEnd::TableRow => {
                    if !current_row.is_empty() {
                        table_rows.push(std::mem::take(&mut current_row));
                    }
                }
                TagEnd::TableCell => {
                    in_table_cell = false;
                    let finalized = std::mem::replace(
                        &mut cell_prose,
                        ProseBlock::new(260.0, rtl, prefer_serif),
                    )
                    .finalize()
                    .unwrap_or_else(|| {
                        let mut empty = ProseBlock::new(260.0, rtl, prefer_serif);
                        empty.append_formatted("", InlineStyle::default());
                        FinalizedProse {
                            job: empty.job,
                            links: Vec::new(),
                        }
                    });
                    current_row.push(finalized);
                }
                TagEnd::Heading(_) => {
                    heading = 0;
                    flush_prose(&mut prose, &mut elements);
                }
                TagEnd::Paragraph => {
                    if !in_table_cell {
                        if list_stack.is_empty() && quote_depth == 0 {
                            flush_prose(&mut prose, &mut elements);
                        } else {
                            prose.ensure_trailing_newlines(1);
                        }
                    }
                }
                TagEnd::BlockQuote(_) => {
                    quote_depth = quote_depth.saturating_sub(1);
                    if quote_depth == 0 {
                        flush_prose(&mut prose, &mut elements);
                    } else {
                        prose.ensure_trailing_newlines(1);
                    }
                }
                TagEnd::List(_) => {
                    list_stack.pop();
                    if list_stack.is_empty() {
                        flush_prose(&mut prose, &mut elements);
                    }
                }
                TagEnd::Item => {
                    prose.ensure_trailing_newlines(1);
                }
                TagEnd::Strong => bold_depth = bold_depth.saturating_sub(1),
                TagEnd::Emphasis => italic_depth = italic_depth.saturating_sub(1),
                TagEnd::Strikethrough => strikethrough = false,
                TagEnd::Link => {
                    if let Some((start_char, url)) = link_stack.pop() {
                        let target = if in_table_cell {
                            &mut cell_prose
                        } else {
                            &mut prose
                        };
                        if target.char_len == start_char && !url.is_empty() {
                            // Link had no visible text (e.g. badge image without alt); show compact URL
                            let style = InlineStyle {
                                bold: bold_depth > 0,
                                italic: italic_depth > 0,
                                strikethrough,
                                heading,
                                quote: quote_depth > 0,
                                mono: false,
                                link_url: Some(&url),
                            };
                            target.append_formatted(&url, style);
                        }
                        if target.char_len > start_char && !url.is_empty() {
                            target.links.push(LinkSpan {
                                char_range: start_char..target.char_len,
                                url,
                            });
                        }
                    }
                }
                TagEnd::Image => {
                    in_image = false;
                }
                _ => {}
            },
            Event::Text(t) => {
                if in_metadata {
                    metadata_buf.push_str(&t);
                } else if in_code_block {
                    code_buf.push_str(&t);
                } else {
                    if in_image && t.trim().is_empty() {
                        continue;
                    }
                    let active_url = link_stack.last().map(|(_, u)| u.as_str());
                    let style = InlineStyle {
                        bold: (bold_depth > 0) || (in_table_cell && in_table_head),
                        italic: italic_depth > 0,
                        strikethrough,
                        heading,
                        quote: quote_depth > 0,
                        mono: false,
                        link_url: active_url,
                    };
                    if in_table_cell {
                        append_text_with_autolinks(&mut cell_prose, &t, style);
                    } else {
                        append_text_with_autolinks(&mut prose, &t, style);
                    }
                }
            }
            Event::Code(c) => {
                let active_url = link_stack.last().map(|(_, u)| u.as_str());
                let style = InlineStyle {
                    bold: (bold_depth > 0) || (in_table_cell && in_table_head),
                    italic: italic_depth > 0,
                    strikethrough,
                    heading,
                    quote: quote_depth > 0,
                    mono: true,
                    link_url: active_url,
                };
                let target = if in_table_cell {
                    &mut cell_prose
                } else {
                    &mut prose
                };
                target.append_formatted(&c, style);
            }
            Event::TaskListMarker(checked) => {
                let marker = if checked { "[x] " } else { "[ ] " };
                prose.append_formatted(
                    marker,
                    InlineStyle {
                        mono: true,
                        ..Default::default()
                    },
                );
            }
            Event::SoftBreak => {
                if in_metadata {
                    metadata_buf.push('\n');
                } else if in_code_block {
                    code_buf.push('\n');
                } else if in_table_cell {
                    cell_prose.append_formatted(" ", InlineStyle::default());
                } else {
                    let active_url = link_stack.last().map(|(_, u)| u.as_str());
                    prose.append_formatted(
                        " ",
                        InlineStyle {
                            bold: bold_depth > 0,
                            italic: italic_depth > 0,
                            strikethrough,
                            heading,
                            quote: quote_depth > 0,
                            mono: false,
                            link_url: active_url,
                        },
                    );
                }
            }
            Event::HardBreak => {
                if in_metadata {
                    metadata_buf.push('\n');
                } else if in_code_block {
                    code_buf.push('\n');
                } else if in_table_cell {
                    cell_prose.append_formatted(" ", InlineStyle::default());
                } else {
                    prose.append_formatted("\n", InlineStyle::default());
                    if quote_depth > 0 {
                        let prefix = "| ".repeat(quote_depth);
                        prose.append_formatted(
                            &prefix,
                            InlineStyle {
                                quote: true,
                                ..Default::default()
                            },
                        );
                    }
                }
            }
            Event::Rule => {
                if !in_metadata && !in_table {
                    flush_prose(&mut prose, &mut elements);
                    elements.push(MdElement::Rule);
                }
            }
            _ => {}
        }
    }

    if in_code_block {
        elements.push(MdElement::Code {
            lang: code_lang,
            code: code_buf,
        });
    } else if in_metadata && !metadata_buf.trim().is_empty() {
        elements.push(MdElement::Metadata(metadata_buf));
    } else if in_table {
        elements.push(MdElement::Table {
            headers: table_headers,
            rows: table_rows,
        });
    } else {
        flush_prose(&mut prose, &mut elements);
    }

    elements
}

fn is_safe_external_url(url: &str) -> bool {
    let lower = url.trim().to_ascii_lowercase();
    lower.starts_with("https://") || lower.starts_with("http://") || lower.starts_with("mailto:")
}

fn find_link_at_pos<'a>(
    galley: &egui::Galley,
    links: &'a [LinkSpan],
    local: egui::Vec2,
) -> Option<&'a str> {
    let mut row_char_start = 0usize;
    for placed_row in &galley.rows {
        let row_rect = placed_row.rect();
        let glyph_len = placed_row.row.glyphs.len();
        let row_char_end = row_char_start + glyph_len;

        if row_rect.top() <= local.y && local.y <= row_rect.bottom() {
            for link in links {
                if link.char_range.end <= row_char_start || link.char_range.start >= row_char_end {
                    continue;
                }
                let col_start = link.char_range.start.saturating_sub(row_char_start);
                let col_end = (link.char_range.end - row_char_start).min(glyph_len);
                if col_start >= col_end {
                    continue;
                }
                let x0 = placed_row.pos.x
                    + placed_row
                        .row
                        .x_offset(egui::epaint::text::CharIndex(col_start));
                let x1 = placed_row.pos.x
                    + placed_row
                        .row
                        .x_offset(egui::epaint::text::CharIndex(col_end));
                let (min_x, max_x) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
                if min_x <= local.x && local.x <= max_x {
                    return Some(link.url.as_str());
                }
            }
        }

        row_char_start += placed_row.char_count_including_newline().0;
    }
    None
}

fn render_prose_block(ui: &mut Ui, prose: FinalizedProse) {
    if prose.job.text.is_empty() {
        return;
    }
    if prose.links.is_empty() {
        ui.add(egui::Label::new(prose.job).selectable(true));
        return;
    }

    let galley = ui.fonts_mut(|f| f.layout_job(prose.job));
    let halign = galley.job.halign;
    let resp = ui.add(
        egui::Label::new(WidgetText::Galley(Arc::clone(&galley))).selectable(true),
    );
    let galley_pos = match halign {
        egui::Align::LEFT => resp.rect.left_top(),
        egui::Align::Center => resp.rect.center_top(),
        egui::Align::RIGHT => resp.rect.right_top(),
    };
    let pointer_pos = resp
        .hover_pos()
        .or_else(|| ui.ctx().pointer_interact_pos());
    let hovered_url = pointer_pos.and_then(|pos| {
        if resp.rect.contains(pos) {
            find_link_at_pos(&galley, &prose.links, pos - galley_pos)
        } else {
            None
        }
    });

    if let Some(url) = hovered_url {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        let url_owned = url.to_string();
        if resp.clicked() && is_safe_external_url(&url_owned) {
            ui.ctx().open_url(egui::OpenUrl::new_tab(&url_owned));
        }
        resp.on_hover_text(url_owned);
    }
}

fn render_code_block(ui: &mut Ui, lang: &str, code: &str, max_w: f32, id_salt: &str) {
    Frame::new()
        .fill(theme::p().bg_input)
        .stroke(Stroke::new(1.0, theme::p().border))
        .corner_radius(6.0)
        .inner_margin(8.0)
        .show(ui, |ui| {
            let code_inner_w = (max_w - 16.0).max(40.0);
            ui.set_width(code_inner_w);
            ui.set_max_width(code_inner_w);
            ui.horizontal(|ui| {
                ui.set_max_width(code_inner_w);
                let label = if lang.is_empty() { "code" } else { lang };
                ui.label(
                    RichText::new(label)
                        .size(11.0)
                        .color(theme::p().text_muted)
                        .monospace(),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if icons::subtle_icon_button(
                        ui,
                        Icon::Copy,
                        14.0,
                        theme::p().text_muted,
                        "Copy code block",
                    )
                    .clicked()
                    {
                        ui.ctx().copy_text(code.to_string());
                    }
                });
            });
            ui.separator();
            ScrollArea::horizontal()
                .id_salt(id_salt)
                .max_width(code_inner_w)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new(code.trim_end())
                                .font(FontId::monospace(12.5))
                                .color(theme::p().text_primary),
                        )
                        .extend()
                        .selectable(true),
                    );
                });
        });
}

fn render_metadata_block(ui: &mut Ui, yaml: &str, max_w: f32) {
    let lines: Vec<(&str, &str)> = yaml
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('-') {
                return None;
            }
            let (k, v) = trimmed.split_once(':')?;
            let val = v.trim();
            if val.is_empty() {
                None
            } else {
                Some((k.trim(), val))
            }
        })
        .collect();

    Frame::new()
        .fill(theme::p().bg_main)
        .stroke(Stroke::new(1.0, theme::p().border_subtle))
        .corner_radius(5.0)
        .inner_margin(Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.set_max_width((max_w - 20.0).max(40.0));
            if lines.is_empty() {
                ui.add(
                    egui::Label::new(
                        RichText::new(yaml.trim())
                            .monospace()
                            .size(11.5)
                            .color(theme::p().text_muted),
                    )
                    .wrap()
                    .selectable(true),
                );
            } else {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                    for (k, v) in lines.into_iter().take(12) {
                        theme::kv_pill_badge(
                            ui,
                            k,
                            v,
                            theme::p().bg_panel,
                            theme::p().border_subtle,
                            theme::p().text_muted,
                            theme::p().text_secondary,
                        );
                    }
                });
            }
        });
}

fn render_table_block(
    ui: &mut Ui,
    headers: Vec<FinalizedProse>,
    rows: Vec<Vec<FinalizedProse>>,
    max_w: f32,
    id_salt: &str,
) {
    Frame::new()
        .fill(theme::p().bg_main)
        .stroke(Stroke::new(1.0, theme::p().border_subtle))
        .corner_radius(5.0)
        .inner_margin(8.0)
        .show(ui, |ui| {
            let inner_w = (max_w - 16.0).max(40.0);
            ui.set_max_width(inner_w);
            ScrollArea::horizontal()
                .id_salt(id_salt)
                .max_width(inner_w)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    egui::Grid::new(format!("{id_salt}_grid"))
                        .striped(true)
                        .spacing([12.0, 6.0])
                        .show(ui, |ui| {
                            if !headers.is_empty() {
                                for cell in headers {
                                    render_prose_block(ui, cell);
                                }
                                ui.end_row();
                            }
                            for row in rows {
                                for cell in row {
                                    render_prose_block(ui, cell);
                                }
                                ui.end_row();
                            }
                        });
                });
        });
}

#[allow(dead_code)]
fn apply_serif_sections(_prose: &mut FinalizedProse, _serif_family: egui::FontFamily) {
    // Styles and font families (reading / reading-italic) are applied per span during assembly.
}

#[allow(dead_code)]
pub fn render_message_body(
    ui: &mut Ui,
    text: &str,
    mode: OutputRenderMode,
    rtl: bool,
    id_salt: &str,
) {
    render_message_body_styled(ui, text, mode, rtl, id_salt, false);
}

pub fn render_message_body_styled(
    ui: &mut Ui,
    text: &str,
    mode: OutputRenderMode,
    rtl: bool,
    id_salt: &str,
    prefer_serif: bool,
) {
    let max_w = ui.available_width().max(40.0);
    ui.set_max_width(max_w);
    let para_gap = theme::chat_prose_size() * 0.6;

    match mode {
        OutputRenderMode::Plaintext => {
            let paras: Vec<&str> = text.split("\n\n").collect();
            let total = paras.len();
            let font_id = theme::prose_font(theme::chat_prose_size(), prefer_serif);
            let lh = theme::chat_line_height();
            let color = theme::p().text_primary;
            for (idx, para) in paras.into_iter().enumerate() {
                let mut job = egui::text::LayoutJob::default();
                job.wrap.max_width = max_w;
                if rtl {
                    job.halign = egui::Align::RIGHT;
                }
                job.append(
                    para,
                    0.0,
                    egui::TextFormat {
                        font_id: font_id.clone(),
                        line_height: Some(lh),
                        color,
                        ..Default::default()
                    },
                );
                ui.add(egui::Label::new(job).selectable(true));
                if idx + 1 < total {
                    ui.add_space(para_gap);
                }
            }
        }
        OutputRenderMode::Monospace => {
            let mut job = egui::text::LayoutJob::default();
            job.wrap.max_width = max_w;
            if rtl {
                job.halign = egui::Align::RIGHT;
            }
            job.append(
                text,
                0.0,
                egui::TextFormat {
                    font_id: FontId::monospace((theme::chat_prose_size() * 0.78).round().max(11.5)),
                    line_height: Some(theme::chat_line_height()),
                    color: theme::p().text_primary,
                    ..Default::default()
                },
            );
            ui.add(egui::Label::new(job).selectable(true));
        }
        OutputRenderMode::Markdown => {
            let elements = parse_markdown_cached(text, max_w, rtl, prefer_serif);
            let total = elements.len();
            for (idx, el) in elements.iter().enumerate() {
                let has_next = idx + 1 < total;
                match el {
                    MdElement::Prose(prose) => {
                        render_prose_block(ui, prose.clone());
                        if has_next {
                            ui.add_space(para_gap);
                        }
                    }
                    MdElement::Code { lang, code } => {
                        render_code_block(
                            ui,
                            lang,
                            code,
                            max_w,
                            &format!("{id_salt}_code_{idx}"),
                        );
                        if has_next {
                            ui.add_space(para_gap);
                        }
                    }
                    MdElement::Metadata(yaml) => {
                        render_metadata_block(ui, yaml, max_w);
                        if has_next {
                            ui.add_space(para_gap);
                        }
                    }
                    MdElement::Table { headers, rows } => {
                        render_table_block(
                            ui,
                            headers.clone(),
                            rows.clone(),
                            max_w,
                            &format!("{id_salt}_tbl_{idx}"),
                        );
                        if has_next {
                            ui.add_space(para_gap);
                        }
                    }
                    MdElement::Rule => {
                        ui.add_space(2.0);
                        let y = ui.cursor().top();
                        let left = ui.available_rect_before_wrap().left();
                        ui.painter().hline(
                            egui::Rangef::new(left, left + max_w),
                            y,
                            Stroke::new(1.0, theme::p().border),
                        );
                        if has_next {
                            ui.add_space(para_gap);
                        }
                    }
                }
            }
        }
    }
}

fn parse_markdown_cached(
    text: &str,
    max_width: f32,
    rtl: bool,
    prefer_serif: bool,
) -> std::sync::Arc<Vec<MdElement>> {
    use std::cell::RefCell;
    use std::collections::{HashMap, VecDeque};
    use std::hash::{Hash, Hasher};
    use std::sync::Arc;

    const MAX_ENTRIES: usize = 512;
    struct CacheState {
        map: HashMap<u64, (String, u32, u8, u32, u32, bool, bool, Arc<Vec<MdElement>>)>,
        order: VecDeque<u64>,
    }
    thread_local! {
        static MD_CACHE: RefCell<CacheState> = RefCell::new(CacheState {
            map: HashMap::with_capacity(MAX_ENTRIES),
            order: VecDeque::with_capacity(MAX_ENTRIES),
        });
    }

    let width_q = (max_width * 2.0).round() as u32;
    let theme_code = theme::active_theme() as u8;
    let size_bits = theme::chat_prose_size().to_bits();
    let lh_bits = theme::chat_line_height().to_bits();

    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut hasher);
    width_q.hash(&mut hasher);
    theme_code.hash(&mut hasher);
    size_bits.hash(&mut hasher);
    lh_bits.hash(&mut hasher);
    rtl.hash(&mut hasher);
    prefer_serif.hash(&mut hasher);
    let key = hasher.finish();

    let cached = MD_CACHE.with(|cell| {
        let state = cell.borrow();
        state.map.get(&key).and_then(|entry| {
            if entry.0 == text
                && entry.1 == width_q
                && entry.2 == theme_code
                && entry.3 == size_bits
                && entry.4 == lh_bits
                && entry.5 == rtl
                && entry.6 == prefer_serif
            {
                Some(Arc::clone(&entry.7))
            } else {
                None
            }
        })
    });
    if let Some(hit) = cached {
        return hit;
    }

    let parsed = Arc::new(parse_markdown_elements_styled(text, max_width, rtl, prefer_serif));
    MD_CACHE.with(|cell| {
        let mut state = cell.borrow_mut();
        if state.map.len() >= MAX_ENTRIES
            && let Some(old_k) = state.order.pop_front()
        {
            state.map.remove(&old_k);
        }
        state.order.push_back(key);
        state.map.insert(
            key,
            (
                text.to_string(),
                width_q,
                theme_code,
                size_bits,
                lh_bits,
                rtl,
                prefer_serif,
                Arc::clone(&parsed),
            ),
        );
    });
    parsed
}

#[cfg(test)]
fn build_markdown_job(md: &str, max_width: f32, rtl: bool) -> egui::text::LayoutJob {
    for el in parse_markdown_elements_styled(md, max_width, rtl, false) {
        if let MdElement::Prose(p) = el {
            return p.job;
        }
    }
    egui::text::LayoutJob::default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::epaint::text::ByteRangeExt;

    #[test]
    fn layout_job_sections_stay_in_bounds() {
        let md = "Hello **world**!\n\nSecond paragraph with `code`.\n\n- item 1\n- item 2\n";
        let elements = parse_markdown_elements_styled(md, 400.0, false, true);
        let jobs: Vec<_> = elements
            .into_iter()
            .filter_map(|e| match e {
                MdElement::Prose(p) => Some(p.job),
                _ => None,
            })
            .collect();
        assert_eq!(jobs.len(), 3, "expected one LayoutJob per paragraph/list block");
        assert_eq!(jobs[0].text, "Hello world!");
        assert_eq!(jobs[1].text, "Second paragraph with code.");
        for job in &jobs {
            assert!(!job.text.ends_with('\n'));
            for sec in &job.sections {
                assert!(sec.byte_range.start <= sec.byte_range.end);
                assert!(sec.byte_range.end <= egui::text::ByteIndex(job.text.len()));
                let _ = &job.text[sec.byte_range.start.0..sec.byte_range.end.0];
            }
        }
    }

    #[test]
    fn parses_links_ordered_lists_and_yaml_frontmatter() {
        let md = "---\nlicense: apache-2.0\nbase_model: foo/bar\n---\n\n# Title\n\n1. First [Repo](https://huggingface.co/foo/bar)\n2. Second https://example.com/docs\n\n```rust\nfn x() {}\n```\n";
        let elements = parse_markdown_elements(md, 500.0, false);
        assert!(matches!(elements.first(), Some(MdElement::Metadata(_))));
        let prose = elements
            .iter()
            .filter_map(|e| match e {
                MdElement::Prose(p) => Some(p),
                _ => None,
            })
            .nth(1)
            .expect("expected list prose block after heading");
        assert!(prose.job.text.contains("1. First Repo"));
        assert!(prose.job.text.contains("2. Second https://example.com/docs"));
        assert_eq!(prose.links.len(), 2);
        assert_eq!(prose.links[0].url, "https://huggingface.co/foo/bar");
        assert_eq!(prose.links[1].url, "https://example.com/docs");
        assert!(matches!(elements.last(), Some(MdElement::Code { lang, .. }) if lang == "rust"));
    }

    #[test]
    fn serif_reply_keeps_inline_code_monospace_and_real_italic_family() {
        let _guard = theme::theme_test_guard();
        let ctx = egui::Context::default();
        theme::apply_theme(&ctx, crate::types::AppTheme::OrchordMidnight);
        let mut elements =
            parse_markdown_elements_styled("Reply with *italic* **serif** and `mono_code`.", 400.0, false, true);
        let Some(MdElement::Prose(prose)) = elements.pop() else {
            panic!("expected prose block");
        };
        assert_eq!(prose.job.text, "Reply with italic serif and mono_code.");
        assert!(prose
            .job
            .sections
            .iter()
            .any(|s| s.format.font_id.family == theme::reading_serif_family()));
        assert!(prose
            .job
            .sections
            .iter()
            .any(|s| s.format.font_id.family == theme::reading_italic_family() && !s.format.italics));
        assert!(prose
            .job
            .sections
            .iter()
            .any(|s| s.format.font_id.family == egui::FontFamily::Monospace));
    }

    #[test]
    fn regression_italic_followed_by_roman_preserves_space() {
        let _guard = theme::theme_test_guard();
        let ctx = egui::Context::default();
        theme::apply_theme(&ctx, crate::types::AppTheme::OrchordLight);
        for md in ["*fiercely* No", "*fiercely*\nNo"] {
            let job = build_markdown_job(md, 500.0, false);
            assert_eq!(job.text, "fiercely No", "failed on `{md}`");
            let mut elements = parse_markdown_elements_styled(md, 500.0, false, true);
            let Some(MdElement::Prose(p)) = elements.pop() else {
                panic!("expected prose");
            };
            assert_eq!(p.job.text, "fiercely No");
            let galley = ctx.fonts_mut(|f| f.layout_job(p.job));
            assert_eq!(galley.text(), "fiercely No");
            let y_glyph = &galley.rows[0].row.glyphs[7];
            let space_glyph = &galley.rows[0].row.glyphs[8];
            let n_glyph = &galley.rows[0].row.glyphs[9];
            assert_eq!(space_glyph.chr, ' ');
            assert!(
                n_glyph.pos.x > y_glyph.max_x() + 1.0,
                "space collapsed between italic and roman"
            );
        }
    }

    #[test]
    fn regression_name_colon_followed_by_italic_preserves_space() {
        let _guard = theme::theme_test_guard();
        let ctx = egui::Context::default();
        theme::apply_theme(&ctx, crate::types::AppTheme::OrchordMidnight);
        let md = "Geetanjali: *she* looked back quietly.";
        let mut elements = parse_markdown_elements_styled(md, 500.0, false, true);
        let Some(MdElement::Prose(p)) = elements.pop() else {
            panic!("expected prose");
        };
        assert_eq!(p.job.text, "Geetanjali: she looked back quietly.");
        assert_eq!(p.job.sections.len(), 3);
        assert_eq!(&p.job.text[p.job.sections[0].byte_range.as_usize()], "Geetanjali: ");
        assert_eq!(&p.job.text[p.job.sections[1].byte_range.as_usize()], "she");
        assert_eq!(
            p.job.sections[1].format.font_id.family,
            theme::reading_italic_family()
        );
        assert!(!p.job.sections[1].format.italics);
        let galley = ctx.fonts_mut(|f| f.layout_job(p.job));
        assert_eq!(galley.text(), "Geetanjali: she looked back quietly.");
        let colon_g = &galley.rows[0].row.glyphs[10];
        let sp_g = &galley.rows[0].row.glyphs[11];
        let s_g = &galley.rows[0].row.glyphs[12];
        assert_eq!(colon_g.chr, ':');
        assert_eq!(sp_g.chr, ' ');
        assert_eq!(s_g.chr, 's');
        assert!(s_g.pos.x > colon_g.max_x() + 1.0);
    }

    #[test]
    fn regression_nested_emphasis_preserves_spans_and_spaces() {
        let _guard = theme::theme_test_guard();
        let ctx = egui::Context::default();
        theme::apply_theme(&ctx, crate::types::AppTheme::OrchordMidnight);
        let md = "She whispered ***never* again** and *kept **watching** silently*.";
        let mut elements = parse_markdown_elements_styled(md, 520.0, false, true);
        let Some(MdElement::Prose(p)) = elements.pop() else {
            panic!("expected prose");
        };
        assert_eq!(
            p.job.text,
            "She whispered never again and kept watching silently."
        );
        let has_silently_italic = p.job.sections.iter().any(|s| {
            let sub = &p.job.text[s.byte_range.as_usize()];
            sub.contains("silently")
                && s.format.font_id.family == theme::reading_italic_family()
                && !s.format.italics
        });
        assert!(has_silently_italic, "outer italic lost after inner bold close");
        let has_never_italic = p.job.sections.iter().any(|s| {
            let sub = &p.job.text[s.byte_range.as_usize()];
            sub.contains("never")
                && s.format.font_id.family == theme::reading_italic_family()
                && s.format.color == theme::p().heading_fg
        });
        assert!(has_never_italic, "triple emphasis missing bold color + real italic");
    }

    #[test]
    fn regression_wrapping_across_font_changes_preserves_spaces() {
        let _guard = theme::theme_test_guard();
        let ctx = egui::Context::default();
        theme::apply_theme(&ctx, crate::types::AppTheme::OrchordLight);
        let md = "Geetanjali: *she paused fiercely* No word escaped *across the lantern-lit* courtyard.";
        let mut elements = parse_markdown_elements_styled(md, 210.0, false, true);
        let Some(MdElement::Prose(p)) = elements.pop() else {
            panic!("expected prose");
        };
        let expected = "Geetanjali: she paused fiercely No word escaped across the lantern-lit courtyard.";
        assert_eq!(p.job.text, expected);
        let galley = ctx.fonts_mut(|f| f.layout_job(p.job));
        assert!(galley.rows.len() >= 3, "expected multiple wrapped lines at 210px width");
        let row_strings: Vec<String> = galley
            .rows
            .iter()
            .map(|r| r.row.glyphs.iter().map(|g| g.chr).collect::<String>())
            .collect();
        let rejoined_words: Vec<&str> = row_strings
            .iter()
            .flat_map(|s| s.split_whitespace())
            .collect();
        let expected_words: Vec<&str> = expected.split_whitespace().collect();
        assert_eq!(
            rejoined_words, expected_words,
            "wrapped rows altered words/boundaries: {row_strings:?}"
        );
        // Ensure zero merged words across font-family boundaries on any row
        let raw_joined = row_strings.join(" ");
        assert!(!raw_joined.contains("Geetanjali:she"));
        assert!(!raw_joined.contains("fiercelyNo"));
        assert!(!raw_joined.contains("escapedacross"));
        assert!(!raw_joined.contains("lantern-litcourtyard"));
    }
}
