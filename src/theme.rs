use crate::types::{AppTheme, FitStatus};
use egui::{
    Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Frame, Margin,
    RichText, Shadow, Stroke, Style, TextStyle, Ui, Visuals,
};
use std::sync::atomic::{AtomicU32, AtomicU8, Ordering};
use std::sync::Arc;

const fn rgba_const(r: u8, g: u8, b: u8, a: u8) -> Color32 {
    let pr = ((r as u16 * a as u16 + 127) / 255) as u8;
    let pg = ((g as u16 * a as u16 + 127) / 255) as u8;
    let pb = ((b as u16 * a as u16 + 127) / 255) as u8;
    Color32::from_rgba_premultiplied(pr, pg, pb, a)
}

#[derive(Clone, Copy)]
pub struct Palette {
    pub kind: AppTheme,
    pub is_dark: bool,
    pub bg_main: Color32,
    pub bg_nav: Color32,
    pub bg_header: Color32,
    pub bg_panel: Color32,
    pub bg_settings: Color32,
    pub bg_settings_inner: Color32,
    pub bg_history: Color32,
    pub bg_card: Color32,
    pub bg_input: Color32,
    pub bg_hero: Color32,
    pub bg_status: Color32,
    pub bg_ai_surface: Color32,
    pub bg_active_row: Color32,
    pub selected_chat_bg: Color32,
    pub bg_hover: Color32,
    pub border: Color32,
    pub border_subtle: Color32,
    pub border_strong: Color32,
    pub text_primary: Color32,
    pub text_secondary: Color32,
    pub text_muted: Color32,
    pub text_on_accent: Color32,
    pub text_on_danger: Color32,
    pub accent_blue: Color32,
    pub accent_blue_hover: Color32,
    pub selected_blue: Color32,
    pub accent_purple: Color32,
    pub accent_purple_hover: Color32,
    pub tag_bg: Color32,
    pub tag_border: Color32,
    pub tag_fg: Color32,
    pub accent_blue_pill_bg: Color32,
    pub accent_blue_pill_fg: Color32,
    pub accent_blue_border: Color32,
    pub accent_purple_bg: Color32,
    pub accent_purple_fg: Color32,
    pub accent_purple_border: Color32,
    pub accent_green: Color32,
    pub accent_green_bg: Color32,
    pub accent_teal: Color32,
    pub accent_teal_bg: Color32,
    pub accent_teal_fg: Color32,
    pub accent_amber: Color32,
    pub accent_amber_fg: Color32,
    pub accent_amber_bg: Color32,
    pub accent_red: Color32,
    pub accent_red_bg: Color32,
    #[allow(dead_code)]
    pub accent_magenta_bg: Color32,
    #[allow(dead_code)]
    pub accent_magenta_fg: Color32,
    pub code_bg: Color32,
    pub code_fg: Color32,
    pub heading_fg: Color32,
    pub shadow_window: Color32,
    pub shadow_popup: Color32,
    pub hero_glass_bg: Color32,
    pub header_glass_bg: Color32,
    pub ai_glass_bg: Color32,
    pub overlay_scrim: Color32,
    pub progress_fill: Color32,
    pub progress_fg: Color32,
    pub brand_start: Color32,
    pub brand_end: Color32,
}

#[allow(dead_code)]
pub type ThemePalette = Palette;

pub const CLASSIC_PALETTE: Palette = Palette {
    kind: AppTheme::LmStudioClassic,
    is_dark: true,
    bg_main: Color32::from_rgb(0x16, 0x1B, 0x25),
    bg_nav: Color32::from_rgb(0x0D, 0x11, 0x16),
    bg_header: Color32::from_rgb(0x16, 0x1B, 0x25),
    bg_panel: Color32::from_rgb(0x20, 0x26, 0x2D),
    bg_settings: Color32::from_rgb(0x20, 0x26, 0x2D),
    bg_settings_inner: Color32::from_rgb(0x25, 0x2C, 0x36),
    bg_history: Color32::from_rgb(0x18, 0x1E, 0x27),
    bg_card: Color32::from_rgb(0x25, 0x2C, 0x36),
    bg_input: Color32::from_rgb(0x11, 0x18, 0x21),
    bg_hero: Color32::from_rgb(0x1A, 0x21, 0x3A),
    bg_status: Color32::from_rgb(0x0D, 0x11, 0x16),
    bg_ai_surface: Color32::from_rgb(0x1B, 0x22, 0x2C),
    bg_active_row: Color32::from_rgb(0x20, 0x26, 0x2D),
    selected_chat_bg: rgba_const(0x31, 0x59, 0xD7, 28),
    bg_hover: Color32::from_rgb(0x28, 0x30, 0x3D),
    border: Color32::from_rgb(0x34, 0x3C, 0x49),
    border_subtle: Color32::from_rgb(0x2A, 0x32, 0x3E),
    border_strong: Color32::from_rgb(0x46, 0x52, 0x64),
    text_primary: Color32::from_rgb(0xE5, 0xE9, 0xF0),
    text_secondary: Color32::from_rgb(0xA0, 0xA8, 0xB6),
    text_muted: Color32::from_rgb(0x88, 0x92, 0xA4),
    text_on_accent: Color32::from_rgb(0xF6, 0xF7, 0xFA),
    text_on_danger: Color32::from_rgb(0xF6, 0xF7, 0xFA),
    accent_blue: Color32::from_rgb(0x31, 0x59, 0xD7),
    accent_blue_hover: Color32::from_rgb(0x3F, 0x69, 0xEA),
    selected_blue: Color32::from_rgb(0x26, 0x3F, 0x91),
    accent_purple: Color32::from_rgb(0x39, 0x36, 0x91),
    accent_purple_hover: Color32::from_rgb(0x49, 0x46, 0xAD),
    tag_bg: Color32::from_rgb(0x1D, 0x23, 0x2D),
    tag_border: Color32::from_rgb(0x34, 0x3C, 0x49),
    tag_fg: Color32::from_rgb(0xA0, 0xA8, 0xB6),
    accent_blue_pill_bg: Color32::from_rgb(0x1B, 0x35, 0x5B),
    accent_blue_pill_fg: Color32::from_rgb(0x78, 0xB9, 0xFF),
    accent_blue_border: Color32::from_rgb(0x2D, 0x56, 0x8C),
    accent_purple_bg: Color32::from_rgb(0x2F, 0x24, 0x4D),
    accent_purple_fg: Color32::from_rgb(0xC1, 0x9E, 0xFF),
    accent_purple_border: Color32::from_rgb(0x55, 0x42, 0x8A),
    accent_green: Color32::from_rgb(0x4A, 0xB8, 0x74),
    accent_green_bg: Color32::from_rgb(0x18, 0x35, 0x28),
    accent_teal: Color32::from_rgb(0x43, 0xB8, 0xAE),
    accent_teal_bg: Color32::from_rgb(0x18, 0x38, 0x38),
    accent_teal_fg: Color32::from_rgb(0x6F, 0xD5, 0xCC),
    accent_amber: Color32::from_rgb(0xD9, 0xA0, 0x3E),
    accent_amber_fg: Color32::from_rgb(0xD9, 0xA0, 0x3E),
    accent_amber_bg: Color32::from_rgb(0x36, 0x2A, 0x17),
    accent_red: Color32::from_rgb(0xC9, 0x4E, 0x4E),
    accent_red_bg: Color32::from_rgb(0x38, 0x1C, 0x21),
    accent_magenta_bg: Color32::from_rgb(0x3F, 0x20, 0x46),
    accent_magenta_fg: Color32::from_rgb(0xE2, 0x8A, 0xE8),
    code_bg: Color32::from_rgb(0x1F, 0x25, 0x30),
    code_fg: Color32::from_rgb(0x8A, 0xC4, 0xFF),
    heading_fg: Color32::from_rgb(0xF5, 0xF7, 0xFC),
    shadow_window: rgba_const(0x0A, 0x0D, 0x14, 110),
    shadow_popup: rgba_const(0x0A, 0x0D, 0x14, 96),
    hero_glass_bg: Color32::from_rgb(0x1A, 0x21, 0x3A),
    header_glass_bg: Color32::from_rgb(0x16, 0x1B, 0x25),
    ai_glass_bg: Color32::from_rgb(0x1B, 0x22, 0x2C),
    overlay_scrim: rgba_const(0x10, 0x13, 0x1B, 175),
    progress_fill: Color32::from_rgb(0x1D, 0x3D, 0x8F),
    progress_fg: Color32::from_rgb(0xF5, 0xF7, 0xFC),
    brand_start: Color32::from_rgb(0x4A, 0xDF, 0xAD),
    brand_end: Color32::from_rgb(0x63, 0x8F, 0xFA),
};

/// Warm Charcoal ("Orchord Dark"): rail #161513 | canvas #1C1B19 | card/bubble #242320 |
/// border #35332E | text #D9D4CA | muted #9A958B | accent #8A93F0 (dark text on it)
pub const ORCHORD_DARK_PALETTE: Palette = Palette {
    kind: AppTheme::OrchordMidnight,
    is_dark: true,
    bg_main: Color32::from_rgb(0x1C, 0x1B, 0x19),
    bg_nav: Color32::from_rgb(0x16, 0x15, 0x13),
    bg_header: Color32::from_rgb(0x1C, 0x1B, 0x19),
    bg_panel: Color32::from_rgb(0x21, 0x20, 0x1D),
    bg_settings: Color32::from_rgb(0x18, 0x17, 0x15),
    bg_settings_inner: Color32::from_rgb(0x24, 0x23, 0x20),
    bg_history: Color32::from_rgb(0x18, 0x17, 0x15),
    bg_card: Color32::from_rgb(0x24, 0x23, 0x20),
    bg_input: Color32::from_rgb(0x21, 0x20, 0x1D),
    bg_hero: Color32::from_rgb(0x18, 0x17, 0x15),
    bg_status: Color32::from_rgb(0x16, 0x15, 0x13),
    bg_ai_surface: Color32::from_rgb(0x24, 0x23, 0x20),
    bg_active_row: Color32::from_rgb(0x29, 0x2A, 0x38),
    selected_chat_bg: rgba_const(0x8A, 0x93, 0xF0, 26),
    bg_hover: Color32::from_rgb(0x2B, 0x2A, 0x26),
    border: Color32::from_rgb(0x35, 0x33, 0x2E),
    border_subtle: Color32::from_rgb(0x2B, 0x2A, 0x26),
    border_strong: Color32::from_rgb(0x47, 0x44, 0x3D),
    text_primary: Color32::from_rgb(0xD9, 0xD4, 0xCA),
    text_secondary: Color32::from_rgb(0xB8, 0xB2, 0xA7),
    text_muted: Color32::from_rgb(0x9A, 0x95, 0x8B),
    text_on_accent: Color32::from_rgb(0x16, 0x15, 0x13),
    text_on_danger: Color32::from_rgb(0x16, 0x15, 0x13),
    accent_blue: Color32::from_rgb(0x8A, 0x93, 0xF0),
    accent_blue_hover: Color32::from_rgb(0x9C, 0xA4, 0xF5),
    selected_blue: Color32::from_rgb(0x29, 0x2A, 0x38),
    accent_purple: Color32::from_rgb(0x8A, 0x93, 0xF0),
    accent_purple_hover: Color32::from_rgb(0x9C, 0xA4, 0xF5),
    tag_bg: Color32::from_rgb(0x28, 0x27, 0x23),
    tag_border: Color32::from_rgb(0x35, 0x33, 0x2E),
    tag_fg: Color32::from_rgb(0xB8, 0xB2, 0xA7),
    accent_blue_pill_bg: Color32::from_rgb(0x25, 0x26, 0x36),
    accent_blue_pill_fg: Color32::from_rgb(0x9C, 0xA4, 0xF5),
    accent_blue_border: Color32::from_rgb(0x44, 0x47, 0x6B),
    accent_purple_bg: Color32::from_rgb(0x25, 0x26, 0x36),
    accent_purple_fg: Color32::from_rgb(0x9C, 0xA4, 0xF5),
    accent_purple_border: Color32::from_rgb(0x44, 0x47, 0x6B),
    accent_green: Color32::from_rgb(0x5C, 0xA3, 0x78),
    accent_green_bg: Color32::from_rgb(0x1D, 0x29, 0x21),
    accent_teal: Color32::from_rgb(0xCF, 0x94, 0x42),
    accent_teal_bg: Color32::from_rgb(0x2D, 0x25, 0x1B),
    accent_teal_fg: Color32::from_rgb(0xCF, 0x94, 0x42),
    accent_amber: Color32::from_rgb(0xCF, 0x94, 0x42),
    accent_amber_fg: Color32::from_rgb(0xCF, 0x94, 0x42),
    accent_amber_bg: Color32::from_rgb(0x2D, 0x25, 0x1B),
    accent_red: Color32::from_rgb(0xD4, 0x72, 0x66),
    accent_red_bg: Color32::from_rgb(0x30, 0x20, 0x1E),
    accent_magenta_bg: Color32::from_rgb(0x28, 0x27, 0x23),
    accent_magenta_fg: Color32::from_rgb(0xB8, 0xB2, 0xA7),
    code_bg: Color32::from_rgb(0x19, 0x18, 0x16),
    code_fg: Color32::from_rgb(0x9C, 0xA4, 0xF5),
    heading_fg: Color32::from_rgb(0xD9, 0xD4, 0xCA),
    shadow_window: rgba_const(0x11, 0x10, 0x0E, 110),
    shadow_popup: rgba_const(0x11, 0x10, 0x0E, 92),
    hero_glass_bg: Color32::from_rgb(0x18, 0x17, 0x15),
    header_glass_bg: Color32::from_rgb(0x1C, 0x1B, 0x19),
    ai_glass_bg: Color32::from_rgb(0x24, 0x23, 0x20),
    overlay_scrim: rgba_const(0x16, 0x15, 0x13, 185),
    progress_fill: Color32::from_rgb(0x8A, 0x93, 0xF0),
    progress_fg: Color32::from_rgb(0x16, 0x15, 0x13),
    brand_start: Color32::from_rgb(0x9A, 0x95, 0x8B),
    brand_end: Color32::from_rgb(0x8A, 0x93, 0xF0),
};

#[allow(dead_code)]
pub const ORCHORD_MIDNIGHT_PALETTE: Palette = ORCHORD_DARK_PALETTE;

/// Paper ("Orchord Light"): canvas #F5F2EB | sidebar+rail #EDE9E0 | card/bubble #FAF8F3 |
/// input #FBFAF6 | border #DDD7CA | text #302D28 | muted #6B655A | accent #4B55C8
pub const ORCHORD_LIGHT_PALETTE: Palette = Palette {
    kind: AppTheme::OrchordLight,
    is_dark: false,
    bg_main: Color32::from_rgb(0xF5, 0xF2, 0xEB),
    bg_nav: Color32::from_rgb(0xED, 0xE9, 0xE0),
    bg_header: Color32::from_rgb(0xF5, 0xF2, 0xEB),
    bg_panel: Color32::from_rgb(0xF8, 0xF5, 0xEE),
    bg_settings: Color32::from_rgb(0xED, 0xE9, 0xE0),
    bg_settings_inner: Color32::from_rgb(0xFA, 0xF8, 0xF3),
    bg_history: Color32::from_rgb(0xED, 0xE9, 0xE0),
    bg_card: Color32::from_rgb(0xFA, 0xF8, 0xF3),
    bg_input: Color32::from_rgb(0xFB, 0xFA, 0xF6),
    bg_hero: Color32::from_rgb(0xED, 0xE9, 0xE0),
    bg_status: Color32::from_rgb(0xED, 0xE9, 0xE0),
    bg_ai_surface: Color32::from_rgb(0xFA, 0xF8, 0xF3),
    bg_active_row: Color32::from_rgb(0xDD, 0xDA, 0xE2),
    selected_chat_bg: rgba_const(0x4B, 0x55, 0xC8, 26),
    bg_hover: Color32::from_rgb(0xE4, 0xDF, 0xD4),
    border: Color32::from_rgb(0xDD, 0xD7, 0xCA),
    border_subtle: Color32::from_rgb(0xE6, 0xE1, 0xD6),
    border_strong: Color32::from_rgb(0xC9, 0xC1, 0xB2),
    text_primary: Color32::from_rgb(0x30, 0x2D, 0x28),
    text_secondary: Color32::from_rgb(0x52, 0x4D, 0x44),
    text_muted: Color32::from_rgb(0x6B, 0x65, 0x5A),
    text_on_accent: Color32::from_rgb(0xFA, 0xF8, 0xF3),
    text_on_danger: Color32::from_rgb(0xFA, 0xF8, 0xF3),
    accent_blue: Color32::from_rgb(0x4B, 0x55, 0xC8),
    accent_blue_hover: Color32::from_rgb(0x3F, 0x48, 0xB4),
    selected_blue: Color32::from_rgb(0xDD, 0xDA, 0xE2),
    accent_purple: Color32::from_rgb(0x4B, 0x55, 0xC8),
    accent_purple_hover: Color32::from_rgb(0x3F, 0x48, 0xB4),
    tag_bg: Color32::from_rgb(0xEF, 0xEC, 0xE4),
    tag_border: Color32::from_rgb(0xDD, 0xD7, 0xCA),
    tag_fg: Color32::from_rgb(0x52, 0x4D, 0x44),
    accent_blue_pill_bg: Color32::from_rgb(0xE8, 0xE9, 0xF6),
    accent_blue_pill_fg: Color32::from_rgb(0x3D, 0x46, 0xB2),
    accent_blue_border: Color32::from_rgb(0xC7, 0xCB, 0xE8),
    accent_purple_bg: Color32::from_rgb(0xE8, 0xE9, 0xF6),
    accent_purple_fg: Color32::from_rgb(0x3D, 0x46, 0xB2),
    accent_purple_border: Color32::from_rgb(0xC7, 0xCB, 0xE8),
    accent_green: Color32::from_rgb(0x3F, 0x7D, 0x58),
    accent_green_bg: Color32::from_rgb(0xF2, 0xF7, 0xF3),
    accent_teal: Color32::from_rgb(0xB7, 0x79, 0x1F),
    accent_teal_bg: Color32::from_rgb(0xFB, 0xF5, 0xEA),
    accent_teal_fg: Color32::from_rgb(0x8A, 0x56, 0x0B),
    accent_amber: Color32::from_rgb(0xB7, 0x79, 0x1F),
    accent_amber_fg: Color32::from_rgb(0x8A, 0x56, 0x0B),
    accent_amber_bg: Color32::from_rgb(0xFB, 0xF5, 0xEA),
    accent_red: Color32::from_rgb(0xB5, 0x4A, 0x3C),
    accent_red_bg: Color32::from_rgb(0xFB, 0xF0, 0xEE),
    accent_magenta_bg: Color32::from_rgb(0xEF, 0xEC, 0xE4),
    accent_magenta_fg: Color32::from_rgb(0x52, 0x4D, 0x44),
    code_bg: Color32::from_rgb(0xEF, 0xEC, 0xE3),
    code_fg: Color32::from_rgb(0x3D, 0x46, 0xB2),
    heading_fg: Color32::from_rgb(0x30, 0x2D, 0x28),
    shadow_window: rgba_const(0x30, 0x2D, 0x28, 28),
    shadow_popup: rgba_const(0x30, 0x2D, 0x28, 24),
    hero_glass_bg: Color32::from_rgb(0xED, 0xE9, 0xE0),
    header_glass_bg: Color32::from_rgb(0xF5, 0xF2, 0xEB),
    ai_glass_bg: Color32::from_rgb(0xFA, 0xF8, 0xF3),
    overlay_scrim: rgba_const(0x30, 0x2D, 0x28, 175),
    progress_fill: Color32::from_rgb(0x4B, 0x55, 0xC8),
    progress_fg: Color32::from_rgb(0xFA, 0xF8, 0xF3),
    brand_start: Color32::from_rgb(0x6B, 0x65, 0x5A),
    brand_end: Color32::from_rgb(0x4B, 0x55, 0xC8),
};

pub const ORCHORD_MIDNIGHT_BLUE_PALETTE: Palette = Palette {
    kind: AppTheme::OrchordMidnightBlue,
    is_dark: true,
    bg_main: Color32::from_rgb(0x08, 0x12, 0x2B),
    bg_nav: Color32::from_rgb(0x05, 0x0A, 0x18),
    bg_header: Color32::from_rgb(0x07, 0x10, 0x26),
    bg_panel: Color32::from_rgb(0x0D, 0x1A, 0x3A),
    bg_settings: Color32::from_rgb(0x0B, 0x16, 0x33),
    bg_settings_inner: Color32::from_rgb(0x13, 0x23, 0x4C),
    bg_history: Color32::from_rgb(0x07, 0x0E, 0x22),
    bg_card: Color32::from_rgb(0x11, 0x20, 0x46),
    bg_input: Color32::from_rgb(0x0E, 0x1B, 0x3C),
    bg_hero: Color32::from_rgb(0x0A, 0x17, 0x38),
    bg_status: Color32::from_rgb(0x05, 0x0A, 0x18),
    bg_ai_surface: Color32::from_rgb(0x11, 0x21, 0x47),
    bg_active_row: Color32::from_rgb(0x16, 0x2A, 0x5A),
    selected_chat_bg: rgba_const(0x2F, 0x7C, 0xF6, 30),
    bg_hover: Color32::from_rgb(0x19, 0x30, 0x66),
    border: Color32::from_rgb(0x21, 0x38, 0x6E),
    border_subtle: Color32::from_rgb(0x17, 0x29, 0x54),
    border_strong: Color32::from_rgb(0x36, 0x58, 0xA6),
    text_primary: Color32::from_rgb(0xEB, 0xF2, 0xFF),
    text_secondary: Color32::from_rgb(0x9E, 0xB6, 0xE0),
    text_muted: Color32::from_rgb(0x7E, 0x97, 0xC9),
    text_on_accent: Color32::from_rgb(0xF3, 0xF7, 0xFC),
    text_on_danger: Color32::from_rgb(0x16, 0x15, 0x13),
    accent_blue: Color32::from_rgb(0x2F, 0x7C, 0xF6),
    accent_blue_hover: Color32::from_rgb(0x49, 0x91, 0xFF),
    selected_blue: Color32::from_rgb(0x18, 0x36, 0x73),
    accent_purple: Color32::from_rgb(0x52, 0x62, 0xF5),
    accent_purple_hover: Color32::from_rgb(0x6C, 0x7B, 0xFA),
    tag_bg: Color32::from_rgb(0x11, 0x20, 0x46),
    tag_border: Color32::from_rgb(0x21, 0x38, 0x6E),
    tag_fg: Color32::from_rgb(0x9E, 0xB6, 0xE0),
    accent_blue_pill_bg: Color32::from_rgb(0x12, 0x2A, 0x54),
    accent_blue_pill_fg: Color32::from_rgb(0x67, 0xD2, 0xFF),
    accent_blue_border: Color32::from_rgb(0x2B, 0x57, 0x9E),
    accent_purple_bg: Color32::from_rgb(0x19, 0x23, 0x59),
    accent_purple_fg: Color32::from_rgb(0xA6, 0xB7, 0xFF),
    accent_purple_border: Color32::from_rgb(0x41, 0x57, 0xAC),
    accent_green: Color32::from_rgb(0x45, 0xC9, 0x94),
    accent_green_bg: Color32::from_rgb(0x10, 0x2B, 0x2B),
    accent_teal: Color32::from_rgb(0x38, 0xCA, 0xFF),
    accent_teal_bg: Color32::from_rgb(0x0E, 0x2B, 0x4A),
    accent_teal_fg: Color32::from_rgb(0x7C, 0xE1, 0xFF),
    accent_amber: Color32::from_rgb(0xF0, 0xB8, 0x51),
    accent_amber_fg: Color32::from_rgb(0xF0, 0xB8, 0x51),
    accent_amber_bg: Color32::from_rgb(0x2E, 0x25, 0x16),
    accent_red: Color32::from_rgb(0xED, 0x6A, 0x6E),
    accent_red_bg: Color32::from_rgb(0x36, 0x18, 0x28),
    accent_magenta_bg: Color32::from_rgb(0x27, 0x21, 0x54),
    accent_magenta_fg: Color32::from_rgb(0xD2, 0xB8, 0xFF),
    code_bg: Color32::from_rgb(0x0B, 0x17, 0x36),
    code_fg: Color32::from_rgb(0x67, 0xD2, 0xFF),
    heading_fg: Color32::from_rgb(0xF5, 0xF8, 0xFF),
    shadow_window: rgba_const(0x04, 0x08, 0x16, 115),
    shadow_popup: rgba_const(0x04, 0x08, 0x16, 96),
    hero_glass_bg: rgba_const(0x0B, 0x1A, 0x42, 165),
    header_glass_bg: rgba_const(0x07, 0x10, 0x26, 200),
    ai_glass_bg: rgba_const(0x07, 0x10, 0x26, 205),
    overlay_scrim: rgba_const(0x05, 0x0A, 0x18, 175),
    progress_fill: Color32::from_rgb(0x1D, 0x3D, 0x8F),
    progress_fg: Color32::from_rgb(0xF3, 0xF7, 0xFC),
    brand_start: Color32::from_rgb(0x4A, 0xDF, 0xAD),
    brand_end: Color32::from_rgb(0x63, 0x8F, 0xFA),
};

pub const CLAUDE_DARK_PALETTE: Palette = Palette {
    kind: AppTheme::ClaudeDark,
    is_dark: true,
    bg_main: Color32::from_rgb(0x18, 0x18, 0x17),
    bg_nav: Color32::from_rgb(0x11, 0x11, 0x10),
    bg_header: Color32::from_rgb(0x15, 0x15, 0x14),
    bg_panel: Color32::from_rgb(0x1F, 0x1E, 0x1C),
    bg_settings: Color32::from_rgb(0x1C, 0x1B, 0x19),
    bg_settings_inner: Color32::from_rgb(0x25, 0x24, 0x21),
    bg_history: Color32::from_rgb(0x14, 0x14, 0x13),
    bg_card: Color32::from_rgb(0x25, 0x24, 0x21),
    bg_input: Color32::from_rgb(0x21, 0x20, 0x1E),
    bg_hero: Color32::from_rgb(0x1D, 0x1C, 0x1A),
    bg_status: Color32::from_rgb(0x11, 0x11, 0x10),
    bg_ai_surface: Color32::from_rgb(0x20, 0x1F, 0x1D),
    bg_active_row: Color32::from_rgb(0x28, 0x26, 0x23),
    selected_chat_bg: rgba_const(0xD9, 0x77, 0x57, 28),
    bg_hover: Color32::from_rgb(0x2F, 0x2D, 0x29),
    border: Color32::from_rgb(0x32, 0x30, 0x2B),
    border_subtle: Color32::from_rgb(0x27, 0x25, 0x21),
    border_strong: Color32::from_rgb(0x47, 0x44, 0x3E),
    text_primary: Color32::from_rgb(0xEC, 0xEA, 0xE4),
    text_secondary: Color32::from_rgb(0xB0, 0xAE, 0xA5),
    text_muted: Color32::from_rgb(0x96, 0x92, 0x89),
    text_on_accent: Color32::from_rgb(0x18, 0x18, 0x17),
    text_on_danger: Color32::from_rgb(0x18, 0x18, 0x17),
    accent_blue: Color32::from_rgb(0xD9, 0x77, 0x57),
    accent_blue_hover: Color32::from_rgb(0xE3, 0x89, 0x6B),
    selected_blue: Color32::from_rgb(0x4A, 0x2B, 0x20),
    accent_purple: Color32::from_rgb(0xC1, 0x5F, 0x3C),
    accent_purple_hover: Color32::from_rgb(0xD4, 0x71, 0x4E),
    tag_bg: Color32::from_rgb(0x25, 0x24, 0x21),
    tag_border: Color32::from_rgb(0x32, 0x30, 0x2B),
    tag_fg: Color32::from_rgb(0xB0, 0xAE, 0xA5),
    accent_blue_pill_bg: Color32::from_rgb(0x24, 0x2C, 0x36),
    accent_blue_pill_fg: Color32::from_rgb(0x8E, 0xB4, 0xDC),
    accent_blue_border: Color32::from_rgb(0x3D, 0x4D, 0x61),
    accent_purple_bg: Color32::from_rgb(0x34, 0x23, 0x1B),
    accent_purple_fg: Color32::from_rgb(0xEE, 0xA6, 0x8C),
    accent_purple_border: Color32::from_rgb(0x93, 0x57, 0x3F),
    accent_green: Color32::from_rgb(0x85, 0xA3, 0x6B),
    accent_green_bg: Color32::from_rgb(0x21, 0x28, 0x1B),
    accent_teal: Color32::from_rgb(0x6F, 0xA3, 0x9A),
    accent_teal_bg: Color32::from_rgb(0x1B, 0x29, 0x26),
    accent_teal_fg: Color32::from_rgb(0x92, 0xC5, 0xBC),
    accent_amber: Color32::from_rgb(0xD8, 0xA1, 0x4B),
    accent_amber_fg: Color32::from_rgb(0xD8, 0xA1, 0x4B),
    accent_amber_bg: Color32::from_rgb(0x30, 0x26, 0x17),
    accent_red: Color32::from_rgb(0xD4, 0x6A, 0x5E),
    accent_red_bg: Color32::from_rgb(0x33, 0x1E, 0x1B),
    accent_magenta_bg: Color32::from_rgb(0x34, 0x25, 0x29),
    accent_magenta_fg: Color32::from_rgb(0xDF, 0xA0, 0xB2),
    code_bg: Color32::from_rgb(0x1E, 0x1D, 0x1A),
    code_fg: Color32::from_rgb(0xE8, 0xA5, 0x88),
    heading_fg: Color32::from_rgb(0xFA, 0xF8, 0xF4),
    shadow_window: rgba_const(0x11, 0x10, 0x0E, 110),
    shadow_popup: rgba_const(0x11, 0x10, 0x0E, 92),
    hero_glass_bg: Color32::from_rgb(0x1D, 0x1C, 0x1A),
    header_glass_bg: Color32::from_rgb(0x15, 0x15, 0x14),
    ai_glass_bg: Color32::from_rgb(0x20, 0x1F, 0x1D),
    overlay_scrim: rgba_const(0x14, 0x14, 0x13, 180),
    progress_fill: Color32::from_rgb(0xD9, 0x77, 0x57),
    progress_fg: Color32::from_rgb(0x18, 0x18, 0x17),
    brand_start: Color32::from_rgb(0xD9, 0x77, 0x57),
    brand_end: Color32::from_rgb(0x6F, 0xA3, 0x9A),
};

pub const CLAUDE_LIGHT_PALETTE: Palette = Palette {
    kind: AppTheme::ClaudeLight,
    is_dark: false,
    bg_main: Color32::from_rgb(0xFA, 0xF9, 0xF5),
    bg_nav: Color32::from_rgb(0xF0, 0xEE, 0xE6),
    bg_header: Color32::from_rgb(0xFA, 0xF9, 0xF5),
    bg_panel: Color32::from_rgb(0xF5, 0xF4, 0xED),
    bg_settings: Color32::from_rgb(0xF3, 0xF1, 0xE9),
    bg_settings_inner: Color32::from_rgb(0xFB, 0xFA, 0xF6),
    bg_history: Color32::from_rgb(0xF3, 0xF1, 0xE9),
    bg_card: Color32::from_rgb(0xFB, 0xFA, 0xF6),
    bg_input: Color32::from_rgb(0xFB, 0xFA, 0xF6),
    bg_hero: Color32::from_rgb(0xF2, 0xF0, 0xE6),
    bg_status: Color32::from_rgb(0xF0, 0xEE, 0xE6),
    bg_ai_surface: Color32::from_rgb(0xF4, 0xF2, 0xEA),
    bg_active_row: Color32::from_rgb(0xE9, 0xE5, 0xDA),
    selected_chat_bg: rgba_const(0xC9, 0x64, 0x42, 26),
    bg_hover: Color32::from_rgb(0xEA, 0xE7, 0xDC),
    border: Color32::from_rgb(0xDE, 0xDB, 0xD0),
    border_subtle: Color32::from_rgb(0xEA, 0xE7, 0xDE),
    border_strong: Color32::from_rgb(0xC5, 0xC1, 0xB4),
    text_primary: Color32::from_rgb(0x14, 0x14, 0x13),
    text_secondary: Color32::from_rgb(0x52, 0x50, 0x4A),
    text_muted: Color32::from_rgb(0x6D, 0x6A, 0x62),
    text_on_accent: Color32::from_rgb(0xFA, 0xF9, 0xF5),
    text_on_danger: Color32::from_rgb(0xFA, 0xF9, 0xF5),
    accent_blue: Color32::from_rgb(0xC9, 0x64, 0x42),
    accent_blue_hover: Color32::from_rgb(0xB5, 0x54, 0x34),
    selected_blue: Color32::from_rgb(0xF3, 0xE1, 0xD8),
    accent_purple: Color32::from_rgb(0xC9, 0x64, 0x42),
    accent_purple_hover: Color32::from_rgb(0xB5, 0x54, 0x34),
    tag_bg: Color32::from_rgb(0xF0, 0xEE, 0xE6),
    tag_border: Color32::from_rgb(0xDE, 0xDB, 0xD0),
    tag_fg: Color32::from_rgb(0x52, 0x50, 0x4A),
    accent_blue_pill_bg: Color32::from_rgb(0xEA, 0xF0, 0xF6),
    accent_blue_pill_fg: Color32::from_rgb(0x2B, 0x57, 0x80),
    accent_blue_border: Color32::from_rgb(0xB7, 0xCC, 0xE0),
    accent_purple_bg: Color32::from_rgb(0xF6, 0xE7, 0xE1),
    accent_purple_fg: Color32::from_rgb(0x9D, 0x43, 0x25),
    accent_purple_border: Color32::from_rgb(0xDF, 0xA9, 0x94),
    accent_green: Color32::from_rgb(0x4D, 0x66, 0x36),
    accent_green_bg: Color32::from_rgb(0xEB, 0xF1, 0xE4),
    accent_teal: Color32::from_rgb(0x2F, 0x6E, 0x65),
    accent_teal_bg: Color32::from_rgb(0xE5, 0xF1, 0xEE),
    accent_teal_fg: Color32::from_rgb(0x24, 0x59, 0x51),
    accent_amber: Color32::from_rgb(0x9E, 0x66, 0x14),
    accent_amber_fg: Color32::from_rgb(0x88, 0x56, 0x0E),
    accent_amber_bg: Color32::from_rgb(0xF8, 0xEF, 0xE0),
    accent_red: Color32::from_rgb(0xB5, 0x3D, 0x32),
    accent_red_bg: Color32::from_rgb(0xF9, 0xE8, 0xE6),
    accent_magenta_bg: Color32::from_rgb(0xF5, 0xEA, 0xEE),
    accent_magenta_fg: Color32::from_rgb(0x8B, 0x3E, 0x5A),
    code_bg: Color32::from_rgb(0xEF, 0xEC, 0xE3),
    code_fg: Color32::from_rgb(0x9A, 0x3F, 0x21),
    heading_fg: Color32::from_rgb(0x14, 0x14, 0x13),
    shadow_window: rgba_const(0x24, 0x22, 0x1E, 30),
    shadow_popup: rgba_const(0x24, 0x22, 0x1E, 26),
    hero_glass_bg: Color32::from_rgb(0xF2, 0xF0, 0xE6),
    header_glass_bg: Color32::from_rgb(0xFA, 0xF9, 0xF5),
    ai_glass_bg: Color32::from_rgb(0xF4, 0xF2, 0xEA),
    overlay_scrim: rgba_const(0x24, 0x22, 0x1E, 175),
    progress_fill: Color32::from_rgb(0xC9, 0x64, 0x42),
    progress_fg: Color32::from_rgb(0xFA, 0xF9, 0xF5),
    brand_start: Color32::from_rgb(0xC9, 0x64, 0x42),
    brand_end: Color32::from_rgb(0x2F, 0x6E, 0x65),
};

static ACTIVE_THEME: AtomicU8 = AtomicU8::new(0);
static LAST_FONT_PROFILE: AtomicU8 = AtomicU8::new(255);
static CHAT_FONT_SIZE_BITS: AtomicU32 = AtomicU32::new(0x4190_0000); // 18.0f32
static CHAT_LINE_HEIGHT_MULT_BITS: AtomicU32 = AtomicU32::new(0x3FD3_3333); // 1.65f32

#[inline]
pub fn set_chat_typography(size_px: f32, line_height_mult: f32) {
    let clamped_size = size_px.clamp(12.0, 28.0);
    let clamped_mult = line_height_mult.clamp(1.2, 2.2);
    CHAT_FONT_SIZE_BITS.store(clamped_size.to_bits(), Ordering::Relaxed);
    CHAT_LINE_HEIGHT_MULT_BITS.store(clamped_mult.to_bits(), Ordering::Relaxed);
}

#[inline]
pub fn chat_font_size_pref() -> f32 {
    f32::from_bits(CHAT_FONT_SIZE_BITS.load(Ordering::Relaxed)).clamp(12.0, 28.0)
}

#[inline]
pub fn chat_line_height_mult_pref() -> f32 {
    f32::from_bits(CHAT_LINE_HEIGHT_MULT_BITS.load(Ordering::Relaxed)).clamp(1.2, 2.2)
}

#[inline]
pub fn active_theme() -> AppTheme {
    match ACTIVE_THEME.load(Ordering::Relaxed) {
        1 => AppTheme::OrchordLight,
        2 => AppTheme::OrchordMidnightBlue,
        3 => AppTheme::LmStudioClassic,
        4 => AppTheme::ClaudeLight,
        5 => AppTheme::ClaudeDark,
        _ => AppTheme::OrchordMidnight,
    }
}

#[inline]
pub fn palette_for(kind: AppTheme) -> &'static Palette {
    match kind {
        AppTheme::OrchordMidnight => &ORCHORD_DARK_PALETTE,
        AppTheme::OrchordLight => &ORCHORD_LIGHT_PALETTE,
        AppTheme::OrchordMidnightBlue => &ORCHORD_MIDNIGHT_BLUE_PALETTE,
        AppTheme::LmStudioClassic => &CLASSIC_PALETTE,
        AppTheme::ClaudeLight => &CLAUDE_LIGHT_PALETTE,
        AppTheme::ClaudeDark => &CLAUDE_DARK_PALETTE,
    }
}

#[inline]
pub fn p() -> &'static Palette {
    palette_for(active_theme())
}

pub fn is_orchord_theme() -> bool {
    matches!(
        active_theme(),
        AppTheme::OrchordMidnight | AppTheme::OrchordLight | AppTheme::OrchordMidnightBlue
    )
}

pub fn is_classic_theme() -> bool {
    active_theme() == AppTheme::LmStudioClassic
}

pub fn is_claude_theme() -> bool {
    matches!(active_theme(), AppTheme::ClaudeLight | AppTheme::ClaudeDark)
}

pub fn has_reading_serif() -> bool {
    !is_classic_theme()
}

pub fn reading_serif_family() -> FontFamily {
    if is_orchord_theme() {
        FontFamily::Name("reading".into())
    } else if is_claude_theme() {
        FontFamily::Name("ClaudeSerif".into())
    } else {
        FontFamily::Proportional
    }
}

pub fn reading_italic_family() -> FontFamily {
    if is_orchord_theme() {
        FontFamily::Name("reading-italic".into())
    } else if is_claude_theme() {
        FontFamily::Name("ClaudeSerif".into())
    } else {
        FontFamily::Proportional
    }
}

pub fn display_font(size: f32) -> FontId {
    if is_orchord_theme() {
        FontId::new(size, FontFamily::Name("OrchordDisplay".into()))
    } else if is_claude_theme() {
        FontId::new(size, FontFamily::Name("ClaudeSerif".into()))
    } else {
        FontId::proportional(size)
    }
}

pub fn prose_font(size: f32, prefer_serif: bool) -> FontId {
    if prefer_serif && has_reading_serif() {
        FontId::new(size, reading_serif_family())
    } else {
        FontId::proportional(size)
    }
}

pub fn ui_italic_family() -> FontFamily {
    if is_orchord_theme() {
        FontFamily::Name("ui-italic".into())
    } else if is_claude_theme() {
        FontFamily::Proportional
    } else {
        FontFamily::Proportional
    }
}

pub fn thought_font(size: f32) -> FontId {
    if is_orchord_theme() {
        FontId::new(size, reading_italic_family())
    } else if is_claude_theme() {
        FontId::new(size, FontFamily::Name("ClaudeSerif".into()))
    } else {
        FontId::proportional(size)
    }
}

pub fn stats_font(size: f32) -> FontId {
    FontId::monospace(size)
}

pub fn chat_prose_size() -> f32 {
    if is_classic_theme() {
        13.5
    } else {
        chat_font_size_pref()
    }
}

pub fn chat_line_height() -> f32 {
    if is_classic_theme() {
        (13.5_f32 * 1.45_f32).round()
    } else {
        chat_font_size_pref() * chat_line_height_mult_pref()
    }
}

pub fn paint_workspace_gradient(ui: &egui::Ui) {
    if active_theme() != AppTheme::OrchordMidnightBlue {
        return;
    }
    let rect = ui.max_rect();
    if !rect.is_positive() {
        return;
    }
    use egui::epaint::{Mesh, Vertex};
    let c_tl = Color32::from_rgb(0x05, 0x0C, 0x1F);
    let c_tr = Color32::from_rgb(0x0A, 0x17, 0x3B);
    let c_mid = Color32::from_rgb(0x11, 0x26, 0x5A);
    let c_bl = Color32::from_rgb(0x07, 0x13, 0x31);
    let c_br = Color32::from_rgb(0x14, 0x22, 0x54);
    let uv = egui::Pos2::ZERO;
    let mut mesh = Mesh::default();
    mesh.vertices = vec![
        Vertex { pos: rect.left_top(), uv, color: c_tl },
        Vertex { pos: rect.right_top(), uv, color: c_tr },
        Vertex { pos: rect.right_bottom(), uv, color: c_br },
        Vertex { pos: rect.left_bottom(), uv, color: c_bl },
        Vertex { pos: rect.center(), uv, color: c_mid },
    ];
    mesh.indices = vec![0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4];
    ui.painter().add(egui::Shape::mesh(mesh));
}

/// Installs fonts for the selected typography mode (Classic Inter vs Claude vs Orchord Light Text cut vs Orchord Dark SmText cut).
pub fn install_fonts_for_theme(ctx: &egui::Context, kind: AppTheme) {
    let profile_code = match kind {
        AppTheme::LmStudioClassic => 0u8,
        AppTheme::ClaudeLight | AppTheme::ClaudeDark => 1u8,
        AppTheme::OrchordLight => 2u8,
        AppTheme::OrchordMidnight | AppTheme::OrchordMidnightBlue => 3u8,
    };
    if LAST_FONT_PROFILE.swap(profile_code, Ordering::Relaxed) == profile_code {
        return;
    }

    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert(
        "Inter".to_owned(),
        Arc::new(FontData::from_static(include_bytes!(
            "../assets/fonts/Inter.ttf"
        ))),
    );
    fonts.font_data.insert(
        "DMSans".to_owned(),
        Arc::new(FontData::from_static(include_bytes!(
            "../assets/fonts/DMSans-Regular.ttf"
        ))),
    );
    fonts.font_data.insert(
        "DMSansItalic".to_owned(),
        Arc::new(FontData::from_static(include_bytes!(
            "../assets/fonts/DMSans-Italic.ttf"
        ))),
    );
    fonts.font_data.insert(
        "SourceSerif4Text".to_owned(),
        Arc::new(FontData::from_static(include_bytes!(
            "../assets/fonts/SourceSerif4-Text.ttf"
        ))),
    );
    fonts.font_data.insert(
        "SourceSerif4TextItalic".to_owned(),
        Arc::new(FontData::from_static(include_bytes!(
            "../assets/fonts/SourceSerif4-TextItalic.ttf"
        ))),
    );
    fonts.font_data.insert(
        "SourceSerif4SmText".to_owned(),
        Arc::new(FontData::from_static(include_bytes!(
            "../assets/fonts/SourceSerif4-SmText.ttf"
        ))),
    );
    fonts.font_data.insert(
        "SourceSerif4SmTextItalic".to_owned(),
        Arc::new(FontData::from_static(include_bytes!(
            "../assets/fonts/SourceSerif4-SmTextItalic.ttf"
        ))),
    );
    fonts.font_data.insert(
        "IBMPlexMono".to_owned(),
        Arc::new(FontData::from_static(include_bytes!(
            "../assets/fonts/IBMPlexMono-Regular.ttf"
        ))),
    );
    fonts.font_data.insert(
        "FrauncesDisplay".to_owned(),
        Arc::new(FontData::from_static(include_bytes!(
            "../assets/fonts/Fraunces-Soft72.ttf"
        ))),
    );

    let local_fonts_dir = crate::storage::app_data_dir().join("fonts");
    let mut has_anthropic_sans = false;
    let mut has_anthropic_serif = false;
    let mut has_anthropic_mono = false;
    if let Ok(bytes) = std::fs::read(local_fonts_dir.join("AnthropicSansWebText.ttf")) {
        fonts
            .font_data
            .insert("AnthropicSans".to_owned(), Arc::new(FontData::from_owned(bytes)));
        has_anthropic_sans = true;
    }
    if let Ok(bytes) = std::fs::read(local_fonts_dir.join("AnthropicSerifWebText.ttf")) {
        fonts
            .font_data
            .insert("AnthropicSerif".to_owned(), Arc::new(FontData::from_owned(bytes)));
        has_anthropic_serif = true;
    }
    if let Ok(bytes) = std::fs::read(local_fonts_dir.join("AnthropicMonoVariable.ttf")) {
        fonts
            .font_data
            .insert("AnthropicMono".to_owned(), Arc::new(FontData::from_owned(bytes)));
        has_anthropic_mono = true;
    }

    let mut fallback_ui_suffix = Vec::new();
    if let Ok(segoe) = std::fs::read(r"C:\Windows\Fonts\segoeui.ttf") {
        fonts
            .font_data
            .insert("SegoeUI".to_owned(), Arc::new(FontData::from_owned(segoe)));
        fallback_ui_suffix.push("SegoeUI".to_owned());
    }
    if let Ok(sym) = std::fs::read(r"C:\Windows\Fonts\seguisym.ttf") {
        fonts
            .font_data
            .insert("SegoeUISymbol".to_owned(), Arc::new(FontData::from_owned(sym)));
        fallback_ui_suffix.push("SegoeUISymbol".to_owned());
    }

    if profile_code == 0 {
        let prop = fonts.families.entry(FontFamily::Proportional).or_default();
        for fb in fallback_ui_suffix.iter().rev() {
            prop.insert(0, fb.clone());
        }
        prop.insert(0, "Inter".to_owned());

        let mono = fonts.families.entry(FontFamily::Monospace).or_default();
        if let Ok(consolas) = std::fs::read(r"C:\Windows\Fonts\consola.ttf") {
            fonts
                .font_data
                .insert("Consolas".to_owned(), Arc::new(FontData::from_owned(consolas)));
            mono.insert(0, "Consolas".to_owned());
        } else {
            mono.insert(0, "IBMPlexMono".to_owned());
        }
        if fonts.font_data.contains_key("SegoeUISymbol") {
            mono.push("SegoeUISymbol".to_owned());
        }
        fonts
            .families
            .insert(FontFamily::Name("ClaudeSerif".into()), vec!["Inter".to_owned()]);
    } else if profile_code == 1 {
        let prop = fonts.families.entry(FontFamily::Proportional).or_default();
        for fb in fallback_ui_suffix.iter().rev() {
            prop.insert(0, fb.clone());
        }
        prop.insert(0, "Inter".to_owned());
        prop.insert(0, "DMSans".to_owned());
        if has_anthropic_sans {
            prop.insert(0, "AnthropicSans".to_owned());
        }

        let mono = fonts.families.entry(FontFamily::Monospace).or_default();
        if fonts.font_data.contains_key("SegoeUISymbol") {
            mono.push("SegoeUISymbol".to_owned());
        }
        mono.insert(0, "IBMPlexMono".to_owned());
        if has_anthropic_mono {
            mono.insert(0, "AnthropicMono".to_owned());
        }

        let mut claude_serif = Vec::new();
        if has_anthropic_serif {
            claude_serif.push("AnthropicSerif".to_owned());
        }
        claude_serif.push("SourceSerif4Text".to_owned());
        if has_anthropic_sans {
            claude_serif.push("AnthropicSans".to_owned());
        }
        claude_serif.push("DMSans".to_owned());
        fonts
            .families
            .insert(FontFamily::Name("ClaudeSerif".into()), claude_serif);
    } else {
        // Orchord typography: DM Sans UI/user, Source Serif 4 Text (Light) / SmText (Dark) replies,
        // real italic family ("reading-italic"), IBM Plex Mono stats/code, Fraunces display headings.
        let prop = fonts.families.entry(FontFamily::Proportional).or_default();
        for fb in fallback_ui_suffix.iter().rev() {
            prop.insert(0, fb.clone());
        }
        prop.insert(0, "Inter".to_owned());
        prop.insert(0, "DMSans".to_owned());

        let mono = fonts.families.entry(FontFamily::Monospace).or_default();
        if fonts.font_data.contains_key("SegoeUISymbol") {
            mono.push("SegoeUISymbol".to_owned());
        }
        mono.insert(0, "IBMPlexMono".to_owned());

        fonts
            .families
            .insert(FontFamily::Name("ui-italic".into()), vec![
                "DMSansItalic".to_owned(),
                "DMSans".to_owned(),
                "Inter".to_owned(),
            ]);

        let (serif_regular, serif_italic) = if profile_code == 2 {
            ("SourceSerif4Text", "SourceSerif4TextItalic")
        } else {
            ("SourceSerif4SmText", "SourceSerif4SmTextItalic")
        };

        let mut reading_chain = vec![serif_regular.to_owned(), "DMSans".to_owned()];
        reading_chain.extend(fallback_ui_suffix.clone());
        let mut reading_italic_chain = vec![
            serif_italic.to_owned(),
            serif_regular.to_owned(),
            "DMSans".to_owned(),
        ];
        reading_italic_chain.extend(fallback_ui_suffix);

        fonts
            .families
            .insert(FontFamily::Name("reading".into()), reading_chain.clone());
        fonts.families.insert(
            FontFamily::Name("reading-italic".into()),
            reading_italic_chain.clone(),
        );
        fonts
            .families
            .insert(FontFamily::Name("OrchordReading".into()), reading_chain);
        fonts.families.insert(
            FontFamily::Name("OrchordReadingItalic".into()),
            reading_italic_chain,
        );
        fonts.families.insert(
            FontFamily::Name("OrchordDisplay".into()),
            vec![
                "FrauncesDisplay".to_owned(),
                serif_regular.to_owned(),
                "DMSans".to_owned(),
            ],
        );
    }

    ctx.set_fonts(fonts);
}

/// Applies the requested application theme (Orchord Dark / Orchord Light, Midnight Blue, Classic, or Claude Easter Egg).
pub fn apply_theme(ctx: &egui::Context, kind: AppTheme) {
    let code = match kind {
        AppTheme::OrchordMidnight => 0u8,
        AppTheme::OrchordLight => 1u8,
        AppTheme::OrchordMidnightBlue => 2u8,
        AppTheme::LmStudioClassic => 3u8,
        AppTheme::ClaudeLight => 4u8,
        AppTheme::ClaudeDark => 5u8,
    };
    ACTIVE_THEME.store(code, Ordering::Relaxed);
    install_fonts_for_theme(ctx, kind);

    let pal = palette_for(kind);
    let mut style = Style::default();
    let mut visuals = if pal.is_dark {
        Visuals::dark()
    } else {
        Visuals::light()
    };
    visuals.dark_mode = pal.is_dark;
    visuals.text_options = egui::epaint::TextOptions {
        font_hinting: true,
        subpixel_binning: true,
        color_transfer_function: if pal.is_dark {
            egui::epaint::FontColorTransferFunction::Gamma(0.65)
        } else {
            egui::epaint::FontColorTransferFunction::Gamma(1.05)
        },
        ..Default::default()
    };
    visuals.panel_fill = pal.bg_main;
    visuals.window_fill = pal.bg_panel;
    visuals.extreme_bg_color = pal.bg_input;
    visuals.faint_bg_color = pal.bg_panel;
    visuals.text_edit_bg_color = Some(pal.bg_input);
    visuals.window_stroke = Stroke::new(1.0, pal.border);
    let corner_base = if pal.kind == AppTheme::LmStudioClassic { 6 } else { 8 };
    visuals.window_corner_radius = CornerRadius::same(corner_base);
    visuals.menu_corner_radius = CornerRadius::same(corner_base);
    visuals.window_shadow = Shadow {
        offset: [0, 6],
        blur: 16,
        spread: 0,
        color: pal.shadow_window,
    };
    visuals.popup_shadow = Shadow {
        offset: [0, 4],
        blur: 10,
        spread: 0,
        color: pal.shadow_popup,
    };
    visuals.hyperlink_color = pal.accent_blue_pill_fg;
    visuals.warn_fg_color = pal.accent_amber_fg;
    visuals.error_fg_color = pal.accent_red;
    visuals.slider_trailing_fill = true;
    visuals.handle_shape = egui::style::HandleShape::Circle;
    visuals.interact_cursor = Some(egui::CursorIcon::PointingHand);

    let ctrl_r = if pal.kind == AppTheme::LmStudioClassic { 4 } else { 6 };
    visuals.widgets.noninteractive.bg_fill = pal.bg_panel;
    visuals.widgets.noninteractive.weak_bg_fill = pal.bg_panel;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, pal.border);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, pal.text_primary);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(5);
    visuals.widgets.noninteractive.expansion = 0.0;

    visuals.widgets.inactive.bg_fill = pal.bg_input;
    visuals.widgets.inactive.weak_bg_fill = pal.bg_panel;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, pal.border);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, pal.text_primary);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(ctrl_r);
    visuals.widgets.inactive.expansion = 0.0;

    visuals.widgets.hovered.bg_fill = pal.bg_hover;
    visuals.widgets.hovered.weak_bg_fill = pal.bg_hover;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, pal.border_strong);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, pal.text_primary);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(ctrl_r);
    visuals.widgets.hovered.expansion = 0.0;

    visuals.widgets.active.bg_fill = pal.selected_blue;
    visuals.widgets.active.weak_bg_fill = pal.selected_blue;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, pal.accent_blue);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, pal.text_primary);
    visuals.widgets.active.corner_radius = CornerRadius::same(ctrl_r);
    visuals.widgets.active.expansion = 0.0;

    visuals.widgets.open.bg_fill = pal.bg_card;
    visuals.widgets.open.weak_bg_fill = pal.bg_card;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, pal.accent_blue);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0, pal.text_primary);
    visuals.widgets.open.corner_radius = CornerRadius::same(ctrl_r);
    visuals.widgets.open.expansion = 0.0;

    visuals.selection.bg_fill = pal.selected_blue;
    visuals.selection.stroke = Stroke::new(1.0, pal.text_primary);

    style.visuals = visuals;

    // Deliberate typographic hierarchy calibrated per theme.
    if pal.kind == AppTheme::LmStudioClassic {
        style.text_styles.insert(TextStyle::Small, FontId::proportional(10.5));
        style.text_styles.insert(TextStyle::Body, FontId::proportional(12.5));
        style.text_styles.insert(TextStyle::Button, FontId::proportional(12.0));
        style.text_styles.insert(TextStyle::Monospace, FontId::monospace(12.5));
        style.text_styles.insert(TextStyle::Heading, FontId::proportional(20.0));
        style.spacing.item_spacing = egui::vec2(8.0, 6.5);
        style.spacing.button_padding = egui::vec2(8.0, 4.0);
        style.spacing.interact_size = egui::vec2(36.0, 23.0);
    } else if matches!(pal.kind, AppTheme::ClaudeLight | AppTheme::ClaudeDark) {
        style.text_styles.insert(TextStyle::Small, FontId::proportional(11.0));
        style.text_styles.insert(TextStyle::Body, FontId::proportional(13.0));
        style.text_styles.insert(TextStyle::Button, FontId::proportional(12.5));
        style.text_styles.insert(TextStyle::Monospace, FontId::monospace(12.5));
        style.text_styles.insert(
            TextStyle::Heading,
            FontId::new(22.0, FontFamily::Name("ClaudeSerif".into())),
        );
        style.spacing.item_spacing = egui::vec2(8.0, 8.0);
        style.spacing.button_padding = egui::vec2(10.0, 5.5);
        style.spacing.interact_size = egui::vec2(38.0, 26.0);
    } else {
        // Orchord theme hierarchy (--font-ui Instrument Sans, --font-display Fraunces, --font-code Commit Mono 12px)
        style.text_styles.insert(TextStyle::Small, FontId::proportional(11.0));
        style.text_styles.insert(TextStyle::Body, FontId::proportional(13.0));
        style.text_styles.insert(TextStyle::Button, FontId::proportional(12.5));
        style.text_styles.insert(TextStyle::Monospace, FontId::monospace(12.0));
        style.text_styles.insert(
            TextStyle::Heading,
            FontId::new(23.0, FontFamily::Name("OrchordDisplay".into())),
        );
        style.spacing.item_spacing = egui::vec2(8.0, 8.0);
        style.spacing.button_padding = egui::vec2(10.0, 5.5);
        style.spacing.interact_size = egui::vec2(38.0, 26.0);
    }

    style.spacing.window_margin = Margin::same(10);
    style.spacing.menu_margin = Margin::same(6);
    style.spacing.combo_height = 280.0;
    style.spacing.scroll = egui::style::ScrollStyle {
        floating: true,
        bar_width: 7.0,
        floating_width: 4.0,
        floating_allocated_width: 6.0,
        handle_min_length: 24.0,
        bar_inner_margin: 3.0,
        bar_outer_margin: 2.0,
        foreground_color: false,
        dormant_background_opacity: 0.0,
        active_background_opacity: 0.25,
        interact_background_opacity: 0.45,
        dormant_handle_opacity: 0.45,
        active_handle_opacity: 0.75,
        interact_handle_opacity: 1.0,
        ..egui::style::ScrollStyle::thin()
    };

    let egui_theme = if pal.is_dark {
        egui::Theme::Dark
    } else {
        egui::Theme::Light
    };
    ctx.set_theme(egui_theme);
    ctx.set_style_of(egui_theme, style);
}

#[allow(dead_code)]
pub fn apply_classic_dark_theme(ctx: &egui::Context) {
    apply_theme(ctx, AppTheme::LmStudioClassic);
}

fn styled_button(
    ui: &mut Ui,
    label: &str,
    font_size: f32,
    fill: Color32,
    border: Color32,
    fg: Color32,
    corner: u8,
    min_size: Option<[f32; 2]>,
) -> egui::Response {
    let mut btn = egui::Button::new(RichText::new(label).size(font_size).color(fg))
        .fill(fill)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(corner);
    if let Some([w, h]) = min_size {
        btn = btn.min_size(egui::vec2(w, h));
    }
    ui.add(btn)
}

#[allow(dead_code)]
pub fn primary_blue_button(ui: &mut Ui, label: &str) -> egui::Response {
    let c = p();
    styled_button(
        ui,
        label,
        12.0,
        c.accent_blue,
        c.accent_blue_hover,
        c.text_on_accent,
        5,
        None,
    )
}

#[allow(dead_code)]
pub fn primary_blue_button_sized(ui: &mut Ui, label: &str, min_size: [f32; 2]) -> egui::Response {
    let c = p();
    styled_button(
        ui,
        label,
        12.0,
        c.accent_blue,
        c.accent_blue_hover,
        c.text_on_accent,
        5,
        Some(min_size),
    )
}

#[allow(dead_code)]
pub fn outline_button(ui: &mut Ui, label: &str) -> egui::Response {
    let c = p();
    styled_button(ui, label, 12.0, c.bg_input, c.border, c.text_primary, 4, None)
}

#[allow(dead_code)]
pub fn outline_button_sized(ui: &mut Ui, label: &str, min_size: [f32; 2]) -> egui::Response {
    let c = p();
    styled_button(
        ui,
        label,
        12.0,
        c.bg_input,
        c.border,
        c.text_primary,
        4,
        Some(min_size),
    )
}

#[allow(dead_code)]
pub fn tinted_outline_button(
    ui: &mut Ui,
    label: &str,
    fill: Color32,
    border: Color32,
    fg: Color32,
) -> egui::Response {
    styled_button(ui, label, 11.5, fill, border, fg, 4, None)
}

#[allow(dead_code)]
pub fn tinted_outline_button_sized(
    ui: &mut Ui,
    label: &str,
    fill: Color32,
    border: Color32,
    fg: Color32,
    min_size: [f32; 2],
) -> egui::Response {
    styled_button(ui, label, 11.5, fill, border, fg, 4, Some(min_size))
}

#[allow(dead_code)]
pub fn segmented_button(ui: &mut Ui, label: &str, selected: bool) -> egui::Response {
    let c = p();
    if selected {
        styled_button(
            ui,
            label,
            11.5,
            c.accent_blue,
            c.accent_blue_hover,
            c.text_on_accent,
            4,
            None,
        )
    } else {
        styled_button(
            ui,
            label,
            11.5,
            c.bg_input,
            c.border,
            c.text_secondary,
            4,
            None,
        )
    }
}

pub fn pill_badge(ui: &mut Ui, text: &str, bg: Color32, fg: Color32) {
    pill_badge_bordered(ui, text, bg, p().border, fg);
}

pub fn pill_badge_bordered(
    ui: &mut Ui,
    text: &str,
    bg: Color32,
    border: Color32,
    fg: Color32,
) {
    Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(4.0)
        .inner_margin(Margin::symmetric(8, 2))
        .show(ui, |ui| {
            ui.add(
                egui::Label::new(RichText::new(text).size(11.0).color(fg))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
        });
}

#[allow(dead_code)]
pub fn kv_pill_badge(
    ui: &mut Ui,
    key: &str,
    value: &str,
    bg: Color32,
    border: Color32,
    key_fg: Color32,
    val_fg: Color32,
) {
    Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(4.0)
        .inner_margin(Margin::symmetric(8, 2))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.label(RichText::new(key).size(10.5).color(key_fg));
                ui.label(RichText::new(value).size(11.0).color(val_fg));
            });
        });
}

pub fn param_key_pill(ui: &mut Ui, key: &str) {
    let c = p();
    Frame::new()
        .fill(c.accent_blue_pill_bg)
        .stroke(Stroke::new(1.0, c.accent_blue_border))
        .corner_radius(4.0)
        .inner_margin(Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(
                RichText::new(key)
                    .size(10.5)
                    .monospace()
                    .color(c.accent_blue_pill_fg),
            );
        });
}

#[allow(dead_code)]
pub fn indigo_button(ui: &mut Ui, label: &str) -> egui::Response {
    let c = p();
    styled_button(
        ui,
        label,
        12.0,
        c.accent_purple,
        c.accent_purple_hover,
        c.text_on_accent,
        5,
        None,
    )
}

#[allow(dead_code)]
pub fn green_outline_button(ui: &mut Ui, label: &str) -> egui::Response {
    let c = p();
    styled_button(
        ui,
        label,
        11.0,
        c.accent_green_bg,
        c.accent_green,
        c.accent_green,
        4,
        None,
    )
}

#[allow(dead_code)]
pub fn card_frame() -> Frame {
    let c = p();
    Frame::new()
        .fill(c.bg_card)
        .stroke(Stroke::new(1.0, c.border))
        .corner_radius(6.0)
        .inner_margin(15.0)
}

#[allow(dead_code)]
pub fn section_frame() -> Frame {
    let c = p();
    Frame::new()
        .fill(c.bg_panel)
        .stroke(Stroke::new(1.0, c.border))
        .corner_radius(6.0)
        .inner_margin(15.0)
}

#[allow(dead_code)]
pub fn input_frame() -> Frame {
    let c = p();
    Frame::new()
        .fill(c.bg_input)
        .stroke(Stroke::new(1.0, c.border))
        .corner_radius(5.0)
        .inner_margin(8.0)
}

#[allow(dead_code)]
pub fn ai_surface_frame() -> Frame {
    let c = p();
    if is_claude_theme() || is_orchord_theme() {
        let fill = if active_theme() == AppTheme::OrchordMidnightBlue {
            c.ai_glass_bg
        } else {
            c.bg_ai_surface
        };
        Frame::new()
            .fill(fill)
            .stroke(Stroke::new(1.0, c.border_subtle))
            .corner_radius(8.0)
            .inner_margin(Margin::symmetric(18, 14))
    } else {
        Frame::new()
            .fill(c.bg_ai_surface)
            .stroke(Stroke::new(1.0, c.border_subtle))
            .corner_radius(6.0)
            .inner_margin(Margin::symmetric(14, 10))
    }
}

#[allow(dead_code)]
pub fn selected_row_frame(selected: bool, hovered: bool) -> Frame {
    let c = p();
    let fill = if selected {
        c.selected_chat_bg
    } else if hovered {
        c.bg_hover
    } else {
        Color32::TRANSPARENT
    };
    Frame::new()
        .fill(fill)
        .corner_radius(4.0)
        .inner_margin(Margin::symmetric(8, 5))
}

/// Neutral fill + neutral border + text for model architecture/quant/size chips and tags.
pub fn arch_badge_colors(_arch: &str) -> (Color32, Color32, Color32) {
    let c = p();
    (c.tag_bg, c.tag_border, c.tag_fg)
}

/// Semantic status-only colors for hardware compatibility / fit badges.
pub fn fit_badge_colors(fit: FitStatus) -> (Color32, Color32, Color32) {
    let c = p();
    match fit {
        FitStatus::FullGpuOffload => (c.accent_green_bg, c.accent_green, c.accent_green),
        FitStatus::PartialGpuOffload | FitStatus::CpuRamOnly => {
            (c.accent_amber_bg, c.accent_amber, c.accent_amber_fg)
        }
        FitStatus::TooLarge => (c.accent_red_bg, c.accent_red, c.accent_red),
    }
}

#[cfg(test)]
pub(crate) fn theme_test_guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
fn srgb_channel_to_linear(c: u8) -> f64 {
    let cs = c as f64 / 255.0;
    if cs <= 0.04045 {
        cs / 12.92
    } else {
        ((cs + 0.055) / 1.055).powf(2.4)
    }
}

#[cfg(test)]
pub fn relative_luminance(col: Color32) -> f64 {
    0.2126 * srgb_channel_to_linear(col.r())
        + 0.7152 * srgb_channel_to_linear(col.g())
        + 0.0722 * srgb_channel_to_linear(col.b())
}

#[cfg(test)]
pub fn wcag_contrast_ratio(a: Color32, b: Color32) -> f64 {
    let la = relative_luminance(a);
    let lb = relative_luminance(b);
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_not_pure_black_or_white(name: &str, c: Color32) {
        if c.a() == 255 {
            assert_ne!(
                (c.r(), c.g(), c.b()),
                (255, 255, 255),
                "{name} must not be pure #FFFFFF"
            );
            assert_ne!(
                (c.r(), c.g(), c.b()),
                (0, 0, 0),
                "{name} must not be pure #000000"
            );
        }
    }

    fn verify_palette_no_pure_bw(p: &Palette, theme_name: &str) {
        for (field, c) in [
            ("bg_main", p.bg_main),
            ("bg_nav", p.bg_nav),
            ("bg_header", p.bg_header),
            ("bg_panel", p.bg_panel),
            ("bg_settings", p.bg_settings),
            ("bg_settings_inner", p.bg_settings_inner),
            ("bg_history", p.bg_history),
            ("bg_card", p.bg_card),
            ("bg_input", p.bg_input),
            ("bg_hero", p.bg_hero),
            ("bg_status", p.bg_status),
            ("bg_ai_surface", p.bg_ai_surface),
            ("border", p.border),
            ("text_primary", p.text_primary),
            ("text_secondary", p.text_secondary),
            ("text_muted", p.text_muted),
            ("text_on_accent", p.text_on_accent),
            ("text_on_danger", p.text_on_danger),
            ("accent_blue", p.accent_blue),
            ("heading_fg", p.heading_fg),
        ] {
            assert_not_pure_black_or_white(&format!("{theme_name}.{field}"), c);
        }
    }

    #[test]
    fn wcag_contrast_and_purity_pass_for_light_and_dark_palettes() {
        for (name, pal) in [
            ("Orchord Light", &ORCHORD_LIGHT_PALETTE),
            ("Orchord Dark", &ORCHORD_DARK_PALETTE),
        ] {
            verify_palette_no_pure_bw(pal, name);

            for (surf_name, surf) in [
                ("rail", pal.bg_nav),
                ("sidebar", pal.bg_history),
                ("canvas", pal.bg_main),
                ("card", pal.bg_card),
                ("input", pal.bg_input),
            ] {
                let body_r = wcag_contrast_ratio(pal.text_primary, surf);
                assert!(
                    (9.0..=14.0).contains(&body_r),
                    "{name} body text vs {surf_name} contrast {body_r:.2}:1 out of 9:1-14:1 range"
                );
                let muted_r = wcag_contrast_ratio(pal.text_muted, surf);
                assert!(
                    muted_r >= 4.5,
                    "{name} muted text vs {surf_name} contrast {muted_r:.2}:1 < 4.5:1"
                );
            }

            let on_acc = wcag_contrast_ratio(pal.text_on_accent, pal.accent_blue);
            assert!(
                on_acc >= 4.5,
                "{name} text_on_accent vs accent contrast {on_acc:.2}:1 < 4.5:1"
            );

            let green_card = wcag_contrast_ratio(pal.accent_green, pal.bg_card);
            let green_pill = wcag_contrast_ratio(pal.accent_green, pal.accent_green_bg);
            assert!(green_card >= 4.5 && green_pill >= 4.5, "{name} green contrast failed");

            let amber_card = wcag_contrast_ratio(pal.accent_amber_fg, pal.bg_card);
            let amber_pill = wcag_contrast_ratio(pal.accent_amber_fg, pal.accent_amber_bg);
            assert!(amber_card >= 4.5 && amber_pill >= 4.5, "{name} amber contrast failed");

            let red_card = wcag_contrast_ratio(pal.accent_red, pal.bg_card);
            let red_pill = wcag_contrast_ratio(pal.accent_red, pal.accent_red_bg);
            assert!(red_card >= 4.5 && red_pill >= 4.5, "{name} red contrast failed");
        }

        for (name, pal) in [
            ("Classic", &CLASSIC_PALETTE),
            ("MidnightBlue", &ORCHORD_MIDNIGHT_BLUE_PALETTE),
            ("ClaudeDark", &CLAUDE_DARK_PALETTE),
            ("ClaudeLight", &CLAUDE_LIGHT_PALETTE),
        ] {
            verify_palette_no_pure_bw(pal, name);
        }
    }

    #[test]
    fn dark_theme_tokens_and_visuals_match_spec() {
        let _guard = theme_test_guard();
        let classic = palette_for(AppTheme::LmStudioClassic);
        assert_eq!(classic.bg_main, Color32::from_rgb(0x16, 0x1B, 0x25));
        assert_eq!(classic.bg_nav, Color32::from_rgb(0x0D, 0x11, 0x16));
        assert_eq!(classic.bg_panel, Color32::from_rgb(0x20, 0x26, 0x2D));
        assert_eq!(classic.bg_card, Color32::from_rgb(0x25, 0x2C, 0x36));
        assert_eq!(classic.bg_input, Color32::from_rgb(0x11, 0x18, 0x21));
        assert_eq!(classic.bg_hero, Color32::from_rgb(0x1A, 0x21, 0x3A));
        assert_eq!(classic.border, Color32::from_rgb(0x34, 0x3C, 0x49));
        assert_eq!(classic.accent_blue, Color32::from_rgb(0x31, 0x59, 0xD7));
        assert_eq!(classic.selected_blue, Color32::from_rgb(0x26, 0x3F, 0x91));

        let ctx = egui::Context::default();
        apply_theme(&ctx, AppTheme::LmStudioClassic);
        let dark_style = ctx.style_of(egui::Theme::Dark);
        assert!(dark_style.visuals.dark_mode);
        assert_eq!(dark_style.visuals.panel_fill, classic.bg_main);

        apply_theme(&ctx, AppTheme::OrchordLight);
        let olight = ctx.style_of(egui::Theme::Light);
        assert!(!olight.visuals.dark_mode);
        assert_eq!(olight.visuals.panel_fill, ORCHORD_LIGHT_PALETTE.bg_main);

        apply_theme(&ctx, AppTheme::OrchordMidnightBlue);
        let oblu = ctx.style_of(egui::Theme::Dark);
        assert!(oblu.visuals.dark_mode);
        assert_eq!(oblu.visuals.panel_fill, ORCHORD_MIDNIGHT_BLUE_PALETTE.bg_main);

        apply_theme(&ctx, AppTheme::ClaudeLight);
        let light_style = ctx.style_of(egui::Theme::Light);
        assert!(!light_style.visuals.dark_mode);
        assert_eq!(light_style.visuals.panel_fill, CLAUDE_LIGHT_PALETTE.bg_main);

        apply_theme(&ctx, AppTheme::ClaudeDark);
        let cdark_style = ctx.style_of(egui::Theme::Dark);
        assert!(cdark_style.visuals.dark_mode);
        assert_eq!(cdark_style.visuals.panel_fill, CLAUDE_DARK_PALETTE.bg_main);

        // Restore Orchord Dark default.
        apply_theme(&ctx, AppTheme::OrchordMidnight);
    }
}
