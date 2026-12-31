use egui::{vec2, Color32, Image, Response, RichText, Stroke, Ui};

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Icon {
    Home,
    Search,
    Chat,
    ChatAlt,
    MultiModel,
    Compare,
    LocalServer,
    MyModels,
    Add,
    Copy,
    Edit,
    Delete,
    Branch,
    Settings,
    Eject,
    Upload,
    Attach,
    Refresh,
    Replay,
    Play,
    Continue,
    Send,
    Stop,
    ChevronDown,
    ChevronRight,
    ChevronLeft,
    ArrowRight,
    Info,
    Download,
    DockLeft,
    DockRight,
    Close,
    Check,
    Tune,
    Bolt,
    Description,
    WandSparkles,
    Stats,
    Pause,
    Her,
    Mobile,
}

impl Icon {
    pub fn data(&self) -> (&'static str, &'static [u8]) {
        match self {
            Self::Home => ("bytes://icons/home.svg", include_bytes!("../assets/icons/home.svg")),
            Self::Search => ("bytes://icons/search.svg", include_bytes!("../assets/icons/search.svg")),
            Self::Chat => ("bytes://icons/chat_bubble.svg", include_bytes!("../assets/icons/chat_bubble.svg")),
            Self::ChatAlt => ("bytes://icons/chat.svg", include_bytes!("../assets/icons/chat.svg")),
            Self::MultiModel => ("bytes://icons/auto_fix_high.svg", include_bytes!("../assets/icons/auto_fix_high.svg")),
            Self::Compare => ("bytes://icons/compare.svg", include_bytes!("../assets/icons/compare.svg")),
            Self::LocalServer => ("bytes://icons/swap_horiz.svg", include_bytes!("../assets/icons/swap_horiz.svg")),
            Self::MyModels => ("bytes://icons/folder.svg", include_bytes!("../assets/icons/folder.svg")),
            Self::Add => ("bytes://icons/add.svg", include_bytes!("../assets/icons/add.svg")),
            Self::Copy => ("bytes://icons/content_copy.svg", include_bytes!("../assets/icons/content_copy.svg")),
            Self::Edit => ("bytes://icons/edit.svg", include_bytes!("../assets/icons/edit.svg")),
            Self::Delete => ("bytes://icons/delete.svg", include_bytes!("../assets/icons/delete.svg")),
            Self::Branch => ("bytes://icons/call_split.svg", include_bytes!("../assets/icons/call_split.svg")),
            Self::Settings => ("bytes://icons/settings.svg", include_bytes!("../assets/icons/settings.svg")),
            Self::Eject => ("bytes://icons/eject.svg", include_bytes!("../assets/icons/eject.svg")),
            Self::Upload => ("bytes://icons/upload.svg", include_bytes!("../assets/icons/upload.svg")),
            Self::Attach => ("bytes://icons/attach_file.svg", include_bytes!("../assets/icons/attach_file.svg")),
            Self::Refresh => ("bytes://icons/refresh.svg", include_bytes!("../assets/icons/refresh.svg")),
            Self::Replay => ("bytes://icons/replay.svg", include_bytes!("../assets/icons/replay.svg")),
            Self::Play => ("bytes://icons/play_arrow.svg", include_bytes!("../assets/icons/play_arrow.svg")),
            Self::Continue => ("bytes://icons/fast_forward.svg", include_bytes!("../assets/icons/fast_forward.svg")),
            Self::Send => ("bytes://icons/send.svg", include_bytes!("../assets/icons/send.svg")),
            Self::Stop => ("bytes://icons/stop.svg", include_bytes!("../assets/icons/stop.svg")),
            Self::ChevronDown => ("bytes://icons/keyboard_arrow_down.svg", include_bytes!("../assets/icons/keyboard_arrow_down.svg")),
            Self::ChevronRight => ("bytes://icons/keyboard_arrow_right.svg", include_bytes!("../assets/icons/keyboard_arrow_right.svg")),
            Self::ChevronLeft => ("bytes://icons/chevron_left.svg", include_bytes!("../assets/icons/chevron_left.svg")),
            Self::ArrowRight => ("bytes://icons/chevron_right.svg", include_bytes!("../assets/icons/chevron_right.svg")),
            Self::Info => ("bytes://icons/info.svg", include_bytes!("../assets/icons/info.svg")),
            Self::Download => ("bytes://icons/download.svg", include_bytes!("../assets/icons/download.svg")),
            Self::DockLeft => ("bytes://icons/dock_to_left.svg", include_bytes!("../assets/icons/dock_to_left.svg")),
            Self::DockRight => ("bytes://icons/dock_to_right.svg", include_bytes!("../assets/icons/dock_to_right.svg")),
            Self::Close => ("bytes://icons/close.svg", include_bytes!("../assets/icons/close.svg")),
            Self::Check => ("bytes://icons/check.svg", include_bytes!("../assets/icons/check.svg")),
            Self::Tune => ("bytes://icons/tune.svg", include_bytes!("../assets/icons/tune.svg")),
            Self::Bolt => ("bytes://icons/bolt.svg", include_bytes!("../assets/icons/bolt.svg")),
            Self::Description => ("bytes://icons/description.svg", include_bytes!("../assets/icons/description.svg")),
            Self::WandSparkles => ("bytes://icons/wand_sparkles.svg", include_bytes!("../assets/icons/wand_sparkles.svg")),
            Self::Stats => ("bytes://icons/bar_chart.svg", include_bytes!("../assets/icons/bar_chart.svg")),
            Self::Pause => ("bytes://icons/pause.svg", include_bytes!("../assets/icons/pause.svg")),
            Self::Her => ("bytes://icons/her_cell.svg", include_bytes!("../assets/icons/her_cell.svg")),
            Self::Mobile => ("bytes://icons/smartphone.svg", include_bytes!("../assets/icons/smartphone.svg")),
        }
    }
}

pub fn svg_image(icon: Icon, size_px: f32, tint: Color32) -> Image<'static> {
    let (uri, bytes) = icon.data();
    Image::from_bytes(uri, bytes)
        .fit_to_exact_size(vec2(size_px, size_px))
        .tint(tint)
}

pub fn orchord_logo(size_px: f32) -> Image<'static> {
    Image::from_bytes(
        "bytes://assets/orchord_logo.png",
        include_bytes!("../assets/orchord_logo.png"),
    )
    .fit_to_exact_size(vec2(size_px, size_px))
}

pub fn claude_fluffy_logo(size_px: f32) -> Image<'static> {
    Image::from_bytes(
        "bytes://assets/claude_fluffy_logo.png",
        include_bytes!("../assets/claude_fluffy_logo.png"),
    )
    .fit_to_exact_size(vec2(size_px, size_px))
}

pub fn claude_llama_mascot(size_px: f32) -> Image<'static> {
    Image::from_bytes(
        "bytes://assets/claude_llama_mascot.png",
        include_bytes!("../assets/claude_llama_mascot.png"),
    )
    .fit_to_exact_size(vec2(size_px, size_px))
}

#[allow(clippy::too_many_arguments)]
pub fn icon_button(
    ui: &mut Ui,
    icon: Icon,
    icon_px: f32,
    btn_size: [f32; 2],
    fill: Color32,
    stroke: Stroke,
    tint: Color32,
    corner: u8,
) -> Response {
    let btn = egui::Button::image(svg_image(icon, icon_px, tint))
        .fill(fill)
        .stroke(stroke)
        .corner_radius(corner)
        .min_size(vec2(btn_size[0], btn_size[1]));
    ui.add(btn)
}

pub fn subtle_icon_button(ui: &mut Ui, icon: Icon, icon_px: f32, tint: Color32, hover: &str) -> Response {
    let btn = egui::Button::image(svg_image(icon, icon_px, tint))
        .fill(Color32::TRANSPARENT)
        .stroke(Stroke::NONE)
        .corner_radius(4)
        .min_size(vec2(icon_px + 6.0, icon_px + 6.0));
    ui.add(btn).on_hover_text(hover)
}

#[allow(clippy::too_many_arguments)]
pub fn icon_text_button(
    ui: &mut Ui,
    icon: Icon,
    label: &str,
    icon_px: f32,
    font_size: f32,
    min_size: [f32; 2],
    fill: Color32,
    stroke: Stroke,
    text_color: Color32,
    icon_tint: Color32,
    corner: u8,
) -> Response {
    let btn = egui::Button::image_and_text(
        svg_image(icon, icon_px, icon_tint),
        RichText::new(label).size(font_size).color(text_color),
    )
    .fill(fill)
    .stroke(stroke)
    .corner_radius(corner)
    .min_size(vec2(min_size[0], min_size[1]));
    ui.add(btn)
}

/// Button with text on the left and a trailing icon on the right (e.g. `Download ⬇`, `Save Settings as Preset 📄`).
#[allow(dead_code, clippy::too_many_arguments)]
pub fn text_icon_button(
    ui: &mut Ui,
    label: &str,
    icon: Icon,
    icon_px: f32,
    font_size: f32,
    min_size: [f32; 2],
    fill: Color32,
    stroke: Stroke,
    text_color: Color32,
    icon_tint: Color32,
    corner: u8,
) -> Response {
    let btn = egui::Button::new((
        RichText::new(label).size(font_size).color(text_color),
        svg_image(icon, icon_px, icon_tint),
    ))
    .fill(fill)
    .stroke(stroke)
    .corner_radius(corner)
    .min_size(vec2(min_size[0], min_size[1]));
    ui.add(btn)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_embedded_svgs_are_valid_white_markup() {
        let all = [
            Icon::Home,
            Icon::Search,
            Icon::Chat,
            Icon::ChatAlt,
            Icon::MultiModel,
            Icon::Compare,
            Icon::LocalServer,
            Icon::MyModels,
            Icon::Add,
            Icon::Copy,
            Icon::Edit,
            Icon::Delete,
            Icon::Branch,
            Icon::Settings,
            Icon::Eject,
            Icon::Upload,
            Icon::Attach,
            Icon::Refresh,
            Icon::Replay,
            Icon::Play,
            Icon::Continue,
            Icon::Send,
            Icon::Stop,
            Icon::ChevronDown,
            Icon::ChevronRight,
            Icon::ChevronLeft,
            Icon::ArrowRight,
            Icon::Info,
            Icon::Download,
            Icon::DockLeft,
            Icon::DockRight,
            Icon::Close,
            Icon::Check,
            Icon::Tune,
            Icon::Bolt,
            Icon::Description,
            Icon::WandSparkles,
            Icon::Stats,
            Icon::Pause,
            Icon::Her,
        ];
        for icon in all {
            let (uri, bytes) = icon.data();
            let s = std::str::from_utf8(bytes).expect("valid utf-8 svg");
            assert!(uri.starts_with("bytes://icons/"));
            assert!(s.contains("<svg") && s.contains("</svg>"), "bad svg {uri}");
        }
    }
}
