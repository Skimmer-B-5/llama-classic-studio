#![windows_subsystem = "windows"]

mod app;
mod backend_updates;
mod fts;
mod gguf;
mod her;
mod hf;
mod icons;
mod markdown;
mod remote;
mod server;
mod splash_sim;
mod stats;
mod storage;
mod summarizer;
mod system_info;
mod theme;
mod types;
mod ui_chat;
mod ui_minimal;
mod ui_pages;
mod ui_settings;
mod ui_summary;

use app::{prepare_boot_data, LaunchOptions, StudioApp};
use std::sync::{atomic::AtomicBool, Arc};
use types::{AppTheme, NavTab};

#[derive(Debug, Clone, PartialEq)]
struct CliArgs {
    win_w: f32,
    win_h: f32,
    launch: LaunchOptions,
}

fn parse_nav_tab(value: &str) -> Option<NavTab> {
    match value.trim().to_ascii_lowercase().as_str() {
        "home" => Some(NavTab::Home),
        "search" => Some(NavTab::Search),
        "chat" => Some(NavTab::Chat),
        "her" => Some(NavTab::Her),
        "remote" | "mobile" | "mobileremote" | "mobile-remote" => Some(NavTab::MobileRemote),
        "mymodels" | "my-models" | "my_models" | "models" => Some(NavTab::MyModels),
        "localserver" | "local-server" | "local_server" | "server" => Some(NavTab::LocalServer),
        "multi" | "multimodel" | "multi-model" | "multi_model" => Some(NavTab::MultiModel),
        "settings" | "appsettings" | "app-settings" | "app_settings" => Some(NavTab::Settings),
        "stats" | "activity" | "memory" => Some(NavTab::Stats),
        _ => None,
    }
}

fn parse_cli_args_from<I, S>(args: I) -> CliArgs
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let args: Vec<String> = args.into_iter().map(|s| s.as_ref().to_string()).collect();
    let mut win_w = 1535.0_f32;
    let mut win_h = 863.0_f32;
    let mut launch = LaunchOptions::default();

    let mut i = 1;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--screenshot" && i + 2 < args.len() {
            if let Some((ws, hs)) = args[i + 1].split_once('x')
                && let (Ok(pw), Ok(ph)) = (ws.parse::<f32>(), hs.parse::<f32>())
            {
                win_w = pw.max(640.0);
                win_h = ph.max(480.0);
            }
            launch.screenshot_out = Some(args[i + 2].clone());
            i += 3;
            continue;
        }
        if arg == "--page" && i + 1 < args.len() {
            if let Some(tab) = parse_nav_tab(&args[i + 1]) {
                launch.initial_page = Some(tab);
            }
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--page=") {
            if let Some(tab) = parse_nav_tab(val) {
                launch.initial_page = Some(tab);
            }
            i += 1;
            continue;
        }
        if arg == "--search-query" && i + 1 < args.len() {
            launch.search_query = Some(args[i + 1].clone());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--search-query=") {
            launch.search_query = Some(val.to_string());
            i += 1;
            continue;
        }
        if arg == "--open-summary" {
            launch.open_summary = true;
            i += 1;
            continue;
        }
        if arg == "--story-demo" {
            launch.story_demo = true;
            i += 1;
            continue;
        }
        if arg == "--feature-demo" {
            launch.feature_demo = true;
            i += 1;
            continue;
        }
        if arg == "--open-downloads" {
            launch.open_downloads = true;
            i += 1;
            continue;
        }
        if arg == "--bench-profile" {
            launch.bench_profile = true;
            i += 1;
            continue;
        }
        if arg == "--no-splash" {
            launch.skip_splash = true;
            i += 1;
            continue;
        }
        if arg == "--bench-out" && i + 1 < args.len() {
            launch.bench_out = Some(args[i + 1].clone());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--bench-out=") {
            launch.bench_out = Some(val.to_string());
            i += 1;
            continue;
        }
        if arg == "--scale" && i + 1 < args.len() {
            if let Ok(s) = args[i + 1].parse::<f32>()
                && (0.5..=3.0).contains(&s)
            {
                launch.scale_factor = Some(s);
            }
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--scale=") {
            if let Ok(s) = val.parse::<f32>()
                && (0.5..=3.0).contains(&s)
            {
                launch.scale_factor = Some(s);
            }
            i += 1;
            continue;
        }
        if arg == "--theme" && i + 1 < args.len() {
            launch.theme = match args[i + 1].to_ascii_lowercase().as_str() {
                "midnight" | "orchord" | "orchord-midnight" => Some(AppTheme::OrchordMidnight),
                "white" | "light" | "orchord-light" => Some(AppTheme::OrchordLight),
                "midnight-blue" | "blue" | "gradient" | "orchord-blue" => {
                    Some(AppTheme::OrchordMidnightBlue)
                }
                "classic" | "lmstudio" => Some(AppTheme::Classic),
                "claude-light" => Some(AppTheme::Paper),
                "claude-dark" | "claude" | "dark" => Some(AppTheme::Charcoal),
                _ => None,
            };
            i += 2;
            continue;
        }
        i += 1;
    }

    CliArgs {
        win_w,
        win_h,
        launch,
    }
}

fn main() -> eframe::Result<()> {
    let log_dir = storage::app_data_dir();
    let crash_path = log_dir.join("crash.log");
    let _ = std::fs::remove_file(&crash_path);

    let crash_for_hook = crash_path.clone();
    std::panic::set_hook(Box::new(move |info| {
        let bt = std::backtrace::Backtrace::force_capture();
        let msg = format!("PANIC: {info}\n\n{bt}");
        let _ = std::fs::write(&crash_for_hook, &msg);
    }));

    let cli = parse_cli_args_from(std::env::args());
    let run_splash = !cli.launch.skip_splash
        && cli.launch.screenshot_out.is_none()
        && !cli.launch.bench_profile;

    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Orchord")
        .with_inner_size([cli.win_w, cli.win_h])
        .with_min_inner_size([1024.0, 640.0]);
    if let Ok(icon_data) =
        eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon_256.png"))
    {
        viewport = viewport.with_icon(std::sync::Arc::new(icon_data));
    }

    let launch = cli.launch;
    if run_splash {
        let app_ready = Arc::new(AtomicBool::new(false));
        let ready_clone = Arc::clone(&app_ready);
        let launch_clone = launch.clone();
        let boot_handle = std::thread::Builder::new()
            .name("orchord-boot".to_string())
            .spawn(move || prepare_boot_data(&launch_clone, Some(&ready_clone)))
            .expect("spawn boot thread");

        #[cfg(windows)]
        let splash_handle = match splash_sim::win32_host::show_and_wait_until_ready(
            app_ready,
            include_bytes!("../assets/orchord_logo.png"),
        ) {
            splash_sim::win32_host::SplashOutcome::Ready(h) => Some(h),
            splash_sim::win32_host::SplashOutcome::Aborted => return Ok(()),
            splash_sim::win32_host::SplashOutcome::Unavailable => None,
        };

        let boot = boot_handle.join().unwrap_or_else(|_| {
            prepare_boot_data(&launch, None)
        });
        let options = eframe::NativeOptions {
            viewport,
            centered: true,
            ..Default::default()
        };
        return eframe::run_native(
            "Orchord",
            options,
            Box::new(move |cc| {
                #[cfg(windows)]
                {
                    Ok(Box::new(StudioApp::from_boot(
                        cc,
                        launch,
                        boot,
                        splash_handle,
                    )))
                }
                #[cfg(not(windows))]
                {
                    Ok(Box::new(StudioApp::from_boot(cc, launch, boot)))
                }
            }),
        );
    }

    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    let res = eframe::run_native(
        "Orchord",
        options,
        Box::new(move |cc| Ok(Box::new(StudioApp::new(cc, launch)))),
    );
    if let Err(ref e) = res {
        let _ = std::fs::write(&crash_path, format!("EFRAME ERROR: {e:?}"));
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_defaults_are_noop_without_flags() {
        let parsed = parse_cli_args_from(["orchord.exe"]);
        assert_eq!(parsed.win_w, 1535.0);
        assert_eq!(parsed.win_h, 863.0);
        assert!(parsed.launch.screenshot_out.is_none());
        assert!(parsed.launch.initial_page.is_none());
        assert!(parsed.launch.search_query.is_none());
    }

    #[test]
    fn cli_parses_screenshot_page_and_search_query() {
        let parsed = parse_cli_args_from([
            "orchord.exe",
            "--page",
            "search",
            "--search-query",
            "nemomix",
            "--screenshot",
            "1024x640",
            "out.png",
        ]);
        assert_eq!(parsed.win_w, 1024.0);
        assert_eq!(parsed.win_h, 640.0);
        assert_eq!(parsed.launch.initial_page, Some(NavTab::Search));
        assert_eq!(parsed.launch.search_query.as_deref(), Some("nemomix"));
        assert_eq!(parsed.launch.screenshot_out.as_deref(), Some("out.png"));

        let parsed_eq = parse_cli_args_from([
            "orchord.exe",
            "--page=mymodels",
            "--search-query=qwen",
            "--scale=1.25",
        ]);
        assert_eq!(parsed_eq.launch.initial_page, Some(NavTab::MyModels));
        assert_eq!(parsed_eq.launch.search_query.as_deref(), Some("qwen"));
        assert_eq!(parsed_eq.launch.scale_factor, Some(1.25));

        let parsed_scale = parse_cli_args_from(["orchord.exe", "--scale", "1.5"]);
        assert_eq!(parsed_scale.launch.scale_factor, Some(1.5));
    }

    #[test]
    fn cli_rejects_out_of_range_scale_and_parses_bench_flags() {
        let bad_scale = parse_cli_args_from(["orchord.exe", "--scale", "9.5"]);
        assert!(bad_scale.launch.scale_factor.is_none());

        let bench = parse_cli_args_from([
            "orchord.exe",
            "--bench-profile",
            "--bench-out=bench.txt",
        ]);
        assert!(bench.launch.bench_profile);
        assert_eq!(bench.launch.bench_out.as_deref(), Some("bench.txt"));
    }
}
