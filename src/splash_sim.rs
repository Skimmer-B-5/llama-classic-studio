use std::f32::consts::TAU;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SplashPhase {
    Emerging(f32),   // 0.0 -> 0.55s: burst out of center
    Lingering(f32),  // loops indefinitely until `app_ready` == true
    Converging(f32), // 0.0 -> 1.15s: fluid settles into exact logo
    StiffHold(f32),  // 0.0 -> 0.55s: 100% static crisp logo before maximize
    Finished,        // close splash, show main window maximized
}

struct Particle {
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    tx: f32,
    ty: f32,
    target_rgba: [u8; 4],
    orbit_radius: f32,
    orbit_angle: f32,
    phase_offset: f32,
    size: f32,
}

pub struct OrchidSplash {
    pub width: u32,
    pub height: u32,
    pub phase: SplashPhase,
    pub framebuffer: Vec<u8>, // Straight RGBA8 output with true alpha channel for layered transparency
    logo_rgba: Vec<u8>,       // Pre-scaled crisp reference logo
    particles: Vec<Particle>,
    app_ready: Arc<AtomicBool>,
    cx: f32,
    cy: f32,
    max_radius: f32,
    time: f32,
}

impl OrchidSplash {
    /// Embeds `orchord_logo.png` at native HD resolution and samples ~8,500 contour-weighted particles.
    pub fn new(width: u32, height: u32, app_ready: Arc<AtomicBool>, logo_bytes: &[u8]) -> Self {
        let img = image::load_from_memory(logo_bytes)
            .expect("Invalid orchord_logo.png")
            .resize(
                (width as f32 * 0.72) as u32,
                (height as f32 * 0.72) as u32,
                image::imageops::FilterType::Lanczos3,
            )
            .to_rgba8();

        let (iw, ih) = img.dimensions();
        let ox = ((width - iw) / 2) as i32;
        let oy = ((height - ih) / 2) as i32;

        // Pre-composite the crisp reference logo onto a transparent centered RGBA buffer
        let mut logo_rgba = vec![0u8; (width * height * 4) as usize];
        let mut opaque_pixels = Vec::with_capacity(48_000);

        for y in 0..ih {
            for x in 0..iw {
                let p = img.get_pixel(x, y).0;
                if p[3] > 16 {
                    let gx = (x as i32 + ox) as u32;
                    let gy = (y as i32 + oy) as u32;
                    let idx = ((gy * width + gx) * 4) as usize;
                    logo_rgba[idx..idx + 4].copy_from_slice(&p);

                    let is_edge = x == 0
                        || y == 0
                        || x + 1 == iw
                        || y + 1 == ih
                        || img.get_pixel(x - 1, y).0[3] < 120
                        || img.get_pixel(x + 1, y).0[3] < 120
                        || img.get_pixel(x, y - 1).0[3] < 120
                        || img.get_pixel(x, y + 1).0[3] < 120;

                    opaque_pixels.push((gx as f32, gy as f32, p, is_edge));
                }
            }
        }

        let cx = width as f32 * 0.5;
        let cy = height as f32 * 0.54;
        let max_radius = (iw.max(ih) as f32) * 0.52;

        let target_count = 8_500usize;
        let mut particles = Vec::with_capacity(target_count);
        let mut seed: u64 = 0x5EED_CAFE_1337_BEEF;

        let mut next_f32 = || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed as f64 / u64::MAX as f64) as f32
        };

        let speed_scale = (width as f32 / 520.0).max(1.0);
        let len = opaque_pixels.len().max(1);
        while particles.len() < target_count {
            let (tx, ty, rgba, is_edge) = opaque_pixels[(next_f32() * len as f32) as usize % len];
            if !is_edge && next_f32() > 0.42 {
                continue;
            }
            let dx = tx - cx;
            let dy = ty - cy;
            let angle = dy.atan2(dx);

            particles.push(Particle {
                x: cx + (next_f32() - 0.5) * 6.0 * speed_scale,
                y: cy + (next_f32() - 0.5) * 6.0 * speed_scale,
                vx: angle.cos() * (32.0 + next_f32() * 64.0) * speed_scale,
                vy: angle.sin() * (32.0 + next_f32() * 64.0) * speed_scale,
                tx,
                ty,
                target_rgba: rgba,
                orbit_radius: 18.0 * speed_scale + next_f32() * (max_radius * 0.54),
                orbit_angle: next_f32() * TAU,
                phase_offset: next_f32() * TAU,
                size: if is_edge { 1.15 } else { 1.65 },
            });
        }

        Self {
            width,
            height,
            phase: SplashPhase::Emerging(0.0),
            framebuffer: vec![0u8; (width * height * 4) as usize],
            logo_rgba,
            particles,
            app_ready,
            cx,
            cy,
            max_radius,
            time: 0.0,
        }
    }

    /// Returns `true` when the splash is finished and the main app should maximize.
    pub fn tick(&mut self, dt: f32) -> bool {
        let dt = dt.clamp(0.001, 0.033);
        self.time += dt;
        let ready = self.app_ready.load(Ordering::Acquire);

        // 1. Advance state machine
        match self.phase {
            SplashPhase::Emerging(t) => {
                let next = t + dt;
                if next >= 0.55 {
                    self.phase = if ready {
                        SplashPhase::Converging(0.0)
                    } else {
                        SplashPhase::Lingering(0.0)
                    };
                } else {
                    self.phase = SplashPhase::Emerging(next);
                }
            }
            SplashPhase::Lingering(t) => {
                if ready {
                    self.phase = SplashPhase::Converging(0.0);
                } else {
                    self.phase = SplashPhase::Lingering(t + dt);
                }
            }
            SplashPhase::Converging(t) => {
                let next = t + dt;
                if next >= 1.15 {
                    self.phase = SplashPhase::StiffHold(0.0);
                } else {
                    self.phase = SplashPhase::Converging(next);
                }
            }
            SplashPhase::StiffHold(t) => {
                let next = t + dt;
                if next >= 0.55 {
                    self.phase = SplashPhase::Finished;
                    self.framebuffer.copy_from_slice(&self.logo_rgba);
                    return true;
                } else {
                    self.phase = SplashPhase::StiffHold(next);
                }
            }
            SplashPhase::Finished => return true,
        }

        // 2. Clear to 100% transparent (RGBA = 0,0,0,0) — only logo & blue particles appear over desktop
        self.framebuffer.fill(0);

        // 3. Stiff lock-in: 100% crisp transparent-background static logo
        if matches!(self.phase, SplashPhase::StiffHold(_)) {
            self.framebuffer.copy_from_slice(&self.logo_rgba);
            return false;
        }

        // 4. Physics & fluid curl field (FPS-independent damping so 120–144 FPS runs at exact pace)
        let (converge_p, static_alpha) = match self.phase {
            SplashPhase::Converging(t) => {
                let p = (t / 1.15).clamp(0.0, 1.0);
                let fade = ((p - 0.68) / 0.28).clamp(0.0, 1.0);
                (p, fade * fade * (3.0 - 2.0 * fade))
            }
            _ => (0.0, 0.0),
        };

        let particle_alpha = 1.0 - static_alpha;
        let w = self.width as i32;
        let h = self.height as i32;
        let res_scale = (self.width as f32 / 520.0).max(1.0);
        let curl_freq = 0.018 / res_scale;
        let fps60_exp = dt * 60.0;

        for p in &mut self.particles {
            let nx = (p.x - self.cx) * curl_freq;
            let ny = (p.y - self.cy) * curl_freq;
            let curl_x = (ny * 2.1 + self.time * 1.4 + p.phase_offset).sin()
                + (nx * 1.3 - self.time * 0.9).cos() * 0.6;
            let curl_y = (nx * 2.1 - self.time * 1.3 + p.phase_offset).cos()
                - (ny * 1.3 + self.time * 1.1).sin() * 0.6;

            if converge_p == 0.0 {
                p.orbit_angle += dt * (0.45 + 0.35 * (p.phase_offset.sin() * 0.5 + 0.5));
                let anchor_x = self.cx + p.orbit_angle.cos() * p.orbit_radius;
                let anchor_y = self.cy + p.orbit_angle.sin() * p.orbit_radius;

                p.vx += ((anchor_x - p.x) * 2.4 + curl_x * 65.0 * res_scale) * dt;
                p.vy += ((anchor_y - p.y) * 2.4 + curl_y * 65.0 * res_scale) * dt;
                let damp = 0.92_f32.powf(fps60_exp);
                p.vx *= damp;
                p.vy *= damp;
            } else {
                let ease = converge_p * converge_p;
                let spring = 9.0 + ease * 52.0;
                let turb = (1.0 - converge_p).powi(2) * 95.0 * res_scale;

                p.vx += ((p.tx - p.x) * spring + curl_x * turb) * dt;
                p.vy += ((p.ty - p.y) * spring + curl_y * turb) * dt;

                let damp = (0.86 - ease * 0.24).powf(fps60_exp);
                p.vx *= damp;
                p.vy *= damp;
            }

            p.x += p.vx * dt;
            p.y += p.vy * dt;

            if particle_alpha <= 0.01 {
                continue;
            }

            let dist = ((p.x - self.cx).powi(2) + (p.y - self.cy).powi(2)).sqrt();
            let edge_t = (dist / self.max_radius).clamp(0.0, 1.0);
            let blend = (edge_t * 0.72 + converge_p * 0.68).clamp(0.0, 1.0);

            // Rich royal-blue core (#2563EB) transitioning dynamically into exact PNG edge pigment
            let r = 37.0 + (p.target_rgba[0] as f32 - 37.0) * blend;
            let g = 99.0 + (p.target_rgba[1] as f32 - 99.0) * blend;
            let b = 235.0 + (p.target_rgba[2] as f32 - 235.0) * blend;
            let base_a = (p.target_rgba[3] as f32 / 255.0) * particle_alpha;

            let ix = p.x.round() as i32;
            let iy = p.y.round() as i32;
            let rad = if p.size * res_scale > 1.8 { 1 } else { 0 };

            for dy in -rad..=rad {
                for dx in -rad..=rad {
                    let px = ix + dx;
                    let py = iy + dy;
                    if px >= 0 && px < w && py >= 0 && py < h {
                        let falloff = if dx == 0 && dy == 0 {
                            1.0
                        } else if dx.abs() + dy.abs() == 1 {
                            0.72
                        } else {
                            0.38
                        };
                        let sa = (base_a * falloff).clamp(0.0, 1.0);
                        let idx = ((py * w + px) * 4) as usize;
                        let da = self.framebuffer[idx + 3] as f32 / 255.0;
                        let out_a = sa + da * (1.0 - sa);
                        if out_a > 0.002 {
                            let inv_out = 1.0 / out_a;
                            let one_minus_sa = 1.0 - sa;
                            self.framebuffer[idx] = ((r * sa
                                + self.framebuffer[idx] as f32 * da * one_minus_sa)
                                * inv_out)
                                .round() as u8;
                            self.framebuffer[idx + 1] = ((g * sa
                                + self.framebuffer[idx + 1] as f32 * da * one_minus_sa)
                                * inv_out)
                                .round() as u8;
                            self.framebuffer[idx + 2] = ((b * sa
                                + self.framebuffer[idx + 2] as f32 * da * one_minus_sa)
                                * inv_out)
                                .round() as u8;
                            self.framebuffer[idx + 3] = (out_a * 255.0).round() as u8;
                        }
                    }
                }
            }
        }

        if static_alpha > 0.0 {
            self.blend_static_logo(static_alpha);
        }

        false
    }

    fn blend_static_logo(&mut self, opacity: f32) {
        for i in (0..self.framebuffer.len()).step_by(4) {
            let sa = (self.logo_rgba[i + 3] as f32 / 255.0) * opacity;
            if sa <= 0.004 {
                continue;
            }
            let da = self.framebuffer[i + 3] as f32 / 255.0;
            let out_a = sa + da * (1.0 - sa);
            if out_a > 0.004 {
                let inv_out = 1.0 / out_a;
                let one_minus_sa = 1.0 - sa;
                self.framebuffer[i] = ((self.logo_rgba[i] as f32 * sa
                    + self.framebuffer[i] as f32 * da * one_minus_sa)
                    * inv_out)
                    .round() as u8;
                self.framebuffer[i + 1] = ((self.logo_rgba[i + 1] as f32 * sa
                    + self.framebuffer[i + 1] as f32 * da * one_minus_sa)
                    * inv_out)
                    .round() as u8;
                self.framebuffer[i + 2] = ((self.logo_rgba[i + 2] as f32 * sa
                    + self.framebuffer[i + 2] as f32 * da * one_minus_sa)
                    * inv_out)
                    .round() as u8;
                self.framebuffer[i + 3] = (out_a * 255.0).round() as u8;
            }
        }
    }
}

/// Pure-CPU per-pixel transparent Win32 layered splash window (0 MB VRAM, HD, high FPS).
#[cfg(windows)]
pub mod win32_host {
    use super::OrchidSplash;
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
    use std::sync::{mpsc, Arc};
    use std::time::{Duration, Instant};

    const BASE_LOGICAL_SIZE: f32 = 580.0;
    const WS_POPUP: u32 = 0x8000_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const WS_EX_LAYERED: u32 = 0x0008_0000;
    const WS_EX_TOPMOST: u32 = 0x0000_0008;
    const WS_EX_TOOLWINDOW: u32 = 0x0000_0080;
    const WS_EX_NOACTIVATE: u32 = 0x0800_0000;
    const SM_CXSCREEN: i32 = 0;
    const SM_CYSCREEN: i32 = 1;
    const PM_REMOVE: u32 = 0x0001;
    const WM_DESTROY: u32 = 0x0002;
    const WM_CLOSE: u32 = 0x0010;
    const WM_QUIT: u32 = 0x0012;
    const WM_KEYDOWN: u32 = 0x0100;
    const VK_ESCAPE: usize = 0x1B;
    const BI_RGB: u32 = 0;
    const DIB_RGB_COLORS: u32 = 0;
    const IDC_ARROW: usize = 32512;
    const LOGPIXELSX: i32 = 88;
    const AC_SRC_OVER: u8 = 0x00;
    const AC_SRC_ALPHA: u8 = 0x01;
    const ULW_ALPHA: u32 = 0x0000_0002;

    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct Size {
        cx: i32,
        cy: i32,
    }

    #[repr(C)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    struct GuiThreadInfo {
        cb_size: u32,
        flags: u32,
        hwnd_active: isize,
        hwnd_focus: isize,
        hwnd_capture: isize,
        hwnd_menu_owner: isize,
        hwnd_move_size: isize,
        hwnd_caret: isize,
        rc_caret: Rect,
    }

    #[repr(C)]
    struct BlendFunction {
        blend_op: u8,
        blend_flags: u8,
        source_constant_alpha: u8,
        alpha_format: u8,
    }

    #[repr(C)]
    struct Msg {
        hwnd: isize,
        message: u32,
        w_param: usize,
        l_param: isize,
        time: u32,
        pt: Point,
        l_private: u32,
    }

    #[repr(C)]
    struct WndClassExW {
        cb_size: u32,
        style: u32,
        lpfn_wnd_proc: Option<unsafe extern "system" fn(isize, u32, usize, isize) -> isize>,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: isize,
        h_icon: isize,
        h_cursor: isize,
        hbr_background: isize,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: isize,
    }

    #[repr(C)]
    struct BitmapInfoHeader {
        bi_size: u32,
        bi_width: i32,
        bi_height: i32,
        bi_planes: u16,
        bi_bit_count: u16,
        bi_compression: u32,
        bi_size_image: u32,
        bi_x_pels_per_meter: i32,
        bi_y_pels_per_meter: i32,
        bi_clr_used: u32,
        bi_clr_important: u32,
    }

    #[repr(C)]
    struct BitmapInfo {
        bmi_header: BitmapInfoHeader,
        bmi_colors: [u32; 1],
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(lp_module_name: *const u16) -> isize;
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> isize;
        fn GetProcAddress(h_module: isize, lp_proc_name: *const u8) -> *const c_void;
        fn GetCurrentThreadId() -> u32;
        fn GetCurrentProcessId() -> u32;
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn RegisterClassExW(lpwcx: *const WndClassExW) -> u16;
        fn CreateWindowExW(
            dw_ex_style: u32,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: u32,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            h_wnd_parent: isize,
            h_menu: isize,
            h_instance: isize,
            lp_param: *mut c_void,
        ) -> isize;
        fn DefWindowProcW(h_wnd: isize, msg: u32, w_param: usize, l_param: isize) -> isize;
        fn DestroyWindow(h_wnd: isize) -> i32;
        fn PeekMessageW(
            lp_msg: *mut Msg,
            h_wnd: isize,
            w_msg_filter_min: u32,
            w_msg_filter_max: u32,
            w_remove_msg: u32,
        ) -> i32;
        fn TranslateMessage(lp_msg: *const Msg) -> i32;
        fn DispatchMessageW(lp_msg: *const Msg) -> isize;
        fn PostQuitMessage(n_exit_code: i32);
        fn PostMessageW(h_wnd: isize, msg: u32, w_param: usize, l_param: isize) -> i32;
        fn GetDC(h_wnd: isize) -> isize;
        fn ReleaseDC(h_wnd: isize, h_dc: isize) -> i32;
        fn GetSystemMetrics(n_index: i32) -> i32;
        fn LoadCursorW(h_instance: isize, lp_cursor_name: *const u16) -> isize;
        fn UnregisterClassW(lp_class_name: *const u16, h_instance: isize) -> i32;
        fn GetGUIThreadInfo(id_thread: u32, pgui: *mut GuiThreadInfo) -> i32;
        fn GetForegroundWindow() -> isize;
        fn GetWindowThreadProcessId(h_wnd: isize, lpdw_process_id: *mut u32) -> u32;
        fn SetForegroundWindow(h_wnd: isize) -> i32;
        fn SetFocus(h_wnd: isize) -> isize;
        fn UpdateLayeredWindow(
            h_wnd: isize,
            hdc_dst: isize,
            ppt_dst: *const Point,
            psize: *const Size,
            hdc_src: isize,
            ppt_src: *const Point,
            cr_key: u32,
            pblend: *const BlendFunction,
            dw_flags: u32,
        ) -> i32;
    }

    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn CreateCompatibleDC(hdc: isize) -> isize;
        fn DeleteDC(hdc: isize) -> i32;
        fn SelectObject(hdc: isize, h: isize) -> isize;
        fn DeleteObject(ho: isize) -> i32;
        fn GetDeviceCaps(hdc: isize, index: i32) -> i32;
        fn CreateDIBSection(
            hdc: isize,
            pbmi: *const BitmapInfo,
            usage: u32,
            ppv_bits: *mut *mut c_void,
            h_section: isize,
            offset: u32,
        ) -> isize;
    }

    unsafe extern "system" fn splash_wnd_proc(
        hwnd: isize,
        msg: u32,
        w_param: usize,
        l_param: isize,
    ) -> isize {
        match msg {
            WM_KEYDOWN if w_param == VK_ESCAPE => {
                unsafe {
                    PostMessageW(hwnd, WM_CLOSE, 0, 0);
                }
                0
            }
            WM_CLOSE => {
                unsafe {
                    DestroyWindow(hwnd);
                }
                0
            }
            WM_DESTROY => {
                unsafe {
                    PostQuitMessage(0);
                }
                0
            }
            _ => unsafe { DefWindowProcW(hwnd, msg, w_param, l_param) },
        }
    }

    pub fn become_dpi_aware_early() {
        let user32: Vec<u16> = "user32.dll\0".encode_utf16().collect();
        unsafe {
            let hmod = GetModuleHandleW(user32.as_ptr());
            if hmod != 0 {
                let proc = GetProcAddress(hmod, c"SetProcessDpiAwarenessContext".as_ptr().cast());
                if !proc.is_null() {
                    let f: extern "system" fn(isize) -> i32 = std::mem::transmute(proc);
                    let _ = f(-4isize);
                }
            }
        }
    }

    fn set_timer_resolution_1ms(enable: bool) {
        let winmm: Vec<u16> = "winmm.dll\0".encode_utf16().collect();
        unsafe {
            let hmod = LoadLibraryW(winmm.as_ptr());
            if hmod != 0 {
                let name = if enable {
                    c"timeBeginPeriod".as_ptr().cast()
                } else {
                    c"timeEndPeriod".as_ptr().cast()
                };
                let proc = GetProcAddress(hmod, name);
                if !proc.is_null() {
                    let f: extern "system" fn(u32) -> u32 = std::mem::transmute(proc);
                    let _ = f(1);
                }
            }
        }
    }

    fn system_dpi_scale() -> f32 {
        let user32: Vec<u16> = "user32.dll\0".encode_utf16().collect();
        unsafe {
            let hmod = GetModuleHandleW(user32.as_ptr());
            if hmod != 0 {
                let proc = GetProcAddress(hmod, c"GetDpiForSystem".as_ptr().cast());
                if !proc.is_null() {
                    let f: extern "system" fn() -> u32 = std::mem::transmute(proc);
                    let dpi = f();
                    if dpi >= 72 {
                        return dpi as f32 / 96.0;
                    }
                }
            }
            let dc = GetDC(0);
            if dc != 0 {
                let dpi = GetDeviceCaps(dc, LOGPIXELSX);
                ReleaseDC(0, dc);
                if dpi >= 72 {
                    return dpi as f32 / 96.0;
                }
            }
        }
        1.0
    }

    pub enum SplashOutcome {
        Ready(SplashHandle),
        Aborted,
        Unavailable,
    }

    pub struct SplashHandle {
        hwnd: Arc<AtomicIsize>,
        join: Option<std::thread::JoinHandle<()>>,
    }

    impl SplashHandle {
        pub fn close(&self) {
            let h = self.hwnd.load(Ordering::Acquire);
            if h != 0 {
                unsafe {
                    PostMessageW(h, WM_CLOSE, 0, 0);
                }
            }
        }

        pub fn join(mut self) {
            self.close();
            if let Some(j) = self.join.take() {
                let _ = j.join();
            }
        }
    }

    pub fn is_current_process_foreground() -> bool {
        unsafe {
            let fg = GetForegroundWindow();
            if fg == 0 {
                return false;
            }
            let mut fg_pid = 0u32;
            let _ = GetWindowThreadProcessId(fg, &mut fg_pid);
            fg_pid == GetCurrentProcessId()
        }
    }

    /// Repairs `hwndFocus == 0` when Win32 shows/maximizes the main window after splash handoff,
    /// without injecting synthetic `VK_LMENU` Alt key events.
    pub fn repair_main_window_keyboard_focus() {
        unsafe {
            let tid = GetCurrentThreadId();
            let mut gti = GuiThreadInfo {
                cb_size: size_of::<GuiThreadInfo>() as u32,
                flags: 0,
                hwnd_active: 0,
                hwnd_focus: 0,
                hwnd_capture: 0,
                hwnd_menu_owner: 0,
                hwnd_move_size: 0,
                hwnd_caret: 0,
                rc_caret: Rect {
                    left: 0,
                    top: 0,
                    right: 0,
                    bottom: 0,
                },
            };
            if GetGUIThreadInfo(tid, &mut gti) != 0 && gti.hwnd_active != 0 && gti.hwnd_focus == 0
            {
                let fg = GetForegroundWindow();
                if fg == gti.hwnd_active || fg == 0 {
                    if fg == 0 {
                        let _ = SetForegroundWindow(gti.hwnd_active);
                    }
                    let _ = SetFocus(gti.hwnd_active);
                }
            }
        }
    }

    /// Opens a per-pixel transparent HD splash window (`WS_EX_LAYERED` + `UpdateLayeredWindow`)
    /// at up to 144 FPS with 0 MB VRAM usage while background startup initialization completes.
    pub fn show_and_wait_until_ready(
        app_ready: Arc<AtomicBool>,
        logo_bytes: &'static [u8],
    ) -> SplashOutcome {
        become_dpi_aware_early();

        let (ready_tx, ready_rx) = mpsc::channel::<Option<bool>>();
        let hwnd_slot = Arc::new(AtomicIsize::new(0));
        let hwnd_clone = Arc::clone(&hwnd_slot);

        let Ok(join) = std::thread::Builder::new()
            .name("orchord-splash".to_string())
            .spawn(move || {
                set_timer_resolution_1ms(true);
                let scale = system_dpi_scale();
                let screen_w = unsafe { GetSystemMetrics(SM_CXSCREEN) }.max(720);
                let screen_h = unsafe { GetSystemMetrics(SM_CYSCREEN) }.max(720);
                let max_fit = (screen_h - 80).min(screen_w - 80).max(560);
                let min_size = 760.min(max_fit);
                let phys_size = ((BASE_LOGICAL_SIZE * scale).round() as i32)
                    .clamp(min_size, max_fit);
                let pos_x = (screen_w - phys_size) / 2;
                let pos_y = (screen_h - phys_size) / 2;

                let mut splash = OrchidSplash::new(
                    phys_size as u32,
                    phys_size as u32,
                    app_ready,
                    logo_bytes,
                );

                let class_name: Vec<u16> = "OrchordSplashClass\0".encode_utf16().collect();
                let title: Vec<u16> = "Orchord\0".encode_utf16().collect();

                unsafe {
                    let hinst = GetModuleHandleW(null());
                    let cursor = LoadCursorW(0, IDC_ARROW as *const u16);

                    let wc = WndClassExW {
                        cb_size: size_of::<WndClassExW>() as u32,
                        style: 0,
                        lpfn_wnd_proc: Some(splash_wnd_proc),
                        cb_cls_extra: 0,
                        cb_wnd_extra: 0,
                        h_instance: hinst,
                        h_icon: 0,
                        h_cursor: cursor,
                        hbr_background: 0,
                        lpsz_menu_name: null(),
                        lpsz_class_name: class_name.as_ptr(),
                        h_icon_sm: 0,
                    };
                    RegisterClassExW(&wc);

                    let hwnd = CreateWindowExW(
                        WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                        class_name.as_ptr(),
                        title.as_ptr(),
                        WS_POPUP | WS_VISIBLE,
                        pos_x,
                        pos_y,
                        phys_size,
                        phys_size,
                        0,
                        0,
                        hinst,
                        null_mut(),
                    );
                    if hwnd == 0 {
                        let _ = UnregisterClassW(class_name.as_ptr(), hinst);
                        set_timer_resolution_1ms(false);
                        let _ = ready_tx.send(None);
                        return;
                    }
                    hwnd_clone.store(hwnd, Ordering::Release);

                    let screen_dc = GetDC(0);
                    let mem_dc = CreateCompatibleDC(screen_dc);
                    let bmi = BitmapInfo {
                        bmi_header: BitmapInfoHeader {
                            bi_size: size_of::<BitmapInfoHeader>() as u32,
                            bi_width: phys_size,
                            bi_height: -phys_size, // top-down DIB
                            bi_planes: 1,
                            bi_bit_count: 32,
                            bi_compression: BI_RGB,
                            bi_size_image: 0,
                            bi_x_pels_per_meter: 0,
                            bi_y_pels_per_meter: 0,
                            bi_clr_used: 0,
                            bi_clr_important: 0,
                        },
                        bmi_colors: [0],
                    };
                    let mut dib_bits: *mut c_void = null_mut();
                    let h_bitmap = CreateDIBSection(
                        mem_dc,
                        &bmi,
                        DIB_RGB_COLORS,
                        &mut dib_bits,
                        0,
                        0,
                    );
                    if h_bitmap == 0 || dib_bits.is_null() {
                        DeleteDC(mem_dc);
                        ReleaseDC(0, screen_dc);
                        DestroyWindow(hwnd);
                        let _ = UnregisterClassW(class_name.as_ptr(), hinst);
                        set_timer_resolution_1ms(false);
                        let _ = ready_tx.send(None);
                        return;
                    }
                    let old_bmp = SelectObject(mem_dc, h_bitmap);
                    let dib_slice = std::slice::from_raw_parts_mut(
                        dib_bits as *mut u8,
                        (phys_size * phys_size * 4) as usize,
                    );

                    let pt_dst = Point { x: pos_x, y: pos_y };
                    let pt_src = Point { x: 0, y: 0 };
                    let sz_wnd = Size {
                        cx: phys_size,
                        cy: phys_size,
                    };
                    let blend = BlendFunction {
                        blend_op: AC_SRC_OVER,
                        blend_flags: 0,
                        source_constant_alpha: 255,
                        alpha_format: AC_SRC_ALPHA,
                    };

                    let mut msg: Msg = zeroed();
                    let mut last_tick = Instant::now();
                    let mut signaled_handoff = false;
                    // ~144 FPS crisp pacing using 1ms multimedia timer resolution
                    let frame_period = Duration::from_micros(6_944);

                    'loop_main: loop {
                        let frame_start = Instant::now();
                        while PeekMessageW(&mut msg, 0, 0, 0, PM_REMOVE) != 0 {
                            if msg.message == WM_QUIT {
                                if !signaled_handoff {
                                    let _ = ready_tx.send(Some(false));
                                }
                                break 'loop_main;
                            }
                            TranslateMessage(&msg);
                            DispatchMessageW(&msg);
                        }

                        if !signaled_handoff {
                            let now = Instant::now();
                            let dt = (now - last_tick).as_secs_f32();
                            last_tick = now;

                            if splash.tick(dt) {
                                signaled_handoff = true;
                                let _ = ready_tx.send(Some(true));
                            }

                            // Premultiply RGBA -> BGRA directly into layered DIB section
                            let (dst_chunks, _) = dib_slice.as_chunks_mut::<4>();
                            let (src_chunks, _) = splash.framebuffer.as_chunks::<4>();
                            for (dst, src) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
                                let a = src[3] as u32;
                                dst[0] = ((src[2] as u32 * a + 127) / 255) as u8;
                                dst[1] = ((src[1] as u32 * a + 127) / 255) as u8;
                                dst[2] = ((src[0] as u32 * a + 127) / 255) as u8;
                                dst[3] = src[3];
                            }

                            UpdateLayeredWindow(
                                hwnd,
                                screen_dc,
                                &pt_dst,
                                &sz_wnd,
                                mem_dc,
                                &pt_src,
                                0,
                                &blend,
                                ULW_ALPHA,
                            );
                        }

                        let elapsed = frame_start.elapsed();
                        if elapsed < frame_period {
                            std::thread::sleep(frame_period - elapsed);
                        }
                    }

                    SelectObject(mem_dc, old_bmp);
                    DeleteObject(h_bitmap);
                    DeleteDC(mem_dc);
                    ReleaseDC(0, screen_dc);
                    hwnd_clone.store(0, Ordering::Release);
                    let _ = UnregisterClassW(class_name.as_ptr(), hinst);
                }
                set_timer_resolution_1ms(false);
            })
        else {
            return SplashOutcome::Unavailable;
        };

        match ready_rx.recv() {
            Ok(Some(true)) => SplashOutcome::Ready(SplashHandle {
                hwnd: hwnd_slot,
                join: Some(join),
            }),
            Ok(Some(false)) => {
                let _ = join.join();
                SplashOutcome::Aborted
            }
            _ => {
                let _ = join.join();
                SplashOutcome::Unavailable
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lingers_indefinitely_until_app_ready_then_converges_and_locks() {
        let ready = Arc::new(AtomicBool::new(false));
        let logo = include_bytes!("../assets/orchord_logo.png");
        let mut splash = OrchidSplash::new(800, 800, Arc::clone(&ready), logo);
        assert_eq!(splash.framebuffer.len(), 800 * 800 * 4);
        assert!(matches!(splash.phase, SplashPhase::Emerging(_)));

        // Advance well past Emerging (0.55s) into Lingering (~3.0s total) with app_ready == false
        for _ in 0..100 {
            assert!(!splash.tick(0.03), "must not finish while app_ready is false");
        }
        assert!(
            matches!(splash.phase, SplashPhase::Lingering(_)),
            "expected Lingering while app_ready is false, got {:?}",
            splash.phase
        );
        // Corners must stay 100% transparent (alpha == 0)
        assert_eq!(splash.framebuffer[3], 0);

        // Now flip app_ready -> true and tick through Converging (1.15s) + StiffHold (0.55s)
        ready.store(true, Ordering::Release);
        assert!(!splash.tick(0.016));
        assert!(
            matches!(splash.phase, SplashPhase::Converging(_)),
            "expected Converging once app_ready became true, got {:?}",
            splash.phase
        );

        let mut finished = false;
        for _ in 0..150 {
            if splash.tick(0.025) {
                finished = true;
                break;
            }
        }
        assert!(finished, "splash should finish after Converging + StiffHold");
        assert!(matches!(splash.phase, SplashPhase::Finished));
        assert_eq!(splash.framebuffer[3], 0, "transparent background preserved at end");
    }
}
