#![allow(non_snake_case)]
use std::ffi::c_void;
pub type H = isize;
pub type WndProc = unsafe extern "system" fn(H, u32, usize, isize) -> isize;
#[repr(C)]
#[derive(Default, Copy, Clone)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}
impl Rect {
    pub fn xy(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self {
            left: x,
            top: y,
            right: x + w,
            bottom: y + h,
        }
    }
}
#[repr(C)]
#[derive(Default, Copy, Clone)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}
#[repr(C)]
pub struct Class {
    pub style: u32,
    pub proc: WndProc,
    pub cls_extra: i32,
    pub wnd_extra: i32,
    pub instance: H,
    pub icon: H,
    pub cursor: H,
    pub brush: H,
    pub menu: *const u16,
    pub name: *const u16,
}
#[repr(C)]
#[derive(Default)]
pub struct Msg {
    pub hwnd: H,
    pub message: u32,
    pub wp: usize,
    pub lp: isize,
    pub time: u32,
    pub pt: Point,
    pub private: u32,
}
#[repr(C)]
#[derive(Default)]
pub struct Paint {
    pub dc: H,
    pub erase: i32,
    pub rect: Rect,
    pub restore: i32,
    pub update: i32,
    pub reserved: [u8; 32],
}
#[repr(C)]
pub struct DrawItem {
    pub kind: u32,
    pub id: u32,
    pub item: u32,
    pub action: u32,
    pub state: u32,
    pub hwnd: H,
    pub dc: H,
    pub rect: Rect,
    pub data: usize,
}
#[repr(C)]
pub struct MinMax {
    pub reserved: Point,
    pub max_size: Point,
    pub max_position: Point,
    pub min_track: Point,
    pub max_track: Point,
}
#[link(name = "user32")]
extern "system" {
    pub fn RegisterClassW(c: *const Class) -> u16;
    pub fn CreateWindowExW(
        ex: u32,
        class: *const u16,
        title: *const u16,
        style: u32,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        parent: H,
        menu: H,
        instance: H,
        param: *mut c_void,
    ) -> H;
    pub fn DefWindowProcW(w: H, m: u32, p: usize, l: isize) -> isize;
    pub fn GetMessageW(m: *mut Msg, w: H, min: u32, max: u32) -> i32;
    pub fn TranslateMessage(m: *const Msg) -> i32;
    pub fn DispatchMessageW(m: *const Msg) -> isize;
    pub fn BeginPaint(w: H, p: *mut Paint) -> H;
    pub fn EndPaint(w: H, p: *const Paint) -> i32;
    pub fn FillRect(dc: H, r: *const Rect, brush: H) -> i32;
    pub fn DrawTextW(dc: H, text: *const u16, len: i32, r: *mut Rect, flags: u32) -> i32;
    pub fn GetClientRect(w: H, r: *mut Rect) -> i32;
    pub fn LoadCursorW(h: H, id: *const u16) -> H;
    pub fn ShowWindow(w: H, n: i32) -> i32;
    pub fn UpdateWindow(w: H) -> i32;
    pub fn PostQuitMessage(code: i32);
    pub fn InvalidateRect(w: H, r: *const Rect, erase: i32) -> i32;
    pub fn SetWindowTextW(w: H, s: *const u16) -> i32;
    pub fn GetWindowTextLengthW(w: H) -> i32;
    pub fn GetWindowTextW(w: H, s: *mut u16, n: i32) -> i32;
    pub fn SendMessageW(w: H, m: u32, p: usize, l: isize) -> isize;
    pub fn PostMessageW(w: H, m: u32, p: usize, l: isize) -> i32;
    pub fn MoveWindow(w: H, x: i32, y: i32, width: i32, height: i32, repaint: i32) -> i32;
    pub fn SetFocus(w: H) -> H;
    pub fn GetFocus() -> H;
    pub fn GetKeyState(k: i32) -> i16;
    pub fn SetTimer(w: H, id: usize, ms: u32, f: usize) -> usize;
    pub fn GetNextDlgTabItem(w: H, child: H, back: i32) -> H;
    pub fn MessageBoxW(w: H, text: *const u16, title: *const u16, style: u32) -> i32;
    pub fn EnableWindow(w: H, enabled: i32) -> i32;
}
#[link(name = "gdi32")]
extern "system" {
    pub fn CreateSolidBrush(c: u32) -> H;
    pub fn DeleteObject(o: H) -> i32;
    pub fn SelectObject(dc: H, obj: H) -> H;
    pub fn SetTextColor(dc: H, c: u32) -> u32;
    pub fn SetBkMode(dc: H, mode: i32) -> i32;
    pub fn SetBkColor(dc: H, c: u32) -> u32;
    pub fn CreateFontW(
        height: i32,
        width: i32,
        angle: i32,
        orient: i32,
        weight: i32,
        italic: u32,
        underline: u32,
        strike: u32,
        charset: u32,
        out: u32,
        clip: u32,
        quality: u32,
        family: u32,
        face: *const u16,
    ) -> H;
    pub fn CreatePen(style: i32, width: i32, c: u32) -> H;
    pub fn MoveToEx(dc: H, x: i32, y: i32, p: *mut Point) -> i32;
    pub fn LineTo(dc: H, x: i32, y: i32) -> i32;
    pub fn Ellipse(dc: H, l: i32, t: i32, r: i32, b: i32) -> i32;
    pub fn RoundRect(dc: H, l: i32, t: i32, r: i32, b: i32, ew: i32, eh: i32) -> i32;
    pub fn CreateCompatibleDC(dc: H) -> H;
    pub fn CreateCompatibleBitmap(dc: H, w: i32, h: i32) -> H;
    pub fn DeleteDC(dc: H) -> i32;
    pub fn BitBlt(dst: H, x: i32, y: i32, w: i32, h: i32, src: H, sx: i32, sy: i32, op: u32)
        -> i32;
}
#[link(name = "kernel32")]
extern "system" {
    pub fn GetModuleHandleW(name: *const u16) -> H;
}
#[link(name = "uxtheme")]
extern "system" {
    pub fn SetWindowTheme(w: H, sub: *const u16, id: *const u16) -> i32;
}
#[link(name = "dwmapi")]
extern "system" {
    pub fn DwmSetWindowAttribute(w: H, a: u32, v: *const c_void, size: u32) -> i32;
}
pub fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}
pub fn set_text(w: H, s: &str) {
    unsafe {
        SetWindowTextW(w, wide(s).as_ptr());
    }
}
pub fn get_text(w: H) -> String {
    unsafe {
        let n = GetWindowTextLengthW(w);
        let mut v = vec![0u16; n as usize + 1];
        let read = GetWindowTextW(w, v.as_mut_ptr(), n + 1);
        String::from_utf16_lossy(&v[..read as usize])
    }
}
pub const fn rgb(n: u32) -> u32 {
    ((n & 0xff) << 16) | (n & 0xff00) | (n >> 16)
}
pub const BG: u32 = rgb(0x11151b);
pub const SIDE: u32 = rgb(0x0d1015);
pub const PANEL: u32 = rgb(0x181e26);
pub const LINE: u32 = rgb(0x303843);
pub const TEXT: u32 = rgb(0xf3f0e9);
pub const MUTED: u32 = rgb(0xa1adb8);
pub const GOLD: u32 = rgb(0xecc690);
pub const MINT: u32 = rgb(0x85d3bf);
pub const DIM: u32 = rgb(0x768593);
pub struct Fonts(pub [H; 7]);
impl Fonts {
    pub fn new() -> Self {
        Self(
            [
                (13, 500, false),
                (15, 400, false),
                (16, 600, false),
                (20, 600, false),
                (32, 600, false),
                (12, 500, true),
                (26, 600, false),
            ]
            .map(|(size, weight, mono)| unsafe {
                CreateFontW(
                    -size,
                    0,
                    0,
                    0,
                    weight,
                    0,
                    0,
                    0,
                    1,
                    0,
                    0,
                    5,
                    0,
                    wide(if mono { "Consolas" } else { "Segoe UI" }).as_ptr(),
                )
            }),
        )
    }
}
impl Drop for Fonts {
    fn drop(&mut self) {
        for f in self.0 {
            unsafe {
                DeleteObject(f);
            }
        }
    }
}
pub struct Canvas<'a> {
    pub dc: H,
    pub fonts: &'a Fonts,
}
impl Canvas<'_> {
    pub fn fill(&self, r: Rect, c: u32) {
        unsafe {
            let b = CreateSolidBrush(c);
            FillRect(self.dc, &r, b);
            DeleteObject(b);
        }
    }
    pub fn shape(&self, r: Rect, fill: u32, outline: u32, radius: i32) {
        unsafe {
            let b = CreateSolidBrush(fill);
            let p = CreatePen(0, 1, outline);
            let ob = SelectObject(self.dc, b);
            let op = SelectObject(self.dc, p);
            RoundRect(self.dc, r.left, r.top, r.right, r.bottom, radius, radius);
            SelectObject(self.dc, ob);
            SelectObject(self.dc, op);
            DeleteObject(b);
            DeleteObject(p);
        }
    }
    pub fn circle(&self, x: i32, y: i32, r: i32, c: u32) {
        unsafe {
            let b = CreateSolidBrush(c);
            let p = CreatePen(0, 1, c);
            let ob = SelectObject(self.dc, b);
            let op = SelectObject(self.dc, p);
            Ellipse(self.dc, x - r, y - r, x + r + 1, y + r + 1);
            SelectObject(self.dc, ob);
            SelectObject(self.dc, op);
            DeleteObject(b);
            DeleteObject(p);
        }
    }
    pub fn line(&self, pts: &[(i32, i32)], color: u32, width: i32) {
        if pts.len() < 2 {
            return;
        }
        unsafe {
            let p = CreatePen(0, width, color);
            let old = SelectObject(self.dc, p);
            MoveToEx(self.dc, pts[0].0, pts[0].1, std::ptr::null_mut());
            for &(x, y) in &pts[1..] {
                LineTo(self.dc, x, y);
            }
            SelectObject(self.dc, old);
            DeleteObject(p);
        }
    }
    pub fn text(&self, s: &str, font: usize, col: u32, mut r: Rect, flags: u32) {
        unsafe {
            let old = SelectObject(self.dc, self.fonts.0[font]);
            SetBkMode(self.dc, 1);
            SetTextColor(self.dc, col);
            let v = wide(s);
            DrawTextW(
                self.dc,
                v.as_ptr(),
                (v.len() - 1) as i32,
                &mut r,
                flags | 0x800,
            );
            SelectObject(self.dc, old);
        }
    }
    #[allow(
        clippy::too_many_arguments,
        reason = "Keep pixel bounds together at native drawing call sites"
    )]
    pub fn label(&self, s: &str, x: i32, y: i32, w: i32, h: i32, font: usize, col: u32) {
        self.text(s, font, col, Rect::xy(x, y, w, h), 0x24 | 0x8000);
    }
}
