#![cfg_attr(windows, windows_subsystem = "windows")]
#[cfg(windows)]
#[path = "studio/app.rs"]
mod app;
#[cfg(windows)]
#[path = "studio/win.rs"]
mod win;
#[cfg(windows)]
fn main() {
    if let Err(e) = app::run() {
        unsafe {
            win::MessageBoxW(
                0,
                win::wide(&e).as_ptr(),
                win::wide("Synthera Studio").as_ptr(),
                16,
            );
        }
    }
}
#[cfg(not(windows))]
fn main() {
    eprintln!("Synthera Studio uses the Windows 11 native desktop. The synthera CLI is available on other systems with SQLite.");
}
