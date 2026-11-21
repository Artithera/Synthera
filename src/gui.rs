#![cfg_attr(windows, windows_subsystem = "windows")]
#[cfg(windows)]
#[path = "native/app.rs"]
mod app;
#[cfg(windows)]
fn main() {
    if let Err(err) = app::run() { app::message_box(&err.to_string()); }
}
#[cfg(not(windows))]
fn main() {
    eprintln!("Synthera Studio is a dependency-free native Win32 application. Use the Rust CLI on this platform.");
}
