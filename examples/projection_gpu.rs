//! Standalone timing experiment. No GPU or SDK is required to use SESF.
#[cfg(windows)]
#[path = "windows/projection.rs"]
mod windows;

#[cfg(windows)]
fn main() -> Result<(), String> {
    windows::run()
}

#[cfg(not(windows))]
fn main() {
    eprintln!("This hardware projection experiment requires Windows and Direct3D 11.");
}
