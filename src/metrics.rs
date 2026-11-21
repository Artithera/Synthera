#[derive(Default, Clone, Copy)]
pub struct Usage {
    pub working_set: u64,
    pub peak: u64,
    pub read_bytes: u64,
    pub write_bytes: u64,
}
#[cfg(windows)]
pub fn usage() -> Usage {
    use std::ffi::c_void;
    #[repr(C)]
    #[derive(Default)]
    struct Memory {
        size: u32,
        faults: u32,
        peak: usize,
        working: usize,
        other: [usize; 6],
    }
    #[repr(C)]
    #[derive(Default)]
    struct Io {
        ops: [u64; 3],
        read: u64,
        write: u64,
        other: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(p: *mut c_void, m: *mut Memory, n: u32) -> i32;
        fn GetProcessIoCounters(p: *mut c_void, i: *mut Io) -> i32;
    }
    let mut m = Memory {
        size: std::mem::size_of::<Memory>() as u32,
        ..Default::default()
    };
    let mut i = Io::default();
    unsafe {
        let p = GetCurrentProcess();
        K32GetProcessMemoryInfo(p, &mut m, m.size);
        GetProcessIoCounters(p, &mut i);
    }
    Usage {
        working_set: m.working as u64,
        peak: m.peak as u64,
        read_bytes: i.read,
        write_bytes: i.write,
    }
}
#[cfg(not(windows))]
pub fn usage() -> Usage {
    Usage::default()
}
pub fn bytes(value: u64) -> String {
    if value >= 1024 * 1024 {
        format!("{:.1} MiB", value as f64 / 1048576.)
    } else {
        format!("{:.1} KiB", value as f64 / 1024.)
    }
}
