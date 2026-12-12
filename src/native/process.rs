//! Windows process counters. The current process pseudo handle is borrowed.
//! Layouts follow the Win32 PROCESS_MEMORY_COUNTERS and FILETIME definitions.
use std::ffi::c_void;
use std::time::Duration;

#[repr(C)]
#[derive(Default)]
struct Counters {
    size: u32,
    page_fault_count: u32,
    peak_working_set: usize,
    working_set: usize,
    peak_paged_pool: usize,
    paged_pool: usize,
    peak_nonpaged_pool: usize,
    nonpaged_pool: usize,
    pagefile: usize,
    peak_pagefile: usize,
}

#[repr(C)]
#[derive(Default)]
struct FileTime {
    low: u32,
    high: u32,
}

impl FileTime {
    fn ticks(&self) -> u64 {
        (u64::from(self.high) << 32) | u64::from(self.low)
    }
}

#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentProcess() -> *mut c_void;
    fn K32GetProcessMemoryInfo(process: *mut c_void, counters: *mut Counters, size: u32) -> i32;
    fn GetProcessTimes(
        process: *mut c_void,
        created: *mut FileTime,
        exited: *mut FileTime,
        kernel: *mut FileTime,
        user: *mut FileTime,
    ) -> i32;
}

pub fn peak_bytes() -> Option<u64> {
    let size = size_of::<Counters>() as u32;
    let mut counters = Counters {
        size,
        ..Default::default()
    };
    // SAFETY: size describes the writable C representation supplied for this call.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) };
    (ok != 0).then_some(counters.peak_working_set as u64)
}

pub fn cpu_time() -> Option<Duration> {
    let mut created = FileTime::default();
    let mut exited = FileTime::default();
    let mut kernel = FileTime::default();
    let mut user = FileTime::default();
    // SAFETY: the OS writes four distinct FILETIME outputs during this call.
    let ok = unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut created,
            &mut exited,
            &mut kernel,
            &mut user,
        )
    };
    if ok == 0 {
        return None;
    }
    let ticks = kernel.ticks().checked_add(user.ticks())?;
    Some(Duration::from_nanos(ticks.checked_mul(100)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_counters_are_available_and_monotonic() {
        let before = cpu_time().unwrap();
        let peak = peak_bytes().unwrap();
        assert!(peak > 0);
        assert!(peak_bytes().unwrap() >= peak);
        assert!(cpu_time().unwrap() >= before);
    }
}
