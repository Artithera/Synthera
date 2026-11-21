use crate::{memory::Memory, metrics::usage, Result};
use std::fmt::Write;
use std::path::Path;
use std::time::Instant;

// Pass a new path. A failed run remains available for inspection.
pub fn run(path: &Path, records: usize, payload: usize, seed: u64) -> Result<String> {
    if !(1..=32_000_000).contains(&records) || !(128..=8192).contains(&payload) {
        return Err("Use 1–32,000,000 records of 128–8192 bytes.".into());
    }
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("Choose a new database path: {e}"))?;
    let memory = Memory::open(path)?;
    let start = Instant::now();
    let before = usage();
    let suffix = " optical archive index rotation calibration reference sample velocity angle";
    for block in (0..records).step_by(128) {
        memory.atomic(|| {
            for i in block..records.min(block + 128) {
                let mut text = format!(
                    "Sample {i} belongs to instrument {} and observation {}.",
                    i % 97,
                    (i as u64) ^ seed
                );
                while text.len() < payload {
                    text.push_str(suffix);
                }
                text.truncate(payload);
                memory.write_record("fact", &format!("sample {i}"), &text)?;
            }
            Ok(())
        })?;
    }
    let ingest_ms = start.elapsed().as_millis();
    let bytes = memory.bytes()?;
    drop(memory);
    let memory = Memory::open(path)?;
    let mut rng = crate::bench::Rng(seed);
    let mut timings = Vec::with_capacity(1024);
    for _ in 0..1024 {
        let i = rng.index(records);
        let key = format!("sample {i}");
        let now = Instant::now();
        let r = memory
            .get("fact", &key)?
            .ok_or("A stored sample was missing.")?;
        timings.push(now.elapsed().as_micros());
        if r.value.len() != payload || !r.value.starts_with(&format!("Sample {i} belongs")) {
            return Err("Stored sample mismatch.".into());
        }
    }
    timings.sort_unstable();
    let after = usage();
    let mut s="seed,records,payload_bytes,db_bytes,ingest_ms,reopened_lookups,p50_us,p95_us,working_bytes,peak_bytes,process_read_bytes,process_write_bytes\n".to_string();
    writeln!(
        s,
        "{seed},{records},{payload},{bytes},{ingest_ms},1024,{},{},{},{},{},{}",
        timings[511],
        timings[972],
        after.working_set,
        after.peak,
        after.read_bytes.saturating_sub(before.read_bytes),
        after.write_bytes.saturating_sub(before.write_bytes)
    )
    .unwrap();
    Ok(s)
}
