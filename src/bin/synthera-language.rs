//! A bounded, reproducible language milestone rather than another synthetic probe.
use std::{env, fs::{self, File}, io::{Read, Write}, path::{Path, PathBuf}, time::{Duration, Instant}};
use synthera::{hash, model::{Config, Model, LazyModel, START}, train::{self, TrainingEvent}, Result};

#[path = "../benchmark_passages.rs"]
mod benchmark_passages;

const PROMPTS: [&str; 5] = [
    "Once upon a time, a little fox named Nilo",
    "Mira found a tiny blue door under the tree.",
    "The puppy was sad because",
    "One morning, Theo went to the garden to",
    "A little bird wanted to help its friend.",
];

fn prefix(path: &Path, limit: usize) -> Result<Vec<u8>> {
    if !path.is_file() { return Err("expected an individual corpus file".into()); }
    let mut bytes = Vec::new();
    File::open(path)?.take(limit as u64).read_to_end(&mut bytes)?;
    if bytes.is_empty() { return Err("empty corpus".into()); }
    Ok(bytes)
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

// A frozen, add-one-smoothed first-order model, including start-of-file.
fn bigram(train: &[u8], valid: &[u8]) -> f64 {
    let mut counts = vec![[1u64; 256]; 257];
    let mut totals = [256u64; 257];
    let mut prev = START as usize;
    for &byte in train {
        counts[prev][byte as usize] += 1;
        totals[prev] += 1;
        prev = byte as usize;
    }
    let mut loss = 0.0;
    prev = START as usize;
    for &byte in valid {
        loss -= (counts[prev][byte as usize] as f64 / totals[prev] as f64).log2();
        prev = byte as usize;
    }
    loss / valid.len() as f64
}

fn budget(start: Instant, seconds: u64) -> Result<()> {
    if start.elapsed() >= Duration::from_secs(seconds) {
        return Err("language experiment time budget exhausted; completed checkpoints remain available".into());
    }
    Ok(())
}

fn run(args: &[String]) -> Result<()> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("synthera-language --train FILE --valid FILE --out NEW_DIRECTORY [--preset smoke|1m|5m|10m --train-kib 64 --valid-kib 16 --epochs 3 --lr 0.04 --chunk 64 --route-every 1 --seed 73 --budget-seconds 600]");
        return Ok(());
    }
    let mut flags = std::collections::BTreeMap::new();
    let allowed = ["--train", "--valid", "--out", "--preset", "--train-kib", "--valid-kib", "--epochs", "--lr", "--chunk", "--route-every", "--seed", "--budget-seconds"];
    if args.len() % 2 != 0 { return Err("expected option/value pairs".into()); }
    for pair in args.chunks_exact(2) {
        let key = pair[0].as_str();
        if !allowed.contains(&key) || flags.insert(key, pair[1].as_str()).is_some() {
            return Err(format!("unknown or repeated option: {key}").into());
        }
    }
    let required = |key: &str| -> Result<&str> {
        flags.get(key).copied().ok_or_else(|| format!("missing {key}").into())
    };
    let get = |key: &str, default: &str| -> String {
        flags.get(key).copied().unwrap_or(default).to_owned()
    };
    let train_path = Path::new(required("--train")?);
    let valid_path = Path::new(required("--valid")?);
    if train_path.canonicalize()? == valid_path.canonicalize()? {
        return Err("training and validation paths must be distinct".into());
    }
    let out = PathBuf::from(required("--out")?);
    let preset = get("--preset", "smoke");
    let (groups, active, width) = match preset.as_str() {
        "smoke" => (8, 2, 32), "1m" => (16, 4, 128),
        "5m" => (32, 4, 320), "10m" => (64, 4, 320),
        _ => return Err("invalid preset".into()),
    };
    let train_kib: usize = get("--train-kib", "64").parse()?;
    let valid_kib: usize = get("--valid-kib", "16").parse()?;
    let epochs: u32 = get("--epochs", "3").parse()?;
    let lr: f32 = get("--lr", "0.04").parse()?;
    let seconds: u64 = get("--budget-seconds", "600").parse()?;
    let route: usize = get("--route-every", "1").parse()?;
    if !(1..=65536).contains(&train_kib) || !(1..=4096).contains(&valid_kib)
        || !(1..=100).contains(&epochs) || !(1..=3600).contains(&seconds)
        || !lr.is_finite() || lr <= 0.0 || lr > 1.0 {
        return Err("invalid experiment bounds".into());
    }
    let config = Config { groups, active, width, chunk: get("--chunk", "64").parse()?, seed: get("--seed", "73").parse()? };
    let mut model = Model::new(config)?;
    model.set_routing_interval(route)?;
    let start = Instant::now();
    let train = prefix(train_path, train_kib * 1024)?;
    let valid = prefix(valid_path, valid_kib * 1024)?;
    if train == valid || contains(&train, &valid) || contains(&valid, &train) {
        return Err("training and validation contain identical selected data".into());
    }
    fs::create_dir(&out)?;
    let t = out.join("train.txt");
    let v = out.join("validation.txt");
    fs::write(&t, &train)?;
    fs::write(&v, &valid)?;
    benchmark_passages::reject_shared_passages(&t, &v)?;
    let mut report = File::create(out.join("report.txt"))?;
    let baseline = bigram(&train, &valid);
    writeln!(report, "preset={preset} parameters={} groups={groups} active={active} width={width} chunk={} route_every={route} seed={} lr={lr} epochs={epochs} budget_seconds={seconds}", model.config.parameter_count(), model.config.chunk, model.config.seed)?;
    writeln!(report, "train_bytes={} train_sha256={}\nvalidation_bytes={} validation_sha256={}\nbigram_bpb={baseline:.6}", train.len(), hash::file(&t)?, valid.len(), hash::file(&v)?)?;
    writeln!(report, "Exact overlap audit passed on selected bytes only; near duplicates and shorter unaligned passages are not excluded.")?;
    let initial = train::evaluate_with_progress(&mut model, &v, |_, _| budget(start, seconds))?;
    writeln!(report, "initial_bpb={:.6}", initial.bits_per_byte())?;
    report.flush()?;
    let mut csv = File::create(out.join("metrics.csv"))?;
    writeln!(csv, "epoch,trained_bytes,train_bpb,validation_bpb,validation_accuracy,train_bytes_per_second,validation_bytes_per_second")?;
    let mut best = f64::INFINITY;
    let mut best_path = None;
    for epoch in 1..=epochs {
        let fit = train::train_with_events(&mut model, &t, 1, lr, |event| {
            budget(start, seconds)?;
            if let TrainingEvent::EpochCompleted(s) = event { println!("epoch {epoch}: {}", s.summary()); }
            Ok(())
        })?;
        let score = train::evaluate_with_progress(&mut model, &v, |_, _| budget(start, seconds))?;
        let loss = score.bits_per_byte();
        if !loss.is_finite() { return Err("nonfinite validation loss".into()); }
        writeln!(csv, "{epoch},{},{:.6},{loss:.6},{:.6},{:.2},{:.2}", model.trained_bytes, fit.bits_per_byte(), score.accuracy(), fit.bytes_per_second(), score.bytes_per_second())?;
        csv.flush()?;
        if loss < best {
            let path = out.join(format!("epoch-{epoch}.synthera"));
            model.save(&path)?;
            best = loss;
            best_path = Some(path);
            // Publish the selection before another training epoch can be interrupted.
            writeln!(report, "best_epoch={epoch} best_bpb={best:.6} checkpoint=epoch-{epoch}.synthera")?;
            report.flush()?;
            let mut lazy = LazyModel::load(best_path.as_ref().unwrap(), groups)?;
            let mut samples = File::create(out.join(format!("samples-{epoch}.txt")))?;
            for (i, prompt) in PROMPTS.iter().enumerate() {
                budget(start, seconds)?;
                if contains(&train, prompt.as_bytes()) || contains(&valid, prompt.as_bytes()) {
                    writeln!(samples, "SKIPPED overlapping prompt: {prompt}")?;
                    continue;
                }
                let bytes = train::generate(&mut lazy, prompt.as_bytes(), 256, 0.8, 42 + i as u64)?;
                let valid_utf8 = std::str::from_utf8(&bytes).is_ok();
                let copied = bytes.windows(32).filter(|w| contains(&train, w)).count();
                writeln!(samples, "prompt={prompt}\nvalid_utf8={valid_utf8} copied_32byte_windows={copied}/{}\ncontinuation={:?}\n", bytes.len().saturating_sub(31), String::from_utf8_lossy(&bytes))?;
            }
        }
        println!("validation epoch {epoch}: {loss:.6} BPB (bigram {baseline:.6})");
    }
    writeln!(report, "selected={} beats_bigram={} improvement_over_initial={:.6}\nManual review required: grammaticality, coherence, originality and prompt relevance. BPB alone does not establish intelligence.", best_path.ok_or("no completed checkpoint")?.display(), best < baseline, initial.bits_per_byte() - best)?;
    println!("Language experiment completed: {}", out.display());
    Ok(())
}

fn main() {
    if let Err(err) = run(&env::args().skip(1).collect::<Vec<_>>()) {
        eprintln!("synthera-language: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn baseline_learns_transitions() {
        assert!(bigram(&b"ab".repeat(1024), &b"ab".repeat(32)) < 1.0);
        assert_eq!(bigram(b"", b"abc"), 8.0);
    }
    #[test]
    fn detects_prompt_overlap() {
        assert!(contains(b"one two three", b"two"));
        assert!(!contains(b"one two three", b"four"));
        assert!(!contains(b"one", b""));
    }
}
