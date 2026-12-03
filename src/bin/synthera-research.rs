//! Reproducible, bounded research experiments for the nonTransformer SESF.
//! One segment equals one document; SGD has no optimizer state to restore.
use std::{collections::{HashMap, HashSet}, env, fs, fs::OpenOptions, io::Write, path::{Path, PathBuf}, time::Instant};
use synthera::{hash::Sha256, model::{Config, Model}, train::{estimated_peak_rss_bytes, evaluate, train}, Result};

#[path = "research/unigram.rs"]
mod unigram;

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.windows(2).find(|a| a[0] == name).map(|a| a[1].as_str())
}
fn required<'a>(args: &'a [String], name: &str) -> Result<&'a str> {
    flag(args, name).ok_or_else(|| format!("missing {name}").into())
}
fn parse<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> Result<T>
where T::Err: std::fmt::Display {
    match flag(args, name) {
        Some(x) => Ok(x.parse::<T>().map_err(|e| format!("{name}: {e}"))?),
        None => Ok(default),
    }
}
fn fingerprint(data: &[u8], settings: &str) -> String {
    let mut hash = Sha256::default();
    hash.update(data);
    hash.update(settings.as_bytes());
    hash.hex()
}
fn novelty(data: &[u8]) -> usize {
    let mut triples = HashSet::new();
    for w in data.windows(3) {
        triples.insert(((w[0] as u32) << 16) | ((w[1] as u32) << 8) | w[2] as u32);
    }
    triples.len()
}
fn ordering(data: &[u8], size: usize, mode: &str, seed: u64) -> Result<Vec<usize>> {
    let mut indexes: Vec<usize> = (0..data.len() / size).collect();
    match mode {
        "uniform" => {
            let mut state = seed.max(1);
            for i in (1..indexes.len()).rev() {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                indexes.swap(i, (state as usize) % (i + 1));
            }
        }
        "novelty" => {
            let scores: Vec<usize> = indexes.iter()
                .map(|&i| novelty(&data[i * size..(i + 1) * size])).collect();
            indexes.sort_by(|&a, &b| scores[b].cmp(&scores[a]).then(a.cmp(&b)));
        }
        other => return Err(format!("invalid sampling mode {other}").into()),
    }
    Ok(indexes)
}
fn metadata(path: &Path) -> Result<HashMap<String, String>> {
    let mut result = HashMap::new();
    for line in fs::read_to_string(path)?.lines() {
        let (key, value) = line.split_once('=').ok_or("invalid progress metadata")?;
        if result.insert(key.to_string(), value.to_string()).is_some() {
            return Err("duplicate metadata key".into());
        }
    }
    Ok(result)
}
fn execute(args: &[String]) -> Result<()> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("synthera-research --source FILE --out NEW_DIRECTORY [--mode uniform|novelty] [--groups 4 --active 2 --width 16 --chunk 16 --seed 73] [--train-bytes 262144 --heldout-bytes 8192 --segment-bytes 1024 --max-steps 20 --budget-seconds 600 --eval-every 5 --lr 0.04] [--resume-dir PRIOR_RESULTS]");
        return Ok(());
    }
    let source = Path::new(required(args, "--source")?);
    let out = PathBuf::from(required(args, "--out")?);
    if out.exists() { return Err("output directory exists; provide a new one".into()); }
    let mode = flag(args, "--mode").unwrap_or("uniform");
    let cfg = Config {
        groups: parse(args, "--groups", 4usize)?,
        active: parse(args, "--active", 2usize)?,
        width: parse(args, "--width", 16usize)?,
        chunk: parse(args, "--chunk", 16usize)?,
        seed: parse(args, "--seed", 73u64)?,
    };
    cfg.validate()?;
    let train_bytes = parse(args, "--train-bytes", 262_144usize)?;
    let heldout_bytes = parse(args, "--heldout-bytes", 8192usize)?;
    let segment_bytes = parse(args, "--segment-bytes", 1024usize)?;
    let max_steps = parse(args, "--max-steps", 20usize)?;
    let budget_seconds = parse(args, "--budget-seconds", 600u64)?;
    let eval_every = parse(args, "--eval-every", 5usize)?;
    let lr = parse(args, "--lr", 0.04f32)?;
    if segment_bytes == 0 || max_steps == 0 || eval_every == 0 || budget_seconds == 0
        || train_bytes < segment_bytes || heldout_bytes == 0 || !lr.is_finite()
        || lr <= 0.0 || lr > 1.0 {
        return Err("invalid training limits or learning rate".into());
    }
    let total = train_bytes.checked_add(heldout_bytes.checked_mul(2)
        .ok_or("heldout length overflow")?).ok_or("corpus length overflow")?;
    let bytes = fs::read(source)?;
    if bytes.len() < total {
        return Err(format!("source has {} bytes but requires {total}", bytes.len()).into());
    }
    let unigram_bpb = unigram::validation_bpb(
        &bytes[..train_bytes],
        &bytes[train_bytes..train_bytes + heldout_bytes],
    );
    let settings = format!("research-v1/{cfg:?}/{mode}/{train_bytes}/{heldout_bytes}/{segment_bytes}/{lr}");
    let signature = fingerprint(&bytes[..total], &settings);
    let order = ordering(&bytes[..train_bytes], segment_bytes, mode, cfg.seed)?;
    if max_steps > order.len().saturating_mul(4) {
        return Err(format!("{max_steps} steps exceed four corpus passes ({} segments)", order.len()).into());
    }
    let previous = flag(args, "--resume-dir").map(PathBuf::from);
    let (mut model, start_step, mut best_bpb) = if let Some(dir) = &previous {
        let meta = metadata(&dir.join("progress.txt"))?;
        if meta.get("signature").map(String::as_str) != Some(signature.as_str()) {
            return Err("resume corpus or hyperparameters do not match".into());
        }
        let steps: usize = meta.get("steps").ok_or("missing step")?.parse()?;
        let best: f64 = meta.get("best_validation_bpb").ok_or("missing best BPB")?.parse()?;
        let model = Model::load(&dir.join("checkpoint.synthera"))?;
        if model.config != cfg || model.trained_bytes != (steps * segment_bytes) as u64 {
            return Err("resume checkpoint and progress mismatch".into());
        }
        if !dir.join("best.synthera").exists() {
            return Err("resume is missing best.synthera".into());
        }
        (model, steps, best)
    } else {
        (Model::new(cfg.clone())?, 0, f64::INFINITY)
    };
    if start_step >= max_steps { return Err("all requested steps are already complete".into()); }
    fs::create_dir_all(&out)?;
    let valid = out.join("validation.txt");
    fs::write(&valid, &bytes[train_bytes..train_bytes + heldout_bytes])?;
    fs::write(out.join("sealed-test.txt"), &bytes[train_bytes + heldout_bytes..total])?;
    let scratch = out.join("active-segment.txt");
    let csv_path = out.join("metrics.csv");
    if let Some(dir) = &previous {
        fs::copy(dir.join("metrics.csv"), &csv_path)?;
    } else {
        fs::write(&csv_path, "step,mode,groups,active,trained_bytes,elapsed_s,validation_bpb,validation_accuracy,step_bytes_per_s,peak_rss_bytes\n")?;
    }
    let mut csv = OpenOptions::new().append(true).open(&csv_path)?;
    let best_path = out.join("best-candidate.synthera");
    if let Some(dir) = &previous {
        fs::copy(dir.join("best.synthera"), &best_path)?;
    } else {
        model.save(&best_path)?;
    }
    let started = Instant::now();
    let mut completed = start_step;
    let mut rate = 0.0;
    println!("EXPERIMENT START mode={mode} active={}/{} prior_steps={start_step} max_steps={max_steps} budget_s={budget_seconds} corpus_sha256={}",
        cfg.active, cfg.groups, fingerprint(&bytes[..total], ""));
    for index in start_step..max_steps {
        let seg = order[index % order.len()];
        if index > start_step && started.elapsed().as_secs() >= budget_seconds { break; }
        let offset = seg * segment_bytes;
        fs::write(&scratch, &bytes[offset..offset + segment_bytes])?;
        let trained = train(&mut model, &scratch, 1, lr)?;
        rate = trained.bytes_per_second();
        completed = index + 1;
        if completed % eval_every == 0 || completed == max_steps
            || started.elapsed().as_secs() >= budget_seconds {
            let metrics = evaluate(&mut model, &valid)?;
            let bpb = metrics.bits_per_byte();
            writeln!(csv, "{completed},{mode},{},{},{},{:.3},{bpb:.7},{:.6},{rate:.2},{}",
                cfg.groups, cfg.active, model.trained_bytes, started.elapsed().as_secs_f64(),
                metrics.accuracy(), estimated_peak_rss_bytes().unwrap_or(0))?;
            csv.flush()?;
            println!("EXPERIMENT EVAL step={completed}/{max_steps} validation_bpb={bpb:.6} accuracy={:.4} elapsed_s={:.1}",
                metrics.accuracy(), started.elapsed().as_secs_f64());
            if bpb < best_bpb {
                let candidate = out.join(format!("candidate-{completed}.synthera"));
                model.save(&candidate)?;
                fs::remove_file(&best_path)?;
                fs::rename(candidate, &best_path)?;
                best_bpb = bpb;
            }
        }
    }
    model.save(&out.join("checkpoint.synthera"))?;
    fs::copy(&best_path, out.join("best.synthera"))?;
    fs::remove_file(best_path)?;
    fs::remove_file(scratch)?;
    fs::write(out.join("progress.txt"), format!(
        "signature={signature}\nsteps={completed}\nbest_validation_bpb={best_bpb:.10}\nmode={mode}\ntrained_bytes={}\n", model.trained_bytes))?;
    let summary = format!(
        "SESF experiment\nmode={mode}\ngroups={}\nactive={}\nparameters={}\nsteps={completed}/{max_steps}\ntrained_bytes={}\nbest_validation_bpb={best_bpb:.7}\nuniform_validation_bpb=8.0000000\nunigram_validation_bpb={unigram_bpb:.7}\nlast_step_bytes_per_second={rate:.2}\nwall_seconds={:.2}\npeak_process_rss_bytes={}\n",
        cfg.groups, cfg.active, cfg.parameter_count(), model.trained_bytes,
        started.elapsed().as_secs_f64(), estimated_peak_rss_bytes().unwrap_or(0));
    fs::write(out.join("summary.txt"), &summary)?;
    println!("{summary}");
    Ok(())
}
fn main() {
    if let Err(err) = execute(&env::args().collect::<Vec<_>>()) {
        eprintln!("research error: {err}");
        std::process::exit(1);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deterministic_sampling_and_nonrepetition() {
        let data: Vec<u8> = (0..1024).map(|i| (i * 17 % 251) as u8).collect();
        for mode in ["uniform", "novelty"] {
            let a = ordering(&data, 64, mode, 17).unwrap();
            assert_eq!(a, ordering(&data, 64, mode, 17).unwrap());
            assert_eq!(a.iter().copied().collect::<HashSet<usize>>().len(), 16);
        }
        assert!(ordering(&data, 64, "unknown", 17).is_err());
    }
    #[test]
    fn checkpoint_resume_matches_uninterrupted_training() {
        let root = env::temp_dir().join(format!("synthera-research-{}-{:?}", std::process::id(), std::thread::current().id()));
        fs::create_dir_all(&root).unwrap();
        let source = root.join("source.txt");
        let data: Vec<u8> = (0..4608).map(|i| b"abc def ghi\n"[i % 12]).collect();
        fs::write(&source, data).unwrap();
        let run = |out: &str, steps: usize, prior: Option<&str>| {
            let mut args = vec![
                "test".to_string(), "--source".into(), source.display().to_string(),
                "--out".into(), root.join(out).display().to_string(),
                "--train-bytes".into(), "4096".into(),
                "--heldout-bytes".into(), "256".into(),
                "--segment-bytes".into(), "256".into(),
                "--max-steps".into(), steps.to_string(), "--eval-every".into(), "2".into(),
                "--groups".into(), "2".into(), "--active".into(), "1".into(),
                "--width".into(), "2".into(), "--chunk".into(), "8".into(),
            ];
            if let Some(dir) = prior {
                args.extend(["--resume-dir".into(), root.join(dir).display().to_string()]);
            }
            execute(&args).unwrap();
        };
        run("first", 2, None);
        run("continued", 18, Some("first"));
        run("full", 18, None);
        assert_eq!(
            fs::read(root.join("continued/checkpoint.synthera")).unwrap(),
            fs::read(root.join("full/checkpoint.synthera")).unwrap(),
        );
        let first = fs::read_to_string(root.join("first/summary.txt")).unwrap();
        let full = fs::read_to_string(root.join("full/summary.txt")).unwrap();
        assert!(first
            .lines()
            .any(|line| line == "uniform_validation_bpb=8.0000000"));
        let unigram_line = |summary: &str| {
            summary
                .lines()
                .find(|line| line.starts_with("unigram_validation_bpb="))
                .unwrap()
                .to_owned()
        };
        assert_eq!(unigram_line(&first), unigram_line(&full));
        fs::remove_dir_all(root).unwrap();
    }
}
