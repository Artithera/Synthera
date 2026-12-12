//! Reproducible comparison. Each arm runs in its own process to isolate peak memory.
use super::*;
use std::{collections::HashSet, process::Command};

const ARMS: [&str; 17] = [
    "standard",
    "scales",
    "memory",
    "context",
    "relay",
    "refresh",
    "selective",
    "momentum",
    "mixed",
    "credit64",
    "auxiliary",
    "electric",
    "consolidate",
    "recruit",
    "intrinsic",
    "one",
    "consolidate-one",
];
const SEEDS: [u64; 3] = [73, 101, 199];
// Cross the readout and recruitment controls under the same optimizer.
const STUDY: [&str; 9] = [
    "standard",
    "memory",
    "momentum",
    "electric-momentum",
    "consolidate-momentum",
    "electric-recruit-momentum",
    "intrinsic-momentum",
    "electric-one-momentum",
    "consolidate-one-momentum",
];
// Matched tests: access to existing traces and retention initialization are separate factors.
const TRACE_STUDY: [&str; 6] = [
    "electric-one-momentum",
    "trace-one-momentum",
    "electric-bands-one-momentum",
    "trace-bands-one-momentum",
    "consolidate-one-momentum",
    "standard",
];
const MESH_STUDY: [&str; 8] = [
    "electric-one-momentum",
    "mesh-one-momentum",
    "mesh-bind-one-momentum",
    "mesh-rewire-one-momentum",
    "electric-long-one-momentum",
    "mesh-long-one-momentum",
    "electric-momentum",
    "mesh-momentum",
];
// Capacity is varied independently of active width. All but the dense
// optimizer reference use the same event based group momentum.
const CAPACITY: [&str; 5] = [
    "capacity-8x32-dense",
    "capacity-8x32",
    "capacity-256x32",
    "capacity-8x128",
    "capacity-256x128",
];

fn capacity_shape(arm: &str) -> Option<(usize, usize, bool)> {
    match arm {
        "capacity-8x32-dense" => Some((8, 32, false)),
        "capacity-8x32" => Some((8, 32, true)),
        "capacity-256x32" => Some((256, 32, true)),
        "capacity-8x128" => Some((8, 128, true)),
        "capacity-256x128" => Some((256, 128, true)),
        _ => None,
    }
}

const HEADER:&str="arm,seed,comparison,trained_bytes,budget_ms,clock,train_seconds,train_cpu_seconds,train_bytes_per_s,bpb,bigram_bpb,accuracy,validation_seconds,validation_cpu_seconds,validation_bytes_per_s,first_prediction_us,routes,retrievals,historical_correct,historical_questions,historical_pairs,historical_total,historical_margin,binding,revision,order,causal,transfer,retention,paired_wins,valid_utf8,samples,repeat8_fraction,copied32,load_ms,generation_bytes_per_s,generation_cpu_seconds,peak_process_bytes,first_bigram_hit_ms,groups_per_byte";
const VALID: usize = 4096;

pub(super) fn run(args: &[String]) -> Result<()> {
    if args.len() == 7 {
        let arm = args[5].as_str();
        let seed = args[6].parse()?;
        if !(ARMS.contains(&arm) || STUDY.contains(&arm) || TRACE_STUDY.contains(&arm) || MESH_STUDY.contains(&arm) || CAPACITY.contains(&arm)) || !SEEDS.contains(&seed) {
            return Err("unknown comparison".into());
        }
        return worker(&args[..5], arm, seed);
    }
    let (args, arms) = match args {
        [a @ .., study] if a.len() == 5 && study == "intrinsic" => (a, &STUDY[..]),
        [a @ .., study] if a.len() == 5 && study == "trace" => (a, &TRACE_STUDY[..]),
        [a @ .., study] if a.len() == 5 && study == "mesh" => (a, &MESH_STUDY[..]),
        [a @ .., study] if a.len() == 5 && study == "capacity" => (a, &CAPACITY[..]),
        a if matches!(a.len(), 3 | 5) => (a, &ARMS[..]),
        _ => {
            return Err(
                "compare TRAIN VALID NEW_DIRECTORY [train_KiB budget_ms [intrinsic|trace|mesh|capacity]]".into(),
            )
        }
    };
    let mut args = args.to_vec();
    if args.len() == 3 {
        args.extend(["32".into(), "300".into()]);
    }
    let (kib, ms) = bounds(&args)?;
    let out = PathBuf::from(&args[2]);
    if Path::new(&args[0]).canonicalize()? == Path::new(&args[1]).canonicalize()? {
        return Err("duplicate paths".into());
    }
    let data = prefix(Path::new(&args[0]), kib * 1024)?;
    let valid = prefix(Path::new(&args[1]), VALID)?;
    if data.len() != kib * 1024 || valid.len() != VALID || contains(&data, &valid) {
        return Err("comparison needs complete distinct prefixes".into());
    }
    reasoning::audit(&data, &valid)?;
    let mixed = curriculum::mix(&data)?;
    reasoning::audit(&mixed, &valid)?;
    fs::create_dir(&out)?;
    let val = out.join("validation.txt");
    fs::write(&val, valid)?;
    let mut manifest = File::create(out.join("manifest.txt"))?;
    writeln!(
        manifest,
        "train_kib={kib} budget_ms={ms} validation_sha256={}",
        hash::file(&val)?
    )?;
    for (name, bytes) in [("train", data), ("mixed", mixed)] {
        let file = out.join(format!("{name}.txt"));
        fs::write(&file, bytes)?;
        benchmark_passages::reject_shared_passages(&file, &val)?;
        writeln!(manifest, "{name}_sha256={}", hash::file(&file)?)?;
    }
    let mut summary = File::create(out.join("results.csv"))?;
    writeln!(summary, "{HEADER}")?;
    let mut capacity_rows = if arms == &CAPACITY[..] {
        let mut out = File::create(out.join("capacity.csv"))?;
        writeln!(out, "arm,seed,groups,width,stored_parameters,active_group_parameters,router_parameters,training_peak_process_bytes,stop_reason,actual_train_ms,clock")?;
        Some(out)
    } else { None };
    let exe = env::current_exe()?;
    let start = Instant::now();
    for (index, seed) in SEEDS.into_iter().enumerate() {
        for i in 0..arms.len() {
            budget(start, 600)?;
            let arm = arms[(i + index * 4) % arms.len()];
            let status = Command::new(&exe)
                .arg("compare")
                .args(&args)
                .arg(arm)
                .arg(seed.to_string())
                .status()?;
            if !status.success() {
                return Err(format!("comparison failed for {arm} seed {seed}").into());
            }
            let rows = fs::read_to_string(out.join(format!("{arm}-{seed}/rows.csv")))?;
            write!(summary, "{rows}")?;
            summary.flush()?;
            if let Some(output) = &mut capacity_rows {
                write!(output, "{}", fs::read_to_string(out.join(format!("{arm}-{seed}/capacity.csv")))?)?;
                output.flush()?;
            }
            println!("{arm} seed {seed} complete");
        }
    }
    drop(summary);
    // Run statistical controls in the parent, after all neural workers exit.
    // Their allocations and time never enter a neural worker measurement.
    ngram::report(&out)?;
    Ok(())
}

fn bounds(args: &[String]) -> Result<(usize, u64)> {
    let kib = args[3].parse()?;
    let ms = args[4].parse()?;
    if !(8..=256).contains(&kib) || !(50..=10000).contains(&ms) {
        return Err("comparison expects 8 to 256 KiB and 50 to 10000 ms".into());
    }
    Ok((kib, ms))
}

struct Snapshot {
    model: Model,
    wall: Duration,
    cpu: Option<Duration>,
}

fn worker(args: &[String], arm: &str, seed: u64) -> Result<()> {
    let (kib, ms) = bounds(args)?;
    let root = Path::new(&args[2]);
    let train_path = root.join(if arm == "mixed" {
        "mixed.txt"
    } else {
        "train.txt"
    });
    let valid_path = root.join("validation.txt");
    let train = prefix(&train_path, kib * 1024)?;
    let valid = prefix(&valid_path, VALID)?;
    if train.len() != kib * 1024
        || valid.len() != VALID
        || contains(&train, &valid)
        || fs::metadata(&train_path)?.len() != train.len() as u64
    {
        return Err("invalid selected comparison data".into());
    }
    reasoning::audit(&train, &valid)?;
    benchmark_passages::reject_shared_passages(&train_path, &valid_path)?;
    let dir = root.join(format!("{arm}-{seed}"));
    fs::create_dir(&dir)?;
    let variant = arm.strip_suffix("-momentum").unwrap_or(arm);
    let capacity = capacity_shape(arm);
    let active = if capacity.is_some() || variant == "one" || variant.ends_with("-one") {
        1
    } else {
        2
    };
    let mut model = Model::new(Config {
        seed,
        active,
        chunk: 64,
        groups: capacity.map_or(Config::default().groups, |v| v.0),
        width: capacity.map_or(Config::default().width, |v| v.1),
    })?;
    model.set_routing_interval(1)?;
    match variant {
        _ if capacity.is_some() => model.enable_pathways("electric")?,
        "scales" | "context" | "relay" | "refresh" | "selective" | "electric" | "consolidate"
        | "recruit" => model.enable_pathways(variant)?,
        "electric-one" | "electric-bands-one" | "electric-long-one" => model.enable_pathways("electric")?,
        "mesh" | "mesh-one" | "mesh-long-one" => model.enable_pathways("electric,mesh")?,
        "mesh-bind-one" => model.enable_pathways("electric,mesh,bind")?,
        "mesh-rewire-one" => model.enable_pathways("electric,mesh,rewire")?,
        "trace-one" | "trace-bands-one" => model.enable_pathways("trace")?,
        "electric-recruit" => model.enable_pathways("electric,recruit")?,
        "intrinsic" => model.enable_pathways("consolidate,recruit")?,
        "consolidate-one" => model.enable_pathways("consolidate")?,
        "memory" => model.enable_memory(),
        _ => (),
    }
    if variant.contains("-bands-") { model.initialize_temporal_bands()?; }
    let learning = train::Learning {
        credit: if arm == "credit64" { 64 } else if variant.contains("-long-") { 256 } else { 128 },
        auxiliary: if arm == "auxiliary" { 0.3 } else { 0. },
        momentum: capacity.is_some() || arm == "momentum" || arm.ends_with("-momentum"),
    };
    let mut selected = None;
    let start = Instant::now();
    let cpu0 = train::process_cpu_time();
    let cap = Duration::from_millis(ms);
    let elapsed = || {
        train::process_cpu_time()
            .zip(cpu0)
            .and_then(|(a, b)| a.checked_sub(b))
    };
    // Stop the selection clock at completed optimizer boundaries. No validation
    // labels or scores are available to the training callback.
    let mut stopped = false;
    let mut observe = |current: &Model, event: TrainingEvent| -> Result<()> {
            budget(start, 60)?;
            if matches!(event, TrainingEvent::Progress(_)) {
                let wall = start.elapsed();
                let cpu = elapsed();
                if cpu0.is_some() && cpu.is_none() {
                    return Err("CPU timer unavailable".into());
                }
                if capacity.is_some() {
                    // No model clones in capacity runs. Stop at the first
                    // complete 1 KiB optimizer boundary at/above the target.
                    if cpu.unwrap_or(wall) >= cap {
                        stopped = true;
                        return Err("capacity time target reached".into());
                    }
                } else if cpu.unwrap_or(wall) <= cap {
                    selected = Some(Snapshot {
                        model: current.clone(),
                        wall,
                        cpu,
                    });
                }
            }
            Ok(())
    };
    let result = if capacity.is_some_and(|v| v.2) {
        train::train_observed_sparse_momentum(&mut model, &train_path, 1, 0.04, learning, &mut observe)
    } else {
        train::train_observed(&mut model, &train_path, 1, 0.04, learning, &mut observe)
    };
    if !stopped { result?; }
    let full = Snapshot {
        model,
        wall: start.elapsed(),
        cpu: elapsed(),
    };
    let snapshots = if capacity.is_some() {
        let cfg = &full.model.config;
        let clock = if full.cpu.is_some() { "cpu" } else { "wall" };
        let peak = train::estimated_peak_rss_bytes().map(|v| v.to_string()).unwrap_or_default();
        let reason = if stopped { "time_target" } else { "corpus_end" };
        let mut info = File::create(dir.join("capacity.csv"))?;
        writeln!(info, "{arm},{seed},{},{},{},{},{},{peak},{reason},{:.3},{clock}",
            cfg.groups, cfg.width, full.model.parameter_count(),
            cfg.active * cfg.width * 521, cfg.groups * 257,
            full.cpu.unwrap_or(full.wall).as_secs_f64() * 1000.0)?;
        vec![("capacity", full)]
    } else {
        let selected = selected.ok_or("time cap too short for first 1 KiB")?;
        if selected.model.trained_bytes == full.model.trained_bytes {
            return Err("increase training data or reduce time cap for a distinct comparison".into());
        }
        vec![("budget", selected), ("exposure", full)]
    };
    let mut rows = File::create(dir.join("rows.csv"))?;
    let mut first_hit = String::new();
    let reference = bigram(&train, &valid);
    for (mode, snap) in snapshots {
        let model = snap.model;
        let seen = &train[..model.trained_bytes as usize];
        let matched_bigram = bigram(seen, &valid);
        let check = || budget(start, 60);
        check()?;
        let mut log = Vec::with_capacity(valid.len());
        let cpu = train::process_cpu_time();
        let clock = Instant::now();
        let mut session = model.session();
        let mut input = START;
        let mut score = train::Metrics::default();
        let mut latency = 0.;
        for (i, &target) in valid.iter().enumerate() {
            let p = model.predict(&mut session, input);
            if i == 0 {
                latency = clock.elapsed().as_secs_f64() * 1e6;
            }
            score.record(&p, target);
            log.push((p[target as usize], session.active_groups().len()));
            session.observe(&p, target);
            input = target as u16;
        }
        score.elapsed = clock.elapsed();
        let eval_cpu = cpu_seconds(cpu, train::process_cpu_time());
        let bpb = score.bits_per_byte();
        if !bpb.is_finite() {
            return Err("nonfinite validation".into());
        }
        if first_hit.is_empty() && bpb < reference {
            first_hit = format!("{:.3}", snap.cpu.unwrap_or(snap.wall).as_secs_f64() * 1000.);
        }
        let legacy = semantic::report(&model);
        let wins = reasoning::report(
            &model,
            File::create(dir.join(format!("{mode}-pairs.csv")))?,
            check,
        )?;
        let path = dir.join(format!("{mode}.synthera"));
        model.save(&path)?;
        let load = Instant::now();
        let mut lazy = LazyModel::load(&path, model.config.groups)?;
        let load_ms = load.elapsed().as_secs_f64() * 1000.;
        let mut samples = File::create(dir.join(format!("{mode}-samples.txt")))?;
        let (mut utf8, mut repeats, mut copied, mut count) = (0usize, 0usize, 0usize, 0usize);
        let mut generation = Duration::ZERO;
        let mut generation_cpu = Some(Duration::ZERO);
        for (i, prompt) in PROMPTS.iter().enumerate() {
            check()?;
            if contains(&train, prompt.as_bytes()) || contains(&valid, prompt.as_bytes()) {
                continue;
            }
            let cpu = train::process_cpu_time();
            let clock = Instant::now();
            let bytes = train::generate(&mut lazy, prompt.as_bytes(), 256, 0.8, 42 + i as u64)?;
            generation += clock.elapsed();
            generation_cpu = generation_cpu
                .zip(cpu)
                .zip(train::process_cpu_time())
                .and_then(|((sum, a), b)| b.checked_sub(a).map(|d| sum + d));
            count += 1;
            utf8 += usize::from(std::str::from_utf8(&bytes).is_ok());
            repeats += 249 - bytes.windows(8).collect::<HashSet<_>>().len();
            copied += copied_windows(seen, &bytes);
            writeln!(samples, "{prompt}\n{:?}", String::from_utf8_lossy(&bytes))?;
        }
        if count == 0 {
            return Err("no unseen prompts".into());
        }
        let peak = train::estimated_peak_rss_bytes()
            .map(|v| v.to_string())
            .unwrap_or_default();
        let clock = if snap.cpu.is_some() { "cpu" } else { "wall" };
        let cpu = cpu_seconds(Some(Duration::ZERO), snap.cpu);
        let gen_cpu = cpu_seconds(Some(Duration::ZERO), generation_cpu);
        let [binding, revision, order, causal, transfer, retention] = wins;
        evidence(
            seen,
            &valid,
            &log,
            File::create(dir.join(format!("{mode}-reuse.csv")))?,
        )?;
        let groups = session.group_updates() as f64 / valid.len() as f64;
        writeln!(rows,"{arm},{seed},{mode},{},{ms},{clock},{:.6},{cpu},{:.1},{bpb:.6},{matched_bigram:.6},{:.6},{:.6},{eval_cpu},{:.1},{latency:.3},{},{},{legacy},{binding},{revision},{order},{causal},{transfer},{retention},{},{utf8},{count},{:.6},{copied},{load_ms:.4},{:.1},{gen_cpu},{peak},{first_hit},{groups:.5}",
            model.trained_bytes,snap.wall.as_secs_f64(),model.trained_bytes as f64/snap.wall.as_secs_f64(),
            score.accuracy(),score.elapsed.as_secs_f64(),score.bytes_per_second(),
            session.routing_count(),session.retrieval_count(),wins.iter().sum::<usize>(),
            repeats as f64/(count*249) as f64,(count*256) as f64/generation.as_secs_f64())?;
    }
    Ok(())
}

// Analysis only, after scoring. Index only queries present in the small validation prefix.
fn evidence(train: &[u8], valid: &[u8], log: &[(f32, usize)], mut out: impl Write) -> Result<()> {
    let seen = |width| {
        let mut hits: std::collections::HashMap<_, _> =
            valid.windows(width).map(|x| (x, false)).collect();
        for x in train.windows(width) {
            if let Some(v) = hits.get_mut(x) {
                *v = true;
            }
        }
        hits
    };
    let halves = seen(4);
    let whole = seen(8);
    let mut stats = [(0usize, 0.0, 0usize); 3];
    for (prefix, &(p, groups)) in valid.windows(8).zip(log.iter().skip(8)) {
        let k = if whole[prefix] {
            0
        } else if halves[&prefix[..4]] && halves[&prefix[4..]] {
            1
        } else {
            2
        };
        stats[k].0 += 1;
        stats[k].1 -= f64::from(p.max(1e-30)).log2();
        stats[k].2 += groups;
    }
    writeln!(out, "context,bytes,bpb,groups_per_byte")?;
    for (name, (n, bits, g)) in ["seen", "recombined", "unseen"].into_iter().zip(stats) {
        if n > 0 {
            writeln!(
                out,
                "{name},{n},{:.7},{:.6}",
                bits / n as f64,
                g as f64 / n as f64
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn evidence_never_uses_scored_target_to_define_reuse() {
        for (train, kind) in [
            ("ABCDEFGH", "seen"),
            ("ABCD##EFGH", "recombined"),
            ("ABCD", "unseen"),
        ] {
            let mut out = Vec::new();
            evidence(train.as_bytes(), b"ABCDEFGHZ", &[(0.25, 2); 9], &mut out).unwrap();
            assert!(String::from_utf8(out)
                .unwrap()
                .contains(&format!("{kind},1,2.0000000,2.000000")));
        }
    }
}
