use std::collections::BTreeMap;
use std::env;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

use synthera::corpus::{prepare, prepare_holdout, verify_holdout, DownloadOptions, HoldoutSplit};
use synthera::model::{Config, LazyModel, Model, OnlineUpdate};
use synthera::train::{
    active_fraction, adapt_with_update, estimated_peak_rss_bytes, evaluate, evaluate_session_plasticity,
    generate_with_plasticity, train_with_events, Metrics, TrainingEvent,
};
use synthera::Result;

mod benchmark_passages;

fn option<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.windows(2).find(|pair| pair[0] == name).map(|pair| pair[1].as_str())
}

fn required<'a>(args: &'a [String], name: &str) -> Result<&'a str> {
    option(args, name).ok_or_else(|| format!("missing {name}; run synthera help").into())
}

fn number<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> Result<T>
where T::Err: std::fmt::Display {
    match option(args, name) {
        Some(text) => Ok(text.parse::<T>()
            .map_err(|e| format!("invalid {name} value {text:?}: {e}"))?),
        None => Ok(default),
    }
}

fn inference_model(args: &[String]) -> Result<LazyModel> {
    let path = Path::new(required(args, "--model")?);
    let cache = if args.iter().any(|a| a == "--cache-groups") {
        Some(required(args, "--cache-groups")?.parse()?)
    } else { None };
    LazyModel::load_for_inference(path, cache)
}

fn config(args: &[String]) -> Result<Config> {
    let cfg = Config {
        groups: number(args, "--groups", 8)?,
        active: number(args, "--active", 2)?,
        width: number(args, "--width", 32)?,
        chunk: number(args, "--chunk", 32)?,
        seed: number(args, "--seed", 73)?,
    };
    cfg.validate()?;
    Ok(cfg)
}

fn report(name: &str, stats: &Metrics) {
    println!(
        "{name}: bytes={} bpb={:.5} next_byte_accuracy={:.4} elapsed_s={:.3} bytes_per_s={:.1}",
        stats.bytes, stats.bits_per_byte(), stats.accuracy(),
        stats.elapsed.as_secs_f64(), stats.bytes_per_second()
    );
}

fn train_logged(model: &mut Model, data: &Path, epochs: u32, lr: f32,
                interval: Duration, name: &str) -> Result<Metrics> {
    let mut last_log = Instant::now();
    train_with_events(model, data, epochs, lr, |event| {
        match event {
            TrainingEvent::Started(plan) => {
                println!("[{name}] START | {}", plan.summary());
            }
            TrainingEvent::Progress(snapshot) => {
                if interval.is_zero() || last_log.elapsed() >= interval {
                    println!("[{name}] PROGRESS | {}", snapshot.summary());
                    last_log = Instant::now();
                }
            }
            TrainingEvent::EpochCompleted(snapshot) => {
                println!("[{name}] EPOCH COMPLETE | {}", snapshot.summary());
                last_log = Instant::now();
            }
            TrainingEvent::Finished(snapshot) => {
                println!("[{name}] COMPLETE | {} total trained bytes | {} optimizer steps in last epoch",
                    snapshot.trained_bytes, snapshot.optimizer_steps);
            }
        }
        std::io::stdout().flush()?;
        Ok(())
    })
}

// Check the same recursive file set used by training and scoring. Only
// nonempty files of a size present in both splits can be exact duplicates.
fn reject_benchmark_overlap(train: &Path, heldout: &Path) -> Result<()> {
    let mut heldout_by_size = BTreeMap::<u64, Vec<_>>::new();
    for file in synthera::train::corpus_files(heldout)? {
        let size = file.metadata()?.len();
        if size != 0 {
            heldout_by_size.entry(size).or_default().push(file);
        }
    }
    let mut training_hashes = BTreeMap::<u64, BTreeMap<_, _>>::new();
    for file in synthera::train::corpus_files(train)? {
        let size = file.metadata()?.len();
        if heldout_by_size.contains_key(&size) {
            training_hashes
                .entry(size)
                .or_default()
                .insert(synthera::hash::file(&file)?, file);
        }
    }
    for (size, files) in heldout_by_size {
        let Some(hashes) = training_hashes.get(&size) else {
            continue;
        };
        for file in files {
            let checksum = synthera::hash::file(&file)?;
            if let Some(training_file) = hashes.get(&checksum) {
                return Err(format!(
                    "benchmark split overlap: training file {} and held-out file {} have identical bytes",
                    training_file.display(),
                    file.display()
                )
                .into());
            }
        }
    }
    Ok(())
}

fn audit_benchmark_split(train: &Path, heldout: &Path, check_passages: bool) -> Result<()> {
    if train == heldout {
        return Err("training and held-out paths must differ".into());
    }
    reject_benchmark_overlap(train, heldout)?;
    if check_passages {
        benchmark_passages::reject_shared_passages(train, heldout)?;
    }
    Ok(())
}

fn help() {
    println!(r#"Synthera | Sparse Electrochemical State Fabric (SESF)

Usage:
  synthera init --out seed.synthera [--groups 8 --active 2 --width 32 --chunk 32 --seed 73] [--route-every 1] [--memory] [--pathways consolidate,recruit]
  Pathways (comma separated): scales context relay refresh selective electric consolidate recruit
  synthera train --model seed.synthera --data corpus/train --out trained.synthera [--epochs 3 --lr 0.04 --log-seconds 5]
  synthera adapt --model seed.synthera --data corpus/train --out adapted.synthera [--lr 0.01] [--bias-only|--readout-only]
  synthera eval --model trained.synthera --data corpus/heldout [--cache-groups 2] [--adaptive]
  synthera generate --model trained.synthera --prompt "Hello" [--bytes 128 --temperature 0.9 --seed 42 --cache-groups 2 --adaptive]
  synthera inspect --model trained.synthera
  synthera corpus --dataset all [--data data] [--max-train-mib 16 | --split validation|test [--verify-only]]
  synthera audit-split --train corpus/train --eval corpus/heldout [--check-passages]
  synthera benchmark --train corpus/train --eval corpus/heldout [--groups 8 --active 2 --width 32 --chunk 32 --epochs 2 --lr 0.04 --log-seconds 5 --out results.csv --check-passages]

Checkpoints are self-contained .synthera files. A separate routing interval uses v4.
Existing files are never overwritten.
Training streams raw bytes from files recursively, without loading a dataset into RAM.
Training reports epoch/file progress, BPB, perplexity, accuracy, throughput, ETA and gradient clipping.
--log-seconds controls live log frequency; 0 reports every 1 KiB, epoch summaries always print.
Benchmark compares the same initialized parameterization with sparse and all-group execution.
audit-split runs the benchmark split checks without training or writing output files.
--check-passages also audits for exact shared passages.
Never evaluate on the training corpus when measuring generalization."#);
}

fn run(args: &[String]) -> Result<()> {
    match args.get(1).map(String::as_str).unwrap_or("help") {
        "corpus" => {
            let options = DownloadOptions {
                dataset: option(args, "--dataset").unwrap_or("wikitext103").into(),
                directory: option(args, "--data").unwrap_or("data").into(),
                max_train_mib: option(args, "--max-train-mib").map(str::parse::<u64>)
                    .transpose().map_err(|_| "invalid --max-train-mib")?,
            };
            let mut split_flags = args.iter().filter(|arg| *arg == "--split");
            let split = if split_flags.next().is_some() {
                if split_flags.next().is_some() {
                    return Err("use --split at most once".into());
                }
                Some(match required(args, "--split")? {
                    "validation" => HoldoutSplit::Validation,
                    "test" => HoldoutSplit::Test,
                    _ => return Err("--split must be validation or test".into()),
                })
            } else {
                None
            };
            if split.is_some() && args.iter().any(|arg| arg == "--max-train-mib") {
                return Err("--max-train-mib cannot be combined with --split".into());
            }
            let verify_only = args.iter().any(|arg| arg == "--verify-only");
            let report = |message: &str| {
                if !message.is_empty() {
                    println!("{message}");
                }
                Ok(())
            };
            match split {
                Some(split) if verify_only => verify_holdout(&options, split, report)?,
                None if verify_only => return Err("--verify-only requires --split".into()),
                Some(split) => prepare_holdout(&options, split, report)?,
                None => prepare(&options, report)?,
            }
        }
        "init" => {
            let out = Path::new(required(args, "--out")?);
            let mut model = Model::new(config(args)?)?;
            if args.iter().any(|arg| arg == "--memory") { model.enable_memory(); }
            if args.iter().any(|a| a=="--pathways") { model.enable_pathways(required(args,"--pathways")?)?; }
            if args.iter().any(|arg| arg == "--route-every") {
                let bytes = required(args, "--route-every")?.parse::<usize>()?;
                model.set_routing_interval(bytes)?;
            }
            model.save(out)?;
            println!("initialized {} | parameters={} active_fraction={:.3}",
                     out.display(), model.parameter_count(), active_fraction(&model.config));
        }
        "train" => {
            let mut model = Model::load(Path::new(required(args, "--model")?))?;
            let data = Path::new(required(args, "--data")?);
            let out = Path::new(required(args, "--out")?);
            let stats = train_logged(&mut model, data, number(args, "--epochs", 3)?,
                number(args, "--lr", 0.04)?, Duration::from_secs(number(args, "--log-seconds", 5)?),
                "train")?;
            println!("[train] SAVING | {}", out.display());
            model.save(out)?;
            report("train", &stats);
            println!("saved={} trained_bytes={} parameters={}",
                     out.display(), model.trained_bytes, model.parameter_count());
        }
        "adapt" => {
            let mut model = Model::load(Path::new(required(args, "--model")?))?;
            let out = Path::new(required(args, "--out")?);
            let bias_only = args.iter().any(|arg| arg == "--bias-only");
            let readout_only = args.iter().any(|arg| arg == "--readout-only");
            let (update, label) = match (bias_only, readout_only) {
                (true, true) => return Err("choose either --bias-only or --readout-only".into()),
                (true, false) => (OnlineUpdate::BiasOnly, "online/prequential-bias-only"),
                (false, true) => (OnlineUpdate::ReadoutOnly, "online/prequential-readout-only"),
                (false, false) => (OnlineUpdate::All, "online/prequential"),
            };
            let stats = adapt_with_update(
                &mut model,
                Path::new(required(args, "--data")?),
                number(args, "--lr", 0.01)?,
                update,
            )?;
            model.save(out)?;
            report(label, &stats);
            println!("saved={} trained_bytes={}", out.display(), model.trained_bytes);
        }
        "eval" => {
            let mut model = inference_model(args)?;
            let data = Path::new(required(args, "--data")?);
            if args.iter().any(|arg| arg == "--adaptive") {
                let stats = evaluate_session_plasticity(&mut model, data)?;
                report("heldout/session-plasticity", &stats);
            } else {
                let stats = evaluate(&mut model, data)?;
                report("heldout", &stats);
            }
            println!("resident_groups={} of {} model_bytes={}",
                     model.resident_groups(), model.config.groups, model.file_bytes);
        }
        "generate" => {
            let mut model = inference_model(args)?;
            let prompt = option(args, "--prompt").unwrap_or("");
            let output = generate_with_plasticity(
                &mut model, prompt.as_bytes(), number(args, "--bytes", 128)?,
                number(args, "--temperature", 0.9)?, number(args, "--seed", 42)?,
                args.iter().any(|arg| arg == "--adaptive"),
            )?;
            print!("{}{}", prompt, String::from_utf8_lossy(&output));
            println!();
        }
        "inspect" => {
            let model = LazyModel::load(Path::new(required(args, "--model")?), 1)?;
            println!(
                "SESF v{} | groups={} active={} width={} chunk={} seed={} parameters={} trained_bytes={} file_bytes={} resident_groups={} route_every={}",
                model.checkpoint_version(),
                model.config.groups, model.config.active, model.config.width,
                model.config.chunk, model.config.seed, model.parameter_count(),
                model.trained_bytes, model.file_bytes, model.resident_groups(), model.routing_interval()
            );
        }
        "audit-split" => {
            let train = Path::new(required(args, "--train")?);
            let heldout = Path::new(required(args, "--eval")?);
            let check_passages = args.iter().any(|arg| arg == "--check-passages");
            audit_benchmark_split(train, heldout, check_passages)?;
            if check_passages {
                println!("Split audit passed: no exact file duplicates or indexed passage matches.");
            } else {
                println!("Split audit passed: no exact file duplicates. Passages were not checked.");
            }
        }
        "benchmark" => {
            let base = config(args)?;
            let path = Path::new(required(args, "--train")?);
            let heldout = Path::new(required(args, "--eval")?);
            let epochs = number(args, "--epochs", 2)?;
            let lr = number(args, "--lr", 0.04)?;
            audit_benchmark_split(path, heldout, args.iter().any(|arg| arg == "--check-passages"))?;
            let mut results = Vec::new();
            for (name, active) in [("sesf_sparse", base.active), ("sesf_all_groups", base.groups)] {
                let mut cfg = base.clone();
                cfg.active = active;
                let mut model = Model::new(cfg.clone())?;
                let started = Instant::now();
                let trained = train_logged(&mut model, path, epochs, lr,
                    Duration::from_secs(number(args, "--log-seconds", 5)?), name)?;
                let evaluated = evaluate(&mut model, heldout)?;
                report(&format!("{name}/train"), &trained);
                report(&format!("{name}/heldout"), &evaluated);
                let peak = estimated_peak_rss_bytes();
                println!(
                    "{name}: params={} fraction={:.3} total_s={:.3} peak_process_rss_bytes={}",
                    cfg.parameter_count(), active_fraction(&cfg), started.elapsed().as_secs_f64(),
                    peak.map(|x| x.to_string()).unwrap_or("unavailable".into())
                );
                results.push((name, cfg, trained, evaluated, peak));
            }
            if let Some(out) = option(args, "--out") {
                let mut file = OpenOptions::new().write(true).create_new(true).open(out)?;
                writeln!(file, "architecture,parameters,groups,active,active_fraction,train_bytes,train_seconds,train_bytes_per_second,heldout_bytes,heldout_bits_per_byte,heldout_accuracy,eval_seconds,eval_bytes_per_second,process_peak_rss_bytes")?;
                for (name, cfg, trained, evaluated, peak) in &results {
                    writeln!(file, "{},{},{},{},{:.6},{},{:.6},{:.3},{},{:.6},{:.6},{:.6},{:.3},{}",
                        name, cfg.parameter_count(), cfg.groups, cfg.active, active_fraction(cfg),
                        trained.bytes, trained.elapsed.as_secs_f64(), trained.bytes_per_second(),
                        evaluated.bytes, evaluated.bits_per_byte(), evaluated.accuracy(),
                        evaluated.elapsed.as_secs_f64(), evaluated.bytes_per_second(),
                        peak.map(|x| x.to_string()).unwrap_or_default())?;
                }
                println!("wrote {out}");
            }
            println!("Benchmark is a same-parameter all-group ablation, not a Transformer comparison.");
        }
        "help" | "--help" | "-h" => help(),
        command => return Err(format!("unknown command {command:?}; run synthera help").into()),
    }
    Ok(())
}

fn main() {
    if let Err(error) = run(&env::args().collect::<Vec<_>>()) {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
