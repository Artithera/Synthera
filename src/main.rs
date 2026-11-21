//! Foundation model command line interface. Legacy symbolic experiments remain in
//! the library and native Studio, not in the primary training/inference workflow.
use std::collections::HashMap;
use std::io::{self, Write};
use std::path::Path;
use synthera::model::{workflow, Architecture, Config, Model};
use synthera::Result;

const HELP: &str = r#"Synthera | experimental general purpose recurrent foundation models

  synthera init     --out MODEL.synthera [--width 48 --groups 3 --slots 0 --rate 0.002 --seed 42]
  synthera train    --model IN.synthera --data CORPUS --out OUT.synthera [--epochs 1] [--carry]
  synthera eval     --model MODEL.synthera --data HELD_OUT_CORPUS
  synthera probe    --model MODEL.synthera --data CHOICES.tsv
  synthera generate --model MODEL.synthera --prompt "text" [--bytes 256 --temperature 0.8 --seed 42] [--raw]
  synthera inspect  --model MODEL.synthera
  synthera compare  --train CORPUS --eval HELD_OUT_CORPUS [--width 48 --groups 3 --epochs 1 --seed 42]

init also accepts --architecture pulse|dense|counts. Counts requires --slots >= 1024.
Dataset paths may be a UTF-8/binary byte file or a directory of supported text files.
Training consumes raw bytes and does not parse JSONL records or understand chat instructions.
Save checkpoints to new paths. No existing model file is overwritten.
Use a separate held-out corpus for honest evaluation.
"#;

fn flags(args: &[String], allowed: &[&str]) -> Result<HashMap<String, String>> {
    let mut map = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        if !allowed.contains(&key) { return Err(format!("Unknown option: {}", key)); }
        if map.contains_key(key) { return Err(format!("Repeated option: {}", key)); }
        if key == "--carry" || key == "--raw" {
            map.insert(key.to_string(), "true".into());
            i += 1;
        } else {
            let val = args.get(i + 1).ok_or_else(|| format!("Missing value for {}", key))?;
            map.insert(key.to_string(), val.clone());
            i += 2;
        }
    }
    Ok(map)
}
fn required<'a>(args: &'a HashMap<String, String>, key: &str) -> Result<&'a str> {
    args.get(key).map(String::as_str).ok_or_else(|| format!("Missing {}", key))
}
fn number<T: std::str::FromStr>(
    args: &HashMap<String, String>, key: &str, default: T
) -> Result<T> where T::Err: std::fmt::Display {
    args.get(key).map(|s| s.parse::<T>()
        .map_err(|e| format!("Invalid {}: {}", key, e))).unwrap_or(Ok(default))
}
fn config(args: &HashMap<String, String>) -> Result<Config> {
    let mut c = Config::default();
    c.width = number(args, "--width", c.width)?;
    c.groups = number(args, "--groups", c.groups)?;
    c.slots = number(args, "--slots", c.slots)?;
    c.rate = number(args, "--rate", c.rate)?;
    c.seed = number(args, "--seed", c.seed)?;
    c.architecture = match args.get("--architecture").map(String::as_str).unwrap_or("pulse") {
        "pulse" => Architecture::Pulse,
        "dense" => Architecture::Dense,
        "counts" => Architecture::Counts,
        other => return Err(format!("Unknown architecture: {}", other)),
    };
    c.validate()?;
    Ok(c)
}
fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(command) = args.first().map(String::as_str) else {
        println!("{}", HELP);
        return Ok(());
    };
    let rest = &args[1..];
    match command {
        "help" | "-h" | "--help" => println!("{}", HELP),
        "init" => {
            let opts = flags(rest, &[
                "--out", "--width", "--groups", "--slots", "--rate", "--seed", "--architecture"
            ])?;
            let out = Path::new(required(&opts, "--out")?);
            let mut model = Model::create(config(&opts)?)?;
            model.save(out)?;
            println!("Created {}\n{}", out.display(), model.describe());
        }
        "train" => {
            let opts = flags(rest, &[
                "--model", "--data", "--out", "--epochs", "--carry"
            ])?;
            let mut model = Model::resume(Path::new(required(&opts, "--model")?))?;
            let data = Path::new(required(&opts, "--data")?);
            let out = Path::new(required(&opts, "--out")?);
            let epochs = number(&opts, "--epochs", 1usize)?;
            let score = workflow::train_corpus(
                &mut model, data, epochs, opts.contains_key("--carry"),
                |epoch, path, metric| eprintln!(
                    "epoch {} | {} | {}", epoch, path.display(), metric.summary()
                )
            )?;
            model.save(out)?;
            println!("Trained: {}\nSaved: {}\n{}", score.summary(), out.display(), model.describe());
        }
        "eval" => {
            let opts = flags(rest, &["--model", "--data"])?;
            let mut model = Model::load(Path::new(required(&opts, "--model")?))?;
            let score = workflow::evaluate(&mut model, Path::new(required(&opts, "--data")?))?;
            println!("{}", score.summary());
        }
        "probe" => {
            let opts = flags(rest, &["--model", "--data"])?;
            let mut model = Model::load(Path::new(required(&opts, "--model")?))?;
            let r = workflow::choices(&mut model, Path::new(required(&opts, "--data")?))?;
            println!("{} trials | {} wins | {} ties | {:.2}% forced-choice accuracy",
                r.total, r.wins, r.ties, 100.0 * r.accuracy());
        }
        "generate" => {
            let opts = flags(rest, &[
                "--model", "--prompt", "--bytes", "--temperature", "--seed", "--raw"
            ])?;
            let mut model = Model::load(Path::new(required(&opts, "--model")?))?;
            let mut session = model.session();
            let out = model.generate(
                &mut session, required(&opts, "--prompt")?.as_bytes(),
                number(&opts, "--bytes", 256usize)?,
                number(&opts, "--temperature", 0.8f32)?,
                number(&opts, "--seed", 42u64)?
            )?;
            if opts.contains_key("--raw") {
                io::stdout().write_all(&out).map_err(|e| e.to_string())?;
            } else {
                println!("{}", String::from_utf8_lossy(&out));
            }
        }
        "inspect" => {
            let opts = flags(rest, &["--model"])?;
            let model = Model::load(Path::new(required(&opts, "--model")?))?;
            println!("{}", model.describe());
        }
        "compare" => {
            let opts = flags(rest, &[
                "--train", "--eval", "--width", "--groups", "--epochs", "--seed"
            ])?;
            let epochs = number(&opts, "--epochs", 1usize)?;
            let mut c = Config::default();
            c.width = number(&opts, "--width", c.width)?;
            c.groups = number(&opts, "--groups", c.groups)?;
            c.seed = number(&opts, "--seed", c.seed)?;
            c.slots = 0;
            println!("architecture,parameters,train_bpb,eval_bpb,train_bytes,eval_bytes,train_seconds,eval_seconds");
            for arch in [Architecture::Pulse, Architecture::Dense] {
                c.architecture = arch;
                c.validate()?;
                let mut model = Model::create(c)?;
                let train = workflow::train_corpus(
                    &mut model, Path::new(required(&opts, "--train")?), epochs, false,
                    |_, _, _| {}
                )?;
                let eval = workflow::evaluate(
                    &mut model, Path::new(required(&opts, "--eval")?)
                )?;
                println!("{:?},{},{:.6},{:.6},{},{},{:.4},{:.4}",
                    arch, model.parameters(), train.bpb(), eval.bpb(),
                    train.bytes, eval.bytes, train.seconds, eval.seconds);
            }
        }
        _ => return Err(format!("Unknown command: {}\n{}", command, HELP)),
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("Synthera: {}", e);
        std::process::exit(1);
    }
}
