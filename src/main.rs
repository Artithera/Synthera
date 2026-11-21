use std::{
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
};
use synthera::{
    bench,
    engine::Engine,
    memory::{default_path, Memory},
    metrics, Result,
};
const USAGE:&str="Synthera 0.1 • local research workbench\n\nsynthera [--db PATH] chat\nsynthera [--db PATH] ask \"message\"\nsynthera [--db PATH] memory [search text]\nsynthera [--db PATH] import FILE\nsynthera [--db PATH] stats\nsynthera bench [SEED=42] [CASES=64] [BUDGET=480] [OUTPUT_DIRECTORY]\nsynthera drift [SEED=42] [EVENTS=32000]\nsynthera storage-bench NEW_DB [RECORDS=16384] [BYTES=4096]\n\nLaunch synthera-studio.exe for the desktop app. Type help in conversation for examples.";
fn run() -> Result<()> {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    let mut path = default_path();
    if args.first().is_some_and(|s| s == "--db") {
        if args.len() < 2 {
            return Err("--db requires a path.".into());
        }
        path = PathBuf::from(&args[1]);
        args.drain(0..2);
    }
    let cmd = args.first().map(String::as_str).unwrap_or("help");
    match cmd {
        "help" | "-h" | "--help" => println!("{USAGE}"),
        "storage-bench" => {
            let path = Path::new(args.get(1).ok_or("Supply a new database path.")?);
            let val = |i: usize, def: usize| {
                args.get(i)
                    .map(|s| s.parse::<usize>())
                    .transpose()
                    .map(|v| v.unwrap_or(def))
                    .map_err(|e| e.to_string())
            };
            print!(
                "{}",
                synthera::storage_bench::run(path, val(2, 16384)?, val(3, 4096)?, 42)?
            );
        }
        "drift" => {
            let seed = args
                .get(1)
                .map(|v| v.parse::<u64>())
                .transpose()
                .map_err(|e| e.to_string())?
                .unwrap_or(42);
            let n = args
                .get(2)
                .map(|v| v.parse::<usize>())
                .transpose()
                .map_err(|e| e.to_string())?
                .unwrap_or(32000);
            print!("{}", synthera::world::drift(seed, n)?.csv());
        }
        "bench" | "bench-one" => {
            let only = if cmd == "bench-one" {
                Some(args.get(1).ok_or("Specify a method name.")?.as_str())
            } else {
                None
            };
            let offset = usize::from(only.is_some());
            let parse = |i: usize, default: u64| {
                args.get(i + offset)
                    .map(|v| v.parse::<u64>().map_err(|e| e.to_string()))
                    .unwrap_or(Ok(default))
            };
            let report = bench::run_selected(
                parse(1, 42)?,
                parse(2, 64)? as usize,
                parse(3, bench::DEFAULT_BUDGET as u64)? as usize,
                only,
            )?;
            println!("{}", report.table());
            if let Some(dir) = args.get(4 + offset) {
                let dir = Path::new(dir);
                std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
                let mut stem = format!("seed-{}-n{}-b{}", report.seed, report.cases, report.budget);
                if only.is_some() {
                    stem.push('-');
                    stem.push_str(&report.rows[0].name.to_ascii_lowercase().replace(' ', "-"));
                }
                for (suffix, content) in [("summary", &report.csv()), ("tasks", &report.raw)] {
                    std::fs::write(dir.join(format!("{stem}-{suffix}.csv")), content)
                        .map_err(|e| e.to_string())?;
                }
            }
        }
        "ask" | "chat" => {
            let engine = Engine::open(&path)?;
            if cmd == "ask" {
                let a = engine.ask(&args[1..].join(" "))?;
                println!("{}", a.text);
            } else {
                println!("Synthera · {} · type help or /quit", path.display());
                let stdin = io::stdin();
                let mut lines = stdin.lock().lines();
                loop {
                    print!("\nYou > ");
                    io::stdout().flush().map_err(|e| e.to_string())?;
                    let Some(line) = lines.next() else { break };
                    let line = line.map_err(|e| e.to_string())?;
                    if line.trim() == "/quit" {
                        break;
                    }
                    match engine.ask(&line) {
                        Ok(a) => println!("\n{}\n[{} · {} µs]", a.text, a.route, a.micros),
                        Err(e) => println!("{e}"),
                    }
                }
            }
        }
        "memory" | "import" | "stats" => {
            let m = Memory::open(&path)?;
            match cmd {
                "memory" => {
                    let records = if args.len() > 1 {
                        m.search(&args[1..].join(" "), 50)?
                    } else {
                        m.page(i64::MAX, 50)?
                    };
                    for r in records {
                        println!(
                            "#{}  {}  {}  [r{}]\n  {}",
                            r.id, r.kind, r.key, r.revision, r.value
                        );
                    }
                }
                "import" => println!(
                    "Processed {} records.",
                    m.import(Path::new(
                        args.get(1).ok_or("Specify a UTF-8 file to import.")?
                    ))?
                ),
                _ => {
                    let u = metrics::usage();
                    println!("SQLite address limit: {} bytes", m.max_bytes()?);
                    println!(
                        "{}\n{} records · {} database · {} working set · {} peak working set",
                        path.display(),
                        m.count()?,
                        metrics::bytes(m.bytes()?),
                        metrics::bytes(u.working_set),
                        metrics::bytes(u.peak)
                    );
                }
            }
        }
        _ => return Err(format!("Unknown command.\n{USAGE}")),
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("Synthera: {e}");
        std::process::exit(1);
    }
}
