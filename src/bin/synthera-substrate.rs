//! Local, bounded comparisons. No task code is linked into the substrate.
use std::{
    env,
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};
use synthera::{
    model::{Model, START},
    substrate::{Config, Learner, Network, Signal, D},
    train, Result,
};
#[path = "../benchmark_passages.rs"]
mod benchmark_passages;
#[path = "substrate/compare.rs"]
mod compare;
#[path = "substrate/stream.rs"]
mod stream;
#[path = "substrate/transformer.rs"]
mod transformer;
#[path = "substrate/worlds.rs"]
mod worlds;
use worlds::*;

const SEEDS: [u64; 3] = [73, 101, 199];
const ARMS: [&str; 10] = [
    "sesf",
    "adaptive",
    "fixed",
    "all",
    "no_prediction",
    "no_retention",
    "no_plasticity",
    "joint",
    "source",
    "scrambled",
];
const RATE: f32 = 0.4;

enum Engine {
    Existing(Model, train::EpisodeTrainer),
    Fabric(Network, Learner),
}
impl Engine {
    fn new(arm: &str, seed: u64) -> Result<Self> {
        if arm == "sesf" {
            let mut model = Model::new(synthera::model::Config {
                groups: 2,
                width: D,
                chunk: LEN,
                active: 1,
                seed,
            })?;
            model.set_routing_interval(1)?;
            model.enable_pathways("electric")?;
            return Ok(Self::Existing(model, train::EpisodeTrainer::default()));
        }
        let mut cfg = Config {
            seed,
            ..Config::default()
        };
        match arm {
            "fixed" => cfg.growth_window = 0,
            "all" => cfg.initial = cfg.populations,
            "no_prediction" => cfg.latent_weight = 0.,
            "no_retention" => cfg.retention = false,
            "no_plasticity" => cfg.plasticity = false,
            _ => {}
        }
        Ok(Self::Fabric(Network::new(cfg)?, Learner::default()))
    }

    fn fit(&mut self, task: &str, episode: &[u8]) -> Result<()> {
        match self {
            Self::Existing(m, w) => w.train(m, episode, RATE),
            Self::Fabric(m, w) => {
                let mut input = Signal::Start;
                let seq: [_; LEN] = std::array::from_fn(|i| {
                    let y = sensor(task, episode[i]);
                    (std::mem::replace(&mut input, y), y)
                });
                let mut session = m.state();
                w.train(m, &mut session, &seq, RATE)?;
                Ok(())
            }
        }
    }
    fn evaluate(&self, task: &str, valid: &[u8]) -> Result<Score> {
        let mut score = Score::default();
        for episode in valid.chunks_exact(LEN) {
            match self {
                Self::Existing(m, _) => {
                    let mut s = m.session();
                    let mut x = START;
                    for &target in episode {
                        let p = m.predict(&mut s, x);
                        score.symbol(target, &p);
                        s.observe(&p, target);
                        x = target.into();
                    }
                }
                Self::Fabric(m, _) => {
                    let mut s = m.state();
                    let mut x = Signal::Start;
                    for &target in episode {
                        m.observe(&mut s, x)?;
                        x = sensor(task, target);
                        if let Signal::Channels(y) = x {
                            let pred = m.channels(&s);
                            let bin = |p: f32| ((p + 1.) * 3.5).round().clamp(0., 7.) as u8;
                            score.correct += usize::from(bin(pred[0]) + 8 * bin(pred[1]) == target);
                            score.squared +=
                                f64::from((pred[0] - y[0]).powi(2) + (pred[1] - y[1]).powi(2))
                                    * 0.5;
                            score.vectors += 1;
                        } else {
                            score.symbol(target, &m.symbols(&s));
                        }
                        score.visit(s.selected().unwrap());
                    }
                }
            }
        }
        Ok(score)
    }
}
#[derive(Default)]
struct Score {
    bits: f64,
    squared: f64,
    vectors: usize,
    correct: usize,
    visits: Vec<u64>,
    symbols: usize,
    alphabet_mass: f64,
    alphabet_bits: f64,
    alphabet_correct: usize,
    alphabet_count: usize,
    late_bits: f64,
    late_squared: f64,
    late_correct: usize,
    late_count: usize,
}
impl Score {
    fn symbol(&mut self, target: u8, p: &[f32; 256]) {
        self.symbols += 1;
        self.bits -= f64::from(p[target as usize].max(1e-30)).log2();
        let best = p
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        self.correct += usize::from(best == target as usize);
    }
    fn accuracy(&self) -> f64 {
        self.correct as f64 / (self.vectors+self.symbols).max(1) as f64
    }
    fn visit(&mut self, group:usize) {
        if group>=self.visits.len(){self.visits.resize(group+1,0);}
        self.visits[group]+=1;
    }
    fn symbol_at(&mut self,task:&str,t:usize,target:u8,p:&[f32;256]){
        let correct=self.correct;
        let bits=self.bits;
        self.symbol(target,p);
        if t>=2 {
            self.late_count+=1;
            self.late_correct+=self.correct-correct;
            self.late_bits+=self.bits-bits;
        }
        if task=="symbols" && (b'a'..=b'p').contains(&target) {
            let row=&p[b'a' as usize..=b'p' as usize];
            let mass=row.iter().map(|&x|f64::from(x)).sum::<f64>();
            self.alphabet_count+=1;
            self.alphabet_mass+=mass;
            self.alphabet_bits-=(f64::from(p[target as usize]).max(1e-30)/mass.max(1e-30)).clamp(1e-30,1.).log2();
            let best=row.iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1)).unwrap().0;
            self.alphabet_correct+=usize::from(best+b'a' as usize==target as usize);
        }
    }
}

fn prefix(path: &str, n: usize) -> Result<Vec<u8>> {
    let mut data = vec![0; n];
    File::open(path)?.read_exact(&mut data)?;
    Ok(data)
}
fn study(args: &[String], budget: bool) -> Result<()> {
    if !(3..=4).contains(&args.len()) {
        return Err("study TRAIN VALID NEW_DIRECTORY [KiB]".into());
    }
    let kib: usize = args
        .get(3)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(if budget { 64 } else { 16 });
    if !(4..=64).contains(&kib) {
        return Err("study expects 4 to 64 KiB per condition".into());
    }
    let out = prepare(args, kib * 1024)?;
    run_study(out, kib, budget)
}

fn prepare(args: &[String], size: usize) -> Result<&Path> {
    let train = prefix(&args[0], size)?;
    let valid = prefix(&args[1], VALID)?;
    if fs::canonicalize(&args[0])? == fs::canonicalize(&args[1])? {
        return Err("duplicate paths".into());
    }
    let out = Path::new(&args[2]);
    fs::create_dir(out)?;
    for task in TASKS {
        let (a, b) = if task == "language" {
            (train.clone(), valid.clone())
        } else {
            (series(task, train.len(), false), series(task, VALID, true))
        };
        audit(&a, &b)?;
        fs::write(out.join(format!("{task}.train")), &a)?;
        fs::write(out.join(format!("{task}.valid")), &b)?;
    }
    benchmark_passages::reject_shared_passages(
        &out.join("language.train"),
        &out.join("language.valid"),
    )?;
    Ok(out)
}

fn run_study(out: &Path, kib: usize, budget: bool) -> Result<()> {
    let mut result = File::create(out.join("results.csv"))?;
    writeln!(result,"seed,arm,task,examples,stored,eligible,visited,bpb,rmse,accuracy,bigram_accuracy,copy_accuracy,source_before,source_after,train_s,cpu_s,eval_s,peak_bytes")?;
    let start = Instant::now();
    let arms = if budget { &ARMS[..4] } else { &ARMS[..] };
    for (k, seed) in SEEDS.into_iter().enumerate() {
        for i in 0..arms.len() {
            if start.elapsed().as_secs() >= 240 {
                return Err("parent study budget exhausted".into());
            }
            let arm = arms[(i + k * 3) % arms.len()];
            let status = Command::new(env::current_exe()?)
                .arg(if budget { "budget-worker" } else { "worker" })
                .arg(out)
                .arg(arm)
                .arg(seed.to_string())
                .arg(kib.to_string())
                .status()?;
            if !status.success() {
                return Err(format!("worker {arm} {seed} failed").into());
            }
            result.write_all(&fs::read(out.join(format!("{arm}-{seed}/rows.csv")))?)?;
            result.flush()?;
            println!("{arm} {seed} complete");
        }
    }
    Ok(())
}

fn controls(train: &[u8], valid: &[u8]) -> (f64, f64) {
    let mut table = vec![[0u32; 256]; 257];
    for e in train.chunks_exact(LEN) {
        let mut prev = 256;
        for &x in e {
            table[prev][x as usize] += 1;
            prev = x as usize;
        }
    }
    let mut bigram = 0;
    let mut copy = 0;
    for e in valid.chunks_exact(LEN) {
        let mut prev = 256;
        for &x in e {
            let row = &table[prev];
            if row.iter().enumerate().max_by_key(|(_, n)| *n).unwrap().0 == x as usize {
                bigram += 1;
            }
            if prev == x as usize {
                copy += 1;
            }
            prev = x as usize;
        }
    }
    (bigram as f64 / VALID as f64, copy as f64 / VALID as f64)
}

fn worker(args: &[String], budget: bool) -> Result<()> {
    if args.len() != 4 {
        return Err("invalid worker request".into());
    }
    let root = Path::new(&args[0]);
    let arm = args[1].as_str();
    let seed = args[2].parse()?;
    let kib: usize = args[3].parse()?;
    if !SEEDS.contains(&seed) || !ARMS.contains(&arm) || !(4..=64).contains(&kib) {
        return Err("invalid study parameters".into());
    }
    let start = Instant::now();
    let check = || -> Result<()> {
        if start.elapsed().as_secs() >= 30 {
            return Err("worker budget exhausted".into());
        }
        Ok(())
    };
    let dir = root.join(format!("{arm}-{seed}"));
    fs::create_dir(&dir)?;
    let mut rows = File::create(dir.join("rows.csv"))?;
    let size = kib * 1024;
    let mut data = Vec::new();
    let mut valid = Vec::new();
    for task in TASKS {
        let file = |suffix: &str, n| {
            prefix(
                root.join(format!("{task}.{suffix}"))
                    .to_str()
                    .ok_or("invalid path")?,
                n,
            )
        };
        data.push(file("train", size)?);
        valid.push(file("valid", VALID)?);
    }
    let mut model = Engine::new(arm, seed)?;
    let transfer = matches!(arm, "source" | "scrambled");
    if budget && !ARMS[..4].contains(&arm) {
        return Err("unsupported budget comparison".into());
    }
    let joint = arm == "joint";
    // Ordered vs permuted source episodes contain exactly the same observations.
    if arm == "scrambled" {
        for series in &mut data[..2] {
            scramble(series);
        }
    }
    for training in &data {
        for evaluation in &valid {
            audit(training, evaluation)?;
        }
    }
    let mut timing = (0., Some(0.));
    for (index, task) in TASKS.into_iter().enumerate() {
        if transfer && index < 2 {
            continue;
        }
        let mut prior_accuracy = String::new();
        let mut exposure = size;
        if !joint || index == 0 {
            model = Engine::new(arm, seed)?;
            timing = (0., Some(0.));
            let stages = if transfer { 2 } else { 1 };
            for stage in 0..stages {
                let now = Instant::now();
                let cpu = train::process_cpu_time();
                for e in 0..size / LEN / stages {
                    if e % 32 == 0 {
                        check()?;
                    }
                    let (which, pos) = if joint {
                        (e % 4, e / 4)
                    } else if transfer && stage == 0 {
                        (index - 2, e)
                    } else {
                        (index, e)
                    };
                    model.fit(TASKS[which], &data[which][pos * LEN..(pos + 1) * LEN])?;
                    if budget {
                        let used = train::process_cpu_time()
                            .zip(cpu)
                            .and_then(|(t, c)| t.checked_sub(c))
                            .ok_or("budget study requires a process CPU clock")?;
                        if used >= std::time::Duration::from_millis(125) {
                            exposure = (e + 1) * LEN;
                            break;
                        }
                    }
                }
                if budget && exposure == size {
                    return Err("data exhausted before a distinct budget endpoint".into());
                }
                timing.0 += now.elapsed().as_secs_f64();
                timing.1 = timing
                    .1
                    .zip(cpu)
                    .zip(train::process_cpu_time())
                    .map(|((sum, c), end)| sum + (end - c).as_secs_f64());
                if transfer && stage == 0 {
                    let before = model
                        .evaluate(TASKS[index - 2], &valid[index - 2])?
                        .accuracy();
                    prior_accuracy = before.to_string();
                }
            }
        }
        check()?;
        let (before, after) = if transfer {
            (
                prior_accuracy,
                format!(
                    "{:.6}",
                    model
                        .evaluate(TASKS[index - 2], &valid[index - 2])?
                        .accuracy()
                ),
            )
        } else {
            (String::new(), String::new())
        };
        let now = Instant::now();
        let score = model.evaluate(task, &valid[index])?;
        let eval = now.elapsed().as_secs_f64();
        let (stored, eligible, visited) = match &model {
            Engine::Existing(m, _) => (m.parameter_count(), 2, String::new()),
            Engine::Fabric(m, _) => {
                if task == "motion" {
                    let mut probe = File::create(dir.join("direction.csv"))?;
                    writeln!(probe, "condition,paired_correct,pairs")?;
                    for (label, net) in [("initial", &Network::new(m.config())?), ("trained", m)] {
                        let (wins, n) = direction(net)?;
                        writeln!(probe, "{label},{wins},{n}")?;
                    }
                }
                if !joint || index == 0 {
                    m.save(&dir.join(format!("{}.synthera", if joint { "joint" } else { task })))?;
                }
                (
                    m.parameter_count(),
                    m.eligible(),
                    score.visits.iter().filter(|&&n| n > 0).count().to_string(),
                )
            }
        };
        let samples = if joint {
            size / 4
        } else if transfer {
            size / 2
        } else {
            exposure
        };
        let (bigram, copy) = controls(&data[index][..samples], &valid[index]);
        let (bpb, rmse) = if score.vectors == 0 {
            (format!("{:.6}", score.bits / VALID as f64), String::new())
        } else {
            (
                String::new(),
                format!("{:.6}", (score.squared / VALID as f64).sqrt()),
            )
        };
        let peak = train::estimated_peak_rss_bytes()
            .map(|x| x.to_string())
            .unwrap_or_default();
        let cpu = timing.1.map(|x| format!("{x:.6}")).unwrap_or_default();
        writeln!(rows,"{seed},{arm},{task},{exposure},{stored},{eligible},{visited},{bpb},{rmse},{:.6},{bigram:.6},{copy:.6},{before},{after},{:.6},{cpu},{eval:.6},{peak}",score.accuracy(),timing.0)?;
    }
    Ok(())
}

#[cfg(windows)]
fn device_check(model: &str, file: &str, task: &str) -> Result<()> {
    if !TASKS.contains(&task) {
        return Err("choose motion, math, symbols or language".into());
    }
    let net = Network::load(Path::new(model))?;
    let data = prefix(file, VALID)?;
    let mut inputs = Vec::with_capacity(VALID);
    for episode in data.chunks_exact(LEN) {
        inputs.push(Signal::Start);
        inputs.extend(episode[..LEN - 1].iter().map(|&b| sensor(task, b)));
    }
    let width = if continuous(task) { D } else { 256 };
    let mut a = vec![0f32; VALID * width];
    let mut b = a.clone();
    let mut gpu = synthera::substrate::DeviceNetwork::new(&net)?;
    let mut session = net.state();
    let mut wall = [0.; 2];
    let mut worst = 0f32;
    let mut changed = 0;
    for trial in 0..5 {
        for i in 0..2 {
            let which = (i + trial) % 2;
            let start = Instant::now();
            if which == 0 {
                for (e, chunk) in inputs
                    .chunks_exact(LEN)
                    .zip(a.chunks_exact_mut(LEN * width))
                {
                    session.reset();
                    for (&s, dst) in e.iter().zip(chunk.chunks_exact_mut(width)) {
                        net.observe(&mut session, s)?;
                        if width == D {
                            dst.copy_from_slice(&net.channels(&session));
                        } else {
                            dst.copy_from_slice(&net.symbols(&session));
                        }
                    }
                }
            } else if width == D {
                gpu.channels(&inputs, LEN, &mut b)?;
            } else {
                gpu.symbols(&inputs, LEN, &mut b)?;
            }
            if trial > 0 {
                wall[which] += start.elapsed().as_secs_f64();
            }
        }
        for (&p, &q) in a.iter().zip(&b) {
            worst = worst.max((p - q).abs());
        }
        let choice = |p: &[f32]| {
            p.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        changed = changed.max(
            a.chunks_exact(width)
                .zip(b.chunks_exact(width))
                .filter(|(x, y)| choice(x) != choice(y))
                .count(),
        );
    }
    println!(
        "{task} cpu_ms={:.3} gpu_ms={:.3} max_abs={worst:.9} differing_argmax={changed}",
        wall[0] * 250.,
        wall[1] * 250.
    );
    if worst > 0.0001 {
        return Err("device predictions outside tolerance".into());
    }
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("compare") => compare::study(&args[1..]),
        Some("rule-study") => compare::study_variant(&args[1..],"rules"),
        Some("capacity-study") => compare::study_variant(&args[1..],"capacity"),
        Some("relational-study")=>compare::study_variant(&args[1..],"relation"),
        Some("width-study")=>compare::study_variant(&args[1..],"width"),
        Some("routing-study")=>compare::study_variant(&args[1..],"routing"),
        Some("compare-worker") => compare::worker(&args[1..]),
        Some("study") => study(&args[1..],false),
        Some("budget") => study(&args[1..],true),
        Some("train-stream") => stream::train_stream(&args[1..]),
        Some("predict-stream") => stream::predict(&args[1..]),
        #[cfg(windows)]
        Some("gpu-check") if args.len() == 4 => device_check(&args[1], &args[2], &args[3]),
        Some("worker") => worker(&args[1..],false),
        Some("budget-worker") => worker(&args[1..],true),
        Some("generate") if args.len() == 3 => {
            let net = Network::load(&PathBuf::from(&args[1]))?;
            let mut s = net.state();
            net.observe(&mut s, Signal::Start)?;
            for b in args[2].bytes() {
                net.observe(&mut s, Signal::Symbol(b))?;
            }
            let mut result = Vec::new();
            for _ in 0..256 {
                let p = net.symbols(&s);
                let byte = p
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u8;
                result.push(byte);
                net.observe(&mut s, Signal::Symbol(byte))?;
            }
            println!("{:?}", String::from_utf8_lossy(&result));
            Ok(())
        }
        _ => Err("use train-stream TRAIN VALID NEW_MODEL [PRIOR_MODEL] [--option VALUE ...], predict-stream MODEL INPUT, study TRAIN VALID NEW_DIRECTORY [KiB], budget TRAIN VALID NEW_DIRECTORY [KiB], compare TRAIN VALID NEW_DIRECTORY, rule-study TRAIN VALID NEW_DIRECTORY, capacity-study/relational-study/width-study/routing-study TRAIN VALID NEW_DIRECTORY, generate MODEL PROMPT or gpu-check MODEL FILE TASK (Windows)".into()),
    }
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
