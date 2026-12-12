//! CPU comparison. Every seed, model and domain has an isolated worker.
//! Calibration uses only the training split and is separate from timed runs.
use super::transformer::Transformer;
use super::*;
use std::time::Duration;
use synthera::substrate::{Credit, Frame, State};
const ARMS: [&str; 7] = [
    "adaptive",
    "fixed",
    "horizon",
    "local",
    "selective",
    "tf1",
    "tf2",
];
const EXPOSURE: usize = 16 * 1024;
const POOL: usize = 128 * 1024;
const BUDGET: Duration = Duration::from_millis(125);
const GRID: [f32; 3] = [0.04, 0.15, 0.4];
type Episode = [(Signal, Signal); LEN];

fn inputs(task: &str, episode: &[u8]) -> Episode {
    let mut x = Signal::Start;
    std::array::from_fn(|t| {
        let y = sensor(task, episode[t]);
        (std::mem::replace(&mut x, y), y)
    })
}
enum Candidate {
    Fabric(Network, Learner, State),
    Control(Box<Transformer>),
}
impl Candidate {
    fn new(arm: &str, seed: u64) -> Result<Self> {
        let (credit, horizon) = match arm {
            "adaptive" | "fixed" => (Credit::Full, 1),
            "horizon" => (Credit::Full, 4),
            "local" => (Credit::Local, 1),
            "selective" => (Credit::Selective, 1),
            "tf1" | "tf2" => {
                return Ok(Self::Control(Box::new(Transformer::new(
                    seed,
                    if arm == "tf1" { 1 } else { 2 },
                ))))
            }
            _ => return Err("unknown comparison".into()),
        };
        let mut config = Config {
            seed,
            ..Config::default()
        };
        if arm == "fixed" {
            config.growth_window = 0;
        }
        let n = Network::new(config)?;
        let s = n.state();
        Ok(Self::Fabric(n, Learner::with_policy(credit, horizon)?, s))
    }
    fn train(&mut self, pairs: &Episode, rate: f32) -> Result<usize> {
        match self {
            Self::Control(m) => {
                m.train(pairs, rate)?;
                Ok(LEN)
            }
            Self::Fabric(n, l, s) => {
                s.reset();
                Ok(l.train(n, s, pairs, rate)?.population_updates)
            }
        }
    }
    fn evaluate(&mut self, task: &str, data: &[u8]) -> Result<Score> {
        let mut score = Score::default();
        for episode in data.chunks_exact(LEN) {
            if let Self::Fabric(_, _, state) = self {
                state.reset();
            }
            let mut x = Signal::Start;
            for (t, &b) in episode.iter().enumerate() {
                let y = sensor(task, b);
                match self {
                    Self::Fabric(n, _, s) => {
                        n.observe(s, x)?;
                        score.visits[s.selected().unwrap()] += 1;
                        match y {
                            Signal::Channels(f) => vector(&mut score, n.channels(s), f, b),
                            _ => score.symbol(b, &n.symbols(s)),
                        }
                    }
                    Self::Control(m) => {
                        m.forward(t, x);
                        match y {
                            Signal::Channels(f) => vector(&mut score, m.channels(t), f, b),
                            _ => score.symbol(b, &m.symbols(t)),
                        }
                    }
                }
                x = y;
            }
        }
        Ok(score)
    }
    // Separate from timed inference. Encoded symbol coordinates vary between
    // trained networks, so compare rollouts only on physical sensor channels.
    fn rollout(&self, task: &str, data: &[u8]) -> Result<[String; 2]> {
        let mut fields = [String::new(), String::new()];
        if let Self::Fabric(n, _, _) = self {
            if continuous(task) {
                let mut state = n.state();
                let mut errors = [0f64; 2];
                for episode in data.chunks_exact(LEN) {
                    state.reset();
                    let pairs = inputs(task, episode);
                    for (i, &(x, _)) in pairs.iter().enumerate() {
                        n.observe(&mut state, x)?;
                        for (j, k) in [2, 4].into_iter().enumerate() {
                            if let Some((_, Signal::Channels(y))) = pairs.get(i + k - 1) {
                                let p = n.predict_latent(&state, k)?;
                                errors[j] +=
                                    0.5 * f64::from((p[0] - y[0]).powi(2) + (p[1] - y[1]).powi(2));
                            }
                        }
                    }
                }
                for (j, k) in [2, 4].into_iter().enumerate() {
                    let count = (data.len() / LEN) * (LEN + 1 - k);
                    fields[j] = format!("{:.7}", (errors[j] / count as f64).sqrt());
                }
            }
        }
        Ok(fields)
    }
    fn counts(&self, task: &str) -> (usize, usize, usize) {
        let head = if continuous(task) {
            D * D
        } else {
            D + 256 * (D + 1)
        };
        match self {
            Self::Control(m) => {
                let common = (257 + LEN + 256 + 16 + D) * D;
                (m.parameters(), m.parameters() - common + D + head, 0)
            }
            Self::Fabric(n, _, _) => (
                n.parameter_count(),
                624 + (n.eligible() - 1) * D + D * D + head,
                n.eligible(),
            ),
        }
    }
}
fn vector(score: &mut Score, p: Frame, y: Frame, b: u8) {
    let bin = |x: f32| ((x + 1.) * 3.5).round().clamp(0., 7.) as u8;
    score.correct += usize::from(bin(p[0]) + 8 * bin(p[1]) == b);
    score.squared += 0.5 * f64::from((p[0] - y[0]).powi(2) + (p[1] - y[1]).powi(2));
    score.vectors += 1;
}
fn metric(score: &Score, n: usize) -> f64 {
    if score.vectors == 0 {
        score.bits / n as f64
    } else {
        (score.squared / n as f64).sqrt()
    }
}
fn goal(task: &str) -> f64 {
    match task {
        "language" => 5.,
        "symbols" => 4.5,
        "motion" => 0.55,
        "math" => 0.65,
        _ => unreachable!(),
    }
}
fn cpu() -> Result<Duration> {
    train::process_cpu_time().ok_or_else(|| "comparison requires a process CPU clock".into())
}

pub(super) fn study(args: &[String]) -> Result<()> {
    if args.len() != 3 {
        return Err("compare TRAIN VALID NEW_DIRECTORY".into());
    }
    cpu()?;
    let out = prepare(args, POOL)?;
    let mut csv = File::create(out.join("comparison.csv"))?;
    writeln!(csv,"seed,task,arm,rate,endpoint,examples,metric,goal,met,accuracy,wall_ms,cpu_ms,eval_ms,peak_bytes,stored,active,eligible,credit_fraction,rmse2,rmse4")?;
    let mut tuning = File::create(out.join("calibration.csv"))?;
    writeln!(tuning, "task,arm,rate,metric,wall_ms,cpu_ms")?;
    let start = Instant::now();
    for task in TASKS {
        let train = fs::read(out.join(format!("{task}.train")))?;
        let mut rates = [0.; 3];
        // One calibration per family. All fabric ablations inherit the same
        // rate. No validation input is used to pick steps or hyperparameters.
        for (slot, arm) in ["adaptive", "tf1", "tf2"].into_iter().enumerate() {
            let mut best = f64::INFINITY;
            for rate in GRID {
                let mut m = Candidate::new(arm, SEEDS[0])?;
                let now = Instant::now();
                let c = cpu()?;
                for e in train[..4096].chunks_exact(LEN) {
                    m.train(&inputs(task, e), rate)?;
                }
                let loss = metric(&m.evaluate(task, &train[4096..5120])?, 1024);
                writeln!(
                    tuning,
                    "{task},{arm},{rate},{loss},{},{}",
                    ms(now.elapsed()),
                    ms(cpu()? - c)
                )?;
                if loss < best {
                    best = loss;
                    rates[slot] = rate;
                }
            }
        }
        for (k, seed) in SEEDS.into_iter().enumerate() {
            for i in 0..ARMS.len() {
                if start.elapsed().as_secs() >= 180 {
                    return Err("comparison time limit".into());
                }
                let arm = ARMS[(i + 3 * k) % ARMS.len()];
                let rate = rates[match arm {
                    "tf1" => 1,
                    "tf2" => 2,
                    _ => 0,
                }];
                let result = Command::new(env::current_exe()?)
                    .arg("compare-worker")
                    .arg(out)
                    .arg(task)
                    .arg(arm)
                    .arg(seed.to_string())
                    .arg(rate.to_string())
                    .output()?;
                if !result.status.success() {
                    return Err(format!(
                        "{task}/{arm}/{seed}: {}",
                        String::from_utf8_lossy(&result.stderr)
                    )
                    .into());
                }
                csv.write_all(&result.stdout)?;
                csv.flush()?;
            }
            println!("completed {task} seed {seed}");
        }
    }
    Ok(())
}
fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}
pub(super) fn worker(args: &[String]) -> Result<()> {
    if args.len() != 5 {
        return Err("invalid comparison worker".into());
    }
    let root = Path::new(&args[0]);
    let (task, arm) = (args[1].as_str(), args[2].as_str());
    let seed = args[3].parse()?;
    let rate = args[4].parse()?;
    if !TASKS.contains(&task)
        || !ARMS.contains(&arm)
        || !SEEDS.contains(&seed)
        || !GRID.contains(&rate)
    {
        return Err("invalid comparison settings".into());
    }
    let read = |suffix: &str, len| {
        prefix(
            root.join(format!("{task}.{suffix}"))
                .to_str()
                .ok_or("invalid path")?,
            len,
        )
    };
    let data = read("train", POOL)?;
    let valid = read("valid", VALID)?;
    audit(&data, &valid)?;
    let mut m = Candidate::new(arm, seed)?;
    let mut updates = 0;
    let mut timed = false;
    let (mut elapsed, mut spent) = (Duration::ZERO, Duration::ZERO);
    let (mut clock, mut c) = (Instant::now(), cpu()?);
    for (i, e) in data.chunks_exact(LEN).enumerate() {
        updates += m.train(&inputs(task, e), rate)?;
        let n = (i + 1) * LEN;
        let current = spent + (cpu()? - c);
        if current >= Duration::from_secs(5) {
            return Err("worker time limit".into());
        }
        let budget = !timed && current >= BUDGET;
        let exposure = n <= EXPOSURE && n % 4096 == 0;
        if !(exposure || budget) {
            continue;
        }
        elapsed += clock.elapsed();
        spent = current;
        let now = Instant::now();
        let s = m.evaluate(task, &valid)?;
        let eval = ms(now.elapsed());
        let [two, four] = m.rollout(task, &valid)?;
        let loss = metric(&s, VALID);
        if !loss.is_finite() {
            return Err("nonfinite validation score".into());
        }
        let (stored, active, eligible) = m.counts(task);
        let peak = train::estimated_peak_rss_bytes()
            .map(|p| p.to_string())
            .unwrap_or_default();
        for (record, label) in [(budget, "cpu"), (exposure, "data")] {
            if !record {
                continue;
            }
            println!("{seed},{task},{arm},{rate},{label},{n},{loss:.7},{},{},{:.7},{:.4},{:.4},{eval:.4},{peak},{stored},{active},{eligible},{:.5},{two},{four}",
                goal(task),loss<=goal(task),s.accuracy(),ms(elapsed),ms(spent),updates as f64/n as f64);
        }
        timed |= budget;
        if timed && n >= EXPOSURE {
            return Ok(());
        }
        clock = Instant::now();
        c = cpu()?;
    }
    Err("pool exhausted before CPU endpoint".into())
}
