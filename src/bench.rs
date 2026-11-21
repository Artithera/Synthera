use crate::metrics::usage;
use crate::program::{solve, Examples, List, Mode, Policy, Recipe, Search, NAMES};
use crate::Result;
use std::collections::BTreeSet;
use std::fmt::Write;
use std::time::Instant;

pub const METHODS: [&str; 7] = [
    "Replay",
    "Blind search",
    "Residual search",
    "Plastic search",
    "Two-way residual",
    "Two-way MLP",
    "Counterflow",
];
pub const DEFAULT_BUDGET: usize = 480;
pub(crate) struct Rng(pub(crate) u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut v = self.0;
        v = (v ^ (v >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94d049bb133111eb);
        v ^ (v >> 31)
    }
    pub(crate) fn index(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn list(&mut self, n: usize) -> List {
        (0..n).map(|_| self.index(21) as i32 - 10).collect()
    }
}
fn pairs(rng: &mut Rng, p: &Recipe, count: usize, lo: usize, span: usize) -> Examples {
    (0..count)
        .map(|_| {
            let n = lo + rng.index(span);
            let x = rng.list(n);
            let y = p.run(&x).unwrap();
            (x, y)
        })
        .collect()
}
fn repertoire() -> Vec<Recipe> {
    let mut r: Vec<_> = (0..NAMES.len()).map(|i| Recipe(vec![i as u8])).collect();
    // Training includes a fixed subset of pairs and no depth-three or depth-four labels.
    for i in 0..12u8 {
        for delta in [1, 4, 7] {
            r.push(Recipe(vec![i, (i + delta) % 12]));
        }
    }
    r
}
fn held_out(rng: &mut Rng, n: usize) -> Vec<(Recipe, Examples, Examples)> {
    let mut tasks = vec![];
    let mut seen = BTreeSet::new();
    while tasks.len() < n {
        let depth = 3 + tasks.len() % 2;
        let p = Recipe((0..depth).map(|_| rng.index(NAMES.len()) as u8).collect());
        if !seen.insert(p.0.clone()) {
            continue;
        }
        let demo = pairs(rng, &p, 4, 4, 5);
        if demo.iter().all(|(a, b)| a == b) || demo.iter().filter(|(_, y)| y.len() > 1).count() < 2
        {
            continue;
        }
        let mut test = pairs(rng, &p, 4, 4, 5);
        test.extend(pairs(rng, &p, 4, 32, 5));
        tasks.push((p, demo, test));
    }
    tasks
}
#[derive(Clone, Default)]
pub struct Summary {
    pub name: String,
    pub fit: usize,
    pub exact: usize,
    pub long: usize,
    pub probes: usize,
    pub steps: usize,
    pub median_us: u128,
    pub p95_us: u128,
    pub peak_states: usize,
}
#[derive(Clone)]
pub struct Report {
    pub seed: u64,
    pub cases: usize,
    pub budget: usize,
    pub train_us: u128,
    pub peak: u64,
    pub rows: Vec<Summary>,
    pub raw: String,
}
fn replay(lib: &[Recipe], examples: &Examples, budget: usize) -> Search {
    let mut out = Search::default();
    for p in lib {
        if out.probes + p.0.len() > budget {
            break;
        }
        out.probes += p.0.len();
        out.steps += p.0.len() * examples.len();
        let fit = examples
            .iter()
            .map(|(x, y)| p.run(x).as_ref() == Some(y))
            .fold(true, |a, b| a & b);
        if fit {
            out.recipe = Some(p.clone());
            break;
        }
    }
    out
}
pub(crate) fn curriculum(seed: u64, mut learn: impl FnMut(&Recipe, &Examples)) {
    let library = repertoire();
    let mut train = Rng(seed ^ 0x36d914c);
    for _ in 0..4 {
        for p in &library {
            learn(p, &pairs(&mut train, p, 4, 4, 5));
        }
    }
}
pub(crate) fn trained_policy(seed: u64) -> Policy {
    let mut policy = Policy::default();
    curriculum(seed, |p, x| policy.reinforce(p, x));
    policy
}
pub fn run(seed: u64, cases: usize, budget: usize) -> Result<Report> {
    run_selected(seed, cases, budget, None)
}
pub fn run_selected(seed: u64, cases: usize, budget: usize, only: Option<&str>) -> Result<Report> {
    if !(1..=1024).contains(&cases) || !(1..=8192).contains(&budget) {
        return Err("Use 1–1024 cases and 1–8192 candidate evaluations.".into());
    }
    let methods: Vec<usize> = match only {
        Some(name) => vec![METHODS
            .iter()
            .position(|n| n.eq_ignore_ascii_case(name))
            .ok_or_else(|| format!("Choose one of {}.", METHODS.join(", ")))?],
        None => (0..METHODS.len()).collect(),
    };
    let library = repertoire();
    let started = Instant::now();
    let policy = if methods.contains(&3) || methods.contains(&6) {
        trained_policy(seed)
    } else {
        Policy::default()
    };
    let dense = methods.contains(&5).then(|| crate::dense::train(seed));
    let train_us = started.elapsed().as_micros();
    let tasks = held_out(&mut Rng(seed ^ 0xa6929af3), cases);
    let mut raw=String::from("seed,case,method,budget,target,fitted,short_all,long_all,joint,probes,primitive_example_calls,peak_frontier_states,microseconds,proposal\n");
    let mut rows: Vec<_> = methods
        .iter()
        .map(|&index| Summary {
            name: METHODS[index].to_string(),
            ..Default::default()
        })
        .collect();
    let mut latencies = vec![Vec::new(); methods.len()];
    // Rotate ordering across tasks to reduce systematic warmup bias.
    for (j, (p, demo, test)) in tasks.iter().enumerate() {
        for shift in 0..methods.len() {
            let i = (j + shift) % methods.len();
            let start = Instant::now();
            let result = match methods[i] {
                0 => replay(&library, demo, budget),
                1 => solve(demo, &policy, Mode::Blind, budget),
                2 => solve(demo, &policy, Mode::Residual, budget),
                3 => solve(demo, &policy, Mode::Plastic, budget),
                4 => solve(demo, &policy, Mode::TwoWayResidual, budget),
                5 => solve(demo, dense.as_ref().unwrap(), Mode::Counterflow, budget),
                _ => solve(demo, &policy, Mode::Counterflow, budget),
            };
            let us = start.elapsed().as_micros();
            let fit = result.recipe.is_some();
            let passed = |slice: &[(List, List)]| {
                result
                    .recipe
                    .as_ref()
                    .is_some_and(|r| slice.iter().all(|(x, y)| r.run(x).as_ref() == Some(y)))
            };
            let short = passed(&test[..4]);
            let long = passed(&test[4..]);
            let exact = short && long;
            let row = &mut rows[i];
            row.fit += usize::from(fit);
            row.exact += usize::from(exact);
            row.long += usize::from(long);
            row.probes += result.probes;
            row.steps += result.steps;
            row.peak_states = row.peak_states.max(result.peak_states);
            latencies[i].push(us);
            writeln!(
                raw,
                "{seed},{j},{},{budget},{},{fit},{short},{long},{exact},{},{},{},{us},{}",
                row.name,
                p.label(),
                result.probes,
                result.steps,
                result.peak_states,
                result.recipe.map(|r| r.label()).unwrap_or_default()
            )
            .unwrap();
        }
    }
    for (r, us) in rows.iter_mut().zip(&mut latencies) {
        us.sort_unstable();
        r.median_us = us[(cases - 1) / 2];
        r.p95_us = us[(cases * 95).div_ceil(100) - 1];
    }
    Ok(Report {
        seed,
        cases,
        budget,
        train_us,
        peak: usage().peak,
        rows,
        raw,
    })
}
impl Report {
    pub fn table(&self) -> String {
        let mut s = format!(
            "Seed {}    ·    {} tasks    ·    {} candidates per task\n\n",
            self.seed, self.cases, self.budget
        );
        for r in &self.rows {
            writeln!(
                s,
                "{:<16} {:>3}/{} exact   {:>6} µs median   {:>6} µs p95",
                r.name, r.exact, self.cases, r.median_us, r.p95_us
            )
            .unwrap();
        }
        write!(
            s,
            "\nExact requires all eight unseen outputs, including four longer inputs."
        )
        .unwrap();
        s
    }
    pub fn csv(&self) -> String {
        let mut s=String::from("seed,cases,budget,method,fit,exact,long,probes,primitive_example_calls,median_us,p95_us,peak_frontier_states,training_us_shared,process_peak_bytes_shared\n");
        for r in &self.rows {
            writeln!(
                s,
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                self.seed,
                self.cases,
                self.budget,
                r.name,
                r.fit,
                r.exact,
                r.long,
                r.probes,
                r.steps,
                r.median_us,
                r.p95_us,
                r.peak_states,
                self.train_us,
                self.peak
            )
            .unwrap();
        }
        s
    }
}
