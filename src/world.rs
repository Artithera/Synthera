use crate::{
    memory::{normalize, Memory},
    Result,
};
use std::collections::{HashMap, VecDeque};
use std::fmt::Write;

#[derive(Clone, Default)]
struct Outcome {
    label: String,
    fast: u16,
    slow: u16,
    count: u32,
}
#[derive(Clone, Default)]
struct Trace {
    outcomes: Vec<Outcome>,
    surprise: u16,
}
#[derive(Clone, Copy)]
enum Readout {
    Frequency,
    Slow,
    Fast,
    Gated,
}
impl Trace {
    fn best(&self, mode: Readout) -> Option<&Outcome> {
        self.outcomes.iter().max_by_key(|o| match mode {
            Readout::Frequency => o.count,
            Readout::Slow => u32::from(o.slow),
            Readout::Fast => u32::from(o.fast),
            Readout::Gated => {
                if self.surprise >= 128 {
                    u32::from(o.fast) * 3 + u32::from(o.slow)
                } else {
                    u32::from(o.slow) * 3 + u32::from(o.fast)
                }
            }
        })
    }
    fn update(&mut self, label: &str) {
        let conflict = self.best(Readout::Slow).is_some_and(|o| o.label != label);
        self.surprise = self.surprise * 3 / 4 + if conflict { 64 } else { 0 };
        if !self.outcomes.iter().any(|o| o.label == label) {
            if self.outcomes.len() == 8 {
                let idx = self
                    .outcomes
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, o)| u32::from(o.slow) + u32::from(o.fast))
                    .unwrap()
                    .0;
                self.outcomes.remove(idx);
            }
            self.outcomes.push(Outcome {
                label: label.into(),
                ..Default::default()
            });
        }
        for o in &mut self.outcomes {
            let hit = o.label == label;
            o.fast = o.fast * 3 / 4 + if hit { 256 } else { 0 };
            o.slow = o.slow * 31 / 32 + if hit { 32 } else { 0 };
            if hit {
                o.count = o.count.saturating_add(1);
            }
        }
    }
    fn encode(&self) -> String {
        let mut s = self.surprise.to_string();
        for o in &self.outcomes {
            write!(s, "\n{}\t{}\t{}\t{}", o.label, o.fast, o.slow, o.count).unwrap();
        }
        s
    }
    fn decode(s: &str) -> Result<Self> {
        let mut rows = s.lines();
        let surprise = rows
            .next()
            .and_then(|n| n.parse().ok())
            .filter(|n: &u16| *n <= 256)
            .ok_or("Invalid adaptation state.")?;
        let mut out = Self {
            surprise,
            outcomes: vec![],
        };
        for row in rows {
            let p = row.split('\t').collect::<Vec<_>>();
            if p.len() != 4 || out.outcomes.len() >= 8 {
                return Err("Invalid transition histogram.".into());
            }
            let score = |s: &str| {
                s.parse::<u16>()
                    .ok()
                    .filter(|v| *v <= 1024)
                    .ok_or("Invalid trace strength.")
            };
            out.outcomes.push(Outcome {
                label: p[0].into(),
                fast: score(p[1])?,
                slow: score(p[2])?,
                count: p[3].parse().map_err(|_| "Invalid observation count.")?,
            });
        }
        Ok(out)
    }
}
fn entity(s: &str) -> Result<String> {
    let s = normalize(s);
    if s.is_empty() || s.len() > 160 {
        Err("Use a state or action name of 1–160 bytes.".into())
    } else {
        Ok(s)
    }
}
fn group(source: &str) -> String {
    format!("from {source}")
}
fn state_key(src: &str, action: &str) -> String {
    format!("world-v1/{src}/{action}")
}
pub(crate) fn observe(memory: &Memory, src: &str, action: &str, target: &str) -> Result<String> {
    let src = entity(src)?;
    let action = entity(action)?;
    let target = entity(target)?;
    let key = state_key(&src, &action);
    let mut trace = memory
        .state(&key)?
        .map(|s| Trace::decode(&s))
        .transpose()?
        .unwrap_or_default();
    trace.update(&target);
    let best = &trace.best(Readout::Fast).unwrap().label;
    memory.set_state(&key, &trace.encode())?;
    memory.write_record(&group(&src), &action, best)?;
    Ok(format!(
        "Observed {src} → {action} → {target}. Current prediction for {action} from {src}: {best}."
    ))
}
pub(crate) fn predict(memory: &Memory, src: &str, action: &str) -> Result<String> {
    let src = entity(src)?;
    let action = entity(action)?;
    let Some(s) = memory.state(&state_key(&src, &action))? else {
        return Ok(format!("I have no observations for {action} from {src}."));
    };
    let trace = Trace::decode(&s)?;
    let best = trace.best(Readout::Fast).ok_or("Missing outcomes.")?;
    let total: u64 = trace.outcomes.iter().map(|o| u64::from(o.count)).sum();
    Ok(format!(
        "I predict {} after {action} from {src}. Observed {} of {total} retained outcomes there.",
        best.label, best.count
    ))
}
pub(crate) fn plan(memory: &Memory, src: &str, goal: &str) -> Result<(String, usize)> {
    let src = entity(src)?;
    let goal = entity(goal)?;
    if src == goal {
        return Ok((format!("You are already at {goal}."), 0));
    }
    let mut queue = VecDeque::from([src.clone()]);
    let mut parents = HashMap::from([(src.clone(), (String::new(), String::new()))]);
    let mut expanded = 0;
    let mut clipped = false;
    while let Some(at) = queue.pop_front() {
        if expanded == 128 {
            clipped = true;
            break;
        }
        expanded += 1;
        let edges = memory.by_kind(&group(&at), 33)?;
        clipped |= edges.len() > 32;
        for r in edges.into_iter().take(32) {
            if parents.contains_key(&r.value) {
                continue;
            }
            let dest = r.value.clone();
            parents.insert(dest.clone(), (at.clone(), r.key));
            if dest == goal {
                let mut steps = vec![];
                let mut cur = dest;
                while cur != src {
                    let (prev, action) = &parents[&cur];
                    steps.push(format!("{prev} —{action}→ {cur}"));
                    cur = prev.clone();
                }
                steps.reverse();
                return Ok((
                    format!(
                        "Predicted route ({} actions):\n{}",
                        steps.len(),
                        steps.join("\n")
                    ),
                    expanded,
                ));
            }
            queue.push_back(dest);
        }
    }
    Ok((
        if clipped {
            "The planning budget ended before I found a route.".into()
        } else {
            format!("I have no learned route from {src} to {goal}.")
        },
        expanded,
    ))
}

pub const READOUTS: [&str; 4] = [
    "Lifetime frequency",
    "Slow trace",
    "Fast trace",
    "Surprise gate",
];
pub struct DriftReport {
    pub seed: u64,
    pub events: usize,
    pub changes: usize,
    pub early: usize,
    pub accurate: [usize; 4],
    pub after_change: [usize; 4],
    pub observed: [usize; 4],
}
impl DriftReport {
    pub fn csv(&self) -> String {
        let mut s=String::from("seed,events,changes,early_events,method,latent_correct,observed_correct,early_correct\n");
        for (i, name) in READOUTS.iter().enumerate() {
            writeln!(
                s,
                "{},{},{},{},{},{},{},{}",
                self.seed,
                self.events,
                self.changes,
                self.early,
                name,
                self.accurate[i],
                self.observed[i],
                self.after_change[i]
            )
            .unwrap();
        }
        s
    }
}
pub fn drift(seed: u64, events: usize) -> Result<DriftReport> {
    if !(64..=1_000_000).contains(&events) {
        return Err("Use 64–1,000,000 observations.".into());
    }
    let mut rng = crate::bench::Rng(seed);
    let mut traces = vec![Trace::default(); 16];
    let mut latent = [0usize; 16];
    let mut age = [0usize; 16];
    let mut changed = [false; 16];
    let mut next = std::array::from_fn::<_, 16, _>(|i| {
        latent[i] = rng.index(4);
        20 + rng.index(61)
    });
    let labels = ["north", "east", "south", "west"];
    let mut r = DriftReport {
        seed,
        events,
        changes: 0,
        early: 0,
        accurate: [0; 4],
        after_change: [0; 4],
        observed: [0; 4],
    };
    for _ in 0..events {
        let k = rng.index(16);
        if age[k] == next[k] {
            latent[k] = (latent[k] + 1 + rng.index(3)) % 4;
            age[k] = 0;
            next[k] = 20 + rng.index(61);
            changed[k] = true;
            r.changes += 1;
        }
        let early = changed[k] && age[k] < 8;
        r.early += usize::from(early);
        let observed = if rng.index(100) < 20 {
            (latent[k] + 1 + rng.index(3)) % 4
        } else {
            latent[k]
        };
        for (i, mode) in [
            Readout::Frequency,
            Readout::Slow,
            Readout::Fast,
            Readout::Gated,
        ]
        .into_iter()
        .enumerate()
        {
            if let Some(o) = traces[k].best(mode) {
                let correct = o.label == labels[latent[k]];
                r.accurate[i] += usize::from(correct);
                r.after_change[i] += usize::from(correct && early);
                r.observed[i] += usize::from(o.label == labels[observed]);
            }
        }
        traces[k].update(labels[observed]);
        age[k] += 1;
    }
    Ok(r)
}
