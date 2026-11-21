use crate::Result;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

pub type List = Vec<i32>;
pub type Examples = Vec<(List, List)>;
pub const NAMES: [&str; 12] = [
    "reverse",
    "sort",
    "unique",
    "double",
    "increment",
    "negate",
    "absolute",
    "even",
    "odd",
    "drop-first",
    "drop-last",
    "rotate",
];
const OPS: usize = NAMES.len();
const FEATURES: usize = 20;
pub const WIDTH: usize = 32;
pub const DEPTH: usize = 5;
pub const MAX_LIST: usize = 192;

pub fn parse_list(text: &str) -> Result<List> {
    let t = text.trim();
    let body = t
        .strip_prefix('[')
        .and_then(|x| x.strip_suffix(']'))
        .ok_or("Use a list such as [3, -2, 1].")?;
    if body.trim().is_empty() {
        return Ok(vec![]);
    }
    let values = body
        .split(',')
        .map(|n| {
            n.trim()
                .parse::<i32>()
                .map_err(|_| "Each list item must be a signed 32-bit integer.".to_string())
        })
        .collect::<Result<List>>()?;
    if values.len() > MAX_LIST {
        return Err(format!("Use at most {MAX_LIST} items per list."));
    }
    Ok(values)
}
pub fn parse_examples(text: &str) -> Result<Examples> {
    let pairs = text
        .split(';')
        .map(|s| {
            let (x, y) = s
                .split_once("->")
                .or_else(|| s.split_once('→'))
                .ok_or("Separate each input and output with ->.")?;
            Ok((parse_list(x)?, parse_list(y)?))
        })
        .collect::<Result<Examples>>()?;
    if !(2..=8).contains(&pairs.len()) {
        return Err("Provide between two and eight demonstrations separated by semicolons.".into());
    }
    if pairs
        .iter()
        .enumerate()
        .any(|(i, (x, _))| pairs[..i].iter().any(|(old, _)| old == x))
    {
        return Err("Use distinct example inputs.".into());
    }
    Ok(pairs)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct Recipe(pub Vec<u8>);
impl Recipe {
    pub fn parse(text: &str) -> Result<Self> {
        if text.trim() == "identity" {
            return Ok(Self::default());
        }
        let ops = text
            .split('|')
            .map(|s| {
                NAMES
                    .iter()
                    .position(|n| *n == s.trim())
                    .map(|i| i as u8)
                    .ok_or_else(|| format!("Unknown operation '{}'.", s.trim()))
            })
            .collect::<Result<Vec<_>>>()?;
        if ops.len() > 32 {
            return Err("A pipeline can contain up to 32 operations.".into());
        }
        Ok(Self(ops))
    }
    pub fn label(&self) -> String {
        if self.0.is_empty() {
            return "identity".into();
        }
        self.0
            .iter()
            .map(|op| NAMES[*op as usize])
            .collect::<Vec<_>>()
            .join(" | ")
    }
    pub fn run(&self, input: &[i32]) -> Option<List> {
        self.0
            .iter()
            .try_fold(input.to_vec(), |v, &op| apply(op, &v))
    }
    pub fn rust(&self) -> String {
        let mut lines = vec![
            "pub fn transform(input: &[i32]) -> Option<Vec<i32>> {".to_string(),
            "    let mut v = input.to_vec();".into(),
        ];
        for &op in &self.0 {
            let line = match op {
                0 => "v.reverse();", 1 => "v.sort_unstable();",
                2 => "{ let mut seen = std::collections::HashSet::new(); v.retain(|x| seen.insert(*x)); }",
                3 => "for x in &mut v { *x = x.checked_mul(2)?; }",
                4 => "for x in &mut v { *x = x.checked_add(1)?; }",
                5 => "for x in &mut v { *x = x.checked_neg()?; }",
                6 => "for x in &mut v { *x = x.checked_abs()?; }",
                7 => "v.retain(|x| x % 2 == 0);", 8 => "v.retain(|x| x % 2 != 0);",
                9 => "if !v.is_empty() { v.remove(0); }", 10 => "v.pop();",
                _ => "if !v.is_empty() { v.rotate_left(1); }",
            };
            lines.push(format!("    {line}"));
        }
        lines.extend(["    Some(v)".into(), "}".into()]);
        lines.join("\n")
    }
}
pub(crate) fn apply(op: u8, input: &[i32]) -> Option<List> {
    let mut v = input.to_vec();
    match op {
        0 => v.reverse(),
        1 => v.sort_unstable(),
        2 => {
            let mut seen = HashSet::with_capacity(v.len());
            v.retain(|x| seen.insert(*x));
        }
        3 => {
            for x in &mut v {
                *x = x.checked_mul(2)?;
            }
        }
        4 => {
            for x in &mut v {
                *x = x.checked_add(1)?;
            }
        }
        5 => {
            for x in &mut v {
                *x = x.checked_neg()?;
            }
        }
        6 => {
            for x in &mut v {
                *x = x.checked_abs()?;
            }
        }
        7 => v.retain(|x| x % 2 == 0),
        8 => v.retain(|x| x % 2 != 0),
        9 => {
            if !v.is_empty() {
                v.remove(0);
            }
        }
        10 => {
            v.pop();
        }
        11 => {
            if !v.is_empty() {
                v.rotate_left(1);
            }
        }
        _ => return None,
    }
    Some(v)
}

// Signed residual features are local signals between a working state and its target.
pub(crate) fn features(a: &[i32], b: &[i32]) -> [i32; FEATURES] {
    let sum = |x: &[i32]| -> i64 { x.iter().map(|&n| i64::from(n)).sum() };
    let sa = sum(a);
    let sb = sum(b);
    let ordered = |x: &[i32]| x.windows(2).all(|w| w[0] <= w[1]);
    let desc = |x: &[i32]| x.windows(2).all(|w| w[0] >= w[1]);
    let same_len = a.len() == b.len();
    let tests = [
        true,
        same_len,
        a.len() > b.len(),
        a.len() == b.len() + 1,
        a.first() == b.first(),
        a.last() == b.last(),
        a.first() == b.last(),
        ordered(a),
        ordered(b),
        desc(b),
        sb > sa,
        sb < sa,
        sb == sa,
        sb == 2 * sa,
        sb == -sa,
        sb == sa + a.len() as i64,
        b.iter().all(|v| v % 2 == 0),
        b.iter().all(|v| v % 2 != 0),
        b.iter().all(|v| *v >= 0),
        a.iter().any(|v| *v < 0),
    ];
    tests.map(i32::from)
}
#[derive(Clone)]
pub struct Policy {
    weights: [[i16; FEATURES]; OPS],
}
impl Default for Policy {
    fn default() -> Self {
        Self {
            weights: [[0; FEATURES]; OPS],
        }
    }
}
impl Policy {
    pub fn encode(&self) -> String {
        self.weights
            .iter()
            .flatten()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",")
    }
    pub fn decode(s: &str) -> Result<Self> {
        let mut model = Self::default();
        let w = s
            .split(',')
            .map(str::parse::<i16>)
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| "Invalid controller weights.")?;
        if w.len() != FEATURES * OPS || w.iter().any(|v| !(-96..=96).contains(v)) {
            return Err("Unexpected controller dimensions.".into());
        }
        for (dst, src) in model.weights.iter_mut().flatten().zip(w) {
            *dst = src;
        }
        Ok(model)
    }
}
pub trait Scorer {
    fn scores(&self, f: &[i32; FEATURES]) -> [i32; OPS];
}
impl Scorer for Policy {
    fn scores(&self, f: &[i32; FEATURES]) -> [i32; OPS] {
        self.weights
            .map(|w| w.iter().zip(f).map(|(&x, &y)| i32::from(x) * y).sum())
    }
}
impl Policy {
    // Each validated trajectory leaves a local eligibility vector. Only prediction errors
    // trigger lasting updates. Saturation bounds the effect of repeated examples.
    pub fn reinforce(&mut self, recipe: &Recipe, examples: &Examples) {
        for (x, goal) in examples {
            let mut state = x.clone();
            for &op in &recipe.0 {
                let f = features(&state, goal);
                let scores = self.scores(&f);
                let best = (0..OPS)
                    .max_by_key(|&i| (scores[i], std::cmp::Reverse(i)))
                    .unwrap();
                let target = op as usize;
                if best != target {
                    for (j, &feature) in f.iter().enumerate() {
                        let v = feature as i16;
                        self.weights[target][j] = (self.weights[target][j] + v).clamp(-96, 96);
                        self.weights[best][j] = (self.weights[best][j] - v).clamp(-96, 96);
                    }
                }
                let Some(next) = apply(op, &state) else { break };
                state = next;
            }
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Blind,
    Residual,
    Plastic,
    Counterflow,
    TwoWayResidual,
}
#[derive(Debug, Default)]
pub struct Search {
    pub recipe: Option<Recipe>,
    pub probes: usize,
    pub steps: usize,
    pub peak_states: usize,
}
struct Node {
    state: Rc<Vec<List>>,
    recipe: Recipe,
    priority: i32,
    order: usize,
}

// Only bijections (or injective operations on a checked domain) may send a
// backward signal. A collision is a constructive witness for the missing suffix.
fn undo(op: u8, x: &[i32]) -> Option<List> {
    match op {
        0 | 5 => apply(op, x),
        3 => x.iter().map(|&n| (n % 2 == 0).then_some(n / 2)).collect(),
        4 => x.iter().map(|n| n.checked_sub(1)).collect(),
        11 => {
            let mut v = x.to_vec();
            if !v.is_empty() {
                v.rotate_right(1);
            }
            Some(v)
        }
        _ => None,
    }
}

fn cost(a: &[i32], b: &[i32]) -> i32 {
    let length = a.len().abs_diff(b.len()) as i32;
    let differences: i32 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| {
            if x == y {
                0
            } else {
                4 + x.abs_diff(y).min(16) as i32
            }
        })
        .sum();
    length * 16 + differences
}
pub fn solve(examples: &Examples, policy: &impl Scorer, mode: Mode, budget: usize) -> Search {
    let mut result = Search::default();
    if examples.is_empty() {
        return result;
    }
    let start: Vec<_> = examples.iter().map(|p| p.0.clone()).collect();
    let goals: Vec<_> = examples.iter().map(|p| &p.1).collect();
    if start.iter().eq(goals.iter().copied()) {
        result.recipe = Some(Recipe::default());
        return result;
    }
    let mut front = vec![Node {
        state: Rc::new(start),
        recipe: Recipe::default(),
        priority: 0,
        order: 0,
    }];
    let mut incoming = HashMap::new();
    for depth in 0..DEPTH {
        if depth == 1 && matches!(mode, Mode::Counterflow | Mode::TwoWayResidual) {
            for op in [0, 3, 4, 5, 11] {
                if result.probes >= budget {
                    return result;
                }
                result.probes += 1;
                let states: Option<Vec<List>> = goals
                    .iter()
                    .map(|g| {
                        result.steps += 1;
                        undo(op, g)
                    })
                    .collect();
                if let Some(states) = states {
                    incoming.entry(states).or_insert(op);
                }
            }
            for n in &front {
                if let Some(&op) = incoming.get(n.state.as_ref()) {
                    let mut path = n.recipe.clone();
                    path.0.push(op);
                    result.recipe = Some(path);
                    return result;
                }
            }
        }
        let mut next = Vec::new();
        // Deduplicate only within one wave. Bounded by WIDTH * OPS.
        let mut distinct = HashSet::new();
        for node in &front {
            let mut ops = std::array::from_fn::<_, OPS, _>(|i| i as u8);
            let mut votes = [0; OPS];
            if matches!(mode, Mode::Plastic | Mode::Counterflow) {
                for (state, goal) in node.state.iter().zip(&goals) {
                    let scores = policy.scores(&features(state, goal));
                    for (v, s) in votes.iter_mut().zip(scores) {
                        *v += s;
                    }
                }
                ops.sort_by_key(|&op| std::cmp::Reverse(votes[op as usize]));
            }
            for op in ops {
                if result.probes >= budget {
                    return result;
                }
                result.probes += 1;
                let states: Option<Vec<List>> = node
                    .state
                    .iter()
                    .map(|s| {
                        result.steps += 1;
                        apply(op, s)
                    })
                    .collect();
                let Some(states) = states else { continue };
                if states == *node.state {
                    continue;
                }
                if states.iter().eq(goals.iter().copied()) {
                    let mut path = node.recipe.clone();
                    path.0.push(op);
                    result.recipe = Some(path);
                    return result;
                }
                if depth + 2 <= DEPTH {
                    if let Some(&suffix) = incoming.get(&states) {
                        let mut path = node.recipe.clone();
                        path.0.extend([op, suffix]);
                        result.recipe = Some(path);
                        return result;
                    }
                }
                if depth + 1 == DEPTH {
                    continue;
                }
                let states = Rc::new(states);
                if !distinct.insert(Rc::clone(&states)) {
                    continue;
                }
                let priority = match mode {
                    Mode::Blind => 0,
                    _ => {
                        let residual: i32 =
                            states.iter().zip(&goals).map(|(a, b)| cost(a, b)).sum();
                        residual * 8
                            - if matches!(mode, Mode::Plastic | Mode::Counterflow) {
                                votes[op as usize].clamp(-128, 128)
                            } else {
                                0
                            }
                    }
                };
                let mut recipe = node.recipe.clone();
                recipe.0.push(op);
                next.push(Node {
                    state: states,
                    recipe,
                    priority,
                    order: result.probes,
                });
                result.peak_states = result
                    .peak_states
                    .max(front.len() + next.len() + incoming.len());
            }
        }
        next.sort_unstable_by_key(|n| (n.priority, n.order));
        next.truncate(WIDTH);
        if next.is_empty() {
            break;
        }
        front = next;
    }
    result
}
