//! Frozen challenge set. Only the evaluator imports this module.
use std::io::Write;
use synthera::{
    model::{Model, Session, START, VOCAB},
    Result,
};

const NAMES: [&str; 20] = [
    "Zorlen", "Kaevin", "Mivren", "Nyrell", "Valoro", "Jorvet", "Palynn", "Tyvona", "Orveth",
    "Lezari", "Vesrin", "Korynt", "Elnavi", "Soremi", "Nexlin", "Tovira", "Bravon", "Arenvi",
    "Celsor", "Denvia",
];
const TYPES: [&str; 6] = [
    "binding",
    "revision",
    "order",
    "causal",
    "transfer",
    "retention",
];
const ANSWERS: [(&str, &str); 10] = [
    ("amber", "coral"),
    ("cedar", "maple"),
    ("glass", "stone"),
    ("north", "south"),
    ("cloud", "river"),
    ("brass", "steel"),
    ("ocean", "field"),
    ("pearl", "ivory"),
    ("wheat", "olive"),
    ("lunar", "solar"),
];

struct Pair {
    left: String,
    right: String,
    a: &'static str,
    b: &'static str,
}

fn pair(kind: usize, i: usize) -> Pair {
    let (x, y) = (NAMES[i], NAMES[(i + 7) % 20]);
    let (a, b) = ANSWERS[i % 10];
    let (a, b) = match kind {
        2 => (x, y),
        3 => ("light", "sound"),
        _ => (a, b),
    };
    let prompt = |reverse: bool| {
        let (u, v) = if reverse { (b, a) } else { (a, b) };
        let (first, second) = if i % 2 == 0 { (x, y) } else { (y, x) };
        let subject = if i % 2 == 0 { first } else { second };
        let (p, q) = if i % 2 == 0 { (u, v) } else { (v, u) };
        match kind {
            0=>format!("{first} chose the code {p}. {second} chose {q}. The code selected by {subject} was "),
            1=>if i%2==0 {format!("{x}'s badge read {v}. A clerk replaced it with {u}. The badge now reads ")}
                else {format!("{x}'s badge now reads {u}. Until a clerk replaced it, it read {v}. The new badge reads ")},
            2=>if i%2==0 {format!("{v} left after the guard. {u} left before the guard. The first one to leave was ")}
                else {format!("{u} left before the guard. {v} left after the guard. The first one to leave was ")},
            3=>format!("In {x}'s lab a tap makes {p} and a push makes {q}. {y} {} the switch. This produced ",if i%2==0 {"tapped"}else{"pushed"}),
            4=>format!("In {x}'s dialect, zup means {p} and vek means {q}. {y} translated {} as ",if i%2==0 {"zup"}else{"vek"}),
            _=>format!("{first} signed {p}. {second} signed {q}. A train went past the station. The rain stopped and the last passengers hurried across the quiet square. The signature of {subject} was ")
        }
    };
    Pair {
        left: prompt(false),
        right: prompt(true),
        a,
        b,
    }
}

pub(super) fn audit(train: &[u8], valid: &[u8]) -> Result<()> {
    for name in NAMES {
        for data in [train, valid] {
            if data
                .windows(name.len())
                .any(|s| s.eq_ignore_ascii_case(name.as_bytes()))
            {
                return Err(format!("challenge entity {name} overlaps selected data").into());
            }
        }
    }
    Ok(())
}

fn rank(model: &Model, prefix: &str, a: &str, b: &str) -> f64 {
    let mut state = model.session();
    let mut next = model.predict(&mut state, START);
    for byte in prefix.bytes() {
        state.observe(&next, byte);
        next = model.predict(&mut state, u16::from(byte));
    }
    let score = |mut state: Session, mut p: [f32; VOCAB], word: &str| {
        let mut sum = 0.;
        for byte in word.bytes() {
            sum += f64::from(p[byte as usize].max(1e-30)).ln();
            state.observe(&p, byte);
            p = model.predict(&mut state, u16::from(byte));
        }
        (sum + f64::from(p[b' ' as usize].max(1e-30)).ln()) / (word.len() + 1) as f64
    };
    score(state.clone(), next, a) - score(state, next, b)
}

pub(super) fn report(
    model: &Model,
    mut out: impl Write,
    mut check: impl FnMut() -> Result<()>,
) -> Result<[usize; 6]> {
    writeln!(out, "category,pair,left_margin,right_margin,correct,both")?;
    let mut wins = [0; 6];
    for (kind, name) in TYPES.iter().enumerate() {
        for i in 0..20 {
            check()?;
            let t = pair(kind, i);
            let left = rank(model, &t.left, t.a, t.b);
            let right = rank(model, &t.right, t.b, t.a);
            let both = usize::from(left > 0. && right > 0.);
            let correct = usize::from(left > 0.) + usize::from(right > 0.);
            wins[kind] += both;
            writeln!(out, "{name},{i},{left:.9},{right:.9},{correct},{both}")?;
        }
    }
    Ok(wins)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unique_balanced_questions() {
        let mut prompts = std::collections::HashSet::new();
        for k in 0..6 {
            for i in 0..20 {
                let t = pair(k, i);
                assert_ne!(t.a, t.b);
                assert_eq!(t.a.len(), t.b.len());
                assert!(prompts.insert(t.left));
                assert!(prompts.insert(t.right));
            }
        }
        assert_eq!(prompts.len(), 240);
        assert!(audit(b"zorlen", b"").is_err());
    }
}
