//! Generators exist only in the evaluator. Observations have no rule IDs.
use super::*;
pub const LEN: usize = 32;
pub const TASKS: [&str; 4] = ["motion", "symbols", "math", "language"];
pub const VALID: usize = 4096;

struct Random(u64);
impl Random {
    fn index(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 32) as usize) % n
    }
}

pub fn series(task: &str, size: usize, test: bool) -> Vec<u8> {
    let mut rng = Random(if test { 7919 } else { 104729 });
    let mut out = Vec::with_capacity(size);
    for episode in 0..size / LEN {
        let (mut x, mut y) = (rng.index(8) as i32, rng.index(8) as i32);
        let mut letter = rng.index(16) as u8;
        let (mut dx, mut dy) = match (task, test) {
            ("motion", false) => [(1, 1), (1, 0), (0, 1), (1, -1)][episode % 4],
            ("motion", true) => [(1, 2), (2, -1)][episode % 2],
            ("math", false) => [(1, 1), (1, 0), (0, 1), (1, 7)][episode % 4],
            ("math", true) => [(2, 1), (1, 2)][episode % 2],
            _ => (0, 0),
        };
        for _ in 0..LEN {
            match task {
                "symbols" => {
                    out.push(b'a' + letter);
                    let mask = if test { [3, 6, 9, 12] } else { [1, 2, 4, 8] };
                    letter = (((letter << 1) & 15) | (letter >> 3)) ^ mask[episode % 4];
                }
                "motion" => {
                    out.push((x + 8 * y) as u8);
                    for (p, v) in [(&mut x, &mut dx), (&mut y, &mut dy)] {
                        *p += *v;
                        if *p < 0 {
                            *p = -*p;
                            *v = -*v;
                        }
                        if *p > 7 {
                            *p = 14 - *p;
                            *v = -*v;
                        }
                    }
                }
                "math" => {
                    out.push((x + 8 * y) as u8);
                    x = (x + dx) % 8;
                    y = (y + dy) % 8;
                }
                _ => unreachable!(),
            }
        }
    }
    out
}

pub fn scramble(data: &mut [u8]) {
    let mut rng = Random(271828);
    for episode in data.chunks_exact_mut(LEN) {
        for i in (1..LEN).rev() {
            episode.swap(i, rng.index(i + 1));
        }
    }
}

pub fn continuous(task: &str) -> bool {
    matches!(task, "motion" | "math")
}
pub fn sensor(task: &str, b: u8) -> Signal {
    if !continuous(task) {
        return Signal::Symbol(b);
    }
    let mut x = [0.; D];
    x[0] = f32::from(b % 8) / 3.5 - 1.;
    x[1] = f32::from(b / 8) / 3.5 - 1.;
    Signal::Channels(x)
}

pub fn audit(train: &[u8], valid: &[u8]) -> Result<()> {
    let held: std::collections::HashSet<_> = valid.chunks_exact(LEN).collect();
    if train.chunks_exact(LEN).any(|s| held.contains(s)) {
        return Err("overlapping train and validation episodes".into());
    }
    Ok(())
}

/// Fit a single direction in frozen state space using unit displacements on
/// even rows. Test double displacements on odd rows with identical endpoints.
/// Latest position alone gives the same answer to both members of each pair.
pub fn direction(net: &Network) -> Result<(usize, usize)> {
    let pair = |x: u8, y: u8, d: u8| -> Result<[[f32; D]; 2]> {
        let mut result = [[0.; D]; 2];
        for (i, a) in [x - d, x + d].into_iter().enumerate() {
            let mut s = net.state();
            net.observe(&mut s, Signal::Start)?;
            net.observe(&mut s, sensor("motion", a + 8 * y))?;
            net.observe(&mut s, sensor("motion", x + 8 * y))?;
            result[i] = *s.representation();
        }
        Ok(result)
    };
    let mut axis = [0.; D];
    for y in (0..8).step_by(2) {
        for x in 1..7 {
            let [right, left] = pair(x, y, 1)?;
            for j in 0..D {
                axis[j] += right[j] - left[j];
            }
        }
    }
    let (mut wins, mut count) = (0, 0);
    for y in (1..8).step_by(2) {
        for x in 2..6 {
            let [right, left] = pair(x, y, 2)?;
            let delta: f32 = (0..D).map(|j| axis[j] * (right[j] - left[j])).sum();
            wins += usize::from(delta > 0.);
            count += 1;
        }
    }
    Ok((wins, count))
}

#[test]
fn separate_rules_and_order_control() {
    for source in ["motion", "symbols", "math"] {
        for target in ["motion", "symbols", "math"] {
            let mut inputs = series(source, 16384, false);
            let held = series(target, VALID, true);
            audit(&inputs, &held).unwrap();
            scramble(&mut inputs);
            audit(&inputs, &held).unwrap();
        }
    }
    for t in ["motion", "math", "symbols"] {
        let mut train = series(t, 16384, false);
        let test = series(t, VALID, true);
        audit(&train, &test).unwrap();
        let mut old = train.clone();
        scramble(&mut train);
        assert_ne!(train, old);
        old.sort();
        train.sort();
        assert_eq!(train, old);
    }
}
