//! Measure cue recall and online rule reversal with a fixed nuisance gap.

use synthera::model::{Config, Model, OnlineUpdate, START};
use synthera::Result;

const TRIALS: usize = 2_048;
const WINDOW: usize = 256;
const LR: f32 = 0.04;
const ANSWERS: [u8; 2] = [b'0', b'1'];

/// Each scoring window gets exactly 50% of each cue, in random order.
fn cues(mut rng: u64) -> Vec<usize> {
    let mut sequence = Vec::with_capacity(TRIALS);
    for _ in 0..TRIALS / WINDOW {
        let mut block = [0; WINDOW];
        block[WINDOW / 2..].fill(1);
        for i in (1..WINDOW).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            block.swap(i, (rng % (i as u64 + 1)) as usize);
        }
        sequence.extend(block);
    }
    sequence
}

#[derive(Clone, Copy, Default)]
struct Replies {
    total: usize,
    loss: f64,
    correct: f64,
}

impl Replies {
    fn observe(&mut self, actual: f32, other: f32) {
        let sum = f64::from(actual) + f64::from(other);
        let probability = if sum > 0.0 {
            f64::from(actual) / sum
        } else {
            0.5
        };
        self.loss -= probability.max(1e-30).log2();
        self.correct += if actual > other {
            1.0
        } else if actual == other {
            0.5
        } else {
            0.0
        };
        self.total += 1;
    }

    fn bpb(self) -> f64 {
        self.loss / self.total as f64
    }
    fn accuracy(self) -> f64 {
        self.correct / self.total as f64
    }
}

fn run_phase(
    model: &mut Model,
    cues: &[usize],
    filler: Option<usize>,
    invert: bool,
    update: Option<OnlineUpdate>,
) -> Result<(Replies, Replies)> {
    let mut first = Replies::default();
    let mut last = Replies::default();
    let reply_position = filler.map_or(1, |gap| gap + 2);
    for (idx, &cue) in cues.iter().enumerate() {
        let label = cue ^ usize::from(invert);
        let targets = std::iter::once(b'A' + cue as u8)
            .chain(std::iter::repeat_n(b'.', filler.unwrap_or(0)))
            .chain(filler.map(|_| b'?'))
            .chain([ANSWERS[label]]);
        // Trials are independent for session state, not for learned weights.
        let mut session = model.session();
        session.enable_plasticity();
        let mut input = START;
        for (position, target) in targets.enumerate() {
            let probabilities = if let Some(mode) = update {
                model.adapt_step_with_update(&mut session, input, target, LR, mode)?
            } else {
                let probabilities = model.predict(&mut session, input);
                session.observe(&probabilities, target);
                probabilities
            };
            if position == reply_position {
                let actual = probabilities[usize::from(ANSWERS[label])];
                let other = probabilities[usize::from(ANSWERS[1 - label])];
                if idx < WINDOW {
                    first.observe(actual, other);
                }
                if idx >= cues.len() - WINDOW {
                    last.observe(actual, other);
                }
            }
            input = u16::from(target);
        }
    }
    Ok((first, last))
}

fn main() -> Result<()> {
    println!("seed,cue_to_reply_byte_steps,mode,warm_tail_bpb,warm_tail_accuracy,shift_first_bpb,shift_last_bpb,shift_last_accuracy");
    for seed in [73, 101, 199] {
        let pre = cues(seed);
        let post = cues(seed + 1_000);
        for filler in [None, Some(0), Some(3), Some(15), Some(31)] {
            let lag = filler.map_or(1, |gap| gap + 2);
            let mut checkpoint = Model::new(Config {
                groups: 2,
                active: 1,
                width: 8,
                chunk: 8,
                seed,
            })?;
            let (_, warm) = run_phase(
                &mut checkpoint,
                &pre,
                filler,
                false,
                Some(OnlineUpdate::All),
            )?;
            for (name, update) in [
                ("session-only", None),
                ("readout-only", Some(OnlineUpdate::ReadoutOnly)),
                ("full", Some(OnlineUpdate::All)),
            ] {
                let (first, last) =
                    run_phase(&mut checkpoint.clone(), &post, filler, true, update)?;
                println!(
                    "{seed},{lag},{name},{:.6},{:.6},{:.6},{:.6},{:.6}",
                    warm.bpb(),
                    warm.accuracy(),
                    first.bpb(),
                    last.bpb(),
                    last.accuracy()
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cue_windows_are_balanced_and_reproducible() {
        let sequence = cues(73);
        assert_eq!(sequence.len(), TRIALS);
        assert_eq!(sequence, cues(73));
        assert_ne!(sequence, cues(101));
        for window in sequence.chunks_exact(WINDOW) {
            assert_eq!(window.iter().filter(|&&x| x == 0).count(), WINDOW / 2);
            assert_eq!(window.iter().filter(|&&x| x == 1).count(), WINDOW / 2);
        }
    }

    #[test]
    fn equal_answer_weights_match_the_one_bit_reference() {
        let mut replies = Replies::default();
        replies.observe(0.05, 0.05);
        assert_eq!(replies.bpb(), 1.0);
        assert_eq!(replies.accuracy(), 0.5);
    }
}
