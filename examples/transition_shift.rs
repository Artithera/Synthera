//! Balanced two-symbol benchmark for causal adaptation after a context shift.

use synthera::model::{Config, Model, OnlineUpdate, Session, VOCAB};
use synthera::train::Metrics;
use synthera::Result;

const OUTGOING: usize = 4_096;
const WINDOW: usize = 1_024;
const LR: f32 = 0.04;
const STAY: usize = 7 * OUTGOING / 8;
const SWITCH: usize = OUTGOING / 8;

/// Shuffle outgoing edges then take an Euler circuit. Every phase starts and
/// ends at 'a', sees equal counts of both bytes, and has exact transition counts.
fn phase(stays: usize, mut rng: u64) -> Vec<u8> {
    let mut edges = [Vec::new(), Vec::new()];
    for (state, destinations) in edges.iter_mut().enumerate() {
        destinations.resize(stays, state);
        destinations.resize(OUTGOING, 1 - state);
        for i in (1..OUTGOING).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            destinations.swap(i, (rng % (i as u64 + 1)) as usize);
        }
    }

    let mut stack = vec![0];
    let mut path = Vec::with_capacity(2 * OUTGOING + 1);
    while let Some(&state) = stack.last() {
        if let Some(next) = edges[state].pop() {
            stack.push(next);
        } else {
            path.push(b'a' + stack.pop().unwrap() as u8);
        }
    }
    path.reverse();
    path.remove(0); // The initial 'a' is the known input, not a scored target.
    path
}

fn score(
    model: &mut Model,
    session: &mut Session,
    mut input: u16,
    bytes: &[u8],
    update: Option<OnlineUpdate>,
) -> Result<(Metrics, Metrics)> {
    let mut first = Metrics::default();
    let mut last = Metrics::default();
    for (idx, &target) in bytes.iter().enumerate() {
        // adapt_step_with_update returns the distribution from before the update.
        let probabilities = if let Some(update) = update {
            model.adapt_step_with_update(session, input, target, LR, update)?
        } else {
            let probabilities = model.predict(session, input);
            session.observe(&probabilities, target);
            probabilities
        };
        if idx < WINDOW {
            first.record(&probabilities, target);
        }
        if idx >= bytes.len() - WINDOW {
            last.record(&probabilities, target);
        }
        input = u16::from(target);
    }
    Ok((first, last))
}

/// Two learned probabilities: P(b | a) and P(b | b).
/// The same online predictor is used before and after the unannounced switch.
fn score_markov(p_b: &mut [f32; 2], mut previous: u8, bytes: &[u8]) -> (Metrics, Metrics) {
    const ALPHA: f32 = 0.01;
    let mut first = Metrics::default();
    let mut last = Metrics::default();
    for (idx, &target) in bytes.iter().enumerate() {
        let p = &mut p_b[usize::from(previous - b'a')];
        let mut probabilities = [0.0; VOCAB];
        probabilities[usize::from(b'a')] = 1.0 - *p;
        probabilities[usize::from(b'b')] = *p;
        if idx < WINDOW {
            first.record(&probabilities, target);
        }
        if idx >= bytes.len() - WINDOW {
            last.record(&probabilities, target);
        }
        let observed = if target == b'b' { 1.0 } else { 0.0 };
        *p += ALPHA * (observed - *p);
        previous = target;
    }
    (first, last)
}

fn main() -> Result<()> {
    println!("seed,shift,update,pre_shift_last_bpb,post_shift_first_bpb,post_shift_last_bpb,post_shift_last_accuracy");
    for seed in [73, 101, 199] {
        for (shift, pre_stays, post_stays) in [
            ("stay-to-switch", STAY, SWITCH),
            ("switch-to-stay", SWITCH, STAY),
        ] {
            let pre = phase(pre_stays, seed);
            let post = phase(post_stays, seed + 1_000);
            let mut checkpoint = Model::new(Config {
                groups: 4,
                active: 2,
                width: 16,
                chunk: 16,
                seed,
            })?;
            let mut state = checkpoint.session();
            let (_, pre_last) = score(
                &mut checkpoint,
                &mut state,
                u16::from(b'a'),
                &pre,
                Some(OnlineUpdate::All),
            )?;
            let mut p_b = [0.5; 2];
            let (_, markov_pre) = score_markov(&mut p_b, b'a', &pre);
            let (markov_first, markov_last) = score_markov(&mut p_b, *pre.last().unwrap(), &post);
            println!(
                "{seed},{shift},markov,{:.6},{:.6},{:.6},{:.6}",
                markov_pre.bits_per_byte(),
                markov_first.bits_per_byte(),
                markov_last.bits_per_byte(),
                markov_last.accuracy()
            );

            // Same warmed weights and session in every condition, no state reset.
            for (mode, update) in [
                ("session-only", None),
                ("bias-only", Some(OnlineUpdate::BiasOnly)),
                ("readout-only", Some(OnlineUpdate::ReadoutOnly)),
                ("full", Some(OnlineUpdate::All)),
            ] {
                let (first, last) = score(
                    &mut checkpoint.clone(),
                    &mut state.clone(),
                    u16::from(*pre.last().unwrap()),
                    &post,
                    update,
                )?;
                println!(
                    "{seed},{shift},{mode},{:.6},{:.6},{:.6},{:.6}",
                    pre_last.bits_per_byte(),
                    first.bits_per_byte(),
                    last.bits_per_byte(),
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
    fn phases_have_same_marginals_and_opposite_transition_counts() {
        for stays in [STAY, SWITCH] {
            let bytes = phase(stays, 73);
            assert_eq!(bytes, phase(stays, 73));
            assert_ne!(bytes, phase(stays, 101));
            assert_eq!(bytes.len(), 2 * OUTGOING);
            assert_eq!(bytes.last(), Some(&b'a'));
            let mut counts = [[0; 2]; 2];
            let mut previous = 0;
            for byte in bytes {
                let next = usize::from(byte - b'a');
                counts[previous][next] += 1;
                previous = next;
            }
            assert_eq!(
                counts,
                [[stays, OUTGOING - stays], [OUTGOING - stays, stays]]
            );
        }
    }
}
