//! Matched temporal-credit ablation for the delayed cue task.

use super::*;

const LR: f32 = 0.04;
const TRIALS: usize = 8_192;
const CHECKPOINTS: [usize; 3] = [512, 2_048, TRIALS];

fn episode(cue: u8, lag: usize) -> impl Iterator<Item = u8> {
    std::iter::once(b'A' + cue)
        .chain(std::iter::repeat_n(b'.', lag.saturating_sub(2)))
        .chain((lag > 1).then_some(b'?'))
        .chain(std::iter::once(b'0' + cue))
}

fn model(seed: u64) -> Model {
    Model::new(Config {
        groups: 2,
        active: 1,
        width: 8,
        chunk: 64,
        seed,
    })
    .unwrap()
}

fn traces(model: &Model, cue: u8, lag: usize) -> Vec<Trace> {
    let mut session = model.session();
    let mut input = START;
    episode(cue, lag)
        .map(|target| {
            let trace = model.trace(&mut session, input, target);
            session.observe(&trace.probabilities, target);
            input = u16::from(target);
            trace
        })
        .collect()
}

fn eval(model: &Model, lag: usize) -> (f64, f64) {
    let [mut loss, mut correct] = [0.0, 0.0];
    for cue in 0..=1 {
        let mut session = model.session();
        let mut input = START;
        for (position, target) in episode(cue, lag).enumerate() {
            let probabilities = model.predict(&mut session, input);
            if position == lag {
                let actual = f64::from(probabilities[usize::from(target)]);
                let other = f64::from(probabilities[usize::from(b'0' + 1 - cue)]);
                let sum = actual + other;
                let p = if sum > 0.0 { actual / sum } else { 0.5 };
                loss -= p.max(1e-30).log2();
                correct += match actual.total_cmp(&other) {
                    std::cmp::Ordering::Greater => 1.0,
                    std::cmp::Ordering::Equal => 0.5,
                    std::cmp::Ordering::Less => 0.0,
                };
            }
            session.observe(&probabilities, target);
            input = u16::from(target);
        }
    }
    (loss / 2.0, correct / 2.0)
}

fn cue_order(mut rng: u64, trials: usize) -> Vec<u8> {
    let mut order = Vec::with_capacity(trials);
    for _ in 0..trials / 256 {
        let mut block = [0; 256];
        block[128..].fill(1);
        for i in (1..block.len()).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            block.swap(i, (rng % (i as u64 + 1)) as usize);
        }
        order.extend(block);
    }
    order
}

fn report<const THROUGH_TIME: bool>(seed: u64, lag: usize, cues: &[u8]) {
    let mut model = model(seed);
    let mode = if THROUGH_TIME { "bptt" } else { "detached" };
    for (idx, &cue) in cues.iter().enumerate() {
        let window = traces(&model, cue, lag);
        update_with_temporal_credit::<THROUGH_TIME>(&mut model, &window, LR).unwrap();
        let trials = idx + 1;
        if CHECKPOINTS.contains(&trials) {
            let (bits, accuracy) = eval(&model, lag);
            println!("{seed},{lag},{mode},{trials},{bits:.6},{accuracy:.6}");
        }
    }
}

#[test]
fn one_trace_update_is_identical_with_or_without_temporal_credit() {
    let mut bptt = model(73);
    let mut detached = bptt.clone();
    let window = traces(&bptt, 0, 2);
    let one = &window[..1];
    assert_eq!(
        update_with_temporal_credit::<true>(&mut bptt, one, LR),
        update_with_temporal_credit::<false>(&mut detached, one, LR)
    );
    assert_eq!(bptt.bias, detached.bias);
    assert_eq!(bptt.router, detached.router);
    for (x, y) in bptt.groups.iter().zip(&detached.groups) {
        assert_eq!(x.arrays(), y.arrays());
    }
}

#[test]
fn temporal_credit_changes_a_multistep_update() {
    let mut bptt = model(73);
    let mut detached = bptt.clone();
    let window = traces(&bptt, 0, 2);
    update_with_temporal_credit::<true>(&mut bptt, &window, LR).unwrap();
    update_with_temporal_credit::<false>(&mut detached, &window, LR).unwrap();
    assert!(bptt
        .groups
        .iter()
        .zip(&detached.groups)
        .any(|(x, y)| x.embed != y.embed));
}

#[test]
#[ignore = "bounded CPU research report; run explicitly in release mode"]
fn delayed_credit_report() {
    println!(
        "seed,cue_to_reply_byte_steps,mode,training_trials,conditional_reply_bits,reply_accuracy"
    );
    for seed in [73, 101, 199] {
        let order = cue_order(seed, TRIALS);
        for lag in [1, 2, 5, 17, 33] {
            report::<false>(seed, lag, &order);
            report::<true>(seed, lag, &order);
        }
    }
}

fn train_lag(model: &mut Model, lag: usize, cues: &[u8]) {
    for &cue in cues {
        let window = traces(model, cue, lag);
        update_with_temporal_credit::<true>(model, &window, LR).unwrap();
    }
}

#[test]
#[ignore = "bounded curriculum comparison; run explicitly in release mode"]
fn delayed_curriculum_report() {
    println!(
        "seed,target_lag,arm,training_trials,target_bits,target_accuracy,lag2_bits,lag2_accuracy"
    );
    for seed in [73, 101, 199] {
        let order = cue_order(seed, 2 * TRIALS);
        let (warm, continuation) = order.split_at(TRIALS);
        let mut short = model(seed);
        train_lag(&mut short, 2, warm);
        for lag in [5, 17] {
            let mut fixed = model(seed);
            train_lag(&mut fixed, lag, warm);
            for (arm, mut model) in [("fixed", fixed), ("short-first", short.clone())] {
                for (after, count) in [(false, TRIALS), (true, 2 * TRIALS)] {
                    if after {
                        train_lag(&mut model, lag, continuation);
                    }
                    let (bits, accuracy) = eval(&model, lag);
                    let (short_bits, short_accuracy) = eval(&model, 2);
                    println!(
                        "{seed},{lag},{arm},{count},{bits:.6},{accuracy:.6},{short_bits:.6},{short_accuracy:.6}"
                    );
                }
            }
        }
    }
}

#[path = "delayed_credit/distractors.rs"]
mod distractors;
