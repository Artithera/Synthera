use super::{cue_order, model, train_lag, Model, START, TRIALS};

const PATTERNS: usize = 64;
const PUNCTUATION: &[u8; 4] = b".,;~";
const WITH_CUES: &[u8; 4] = b".,AB";

fn next(rng: &mut u64) -> u64 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    *rng
}

fn filler(rng: &mut u64, size: usize, alphabet: &[u8]) -> Vec<u8> {
    (0..size)
        .map(|_| alphabet[(next(rng) % alphabet.len() as u64) as usize])
        .collect()
}

fn score(model: &Model, patterns: &[Vec<u8>]) -> (f64, f64) {
    score_with_plasticity(model, patterns, false)
}

fn score_with_plasticity(model: &Model, patterns: &[Vec<u8>], adaptive: bool) -> (f64, f64) {
    let [mut bits, mut correct] = [0.0, 0.0];
    for distractors in patterns {
        // Every distractor sequence is reused unchanged for both possible cues.
        for cue in 0..=1 {
            let mut state = model.session();
            if adaptive {
                state.enable_plasticity();
            }
            let mut input = START;
            for seen in std::iter::once(b'A' + cue)
                .chain(distractors.iter().copied())
                .chain([b'?'])
            {
                let prediction = model.predict(&mut state, input);
                state.observe(&prediction, seen);
                input = u16::from(seen);
            }
            let prediction = model.predict(&mut state, input);
            let actual = f64::from(prediction[usize::from(b'0' + cue)]);
            let other = f64::from(prediction[usize::from(b'1' - cue)]);
            let total = actual + other;
            let p = if total > 0.0 { actual / total } else { 0.5 };
            bits -= p.max(1e-30).log2();
            correct += match actual.total_cmp(&other) {
                std::cmp::Ordering::Greater => 1.0,
                std::cmp::Ordering::Equal => 0.5,
                std::cmp::Ordering::Less => 0.0,
            };
        }
    }
    let count = (2 * patterns.len()) as f64;
    (bits / count, correct / count)
}

#[test]
fn frozen_dot_probe_reproduces_the_fixed_filler_evaluator() {
    let model = model(73);
    for lag in [2, 5, 17] {
        let expected = super::eval(&model, lag);
        assert_eq!(score(&model, &[vec![b'.'; lag - 2]]), expected);
    }
}

#[test]
fn mixed_filler_is_seeded_and_stays_within_its_alphabet() {
    let a = filler(&mut 73, 64, PUNCTUATION);
    let b = filler(&mut 73, 64, PUNCTUATION);
    let c = filler(&mut 73, 64, WITH_CUES);
    assert_eq!(a, b);
    assert!(PUNCTUATION.iter().all(|x| a.contains(x)));
    for (&punct, &cue) in a.iter().zip(&c) {
        assert_eq!(
            PUNCTUATION.iter().position(|&x| x == punct),
            WITH_CUES.iter().position(|&x| x == cue)
        );
    }
}

#[test]
#[ignore = "bounded frozen distractor probe; run explicitly in release mode"]
fn delayed_distractor_report() {
    println!("seed,lag,filler_family,pattern_draws,conditional_reply_bits,reply_accuracy");
    for seed in [73, 101, 199] {
        let mut model = model(seed);
        train_lag(&mut model, 2, &cue_order(seed, TRIALS));
        for lag in [5, 17, 33] {
            let size = lag - 2;
            let dots = [vec![b'.'; size]];
            let repeat: Vec<_> = PUNCTUATION.iter().map(|&p| vec![p; size]).collect();
            let sample = |alphabet: &[u8]| -> Vec<_> {
                // Use matched random choices in the two mixed families.
                let mut rng = 100_000 + seed + lag as u64;
                (0..PATTERNS)
                    .map(|_| filler(&mut rng, size, alphabet))
                    .collect()
            };
            let punctuation = sample(PUNCTUATION);
            let cues = sample(WITH_CUES);
            for (name, patterns) in [
                ("dots", dots.as_slice()),
                ("other-repeats", &repeat[1..]),
                ("mixed-punctuation", punctuation.as_slice()),
                ("cue-interference", cues.as_slice()),
            ] {
                let (bits, accuracy) = score(&model, patterns);
                println!(
                    "{seed},{lag},{name},{},{bits:.6},{accuracy:.6}",
                    patterns.len()
                );
            }
        }
    }
}

/// Continue training the production sequence objective on short random fillers.
fn train_with_filler(model: &mut Model, cues: &[u8], alphabet: &[u8], mut rng: u64) {
    for &cue in cues {
        let distractors = filler(&mut rng, 3, alphabet);
        let mut session = model.session();
        let mut input = START;
        let window: Vec<_> = std::iter::once(b'A' + cue)
            .chain(distractors)
            .chain([b'?', b'0' + cue])
            .map(|target| {
                let trace = model.trace(&mut session, input, target);
                session.observe(&trace.probabilities, target);
                input = u16::from(target);
                trace
            })
            .collect();
        super::update_with_temporal_credit::<true>(model, &window, super::LR).unwrap();
    }
}

#[test]
#[ignore = "bounded short distractor curriculum; run explicitly in release mode"]
fn delayed_distractor_curriculum_report() {
    println!(
        "seed,lag,continuation,test_filler,pattern_draws,conditional_reply_bits,reply_accuracy"
    );
    for seed in [73, 101, 199] {
        let mut initial = model(seed);
        train_lag(&mut initial, 2, &cue_order(seed, TRIALS));
        let cues = cue_order(seed + 200_000, TRIALS);
        let mut punctuation = initial.clone();
        let mut competing = initial.clone();
        // Same cue order, lengths, updates, and random indices. Only two
        // symbols in the continuation alphabet differ between the arms.
        train_with_filler(&mut punctuation, &cues, PUNCTUATION, seed + 700_000);
        train_with_filler(&mut competing, &cues, WITH_CUES, seed + 700_000);
        for lag in [5, 17, 33] {
            for (family, alphabet) in [("punctuation", PUNCTUATION), ("with-cues", WITH_CUES)] {
                // At lag 5, fresh draws share the finite support of training.
                // Longer sequences are strictly outside the training lengths.
                let mut rng = seed + 900_000 + lag as u64;
                let patterns: Vec<_> = (0..PATTERNS)
                    .map(|_| filler(&mut rng, lag - 2, alphabet))
                    .collect();
                for (arm, checkpoint) in [
                    ("none", &initial),
                    ("punctuation", &punctuation),
                    ("with-cues", &competing),
                ] {
                    let (bits, accuracy) = score(checkpoint, &patterns);
                    println!("{seed},{lag},{arm},{family},{PATTERNS},{bits:.6},{accuracy:.6}");
                }
            }
        }
    }
}

#[test]
#[ignore = "bounded frozen plasticity ablation; run explicitly in release mode"]
fn delayed_plasticity_report() {
    println!("seed,filler_bytes,filler,plasticity,conditional_reply_bits,reply_accuracy");
    for seed in [73, 101, 199] {
        let mut checkpoint = model(seed);
        train_lag(&mut checkpoint, 2, &cue_order(seed, TRIALS));
        train_with_filler(
            &mut checkpoint,
            &cue_order(seed + 200_000, TRIALS),
            WITH_CUES,
            seed + 700_000,
        );

        for size in [32, 128, 512] {
            for (family, alphabet) in [("mixed", WITH_CUES), ("all-cues", b"ABAB")] {
                let mut rng = seed + 1_100_000 + size as u64;
                let patterns: Vec<_> = (0..PATTERNS)
                    .map(|_| filler(&mut rng, size, alphabet))
                    .collect();
                // Same frozen checkpoint, initial state, and stream in both
                // arms. No gradient steps and no persistent parameter changes.
                for adaptive in [false, true] {
                    let (bits, accuracy) = score_with_plasticity(&checkpoint, &patterns, adaptive);
                    println!("{seed},{size},{family},{adaptive},{bits:.6},{accuracy:.6}");
                }
            }
        }
    }
}
