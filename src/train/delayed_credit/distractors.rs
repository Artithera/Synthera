use super::{cue_order, model, train_lag, Model, Trace, START, TRIALS};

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
fn train_with_filler(model: &mut Model, cues: &[u8], alphabet: &[u8], rng: u64) {
    train_mixed(model, cues, alphabet, rng, None);
}

fn train_mixed(
    model: &mut Model,
    cues: &[u8],
    alphabet: &[u8],
    mut rng: u64,
    frozen: Option<(&Model, Freeze)>,
) {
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
        cue_update(model, &window, frozen);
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

const CUE_FEATURES: usize = 16;
type CueVector = [f64; CUE_FEATURES];

fn cue_parts(size: usize) -> [Vec<Vec<u8>>; 3] {
    assert!(size == 3 || size >= 5);
    // Distinct filler strings, not just different RNG draws. For the small
    // lag-5 alphabet this uses all 64 possible strings exactly once.
    let [fit, dev, test] = if size == 3 {
        [32, 16, 16]
    } else {
        [128, 64, 128]
    };
    let mut rng = 1_941_313 + size as u64;
    let mut seen = std::collections::BTreeSet::new();
    [fit, dev, test].map(|count| {
        std::iter::from_fn(|| loop {
            let bytes = filler(&mut rng, size, WITH_CUES);
            if seen.insert(bytes.clone()) {
                return Some(bytes);
            }
        })
        .take(count)
        .collect()
    })
}

fn cue_vector(model: &Model, cue: u8, suffix: &[u8], retain: bool) -> (CueVector, f64) {
    assert_eq!(
        (model.config.groups, model.config.width, model.config.active),
        (2, 8, 1)
    );
    let mut state = model.session();
    let mut input = u16::from(b'?');
    if retain {
        input = START;
        for seen in std::iter::once(b'A' + cue)
            .chain(suffix.iter().copied())
            .chain([b'?'])
        {
            let p = model.predict(&mut state, input);
            state.observe(&p, seen);
            input = seen.into();
        }
    }
    // The synthetic target is constant: neither the reply nor the class is
    // revealed to inference until the feature vector has been extracted.
    cue_trace_vector(model.trace(&mut state, input, b'0'))
}

fn cue_trace_vector(trace: Trace) -> (CueVector, f64) {
    let mut x = [0.0; CUE_FEATURES];
    for cell in trace.cells {
        let base = cell.index * 8;
        for (value, v) in x[base..base + 8].iter_mut().zip(cell.new_v) {
            *value = f64::from(v) * f64::from(cell.gain);
        }
    }
    let p0 = f64::from(trace.probabilities[b'0' as usize]);
    let p1 = f64::from(trace.probabilities[b'1' as usize]);
    (x, if p0 + p1 > 0.0 { p1 / (p0 + p1) } else { 0.5 })
}

fn cue_examples(model: &Model, patterns: &[Vec<u8>], retain: bool) -> Vec<(CueVector, f64)> {
    patterns
        .iter()
        .flat_map(|pattern| (0..=1).map(move |cue| cue_vector(model, cue, pattern, retain)))
        .collect()
}

fn cue_score(logit: f64, cue: usize) -> (f64, f64) {
    let signed = if cue == 1 { logit } else { -logit };
    let bits = ((-signed).max(0.0) + (-signed.abs()).exp().ln_1p()) / std::f64::consts::LN_2;
    let accuracy = if signed > 0.0 {
        1.0
    } else if signed < 0.0 {
        0.0
    } else {
        0.5
    };
    (bits, accuracy)
}

fn cue_dot(w: &CueVector, x: &CueVector) -> f64 {
    w.iter().zip(x).map(|(a, b)| a * b).sum()
}

fn mean_cue_score(logits: impl Iterator<Item = f64>, n: usize) -> (f64, f64) {
    let (bits, correct) = logits
        .enumerate()
        .map(|(i, z)| cue_score(z, i % 2))
        .fold((0.0, 0.0), |(a, b), (c, d)| (a + c, b + d));
    (bits / n as f64, correct / n as f64)
}

fn select_cue_head(fit: &[CueVector], dev: &[CueVector]) -> (CueVector, usize, f64) {
    let mut w = [0.0; CUE_FEATURES];
    let mut best = (w, 0, 1.0);
    for step in 1..=128 {
        let mut g = [0.0; CUE_FEATURES];
        for (i, x) in fit.iter().enumerate() {
            let z = cue_dot(&w, x);
            let error = 1.0 / (1.0 + (-z).exp()) - (i % 2) as f64;
            for (grad, v) in g.iter_mut().zip(x) {
                *grad += error * v;
            }
        }
        for (weight, grad) in w.iter_mut().zip(g) {
            *weight -= 0.2 * (grad / fit.len() as f64 + 0.01 * *weight);
        }
        if [8, 32, 128].contains(&step) {
            let bpb = mean_cue_score(dev.iter().map(|x| cue_dot(&w, x)), dev.len()).0;
            if bpb < best.2 - 1e-9 {
                best = (w, step, bpb);
            }
        }
    }
    best
}

#[test]
fn paired_cue_probe_has_disjoint_patterns_and_no_reset_signal() {
    assert_eq!(cue_score(0.0, 0), (1.0, 0.5));
    assert_eq!(cue_score(0.0, 1), (1.0, 0.5));
    let [fit, dev, test] = cue_parts(3);
    assert_eq!([fit.len(), dev.len(), test.len()], [32, 16, 16]);
    let unique: std::collections::BTreeSet<_> = fit.iter().chain(&dev).chain(&test).collect();
    assert_eq!(unique.len(), 64);
    let checkpoint = model(73);
    let raw = cue_examples(&checkpoint, &dev, false);
    assert!(raw.chunks_exact(2).all(|pair| pair[0] == pair[1]));
    let x: Vec<_> = raw.into_iter().map(|e| e.0).collect();
    assert_eq!(select_cue_head(&x, &x).1, 0);
}

#[test]
#[ignore = "matched frozen delayed-cue readout; run explicitly in release mode"]
fn delayed_cue_learned_reservoir_probe() {
    for seed in [73, 101, 199] {
        let initial = model(seed);
        let mut trained = initial.clone();
        train_lag(&mut trained, 2, &cue_order(seed, TRIALS));
        train_with_filler(
            &mut trained,
            &cue_order(seed + 200_000, TRIALS),
            WITH_CUES,
            seed + 700_000,
        );
        for lag in [5, 17, 33] {
            let arms = [
                ("init", "retain", &initial, true),
                ("trained", "retain", &trained, true),
                ("init", "reset", &initial, false),
                ("trained", "reset", &trained, false),
            ];
            report_cue_probe(seed, lag, &arms, "CUE_PROBE");
        }
    }
}

fn report_cue_probe(seed: u64, lag: usize, arms: &[(&str, &str, &Model, bool)], tag: &str) {
    let labels: Vec<_> = arms
        .iter()
        .map(|&(name, state, _, retain)| (name, state, retain))
        .collect();
    report_cue_probe_impl(
        seed,
        lag,
        &labels,
        tag,
        |i, patterns| cue_examples(arms[i].2, patterns, arms[i].3),
        |i, patterns| arms[i].3.then(|| score(arms[i].2, patterns)),
    );
}

fn report_cue_probe_impl(
    seed: u64,
    lag: usize,
    arms: &[(&str, &str, bool)],
    tag: &str,
    examples: impl Fn(usize, &[Vec<u8>]) -> Vec<(CueVector, f64)>,
    native_check: impl Fn(usize, &[Vec<u8>]) -> Option<(f64, f64)>,
) {
    let [fit, dev, test_patterns] = cue_parts(lag - 2);
    let fit_rows: Vec<_> = (0..arms.len()).map(|i| examples(i, &fit)).collect();
    let means: Vec<CueVector> = fit_rows
        .iter()
        .map(|rows| {
            std::array::from_fn(|j| rows.iter().map(|x| x.0[j]).sum::<f64>() / rows.len() as f64)
        })
        .collect();
    let scale: CueVector = std::array::from_fn(|j| {
        let squares: f64 = fit_rows
            .iter()
            .zip(&means)
            .flat_map(|(rows, m)| rows.iter().map(move |x| (x.0[j] - m[j]).powi(2)))
            .sum();
        (squares / (arms.len() * fit_rows[0].len()) as f64)
            .sqrt()
            .max(1e-4)
    });
    for (i, ((&(weight, state, retain), fit), center)) in
        arms.iter().zip(&fit_rows).zip(means).enumerate()
    {
        let features = |rows: &[(CueVector, f64)]| -> Vec<CueVector> {
            rows.iter()
                .map(|(x, _)| std::array::from_fn(|j| (x[j] - center[j]) / scale[j]))
                .collect()
        };
        let fit = features(fit);
        let dev = features(&examples(i, &dev));
        let (w, step, dev_bits) = select_cue_head(&fit, &dev);
        let raw = examples(i, &test_patterns);
        let test = features(&raw);
        let (bits, acc) = mean_cue_score(test.iter().map(|x| cue_dot(&w, x)), test.len());
        let (native_bits, native_acc) = mean_cue_score(
            raw.iter().map(|(_, p)| {
                let p = p.clamp(1e-15, 1.0 - 1e-15);
                (p / (1.0 - p)).ln()
            }),
            raw.len(),
        );
        if let Some((bits_check, acc_check)) = native_check(i, &test_patterns) {
            assert!((native_bits - bits_check).abs() < 1e-9);
            assert_eq!(native_acc, acc_check);
        }
        if !retain {
            assert_eq!(step, 0);
            assert!(raw.chunks_exact(2).all(|pair| pair[0] == pair[1]));
        }
        println!("{tag},{seed},{lag},{weight},{state},{step},{dev_bits:.8},{bits:.8},{acc:.8},{native_bits:.8},{native_acc:.8}");
    }
}

#[derive(Clone, Copy)]
enum Freeze {
    Both,
    Router,
    Groups,
}

impl Freeze {
    fn router(self) -> bool {
        matches!(self, Self::Both | Self::Router)
    }

    fn groups(self) -> bool {
        matches!(self, Self::Both | Self::Groups)
    }
}

// Group::arrays() and arrays_mut() both put the output head at index 1.
const HEAD_ARRAY: usize = 1;

fn cue_update(model: &mut Model, window: &[Trace], frozen: Option<(&Model, Freeze)>) {
    super::update_with_temporal_credit::<true>(model, window, super::LR).unwrap();
    if let Some((initial, freeze)) = frozen {
        // Keep the same sequence loss and optimizer, but project each update
        // before tracing again. The forward trajectories need not match.
        if freeze.router() {
            model.router.copy_from_slice(&initial.router);
        }
        if freeze.groups() {
            for (group, base) in model.groups.iter_mut().zip(&initial.groups) {
                for (index, (array, frozen)) in group
                    .arrays_mut()
                    .into_iter()
                    .zip(base.arrays())
                    .enumerate()
                {
                    if index != HEAD_ARRAY {
                        array.copy_from_slice(frozen);
                    }
                }
            }
        }
    }
}

fn exact(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn assert_cue_mask(updated: &Model, initial: &Model, freeze: Option<Freeze>) {
    assert_eq!(updated.route_every, initial.route_every);
    assert_eq!(
        exact(&updated.router, &initial.router),
        freeze.is_some_and(Freeze::router)
    );
    let same_groups = updated.groups.iter().zip(&initial.groups).all(|(a, b)| {
        a.arrays()
            .into_iter()
            .zip(b.arrays())
            .enumerate()
            .all(|(i, (x, y))| i == HEAD_ARRAY || exact(x, y))
    });
    assert_eq!(same_groups, freeze.is_some_and(Freeze::groups));
    assert!(updated
        .groups
        .iter()
        .zip(&initial.groups)
        .any(|(a, b)| !exact(&a.head, &b.head)));
    assert!(!exact(&updated.bias, &initial.bias));
}

#[test]
fn cue_readout_updates_preserve_full_step_heads_and_bias() {
    let initial = model(73);
    let mut readout = initial.clone();
    let mut full = initial.clone();
    let window = super::traces(&initial, 0, 2);
    cue_update(&mut readout, &window, Some((&initial, Freeze::Both)));
    cue_update(&mut full, &window, None);
    assert_cue_mask(&readout, &initial, Some(Freeze::Both));
    assert_eq!(readout.bias, full.bias);
    for (a, b) in readout.groups.iter().zip(&full.groups) {
        assert_eq!(a.head, b.head);
    }
    assert!(full
        .groups
        .iter()
        .zip(&initial.groups)
        .any(|(a, b)| a.embed != b.embed));
}

#[test]
#[ignore = "matched readout-only delayed-cue ablation; run explicitly in release mode"]
fn delayed_cue_readout_only_probe() {
    for seed in [73, 101, 199] {
        let initial = model(seed);
        let mut readout = initial.clone();
        let mut full = initial.clone();
        let warm = cue_order(seed, TRIALS);
        train_lag(&mut full, 2, &warm);
        for cue in warm {
            let window = super::traces(&readout, cue, 2);
            cue_update(&mut readout, &window, Some((&initial, Freeze::Both)));
        }
        let continuation = cue_order(seed + 200_000, TRIALS);
        train_with_filler(&mut full, &continuation, WITH_CUES, seed + 700_000);
        train_mixed(
            &mut readout,
            &continuation,
            WITH_CUES,
            seed + 700_000,
            Some((&initial, Freeze::Both)),
        );
        assert_cue_mask(&readout, &initial, Some(Freeze::Both));
        for lag in [5, 17, 33] {
            let arms = [
                ("init", "retain", &initial, true),
                ("readout", "retain", &readout, true),
                ("full", "retain", &full, true),
                ("init", "reset", &initial, false),
                ("readout", "reset", &readout, false),
                ("full", "reset", &full, false),
            ];
            report_cue_probe(seed, lag, &arms, "READOUT_ABLATION");
        }
    }
}

#[test]
fn cue_partial_masks_keep_only_the_permitted_full_step_updates() {
    let initial = model(73);
    let window = super::traces(&initial, 0, 2);
    let mut full = initial.clone();
    cue_update(&mut full, &window, None);
    // Same initial traces: every permitted array must match the full step,
    // while the frozen array must match the seed values.
    for freeze in [Freeze::Router, Freeze::Groups] {
        let mut partial = initial.clone();
        cue_update(&mut partial, &window, Some((&initial, freeze)));
        assert_cue_mask(&partial, &initial, Some(freeze));
        assert_eq!(partial.bias, full.bias);
        assert_eq!(
            partial.router,
            if freeze.router() {
                &initial.router
            } else {
                &full.router
            }
            .as_slice()
        );
        for ((actual, trained), seeded) in
            partial.groups.iter().zip(&full.groups).zip(&initial.groups)
        {
            for (i, ((a, b), c)) in actual
                .arrays()
                .into_iter()
                .zip(trained.arrays())
                .zip(seeded.arrays())
                .enumerate()
            {
                assert_eq!(
                    a,
                    if i != HEAD_ARRAY && freeze.groups() {
                        c
                    } else {
                        b
                    }
                );
            }
        }
    }
}

#[test]
#[ignore = "matched cue routing and group-parameter factorial; run explicitly in release mode"]
fn delayed_cue_router_group_factorial() {
    for seed in [73, 101, 199] {
        let initial = model(seed);
        let warm = cue_order(seed, TRIALS);
        let continuation = cue_order(seed + 200_000, TRIALS);
        let checkpoints = [
            ("readout", Some(Freeze::Both)),
            ("router", Some(Freeze::Groups)),
            ("groups", Some(Freeze::Router)),
            ("full", None),
        ]
        .map(|(name, mask)| {
            (
                name,
                train_cue_arm(&initial, &warm, &continuation, seed, mask),
            )
        });
        for lag in [5, 17, 33] {
            let arms: Vec<_> = [true, false]
                .into_iter()
                .flat_map(|retain| {
                    checkpoints.iter().map(move |(name, model)| {
                        (
                            *name,
                            if retain { "retain" } else { "reset" },
                            model,
                            retain,
                        )
                    })
                })
                .collect();
            report_cue_probe(seed, lag, &arms, "ROUTER_GROUP");
        }
    }
}

fn train_cue_arm(
    initial: &Model,
    warm: &[u8],
    continuation: &[u8],
    seed: u64,
    mask: Option<Freeze>,
) -> Model {
    let mut arm = initial.clone();
    let freeze = mask.map(|m| (initial, m));
    for &cue in warm {
        let window = super::traces(&arm, cue, 2);
        cue_update(&mut arm, &window, freeze);
    }
    train_mixed(&mut arm, continuation, WITH_CUES, seed + 700_000, freeze);
    assert_cue_mask(&arm, initial, mask);
    arm
}

fn cue_router_graft(recipient: &Model, donor: &Model) -> Model {
    assert_eq!(recipient.config, donor.config);
    assert_eq!(recipient.route_every, donor.route_every);
    let mut graft = recipient.clone();
    graft.router.copy_from_slice(&donor.router);
    assert!(exact(&graft.router, &donor.router));
    assert!(exact(&graft.bias, &recipient.bias));
    assert_eq!(graft.config, recipient.config);
    assert_eq!(graft.route_every, recipient.route_every);
    assert_eq!(graft.trained_bytes, recipient.trained_bytes);
    for (g, r) in graft.groups.iter().zip(&recipient.groups) {
        assert!(g
            .arrays()
            .into_iter()
            .zip(r.arrays())
            .all(|(x, y)| exact(x, y)));
    }
    graft
}

#[test]
fn cue_router_graft_uses_only_the_donor_router() {
    let initial = model(73);
    let mut donor = initial.clone();
    let window = super::traces(&initial, 0, 2);
    cue_update(&mut donor, &window, None);
    assert_cue_mask(&donor, &initial, None);
    let graft = cue_router_graft(&initial, &donor);
    assert!(!exact(&graft.router, &initial.router));
    assert!(!exact(&graft.bias, &donor.bias));
    assert!(exact(&graft.bias, &initial.bias));
    assert!(graft
        .groups
        .iter()
        .zip(&donor.groups)
        .any(|(g, d)| !exact(&g.embed, &d.embed)));
}

#[test]
#[ignore = "matched evaluation-only cue router swap; run explicitly in release mode"]
fn delayed_cue_router_graft_report() {
    for seed in [73, 101, 199] {
        let initial = model(seed);
        let warm = cue_order(seed, TRIALS);
        let continuation = cue_order(seed + 200_000, TRIALS);
        let groups = train_cue_arm(&initial, &warm, &continuation, seed, Some(Freeze::Router));
        let full = train_cue_arm(&initial, &warm, &continuation, seed, None);
        let groups_trained_router = cue_router_graft(&groups, &full);
        let full_seeded_router = cue_router_graft(&full, &groups);
        let checkpoints = [
            ("groups-seeded", &groups),
            ("groups-trained", &groups_trained_router),
            ("full-seeded", &full_seeded_router),
            ("full-trained", &full),
        ];
        for lag in [5, 17, 33] {
            let arms: Vec<_> = [true, false]
                .into_iter()
                .flat_map(|retain| {
                    checkpoints.iter().map(move |&(name, model)| {
                        (name, if retain { "retain" } else { "reset" }, model, retain)
                    })
                })
                .collect();
            report_cue_probe(seed, lag, &arms, "ROUTER_GRAFT");
        }
    }
}

fn start_group(model: &Model) -> (usize, u32) {
    let trace = model.trace(&mut model.session(), START, b'A');
    assert_eq!(trace.cells.len(), 1);
    (trace.cells[0].index, trace.cells[0].gain.to_bits())
}

fn split_start_router(recipient: &Model, donor: &Model) -> [Model; 6] {
    assert_eq!(recipient.config, donor.config);
    assert_eq!(recipient.routing_interval(), donor.routing_interval());
    assert_eq!((recipient.config.groups, recipient.config.active), (2, 1));
    let split = usize::from(START) * 2;
    let r = &recipient.router[split..split + 2];
    let d = &donor.router[split..split + 2];
    let (r_group, r_gain) = start_group(recipient);
    let (d_group, d_gain) = start_group(donor);

    let mut start_only = recipient.clone();
    start_only.router[split..split + 2].copy_from_slice(d);
    let mut bytes_only = recipient.clone();
    bytes_only.router[..split].copy_from_slice(&donor.router[..split]);
    let all = cue_router_graft(recipient, donor);

    // Lower only the loser if necessary, keeping the desired winner's
    // logit unchanged. Hence the active START gain is known, not fitted.
    let enforce = |router: &mut [f32], winner: usize| {
        let loser = 1 - winner;
        if router[split + loser] >= router[split + winner] {
            router[split + loser] = router[split + winner] - 1.0;
        }
    };
    let mut choice_only = recipient.clone();
    enforce(&mut choice_only.router, d_group);

    let mut gain_only = recipient.clone();
    gain_only.router[split + r_group] = d[r_group];
    enforce(&mut gain_only.router, r_group);

    assert_eq!(start_group(&start_only), (d_group, d_gain));
    assert_eq!(start_group(&all), (d_group, d_gain));
    assert_eq!(start_group(&bytes_only), (r_group, r_gain));
    assert_eq!(start_group(&choice_only).0, d_group);
    assert!(exact(
        &choice_only.router[split + d_group..split + d_group + 1],
        &r[d_group..d_group + 1]
    ));
    assert_eq!(start_group(&gain_only).0, r_group);
    assert!(exact(
        &gain_only.router[split + r_group..split + r_group + 1],
        &d[r_group..r_group + 1]
    ));
    for arm in [&start_only, &choice_only, &gain_only] {
        assert!(exact(&arm.router[..split], &recipient.router[..split]));
    }
    assert!(exact(&bytes_only.router[..split], &donor.router[..split]));
    assert!(exact(&bytes_only.router[split..], r));
    [
        recipient.clone(),
        start_only,
        bytes_only,
        all,
        choice_only,
        gain_only,
    ]
}

fn audit_cue_route(model: &Model, suffix: &[u8]) {
    let (group, gain) = start_group(model);
    let mut session = model.session();
    let mut input = START;
    for target in std::iter::once(b'A')
        .chain(suffix.iter().copied())
        .chain([b'?', b'0'])
    {
        let trace = model.trace(&mut session, input, target);
        assert_eq!(trace.cells.len(), 1);
        assert_eq!(trace.cells[0].index, group);
        if input == START {
            assert_eq!(trace.cells[0].gain.to_bits(), gain);
        }
        session.observe(&trace.probabilities, target);
        input = u16::from(target);
    }
}

#[test]
fn split_router_can_change_group_without_copying_its_start_logit() {
    let recipient = model(73);
    let winner = start_group(&recipient).0;
    let mut donor = recipient.clone();
    let i = usize::from(START) * 2;
    donor.router[i + (1 - winner)] = 2.0;
    donor.router[i + winner] = -2.0;
    donor.router[b'A' as usize * 2] = 0.5;
    let [_, start, bytes, all, choice, gain] = split_start_router(&recipient, &donor);
    assert_eq!(start_group(&choice).0, 1 - winner);
    assert_ne!(start_group(&choice).1, start_group(&start).1);
    assert_eq!(start_group(&gain).0, winner);
    assert_ne!(start_group(&gain).1, start_group(&recipient).1);
    assert!(exact(&all.router, &donor.router));
    assert!(exact(&bytes.router[..i], &donor.router[..i]));
    for arm in [start, bytes, all, choice, gain] {
        audit_cue_route(&arm, b",A.B");
    }
}

#[test]
#[ignore = "matched START vs later router gain ablation; run explicitly in release mode"]
fn delayed_cue_router_start_split() {
    for seed in [73, 101, 199] {
        let initial = model(seed);
        let warm = cue_order(seed, TRIALS);
        let continuation = cue_order(seed + 200_000, TRIALS);
        let groups = train_cue_arm(&initial, &warm, &continuation, seed, Some(Freeze::Router));
        let full = train_cue_arm(&initial, &warm, &continuation, seed, None);
        let into_groups = split_start_router(&groups, &full);
        let into_full = split_start_router(&full, &groups);
        let checkpoints = [
            (
                "groups-base",
                "groups-start",
                "groups-bytes",
                "groups-all",
                "groups-choice",
                "groups-gain",
                &into_groups,
            ),
            (
                "full-base",
                "full-start",
                "full-bytes",
                "full-all",
                "full-choice",
                "full-gain",
                &into_full,
            ),
        ]
        .into_iter()
        .flat_map(|(a, b, c, d, e, f, models)| [a, b, c, d, e, f].into_iter().zip(models))
        .collect::<Vec<_>>();
        for (name, model) in &checkpoints {
            let (group, gain) = start_group(model);
            audit_cue_route(model, &filler(&mut (seed + 12_000), 31, WITH_CUES));
            println!(
                "START_ROUTE,{seed},{name},{group},{:.8}",
                f32::from_bits(gain)
            );
        }
        for lag in [5, 17, 33] {
            assert!(lag < 64);
            let arms: Vec<_> = [true, false]
                .into_iter()
                .flat_map(|retain| {
                    checkpoints.iter().map(move |&(name, model)| {
                        (name, if retain { "retain" } else { "reset" }, model, retain)
                    })
                })
                .collect();
            report_cue_probe(seed, lag, &arms, "START_SPLIT");
        }
    }
}

fn routed_cue_score(model: &Model, cue: u8, filler: &[u8]) -> (usize, bool, f64, f64) {
    let mut session = model.session();
    let mut input = START;
    let mut first = None;
    let mut previous = None;
    let mut switches = 0;
    for target in std::iter::once(b'A' + cue)
        .chain(filler.iter().copied())
        .chain([b'?', b'0' + cue])
    {
        let trace = model.trace(&mut session, input, target);
        assert_eq!(trace.cells.len(), 1);
        let group = trace.cells[0].index;
        if first.is_none() {
            first = Some(group);
        }
        if previous.is_some_and(|old| old != group) {
            switches += 1;
        }
        previous = Some(group);
        if input == u16::from(b'?') {
            let actual = f64::from(trace.probabilities[usize::from(target)]);
            let other = f64::from(trace.probabilities[usize::from(b'1' - cue)]);
            let sum = actual + other;
            let p = if sum > 0.0 { actual / sum } else { 0.5 };
            let accuracy = match actual.total_cmp(&other) {
                std::cmp::Ordering::Greater => 1.0,
                std::cmp::Ordering::Equal => 0.5,
                std::cmp::Ordering::Less => 0.0,
            };
            return (switches, first != previous, -p.max(1e-30).log2(), accuracy);
        }
        session.observe(&trace.probabilities, target);
        input = target.into();
    }
    unreachable!("the matched filler alphabet has no query byte");
}

fn report_switch_strata(seed: u64, lag: usize, arm: &str, model: &Model, patterns: &[Vec<u8>]) {
    let mut strata = [(0, 0, 0.0, 0.0); 3];
    for pattern in patterns {
        for cue in 0..=1 {
            let (switches, displaced, bits, accuracy) = routed_cue_score(model, cue, pattern);
            let bucket = if switches == 0 {
                0
            } else if displaced {
                2
            } else {
                1
            };
            let (n, flips, loss, correct) = &mut strata[bucket];
            *n += 1;
            *flips += switches;
            *loss += bits;
            *correct += accuracy;
        }
    }
    let (native_bits, native_acc) = score(model, patterns);
    let n = (patterns.len() * 2) as f64;
    assert!((strata.iter().map(|s| s.2).sum::<f64>() / n - native_bits).abs() < 1e-9);
    assert_eq!(strata.iter().map(|s| s.3).sum::<f64>() / n, native_acc);
    if model.routing_interval() > lag {
        assert_eq!(strata[1].0 + strata[2].0, 0);
    }
    for (name, (count, switches, bits, correct)) in
        ["fixed", "return", "other"].into_iter().zip(strata)
    {
        // Emit totals rather than dividing empty strata.
        println!("CUE_SWITCH,{seed},{lag},{arm},{name},{count},{switches},{bits:.8},{correct:.1}");
    }
}

#[test]
fn cue_switch_audit_records_reply_in_a_different_group() {
    let mut checkpoint = model(73);
    checkpoint.router[START as usize * 2..][..2].copy_from_slice(&[2.0, -2.0]);
    checkpoint.router[b'.' as usize * 2..][..2].copy_from_slice(&[-2.0, 2.0]);
    let fixed = routed_cue_score(&checkpoint, 0, b"...");
    assert_eq!((fixed.0, fixed.1), (0, false));
    checkpoint.set_routing_interval(4).unwrap();
    let reselect = routed_cue_score(&checkpoint, 0, b"...");
    assert_eq!((reselect.0, reselect.1), (1, true));
    report_switch_strata(73, 5, "unit", &checkpoint, &[b"...".to_vec()]);
}

#[test]
#[ignore = "matched cue rerouting curriculum and frozen cross-eval; run explicitly in release mode"]
fn delayed_cue_routing_interval_report() {
    for seed in [73, 101, 199] {
        let initial = model(seed);
        let mut fast_initial = initial.clone();
        fast_initial.set_routing_interval(4).unwrap();
        let warm = cue_order(seed, TRIALS);
        let continuation = cue_order(seed + 200_000, TRIALS);
        let slow = train_cue_arm(&initial, &warm, &continuation, seed, None);
        let fast = train_cue_arm(&fast_initial, &warm, &continuation, seed, None);
        let mut slow_to_fast = slow.clone();
        slow_to_fast.set_routing_interval(4).unwrap();
        let mut fast_to_slow = fast.clone();
        fast_to_slow.set_routing_interval(64).unwrap();
        let checkpoints = [
            ("T64-E64", &slow),
            ("T64-E4", &slow_to_fast),
            ("T4-E64", &fast_to_slow),
            ("T4-E4", &fast),
        ];
        for lag in [5, 17, 33] {
            let test = &cue_parts(lag - 2)[2];
            for (name, model) in checkpoints {
                report_switch_strata(seed, lag, name, model, test);
            }
            let arms: Vec<_> = [true, false]
                .into_iter()
                .flat_map(|retain| {
                    checkpoints.iter().map(move |&(name, model)| {
                        (name, if retain { "retain" } else { "reset" }, model, retain)
                    })
                })
                .collect();
            report_cue_probe(seed, lag, &arms, "CUE_INTERVAL");
        }
    }
}

#[path = "distractors/forced.rs"]
mod forced;
