use super::*;

const WIDTH: usize = 8;
type Features = [f64; WIDTH];
type Example = (Features, f64);
const ZERO: Features = [0.0; WIDTH];

fn native_example(trace: &Trace) -> Example {
    assert_eq!(trace.cells.len(), 1);
    let cell = &trace.cells[0];
    assert_eq!(cell.new_v.len(), WIDTH);
    let factor = f64::from(cell.gain * (WIDTH as f32).sqrt().recip());
    let x = std::array::from_fn(|j| factor * f64::from(cell.new_v[j]));
    let ratio = (f64::from(trace.probabilities[b'1' as usize])
        / f64::from(trace.probabilities[b'0' as usize]))
    .ln();
    (x, ratio)
}

fn dot(a: Features, b: Features) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn score_delta(rows: &[Example], delta: Features, flips: &[bool]) -> (f64, f64) {
    assert_eq!(rows.len(), 2 * flips.len());
    mean_cue_score(
        rows.iter().enumerate().map(|(i, &(x, old))| {
            let z = old + dot(delta, x);
            if flips[i / 2] {
                -z
            } else {
                z
            }
        }),
        rows.len(),
    )
}

// Damped Newton iterations for the exact two-row conditional log odds.
// A ridge on the weight change bounds the fit even on separable data.
fn fit_delta(rows: &[Example], flips: &[bool], ridge: f64) -> Features {
    let mut delta = ZERO;
    let objective =
        |d| score_delta(rows, d, flips).0 * std::f64::consts::LN_2 + 0.5 * ridge * dot(d, d);
    for _ in 0..32 {
        let mut system = [[0.0; WIDTH + 1]; WIDTH];
        for j in 0..WIDTH {
            system[j][j] = ridge;
            system[j][WIDTH] = ridge * delta[j];
        }
        let n = rows.len() as f64;
        for (i, &(x, old)) in rows.iter().enumerate() {
            let p = 1.0 / (1.0 + (-(old + dot(delta, x))).exp());
            let y = ((i % 2) ^ usize::from(flips[i / 2])) as f64;
            for j in 0..WIDTH {
                for k in 0..WIDTH {
                    system[j][k] += p * (1.0 - p) * x[j] * x[k] / n;
                }
                system[j][WIDTH] += (p - y) * x[j] / n;
            }
        }
        // Positive ridge makes the symmetric Hessian positive definite.
        for i in 0..WIDTH {
            let pivot = system[i][i];
            assert!(pivot > 0.0 && pivot.is_finite());
            for j in i..=WIDTH {
                system[i][j] /= pivot;
            }
            for k in 0..WIDTH {
                if k != i {
                    let factor = system[k][i];
                    for j in i..=WIDTH {
                        system[k][j] -= factor * system[i][j];
                    }
                }
            }
        }
        let before = objective(delta);
        let mut improved = false;
        for step in 0..12 {
            let scale = 0.5_f64.powi(step);
            let proposal = std::array::from_fn(|j| delta[j] - scale * system[j][WIDTH]);
            if objective(proposal) < before - 1e-12 {
                delta = proposal;
                improved = true;
                break;
            }
        }
        if !improved {
            break;
        }
    }
    delta
}

fn flip_pairs(patterns: &[Vec<u8>], seed: u64) -> Vec<bool> {
    // The fitted control sees the same states but random cue assignment by pair.
    // Keep one example per class and do not shuffle the held-out labels.
    let mut rng = crate::model::Rng::new(seed);
    let mut flips: Vec<_> = (0..patterns.len()).map(|i| i % 2 == 0).collect();
    for i in (1..flips.len()).rev() {
        flips.swap(i, (rng.next() % (i + 1) as u64) as usize);
    }
    flips
}

fn select_delta(
    fit: &[Example],
    dev: &[Example],
    flips: &[bool],
    dev_flips: &[bool],
) -> (Features, f64) {
    let mut best = (ZERO, 0.0);
    let mut best_bits = score_delta(dev, ZERO, dev_flips).0;
    for ridge in [1e-2, 1e-4, 1e-6, 1e-8] {
        let delta = fit_delta(fit, flips, ridge);
        let bits = score_delta(dev, delta, dev_flips).0;
        if bits < best_bits - 1e-9 {
            best = (delta, ridge);
            best_bits = bits;
        }
    }
    best
}

fn fit_reply_offset(rows: &[Example]) -> f64 {
    // Paired classes are balanced. Choose the scalar shift that makes
    // the mean fit probability 1/2 without changing feature weights.
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &(_, old) in rows {
        lo = lo.min(-old);
        hi = hi.max(-old);
    }
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let sum: f64 = rows
            .iter()
            .map(|&(_, old)| 1.0 / (1.0 + (-(old + mid)).exp()))
            .sum();
        if sum > rows.len() as f64 * 0.5 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

fn install_delta(model: &Model, group: usize, delta: Features) -> Model {
    let mut changed = model.clone();
    for (j, &d) in delta.iter().enumerate() {
        changed.groups[group].head[b'0' as usize * WIDTH + j] -= (0.5 * d) as f32;
        changed.groups[group].head[b'1' as usize * WIDTH + j] += (0.5 * d) as f32;
    }
    changed
}

fn readout_examples(model: &Model, first: usize, patterns: &[Vec<u8>]) -> Vec<Example> {
    patterns
        .iter()
        .flat_map(|suffix| {
            [0, 1].map(|cue| {
                let (mut session, input, group) =
                    forced_cue_prefix(model, first, cue, suffix, Path::StayOther, true, false);
                native_example(&model.trace_on_group(&mut session, input, b'0', group))
            })
        })
        .collect()
}

#[test]
fn installed_receiving_head_matches_the_frozen_log_odds_update() {
    let checkpoint = model(73);
    let (first, _) = start_group(&checkpoint);
    let group = 1 - first;
    let delta = [0.75; WIDTH];
    let changed = install_delta(&checkpoint, group, delta);
    assert_eq!(checkpoint.bias, changed.bias);
    assert_eq!(checkpoint.router, changed.router);
    assert_eq!(
        checkpoint.groups[first].arrays(),
        changed.groups[first].arrays()
    );
    for (i, (a, b)) in checkpoint.groups[group]
        .arrays()
        .into_iter()
        .zip(changed.groups[group].arrays())
        .enumerate()
    {
        if i == 1 {
            for (j, (x, y)) in a.chunks_exact(WIDTH).zip(b.chunks_exact(WIDTH)).enumerate() {
                assert_eq!(x == y, j != b'0' as usize && j != b'1' as usize);
            }
        } else {
            assert_eq!(a, b);
        }
    }
    let (session, input, actual) =
        forced_cue_prefix(&checkpoint, first, 0, b",A.", Path::StayOther, true, false);
    assert_eq!(actual, group);
    let (x, old) =
        native_example(&checkpoint.trace_on_group(&mut session.clone(), input, b'0', group));
    let (unchanged, new) =
        native_example(&changed.trace_on_group(&mut session.clone(), input, b'0', group));
    assert_eq!(x, unchanged);
    assert!((new - (old + dot(delta, x))).abs() < 1e-5);
}

#[test]
#[ignore = "matched reply-only native head calibration; run explicitly in release mode"]
fn delayed_cue_receiving_head_report() {
    for seed in [73, 101, 199] {
        let initial = model(seed);
        let warm = cue_order(seed, TRIALS);
        let continuation = cue_order(seed + 200_000, TRIALS);
        let trained = train_cue_arm(&initial, &warm, &continuation, seed, None);
        let (first, _) = start_group(&trained);
        for lag in [5, 17, 33] {
            let [fit, dev, test] = cue_parts(lag - 2);
            let fit_rows = readout_examples(&trained, first, &fit);
            let dev_rows = readout_examples(&trained, first, &dev);
            let (readout, ridge) = select_delta(
                &fit_rows,
                &dev_rows,
                &vec![false; fit.len()],
                &vec![false; dev.len()],
            );
            let (shuffled, sham_ridge) = select_delta(
                &fit_rows,
                &dev_rows,
                &flip_pairs(&fit, 94_381),
                &flip_pairs(&dev, 194_381),
            );
            for (name, delta, ridge, offset) in [
                ("native", ZERO, 0.0, 0.0),
                ("offset", ZERO, 0.0, fit_reply_offset(&fit_rows)),
                ("fit", readout, ridge, 0.0),
                ("shuffled", shuffled, sham_ridge, 0.0),
            ] {
                let mut fitted = install_delta(&trained, 1 - first, delta);
                fitted.bias[b'0' as usize] -= (0.5 * offset) as f32;
                fitted.bias[b'1' as usize] += (0.5 * offset) as f32;
                for retain in [true, false] {
                    let actual = test.iter().flat_map(|suffix| {
                        [0, 1].map(|cue| {
                            let (session, input, group) = forced_cue_prefix(
                                &trained,
                                first,
                                cue,
                                suffix,
                                Path::StayOther,
                                retain,
                                false,
                            );
                            let (features, before) = native_example(&trained.trace_on_group(
                                &mut session.clone(),
                                input,
                                b'0',
                                group,
                            ));
                            let (after_features, after) = native_example(&fitted.trace_on_group(
                                &mut session.clone(),
                                input,
                                b'0',
                                group,
                            ));
                            assert_eq!(features, after_features);
                            assert!(
                                (after - (before + dot(delta, features) + offset)).abs() < 1e-4
                            );
                            after
                        })
                    });
                    let (bits, acc) = mean_cue_score(actual, 2 * test.len());
                    if !retain {
                        assert_eq!(acc, 0.5);
                    }
                    println!(
                        "CUE_NATIVE,{seed},{lag},{name},{retain},{ridge:.8},{bits:.8},{acc:.8}"
                    );
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum CalibrationCase {
    Cue,
    Reset,
    NeutralLeading(u8),
}

impl CalibrationCase {
    fn prefix(self, model: &Model, first: usize, cue: u8, suffix: &[u8]) -> (Session, u16, usize) {
        // The neutral leading byte is identical across the two labels.
        // The held-out filler still comes from the same symbol alphabet.
        let leading = match self {
            Self::NeutralLeading(byte) => byte - b'A',
            _ => cue,
        };
        forced_cue_prefix(
            model,
            first,
            leading,
            suffix,
            Path::StayOther,
            !matches!(self, Self::Reset),
            false,
        )
    }
}

// One actual reset state, represented with both labels. Repetition sets
// its weight to half the objective; it does not create independent data.
fn with_balanced_reset(retained: &[Example], reset: Example) -> Vec<Example> {
    assert_eq!(retained.len() % 2, 0);
    let mut mixed = retained.to_vec();
    mixed.resize(2 * retained.len(), reset);
    mixed
}

fn with_varied_negatives(
    retained: &[Example],
    reset: Example,
    model: &Model,
    first: usize,
    patterns: &[Vec<u8>],
) -> Vec<Example> {
    assert_eq!(retained.len(), 2 * patterns.len());
    assert_eq!(patterns.len() % 2, 0);
    let mut mixed = retained.to_vec();
    mixed.resize(retained.len() + patterns.len(), reset);
    for suffix in patterns.iter().take(patterns.len() / 2) {
        let (mut session, input, group) =
            CalibrationCase::NeutralLeading(b'C').prefix(model, first, 0, suffix);
        let neutral = native_example(&model.trace_on_group(&mut session, input, b'0', group));
        mixed.extend([neutral, neutral]);
    }
    assert_eq!(mixed.len(), 2 * retained.len());
    mixed
}

#[test]
fn reset_pairs_and_neutral_history_contain_no_label_signal() {
    let checkpoint = model(73);
    let (first, _) = start_group(&checkpoint);
    let values = |case: CalibrationCase, suffix| {
        [0, 1].map(|cue| {
            let (mut s, input, group) = case.prefix(&checkpoint, first, cue, suffix);
            native_example(&checkpoint.trace_on_group(&mut s, input, b'0', group))
        })
    };
    let reset = values(CalibrationCase::Reset, b",A.");
    assert_eq!(reset[0], reset[1]);
    let neutral = values(CalibrationCase::NeutralLeading(b'C'), b",A.");
    assert_eq!(neutral[0], neutral[1]);
    assert_ne!(reset[0], neutral[0]);
    let retained = values(CalibrationCase::Cue, b",A.");
    let mixed = with_balanced_reset(&retained, reset[0]);
    assert_eq!(&mixed[..2], &retained);
    assert_eq!(&mixed[2..], &reset);
    let fit_patterns = [b",A.".to_vec(), b".,B".to_vec()];
    let fit = readout_examples(&checkpoint, first, &fit_patterns);
    let mixed = with_varied_negatives(&fit, reset[0], &checkpoint, first, &fit_patterns);
    assert_eq!(&mixed[..4], &fit);
    assert_eq!(&mixed[4..6], &reset);
    assert_eq!(&mixed[6..], &neutral);
    let unseen = values(CalibrationCase::NeutralLeading(b'D'), b",A.");
    assert_eq!(unseen[0], unseen[1]);
    assert_ne!(neutral[0], unseen[0]);
}

#[test]
#[ignore = "matched reset-aware readout fit; run explicitly in release mode"]
fn delayed_cue_receiving_reset_calibration() {
    report_reset_calibration(false);
}

#[test]
#[ignore = "matched reset vs varied neutral prefixes; run explicitly in release mode"]
fn delayed_cue_receiving_varied_calibration() {
    report_reset_calibration(true);
}

fn report_reset_calibration(varied: bool) {
    for seed in [73, 101, 199] {
        let initial = model(seed);
        let warm = cue_order(seed, TRIALS);
        let continuation = cue_order(seed + 200_000, TRIALS);
        let trained = train_cue_arm(&initial, &warm, &continuation, seed, None);
        let (first, _) = start_group(&trained);
        let (mut empty, input, group) = CalibrationCase::Reset.prefix(&trained, first, 0, b"...");
        let reset = native_example(&trained.trace_on_group(&mut empty, input, b'0', group));
        for lag in [5, 17, 33] {
            let [fit, dev, test] = cue_parts(lag - 2);
            let fit_rows = readout_examples(&trained, first, &fit);
            let dev_rows = readout_examples(&trained, first, &dev);
            let balanced = select_delta(
                &with_balanced_reset(&fit_rows, reset),
                &with_balanced_reset(&dev_rows, reset),
                &vec![false; 2 * fit.len()],
                &vec![false; 2 * dev.len()],
            );
            let c = CalibrationCase::NeutralLeading(b'C');
            let mut strata = vec![
                ("cue", CalibrationCase::Cue),
                ("reset", CalibrationCase::Reset),
            ];
            let (tag, arms) = if varied {
                strata.extend([
                    ("neutral-c", c),
                    ("neutral-d", CalibrationCase::NeutralLeading(b'D')),
                ]);
                let diversified = select_delta(
                    &with_varied_negatives(&fit_rows, reset, &trained, first, &fit),
                    &with_varied_negatives(&dev_rows, reset, &trained, first, &dev),
                    &vec![false; 2 * fit.len()],
                    &vec![false; 2 * dev.len()],
                );
                (
                    "CUE_VARIED",
                    vec![("reset-only", balanced), ("varied", diversified)],
                )
            } else {
                strata.push(("no-leading-cue", c));
                let plain = select_delta(
                    &fit_rows,
                    &dev_rows,
                    &vec![false; fit.len()],
                    &vec![false; dev.len()],
                );
                (
                    "CUE_CAL",
                    vec![
                        ("unmodified", (ZERO, 0.0)),
                        ("retained", plain),
                        ("mixed", balanced),
                    ],
                )
            };
            for (arm, (delta, ridge)) in arms {
                let fitted = install_delta(&trained, group, delta);
                for &(name, case) in &strata {
                    let logits = test.iter().flat_map(|suffix| {
                        [0, 1].map(|cue| {
                            let (mut session, input, reply) =
                                case.prefix(&trained, first, cue, suffix);
                            assert_eq!(group, reply);
                            native_example(&fitted.trace_on_group(&mut session, input, b'0', reply))
                                .1
                        })
                    });
                    let (bits, acc) = mean_cue_score(logits, test.len() * 2);
                    if !matches!(case, CalibrationCase::Cue) {
                        assert_eq!(acc, 0.5);
                    }
                    println!("{tag},{seed},{lag},{arm},{name},{ridge:.8},{bits:.8},{acc:.8}");
                }
            }
        }
    }
}

#[test]
#[ignore = "deployment timing of the frozen varied readout; run explicitly in release mode"]
fn delayed_cue_receiving_streaming_calibration() {
    for seed in [73, 101, 199] {
        let initial = model(seed);
        let warm = cue_order(seed, TRIALS);
        let continuation = cue_order(seed + 200_000, TRIALS);
        let trained = train_cue_arm(&initial, &warm, &continuation, seed, None);
        let (first, _) = start_group(&trained);
        let (mut empty, input, group) = CalibrationCase::Reset.prefix(&trained, first, 0, b"...");
        let reset = native_example(&trained.trace_on_group(&mut empty, input, b'0', group));

        for lag in [5, 17, 33] {
            let [fit, dev, test] = cue_parts(lag - 2);
            // Fit and select once against unmodified prefix states, exactly
            // as in the varied calibration experiment. Never refit an arm.
            let (delta, ridge) = select_delta(
                &with_varied_negatives(
                    &readout_examples(&trained, first, &fit),
                    reset,
                    &trained,
                    first,
                    &fit,
                ),
                &with_varied_negatives(
                    &readout_examples(&trained, first, &dev),
                    reset,
                    &trained,
                    first,
                    &dev,
                ),
                &vec![false; 2 * fit.len()],
                &vec![false; 2 * dev.len()],
            );
            let fitted = install_delta(&trained, group, delta);
            for (stratum, case) in [
                ("cue", CalibrationCase::Cue),
                ("reset", CalibrationCase::Reset),
                ("neutral-c", CalibrationCase::NeutralLeading(b'C')),
                ("neutral-d", CalibrationCase::NeutralLeading(b'D')),
            ] {
                let n = test.len() * 2;
                for (arm, prefix_model, reply_model) in [
                    ("native", &trained, &trained),
                    ("reply-only", &trained, &fitted),
                    ("streaming", &fitted, &fitted),
                ] {
                    let mut surprise_drift = 0.0;
                    let mut feature_drift = 0.0_f64;
                    let mut full_bits = 0.0;
                    let mut logits = Vec::with_capacity(n);
                    for suffix in &test {
                        for cue in 0..=1 {
                            let (mut reference, reference_input, reference_group) =
                                case.prefix(&trained, first, cue, suffix);
                            let (mut active, input, reply) =
                                case.prefix(prefix_model, first, cue, suffix);
                            assert_eq!(
                                (input, reply, active.ticks),
                                (reference_input, reference_group, reference.ticks)
                            );
                            assert_eq!(reply, group);
                            assert_eq!(active.selected, reference.selected);
                            let step_drift =
                                f64::from((active.surprise - reference.surprise).abs());
                            let reference_trace =
                                trained.trace_on_group(&mut reference, input, b'0' + cue, group);
                            let trace =
                                reply_model.trace_on_group(&mut active, input, b'0' + cue, group);
                            let (x, z) = native_example(&trace);
                            let (x0, _) = native_example(&reference_trace);
                            let max_delta = x
                                .iter()
                                .zip(x0)
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0, f64::max);
                            if arm != "streaming" || matches!(case, CalibrationCase::Reset) {
                                assert_eq!((step_drift, max_delta), (0.0, 0.0));
                            }
                            surprise_drift += step_drift;
                            feature_drift = feature_drift.max(max_delta);
                            full_bits -=
                                f64::from(trace.probabilities[(b'0' + cue) as usize]).log2();
                            logits.push(z);
                        }
                    }
                    let (bits, acc) = mean_cue_score(logits.into_iter(), n);
                    if !matches!(case, CalibrationCase::Cue) {
                        assert_eq!(acc, 0.5);
                    }
                    println!(
                        "CUE_STREAM,{seed},{lag},{arm},{stratum},{ridge:.8},{bits:.8},{acc:.8},{:.8},{:.8},{feature_drift:.10}",
                        full_bits / n as f64,
                        surprise_drift / n as f64,
                    );
                }
            }
        }
    }
}
