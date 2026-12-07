use super::*;

type Reply = (CueVector, f64);

type Arms<const N: usize> = [(&'static str, bool, bool); N];

const FACTORIAL: Arms<4> = [
    ("intact", false, false),
    ("opposite-donor", true, false),
    ("surprise-only", false, true),
    ("both", true, true),
];

fn paired_relay_replies<const N: usize>(
    model: &Model,
    first: usize,
    suffix: &[u8],
    arms: Arms<N>,
) -> [[Reply; 2]; N] {
    let lag = suffix.len() + 2;
    let middle = lag / 2;
    assert!(middle >= 2);
    let timeline = |cue| {
        std::iter::once(b'A' + cue)
            .chain(suffix.iter().copied())
            .chain([b'?'])
    };
    // Prepare the two donor buffers before selecting a recipient. The cue
    // differs, but all filler bytes and the forced route match.
    let prefixes = [0, 1].map(|cue| {
        let mut session = model.session();
        let mut input = START;
        for seen in timeline(cue).take(middle) {
            let trace = model.trace_on_group(&mut session, input, seen, first);
            assert_eq!(trace.cells[0].index, first);
            session.observe(&trace.probabilities, seen);
            input = seen.into();
        }
        (session, input)
    });
    assert_eq!(prefixes[0].1, prefixes[1].1);
    let other = 1 - first;
    // Outer dimension is donor combination; inner is recipient cue.
    arms.map(|(_, opposite_bus, opposite_surprise)| {
        [0, 1].map(|cue| {
            let (mut recipient, mut input) = prefixes[cue].clone();
            let donor = &prefixes[cue ^ usize::from(opposite_bus)].0.bus;
            recipient.bus.copy_from_slice(donor);
            recipient.surprise = prefixes[cue ^ usize::from(opposite_surprise)].0.surprise;
            for (offset, seen) in timeline(cue as u8).skip(middle).enumerate() {
                let trace = model.trace_on_group(&mut recipient, input, seen, other);
                assert_eq!(trace.cells[0].index, other);
                if offset == 0 {
                    assert_eq!(&trace.old_bus, donor);
                }
                recipient.observe(&trace.probabilities, seen);
                input = seen.into();
            }
            cue_trace_vector(model.trace_on_group(&mut recipient, input, b'0', other))
        })
    })
}

#[test]
fn paired_relay_intact_matches_forced_switch() {
    let checkpoint = model(73);
    let (first, _) = start_group(&checkpoint);
    let suffix = b"A,.";
    let [intact, swapped, surprise_only, both] =
        paired_relay_replies(&checkpoint, first, suffix, FACTORIAL);
    for cue in [0, 1] {
        assert_eq!(
            intact[cue],
            forced_cue_vector(
                &checkpoint,
                first,
                cue as u8,
                suffix,
                Path::StayOther,
                true,
                false,
            )
        );
        assert_ne!(swapped[cue].0, intact[cue].0);
        assert_ne!(surprise_only[cue].0, intact[cue].0);
        assert_ne!(both[cue].0, swapped[cue].0);
    }
}

#[test]
#[ignore = "frozen paired relay donor test; run explicitly in release mode"]
fn delayed_cue_relay_donor_report() {
    report_relay_donors([FACTORIAL[0], FACTORIAL[1]], "CUE_DONOR");
}

#[test]
#[ignore = "paired bus and surprise donors; run explicitly in release mode"]
fn delayed_cue_relay_surprise_factorial() {
    report_relay_donors(FACTORIAL, "CUE_FACTORIAL");
}

fn report_relay_donors<const N: usize>(arms: Arms<N>, tag: &str) {
    for seed in [73, 101, 199] {
        let initial = model(seed);
        let warm = cue_order(seed, TRIALS);
        let continuation = cue_order(seed + 200_000, TRIALS);
        let trained = train_cue_arm(&initial, &warm, &continuation, seed, None);
        let (first, _) = start_group(&trained);
        for lag in [5, 17, 33] {
            let [fit, dev, test] = cue_parts(lag - 2);
            let intact_examples = |patterns: &[Vec<u8>]| -> Vec<CueVector> {
                patterns
                    .iter()
                    .flat_map(|p| {
                        paired_relay_replies(&trained, first, p, [arms[0]])[0].map(|row| row.0)
                    })
                    .collect()
            };
            let fit = intact_examples(&fit);
            let center: CueVector =
                std::array::from_fn(|j| fit.iter().map(|x| x[j]).sum::<f64>() / fit.len() as f64);
            let scale: CueVector = std::array::from_fn(|j| {
                let sq: f64 = fit.iter().map(|x| (x[j] - center[j]).powi(2)).sum();
                (sq / fit.len() as f64).sqrt().max(1e-4)
            });
            let normalize = |x: CueVector| std::array::from_fn(|j| (x[j] - center[j]) / scale[j]);
            let fit: Vec<_> = fit.into_iter().map(normalize).collect();
            let dev: Vec<_> = intact_examples(&dev).into_iter().map(normalize).collect();
            let (w, step, _) = select_cue_head(&fit, &dev);
            let rows: Vec<_> = test
                .iter()
                .map(|p| paired_relay_replies(&trained, first, p, arms))
                .collect();
            for (arm, (name, _, _)) in arms.into_iter().enumerate() {
                let probe: Vec<_> = rows
                    .iter()
                    .flat_map(|p| p[arm].map(|(x, _)| cue_dot(&w, &normalize(x))))
                    .collect();
                let native: Vec<_> = rows
                    .iter()
                    .flat_map(|p| {
                        p[arm].map(|(_, p1)| {
                            let p1 = p1.clamp(1e-15, 1.0 - 1e-15);
                            (p1 / (1.0 - p1)).ln()
                        })
                    })
                    .collect();
                let (cue_bits, cue_acc) = mean_cue_score(probe.iter().copied(), probe.len());
                let (opp_bits, opp_acc) = mean_cue_score(probe.iter().map(|z| -z), probe.len());
                let (native_bits, native_acc) =
                    mean_cue_score(native.iter().copied(), native.len());
                let gaps = probe.chunks_exact(2).map(|x| x[1] - x[0]);
                let margin = gaps.clone().sum::<f64>() / test.len() as f64;
                if N == 4 {
                    for (i, gap) in gaps.enumerate() {
                        println!("CUE_GAP,{seed},{lag},{name},{i},{gap:.10}");
                    }
                }
                println!(
                    "{tag},{seed},{lag},{name},{step},{cue_bits:.8},{cue_acc:.8},{opp_bits:.8},{opp_acc:.8},{native_bits:.8},{native_acc:.8},{margin:.8}"
                );
            }
        }
    }
}
