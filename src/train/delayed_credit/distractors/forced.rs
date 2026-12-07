use super::*;

#[derive(Clone, Copy)]
enum Path {
    Fixed,
    OneStep,
    ReturnAtReply,
    StayOther,
}

impl Path {
    fn group(self, first: usize, step: usize, lag: usize) -> usize {
        let middle = lag / 2;
        let other = match self {
            Self::Fixed => false,
            Self::OneStep => step == middle,
            Self::ReturnAtReply => (middle..lag).contains(&step),
            Self::StayOther => step >= middle,
        };
        if other {
            1 - first
        } else {
            first
        }
    }

    fn switches(self) -> usize {
        match self {
            Self::Fixed => 0,
            Self::StayOther => 1,
            Self::OneStep | Self::ReturnAtReply => 2,
        }
    }
}

fn forced_cue_vector(
    model: &Model,
    first: usize,
    cue: u8,
    suffix: &[u8],
    path: Path,
    retain: bool,
) -> (CueVector, f64) {
    let lag = suffix.len() + 2;
    let mut session = model.session();
    let mut input = u16::from(b'?');
    let mut previous = first;
    let mut switches = 0;
    if retain {
        input = START;
        for (step, seen) in std::iter::once(b'A' + cue)
            .chain(suffix.iter().copied())
            .chain([b'?'])
            .enumerate()
        {
            let group = path.group(first, step, lag);
            let trace = model.trace_on_group(&mut session, input, seen, group);
            assert_eq!(trace.cells[0].index, group);
            switches += usize::from(group != previous);
            previous = group;
            session.observe(&trace.probabilities, seen);
            input = seen.into();
        }
    }
    let group = path.group(first, lag, lag);
    let trace = model.trace_on_group(&mut session, input, b'0', group);
    assert_eq!(trace.cells[0].index, group);
    if retain {
        assert_eq!(switches + usize::from(group != previous), path.switches());
    }
    cue_trace_vector(trace)
}

#[test]
fn forced_fixed_path_matches_normal_trace_and_switches_have_matched_history() {
    let checkpoint = model(73);
    let (first, _) = start_group(&checkpoint);
    let pattern = b",A.";
    for cue in 0..=1 {
        assert_eq!(
            forced_cue_vector(&checkpoint, first, cue, pattern, Path::Fixed, true),
            cue_vector(&checkpoint, cue, pattern, true),
        );
        for path in [Path::OneStep, Path::ReturnAtReply, Path::StayOther] {
            forced_cue_vector(&checkpoint, first, cue, pattern, path, true);
        }
    }
    let lag = pattern.len() + 2;
    for step in 0..lag {
        assert_eq!(
            Path::ReturnAtReply.group(first, step, lag),
            Path::StayOther.group(first, step, lag)
        );
    }
    assert_ne!(
        Path::ReturnAtReply.group(first, lag, lag),
        Path::StayOther.group(first, lag, lag)
    );
}

#[test]
#[ignore = "matched forced cue route perturbation; run explicitly in release mode"]
fn delayed_cue_forced_switch_report() {
    for seed in [73, 101, 199] {
        let initial = model(seed);
        let warm = cue_order(seed, TRIALS);
        let continuation = cue_order(seed + 200_000, TRIALS);
        let trained = train_cue_arm(&initial, &warm, &continuation, seed, None);
        let (first, _) = start_group(&trained);
        let arms = [
            ("fixed", Path::Fixed),
            ("one-step", Path::OneStep),
            ("return-at-reply", Path::ReturnAtReply),
            ("stay-other", Path::StayOther),
        ];
        for lag in [5, 17, 33] {
            let labels: Vec<_> = [true, false]
                .into_iter()
                .flat_map(|retain| {
                    arms.iter().map(move |&(name, _)| {
                        (name, if retain { "retain" } else { "reset" }, retain)
                    })
                })
                .collect();
            report_cue_probe_impl(
                seed,
                lag,
                &labels,
                "CUE_FORCED",
                |i, patterns| {
                    let path = arms[i % arms.len()].1;
                    let model = &trained;
                    let retain = labels[i].2;
                    patterns
                        .iter()
                        .flat_map(|pattern| {
                            (0..=1).map(move |cue| {
                                forced_cue_vector(model, first, cue, pattern, path, retain)
                            })
                        })
                        .collect()
                },
                |i, patterns| (i == 0).then(|| score(&trained, patterns)),
            );
        }
    }
}
