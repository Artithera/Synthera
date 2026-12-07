use super::*;
use crate::model::Session;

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
    cut_relay: bool,
) -> (CueVector, f64) {
    let (mut session, input, group) =
        forced_cue_prefix(model, first, cue, suffix, path, retain, cut_relay);
    let trace = model.trace_on_group(&mut session, input, b'0', group);
    assert_eq!(trace.cells[0].index, group);
    cue_trace_vector(trace)
}

fn forced_cue_prefix(
    model: &Model,
    first: usize,
    cue: u8,
    suffix: &[u8],
    path: Path,
    retain: bool,
    cut_relay: bool,
) -> (Session, u16, usize) {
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
            let cut_here = cut_relay && step == lag / 2;
            if cut_here {
                // evolve swaps this outgoing buffer into the receiving input.
                session.bus.fill(0.0);
            }
            let trace = model.trace_on_group(&mut session, input, seen, group);
            if cut_here {
                assert!(trace.old_bus.iter().all(|&x| x == 0.0));
            }
            assert_eq!(trace.cells[0].index, group);
            switches += usize::from(group != previous);
            previous = group;
            session.observe(&trace.probabilities, seen);
            input = seen.into();
        }
    }
    let group = path.group(first, lag, lag);
    if retain {
        assert_eq!(switches + usize::from(group != previous), path.switches());
    }
    (session, input, group)
}

#[test]
fn forced_fixed_path_matches_normal_trace_and_switches_have_matched_history() {
    let checkpoint = model(73);
    let (first, _) = start_group(&checkpoint);
    let pattern = b",A.";
    for cue in 0..=1 {
        assert_eq!(
            forced_cue_vector(&checkpoint, first, cue, pattern, Path::Fixed, true, false),
            cue_vector(&checkpoint, cue, pattern, true),
        );
        for path in [Path::OneStep, Path::ReturnAtReply, Path::StayOther] {
            forced_cue_vector(&checkpoint, first, cue, pattern, path, true, false);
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
                                forced_cue_vector(model, first, cue, pattern, path, retain, false)
                            })
                        })
                        .collect()
                },
                |i, patterns| (i == 0).then(|| score(&trained, patterns)),
            );
        }
    }
}

#[test]
fn relay_cut_changes_only_the_incoming_drive_at_the_intervention() {
    let checkpoint = model(73);
    let (first, _) = start_group(&checkpoint);
    let mut session = checkpoint.session();
    let first_step = checkpoint.trace_on_group(&mut session, START, b'A', first);
    session.observe(&first_step.probabilities, b'A');
    assert!(session.bus.iter().any(|&x| x != 0.0));
    for target_group in [first, 1 - first] {
        let mut cut = session.clone();
        let mut intact = session.clone();
        cut.bus.fill(0.0);
        assert_eq!(cut.surprise, intact.surprise);
        let altered = checkpoint.trace_on_group(&mut cut, b'A'.into(), b',', target_group);
        let control = checkpoint.trace_on_group(&mut intact, b'A'.into(), b',', target_group);
        assert_eq!(control.old_bus, session.bus);
        assert!(altered.old_bus.iter().all(|&x| x == 0.0));
        let (a, b) = (&altered.cells[0], &control.cells[0]);
        assert_eq!((a.index, a.gain), (b.index, b.gain));
        assert_eq!(
            (&a.old_v, &a.old_c, &a.old_p),
            (&b.old_v, &b.old_c, &b.old_p)
        );
        assert_eq!(a.gate, b.gate);
        assert_ne!(a.new_v, b.new_v);
    }
}

#[test]
#[ignore = "matched one-tick relay intervention; run explicitly in release mode"]
fn delayed_cue_relay_cut_report() {
    let arms = [
        ("fixed-intact", Path::Fixed, false),
        ("fixed-cut", Path::Fixed, true),
        ("switch-intact", Path::StayOther, false),
        ("switch-cut", Path::StayOther, true),
    ];
    for seed in [73, 101, 199] {
        let initial = model(seed);
        let warm = cue_order(seed, TRIALS);
        let continuation = cue_order(seed + 200_000, TRIALS);
        let trained = train_cue_arm(&initial, &warm, &continuation, seed, None);
        let (first, _) = start_group(&trained);
        for lag in [5, 17, 33] {
            let labels: Vec<_> = [true, false]
                .into_iter()
                .flat_map(|retain| {
                    arms.iter().map(move |&(name, _, _)| {
                        (name, if retain { "retain" } else { "reset" }, retain)
                    })
                })
                .collect();
            report_cue_probe_impl(
                seed,
                lag,
                &labels,
                "CUE_RELAY",
                |i, patterns| {
                    let (_, path, cut) = arms[i % arms.len()];
                    let model = &trained;
                    let retain = labels[i].2;
                    patterns
                        .iter()
                        .flat_map(|pattern| {
                            (0..=1).map(move |cue| {
                                forced_cue_vector(model, first, cue, pattern, path, retain, cut)
                            })
                        })
                        .collect()
                },
                |i, patterns| (i == 0).then(|| score(&trained, patterns)),
            );
        }
    }
}

#[path = "forced/swap.rs"]
mod swap;

#[path = "forced/receiving_head.rs"]
mod receiving_head;
