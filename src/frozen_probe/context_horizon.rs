//! Test-only intervention: cut dynamic history while replaying native routing.
use super::{evolve, Model, RefCounts, TriCounts, START, VOCAB};
use crate::{hash, train, Config, Session};
use std::{env, fs, path::Path};

const SHORT: usize = 16;
const LONG: usize = 64;

fn replay(model: &Model, session: &mut Session, selected: &[usize], input: u16) -> [f32; VOCAB] {
    session.selected.clear();
    session.selected.extend_from_slice(selected);
    let trace = evolve::<false, _>(
        &model.config,
        &model.router,
        &model.bias,
        model.memory.as_ref(),
        &model.fabric,
        session,
        input,
        |i| &model.groups[i],
    );
    trace.probabilities
}

#[derive(Clone, Copy, Default)]
struct Score {
    count: usize,
    loss: [f64; 4],
    correct: [usize; 3],
}

impl Score {
    fn observe(&mut self, predictions: [[f32; VOCAB]; 3], baseline: f64, target: u8) {
        self.count += 1;
        for (i, p) in predictions.iter().enumerate() {
            self.loss[i] -= f64::from(p[target as usize]).log2();
            let best = (1..VOCAB).fold(0, |j, k| if p[k] > p[j] { k } else { j });
            self.correct[i] += usize::from(best == target as usize);
        }
        self.loss[3] -= baseline.log2();
    }
}

fn score_horizons(model: &Model, bytes: &[u8], fit: &RefCounts, tri: &TriCounts) -> [Score; 4] {
    let mut native = model.session();
    let mut control = model.session();
    let mut short = model.session();
    let mut long = model.session();
    let mut scores = [Score::default(); 4];
    for (i, &target) in bytes.iter().enumerate() {
        let input = if i > 0 { bytes[i - 1].into() } else { START };
        let previous = if i > 1 { bytes[i - 2].into() } else { START };
        if i % SHORT == 0 {
            short = model.session();
        }
        if i % LONG == 0 {
            long = model.session();
        }

        let p = model.predict(&mut native, input);
        let route = native.active_groups();
        let intact = replay(model, &mut control, route, input);
        assert_eq!(p.map(f32::to_bits), intact.map(f32::to_bits));
        let a = replay(model, &mut short, route, input);
        let b = replay(model, &mut long, route, input);
        if i % LONG < SHORT {
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        }
        if i < LONG {
            assert_eq!(p.map(f32::to_bits), b.map(f32::to_bits));
        }
        assert_eq!(
            (short.ticks, long.ticks),
            ((i % SHORT + 1) as u64, (i % LONG + 1) as u64)
        );

        let baseline = tri.probability(fit, (previous, input), target as usize);
        let band = match i % LONG {
            0..=3 => 1,
            4..=15 => 2,
            _ => 3,
        };
        scores[0].observe([p, a, b], baseline, target);
        scores[band].observe([p, a, b], baseline, target);
        native.observe(&p, target);
        control.observe(&intact, target);
        short.observe(&a, target);
        long.observe(&b, target);
    }
    scores
}

#[test]
fn matched_context_windows_score_every_byte_without_resetting_routing() {
    let mut model = Model::new(Config::default()).unwrap();
    model.set_routing_interval(32).unwrap();
    let fit = b"Repeated training byte sequences provide a separate reference.";
    let test =
        b"Use a fixed string only to check the all-byte scoring and alignment controls.".repeat(2);
    let [all, early, middle, late] =
        score_horizons(&model, &test, &RefCounts::new(fit), &TriCounts::new(fit));
    assert_eq!(all.count, test.len());
    assert_eq!(all.count, early.count + middle.count + late.count);
    for b in [early, middle] {
        assert_eq!(b.loss[1], b.loss[2]);
        assert_eq!(b.correct[1], b.correct[2]);
    }
    assert!(late.loss[1] != late.loss[2]);
}

fn checked_input(root: &Path, name: &str, len: usize, sha: &str) -> Vec<u8> {
    let path = root.join(name);
    assert_eq!(hash::file(&path).unwrap(), sha, "wrong input: {name}");
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.len(), len);
    bytes
}

struct PinnedCorpus {
    fit_path: std::path::PathBuf,
    fit: Vec<u8>,
    test: [(&'static str, Vec<u8>); 2],
}

fn pinned_corpus() -> PinnedCorpus {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let fit = checked_input(
        root,
        "fit",
        32_768,
        "6fc6a081973e8c62b32cfb1e126924f76629733f7592d9db0b4f69130e29b63b",
    );
    let test = [
        (
            "cpu",
            checked_input(
                root,
                "cpu",
                16_384,
                "79ed88b834580b1911738b9fc03a2f47a7adeb3a94cfbac39fb793643177d29f",
            ),
        ),
        (
            "online",
            checked_input(
                root,
                "online",
                16_384,
                "21cd5d04fe897ed86ed8d5401389b23adb5754fc0d132df328d5a30857afb63a",
            ),
        ),
    ];
    PinnedCorpus {
        fit_path: root.join("fit"),
        fit,
        test,
    }
}

#[test]
#[ignore = "bounded single-CPU documentation benchmark; requires SYNTHERA_HORIZON_DIR"]
fn heldout_native_context_horizon() {
    let PinnedCorpus {
        fit_path,
        fit,
        test,
    } = pinned_corpus();
    let reference = RefCounts::new(&fit);
    let trigram = TriCounts::new(&fit);
    for seed in [73, 101, 199] {
        let mut model = Model::new(Config {
            seed,
            ..Config::default()
        })
        .unwrap();
        model.set_routing_interval(32).unwrap();
        train(&mut model, &fit_path, 15, 0.04).unwrap();
        assert_eq!(model.trained_bytes, 15 * fit.len() as u64);
        for (name, bytes) in &test {
            for (
                band,
                Score {
                    count,
                    loss,
                    correct,
                },
            ) in ["all", "0-3", "4-15", "16-63"]
                .into_iter()
                .zip(score_horizons(&model, bytes, &reference, &trigram))
            {
                let [full, cut16, cut64, tri] = loss.map(|l| l / count as f64);
                let [full_acc, cut16_acc, cut64_acc] = correct.map(|n| n as f64 / count as f64);
                println!(
                    "HORIZON,{seed},{name},{band},{count},{full:.9},{cut16:.9},{cut64:.9},{tri:.9},{full_acc:.9},{cut16_acc:.9},{cut64_acc:.9}"
                );
            }
        }
    }
}

#[test]
#[ignore = "matched 32/64-step gradient credit on pinned documentation; requires SYNTHERA_HORIZON_DIR"]
fn heldout_matched_credit_span() {
    use crate::train::credit_span::fit_partitioned;

    let PinnedCorpus { fit, test, .. } = pinned_corpus();
    let reference = RefCounts::new(&fit);
    let trigram = TriCounts::new(&fit);
    for seed in [73, 101, 199] {
        let mut initial = Model::new(Config {
            seed,
            chunk: 64,
            ..Config::default()
        })
        .unwrap();
        initial.set_routing_interval(32).unwrap();
        for span in [32, 64] {
            let mut model = initial.clone();
            let (metrics, steps, clipped) = if span == 32 {
                fit_partitioned::<32>(&mut model, &fit, 15, 0.04)
            } else {
                fit_partitioned::<64>(&mut model, &fit, 15, 0.04)
            };
            assert_eq!(metrics.bytes, 15 * fit.len() as u64);
            assert_eq!(model.trained_bytes, metrics.bytes);
            assert_eq!(steps, metrics.bytes / 64);
            println!(
                "CREDIT_TRAIN,{seed},{span},{steps},{clipped},{:.9}",
                metrics.bits_per_byte()
            );
            for (name, bytes) in &test {
                let [all, _, _, late] = score_horizons(&model, bytes, &reference, &trigram);
                for (
                    band,
                    Score {
                        count,
                        loss,
                        correct,
                    },
                ) in [("all", all), ("16-63", late)]
                {
                    let [full, cut16, cut64, tri] = loss.map(|l| l / count as f64);
                    let [full_acc, cut16_acc, cut64_acc] = correct.map(|n| n as f64 / count as f64);
                    println!("CREDIT_TEST,{seed},{span},{name},{band},{count},{full:.9},{cut16:.9},{cut64:.9},{tri:.9},{full_acc:.9},{cut16_acc:.9},{cut64_acc:.9}");
                }
            }
        }
    }
}

#[path = "joint_residual.rs"]
mod joint_residual;

#[path = "suffix_cache.rs"]
mod suffix_cache;
