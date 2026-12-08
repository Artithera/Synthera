//! Test-only BPTT on a fixed trigram log-probability offset.
use super::*;
use crate::train::{credit_span::fit_transformed, Metrics};

const WINDOW: usize = 32;
const EPOCHS: u32 = 15;
const LR: f32 = 0.04;

struct FrozenPrior<'a> {
    reference: &'a RefCounts,
    trigram: &'a TriCounts,
}

impl FrozenPrior<'_> {
    fn row(&self, previous: u16, input: u16) -> [f64; VOCAB] {
        std::array::from_fn(|y| {
            self.trigram
                .probability(self.reference, (previous, input), y)
        })
    }
}

// Normalizing prior(y) * softmax(residual_logits)(y) is equivalent
// to softmax(log(prior(y)) + residual_logits(y)).
fn blend(mut p: [f32; VOCAB], prior: &[f64; VOCAB]) -> [f32; VOCAB] {
    let mass: f64 = p
        .iter()
        .zip(prior)
        .map(|(&prob, q)| f64::from(prob) * q)
        .sum();
    assert!(mass.is_finite() && mass > 0.0);
    for (value, q) in p.iter_mut().zip(prior) {
        *value = (f64::from(*value) * q / mass) as f32;
    }
    p
}

// Separately fitted control: exactly the same fixed prior, training
// windows, bytes and SGD scale, with a context-independent residual.
fn fit_bias(prior: &FrozenPrior<'_>, fit: &[u8], epochs: u32, lr: f32) -> ([f32; VOCAB], Metrics) {
    let mut bias = [0.0_f32; VOCAB];
    let mut metrics = Metrics::default();
    for _ in 0..epochs {
        let (mut previous, mut input) = (START, START);
        for bytes in fit.chunks(WINDOW) {
            let residual = bias.map(f32::exp);
            let mut gradient = [0.0_f32; VOCAB];
            for &target in bytes {
                let p = blend(residual, &prior.row(previous, input));
                metrics.record(&p, target);
                for (g, value) in gradient.iter_mut().zip(p) {
                    *g += value;
                }
                gradient[target as usize] -= 1.0;
                previous = input;
                input = target.into();
            }
            let norm = gradient
                .iter()
                .map(|&g| f64::from(g).powi(2))
                .sum::<f64>()
                .sqrt()
                / bytes.len() as f64;
            let rate = lr * (1.0_f64 / norm.max(1.0)) as f32 / bytes.len() as f32;
            for (b, g) in bias.iter_mut().zip(gradient) {
                *b -= rate * g;
            }
        }
    }
    (bias, metrics)
}

fn zero_residual(seed: u64) -> Model {
    let mut m = Model::new(Config {
        chunk: WINDOW,
        seed,
        ..Config::default()
    })
    .unwrap();
    m.set_routing_interval(WINDOW).unwrap();
    m.bias.fill(0.0);
    for g in &mut m.groups {
        g.head.fill(0.0);
    }
    m
}

fn scores(
    model: &Model,
    bytes: &[u8],
    prior: &FrozenPrior<'_>,
    bias: &[f32; VOCAB],
) -> [Metrics; 4] {
    let [mut plain, mut calibrated, mut full, mut cut] =
        std::array::from_fn(|_| Metrics::default());
    let mut native = model.session();
    let mut truncated = model.session();
    let (mut previous, mut input) = (START, START);
    let fixed = bias.map(f32::exp);
    for (i, &target) in bytes.iter().enumerate() {
        let row = prior.row(previous, input);
        let p = blend(model.predict(&mut native, input), &row);
        if i % SHORT == 0 {
            truncated = model.session();
        }
        let q = blend(
            replay(model, &mut truncated, native.active_groups(), input),
            &row,
        );
        if i < SHORT {
            assert_eq!(p.map(f32::to_bits), q.map(f32::to_bits));
        }
        plain.record(&row.map(|v| v as f32), target);
        calibrated.record(&blend(fixed, &row), target);
        full.record(&p, target);
        cut.record(&q, target);
        native.observe(&p, target);
        truncated.observe(&q, target);
        previous = input;
        input = target.into();
    }
    [plain, calibrated, full, cut]
}

#[test]
fn zero_recurrent_residual_preserves_frozen_prior_across_context_reset() {
    let fit = b"AABACD";
    let reference = RefCounts::new(fit);
    let trigram = TriCounts::new(fit);
    let prior = FrozenPrior {
        reference: &reference,
        trigram: &trigram,
    };
    for (a, b) in [
        (START, START),
        (START, b'A'.into()),
        (b'A'.into(), b'A'.into()),
        (33, 66),
    ] {
        let row = prior.row(a, b);
        let p = blend([1.0 / VOCAB as f32; VOCAB], &row);
        assert!((p.iter().map(|&v| f64::from(v)).sum::<f64>() - 1.0).abs() < 1e-7);
        assert_eq!(p, row.map(|v| v as f32));
    }
    let bytes = b"ABZZBCAA".repeat(6);
    let zero = scores(&zero_residual(73), &bytes, &prior, &[0.0; VOCAB]);
    assert!(zero
        .iter()
        .all(|s| s.negative_log_likelihood == zero[0].negative_log_likelihood));

    // Both training modes must score every byte, and both must learn to
    // reduce loss on a small shifted stream, even with a fixed prior.
    let sample = b"DACD".repeat(24);
    let (bias, bm) = fit_bias(&prior, &sample, 3, LR);
    let mut recurrent = zero_residual(73);
    let (rm, steps, _) = fit_transformed::<WINDOW>(&mut recurrent, &sample, 3, LR, |a, b, p| {
        *p = blend(*p, &prior.row(a, b));
    });
    assert_eq!((rm.bytes, steps), (bm.bytes, 9));
    let [frozen, bias, full, _] = scores(&recurrent, &sample, &prior, &bias);
    assert!(bias.bits_per_byte() < frozen.bits_per_byte());
    assert!(full.bits_per_byte() < frozen.bits_per_byte());
}

#[test]
#[ignore = "joint recurrent residual against a fixed prior; requires SYNTHERA_HORIZON_DIR"]
fn heldout_joint_trigram_residual() {
    let PinnedCorpus {
        fit_path,
        fit,
        test,
    } = pinned_corpus();
    let residual_fit = checked_input(
        fit_path.parent().unwrap(),
        "residual-fit",
        32_768,
        "c5d89be9c1022daf02c850ec3ae11223b17940542a16d5138ad14eea0d1ae6e7",
    );
    let reference = RefCounts::new(&fit);
    let trigram = TriCounts::new(&fit);
    let prior = FrozenPrior {
        reference: &reference,
        trigram: &trigram,
    };
    let (bias, bm) = fit_bias(&prior, &residual_fit, EPOCHS, LR);
    for seed in [73, 101, 199] {
        let mut model = zero_residual(seed);
        let (rm, steps, clipped) =
            fit_transformed::<WINDOW>(&mut model, &residual_fit, EPOCHS, LR, |a, b, p| {
                *p = blend(*p, &prior.row(a, b));
            });
        assert_eq!(rm.bytes, bm.bytes);
        assert_eq!(steps * WINDOW as u64, rm.bytes);
        println!(
            "JOINT_FIT,{seed},{steps},{clipped},{:.9},{:.9}",
            bm.bits_per_byte(),
            rm.bits_per_byte()
        );
        for (name, bytes) in &test {
            let results = scores(&model, bytes, &prior, &bias);
            assert!(results.iter().all(|s| s.bytes as usize == bytes.len()));
            let [tri, intercept, stream, reset] = results.each_ref().map(Metrics::bits_per_byte);
            let [at, ai, af, ar] = results.each_ref().map(Metrics::accuracy);
            println!("JOINT_TEST,{seed},{name},{},{tri:.9},{intercept:.9},{stream:.9},{reset:.9},{at:.9},{ai:.9},{af:.9},{ar:.9}", bytes.len());
        }
    }
}
