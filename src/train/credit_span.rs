//! Test-only fixed-batch trainer with a credit-only cut inside the window.
use super::*;

pub(crate) fn fit_partitioned<const SPAN: usize>(
    model: &mut Model,
    fit: &[u8],
    epochs: u32,
    lr: f32,
) -> (Metrics, u64, u64) {
    fit_transformed::<SPAN>(model, fit, epochs, lr, |_, _, _| {})
}

pub(crate) fn fit_transformed<const SPAN: usize>(
    model: &mut Model,
    fit: &[u8],
    epochs: u32,
    lr: f32,
    mut transform: impl FnMut(u16, u16, &mut [f32; VOCAB]),
) -> (Metrics, u64, u64) {
    assert!(SPAN > 0);
    let chunk = model.config.chunk;
    let mut metrics = Metrics::default();
    let mut optimizer = OptimizerTotals::default();
    let mut window = Vec::with_capacity(chunk);
    for _ in 0..epochs {
        let mut session = model.session();
        let mut input = START;
        let mut previous = START;
        for bytes in fit.chunks(chunk) {
            for &target in bytes {
                let mut trace = model.trace(&mut session, input, target);
                transform(previous, input, &mut trace.probabilities);
                metrics.record(&trace.probabilities, target);
                session.observe(&trace.probabilities, target);
                window.push(trace);
                previous = input;
                input = target.into();
            }
            optimizer.record(update_with_credit_span::<true, SPAN>(model, &window, lr).unwrap());
            window.clear();
            model.trained_bytes += bytes.len() as u64;
        }
    }
    (metrics, optimizer.steps, optimizer.clipped)
}

fn assert_same_weights(a: &Model, b: &Model) {
    let same = |x: &[f32], y: &[f32]| {
        assert_eq!(x.len(), y.len());
        assert!(x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()));
    };
    same(&a.bias, &b.bias);
    same(&a.router, &b.router);
    for (x, y) in a.groups.iter().zip(&b.groups) {
        for (xa, ya) in x.arrays().into_iter().zip(y.arrays()) {
            same(xa, ya);
        }
    }
}

#[test]
fn full_credit_partition_matches_streaming_training_including_partial_window() {
    let fit = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/train.txt");
    let bytes = fs::read(&fit).unwrap();
    let mut original = Model::new(Config {
        chunk: 64,
        ..Config::default()
    })
    .unwrap();
    original.set_routing_interval(32).unwrap();
    let mut full = original.clone();
    let reference = train(&mut original, &fit, 2, 0.04).unwrap();
    let (result, steps, _) = fit_partitioned::<64>(&mut full, &bytes, 2, 0.04);
    assert_same_weights(&original, &full);
    assert_eq!(
        result.negative_log_likelihood,
        reference.negative_log_likelihood
    );
    assert_eq!(result.correct, reference.correct);
    assert_eq!(full.trained_bytes, original.trained_bytes);
    assert_eq!(steps as usize, 2 * bytes.len().div_ceil(64));
}

#[test]
fn credit_cut_blocks_earlier_embedding_gradient_without_removing_forward_state() {
    let initial = Model::new(Config {
        groups: 1,
        active: 1,
        width: 8,
        chunk: 4,
        seed: 73,
    })
    .unwrap();
    let mut session = initial.session();
    let mut input = START;
    let mut window = Vec::new();
    for (i, target) in b"A.?1".iter().copied().enumerate() {
        let mut trace = initial.trace(&mut session, input, target);
        session.observe(&trace.probabilities, target);
        if i < 3 {
            // Keep the original forward state; remove direct early losses.
            trace.probabilities = [0.0; VOCAB];
            trace.probabilities[target as usize] = 1.0;
        }
        window.push(trace);
        input = target.into();
    }

    let mut full = initial.clone();
    let mut short = initial.clone();
    let mut one = initial.clone();
    let mut detached = initial.clone();
    update(&mut full, &window, 0.04).unwrap();
    update_with_credit_span::<true, 2>(&mut short, &window, 0.04).unwrap();
    update_with_credit_span::<true, 1>(&mut one, &window, 0.04).unwrap();
    update_with_temporal_credit::<false>(&mut detached, &window, 0.04).unwrap();
    assert_same_weights(&one, &detached);
    let start = START as usize * initial.config.width;
    assert_ne!(
        full.groups[0].embed[start..],
        initial.groups[0].embed[start..]
    );
    assert_eq!(
        short.groups[0].embed[start..],
        initial.groups[0].embed[start..]
    );
    assert_ne!(short.groups[0].embed, one.groups[0].embed);
}
