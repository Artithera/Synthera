use super::*;
fn fixture() -> Network {
    Network::new(Config {
        populations: 3,
        initial: 1,
        growth_window: 0,
        ..Config::default()
    })
    .unwrap()
}
fn episode() -> Vec<(Signal, Signal)> {
    (0..14)
        .map(|i| {
            (
                Signal::Symbol((i % 4) as u8),
                Signal::Channels(std::array::from_fn(|j| {
                    ((i + 2 * j) as f32 * 0.3).sin() * 0.4
                })),
            )
        })
        .collect()
}
#[test]
fn unrolled_gates_and_prediction_error_match_numeric_gradient() {
    let mut net = fixture();
    let pairs = episode();
    let mut trainer = Learner::default();
    trainer
        .train(&mut net.clone(), &mut net.state(), &pairs, 0.01)
        .unwrap();
    let score = |net: &Network| {
        let mut state = net.state();
        let mut sum = 0f64;
        for &(a, b) in &pairs {
            net.observe(&mut state, a).unwrap();
            let y = net.encode(b);
            for j in 0..D {
                sum += 0.5
                    * (f64::from(net.channels(&state)[j] - y[j]).powi(2)
                        + f64::from(net.config.latent_weight)
                            * f64::from(state.prediction[j] - y[j]).powi(2));
            }
        }
        sum
    };
    for k in [
        0,
        3 * D + 4,
        VECTOR + 5,
        FORECAST + 2,
        BASE + 3,
        BASE + M + 3,
        BASE + KEY + 2,
        BASE + KEY + D,
        BASE + KEY + 2 * D,
        BASE + KEY + 3 * D,
        BASE + KEY + 4 * D,
        BASE + KEY + 5 * D,
        BASE + KEY + 6 * D,
    ] {
        let value = net.weights[k];
        let eps = 0.003;
        net.weights[k] = value + eps;
        let plus = score(&net);
        net.weights[k] = value - eps;
        let minus = score(&net);
        net.weights[k] = value;
        let numeric = (plus - minus) / f64::from(2. * eps);
        let exact = f64::from(trainer.grad[k]);
        assert!(
            (numeric - exact).abs() < 0.001 + 0.001 * exact.abs(),
            "{k}: {numeric} vs {exact}"
        );
    }
}

#[test]
fn learns_both_ports_and_leaves_dormant_weights_untouched() {
    let mut net = fixture();
    let original = net.clone();
    let mut trainer = Learner::default();
    let pairs = episode();
    let mut score = 0.;
    let mut state = net.state();
    for i in 0..128 {
        state.reset();
        let m = trainer.train(&mut net, &mut state, &pairs, 0.15).unwrap();
        if i == 0 {
            score = m.squared_error;
        }
        if i == 127 {
            assert!(m.squared_error < score * 0.7);
        }
    }
    let symbols = [(Signal::Channels([0.2; D]), Signal::Symbol(7)); 12];
    for _ in 0..32 {
        state.reset();
        trainer.train(&mut net, &mut state, &symbols, 0.2).unwrap();
    }
    let mut state = net.state();
    net.observe(&mut state, symbols[0].0).unwrap();
    assert!(net.symbols(&state)[7] > 0.25);
    assert_eq!(original.weights[local(1)..], net.weights[local(1)..]);
}

#[test]
fn growth_needs_both_exposure_and_progress() {
    let mut n = fixture();
    n.config.growth_window = 8;
    n.progress(4, 0.2);
    n.progress(4, 0.3);
    assert_eq!(n.eligible(), 1);
    for _ in 0..4 {
        n.progress(1, 0.01);
    }
    assert_eq!(n.eligible(), 2);
    assert_eq!(
        n.weights[local(0)..local(0) + M],
        n.weights[local(1)..local(1) + M]
    );
    let mut s = n.state();
    assert!(n.observe(&mut s, Signal::Channels([f32::NAN; D])).is_err());
    assert_eq!(s.selected(), None);
}
#[test]
fn checkpoint_preserves_continuation_at_episode_boundaries() -> Result<()> {
    use std::fs;
    let root = std::env::temp_dir().join(format!(
        "substrate-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    fs::create_dir(&root)?;
    let path = root.join("network.synthera");
    let mut net = fixture();
    let fit = |n: &mut Network| {
        let mut s = n.state();
        Learner::default().train(n, &mut s, &episode(), 0.1)
    };
    fit(&mut net)?;
    net.save(&path)?;
    assert!(net.save(&path).is_err());
    let mut loaded = Network::load(&path)?;
    fit(&mut net)?;
    fit(&mut loaded)?;
    assert_eq!(net.weights, loaded.weights);
    assert_eq!(net.recent, loaded.recent);
    let mut bytes = fs::read(&path)?;
    bytes[111] ^= 1;
    let corrupt = root.join("bad.synthera");
    fs::write(&corrupt, bytes)?;
    assert!(Network::load(&corrupt).is_err());
    fs::remove_dir_all(root)?;
    Ok(())
}
