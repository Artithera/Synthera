use super::*;

#[cfg(windows)]
#[test]
#[ignore = "requires a physical Direct3D 11 GPU"]
fn mixed_device_batch_matches_cpu() -> Result<()> {
    let model = Network::new(Config {
        populations: 64,
        initial: 64,
        ..Default::default()
    })?;
    let mut gpu = DeviceNetwork::new(&model)?;
    let seq = [
        Signal::Start,
        Signal::Symbol(255),
        Signal::Channels([-0.5; D]),
        Signal::Symbol(0),
    ]
    .repeat(16);
    let mut a = vec![0.; seq.len() * D];
    let mut b = vec![0.; seq.len() * 256];
    gpu.channels(&seq, 8, &mut a)?;
    gpu.symbols(&seq, 8, &mut b)?;
    gpu.channels(&seq, 8, &mut a)?;
    for (i, episode) in seq.chunks_exact(8).enumerate() {
        let mut state = model.state();
        for (j, &x) in episode.iter().enumerate() {
            model.observe(&mut state, x)?;
            let t = 8 * i + j;
            for (p, q) in a[t * D..].iter().zip(model.channels(&state)) {
                assert!((p - q).abs() < 1e-4);
            }
            for (p, q) in b[t * 256..].iter().zip(model.symbols(&state)) {
                assert!((p - q).abs() < 1e-4);
            }
        }
    }
    assert!(gpu.channels(&seq, 0, &mut a).is_err());
    Ok(())
}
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
    for horizon in [1, 2, 4] {
        check_gradient(horizon);
    }
}
fn check_gradient(horizon: usize) {
    let mut net = fixture();
    let pairs = episode();
    let mut trainer = Learner::with_policy(Credit::Full, horizon).unwrap();
    let loss = trainer
        .train(&mut net.clone(), &mut net.state(), &pairs, 0.01)
        .unwrap();
    assert_eq!(
        loss.auxiliary_targets,
        match horizon {
            1 => 0,
            2 => 13,
            _ => 24,
        }
    );
    let score = |net: &Network| {
        let mut state = net.state();
        let mut sum = 0f64;
        for (i, &(a, b)) in pairs.iter().enumerate() {
            net.observe(&mut state, a).unwrap();
            for k in [2, 4] {
                if k <= horizon && i + k <= pairs.len() {
                    let p = net.predict_latent(&state, k).unwrap();
                    let target = net.encode(pairs[i + k - 1].1);
                    for j in 0..D {
                        sum += 0.25
                            * f64::from(net.config.latent_weight)
                            * f64::from(p[j] - target[j]).powi(2);
                    }
                }
            }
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
fn sparse_scratch_and_selective_credit_are_bounded() -> Result<()> {
    let mut net = Network::new(Config {
        populations: 1024,
        initial: 1024,
        ..Default::default()
    })?;
    let mut state = net.state();
    assert!(net.predict_latent(&state, 1).is_err());
    assert!(Learner::with_policy(Credit::Full, 3).is_err());
    let mut learner = Learner::with_policy(Credit::Selective, 4)?;
    let pair = [(Signal::Start, Signal::Symbol(0))];
    let first = learner.train(&mut net, &mut state, &pair, 0.1)?;
    assert_eq!(first.population_updates, 1);
    assert_eq!(learner.grad.len(), local(1));
    assert_eq!(net.predict_latent(&state, 1)?, *state.predicted_latent());
    assert!(net.predict_latent(&state, 5).is_err());
    let old = net.weights.clone();
    net.recent = 4.;
    let result = learner.train(&mut net, &mut state, &pair, 0.1)?;
    assert_eq!(result.population_updates, 0);
    assert_eq!(old[BASE..], net.weights[BASE..]);
    assert_ne!(old[DECODE..VECTOR], net.weights[DECODE..VECTOR]);
    Ok(())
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

#[test]
fn shared_reset_preserves_local_traces_and_cuts_only_shared_credit() -> Result<()> {
    let mut n=fixture();
    let mut state=n.state();
    n.observe(&mut state,Signal::Symbol(4))?;
    let traces=state.traces.clone();
    state.reset_shared();
    assert_eq!(state.selected(),None);
    assert_eq!(state.representation(), &[0.;D]);
    assert_eq!(state.predicted_latent(), &[0.;D]);
    for (a,b) in traces.iter().zip(&state.traces) {
        assert_eq!(a.chemical,b.chemical);
        assert_eq!(a.protein,b.protein);
    }
    let mut learner=Learner::default().with_shared_reset(4)?;
    let result=learner.train(&mut n,&mut state,&episode(),0.01)?;
    assert_eq!(result.shared_resets,3);
    assert_eq!(result.population_updates,14);
    assert!(Learner::default().with_shared_reset(1).is_err());
    Ok(())
}

#[test]
fn forecast_decoder_gradient_matches_finite_difference() -> Result<()> {
    let mut n=fixture();
    let pairs:Vec<_>=(0..8).map(|i|(Signal::Symbol(i%3),Signal::Symbol((i+1)%3))).collect();
    let mut learner=Learner::default().with_forecast_decode(0.25)?;
    let mut copy=n.clone();
    let result=learner.train(&mut copy,&mut n.state(),&pairs,0.01)?;
    assert!(result.forecast_symbol_nats>0.);
    let score=|n:&Network| -> Result<f64> {
        let mut state=n.state();
        let mut loss=0.;
        for &(a,b) in &pairs {
            n.observe(&mut state,a)?;
            let target=match b {Signal::Symbol(x)=>x as usize,_=>unreachable!()};
            loss-=f64::from(n.symbols(&state)[target]).ln();
            loss-=0.25*f64::from(n.distribution(state.predicted_latent())[target]).ln();
            let y=n.encode(b);
            for j in 0..D {loss+=0.5*f64::from(n.config.latent_weight)*f64::from(state.prediction[j]-y[j]).powi(2);}
        }
        Ok(loss)
    };
    // These parameters do not change the stopped embedding targets.
    for k in [DECODE+D+2,BIAS+1,FORECAST+2,BASE+3] {
        let old=n.weights[k];let eps=0.003;
        n.weights[k]=old+eps;let plus=score(&n)?;
        n.weights[k]=old-eps;let minus=score(&n)?;
        n.weights[k]=old;
        let exact=f64::from(learner.grad[k]);
        let numeric=(plus-minus)/f64::from(2.*eps);
        assert!((numeric-exact).abs()<0.003+0.003*exact.abs(),"{k}: {numeric} vs {exact}");
    }
    assert!(Learner::default().with_forecast_decode(f32::NAN).is_err());
    Ok(())
}

#[test]
fn component_rates_and_shared_local_keep_direct_learning()->Result<()>{
    let mut n=fixture();let before=n.weights.clone();
    let mut learner=Learner::with_policy(Credit::SharedLocal,1)?
        .with_rates(Rates{encoder:0.,router:0.,forecast:0.,recurrent:0.,..Rates::default()})?;
    let mut state=n.state();
    let loss=learner.train(&mut n,&mut state,&episode(),0.1)?;
    assert_eq!(loss.population_updates,episode().len());
    assert_eq!(before[..DECODE],n.weights[..DECODE]);
    assert_ne!(before[VECTOR..FORECAST],n.weights[VECTOR..FORECAST]);
    assert_eq!(before[FORECAST..],n.weights[FORECAST..]);
    assert!(Learner::default().with_rates(Rates{router:1.1,..Rates::default()}).is_err());
    Ok(())
}

#[test]
fn sparse_session_reset_matches_fresh_state()->Result<()>{
    let n=Network::new(Config{populations:1024,initial:1024,growth_window:0,..Config::default()})?;
    let mut reused=n.state();
    let mut fresh=n.state();
    for &symbol in b"observe a different sequence"{
        n.observe(&mut reused,Signal::Symbol(symbol))?;
    }
    assert!(!reused.touched.is_empty());
    assert_eq!(reused.touched.len(),reused.dirty.iter().filter(|&&v|v).count());
    reused.reset();
    assert!(reused.touched.is_empty());
    assert!(reused.dirty.iter().all(|&v|!v));
    for (a,b) in reused.traces.iter().zip(&fresh.traces){
        assert_eq!(a.chemical,b.chemical);assert_eq!(a.protein,b.protein);
    }
    for &symbol in b"another observation"{
        n.observe(&mut reused,Signal::Symbol(symbol))?;
        n.observe(&mut fresh,Signal::Symbol(symbol))?;
        assert_eq!(n.symbols(&reused),n.symbols(&fresh));
        assert_eq!(reused.selected(),fresh.selected());
    }
    Ok(())
}


#[test]
fn wide_relational_checkpoint_and_gradient()->Result<()>{
    let mut net=Fabric::<32>::with_architecture(Config{populations:1,initial:1,growth_window:0,..Config::default()},
        Architecture{relational:true,..Architecture::default()})?;
    let pairs=episode();
    let mut learner=Trainer::<32>::default();
    let mut copy=net.clone();
    learner.train(&mut copy,&mut net.state(),&pairs,0.01)?;
    let score=|n:&Fabric<32>|->Result<f64>{
        let mut state=n.state();let mut value=0.;
        for &(a,b) in &pairs{
            n.observe(&mut state,a)?;
            let target=n.encode(b);
            for j in 0..D{value+=0.5*f64::from(n.channels(&state)[j]-target[j]).powi(2);}
            for j in 0..32{value+=0.5*f64::from(n.config.latent_weight)*f64::from(state.prediction[j]-target[j]).powi(2);}
        }
        Ok(value)
    };
    for k in [32+3,Layout::<32>::VECTOR+3,Layout::<32>::FORECAST+2,Layout::<32>::BASE+7,Layout::<32>::BASE+Layout::<32>::M+3]{
        let old=net.weights[k];let eps=0.003;
        net.weights[k]=old+eps;let plus=score(&net)?;
        net.weights[k]=old-eps;let minus=score(&net)?;
        net.weights[k]=old;
        let numeric=(plus-minus)/f64::from(2.*eps);
        let exact=f64::from(learner.grad[k]);
        assert!((numeric-exact).abs()<0.004+0.004*exact.abs(),"{k}: {numeric} vs {exact}");
    }
    let root=std::env::temp_dir().join(format!("synthera-wide-{}-{}",std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos()));
    std::fs::create_dir(&root)?;
    let path=root.join("wide.synthera");copy.save(&path)?;
    assert_eq!(checkpoint_width(&path)?,32);
    assert!(Network::load(&path).is_err());
    let mut loaded=Fabric::<32>::load(&path)?;
    assert_eq!(loaded.architecture(),copy.architecture());
    let mut a=copy.state();let mut b=loaded.state();
    Trainer::<32>::default().train(&mut copy,&mut a,&pairs,0.01)?;
    Trainer::<32>::default().train(&mut loaded,&mut b,&pairs,0.01)?;
    assert_eq!(copy.weights,loaded.weights);
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn hierarchical_routing_and_gradual_growth_are_bounded()->Result<()>{
    let mut net=Network::with_architecture(Config{populations:1024,initial:1024,growth_window:0,..Config::default()},
        Architecture{hierarchical:true,..Architecture::default()})?;
    assert_eq!(net.routing_keys(),64);
    let mut state=net.state();
    let trace=net.forward(&mut state,Signal::Symbol(12));
    let coarse=trace.coarse.unwrap();
    assert_eq!(coarse%32,0);
    assert!((coarse..coarse+32).contains(&trace.group));
    let mut trainer=Learner::default();state.reset();
    trainer.train(&mut net,&mut state,&[(Signal::Symbol(12),Signal::Symbol(14))],0.1)?;
    assert!(trainer.grad.len()<=local(2));
    let mut growth=Network::with_architecture(Config{populations:16,initial:2,growth_window:2,..Config::default()},
        Architecture{gradual_growth:true,..Architecture::default()})?;
    growth.progress(1,1.);growth.progress(1,0.);
    assert_eq!(growth.eligible(),3);
    Ok(())
}

#[test]
fn smoothing_and_sampled_forecast_are_deterministic()->Result<()>{
    let mut a=fixture();let mut b=a.clone();
    let pairs=[(Signal::Symbol(3),Signal::Symbol(4));32];
    let make=||Learner::default().with_forecast_decode(0.25)?.with_forecast_stride(2)?.with_smoothing(0.05);
    let mut sa=a.state();let mut sb=b.state();
    let la=make()?.train(&mut a,&mut sa,&pairs,0.1)?;
    let lb=make()?.train(&mut b,&mut sb,&pairs,0.1)?;
    assert_eq!(a.weights,b.weights);
    assert_eq!(la.forecast_updates,lb.forecast_updates);
    assert!((1..32).contains(&la.forecast_updates));
    assert!(Learner::default().with_smoothing(0.5).is_err());
    Ok(())
}

#[test]
fn frozen_readout_preserves_recurrence()->Result<()>{
    let mut n=fixture();let old=n.weights.clone();
    let inputs=[Signal::Start,Signal::Symbol(7),Signal::Symbol(8),Signal::Symbol(7)];
    n.fit_symbol_readout(&inputs,&[7,8,7,8],4,0.4)?;
    assert_eq!(&old[..DECODE],&n.weights[..DECODE]);
    assert_eq!(&old[VECTOR..],&n.weights[VECTOR..]);
    assert_ne!(&old[DECODE..VECTOR],&n.weights[DECODE..VECTOR]);
    assert_eq!(n.trained_steps(),4);
    Ok(())
}

#[cfg(windows)]
#[test]
#[ignore = "requires a physical Direct3D 11 GPU"]
fn resident_readout_matches_cpu()->Result<()>{
    let mut cpu=fixture();let mut gpu=DeviceReadout::new(cpu.clone())?;
    let inputs=[Signal::Start,Signal::Symbol(7),Signal::Channels([0.2;D]),Signal::Symbol(8)].repeat(8);
    let targets=[7,8,9,10].repeat(8);
    for _ in 0..4{
        cpu.fit_symbol_readout(&inputs,&targets,4,0.1)?;
        gpu.train(&inputs,&targets,4,0.1)?;
    }
    let (device,_,readback,dispatches)=gpu.finish()?;
    assert_eq!(device.trained_steps(),cpu.trained_steps());
    assert_eq!(readback,((VECTOR-DECODE)*4) as u64);
    assert_eq!(dispatches,12);
    for(&a,&b)in cpu.weights.iter().zip(&device.weights){assert!((a-b).abs()<0.0002,"{a} vs {b}");}
    Ok(())
}

#[cfg(windows)]
#[test]
#[ignore = "requires a physical Direct3D 11 GPU"]
fn parallel_readout_matches_serial_and_cpu_partial_batch()->Result<()>{
    let mut cpu=fixture();
    let mut parallel=DeviceReadout::new(cpu.clone())?;
    let mut serial=DeviceReadout::with_parallel(cpu.clone(),false)?;
    let inputs=[Signal::Start,Signal::Symbol(7),Signal::Symbol(8),Signal::Symbol(9)].repeat(9);
    let targets=[7,8,9,10].repeat(9);
    for _ in 0..3{
        cpu.fit_symbol_readout(&inputs,&targets,4,0.1)?;
        parallel.train(&inputs,&targets,4,0.1)?;
        serial.train(&inputs,&targets,4,0.1)?;
    }
    let (a,_,_,_)=parallel.finish()?;
    let (b,_,_,_)=serial.finish()?;
    for ((&x,&y),&z) in a.weights.iter().zip(&b.weights).zip(&cpu.weights){
        assert!((x-y).abs()<0.0002 && (x-z).abs()<0.0002);
    }
    Ok(())
}

#[test]
fn factorized_projections_have_correct_gradient()->Result<()>{
    let mut n=Fabric::<32>::with_architecture(Config{initial:1,populations:1,growth_window:0,..Config::default()},
        Architecture{factorized:true,..Architecture::default()})?;
    let pairs=episode();let mut l=Trainer::<32>::default();let mut copy=n.clone();
    l.train(&mut copy,&mut n.state(),&pairs,0.01)?;
    let score=|n:&Fabric<32>|->Result<f64>{
        let mut state=n.state();let mut sum=0.;
        for &(a,b) in &pairs{
            n.observe(&mut state,a)?;let y=n.encode(b);
            for j in 0..D{sum+=0.5*f64::from(n.channels(&state)[j]-y[j]).powi(2);}
            for j in 0..32{sum+=0.5*f64::from(n.config.latent_weight)*f64::from(state.prediction[j]-y[j]).powi(2);}
        }Ok(sum)
    };
    for k in [Layout::<32>::BASE+3,Layout::<32>::BASE+128+3,Layout::<32>::BASE+1024+4]{
        let old=n.weights[k];let eps=0.003;
        n.weights[k]=old+eps;let plus=score(&n)?;
        n.weights[k]=old-eps;let minus=score(&n)?;n.weights[k]=old;
        let exact=f64::from(l.grad[k]);let numeric=(plus-minus)/f64::from(2.*eps);
        assert!((numeric-exact).abs()<0.004+0.004*exact.abs(),"{k}: {numeric} vs {exact}");
    }
    assert!(n.effective_parameter_count()<n.parameter_count());
    assert_eq!(n.recurrent_projection_parameters(),512);
    Ok(())
}
#[test]
fn binding_is_causal_and_resets()->Result<()>{
    let n=Network::with_architecture(Config::default(),Architecture{binding:true,..Architecture::default()})?;
    let mut state=n.state();
    n.observe(&mut state,Signal::Symbol(3))?;
    assert!(state.binding.iter().all(|&x|x==0.));
    n.observe(&mut state,Signal::Symbol(4))?;
    assert!(state.binding.iter().any(|&x|x!=0.));
    state.reset();
    assert!(state.binding.iter().all(|&x|x==0.));
    Ok(())
}
