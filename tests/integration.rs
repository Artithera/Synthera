use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;

use synthera::model::{Config, LazyModel, Model, START};
use synthera::train::{evaluate, generate, train, train_with_events, train_with_progress, TrainingEvent};

fn workspace(name: &str) -> PathBuf {
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
        .unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!(
        "synthera-tests-{name}-{}-{stamp}", std::process::id()
    ));
    fs::create_dir_all(&root).unwrap();
    root
}

fn small_config() -> Config {
    Config { groups: 4, active: 2, width: 8, chunk: 8, seed: 99 }
}

#[test]
fn v6_combined_pathways_momentum_resume_and_lazy_equivalence() {
    use synthera::train::{train_configured, Learning};
    let root=workspace("fabric");
    let input=root.join("train.txt");
    fs::write(&input,b"Light over the lake. The wave reached the shore. ".repeat(8)).unwrap();
    let mut original=Model::new(small_config()).unwrap();
    original.enable_pathways("scales,context,relay,refresh,selective,consolidate,recruit").unwrap();
    original.set_routing_interval(1).unwrap();
    let settings=Learning{credit:31,auxiliary:0.3,momentum:true};
    let fit=|m:&mut Model,n|train_configured(m,&input,n,0.04,settings,|_|Ok(())).unwrap();
    let mut whole=original.clone();
    fit(&mut whole,2);
    fit(&mut original,1);
    let path=root.join("partial.synthera");
    original.save(&path).unwrap();
    let mut resumed=Model::load(&path).unwrap();
    assert_eq!(resumed.pathways(),original.pathways());
    let mut lazy=LazyModel::load_for_inference(&path,None).unwrap();
    assert_eq!(lazy.checkpoint_version(),6);
    let mut a=lazy.session();
    let mut b=resumed.session();
    let mut input_byte=START;
    for byte in fs::read(&input).unwrap(){
        let p=resumed.predict(&mut b,input_byte);
        assert_eq!(p,lazy.predict(&mut a,input_byte).unwrap());
        assert!((p.iter().sum::<f32>()-1.).abs()<1e-5);
        a.observe(&p,byte);
        b.observe(&p,byte);
        input_byte=u16::from(byte);
    }
    drop(lazy);
    fit(&mut resumed,1);
    whole.save(&root.join("whole.synthera")).unwrap();
    resumed.save(&root.join("resumed.synthera")).unwrap();
    assert_eq!(fs::read(root.join("whole.synthera")).unwrap(),fs::read(root.join("resumed.synthera")).unwrap());
    let mut bytes=fs::read(&path).unwrap();
    bytes[48]=255;
    fs::write(root.join("conflict.synthera"),&bytes).unwrap();
    assert!(Model::load(&root.join("conflict.synthera")).err().unwrap().to_string().contains("choose electric, consolidate or trace"));
    bytes[50] |= 128; // Unknown flag above all implemented pathways.
    fs::write(root.join("invalid.synthera"),bytes).unwrap();
    assert!(Model::load(&root.join("invalid.synthera")).err().unwrap().to_string().contains("invalid SESF"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn memory_checkpoint_matches_lazy_generation_and_resumed_training() {
    let root = workspace("memory");
    let corpus = root.join("train.txt");
    let valid = root.join("validation.txt");
    fs::write(&corpus, b"Lan found the shell and kept the shell. ".repeat(9)).unwrap();
    fs::write(&valid, b"The owl returned to the oak tree.").unwrap();
    let mut model = Model::new(small_config()).unwrap();
    model.enable_memory();
    model.set_routing_interval(3).unwrap();
    let mut whole = model.clone();
    train(&mut whole, &corpus, 2, 0.04).unwrap();
    train(&mut model, &corpus, 1, 0.04).unwrap();
    let file = root.join("first.synthera");
    model.save(&file).unwrap();
    assert!(model.save(&file).is_err());
    let mut restored = Model::load(&file).unwrap();
    assert!(LazyModel::load_for_inference(&file, Some(1)).is_err());
    assert!(LazyModel::load_for_inference(&file, Some(5)).is_err());
    let mut lazy = LazyModel::load_for_inference(&file, None).unwrap();
    assert_eq!(lazy.checkpoint_version(), 5);
    assert_eq!(lazy.routing_interval(), 3);
    assert_eq!(lazy.parameter_count(), small_config().parameter_count() + 5);
    assert_eq!(evaluate(&mut restored, &valid).unwrap().bits_per_byte(),
               evaluate(&mut lazy, &valid).unwrap().bits_per_byte());
    let prompt = b"The silver owl flew home. ".repeat(13);
    let mut eager_state = model.session();
    let mut lazy_state = lazy.session();
    for input in std::iter::once(START).chain(prompt.iter().copied().map(u16::from)) {
        assert_eq!(model.predict(&mut eager_state, input), lazy.predict(&mut lazy_state, input).unwrap());
        assert!(lazy.resident_groups() <= 2);
    }
    let sample = generate(&mut lazy, &prompt, 64, 0.8, 42).unwrap();
    assert_eq!(sample, generate(&mut lazy, &prompt, 64, 0.8, 42).unwrap());
    let mut full = LazyModel::load_for_inference(&file, Some(4)).unwrap();
    assert_eq!(sample, generate(&mut full, &prompt, 64, 0.8, 42).unwrap());
    drop(full);
    train(&mut restored, &corpus, 1, 0.04).unwrap();
    whole.save(&root.join("whole.synthera")).unwrap();
    restored.save(&root.join("continued.synthera")).unwrap();
    assert_eq!(fs::read(root.join("whole.synthera")).unwrap(),
               fs::read(root.join("continued.synthera")).unwrap());
    drop(lazy);
    let mut bytes = fs::read(&file).unwrap();
    bytes[48] ^= 1; // First learned memory coefficient is checksummed.
    fs::write(root.join("invalid.synthera"), bytes).unwrap();
    assert!(Model::load(&root.join("invalid.synthera")).is_err());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn checkpoint_roundtrip_and_lazy_group_budget() {
    let root = workspace("checkpoint");
    let path = root.join("seed.synthera");
    let model = Model::new(small_config()).unwrap();
    let mut reference = model.session();
    let first = model.predict(&mut reference, START);
    model.save(&path).unwrap();
    assert!(model.save(&path).is_err());
    let loaded = Model::load(&path).unwrap();
    assert_eq!(loaded.config, model.config);
    assert_eq!(loaded.config.parameter_count(),
        256 + (257 * 4) + 4 * 8 * (257 + 256 + 8));
    let mut restored = loaded.session();
    let second = loaded.predict(&mut restored, START);
    for i in 0..256 { assert!((first[i] - second[i]).abs() < 1e-7); }

    let mut lazy = LazyModel::load(&path, 2).unwrap();
    let mut session = lazy.session();
    for b in 0..80 {
        let a = loaded.predict(&mut restored, b);
        let b = lazy.predict(&mut session, b).unwrap();
        assert!(lazy.resident_groups() <= 2);
        assert!(b.iter().all(|x| x.is_finite()));
        assert!((b.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        let _ = a;
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn train_eval_save_resume_generate() {
    let root = workspace("training");
    let train_path = root.join("train.txt");
    let valid_path = root.join("valid.txt");
    let sample = b"abracadabra abracadabra abracadabra. ";
    fs::write(&train_path, sample.repeat(8)).unwrap();
    fs::write(&valid_path, sample.repeat(3)).unwrap();
    let mut model = Model::new(small_config()).unwrap();
    let before = evaluate(&mut model, &valid_path).unwrap();
    let trained = train(&mut model, &train_path, 12, 0.15).unwrap();
    assert_eq!(trained.bytes, (sample.len() * 8 * 12) as u64);
    let after = evaluate(&mut model, &valid_path).unwrap();
    assert!(after.bits_per_byte() < before.bits_per_byte(),
        "training failed to reduce held-out loss: {} -> {}",
        before.bits_per_byte(), after.bits_per_byte());
    let checkpoint = root.join("trained.synthera");
    model.save(&checkpoint).unwrap();
    let mut resumed = Model::load(&checkpoint).unwrap();
    assert_eq!(resumed.trained_bytes, trained.bytes);
    train(&mut resumed, &train_path, 1, 0.05).unwrap();
    assert!(resumed.trained_bytes > model.trained_bytes);
    let next = root.join("continued.synthera");
    resumed.save(&next).unwrap();
    let mut lazy = LazyModel::load(&next, 2).unwrap();
    let text = generate(&mut lazy, b"abra", 64, 0.8, 123).unwrap();
    assert_eq!(text.len(), 64);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn corruption_is_detected() {
    let root = workspace("integrity");
    let path = root.join("tampered.synthera");
    Model::new(small_config()).unwrap().save(&path).unwrap();
    let mut stream = OpenOptions::new().append(true).open(&path).unwrap();
    stream.write_all(&[1]).unwrap();
    drop(stream);
    assert!(Model::load(&path).is_err());
    assert!(LazyModel::load(&path, 2).is_err());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn corpus_directory_streaming_and_stability() {
    let root = workspace("corpus");
    let texts = root.join("nested");
    fs::create_dir_all(&texts).unwrap();
    let mut a = File::create(root.join("a.txt")).unwrap();
    a.write_all(b"Hello, sparse recurrence!").unwrap();
    fs::write(texts.join("b.txt"), b"Trainable chemical and protein traces.").unwrap();
    let mut model = Model::new(small_config()).unwrap();
    let result = train(&mut model, &root, 1, 0.02).unwrap();
    assert_eq!(result.bytes, 25 + 38);
    assert!(result.bits_per_byte().is_finite());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn verbose_training_events_are_consistent() {
    let root = workspace("events");
    let corpus = root.join("small.txt");
    fs::write(&corpus, b"abc abc abc abc").unwrap();
    let mut model = Model::new(small_config()).unwrap();
    let mut starts = 0;
    let mut epochs = Vec::new();
    let mut finishes = 0;
    let stats = train_with_events(&mut model, &corpus, 3, 0.04, |event| {
        match event {
            TrainingEvent::Started(plan) => {
                starts += 1;
                assert_eq!(plan.files, 1);
                assert_eq!(plan.bytes_per_epoch, 15);
                assert_eq!(plan.total_bytes, 45);
                assert!(plan.summary().contains("parameters="));
            }
            TrainingEvent::Progress(snapshot) => {
                assert_eq!(snapshot.bytes % 1024, 0);
            }
            TrainingEvent::EpochCompleted(snapshot) => {
                assert_eq!(snapshot.epoch_bytes, 15);
                assert_eq!(snapshot.bytes, snapshot.epoch as u64 * 15);
                assert_eq!(snapshot.epoch_metrics.bytes, 15);
                assert!(snapshot.optimizer_steps > 0);
                assert!(snapshot.average_gradient_norm.is_finite());
                assert!(snapshot.summary().contains("gradient avg/max"));
                epochs.push(snapshot.epoch);
            }
            TrainingEvent::Finished(snapshot) => {
                finishes += 1;
                assert_eq!(snapshot.bytes, snapshot.total_bytes);
                assert_eq!(snapshot.trained_bytes, 45);
            }
        }
        Ok(())
    }).unwrap();
    assert_eq!(starts, 1);
    assert_eq!(epochs, [1, 2, 3]);
    assert_eq!(finishes, 1);
    assert_eq!(stats.bytes, 45);
    assert!(stats.perplexity().is_finite());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn training_callbacks_keep_four_kib_cancellation() {
    let root = workspace("cancel");
    let corpus = root.join("large.txt");
    fs::write(&corpus, vec![b'x'; 4100]).unwrap();
    let mut model = Model::new(Config {
        groups: 1, active: 1, width: 1, chunk: 8, seed: 5,
    }).unwrap();
    let result = train_with_progress(&mut model, &corpus, 2, 0.01, |done, total| {
        assert_eq!(total, 8200);
        if done == 4096 { Err("stop".into()) } else { Ok(()) }
    });
    assert!(result.is_err());
    assert_eq!(model.trained_bytes, 4096);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn session_plasticity_eval_scores_before_observe_and_resets_between_files() {
    use synthera::train::{evaluate_session_plasticity, Metrics};

    let root = workspace("session-plasticity-eval");
    let corpus = root.join("validation");
    fs::create_dir(&corpus).unwrap();
    let data = b"held-out bytes with repeated held-out bytes";
    fs::write(corpus.join("a.txt"), data).unwrap();
    fs::write(corpus.join("b.txt"), data).unwrap();

    let checkpoint = root.join("seed.synthera");
    Model::new(small_config()).unwrap().save(&checkpoint).unwrap();
    let mut model = LazyModel::load(&checkpoint, 2).unwrap();
    let frozen_before = evaluate(&mut model, &corpus).unwrap();
    let adaptive = evaluate_session_plasticity(&mut model, &corpus).unwrap();
    let frozen_after = evaluate(&mut model, &corpus).unwrap();

    let mut expected = Metrics::default();
    for _ in 0..2 {
        let mut session = model.session();
        session.enable_plasticity();
        let mut input = START;
        for &byte in data {
            let probabilities = model.predict(&mut session, input).unwrap();
            expected.record(&probabilities, byte);
            session.observe(&probabilities, byte);
            input = u16::from(byte);
        }
    }
    assert_eq!(adaptive.bytes, (data.len() * 2) as u64);
    assert_eq!(
        adaptive.negative_log_likelihood,
        expected.negative_log_likelihood
    );
    assert_ne!(
        adaptive.negative_log_likelihood,
        frozen_before.negative_log_likelihood
    );
    assert_eq!(
        frozen_after.negative_log_likelihood,
        frozen_before.negative_log_likelihood
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn distinct_routing_interval_survives_save_load_and_resume() {
    let root = workspace("routing-interval");
    let legacy = root.join("legacy.synthera");
    let separated = root.join("separate.synthera");
    let corrupt = root.join("invalid-interval.synthera");
    let resumed = root.join("resumed.synthera");
    let corpus = root.join("train.txt");
    let mut model = Model::new(small_config()).unwrap();
    model.set_routing_interval(model.config.chunk).unwrap();
    model.save(&legacy).unwrap();
    let legacy_bytes = fs::read(&legacy).unwrap();
    assert_eq!(&legacy_bytes[..8], b"SYNTHR03");
    assert_eq!(Model::load(&legacy).unwrap().routing_interval(), 8);
    assert!(model.set_routing_interval(0).is_err());
    assert!(model.set_routing_interval(4097).is_err());
    model.set_routing_interval(1).unwrap();
    model.save(&separated).unwrap();
    let separated_bytes = fs::read(&separated).unwrap();
    assert_eq!(&separated_bytes[..8], b"SYNTHR04");
    assert_eq!(separated_bytes.len(), legacy_bytes.len() + 4);
    assert_eq!(&separated_bytes[44..48], &1u32.to_le_bytes());
    let mut invalid = separated_bytes;
    invalid[44..48].copy_from_slice(&0u32.to_le_bytes());
    fs::write(&corrupt, invalid).unwrap();
    assert!(Model::load(&corrupt).is_err());

    let mut eager = Model::load(&separated).unwrap();
    let mut lazy = LazyModel::load(&separated, 2).unwrap();
    assert_eq!(eager.config.chunk, 8);
    assert_eq!(lazy.config.chunk, 8);
    assert_eq!(eager.routing_interval(), 1);
    assert_eq!(lazy.routing_interval(), 1);
    assert_eq!(lazy.checkpoint_version(), 4);
    let mut eager_session = eager.session();
    let mut lazy_session = lazy.session();
    let mut legacy_session = model.session();
    let mut changed_before_boundary = false;
    for input in std::iter::once(START).chain(0..u16::from(u8::MAX)) {
        let expected = model.predict(&mut legacy_session, input);
        let ep = eager.predict(&mut eager_session, input);
        let lp = lazy.predict(&mut lazy_session, input).unwrap();
        assert_eq!(expected.map(f32::to_bits), ep.map(f32::to_bits));
        assert_eq!(ep.map(f32::to_bits), lp.map(f32::to_bits));
        assert_eq!(eager_session.active_groups(), lazy_session.active_groups());
        assert!(lazy.resident_groups() <= 2);
    }
    let prior = Model::load(&legacy).unwrap();
    let mut prior_session = prior.session();
    let mut fast_session = eager.session();
    for input in std::iter::once(START).chain(0..7) {
        prior.predict(&mut prior_session, input);
        eager.predict(&mut fast_session, input);
        changed_before_boundary |= prior_session.active_groups() != fast_session.active_groups();
    }
    assert!(changed_before_boundary);

    fs::write(&corpus, b"routing cadence survives another training epoch.").unwrap();
    train(&mut eager, &corpus, 1, 0.04).unwrap();
    eager.save(&resumed).unwrap();
    let continuation = Model::load(&resumed).unwrap();
    assert_eq!(continuation.routing_interval(), 1);
    assert_eq!(continuation.config.chunk, 8);
    assert!(continuation.trained_bytes > 0);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn direct_trace_checkpoint_and_temporal_initialization() {
    use synthera::model::OnlineUpdate;
    let root = workspace("direct-trace");
    let corpus = root.join("train.txt");
    let path = root.join("trace.synthera");
    fs::write(&corpus, b"One bird flew east. Another bird flew west. ".repeat(8)).unwrap();
    let mut model = Model::new(small_config()).unwrap();
    model.initialize_temporal_bands().unwrap();
    model.enable_pathways("trace").unwrap();
    model.set_routing_interval(1).unwrap();
    assert!(!model.has_memory());
    assert_eq!(model.parameter_count(), small_config().parameter_count() + 16);
    train(&mut model, &corpus, 1, 0.04).unwrap();
    assert!(model.initialize_temporal_bands().is_err());
    model.save(&path).unwrap();
    let mut restored = Model::load(&path).unwrap();
    let mut lazy = LazyModel::load(&path, 2).unwrap();
    assert_eq!(restored.pathways(), "trace");
    assert_eq!(lazy.checkpoint_version(), 6);
    let (mut a, mut b, mut c) = (model.session(), restored.session(), lazy.session());
    let mut input = START;
    for byte in fs::read(&corpus).unwrap() {
        let p = model.predict(&mut a, input);
        assert_eq!(p, restored.predict(&mut b, input));
        assert_eq!(p, lazy.predict(&mut c, input).unwrap());
        assert!(lazy.resident_groups() <= 2);
        for state in [&mut a, &mut b, &mut c] { state.observe(&p, byte); }
        input = u16::from(byte);
    }
    assert_eq!(a.retrieval_count(), 0);
    let mut state = restored.session();
    assert!(restored.adapt_step(&mut state, START, b'a', 0.01).is_err());
    restored.adapt_step_with_update(&mut state, START, b'a', 0.01, OnlineUpdate::ReadoutOnly).unwrap();
    drop(lazy);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn mesh_rewiring_checkpoint_and_lazy_prediction() {
    use synthera::train::{train_configured, Learning};
    let root = workspace("mesh");
    let corpus = root.join("train.txt");
    let path = root.join("mesh.synthera");
    fs::write(&corpus, b"Blue birds fly east. Red birds fly west. ".repeat(120)).unwrap();
    let mut model = Model::new(small_config()).unwrap();
    assert!(model.enable_pathways("rewire").is_err());
    model.enable_pathways("electric,mesh,bind,rewire").unwrap();
    assert!(!model.has_memory());
    model.set_routing_interval(1).unwrap();
    train_configured(&mut model, &corpus, 1, 0.04,
        Learning { credit: 128, auxiliary: 0.0, momentum: true }, |_| Ok(())).unwrap();
    model.save(&path).unwrap();
    let eager = Model::load(&path).unwrap();
    let mut lazy = LazyModel::load(&path, 2).unwrap();
    assert_eq!(eager.pathways(), "electric,mesh,bind,rewire");
    let (mut a, mut b) = (eager.session(), lazy.session());
    let mut input = START;
    for byte in b"New birds fly together." {
        let p = eager.predict(&mut a, input);
        assert_eq!(p, lazy.predict(&mut b, input).unwrap());
        assert!(lazy.resident_groups() <= 2);
        a.observe(&p, *byte);
        b.observe(&p, *byte);
        input = u16::from(*byte);
    }
    drop(lazy);
    fs::remove_dir_all(root).unwrap();
}
