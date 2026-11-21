use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;

use synthera::model::{Config, LazyModel, Model, START};
use synthera::train::{evaluate, generate, train};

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
