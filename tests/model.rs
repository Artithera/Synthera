use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use synthera::model::{workflow, Architecture, Config, Model};
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "synthera-foundation-{}-{}", std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn path(&self, name: &str) -> PathBuf { self.0.join(name) }
}
impl Drop for Temp {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
}
fn small() -> Config {
    Config { architecture: Architecture::Pulse, width: 16, groups: 1,
        slots: 0, rate: 0.002, seed: 101 }
}
fn train_data() -> Vec<u8> {
    b"abcabcabcabcabcabc\n".repeat(16)
}

#[test]
fn independent_sessions_and_checkpoint_roundtrip_are_identical() {
    let tmp = Temp::new();
    let mut m = Model::create(small()).unwrap();
    assert_eq!(m.trained_bytes(), 0);
    let bytes = train_data();
    let result = m.train(bytes.as_slice()).unwrap();
    assert_eq!(result.bytes, bytes.len() as u64);
    assert!(result.bpb().is_finite());
    let score = m.evaluate(bytes.as_slice()).unwrap();
    assert!(score.bpb().is_finite());
    let mut initial_session = m.session();
    let before = m.generate(&mut initial_session, b"abca", 64, 0.7, 72).unwrap();
    let a = tmp.path("first.synthera");
    m.save(&a).unwrap();
    assert!(a.is_file());
    assert!(std::fs::metadata(&a).unwrap().len() > 4096);
    let mut loaded = Model::load(&a).unwrap();
    assert_eq!(loaded.trained_bytes(), bytes.len() as u64);
    assert_eq!(loaded.parameters(), m.parameters());
    let mut loaded_session = loaded.session();
    let after = loaded.generate(&mut loaded_session, b"abca", 64, 0.7, 72).unwrap();
    assert_eq!(before, after);
    let s1 = loaded.session();
    let s2 = loaded.session();
    assert_eq!(loaded.probabilities(&s1).unwrap(), loaded.probabilities(&s2).unwrap());
    assert!(loaded.train(bytes.as_slice()).is_err());
    assert!(loaded.save(&tmp.path("readonly.synthera")).is_err());
    assert!(m.save(&a).is_err());
}

#[test]
fn resume_training_produces_a_new_self_contained_artifact() {
    let tmp = Temp::new();
    let a = tmp.path("one.synthera");
    let b = tmp.path("two.synthera");
    let data = train_data();
    let mut first = Model::create(small()).unwrap();
    first.train(data.as_slice()).unwrap();
    first.save(&a).unwrap();
    let original_bytes = std::fs::read(&a).unwrap();
    let mut resumed = Model::resume(&a).unwrap();
    resumed.reset_document();
    resumed.train(data.as_slice()).unwrap();
    resumed.save(&b).unwrap();
    let second = Model::load(&b).unwrap();
    assert_eq!(second.trained_bytes(), (2 * data.len()) as u64);
    assert_eq!(Model::load(&a).unwrap().trained_bytes(), data.len() as u64);
    assert_eq!(std::fs::read(&a).unwrap(), original_bytes);
}

#[test]
fn streaming_corpus_resets_documents_and_keeps_evaluation_frozen() {
    let tmp = Temp::new();
    let corpus = tmp.path("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    std::fs::write(corpus.join("b.txt"), b"xyzxyz").unwrap();
    std::fs::write(corpus.join("a.md"), b"abcabcabc").unwrap();
    std::fs::write(corpus.join("ignored.bin"), b"ignore").unwrap();
    let found = workflow::files(&corpus).unwrap();
    assert_eq!(found.len(), 2);
    assert!(found[0].ends_with("a.md"));
    let mut m = Model::create(small()).unwrap();
    let train = workflow::train_corpus(&mut m, &corpus, 2, false, |_, _, _| {}).unwrap();
    assert_eq!(train.bytes, 30);
    let trained = m.trained_bytes();
    let updates = m.updates();
    let eval1 = workflow::evaluate(&mut m, &corpus).unwrap();
    let eval2 = workflow::evaluate(&mut m, &corpus).unwrap();
    assert_eq!(eval1.bytes, 15);
    assert_eq!(eval1.bits, eval2.bits);
    assert_eq!(m.trained_bytes(), trained);
    assert_eq!(m.updates(), updates);
}

#[test]
fn dense_control_and_optional_memory_are_supported() {
    let corpus = train_data();
    let mut config = small();
    config.architecture = Architecture::Dense;
    let mut dense = Model::create(config).unwrap();
    dense.train(corpus.as_slice()).unwrap();
    assert!(dense.evaluate(corpus.as_slice()).unwrap().bpb().is_finite());
    config.architecture = Architecture::Counts;
    assert!(Model::create(config).is_err());
    config.slots = 1024;
    let mut counts = Model::create(config).unwrap();
    counts.train(corpus.as_slice()).unwrap();
    assert!(counts.evaluate(corpus.as_slice()).unwrap().bpb().is_finite());
    assert_eq!(counts.parameters(), 0);
}

#[test]
fn cli_initializes_trains_evaluates_and_generates() {
    let tmp = Temp::new();
    let raw = tmp.path("input.txt");
    std::fs::write(&raw, train_data()).unwrap();
    let seed = tmp.path("seed.synthera");
    let trained = tmp.path("trained.synthera");
    let exe = env!("CARGO_BIN_EXE_synthera");
    let invoke = |args: &[&str]| {
        let out = std::process::Command::new(exe).args(args).output().unwrap();
        assert!(out.status.success(),
            "stderr: {}\nstdout: {}", String::from_utf8_lossy(&out.stderr),
            String::from_utf8_lossy(&out.stdout));
        out.stdout
    };
    invoke(&["init", "--out", seed.to_str().unwrap(), "--width", "16", "--groups", "1"]);
    invoke(&["train", "--model", seed.to_str().unwrap(),
        "--data", raw.to_str().unwrap(), "--out", trained.to_str().unwrap()]);
    let eval = invoke(&["eval", "--model", trained.to_str().unwrap(),
        "--data", raw.to_str().unwrap()]);
    assert!(String::from_utf8_lossy(&eval).contains("bits/byte"));
    let output = invoke(&["generate", "--model", trained.to_str().unwrap(),
        "--prompt", "abc", "--bytes", "10", "--raw"]);
    assert_eq!(output.len(), 10);
    assert_eq!(Model::load(&trained).unwrap().trained_bytes(), train_data().len() as u64);
    let denied = std::process::Command::new(exe).args([
        "init", "--out", seed.to_str().unwrap()
    ]).output().unwrap();
    assert!(!denied.status.success());
}

#[test]
fn incompatible_or_invalid_files_are_rejected() {
    let tmp = Temp::new();
    let bad = tmp.path("invalid.synthera");
    std::fs::write(&bad, b"not a model").unwrap();
    assert!(Model::load(&bad).is_err());
    let mut model = Model::create(small()).unwrap();
    assert!(model.save(Path::new(&tmp.path("wrong.bin"))).is_err());
    let mut invalid = small();
    invalid.width = 7;
    assert!(Model::create(invalid).is_err());
}
