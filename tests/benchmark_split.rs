use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct Fixture(PathBuf);

impl Fixture {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "synthera-benchmark-split-{}-{name}",
            std::process::id()
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn benchmark(&self, train: &Path, heldout: &Path) -> Output {
        self.run_benchmark(train, heldout, false)
    }

    fn run_benchmark(&self, train: &Path, heldout: &Path, check_passages: bool) -> Output {
        Command::new(env!("CARGO_BIN_EXE_synthera"))
            .args(["benchmark", "--train"])
            .arg(train)
            .arg("--eval")
            .arg(heldout)
            .args([
                "--groups", "4", "--active", "2", "--width", "8", "--chunk", "8", "--epochs", "1",
                "--out",
            ])
            .arg(self.0.join("benchmark.csv"))
            .args(check_passages.then_some("--check-passages"))
            .output()
            .unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn copied_or_nested_evaluation_files_fail_before_training() {
    let fixture = Fixture::new("overlap");
    let train = fixture.0.join("train");
    let heldout = fixture.0.join("heldout/nested");
    fs::create_dir(&train).unwrap();
    fs::create_dir_all(&heldout).unwrap();
    fs::write(train.join("fit.txt"), b"training bytes").unwrap();
    fs::copy(train.join("fit.txt"), heldout.join("renamed.txt")).unwrap();

    for (train, heldout) in [
        (train.as_path(), heldout.parent().unwrap()),
        (fixture.0.as_path(), heldout.as_path()),
    ] {
        let out = fixture.benchmark(train, heldout);
        assert!(!out.status.success(), "{out:?}");
        assert!(out.stdout.is_empty(), "{out:?}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("benchmark split overlap"),
            "{out:?}"
        );
        assert!(!fixture.0.join("benchmark.csv").exists());
    }
}

#[test]
fn equally_sized_distinct_files_are_scored() {
    let fixture = Fixture::new("distinct");
    let train = fixture.0.join("train");
    let heldout = fixture.0.join("heldout");
    fs::create_dir(&train).unwrap();
    fs::create_dir(&heldout).unwrap();
    fs::write(train.join("fit.txt"), b"aaaa").unwrap();
    fs::write(heldout.join("test.txt"), b"bbbb").unwrap();
    fs::write(train.join("empty"), b"").unwrap();
    fs::write(heldout.join("empty"), b"").unwrap();

    let out = fixture.benchmark(&train, &heldout);
    assert!(out.status.success(), "{out:?}");
    let csv = fs::read_to_string(fixture.0.join("benchmark.csv")).unwrap();
    let rows: Vec<_> = csv.lines().skip(1).collect();
    assert_eq!(rows.len(), 2, "{csv}");
    for (row, model) in rows.iter().zip(["sesf_sparse", "sesf_all_groups"]) {
        let fields: Vec<_> = row.split(',').collect();
        assert_eq!(fields[0], model);
        assert_eq!(fields[5], "4");
        assert_eq!(fields[8], "4");
        assert!(fields[9].parse::<f64>().unwrap().is_finite());
    }
}

#[test]
fn passage_audit_rejects_a_shifted_copy_across_a_read_boundary() {
    let fixture = Fixture::new("passage");
    let train = fixture.0.join("train");
    let heldout = fixture.0.join("heldout");
    fs::create_dir(&train).unwrap();
    fs::create_dir(&heldout).unwrap();
    // Exactly the minimum guaranteed-length overlap, with one leading
    // byte in held-out: its first sample is not contained in the overlap.
    let mut pattern = vec![0; 1023];
    let mut state = 1_u32;
    for byte in &mut pattern {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *byte = (state >> 24) as u8;
    }
    let mut input = vec![0; 32 * 1024 - 650];
    input.extend(&pattern);
    input.extend([0; 32]);
    let mut test = vec![9];
    test.extend(&pattern);
    fs::write(train.join("fit"), input).unwrap();
    fs::write(heldout.join("test"), test).unwrap();

    let out = fixture.run_benchmark(&train, &heldout, true);
    assert!(!out.status.success(), "{out:?}");
    assert!(out.stdout.is_empty(), "{out:?}");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("at byte 32629"), "{err}");
    assert!(
        err.contains("at byte 512 share a 512-byte passage"),
        "{err}"
    );
    assert!(!fixture.0.join("benchmark.csv").exists());
}

#[test]
fn passage_audit_accepts_distinct_long_enough_files() {
    let fixture = Fixture::new("passage-distinct");
    let train = fixture.0.join("train");
    let heldout = fixture.0.join("heldout");
    fs::create_dir(&train).unwrap();
    fs::create_dir(&heldout).unwrap();
    fs::write(train.join("fit"), [b'a'; 512]).unwrap();
    fs::write(heldout.join("test"), [b'b'; 512]).unwrap();
    let out = fixture.run_benchmark(&train, &heldout, true);
    assert!(out.status.success(), "{out:?}");
    assert!(fixture.0.join("benchmark.csv").exists());
}
