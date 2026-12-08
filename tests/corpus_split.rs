use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "synthera-corpus-split-{}-{name}",
            std::process::id()
        ));
        assert!(!dir.exists());
        Self(dir)
    }

    fn corpus(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_synthera"))
            .args(["corpus", "--data"])
            .arg(&self.0)
            .args(args)
            .output()
            .unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if self.0.exists() {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
}

#[test]
fn heldout_selection_uses_only_its_cached_file() {
    let root = Scratch::new("cached");
    let mut manifest = String::from("# path\tsource\tbytes\tsha256\tlimit_bytes\n");
    for (split, source, bytes) in [
        ("train", "train", b"train bytes".as_slice()),
        ("test", "test", b"test bytes".as_slice()),
        ("validation", "valid", b"validation bytes".as_slice()),
    ] {
        fs::create_dir_all(root.0.join(split)).unwrap();
        let basename = format!("{split}/wikitext2.txt");
        let path = root.0.join(&basename);
        fs::write(&path, bytes).unwrap();
        let hash = synthera::hash::file(&path).unwrap();
        manifest.push_str(&format!(
            "{basename}\thttps://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/{source}.txt\t{}\t{hash}\tfull\n",
            bytes.len()
        ));
    }
    let manifest_path = root.0.join("manifest.tsv");
    fs::write(&manifest_path, &manifest).unwrap();
    // All files are valid local fixtures so even a regression selecting
    // the other splits would not need to contact the network.
    for split in ["validation", "test"] {
        let out = root.corpus(&["--dataset", "wikitext2", "--split", split]);
        assert!(out.status.success(), "{out:?}");
        let out = String::from_utf8(out.stdout).unwrap();
        let verified: Vec<_> = out
            .lines()
            .filter(|line| line.starts_with("Verified cached file: "))
            .collect();
        assert_eq!(verified.len(), 1, "{out}");
        assert!(
            verified[0].starts_with(&format!("Verified cached file: {split}/wikitext2.txt ")),
            "{out}"
        );
        assert!(!out.contains("Downloading"), "{out}");
    }
    assert_eq!(fs::read_to_string(manifest_path).unwrap(), manifest);
}

#[test]
fn invalid_heldout_requests_fail_before_any_filesystem_or_download_work() {
    let root = Scratch::new("rejected");
    for (args, expected) in [
        (&["--split"][..], "missing --split"),
        (&["--verify-only"], "--verify-only requires --split"),
        (&["--split", "train"], "--split must be validation or test"),
        (
            &["--split", "test", "--split", "validation"],
            "use --split at most once",
        ),
        (
            &["--split", "test", "--max-train-mib", "1"],
            "--max-train-mib cannot be combined",
        ),
        (
            &["--dataset", "tinystories", "--split", "test"],
            "dataset tinystories has no test split",
        ),
    ] {
        let out = root.corpus(args);
        assert!(!out.status.success(), "{out:?}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains(expected),
            "{out:?}"
        );
        assert!(out.stdout.is_empty(), "{out:?}");
        assert!(!root.0.exists());
    }
}

#[test]
fn offline_verification_checks_transfer_integrity_without_repairing() {
    const SOURCE: &str = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt";
    let root = Scratch::new("offline");
    let args = ["--dataset", "wikitext2", "--split", "test", "--verify-only"];
    let verify = |expected: Option<&str>| {
        let out = root.corpus(&args);
        assert!(!String::from_utf8_lossy(&out.stdout).contains("Downloading"));
        if let Some(message) = expected {
            assert!(!out.status.success(), "{out:?}");
            assert!(
                String::from_utf8_lossy(&out.stderr).contains(message),
                "{out:?}"
            );
        } else {
            assert!(out.status.success(), "{out:?}");
            assert!(String::from_utf8_lossy(&out.stdout)
                .contains("Verified cached file: test/wikitext2.txt"));
        }
    };

    verify(Some("missing manifest entry"));
    assert!(!root.0.exists());
    fs::create_dir_all(root.0.join("test")).unwrap();
    let file = root.0.join("test/wikitext2.txt");
    let manifest = root.0.join("manifest.tsv");
    fs::write(&file, b"test bytes").unwrap();
    let hash = synthera::hash::file(&file).unwrap();
    for (bytes, row, expected) in [
        (Some("test bytes"), (SOURCE, 10, "full"), None),
        (
            Some("fork bytes"),
            (SOURCE, 10, "full"),
            Some("SHA-256 mismatch"),
        ),
        (
            Some("short"),
            (SOURCE, 10, "full"),
            Some("byte length mismatch"),
        ),
        (None, (SOURCE, 10, "full"), Some("missing corpus file")),
        (
            Some("test bytes"),
            ("https://example.com/test.txt", 10, "full"),
            Some("source or download limit mismatch"),
        ),
        (
            Some("test bytes"),
            (SOURCE, 10, "10"),
            Some("source or download limit mismatch"),
        ),
    ] {
        if let Some(bytes) = bytes {
            fs::write(&file, bytes).unwrap();
        } else {
            fs::remove_file(&file).unwrap();
        }
        let (url, length, limit) = row;
        let record = format!("# path\tsource\tbytes\tsha256\tlimit_bytes\ntest/wikitext2.txt\t{url}\t{length}\t{hash}\t{limit}\n");
        fs::write(&manifest, &record).unwrap();
        verify(expected);
        assert_eq!(fs::read_to_string(&manifest).unwrap(), record);
        assert_eq!(fs::read_to_string(&file).ok().as_deref(), bytes);
        assert_eq!(fs::read_dir(&root.0).unwrap().count(), 2);
        assert_eq!(
            fs::read_dir(root.0.join("test")).unwrap().count(),
            usize::from(bytes.is_some())
        );
    }
}
