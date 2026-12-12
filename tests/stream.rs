use std::{fs, process::Command};
use synthera::{substrate::Network, Result};
#[test]
fn mixed_stream_cli_trains_predicts_and_resumes() -> Result<()> {
    let root = std::env::temp_dir().join(format!(
        "stream-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    fs::create_dir(&root)?;
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_synthera-substrate"))
            .current_dir(&root)
            .args(args)
            .output()
    };
    let frame = format!("frame {}", ["0.25"; 16].join(" "));
    fs::write(
        root.join("train"),
        format!("symbol 1\n{frame}\nsymbol 2\n\nsymbol 4\nsymbol 7\n"),
    )?;
    fs::write(root.join("valid"), format!("symbol 9\n{frame}\n"))?;
    fs::write(root.join("bad"), "frame NaN\n")?;
    fs::write(root.join("overlap"), "symbol 4\nsymbol 7\n")?;
    for path in ["train", "overlap", "bad"] {
        assert!(!run(&["train-stream", "train", path, "x.synthera"])?
            .status
            .success());
        assert!(!root.join("x.synthera").exists());
    }
    let args = ["train-stream", "train", "valid", "x.synthera"];
    let out = run(&args)?;
    assert!(
        out.status.success(),
        "{:?}",
        String::from_utf8_lossy(&out.stderr)
    );
    let log = String::from_utf8(out.stdout)?;
    assert!(log.contains("validation_frames=1") && log.contains("validation_symbols=1"));
    assert!(!run(&args)?.status.success());
    let pred = run(&["predict-stream", "x.synthera", "valid"])?;
    assert!(pred.status.success() && String::from_utf8(pred.stdout)?.contains("frame="));
    assert!(
        run(&["train-stream", "train", "valid", "y.synthera", "x.synthera"])?
            .status
            .success()
    );
    assert_eq!(Network::load(&root.join("x.synthera"))?.trained_steps(), 5);
    assert_eq!(Network::load(&root.join("y.synthera"))?.trained_steps(), 10);
    fs::remove_dir_all(root)?;
    Ok(())
}
