//! Compare a frozen model's full session with periodic or one-time session resets.

use std::{env, fs::File, io::Read, path::PathBuf};
use synthera::{model::START, LazyModel, Metrics, Result, Session};

const RESET_EVERY: [u64; 4] = [0, 1, 32, 256];

fn score(mut text: impl Read, model: &mut LazyModel, once: bool) -> Result<[Metrics; 4]> {
    let mut sessions: [Session; 4] = std::array::from_fn(|_| model.session());
    let mut scores: [Metrics; 4] = std::array::from_fn(|_| Metrics::default());
    let mut input = START;
    let mut buffer = [0u8; 8192];
    loop {
        let n = match text.read(&mut buffer) {
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if n == 0 {
            break;
        }
        for &target in &buffer[..n] {
            for ((session, metrics), every) in sessions.iter_mut().zip(&mut scores).zip(RESET_EVERY)
            {
                let reset = if once {
                    every != 0 && metrics.bytes == every
                } else {
                    every != 0 && metrics.bytes != 0 && metrics.bytes % every == 0
                };
                if reset {
                    *session = model.session();
                }
                // The previous observed byte is still supplied as input at
                // a reset. START is used only at the actual file boundary.
                let p = model.predict(session, input)?;
                metrics.record(&p, target);
                session.observe(&p, target);
            }
            input = u16::from(target);
        }
    }
    if scores[0].bytes == 0 {
        return Err("test input is empty".into());
    }
    Ok(scores)
}

fn main() -> Result<()> {
    let usage = "usage: context_reset [--once] <model.synthera> <test-file> [...]";
    let mut args = env::args_os().skip(1).map(PathBuf::from);
    let first = args.next().ok_or(usage)?;
    let once = first.as_os_str() == "--once";
    let checkpoint = if once {
        args.next().ok_or(usage)?
    } else {
        first
    };
    let paths: Vec<_> = args.collect();
    if paths.is_empty() {
        return Err(usage.into());
    }

    let probe = LazyModel::load(&checkpoint, 1)?;
    let mut model = LazyModel::load(&checkpoint, probe.config.active)?;
    for path in paths {
        let scores = score(File::open(&path)?, &mut model, once)?;
        let label = if once { "reset_after" } else { "reset_every" };
        for (every, stats) in RESET_EVERY.into_iter().zip(scores) {
            println!(
                "{label}={every} bytes={} bpb={:.6} accuracy={:.4} file={}",
                stats.bytes,
                stats.bits_per_byte(),
                stats.accuracy(),
                path.display()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use synthera::{Config, Model};

    #[test]
    fn periodic_and_single_resets_agree_with_direct_scoring() {
        let model = Model::new(Config {
            groups: 2,
            active: 1,
            width: 8,
            chunk: 32,
            seed: 73,
        })
        .unwrap();
        let path = env::temp_dir().join(format!(
            "synthera-context-reset-test-{}.synthera",
            std::process::id()
        ));
        model.save(&path).unwrap();
        let mut lazy = LazyModel::load(&path, 1).unwrap();

        let text = b"Previous input still crosses reset boundaries.".repeat(7);
        for once in [false, true] {
            let scores = score(&text[..], &mut lazy, once).unwrap();
            for (every, actual) in RESET_EVERY.into_iter().zip(scores) {
                let mut input = START;
                let mut state = model.session();
                let mut expected = Metrics::default();
                for (prefix, &target) in text.iter().enumerate() {
                    let reset_count = if every == 0 { 0 } else { prefix as u64 / every };
                    if reset_count != 0
                        && prefix as u64 == reset_count * every
                        && (!once || reset_count == 1)
                    {
                        state = model.session();
                    }
                    let p = model.predict(&mut state, input);
                    expected.record(&p, target);
                    state.observe(&p, target);
                    input = u16::from(target);
                }
                assert_eq!(actual.bytes, expected.bytes);
                assert_eq!(actual.correct, expected.correct);
                assert_eq!(
                    actual.negative_log_likelihood,
                    expected.negative_log_likelihood
                );
            }
        }
        assert!(score(&b""[..], &mut lazy, false).is_err());
        drop(lazy);
        std::fs::remove_file(path).unwrap();
    }
}
