//! Measure realized group exposure on a frozen, teacher-forced byte stream.

use std::{env, fs::File, io::Read};
use synthera::{model::START, Metrics, Model, Result};

fn score(mut stream: impl Read, model: &Model) -> Result<(Metrics, Vec<u64>)> {
    let mut session = model.session();
    let mut counts = vec![0; model.config.groups];
    let mut metrics = Metrics::default();
    let mut input = START;
    let mut buf = [0u8; 8192];
    loop {
        let n = match stream.read(&mut buf) {
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if n == 0 {
            break;
        }
        for &target in &buf[..n] {
            let p = model.predict(&mut session, input);
            // Count actual processed bytes, not just routing ticks. This
            // also gives a partial final chunk its correct weight.
            for &id in session.active_groups() {
                counts[id] += 1;
            }
            metrics.record(&p, target);
            session.observe(&p, target);
            input = u16::from(target);
        }
    }
    if metrics.bytes == 0 {
        return Err("test input is empty".into());
    }
    Ok((metrics, counts))
}

fn main() -> Result<()> {
    let usage = "usage: route_usage <model.synthera> <test-file> [--route-every <bytes>]";
    let mut args = env::args_os().skip(1);
    let checkpoint = args.next().ok_or(usage)?;
    let path = args.next().ok_or(usage)?;
    let interval = match args.next() {
        None => None,
        Some(flag) if flag == "--route-every" => {
            let number = args.next().ok_or(usage)?;
            Some(
                number
                    .to_str()
                    .ok_or("routing interval must be an integer")?
                    .parse::<usize>()?,
            )
        }
        Some(_) => return Err(usage.into()),
    };
    if args.next().is_some() {
        return Err(usage.into());
    }
    let mut model = Model::load(std::path::Path::new(&checkpoint))?;
    if let Some(interval) = interval {
        // Only inference is run here. The checkpoint and training sequence
        // length remain unchanged.
        model.config.chunk = interval;
        model.config.validate()?;
    }
    let (metrics, counts) = score(File::open(path)?, &model)?;
    println!(
        "bytes={} groups={} active={} bpb={:.6} route_every={}",
        metrics.bytes,
        model.config.groups,
        model.config.active,
        metrics.bits_per_byte(),
        model.config.chunk
    );
    for (group, bytes) in counts.into_iter().enumerate() {
        println!(
            "group={group} active_bytes={bytes} stream_share={:.6}",
            bytes as f64 / metrics.bytes as f64
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use synthera::Config;

    fn model(active: usize) -> Model {
        Model::new(Config {
            groups: 4,
            active,
            width: 3,
            chunk: 4,
            seed: 73,
        })
        .unwrap()
    }

    #[test]
    fn dense_groups_process_every_byte() {
        let m = model(4);
        assert!(m.session().active_groups().is_empty());
        let (metrics, counts) = score(&b"hello"[..], &m).unwrap();
        assert_eq!(metrics.bytes, 5);
        assert_eq!(counts, [5, 5, 5, 5]);
    }

    #[test]
    fn sparse_counts_include_partial_final_chunk() {
        let m = model(2);
        let (_, first) = score(&b"abcd"[..], &m).unwrap();
        let (_, next) = score(&b"abcde"[..], &m).unwrap();
        assert_eq!(first.iter().filter(|&&n| n == 4).count(), 2);
        assert_eq!(next.iter().sum::<u64>(), 10);
        assert!(next
            .iter()
            .zip(&first)
            .all(|(after, before)| after - before <= 1));
        assert!(score(&b""[..], &m).is_err());
    }
}
