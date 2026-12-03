//! Fit a scalar temperature on one calibration file, then score separate files.

use std::{env, fs::File, io::Read, path::PathBuf};
use synthera::{
    model::{START, VOCAB},
    LazyModel, Metrics, Result,
};

const TEMPERATURES: [f64; 9] = [0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0];
const RAW: f64 = 1.0;

fn bits_at_temperature(log_prob: &[f64; VOCAB], target: usize, temperature: f64) -> f64 {
    // Subtract the largest unscaled log probability before exponentiation.
    let peak = log_prob.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let normalizer: f64 = log_prob
        .iter()
        .map(|&log_p| ((log_p - peak) / temperature).exp())
        .sum();
    (normalizer.ln() - (log_prob[target] - peak) / temperature) / std::f64::consts::LN_2
}

fn score(
    model: &mut LazyModel,
    mut file: impl Read,
    temperatures: &[f64],
) -> Result<(Metrics, Vec<f64>)> {
    let mut session = model.session();
    let mut input = START;
    let mut buffer = [0u8; 8192];
    let mut metrics = Metrics::default();
    let mut sums = vec![0.0; temperatures.len()];
    loop {
        let n = match file.read(&mut buffer) {
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if n == 0 {
            break;
        }
        for &target in &buffer[..n] {
            let p = model.predict(&mut session, input)?;
            if p.iter().any(|x| !x.is_finite() || *x < 0.0) {
                return Err("model returned an invalid probability".into());
            }
            let log_prob = p.map(|x| f64::from(x.max(1e-30)).ln());
            let index = usize::from(target);
            metrics.record(&p, target);
            for (total, &t) in sums.iter_mut().zip(temperatures) {
                if t != RAW {
                    *total += bits_at_temperature(&log_prob, index, t);
                }
            }
            // Temperature changes scoring only, including when computing the
            // result on the calibration file. The recurrent state sees raw p.
            session.observe(&p, target);
            input = u16::from(target);
        }
    }
    if metrics.bytes == 0 {
        return Err("calibration or test input is empty".into());
    }
    for (sum, &t) in sums.iter_mut().zip(temperatures) {
        *sum = if t == RAW {
            metrics.bits_per_byte()
        } else {
            *sum / metrics.bytes as f64
        };
    }
    Ok((metrics, sums))
}

fn choose(temperatures: &[f64], losses: &[f64]) -> f64 {
    temperatures
        .iter()
        .copied()
        .zip(losses.iter().copied())
        .min_by(|(t1, a), (t2, b)| {
            a.total_cmp(b)
                .then_with(|| (t1 - RAW).abs().total_cmp(&(t2 - RAW).abs()))
        })
        .expect("temperature grid cannot be empty")
        .0
}

fn main() -> Result<()> {
    let usage = "usage: calibrate_bytes <model.synthera> <calibration-file> <test-file> [...]";
    let mut args = env::args_os().skip(1).map(PathBuf::from);
    let checkpoint = args.next().ok_or(usage)?;
    let calibration = args.next().ok_or(usage)?.canonicalize()?;
    let test: Vec<_> = args
        .map(|path| path.canonicalize())
        .collect::<std::io::Result<_>>()?;
    if test.is_empty() {
        return Err(usage.into());
    }
    if test.contains(&calibration) {
        return Err("test paths cannot also be used for calibration".into());
    }

    let probe = LazyModel::load(&checkpoint, 1)?;
    let mut model = LazyModel::load(&checkpoint, probe.config.active)?;
    let (cal, losses) = score(&mut model, File::open(calibration)?, &TEMPERATURES)?;
    let selected = choose(&TEMPERATURES, &losses);
    println!(
        "calibration_bytes={} selected_temperature={selected}",
        cal.bytes
    );
    for path in test {
        let (metrics, bpb) = score(&mut model, File::open(&path)?, &[RAW, selected])?;
        println!(
            "bytes={} raw_bpb={:.6} calibrated_bpb={:.6} next_byte_accuracy={:.4} file={}",
            metrics.bytes,
            bpb[0],
            bpb[1],
            metrics.accuracy(),
            path.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temperature_normalizes_and_preserves_winner() {
        let mut log_p = [0.001_f64.ln(); VOCAB];
        log_p[1] = 0.7_f64.ln();
        for t in TEMPERATURES {
            let p: Vec<_> = (0..VOCAB)
                .map(|i| 2.0_f64.powf(-bits_at_temperature(&log_p, i, t)))
                .collect();
            assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(p[1] > p[0]);
        }
        assert!(bits_at_temperature(&log_p, 1, 0.75) < bits_at_temperature(&log_p, 1, 1.25));
        assert!(bits_at_temperature(&log_p, 0, 0.75) > bits_at_temperature(&log_p, 0, 1.25));
    }

    #[test]
    fn pick_calibration_minimum_and_prefer_neutral_on_tie() {
        let grid = [0.75, 1.0, 1.25];
        assert_eq!(choose(&grid, &[3.0, 4.0, 5.0]), 0.75);
        assert_eq!(choose(&grid, &[3.0, 3.0, 3.0]), 1.0);
    }
}
