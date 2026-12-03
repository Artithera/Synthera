//! Frozen first-order byte baseline. Fit only on explicit training files.

use std::{env, fs::File, io::Read, path::PathBuf};
use synthera::Result;

const BYTES: usize = 256;
const START: usize = BYTES;
const PRIOR: f64 = 16.0;

struct Bigram {
    counts: Vec<[u64; BYTES]>,
    rows: [u64; BYTES + 1],
    bytes: [u64; BYTES],
    total: u64,
}

impl Bigram {
    fn new() -> Self {
        Self {
            counts: vec![[0; BYTES]; BYTES + 1],
            rows: [0; BYTES + 1],
            bytes: [0; BYTES],
            total: 0,
        }
    }

    fn fit(&mut self, stream: impl Read) -> Result<()> {
        visit(stream, |previous, byte| {
            self.counts[previous][byte] += 1;
            self.rows[previous] += 1;
            self.bytes[byte] += 1;
            self.total += 1;
        })
    }

    fn probability(&self, previous: usize, byte: usize) -> f64 {
        let unigram = (self.bytes[byte] as f64 + 1.0) / (self.total as f64 + BYTES as f64);
        (self.counts[previous][byte] as f64 + PRIOR * unigram)
            / (self.rows[previous] as f64 + PRIOR)
    }

    fn evaluate(&self, stream: impl Read) -> Result<(u64, f64, f64)> {
        let mut best = [0; BYTES + 1];
        for (previous, winner) in best.iter_mut().enumerate() {
            for byte in 1..BYTES {
                if self.probability(previous, byte) > self.probability(previous, *winner) {
                    *winner = byte;
                }
            }
        }
        let (mut bytes, mut bits, mut hits) = (0, 0.0, 0);
        visit(stream, |previous, byte| {
            bytes += 1;
            bits -= self.probability(previous, byte).log2();
            hits += u64::from(best[previous] == byte);
        })?;
        if bytes == 0 {
            return Err("held-out input is empty".into());
        }
        Ok((bytes, bits / bytes as f64, hits as f64 / bytes as f64))
    }
}

fn visit(mut stream: impl Read, mut step: impl FnMut(usize, usize)) -> Result<()> {
    let mut previous = START;
    let mut buffer = [0u8; 8192];
    loop {
        let n = match stream.read(&mut buffer) {
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if n == 0 {
            break;
        }
        for &byte in &buffer[..n] {
            let byte = usize::from(byte);
            step(previous, byte);
            previous = byte;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let usage = "usage: byte_bigram <held-out-file> <training-file> [more training files]";
    let mut args = env::args_os().skip(1).map(PathBuf::from);
    let held_out = args.next().ok_or(usage)?.canonicalize()?;
    let mut model = Bigram::new();
    for input in args {
        let input = input.canonicalize()?;
        if input == held_out {
            return Err("held-out path must not be in the training inputs".into());
        }
        model.fit(File::open(input)?)?;
    }
    if model.total == 0 {
        return Err("training inputs are empty or missing".into());
    }
    let (bytes, bpb, accuracy) = model.evaluate(File::open(held_out)?)?;
    println!(
        "first-order held-out: train_bytes={} bytes={bytes} bpb={bpb:.5} next_byte_accuracy={accuracy:.4}",
        model.total
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_normalize_and_unseen_context_uses_smoothed_unigram() {
        let mut model = Bigram::new();
        model.fit(&b"aba"[..]).unwrap();
        let a = usize::from(b'a');
        for previous in [START, a, usize::from(b'z')] {
            let sum: f64 = (0..BYTES).map(|b| model.probability(previous, b)).sum();
            assert!((sum - 1.0).abs() < 1e-12);
        }
        let prior = 3.0 / 259.0;
        assert_eq!(model.probability(usize::from(b'z'), a), prior);
        assert!((model.probability(a, a) - PRIOR * prior / 17.0).abs() < 1e-12);
        assert_eq!(model.evaluate(&b"aba"[..]).unwrap().2, 1.0);
    }

    #[test]
    fn file_boundaries_reset_context_but_read_buffer_boundaries_do_not() {
        let mut model = Bigram::new();
        model.fit(&vec![b'a'; 8193][..]).unwrap();
        model.fit(&b"b"[..]).unwrap();
        assert_eq!(model.counts[START][usize::from(b'b')], 1);
        assert_eq!(model.counts[usize::from(b'a')][usize::from(b'b')], 0);
        assert_eq!(model.counts[usize::from(b'a')][usize::from(b'a')], 8192);
        assert!(model.evaluate(&b""[..]).is_err());
    }

    #[test]
    fn evaluating_never_learns_held_out_transitions() {
        let mut model = Bigram::new();
        model.fit(&b"aaa"[..]).unwrap();
        let p_start = model.probability(START, usize::from(b'z'));
        let p_after_z = model.probability(usize::from(b'z'), usize::from(b'z'));
        let (_, bpb, _) = model.evaluate(&b"zzz"[..]).unwrap();
        assert!((bpb - (-p_start.log2() - 2.0 * p_after_z.log2()) / 3.0).abs() < 1e-12);
        assert_eq!(model.total, 3);
    }
}
