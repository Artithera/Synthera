//! Frozen first-order byte baseline. Fit only on explicit training files.

use std::{env, fs::File, io::Read, mem::size_of, path::PathBuf};
use synthera::{LazyModel, Result};

const BYTES: usize = 256;
const START: usize = BYTES;
const PRIOR: f64 = 16.0;

// A sparse entry takes up to 16 bytes on 64-bit targets, so a dense
// 256-count row is no more expensive once 128 entries are insufficient.
const SPARSE_LIMIT: usize = 128;

enum CountRow {
    Sparse(Vec<(u8, u64)>),
    Dense(Box<[u64; BYTES]>),
}

impl CountRow {
    fn increment(&mut self, byte: u8) {
        match self {
            Self::Dense(counts) => counts[usize::from(byte)] += 1,
            Self::Sparse(entries) => match entries.binary_search_by_key(&byte, |item| item.0) {
                Ok(i) => entries[i].1 += 1,
                Err(i) if entries.len() < SPARSE_LIMIT => entries.insert(i, (byte, 1)),
                Err(_) => {
                    let mut dense = Box::new([0; BYTES]);
                    for &(key, count) in entries.iter() {
                        dense[usize::from(key)] = count;
                    }
                    dense[usize::from(byte)] = 1;
                    *self = Self::Dense(dense);
                }
            },
        }
    }

    fn count(&self, byte: u8) -> u64 {
        match self {
            Self::Dense(counts) => counts[usize::from(byte)],
            Self::Sparse(entries) => entries
                .binary_search_by_key(&byte, |item| item.0)
                .map_or(0, |i| entries[i].1),
        }
    }

    fn heap_bytes(&self) -> usize {
        match self {
            Self::Dense(_) => size_of::<[u64; BYTES]>(),
            Self::Sparse(entries) => entries.capacity() * size_of::<(u8, u64)>(),
        }
    }
}

struct Bigram {
    counts: Vec<CountRow>,
    rows: [u64; BYTES + 1],
    bytes: [u64; BYTES],
    total: u64,
}

impl Bigram {
    fn new() -> Self {
        Self {
            counts: (0..=BYTES).map(|_| CountRow::Sparse(Vec::new())).collect(),
            rows: [0; BYTES + 1],
            bytes: [0; BYTES],
            total: 0,
        }
    }

    fn fit(&mut self, stream: impl Read) -> Result<()> {
        visit(stream, |previous, byte| {
            self.counts[previous].increment(byte as u8);
            self.rows[previous] += 1;
            self.bytes[byte] += 1;
            self.total += 1;
            Ok(())
        })
    }

    fn probability(&self, previous: usize, byte: usize) -> f64 {
        let unigram = (self.bytes[byte] as f64 + 1.0) / (self.total as f64 + BYTES as f64);
        (self.counts[previous].count(byte as u8) as f64 + PRIOR * unigram)
            / (self.rows[previous] as f64 + PRIOR)
    }

    // Retained row storage, including capacity, not process RSS or allocator overhead.
    fn table_heap_bytes(&self) -> usize {
        self.counts.capacity() * size_of::<CountRow>()
            + self.counts.iter().map(CountRow::heap_bytes).sum::<usize>()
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
            Ok(())
        })?;
        if bytes == 0 {
            return Err("held-out input is empty".into());
        }
        Ok((bytes, bits / bytes as f64, hits as f64 / bytes as f64))
    }
}

fn visit(mut stream: impl Read, mut step: impl FnMut(usize, usize) -> Result<()>) -> Result<()> {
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
            step(previous, byte)?;
            previous = byte;
        }
    }
    Ok(())
}

fn fit_files(
    inputs: impl Iterator<Item = PathBuf>,
    excluded: &[&std::path::Path],
) -> Result<Bigram> {
    let mut model = Bigram::new();
    for input in inputs {
        let input = input.canonicalize()?;
        if excluded.iter().any(|path| *path == input) {
            return Err("calibration or held-out path must not be in the training inputs".into());
        }
        model.fit(File::open(input)?)?;
    }
    if model.total == 0 {
        return Err("training inputs are empty or missing".into());
    }
    Ok(model)
}

const BLEND_GRID: [f64; 11] = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

fn mix_probability(first_order: f64, recurrent: f64, recurrent_weight: f64) -> f64 {
    (1.0 - recurrent_weight) * first_order + recurrent_weight * recurrent
}

fn score_mixture<const N: usize>(
    first_order: &Bigram,
    recurrent: &mut LazyModel,
    stream: impl Read,
    weights: [f64; N],
) -> Result<(u64, [f64; N])> {
    let mut state = recurrent.session();
    let mut loss = [0.0; N];
    let mut bytes = 0u64;
    visit(stream, |previous, target| {
        let raw = recurrent.predict(&mut state, previous as u16)?;
        let p = f64::from(raw[target]);
        if !p.is_finite() || p < 0.0 {
            return Err("model returned an invalid probability".into());
        }
        let q = first_order.probability(previous, target);
        for (sum, weight) in loss.iter_mut().zip(weights) {
            *sum -= mix_probability(q, p, weight).max(1e-30).log2();
        }
        // The blend is an output-only comparator. It does not change the model state.
        state.observe(&raw, target as u8);
        bytes += 1;
        Ok(())
    })?;
    if bytes == 0 {
        return Err("calibration or test input is empty".into());
    }
    Ok((bytes, loss.map(|loss| loss / bytes as f64)))
}

fn blend_weight(bpb: [f64; BLEND_GRID.len()]) -> f64 {
    BLEND_GRID
        .into_iter()
        .zip(bpb)
        .min_by(|(wa, a), (wb, b)| a.total_cmp(b).then_with(|| wa.total_cmp(wb)))
        .expect("blend grid is not empty")
        .0
}

fn run_mixture(mut args: impl Iterator<Item = PathBuf>) -> Result<()> {
    let usage = "usage: byte_bigram --mix <model.synthera> <calibration-file> <test-file> <training-file> [...]";
    let checkpoint = args.next().ok_or(usage)?;
    let calibration = args.next().ok_or(usage)?.canonicalize()?;
    let test = args.next().ok_or(usage)?.canonicalize()?;
    if test == calibration {
        return Err("test path must not also be used for calibration".into());
    }
    let first_order = fit_files(args, &[&calibration, &test])?;
    let probe = LazyModel::load(&checkpoint, 1)?;
    let mut recurrent = LazyModel::load(&checkpoint, probe.config.active)?;
    let (calibration_bytes, cal_bpb) = score_mixture(
        &first_order,
        &mut recurrent,
        File::open(calibration)?,
        BLEND_GRID,
    )?;
    let selected = blend_weight(cal_bpb);
    let (test_bytes, [first_order_bpb, recurrent_bpb, blend_bpb]) = score_mixture(
        &first_order,
        &mut recurrent,
        File::open(test)?,
        [0.0, 1.0, selected],
    )?;
    println!(
        "calibration_bytes={calibration_bytes} test_bytes={test_bytes} recurrent_weight={selected:.1} first_order_bpb={first_order_bpb:.6} recurrent_bpb={recurrent_bpb:.6} blend_bpb={blend_bpb:.6} table_heap_bytes={}",
        first_order.table_heap_bytes()
    );
    Ok(())
}

fn main() -> Result<()> {
    let usage = "usage: byte_bigram <held-out-file> <training-file> [more training files]";
    let mut args = env::args_os().skip(1).map(PathBuf::from);
    let first = args.next().ok_or(usage)?;
    if first.as_os_str() == "--mix" {
        return run_mixture(args);
    }
    let held_out = first.canonicalize()?;
    let model = fit_files(args, &[&held_out])?;
    let (bytes, bpb, accuracy) = model.evaluate(File::open(held_out)?)?;
    println!(
        "first-order held-out: train_bytes={} bytes={bytes} bpb={bpb:.5} next_byte_accuracy={accuracy:.4} table_heap_bytes={}",
        model.total, model.table_heap_bytes()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_row_matches_dense_counts_during_and_after_promotion() {
        let mut row = CountRow::Sparse(Vec::new());
        let mut dense = [0u64; BYTES];
        for byte in (0..=u8::MAX).rev() {
            for _ in 0..(byte % 7 + 1) {
                row.increment(byte);
                dense[usize::from(byte)] += 1;
            }
            for (i, &count) in dense.iter().enumerate() {
                assert_eq!(row.count(i as u8), count);
            }
        }
        assert!(matches!(row, CountRow::Dense(_)));
    }

    #[test]
    fn blend_endpoints_are_the_original_probabilities_and_grid_uses_only_given_losses() {
        assert_eq!(mix_probability(0.1, 0.7, 0.0), 0.1);
        assert_eq!(mix_probability(0.1, 0.7, 1.0), 0.7);
        assert!((mix_probability(0.1, 0.7, 0.5) - 0.4).abs() < 1e-12);
        let mut bpb = [3.0; BLEND_GRID.len()];
        assert_eq!(blend_weight(bpb), 0.0);
        bpb[7] = 2.9;
        assert_eq!(blend_weight(bpb), 0.7);
    }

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
        assert_eq!(model.counts[START].count(b'b'), 1);
        assert_eq!(model.counts[usize::from(b'a')].count(b'b'), 0);
        assert_eq!(model.counts[usize::from(b'a')].count(b'a'), 8192);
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
