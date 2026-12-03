//! A context-free baseline fitted only on the training split.

pub(super) fn validation_bpb(training: &[u8], validation: &[u8]) -> f64 {
    // Add one to every byte count so unseen validation bytes have finite loss.
    let mut counts = [1_u64; 256];
    for &byte in training {
        counts[usize::from(byte)] += 1;
    }
    let total = training.len() as f64 + counts.len() as f64;
    let losses = counts.map(|count| (total / count as f64).log2());
    validation
        .iter()
        .map(|&byte| losses[usize::from(byte)])
        .sum::<f64>()
        / validation.len() as f64
}

#[cfg(test)]
mod tests {
    use super::validation_bpb;

    #[test]
    fn empty_training_matches_uniform_byte_baseline() {
        assert_eq!(validation_bpb(b"", b"some bytes\x00\xff"), 8.0);
    }

    #[test]
    fn known_and_unseen_bytes_have_expected_losses() {
        let expected = ((259.0_f64 / 4.0).log2() + 259.0_f64.log2()) / 2.0;
        assert!((validation_bpb(b"aaa", b"ab") - expected).abs() < 1e-12);
    }
}
