//! Matched interventions on earlier validation context. Never fit on these scores.
use std::io::Write;
use synthera::{
    model::{Model, START},
    train::Metrics,
    Result,
};

const REMOTE: usize = 160;
const TARGET: usize = 32;
const BLOCK: usize = REMOTE + 96 + TARGET;
const LIMIT: usize = 32;
pub(super) const HEADER: &str = "epoch,recent_bytes,blocks,scored_bytes,intact_bpb,donor_bpb,reordered_bpb,base_bpb,uniform_bpb,uniform_minus_intact_bpb,donor_minus_intact_bpb,reordered_minus_intact_bpb,intact_wins_vs_donor";

fn score(model: &Model, earlier: &[u8], recent: &[u8], continuation: &[u8]) -> [f64; 3] {
    let mut session = model.session();
    let mut input = START;
    let mut metrics = Metrics::default();
    let mut base = 0.0;
    let mut uniform = 0.0;
    for (i, &byte) in earlier.iter().chain(recent).chain(continuation).enumerate() {
        let p = model.predict(&mut session, input);
        if i >= earlier.len() + recent.len() {
            metrics.record(&p, byte);
            let actual = p[byte as usize];
            let (vocab, frequency) = session.memory_controls(byte).unwrap_or((actual, actual));
            base -= f64::from(vocab.max(1e-30).ln());
            uniform -= f64::from(frequency.max(1e-30).ln());
        }
        session.observe(&p, byte);
        input = u16::from(byte);
    }
    let divisor = metrics.bytes as f64 * std::f64::consts::LN_2;
    [metrics.bits_per_byte(), base / divisor, uniform / divisor]
}

pub(super) fn report(
    model: &Model,
    valid: &[u8],
    epoch: u64,
    mut out: impl Write,
    check: impl Fn() -> Result<()>,
) -> Result<()> {
    // An earlier disjoint block supplies the donor. Keep the same scored
    // positions at both distances. Skip incomplete blocks and short corpora.
    let blocks = (valid.len() / BLOCK).saturating_sub(1).min(LIMIT);
    if blocks == 0 {
        return Ok(());
    }
    for gap in [32, 96] {
        let mut sums = [0.0; 5];
        let mut wins = 0;
        for i in 1..=blocks {
            check()?;
            let end = (i + 1) * BLOCK;
            let split = end - TARGET - gap;
            let earlier = &valid[split - REMOTE..split];
            let donor = &valid[split - REMOTE - BLOCK..split - BLOCK];
            let mut reordered = [0; REMOTE];
            for (dest, src) in reordered
                .chunks_exact_mut(16)
                .zip(earlier.rchunks_exact(16))
            {
                dest.copy_from_slice(src);
            }
            let losses = [earlier, donor, &reordered].map(|prefix| {
                score(
                    model,
                    prefix,
                    &valid[split..end - TARGET],
                    &valid[end - TARGET..end],
                )
            });
            let [intact, base, uniform] = losses[0];
            wins += usize::from(intact < losses[1][0]);
            for (sum, loss) in
                sums.iter_mut()
                    .zip([intact, losses[1][0], losses[2][0], base, uniform])
            {
                *sum += loss;
            }
        }
        let [intact, donor, shuffled, base, uniform] = sums.map(|s| s / blocks as f64);
        writeln!(
            out,
            "{epoch},{gap},{blocks},{},{intact:.8},{donor:.8},{shuffled:.8},{base:.8},{uniform:.8},{:.8},{:.8},{:.8},{wins}",
            blocks * TARGET,
            uniform - intact,
            donor - intact,
            shuffled - intact
        )?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn identical_prefixes_have_no_gain_and_only_targets_count() -> Result<()> {
        let model = Model::new(synthera::Config {
            groups: 1,
            active: 1,
            width: 3,
            ..Default::default()
        })?;
        let mut csv = Vec::new();
        report(&model, &[b'a'; BLOCK * 2 - 1], 0, &mut csv, || Ok(()))?;
        assert!(csv.is_empty());
        report(&model, &[b'a'; BLOCK * 3], 7, &mut csv, || Ok(()))?;
        let rows = String::from_utf8(csv)?;
        assert_eq!(rows.lines().count(), 2);
        for (row, gap) in rows.lines().zip([32, 96]) {
            assert!(row.starts_with(&format!("7,{gap},2,64,")));
            assert!(row.ends_with(",0.00000000,0.00000000,0"));
        }
        Ok(())
    }
}
