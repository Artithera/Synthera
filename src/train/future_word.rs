//! Training-only future word objective. No inference or checkpoint changes.
use crate::model::{Trace, Rng};

const BUCKETS: usize = 64;
const MAX_DISTANCE: usize = 96;

// Hash complete ASCII words; case is not part of the target. The next
// eligible word is strictly in the future and must fit within the trace.
fn bucket(word: &[Trace]) -> usize {
    word.iter().fold(2166136261u32, |h, t| {
        (h ^ u32::from(t.target.to_ascii_lowercase())).wrapping_mul(16777619)
    }) as usize % BUCKETS
}

pub(super) fn targets(window: &[Trace]) -> Vec<Option<usize>> {
    let mut words = Vec::new();
    let mut i = 0;
    while i < window.len() {
        if !window[i].target.is_ascii_alphabetic() ||
            (window[i].input <= 255 && (window[i].input as u8).is_ascii_alphabetic()) {
            i += 1;
            continue;
        }
        let start = i;
        while i < window.len() && window[i].target.is_ascii_alphabetic() { i += 1; }
        if i < window.len() { words.push((start, i)); }
    }
    let mut result = vec![None; window.len()];
    let mut next = None;
    for &(start, end) in words.iter().rev() {
        if let Some((position, label)) = next {
            if position - start <= MAX_DISTANCE { result[start] = Some(label); }
        }
        if end - start >= 4 { next = Some((start, bucket(&window[start..end]))); }
    }
    result
}

// Independent learned projection from the same active voltage state as the
// normal byte head. We deliberately reset it each epoch: resume requires
// only the model weights, and the auxiliary task cannot alter inference.
pub(super) struct Head {
    pub(super) weights: Vec<f32>,
    weight: f32,
    width: usize,
}

impl Head {
    pub(super) fn new(groups: usize, width: usize, seed: u64, weight: f32) -> Self {
        let mut rng = Rng::new(seed ^ 0x7275_6e6e_696e_6731);
        let mut weights: Vec<f32> = (0..groups * width * BUCKETS)
            .map(|_| (rng.float() - 0.5) * 0.08).collect();
        weights.resize(weights.len() + BUCKETS, 0.0);
        Self { weights, weight, width }
    }

    pub(super) fn accumulate(&self, step: &Trace, target: usize, scale: f32,
                             grad: &mut [f32], dv: &mut [f32]) {
        let bias = self.weights.len() - BUCKETS;
        let mut logits = [0.0f32; BUCKETS];
        logits.copy_from_slice(&self.weights[bias..]);
        for cell in &step.cells {
            let base = cell.index * self.width * BUCKETS;
            let gain = cell.gain * scale;
            for (row, logit) in self.weights[base..base + self.width * BUCKETS]
                .chunks_exact(self.width).zip(&mut logits) {
                *logit += gain * row.iter().zip(&cell.new_v).map(|(w, v)| w * v).sum::<f32>();
            }
        }
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for x in &mut logits { *x = (*x - max).exp(); }
        let sum: f32 = logits.iter().sum();
        for x in &mut logits { *x /= sum; }
        logits[target] -= 1.0;
        for (b, &d) in grad[bias..].iter_mut().zip(&logits) { *b += d * self.weight; }
        for cell in &step.cells {
            let base = cell.index * self.width * BUCKETS;
            let state = &mut dv[cell.index * self.width..(cell.index + 1) * self.width];
            let gain = cell.gain * scale * self.weight;
            for ((row, grow), &delta) in self.weights[base..base + self.width * BUCKETS]
                .chunks_exact(self.width).zip(grad[base..base + self.width * BUCKETS].chunks_exact_mut(self.width))
                .zip(&logits) {
                let d = gain * delta;
                for (((w, g), v), s) in row.iter().zip(grow).zip(&cell.new_v).zip(&mut *state) {
                    *g += d * v;
                    *s += d * w;
                }
            }
        }
        // Routing gains are treated as fixed for the auxiliary objective.
        // Voltage gradients continue through normal SESF BPTT.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Config, Model, START};

    #[test]
    fn targets_use_next_complete_word_and_never_current_word() {
        let model = Model::new(Config {groups: 1, active: 1, width: 4, chunk: 64, seed: 7}).unwrap();
        let mut state = model.session();
        let mut input = START;
        let mut window = Vec::new();
        for &byte in b"red apple and pear." {
            window.push(model.trace(&mut state, input, byte));
            input = byte as u16;
        }
        let labels = targets(&window);
        assert_eq!(labels[0], Some(bucket(&window[4..9])));
        assert_eq!(labels[4], Some(bucket(&window[14..18])));
        assert_eq!(labels[10], Some(bucket(&window[14..18])));
        assert_eq!(labels[14], None);
        assert_eq!(labels[1], None);
        assert_eq!(targets(&window[..18])[14], None);
    }
}
