//! Causal associative readout. A key is the normalized shared SESF relay.
//! Its value becomes known only when the next input arrives.
use super::{sigmoid, Trace, START, VOCAB};
use std::collections::VecDeque;

const HISTORY: usize = 256;
const TAPS: usize = 4;
pub(crate) const PARAMS: usize = TAPS + 1;
pub(crate) type Weights = [f32; PARAMS];
pub(super) const INITIAL: Weights = [4.0, 2.0, 1.0, 0.5, -2.0];

#[derive(Clone, Debug)]
struct Key {
    unit: Vec<f32>,
    inv_norm: f32,
    value: u8,
}

#[derive(Clone, Debug)]
pub(super) struct Memory {
    keys: VecDeque<Key>,
    // At fixed distance d the preceding comparison already computed the
    // next tap. Shift it instead of repeating the dot products.
    similarities: Vec<[f32; TAPS]>,
    attention: Vec<f32>,
    base: [f32; VOCAB],
    gate: f32,
}

impl Default for Memory {
    fn default() -> Self {
        Self {
            keys: VecDeque::with_capacity(HISTORY + TAPS),
            similarities: Vec::with_capacity(HISTORY),
            attention: Vec::with_capacity(HISTORY),
            base: [0.0; VOCAB],
            gate: 0.0,
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Memory {
    pub(super) fn controls(&self, target: u8) -> (f32, f32) {
        let n = self.attention.len();
        let base = self.base[target as usize];
        if n == 0 {
            return (base, base);
        }
        let count = self
            .keys
            .iter()
            .skip(1)
            .take(n)
            .filter(|key| key.value == target)
            .count();
        (
            base,
            (1.0 - self.gate) * base + self.gate * count as f32 / n as f32,
        )
    }

    pub(super) fn read(
        &mut self,
        weights: &Weights,
        relay: &[f32],
        input: u16,
        p: &mut [f32; VOCAB],
        selective: bool,
        query: bool,
    ) {
        if input == START {
            self.keys.clear();
            self.similarities.clear();
        } else if let Some(last) = self.keys.front_mut() {
            last.value = input as u8;
        }
        let mut key = if self.keys.len() == HISTORY + TAPS {
            self.keys.pop_back().unwrap()
        } else {
            Key {
                unit: vec![0.0; relay.len()],
                inv_norm: 0.0,
                value: 0,
            }
        };
        key.inv_norm = (dot(relay, relay) + 1e-6).sqrt().recip();
        for (x, &r) in key.unit.iter_mut().zip(relay) {
            *x = r * key.inv_norm;
        }
        self.keys.push_front(key);
        self.base = *p;
        let n = if query {HISTORY.min(self.keys.len() - 1)} else {0};
        self.attention.resize(n, 0.0);
        self.gate = if n == 0 {
            0.0
        } else {
            sigmoid(weights[TAPS]).min(0.9999)
        };
        if n == 0 {
            return;
        }
        self.similarities.resize(n, [0.0; TAPS]);
        let mut max = f32::NEG_INFINITY;
        for (i, (lags, score)) in self
            .similarities
            .iter_mut()
            .zip(&mut self.attention)
            .enumerate()
        {
            if selective {
                // Skipped reads still append keys. Rebuild the lag scores only on demand.
                for lag in 1..TAPS {
                    lags[lag] = self.keys.get(i + 1 + lag).map_or(0., |past| dot(&self.keys[lag].unit, &past.unit));
                }
            } else {
                lags.copy_within(..TAPS - 1, 1);
            }
            lags[0] = dot(&self.keys[0].unit, &self.keys[i + 1].unit);
            *score = dot(lags, &weights[..TAPS]);
            max = max.max(*score);
        }
        let mut sum = 0.0;
        for a in &mut self.attention {
            *a = (*a - max).exp();
            sum += *a;
        }
        for x in p.iter_mut() {
            *x *= 1.0 - self.gate;
        }
        for (a, past) in self.attention.iter_mut().zip(self.keys.iter().skip(1)) {
            *a /= sum;
            p[past.value as usize] += self.gate * *a;
        }
    }

    // Posterior probability that the vocabulary head supplied the target.
    pub(super) fn error(&self, target: u8, probability: f32) -> [f32; VOCAB] {
        let mut error = self.base;
        let fraction = (1.0 - self.gate) * error[target as usize] / probability.max(1e-30);
        error[target as usize] -= 1.0;
        for x in &mut error {
            *x *= fraction;
        }
        error
    }

    // Called only after prediction. Materialize compact derivatives while
    // the ring is live, so traces never retain a copy of the whole cache.
    pub(super) fn gradient(&self, weights: &Weights, target: u8, probability: f32) -> Gradient {
        let mut params = [0.0; PARAMS];
        let inv = self.gate / probability.max(1e-30);
        let mut mass = 0.0;
        for (&a, past) in self.attention.iter().zip(self.keys.iter().skip(1)) {
            if past.value == target {
                mass += a;
            }
        }
        if self.gate < 0.9999 {
            params[TAPS] = self.gate - inv * mass;
        }
        let width = self.keys[0].unit.len();
        let mut queries = vec![0.0; TAPS * width];
        let mut scores = Vec::with_capacity(self.attention.len());
        for (i, &a) in self.attention.iter().enumerate() {
            let d = i + 1;
            let delta = inv * a * (mass - f32::from(self.keys[d].value == target));
            scores.push(delta);
            if delta == 0.0 {
                continue;
            }
            for (lag, query) in queries.chunks_exact_mut(width).enumerate() {
                let Some(key) = self.keys.get(d + lag) else {
                    break;
                };
                params[lag] += delta * self.similarities[i][lag];
                let scale = delta * weights[lag];
                for (g, &v) in query.iter_mut().zip(&key.unit) {
                    *g += scale * v;
                }
            }
        }
        // Optimize NLL(mixture) + NLL(vocabulary). The mixture alone can
        // starve the generative head of credit on almost every common byte.
        // The extra term has no derivative through the gate or similarities.
        let mut error = self.error(target, probability);
        for (g, base) in error.iter_mut().zip(self.base) {
            *g += base;
        }
        error[target as usize] -= 1.0;
        Gradient {
            error,
            params,
            queries,
            scores,
            unit: self.keys[0].unit.clone(),
            inv_norm: self.keys[0].inv_norm,
        }
    }
}

pub(crate) struct Gradient {
    pub error: [f32; VOCAB],
    params: Weights,
    queries: Vec<f32>,
    scores: Vec<f32>,
    unit: Vec<f32>,
    inv_norm: f32,
}

/// Reverse both sides of each similarity within the credit span. Older
/// keys still contribute to the query derivative across optimizer steps.
pub(crate) struct Backward {
    pub params: Weights,
    keys: Vec<f32>,
}

impl Backward {
    pub fn new(steps: usize, width: usize) -> Self {
        Self {
            params: [0.0; PARAMS],
            keys: vec![0.0; steps * width],
        }
    }

    pub fn accumulate(
        &mut self,
        span: &[Trace],
        index: usize,
        start: usize,
        weights: &Weights,
        bus: &mut [f32],
    ) {
        let width = bus.len();
        let current = span[index].memory.as_ref().unwrap();
        for (a, b) in self.params.iter_mut().zip(current.params) {
            *a += b;
        }
        let (past, rest) = self.keys.split_at_mut(index * width);
        let query = &mut rest[..width];
        let mut factors = [0.0; HISTORY];
        for (lag, step) in span[index..].iter().take(TAPS).enumerate() {
            let g = step.memory.as_ref().unwrap();
            for (a, b) in query.iter_mut().zip(&g.queries[lag * width..]) {
                *a += b;
            }
            for (factor, delta) in factors.iter_mut().zip(&g.scores) {
                *factor += weights[lag] * delta;
            }
        }
        for (key, factor) in past[start * width..].rchunks_exact_mut(width).zip(factors) {
            if factor == 0.0 {
                continue;
            }
            for (a, b) in key.iter_mut().zip(&current.unit) {
                *a += factor * b;
            }
        }
        let radial = dot(query, &current.unit);
        for ((b, q), u) in bus.iter_mut().zip(query).zip(&current.unit) {
            *b += current.inv_norm * (*q - radial * u);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Config, Model};

    #[test]
    fn keys_queries_gate_taps_and_base_match_finite_differences() {
        // Independent relay inputs isolate the readout from routing and surprise.
        let relay = [
            [0.4, 0.5],
            [-0.3, 0.8],
            [0.7, -0.8],
            [0.1, 0.7],
            [-0.8, -0.2],
            [0.4, 0.6],
            [0.3, -0.6],
            [-0.7, -0.2],
        ];
        let run = |relay: &[[f32; 2]; 8], params: &Weights, logit: f32| {
            let mut memory = Memory::default();
            let mut steps = Vec::new();
            let mut loss = 0.0;
            let mut input = START;
            for (&target, r) in b"abcabaca".iter().zip(relay) {
                let mut p = [1.0 / (255.0 + logit.exp()); VOCAB];
                p[b'a' as usize] *= logit.exp();
                loss -= f64::from(p[target as usize]).ln();
                memory.read(params, r, input, &mut p, false, true);
                let probability = p[target as usize];
                loss -= f64::from(probability).ln();
                let grad = memory.gradient(params, target, probability);
                steps.push(Trace {
                    hierarchy: None,
                    chunk:None,
                    wide_chunk:None,
                    slow: Vec::new(),
                    memory: Some(Box::new(grad)),
                    input,
                    target,
                    cells: vec![],
                    probabilities: p,
                    old_bus: vec![],
                });
                input = u16::from(target);
            }
            (loss, steps)
        };
        let (_, steps) = run(&relay, &INITIAL, 1.0);
        let mut back = Backward::new(steps.len(), 2);
        let h = 0.001;
        let check = |grad: f32, plus: f64, minus: f64| {
            let estimate = (plus - minus) / f64::from(2.0 * h);
            assert!(
                (estimate - f64::from(grad)).abs() < 0.0015,
                "{grad} vs {estimate}"
            );
        };
        for i in (0..steps.len()).rev() {
            let mut g = [0.0; 2];
            back.accumulate(&steps, i, 0, &INITIAL, &mut g);
            for (j, &v) in g.iter().enumerate() {
                let mut r = relay;
                r[i][j] += h;
                let plus = run(&r, &INITIAL, 1.0).0;
                r[i][j] -= 2.0 * h;
                check(v, plus, run(&r, &INITIAL, 1.0).0);
            }
        }
        for (i, &v) in back.params.iter().enumerate() {
            let mut w = INITIAL;
            w[i] += h;
            let plus = run(&relay, &w, 1.0).0;
            w[i] -= 2.0 * h;
            check(v, plus, run(&relay, &w, 1.0).0);
        }
        let grad = steps
            .iter()
            .map(|s| s.memory.as_ref().unwrap().error[b'a' as usize])
            .sum();
        check(
            grad,
            run(&relay, &INITIAL, 1.0 + h).0,
            run(&relay, &INITIAL, 1.0 - h).0,
        );
    }

    #[test]
    fn causal_and_bounded_across_eviction() {
        let mut model = Model::new(Config {
            width: 4,
            ..Default::default()
        })
        .unwrap();
        let mut eager = model.session();
        let mut trained = model.session();
        let initial = model.predict(&mut model.session(), START);
        model.enable_memory();
        let mut input = START;
        for i in 0..(HISTORY * 2) {
            let target = (i % 23) as u8;
            let p = model.predict(&mut eager, input);
            // Changing the label cannot affect prediction or the next stored value.
            let trace = model.trace(&mut trained, input, target ^ 255);
            assert_eq!(p, trace.probabilities);
            if i == 0 {
                assert_eq!(p, initial);
            }
            assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            input = u16::from(target);
        }
        let state = eager.memory.unwrap();
        assert_eq!(state.attention.len(), HISTORY);
        assert_eq!(state.keys.len(), HISTORY + TAPS);
        assert_eq!(model.predict(&mut model.session(), START), initial);
    }
}
