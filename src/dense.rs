//! Quantized two-layer proposal network for a parameter- and search-matched control.
use crate::program::{apply, features, Examples, Recipe, Scorer};

struct Network {
    hidden: [[f32; 20]; 7],
    out: [[f32; 7]; 12],
    bias: [f32; 12],
}
pub(crate) struct Dense {
    hidden: [[i16; 20]; 7],
    out: [[i16; 7]; 12],
    bias: [i16; 12],
}
impl Network {
    fn step(&mut self, f: [i32; 20], label: usize) {
        let input = f.map(|x| x as f32);
        let h = self.hidden.map(|row| {
            row.iter()
                .zip(input)
                .map(|(w, x)| w * x)
                .sum::<f32>()
                .clamp(0., 4.)
        });
        let mut logits = self.bias;
        for (v, row) in logits.iter_mut().zip(self.out) {
            *v += row.iter().zip(h).map(|(w, x)| w * x).sum::<f32>();
        }
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp = logits.map(|x| (x - max).exp());
        let total: f32 = exp.iter().sum();
        let mut dh = [0.; 7];
        for (i, p) in exp.into_iter().enumerate() {
            let grad = p / total - if i == label { 1. } else { 0. };
            self.bias[i] -= 0.035 * grad;
            for (j, v) in h.iter().enumerate() {
                dh[j] += grad * self.out[i][j];
                self.out[i][j] -= 0.035 * grad * v;
            }
        }
        for (j, d) in dh.into_iter().enumerate() {
            if h[j] > 0. && h[j] < 4. {
                for (w, x) in self.hidden[j].iter_mut().zip(input) {
                    *w -= 0.035 * d * x;
                }
            }
        }
    }
}
pub(crate) fn train(seed: u64) -> Dense {
    let mut rng = crate::bench::Rng(seed ^ 0x814c67);
    let mut random = || (rng.index(1001) as f32 - 500.) / 1800.;
    let mut net = Network {
        hidden: std::array::from_fn(|_| std::array::from_fn(|_| random())),
        out: std::array::from_fn(|_| std::array::from_fn(|_| random())),
        bias: [0.; 12],
    };
    crate::bench::curriculum(seed, |p: &Recipe, examples: &Examples| {
        for (x, y) in examples {
            let mut state = x.clone();
            for &op in &p.0 {
                net.step(features(&state, y), op as usize);
                state = apply(op, &state).unwrap();
            }
        }
    });
    let q = |x: f32| (x * 256.).round() as i16;
    Dense {
        hidden: net.hidden.map(|w| w.map(q)),
        out: net.out.map(|w| w.map(q)),
        bias: net.bias.map(q),
    }
}
impl Scorer for Dense {
    fn scores(&self, f: &[i32; 20]) -> [i32; 12] {
        let hidden = self.hidden.map(|w| {
            w.iter()
                .zip(f)
                .map(|(&w, &x)| i32::from(w) * x)
                .sum::<i32>()
                .clamp(0, 1024)
        });
        std::array::from_fn(|i| {
            let weighted = self.out[i]
                .iter()
                .zip(hidden)
                .map(|(&w, x)| i32::from(w) * x)
                .sum::<i32>();
            (weighted + 256 * i32::from(self.bias[i])) / 8192
        })
    }
}
