//! Small causal controls for the CPU comparison only. One head, pre RMS
//! normalization, two parallel 16 channel halves of the ReLU feedforward.
use super::*;
use synthera::substrate::Frame;

const ZERO: Frame = [0.; D];
const POS: usize = 257;
const OUT: usize = POS + LEN;
const BIAS: usize = OUT + 256;
const VECTOR: usize = BIAS + 256 / D;
const BLOCK: usize = VECTOR + D;
const WIDTH: usize = 8 * D;
const Q: usize = 0;
const K: usize = D;
const V: usize = 2 * D;
const O: usize = 3 * D;

#[derive(Clone, Default)]
struct Step {
    x: Frame,
    q: Frame,
    k: Frame,
    v: Frame,
    prob: [f32; LEN],
    context: Frame,
    mid: Frame,
    hidden: [Frame; 2],
    scale: [f32; 2],
}

fn dot(a: &Frame, b: &Frame) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn add(y: &mut Frame, x: &Frame, c: f32) {
    for i in 0..D {
        y[i] += c * x[i];
    }
}
// Contiguous output lanes give LLVM independent SIMD operations, without
// relaxed floating point reductions. The same layout is used in reverse.
fn project(w: &[Frame], x: &Frame, y: &mut Frame) {
    for (row, &a) in w[..D].iter().zip(x) {
        add(y, row, a);
    }
}
fn reverse(w: &[Frame], g: &mut [Frame], x: &Frame, dy: &Frame, dx: &mut Frame) {
    let (w, g) = (&w[..D], &mut g[..D]);
    for i in 0..D {
        add(&mut g[i], dy, x[i]);
        dx[i] += dot(&w[i], dy);
    }
}
fn norm(mut x: Frame, scale: &mut f32) -> Frame {
    *scale = (dot(&x, &x) / D as f32 + 1e-5).sqrt().recip();
    for a in &mut x {
        *a *= *scale;
    }
    x
}
fn unnorm(x: &Frame, scale: f32, mut dy: Frame) -> Frame {
    let d = dot(x, &dy) / D as f32;
    for i in 0..D {
        dy[i] = (dy[i] - d * x[i]) * scale;
    }
    dy
}
fn softmax(p: &mut [f32]) {
    let max = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for a in &mut *p {
        *a = (*a - max).exp();
        sum += *a;
    }
    let inv = 1. / sum;
    for a in p {
        *a *= inv;
    }
}

#[derive(Default, Clone)]
struct AttentionGrad {
    k: Frame,
    v: Frame,
}

struct Layer {
    steps: Vec<Step>,
    adj: Vec<AttentionGrad>,
}
impl Layer {
    fn forward(&mut self, t: usize, w: &[Frame], mut x: Frame) -> Frame {
        let mut s = Step::default();
        s.x = norm(x, &mut s.scale[0]);
        project(&w[Q..], &s.x, &mut s.q);
        project(&w[K..], &s.x, &mut s.k);
        project(&w[V..], &s.x, &mut s.v);
        // Only the causal prefix is visited. Each key and value is built once.
        for (a, step) in s.prob.iter_mut().zip(&self.steps[..t]) {
            *a = dot(&s.q, &step.k) * 0.25;
        }
        s.prob[t] = dot(&s.q, &s.k) * 0.25;
        softmax(&mut s.prob[..=t]);
        for (step, &p) in self.steps[..t].iter().zip(&s.prob) {
            add(&mut s.context, &step.v, p);
        }
        add(&mut s.context, &s.v, s.prob[t]);
        project(&w[O..], &s.context, &mut x);
        s.mid = norm(x, &mut s.scale[1]);
        for (j, h) in s.hidden.iter_mut().enumerate() {
            let at = (4 + 2 * j) * D;
            project(&w[at..], &s.mid, h);
            for a in &mut *h {
                *a = a.max(0.);
            }
            project(&w[at + D..], h, &mut x);
        }
        self.steps[t] = s;
        x
    }
    fn backward(&mut self, t: usize, w: &[Frame], g: &mut [Frame], mut dy: Frame) -> Frame {
        let s = &self.steps[t];
        let mut dm = ZERO;
        for (j, h) in s.hidden.iter().enumerate() {
            let at = (4 + 2 * j) * D;
            let mut dh = ZERO;
            reverse(&w[at + D..], &mut g[at + D..], h, &dy, &mut dh);
            for i in 0..D {
                if h[i] == 0. {
                    dh[i] = 0.;
                }
            }
            reverse(&w[at..], &mut g[at..], &s.mid, &dh, &mut dm);
        }
        add(&mut dy, &unnorm(&s.mid, s.scale[1], dm), 1.);
        let mut dc = ZERO;
        reverse(&w[O..], &mut g[O..], &s.context, &dy, &mut dc);
        let mean = dot(&dc, &s.context);
        let mut dq = ZERO;
        for i in 0..=t {
            let p = s.prob[i];
            let d = 0.25 * p * (dot(&dc, &self.steps[i].v) - mean);
            add(&mut dq, &self.steps[i].k, d);
            add(&mut self.adj[i].k, &s.q, d);
            add(&mut self.adj[i].v, &dc, p);
        }
        let mut dx = ZERO;
        for (offset, grad) in [(Q, &dq), (K, &self.adj[t].k), (V, &self.adj[t].v)] {
            reverse(&w[offset..], &mut g[offset..], &s.x, grad, &mut dx);
        }
        add(&mut dy, &unnorm(&s.x, s.scale[0], dx), 1.);
        dy
    }
}

pub(super) struct Transformer {
    w: Vec<Frame>,
    g: Vec<Frame>,
    layers: Vec<Layer>,
    h: [Frame; LEN],
    scale: [f32; LEN],
}
fn row(x: Signal) -> Option<usize> {
    match x {
        Signal::Start => Some(256),
        Signal::Symbol(b) => Some(b as usize),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn causal_cache_and_finite_differences() -> Result<()> {
        for task in ["motion", "language"] {
            let mut model = Transformer::new(73, 2);
            let mut previous = Signal::Start;
            let pairs = std::array::from_fn(|i| {
                let y = sensor(task, (i * 17 % 64) as u8);
                (std::mem::replace(&mut previous, y), y)
            });
            let loss = |m: &mut Transformer| {
                let mut sum = 0.;
                for (t, &(x, y)) in pairs.iter().enumerate() {
                    m.forward(t, x);
                    sum += match y {
                        Signal::Channels(v) => m
                            .channels(t)
                            .iter()
                            .zip(v)
                            .map(|(a, b)| f64::from(a - b).powi(2) * 0.5)
                            .sum::<f64>(),
                        Signal::Symbol(b) => -f64::from(m.symbols(t)[b as usize]).ln(),
                        _ => unreachable!(),
                    };
                }
                sum
            };
            model.train(&pairs, 0.)?;
            let expected = model.symbols(4);
            for t in 5..LEN {
                model.forward(t, Signal::Symbol(222));
            }
            for (i, &(x, _)) in pairs[..5].iter().enumerate() {
                model.forward(i, x);
            }
            assert_eq!(expected, model.symbols(4));
            for r in [
                256,
                POS + 4,
                OUT,
                VECTOR,
                BLOCK + Q,
                BLOCK + K,
                BLOCK + V,
                BLOCK + O,
                BLOCK + 5 * D,
                BLOCK + WIDTH + 6 * D,
            ] {
                let j = (0..D)
                    .max_by(|&a, &b| model.g[r][a].abs().total_cmp(&model.g[r][b].abs()))
                    .unwrap();
                let old = model.w[r][j];
                let epsilon = 0.001;
                model.w[r][j] = old + epsilon;
                let plus = loss(&mut model);
                model.w[r][j] = old - epsilon;
                let minus = loss(&mut model);
                model.w[r][j] = old;
                let measured = (plus - minus) / (2. * f64::from(epsilon));
                let analytic = f64::from(model.g[r][j]);
                assert!(
                    (measured - analytic).abs() < 0.009 + 0.025 * analytic.abs(),
                    "{task} row {r}: {measured} vs {analytic}"
                );
            }
        }
        Ok(())
    }
}
impl Transformer {
    pub fn new(mut seed: u64, depth: usize) -> Self {
        // Match the substrate symbol tables at initialization.
        let mut w = vec![ZERO; BLOCK + depth * WIDTH];
        let mut sample = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32 / 16777216. - 0.5) * 0.5
        };
        for r in 0..BLOCK {
            if (POS..OUT).contains(&r) {
                continue;
            }
            for a in &mut w[r] {
                *a = sample();
            }
        }
        w[BIAS..VECTOR].fill(ZERO);
        for r in (POS..OUT).chain(BLOCK..w.len()) {
            for a in &mut w[r] {
                *a = sample() * if r < BLOCK { 0.25 } else { 1. };
            }
        }
        let layers = (0..depth)
            .map(|_| Layer {
                steps: vec![Step::default(); LEN],
                adj: vec![AttentionGrad::default(); LEN],
            })
            .collect();
        Self {
            g: vec![ZERO; w.len()],
            w,
            layers,
            h: [ZERO; LEN],
            scale: [0.; LEN],
        }
    }
    pub fn parameters(&self) -> usize {
        self.w.len() * D
    }
    pub fn forward(&mut self, t: usize, input: Signal) {
        let mut x = match input {
            Signal::Channels(f) => f,
            _ => self.w[row(input).unwrap()].map(f32::tanh),
        };
        add(&mut x, &self.w[POS + t], 1.);
        for (l, layer) in self.layers.iter_mut().enumerate() {
            x = layer.forward(t, &self.w[BLOCK + l * WIDTH..], x);
        }
        self.h[t] = norm(x, &mut self.scale[t]);
    }
    pub fn symbols(&self, t: usize) -> [f32; 256] {
        let mut p = std::array::from_fn(|i| {
            dot(&self.w[OUT + i], &self.h[t]) + self.w[BIAS + i / D][i % D]
        });
        softmax(&mut p);
        p
    }
    pub fn channels(&self, t: usize) -> Frame {
        std::array::from_fn(|j| dot(&self.w[VECTOR + j], &self.h[t]).tanh())
    }
    pub fn train(&mut self, pairs: &[(Signal, Signal); LEN], lr: f32) -> Result<()> {
        // Episodes in this control have a single output interface.
        let vectors = matches!(pairs[0].1, Signal::Channels(_));
        let heads = if vectors { VECTOR..BLOCK } else { OUT..VECTOR };
        self.g[heads.clone()].fill(ZERO);
        self.g[POS..OUT].fill(ZERO);
        self.g[BLOCK..].fill(ZERO);
        let mut used = [false; 257];
        for (t, &(input, _)) in pairs.iter().enumerate() {
            if let Some(r) = row(input) {
                used[r] = true;
                self.g[r] = ZERO;
            }
            self.forward(t, input);
        }
        for layer in &mut self.layers {
            layer.adj.fill(AttentionGrad::default());
        }
        for (t, &(input, target)) in pairs.iter().enumerate().rev() {
            let mut dh = ZERO;
            match target {
                Signal::Channels(y) => {
                    let p = self.channels(t);
                    for i in 0..D {
                        let d = (p[i] - y[i]) * (1. - p[i] * p[i]);
                        add(&mut dh, &self.w[VECTOR + i], d);
                        add(&mut self.g[VECTOR + i], &self.h[t], d);
                    }
                }
                Signal::Symbol(b) => {
                    let mut p = self.symbols(t);
                    p[b as usize] -= 1.;
                    for (i, &d) in p.iter().enumerate() {
                        self.g[BIAS + i / D][i % D] += d;
                        add(&mut dh, &self.w[OUT + i], d);
                        add(&mut self.g[OUT + i], &self.h[t], d);
                    }
                }
                Signal::Start => unreachable!(),
            }
            dh = unnorm(&self.h[t], self.scale[t], dh);
            for (l, layer) in self.layers.iter_mut().enumerate().rev() {
                let i = BLOCK + l * WIDTH;
                dh = layer.backward(t, &self.w[i..], &mut self.g[i..], dh);
            }
            self.g[POS + t] = dh;
            if let Some(r) = row(input) {
                for (j, &d) in dh.iter().enumerate() {
                    self.g[r][j] += d * (1. - self.w[r][j].tanh().powi(2));
                }
            }
        }
        let end = self.w.len();
        let active = || {
            (0..POS)
                .filter(|&i| used[i])
                .chain(POS..OUT)
                .chain(heads.clone())
                .chain(BLOCK..end)
        };
        let norm = active()
            .map(|i| dot(&self.g[i], &self.g[i]))
            .sum::<f32>()
            .sqrt();
        if !norm.is_finite() {
            return Err("nonfinite Transformer gradient".into());
        }
        let eta = lr / norm.max(LEN as f32);
        for r in active() {
            for j in 0..D {
                self.w[r][j] = (self.w[r][j] - eta * self.g[r][j]).clamp(-8., 8.);
            }
        }
        Ok(())
    }
}
