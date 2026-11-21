use super::{Architecture, Config, Session, VOCAB};

pub(super) struct Net {
    pub w: Vec<f32>,
    pub rms: Vec<f32>,
    config: Config,
    rec: usize,
    head: usize,
    bias: usize,
}

pub(super) struct Frame {
    input: usize,
    prev: Vec<f32>,
    slow: Vec<f32>,
    new: Vec<f32>,
    proposal: Vec<f32>,
    pub active: Vec<usize>,
    rates: Vec<f32>,
    trace_rates: Vec<f32>,
    pub error: [f32; VOCAB],
}

pub(super) fn random(s: &mut u64) -> f32 {
    *s = s.wrapping_add(0x9e3779b97f4a7c15);
    let mut v = *s;
    v = (v ^ (v >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94d049bb133111eb);
    ((v ^ (v >> 31)) >> 40) as f32 / 16_777_216.
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Net {
    pub fn new(c: Config) -> Self {
        if c.architecture == Architecture::Counts {
            return Self { w: vec![], rms: vec![], config: c, rec: 0, head: 0, bias: 0 };
        }
        let h = c.width;
        let rec = (VOCAB + 1) * h;
        let head = rec + if c.architecture == Architecture::Dense { h * h } else { 6 * h };
        let bias = head + h * VOCAB;
        let mut seed = c.seed;
        let mut w: Vec<f32> = (0..bias + VOCAB)
            .map(|_| (random(&mut seed) - 0.5) * 0.40)
            .collect();
        let scale = 1.0 / (h as f32).sqrt();
        for v in &mut w[head..bias] { *v *= 4.0 * scale; }
        if c.architecture == Architecture::Dense {
            for v in &mut w[rec..head] { *v *= 5.0 * scale; }
        } else {
            // Learned electrochemical couplings, update gate and slow molecular trace.
            for i in 0..h {
                w[rec + 6 * i] += 0.45;
                w[rec + 6 * i + 4] = -0.5;
                w[rec + 6 * i + 5] = 2.75;
            }
        }
        w[bias..].fill(0.0);
        let rms = vec![0.0; w.len()];
        Self { w, rms, config: c, rec, head, bias }
    }

    pub fn forward(&self, s: &mut Session) -> Frame {
        if self.config.architecture == Architecture::Counts {
            return Frame {
                input: s.prev(), prev: vec![], slow: vec![], new: vec![],
                proposal: vec![], active: vec![], rates: vec![],
                trace_rates: vec![], error: [1.0 / 256.0; 256],
            };
        }
        let h = self.config.width;
        let input = s.prev();
        let prev = s.h.clone();
        let slow = s.trace.clone();
        let embed = &self.w[input * h..(input + 1) * h];
        let mut proposal = vec![0.0; h];
        let mut rates = vec![0.0; h];
        let mut trace_rates = vec![0.0; h];
        let mut active = Vec::with_capacity(h);

        if self.config.architecture == Architecture::Dense {
            for i in 0..h {
                let row = &self.w[self.rec + i * h..self.rec + (i + 1) * h];
                let dot: f32 = row.iter().zip(&prev).map(|(a, b)| a * b).sum();
                proposal[i] = (embed[i] + dot).tanh();
                s.h[i] = proposal[i];
                rates[i] = 1.0;
                active.push(i);
            }
        } else {
            // Sparse populations compete using learned excitation and evolving traces.
            let mut rank: Vec<_> = (0..h / 8).map(|g| {
                let energy: f32 = (g * 8..g * 8 + 8)
                    .map(|i| (embed[i] + 0.35 * slow[i]).abs()).sum();
                (g, energy)
            }).collect();
            rank.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let k = (self.config.groups + usize::from(s.surprise > 0.57)).min(rank.len());
            for v in &mut s.h { *v *= 0.96; }
            for &(g, _) in &rank[..k] {
                for i in g * 8..g * 8 + 8 {
                    let r = &self.w[self.rec + 6 * i..self.rec + 6 * (i + 1)];
                    let drive = embed[i] + r[0] * prev[i]
                        + r[1] * prev[(i + h - 1) % h]
                        + r[2] * slow[i] + r[3] * slow[i] * prev[i];
                    let rate = sigmoid(r[4] + 1.5 * (s.surprise - 0.5) + 0.4 * slow[i]);
                    let v = drive.tanh();
                    s.h[i] = prev[i] + rate * (v - prev[i]);
                    proposal[i] = v;
                    rates[i] = rate;
                    active.push(i);
                }
            }
            for i in 0..h {
                let q = sigmoid(self.w[self.rec + 6 * i + 5]);
                trace_rates[i] = q;
                s.trace[i] = q * slow[i] + (1.0 - q) * s.h[i];
            }
        }

        let mut logits = [0.0; VOCAB];
        logits.copy_from_slice(&self.w[self.bias..]);
        for &i in &active {
            let row = &self.w[self.head + i * VOCAB..self.head + (i + 1) * VOCAB];
            for (logit, weight) in logits.iter_mut().zip(row) {
                *logit += s.h[i] * weight;
            }
        }
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for v in &mut logits { *v = (*v - max).exp(); sum += *v; }
        for v in &mut logits { *v /= sum; }
        Frame { input, prev, slow, new: s.h.clone(), proposal, active, rates, trace_rates, error: logits }
    }

    // Truncated backpropagation through time. Hard top-k membership is treated as
    // fixed within each 32-step tape; all selected dynamics and slow traces train.
    pub fn update(&mut self, frames: &[Frame]) {
        if frames.is_empty() || self.w.is_empty() { return; }
        let h = self.config.width;
        let dense = self.config.architecture == Architecture::Dense;
        let mut grad = vec![0.0; self.w.len()];
        let mut dh = vec![0.0; h];
        let mut dz = vec![0.0; h];
        let mut before = vec![0.0; h];
        let mut slow_before = vec![0.0; h];
        for f in frames.iter().rev() {
            for (g, e) in grad[self.bias..].iter_mut().zip(f.error) { *g += e; }
            for &i in &f.active {
                let start = self.head + i * VOCAB;
                let mut d = 0.0;
                for ((g, &w), &e) in grad[start..start + VOCAB].iter_mut()
                    .zip(&self.w[start..start + VOCAB]).zip(&f.error) {
                    *g += e * f.new[i];
                    d += e * w;
                }
                dh[i] += d;
            }
            for i in 0..h {
                if !dense {
                    let q = f.trace_rates[i];
                    grad[self.rec + 6 * i + 5] += dz[i] * (f.slow[i] - f.new[i]) * q * (1.0 - q);
                    dh[i] += (1.0 - q) * dz[i];
                    slow_before[i] = q * dz[i];
                } else {
                    slow_before[i] = 0.0;
                }
                before[i] = if f.rates[i] == 0.0 { 0.96 * dh[i] }
                    else { (1.0 - f.rates[i]) * dh[i] };
            }
            for &i in &f.active {
                if dense {
                    let d = dh[i] * (1.0 - f.proposal[i] * f.proposal[i]);
                    grad[f.input * h + i] += d;
                    let at = self.rec + i * h;
                    for j in 0..h {
                        grad[at + j] += d * f.prev[j];
                        before[j] += d * self.w[at + j];
                    }
                } else {
                    let at = self.rec + 6 * i;
                    let j = (i + h - 1) % h;
                    let rate = f.rates[i];
                    let gate = dh[i] * (f.proposal[i] - f.prev[i]) * rate * (1.0 - rate);
                    grad[at + 4] += gate;
                    slow_before[i] += 0.4 * gate;
                    let d = dh[i] * rate * (1.0 - f.proposal[i] * f.proposal[i]);
                    grad[f.input * h + i] += d;
                    grad[at] += d * f.prev[i];
                    grad[at + 1] += d * f.prev[j];
                    grad[at + 2] += d * f.slow[i];
                    grad[at + 3] += d * f.slow[i] * f.prev[i];
                    before[i] += d * (self.w[at] + self.w[at + 3] * f.slow[i]);
                    before[j] += d * self.w[at + 1];
                    slow_before[i] += d * (self.w[at + 2] + self.w[at + 3] * f.prev[i]);
                }
            }
            std::mem::swap(&mut dh, &mut before);
            std::mem::swap(&mut dz, &mut slow_before);
        }
        let inv = 1.0 / frames.len() as f32;
        for ((w, r), g) in self.w.iter_mut().zip(&mut self.rms).zip(grad) {
            let g = (g * inv).clamp(-1.0, 1.0);
            *r = 0.985 * *r + 0.015 * g * g;
            if g != 0.0 {
                *w = (*w - self.config.rate * g / (*r + 1e-5).sqrt()).clamp(-8.0, 8.0);
            }
        }
    }
}
