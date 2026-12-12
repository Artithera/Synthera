use super::*;

#[derive(Default, Debug)]
pub struct Loss {
    pub symbols: usize,
    pub nats: f64,
    pub vectors: usize,
    pub squared_error: f64,
    pub latent_error: f64,
    pub auxiliary_targets: usize,
    pub population_updates: usize,
    pub shared_resets: usize,
    pub forecast_symbol_nats: f64,
}

/// Credit affects training only. All policies use the same causal forward pass.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum Credit {
    #[default]
    Full,
    /// Differentiate each transition with its previous state held fixed.
    Local,
    /// Stop shared temporal credit while retaining local population credit.
    /// Direct objectives and population gradients are never skipped.
    SharedLocal,
    /// Stop temporal credit and skip local updates on familiar transitions.
    Selective,
}

/// Optional component step multipliers. The joint gradient is clipped before
/// these rates are applied. All ones preserve the ordinary optimizer.
#[derive(Clone,Copy,Debug,PartialEq)]
pub struct Rates {
    pub encoder:f32,
    pub decoder:f32,
    pub forecast:f32,
    pub recurrent:f32,
    pub router:f32,
}
impl Default for Rates {
    fn default()->Self{Self{encoder:1.,decoder:1.,forecast:1.,recurrent:1.,router:1.}}
}
impl Rates {
    fn validate(self)->Result<()>{
        if [self.encoder,self.decoder,self.forecast,self.recurrent,self.router].into_iter().all(|r|(0.0..=1.0).contains(&r)){Ok(())}
        else{Err("component learning rate multipliers must be in [0,1]".into())}
    }
    fn at(self,i:usize)->f32{
        if i<DECODE{self.encoder}
        else if i<FORECAST{self.decoder}
        else if i<BASE{self.forecast}
        else if (KEY..KEY+D).contains(&((i-BASE)%LOCAL)){self.router}
        else{self.recurrent}
    }
}

/// Scratch belongs to one trainer. No activation history lives in a checkpoint.
#[derive(Default)]
pub struct Learner {
    credit: Credit,
    horizon: usize,
    reset_interval: usize,
    forecast_decode: f32,
    rates: Rates,
    cuts: Vec<bool>,
    steps: Vec<Step>,
    pub(super) grad: Vec<f32>,
    adj: Vec<Traces>,
    touched: Vec<usize>,
    slots: Vec<usize>,
    rows: Vec<usize>,
}

fn outer(grad: &mut [f32], w: &[f32], x: &Frame, up: f32, dx: &mut Frame) {
    let grad = &mut grad[..D];
    let w = &w[..D];
    for j in 0..D {
        grad[j] += up * x[j];
        dx[j] += up * w[j];
    }
}

impl Learner {
    /// Optional training policy, independent of model storage. Horizon 4
    /// supervises offsets 1, 2 and 4. Horizon 1 preserves ordinary training.
    pub fn with_policy(credit: Credit, horizon: usize) -> Result<Self> {
        if !matches!(horizon, 1 | 2 | 4) {
            return Err("expected prediction horizon 1, 2 or 4".into());
        }
        Ok(Self {
            credit,
            horizon,
            ..Self::default()
        })
    }

    /// Experimental training only shared context corruption. A zero interval
    /// disables it. The episode state and its local traces remain intact.
    /// Cadence counts lifetime observations, so episode-boundary resume is exact.
    pub fn with_shared_reset(mut self, interval: usize) -> Result<Self> {
        if interval != 0 && !(2..=4096).contains(&interval) {
            return Err("shared reset interval must be zero or 2..=4096".into());
        }
        self.reset_interval = interval;
        Ok(self)
    }

    /// Supervise the forecast with the existing symbol adapter as an additional
    /// objective. No domain labels, extra weights or inference work are needed.
    /// The weight is an explicit research policy, not part of a checkpoint.
    pub fn with_forecast_decode(mut self, weight: f32) -> Result<Self> {
        if !(0.0..=1.0).contains(&weight) {
            return Err("forecast decoder weight must be in [0,1]".into());
        }
        self.forecast_decode = weight;
        Ok(self)
    }

    pub fn with_rates(mut self,rates:Rates)->Result<Self>{
        rates.validate()?;
        self.rates=rates;
        Ok(self)
    }

    /// Each pair is an observation and its desired next observation. Outputs
    /// may have a different interface from inputs. Reset State between episodes.
    pub fn train(
        &mut self,
        net: &mut Network,
        state: &mut State,
        pairs: &[(Signal, Signal)],
        lr: f32,
    ) -> Result<Loss> {
        net.check(state)?;
        if (self.horizon > 1 || self.forecast_decode > 0.) && net.config.latent_weight == 0. {
            return Err("longer horizons require latent prediction".into());
        }
        if !(1..=256).contains(&pairs.len()) || !(0.0..=1.0).contains(&lr) || lr == 0. {
            return Err("expected 1 to 256 steps and a learning rate in (0,1]".into());
        }
        let n = pairs.len() as u64;
        net.steps
            .checked_add(n)
            .ok_or("training counter overflow")?;
        for &(a, b) in pairs {
            a.validate()?;
            b.validate()?;
            if matches!(b, Signal::Start) {
                return Err("start cannot be a training target".into());
            }
        }
        self.steps.clear();
        self.cuts.clear();
        self.touched.clear();
        self.grad.truncate(BASE);
        self.grad.resize(BASE, 0.);
        self.slots.resize(net.live, usize::MAX);
        self.adj.clear();
        // Clear and scan only the adapters used in this window. Continuous
        // episodes previously paid for both 256 symbol tables at every update.
        self.rows.clear();
        let mut used = [false; 257];
        let (mut symbols, mut vectors) = (false, false);
        for (index, &(a, b)) in pairs.iter().enumerate() {
            let cut = self.reset_interval != 0
                && (net.steps + index as u64) % self.reset_interval as u64 == 0
                && state.selected.is_some();
            if cut { state.reset_shared(); }
            self.cuts.push(cut);
            if let Some(i) = a.row() {
                if !used[i] {
                    used[i] = true;
                    self.rows.push(i);
                    self.grad[i * D..(i + 1) * D].fill(0.);
                }
            }
            symbols |= matches!(b, Signal::Symbol(_));
            vectors |= matches!(b, Signal::Channels(_));
            let step = net.forward(state, a);
            let g = step.group;
            if self.slots[g] == usize::MAX {
                self.slots[g] = self.touched.len();
                self.touched.push(g);
                self.grad.resize(local(self.touched.len()), 0.);
                self.adj.push(Traces::default());
            }
            self.steps.push(step);
        }
        let adapters = [
            symbols.then_some(DECODE..VECTOR),
            vectors.then_some(VECTOR..FORECAST),
            (net.config.latent_weight > 0.).then_some(FORECAST..BASE),
        ];
        for r in adapters.iter().flatten() {
            self.grad[r.clone()].fill(0.);
        }
        let mut loss = self.reverse(net, pairs);
        loss.shared_resets = self.cuts.iter().filter(|&&cut| cut).count();
        for &g in &self.touched {
            self.slots[g] = usize::MAX;
        }
        // Preserve the original flat reduction order for clipping. Skipping
        // unused rows must not change the scale of the gradient.
        self.rows.sort_unstable();
        let shared = || {
            self.rows
                .iter()
                .map(|&i| i * D..(i + 1) * D)
                .chain(adapters.iter().flatten().cloned())
        };
        let blocks = || {
            self.touched
                .iter()
                .enumerate()
                .map(|(s, &g)| (local(g), local(s)..local(s + 1)))
        };
        let shared_norm = shared()
            .flat_map(|r| &self.grad[r])
            .map(|x| x * x)
            .sum::<f32>();
        let norm = std::iter::once(shared_norm)
            .chain(blocks().map(|(_, r)| self.grad[r].iter().map(|x| x * x).sum::<f32>()))
            .sum::<f32>()
            .sqrt();
        if !norm.is_finite() {
            return Err("nonfinite substrate gradient".into());
        }
        let surprise = (loss.latent_error / n as f64) as f32;
        // Use a lagged surprise baseline. The update cannot change a scored
        // prediction. Stable observations still receive a nonzero update.
        let factor = if net.config.plasticity && net.steps > 0 {
            ((surprise + 0.01) / (net.recent + 0.01))
                .sqrt()
                .clamp(0.5, 1.5)
        } else {
            1.
        };
        let eta = lr * factor / (n as f32).max(norm);
        if self.rates==Rates::default(){
            for (start, r) in shared().map(|r| (r.start, r)).chain(blocks()) {
                for (w, d) in net.weights[start..start + r.len()].iter_mut().zip(&self.grad[r]) {
                    *w = (*w - eta * d).clamp(-8., 8.);
                }
            }
        }else{
            for (start,r) in shared().map(|r|(r.start,r)).chain(blocks()){
                for (i,(w,d)) in net.weights[start..start+r.len()].iter_mut().zip(&self.grad[r]).enumerate(){
                    let rate=self.rates.at(start+i);
                    if rate>0.{*w=(*w-eta*rate*d).clamp(-8.,8.);}
                }
            }
        }
        net.progress(n, surprise);
        Ok(loss)
    }

    fn reverse(&mut self, net: &Network, pairs: &[(Signal, Signal)]) -> Loss {
        let mut loss = Loss::default();
        let mut next_h = [0.; D];
        let mut next_prediction = [0.; D];
        let w = &net.weights;
        let grad = &mut self.grad;
        for (index, (t, &(_, target))) in self.steps.iter().zip(pairs).enumerate().rev() {
            let mut dh = next_h;
            match target {
                Signal::Symbol(b) => {
                    let mut probs = net.distribution(&t.h);
                    loss.symbols += 1;
                    loss.nats -= f64::from(probs[b as usize].max(1e-30)).ln();
                    probs[b as usize] -= 1.;
                    for (j, &d) in probs.iter().enumerate() {
                        grad[BIAS + j] += d;
                        let i = DECODE + j * D;
                        outer(&mut grad[i..], &w[i..], &t.h, d, &mut dh);
                    }
                }
                Signal::Channels(y) => {
                    loss.vectors += 1;
                    let pred = project(&w[VECTOR..], &t.h);
                    for j in 0..D {
                        let d = pred[j] - y[j];
                        loss.squared_error += f64::from(d * d) / D as f64;
                        let i = VECTOR + j * D;
                        outer(
                            &mut grad[i..],
                            &w[i..],
                            &t.h,
                            d * (1. - pred[j] * pred[j]),
                            &mut dh,
                        );
                    }
                }
                Signal::Start => unreachable!(),
            }
            if self.forecast_decode > 0. {
                if let Signal::Symbol(b) = target {
                    let mut p = net.distribution(&t.forecast);
                    loss.forecast_symbol_nats -= f64::from(p[b as usize].max(1e-30)).ln();
                    p[b as usize] -= 1.;
                    for (j, &d) in p.iter().enumerate() {
                        let d = d * self.forecast_decode;
                        grad[BIAS + j] += d;
                        let i = DECODE + j * D;
                        outer(&mut grad[i..], &w[i..], &t.forecast, d, &mut next_prediction);
                    }
                }
            }
            // Stop the target gradient. A prediction also affects the next
            // residual, whose derivative is carried through this window.
            let encoding=|i:usize|{
                let target=pairs[i].1;
                // Reuse the exact encoding already computed by the following
                // transition if this is a contiguous observation stream.
                self.steps.get(i+1).filter(|s|s.input==target)
                    .map_or_else(||net.encode(target),|s|s.encoded)
            };
            let expected = encoding(index);
            // Reuse the one step map for a closed latent rollout. The future
            // observations enter only the loss, never routing or state.
            if self.horizon > 1 {
                let k = match self.horizon.min(pairs.len() - index) {
                    3 => 2,
                    n => n,
                };
                let mut z = [t.forecast; 4];
                for i in 1..k {
                    z[i] = project(&w[FORECAST..], &z[i - 1]);
                }
                let mut dz = [0.; D];
                for i in (1..k).rev() {
                    if (i + 1).is_power_of_two() {
                        let y = encoding(index+i);
                        loss.auxiliary_targets += 1;
                        for j in 0..D {
                            dz[j] += 0.5 * net.config.latent_weight * (z[i][j] - y[j]);
                        }
                    }
                    let mut prev = [0.; D];
                    for j in 0..D {
                        let at = FORECAST + j * D;
                        outer(
                            &mut grad[at..],
                            &w[at..],
                            &z[i - 1],
                            dz[j] * (1. - z[i][j].powi(2)),
                            &mut prev,
                        );
                    }
                    dz = prev;
                }
                for j in 0..D {
                    next_prediction[j] += dz[j];
                }
            }
            let mut error = 0.;
            for j in 0..D {
                let d = t.forecast[j] - expected[j];
                error += d * d;
                loss.latent_error += f64::from(d * d) / D as f64;
                if net.config.latent_weight > 0. {
                    let delta = (net.config.latent_weight * d + next_prediction[j])
                        * (1. - t.forecast[j] * t.forecast[j]);
                    let i = FORECAST + j * D;
                    outer(&mut grad[i..], &w[i..], &t.h, delta, &mut dh);
                }
            }
            let at = local(t.group);
            let slot = self.slots[t.group];
            if self.credit == Credit::Selective && net.steps > 0 && error < net.recent * D as f32 {
                // Hold this population and embedding fixed. Cut the path
                // through its state, but keep direct readout supervision.
                next_h = [0.; D];
                next_prediction = [0.; D];
                self.adj[slot] = Traces::default();
                continue;
            }
            loss.population_updates += 1;
            let mut dx = [0.; D];
            let mut de = [0.; D];
            let mut prior = [0.; D];
            let mut gain = 0.;
            let adj = &mut self.adj[slot];
            let block = &mut grad[local(slot)..local(slot + 1)];
            for j in 0..D {
                let k = at + KEY + j;
                let dz = dh[j] * (1. - t.h[j] * t.h[j]);
                dx[j] += dz;
                gain += dz * (t.v[j] + 0.6 * t.new.chemical[j] + 0.4 * t.new.protein[j]);
                let dv = dz * t.gain;
                let mut signal = dv;
                if net.config.retention {
                    let (a, b) = (t.fast[j], t.slow[j]);
                    let dp = adj.protein[j] + 0.4 * dv;
                    let db = dp * (t.new.chemical[j] - t.old.protein[j]) * b * (1. - b);
                    let dc = adj.chemical[j] + 0.6 * dv + b * dp;
                    let da = (dc * (t.v[j] - t.old.chemical[j]) + db * w[k + 5 * D]) * a * (1. - a);
                    block[KEY + j + 4 * D] += db;
                    block[KEY + j + 5 * D] += db * a;
                    block[KEY + j + D] += da;
                    block[KEY + j + 2 * D] += da * t.v[j];
                    block[KEY + j + 3 * D] += da * t.error[j].abs();
                    de[j] = da * w[k + 3 * D] * t.error[j].signum();
                    signal += dc * a + da * w[k + 2 * D];
                    adj.protein[j] = dp * (1. - b);
                    adj.chemical[j] = dc * (1. - a);
                }
                let drive = signal * (1. - t.v[j] * t.v[j]);
                let i = at + j * D;
                outer(&mut block[j * D..], &w[i..], &t.x, drive, &mut dx);
                outer(
                    &mut block[j * D + M..],
                    &w[i + M..],
                    &t.prior,
                    drive,
                    &mut prior,
                );
                if net.config.retention {
                    block[KEY + j + 6 * D] += drive * t.x[j] * t.old.chemical[j];
                    dx[j] += drive * w[k + 6 * D] * t.old.chemical[j];
                    adj.chemical[j] += drive * w[k + 6 * D] * t.x[j];
                    adj.protein[j] += 0.2 * drive;
                }
            }
            // The winning key learns through gain. Discrete selection is detached.
            outer(
                &mut block[KEY..],
                &w[at + KEY..],
                &t.x,
                gain * t.gain * (1. - t.gain),
                &mut dx,
            );
            let u = t.encoded;
            for j in 0..D {
                let d = dx[j] * (1. - t.x[j] * t.x[j]);
                next_h[j] = prior[j] + d * (0.4 + 0.15 * u[j]);
                next_prediction[j] = -(de[j] + 0.25 * d);
                if let Some(row) = t.input.row() {
                    grad[row * D + j] +=
                        (d * (1.25 + 0.15 * t.prior[j]) + de[j]) * (1. - u[j] * u[j]);
                }
            }
            if self.cuts[index] || matches!(self.credit,Credit::Local|Credit::SharedLocal) {
                next_h = [0.; D];
                next_prediction = [0.; D];
            }
            if self.credit == Credit::Local {
                *adj = Traces::default();
            }
        }
        loss
    }
}

impl Network {
    pub(super) fn progress(&mut self, n: u64, error: f32) {
        self.steps += n;
        self.stage += n;
        if self.stage == n {
            self.reference = error;
            self.recent = error;
        } else {
            self.recent += 0.1 * (error - self.recent);
        }
        if self.live >= self.config.populations
            || self.config.growth_window == 0
            || self.stage < self.config.growth_window
            || self.recent >= 0.95 * self.reference
        {
            return;
        }
        // Inherit a trained transformation. Perturb only the competing key
        // so parent and child can specialize on different contexts.
        let end = (self.live * 2).min(self.config.populations);
        let mut rng = Rng::new(self.config.seed ^ self.steps);
        for g in self.live..end {
            let parent = g - self.live;
            self.weights
                .copy_within(local(parent)..local(parent + 1), local(g));
            for x in &mut self.weights[local(g) + KEY..][..D] {
                *x = (*x + 0.06 * (rng.float() - 0.5)).clamp(-8., 8.);
            }
        }
        self.live = end;
        self.stage = 0;
    }
}
