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
    pub forecast_updates:usize,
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
    fn at<const W:usize>(self,i:usize)->f32{
        if i<Layout::<W>::DECODE{self.encoder}
        else if i<Layout::<W>::FORECAST{self.decoder}
        else if i<Layout::<W>::BASE{self.forecast}
        else if (Layout::<W>::KEY..Layout::<W>::KEY+W).contains(&((i-Layout::<W>::BASE)%Layout::<W>::LOCAL)){self.router}
        else{self.recurrent}
    }
}

/// Scratch belongs to one trainer. No activation history lives in a checkpoint.
#[derive(Default)]
pub struct Trainer<const W:usize> {
    credit: Credit,
    horizon: usize,
    reset_interval: usize,
    forecast_decode: f32,
    forecast_stride:usize,
    smoothing:f32,
    rates: Rates,
    cuts: Vec<bool>,
    steps: Vec<Step<W>>,
    pub(super) grad: Vec<f32>,
    adj: Vec<Traces<W>>,
    touched: Vec<usize>,
    slots: Vec<usize>,
    rows: Vec<usize>,
}

fn outer<const W:usize>(grad: &mut [f32], w: &[f32], x: &[f32; W], up: f32, dx: &mut [f32; W]) {
    let grad = &mut grad[..W];
    let w = &w[..W];
    for j in 0..W {
        grad[j] += up * x[j];
        dx[j] += up * w[j];
    }
}

fn factor_reverse<const W:usize>(g:&mut[f32],w:&[f32],x:&[f32;W],dy:&[f32;W],dx:&mut[f32;W]){
    let z:[f32;RANK]=std::array::from_fn(|r|dot(&w[r*W..][..W],x));
    let mut dz=[0.;RANK];
    for(j,&d)in dy.iter().enumerate(){
        for r in 0..RANK{
            let i=RANK*W+j*RANK+r;
            g[i]+=d*z[r];dz[r]+=d*w[i];
        }
    }
    for r in 0..RANK{outer(&mut g[r*W..],&w[r*W..],x,dz[r],dx);}
}

impl<const W:usize> Trainer<W> {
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

    /// Uniform label smoothing over the full symbol interface. It changes
    /// training gradients only, not evaluation or the output vocabulary.
    pub fn with_smoothing(mut self,weight:f32)->Result<Self>{
        if !(0.0..=0.25).contains(&weight){return Err("smoothing must be in [0,0.25]".into());}
        self.smoothing=weight;Ok(self)
    }
    /// Sample forecast decoder work deterministically by lifetime index.
    /// Weights are rescaled in expectation; default one scores every symbol.
    pub fn with_forecast_stride(mut self,stride:usize)->Result<Self>{
        if !(1..=4).contains(&stride){return Err("forecast stride must be 1..=4".into());}
        self.forecast_stride=stride;Ok(self)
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
        net: &mut Fabric<W>,
        state: &mut FabricState<W>,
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
        self.grad.truncate(Layout::<W>::BASE);
        self.grad.resize(Layout::<W>::BASE, 0.);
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
                    self.grad[i * W..(i + 1) * W].fill(0.);
                }
            }
            symbols |= matches!(b, Signal::Symbol(_));
            vectors |= matches!(b, Signal::Channels(_));
            let step = net.forward(state, a);
            for g in [Some(step.group),step.coarse].into_iter().flatten(){
            if self.slots[g] == usize::MAX {
                self.slots[g] = self.touched.len();
                self.touched.push(g);
                self.grad.resize(local_at::<W>(self.touched.len()), 0.);
                self.adj.push(Traces::default());
            }
            }
            self.steps.push(step);
        }
        let adapters = [
            symbols.then_some(Layout::<W>::DECODE..Layout::<W>::VECTOR),
            vectors.then_some(Layout::<W>::VECTOR..Layout::<W>::FORECAST),
            (net.config.latent_weight > 0.).then_some(Layout::<W>::FORECAST..Layout::<W>::BASE),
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
                .map(|&i| i * W..(i + 1) * W)
                .chain(adapters.iter().flatten().cloned())
        };
        let blocks = || {
            self.touched
                .iter()
                .enumerate()
                .map(|(s, &g)| (local_at::<W>(g), local_at::<W>(s)..local_at::<W>(s + 1)))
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
                    let rate=self.rates.at::<W>(start+i);
                    if rate>0.{*w=(*w-eta*rate*d).clamp(-8.,8.);}
                }
            }
        }
        net.progress(n, surprise);
        Ok(loss)
    }

    fn reverse(&mut self, net: &Fabric<W>, pairs: &[(Signal, Signal)]) -> Loss {
        let mut loss = Loss::default();
        let mut next_h = [0.; W];
        let mut next_prediction = [0.; W];
        let mut next_encoded=[0.;W];
        let w = &net.weights;
        let grad = &mut self.grad;
        for (index, (t, &(_, target))) in self.steps.iter().zip(pairs).enumerate().rev() {
            let mut dh = next_h;
            match target {
                Signal::Symbol(b) => {
                    let mut probs = net.distribution(&t.h);
                    loss.symbols += 1;
                    loss.nats -= f64::from(probs[b as usize].max(1e-30)).ln();
                    if self.smoothing>0.{
                        for p in &mut probs{*p-=self.smoothing/256.;}
                        probs[b as usize]-=1.-self.smoothing;
                    }else{probs[b as usize]-=1.;}
                    for (j, &d) in probs.iter().enumerate() {
                        grad[Layout::<W>::BIAS + j] += d;
                        let i = Layout::<W>::DECODE + j * W;
                        outer(&mut grad[i..], &w[i..], &t.h, d, &mut dh);
                    }
                }
                Signal::Channels(y) => {
                    loss.vectors += 1;
                    let pred:Frame=std::array::from_fn(|j|dot(&w[Layout::<W>::VECTOR+j*W..][..W],&t.h).tanh());
                    for j in 0..D {
                        let d = pred[j] - y[j];
                        loss.squared_error += f64::from(d * d) / D as f64;
                        let i = Layout::<W>::VECTOR + j * W;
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
            let stride=self.forecast_stride.max(1);
            let sample=||{
                if stride==1{return true;}
                let mut hash=net.steps.wrapping_add(index as u64)^net.config.seed;
                hash=(hash^(hash>>30)).wrapping_mul(0xbf58476d1ce4e5b9);
                hash=(hash^(hash>>27)).wrapping_mul(0x94d049bb133111eb);
                hash^=hash>>31;
                hash%stride as u64==0
            };
            if self.forecast_decode > 0. && sample() {
                if let Signal::Symbol(b) = target {
                    loss.forecast_updates+=1;
                    let mut p = net.distribution(&t.forecast);
                    loss.forecast_symbol_nats -= f64::from(p[b as usize].max(1e-30)).ln();
                    p[b as usize] -= 1.;
                    for (j, &d) in p.iter().enumerate() {
                        let d = d * self.forecast_decode * stride as f32;
                        grad[Layout::<W>::BIAS + j] += d;
                        let i = Layout::<W>::DECODE + j * W;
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
                    z[i] = project(&w[Layout::<W>::FORECAST..], &z[i - 1]);
                }
                let mut dz = [0.; W];
                for i in (1..k).rev() {
                    if (i + 1).is_power_of_two() {
                        let y = encoding(index+i);
                        loss.auxiliary_targets += 1;
                        for j in 0..W {
                            dz[j] += 0.5 * net.config.latent_weight * (z[i][j] - y[j]);
                        }
                    }
                    let mut prev = [0.; W];
                    for j in 0..W {
                        let at = Layout::<W>::FORECAST + j * W;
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
                for j in 0..W {
                    next_prediction[j] += dz[j];
                }
            }
            let mut error = 0.;
            for j in 0..W {
                let d = t.forecast[j] - expected[j];
                error += d * d;
                loss.latent_error += f64::from(d * d) / W as f64;
                if net.config.latent_weight > 0. {
                    let delta = (net.config.latent_weight * d + next_prediction[j])
                        * (1. - t.forecast[j] * t.forecast[j]);
                    let i = Layout::<W>::FORECAST + j * W;
                    outer(&mut grad[i..], &w[i..], &t.h, delta, &mut dh);
                }
            }
            let at = local_at::<W>(t.group);
            let slot = self.slots[t.group];
            if self.credit == Credit::Selective && net.steps > 0 && error < net.recent * W as f32 {
                // Hold this population and embedding fixed. Cut the path
                // through its state, but keep direct readout supervision.
                next_h = [0.; W];
                next_prediction = [0.; W];
                self.adj[slot] = Traces::default();
                next_encoded=[0.;W];
                continue;
            }
            loss.population_updates += 1;
            let mut dx = [0.; W];
            let mut de = [0.; W];
            let mut prior = [0.; W];
            let mut gain = 0.;
            let adj = &mut self.adj[slot];
            let block = &mut grad[local_at::<W>(slot)..local_at::<W>(slot + 1)];
            let mut drives=[0.;W];
            for j in 0..W {
                let k = at + Layout::<W>::KEY + j;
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
                    let da = (dc * (t.v[j] - t.old.chemical[j]) + db * w[k + 5 * W]) * a * (1. - a);
                    block[Layout::<W>::KEY + j + 4 * W] += db;
                    block[Layout::<W>::KEY + j + 5 * W] += db * a;
                    block[Layout::<W>::KEY + j + W] += da;
                    block[Layout::<W>::KEY + j + 2 * W] += da * t.v[j];
                    block[Layout::<W>::KEY + j + 3 * W] += da * t.error[j].abs();
                    de[j] = da * w[k + 3 * W] * t.error[j].signum();
                    signal += dc * a + da * w[k + 2 * W];
                    adj.protein[j] = dp * (1. - b);
                    adj.chemical[j] = dc * (1. - a);
                }
                let drive = signal * (1. - t.v[j] * t.v[j]);
                if net.architecture.factorized{drives[j]=drive;}else{
                    let i=at+j*W;
                    outer(&mut block[j*W..],&w[i..],&t.x,drive,&mut dx);
                    outer(&mut block[j*W+Layout::<W>::M..],&w[i+Layout::<W>::M..],&t.context,drive,&mut prior);
                }
                if net.config.retention {
                    block[Layout::<W>::KEY + j + 6 * W] += drive * t.x[j] * t.old.chemical[j];
                    dx[j] += drive * w[k + 6 * W] * t.old.chemical[j];
                    adj.chemical[j] += drive * w[k + 6 * W] * t.x[j];
                    adj.protein[j] += 0.2 * drive;
                }
            }
            if net.architecture.factorized{
                factor_reverse(block,&w[at..],&t.x,&drives,&mut dx);
                factor_reverse(&mut block[Layout::<W>::M..],&w[at+Layout::<W>::M..],&t.context,&drives,&mut prior);
            }
            // Fast binding activity is deliberately detached from weight
            // gradients. The recurrent projections learn to use its readout.
            // The winning key learns through gain. Discrete selection is detached.
            outer(
                &mut block[Layout::<W>::KEY..],
                &w[at + Layout::<W>::KEY..],
                &t.x,
                gain * t.gain * (1. - t.gain),
                &mut dx,
            );
            if let Some(g)=t.coarse{
                let slot=self.slots[g];
                let at=local_at::<W>(g)+Layout::<W>::KEY;
                outer(&mut grad[local_at::<W>(slot)+Layout::<W>::KEY..],&w[at..],&t.x,0.5*gain*t.gain*(1.-t.gain),&mut dx);
            }
            let u = t.encoded;
            for j in 0..W {
                let d = dx[j] * (1. - t.x[j] * t.x[j]);
                next_h[j] = prior[j] + d * (0.4 + 0.15 * u[j]);
                next_prediction[j] = -(de[j] + 0.25 * d);
                if let Some(row) = t.input.row() {
                    let direct=d*(1.25+0.15*t.prior[j])+de[j];
                    let extra=if t.related{0.25*d*(1.+t.previous[j])+0.5*prior[j]}else{0.};
                    let input_grad=if net.architecture.relational{direct+extra+next_encoded[j]}else{direct};
                    grad[row*W+j]+=input_grad*(1.-u[j]*u[j]);
                }
                next_encoded[j]=if t.related{0.25*d*(u[j]-1.)-0.5*prior[j]}else{0.};
            }
            if self.cuts[index] || matches!(self.credit,Credit::Local|Credit::SharedLocal) {
                next_h = [0.; W];
                next_prediction = [0.; W];
                next_encoded=[0.;W];
            }
            if self.credit == Credit::Local {
                *adj = Traces::default();
            }
        }
        loss
    }
}

impl<const W:usize> Fabric<W> {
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
            || self.stage < self.config.growth_window.saturating_mul(if self.architecture.mature_growth{4}else{1})
            || self.recent >= (if self.architecture.mature_growth{0.85}else{0.95}) * self.reference
        {
            return;
        }
        // Inherit a trained transformation. Perturb only the competing key
        // so parent and child can specialize on different contexts.
        let end = (if self.architecture.mature_growth{self.live+1}else if self.architecture.gradual_growth{self.live+(self.live/4).max(1)}else{self.live*2}).min(self.config.populations);
        let mut rng = Rng::new(self.config.seed ^ self.steps);
        for g in self.live..end {
            let parent = g - self.live;
            self.weights
                .copy_within(local_at::<W>(parent)..local_at::<W>(parent + 1), local_at::<W>(g));
            for x in &mut self.weights[local_at::<W>(g) + Layout::<W>::KEY..][..W] {
                *x = (*x + 0.06 * (rng.float() - 0.5)).clamp(-8., 8.);
            }
        }
        self.live = end;
        self.stage = 0;
    }
}
