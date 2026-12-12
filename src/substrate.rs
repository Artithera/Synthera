//! A sparse predictive fabric. Only adapters see symbols. The recurrent
//! transition consumes continuous vectors without modality or task IDs.
use crate::{
    model::{sigmoid, Rng},
    Result,
};
mod learning;
#[cfg(test)]
mod tests;
#[cfg(windows)]
pub use crate::train::DeviceNetwork;
pub use learning::{Credit, Learner, Loss, Rates};
pub const D: usize = 16;
pub type Frame = [f32; D];
const M: usize = D * D;
// The adapter tables are shared by all populations. No per group vocabulary.
const ENCODE: usize = 0;
const DECODE: usize = 257 * D;
const BIAS: usize = DECODE + 256 * D;
const VECTOR: usize = BIAS + 256;
const FORECAST: usize = VECTOR + M;
pub(crate) const BASE: usize = FORECAST + M;
// Population layout: local projection, context projection, route key,
// two learned retention gates and a multiplicative feedback coefficient.
const KEY: usize = 2 * M;
pub(crate) const LOCAL: usize = KEY + 7 * D;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Signal {
    Channels(Frame),
    Symbol(u8),
    Start,
}

impl Signal {
    pub(crate) fn validate(self) -> Result<()> {
        if let Self::Channels(x) = self {
            if !x.iter().all(|v| (-1.0..=1.0).contains(v)) {
                return Err(
                    "continuous observations must be finite and normalized to [-1,1]".into(),
                );
            }
        }
        Ok(())
    }
    fn row(self) -> Option<usize> {
        match self {
            Self::Symbol(b) => Some(b as usize),
            Self::Start => Some(256),
            Self::Channels(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub seed: u64,
    pub populations: usize,
    pub initial: usize,
    /// Minimum training examples per stage. Zero fixes the population.
    pub growth_window: u64,
    pub latent_weight: f32,
    pub retention: bool,
    pub plasticity: bool,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            seed: 73,
            populations: 16,
            initial: 2,
            growth_window: 512,
            latent_weight: 0.1,
            retention: true,
            plasticity: true,
        }
    }
}
impl Config {
    pub(crate) fn validate(self) -> Result<()> {
        if !(1..=1024).contains(&self.populations)
            || !(1..=self.populations).contains(&self.initial)
            || !(0.0..=1.0).contains(&self.latent_weight)
        {
            return Err("invalid population or latent prediction configuration".into());
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Default)]
struct Traces {
    chemical: Frame,
    protein: Frame,
}
#[derive(Clone)]
pub struct State {
    traces: Vec<Traces>,
    dirty:Vec<bool>,
    touched:Vec<usize>,
    representation: Frame,
    prediction: Frame,
    selected: Option<usize>,
}
impl State {
    pub fn representation(&self) -> &Frame {
        &self.representation
    }
    pub fn predicted_latent(&self) -> &Frame {
        &self.prediction
    }
    pub fn selected(&self) -> Option<usize> {
        self.selected
    }
    /// Forget shared context and its prediction without discarding local memory.
    pub fn reset_shared(&mut self) {
        self.representation = [0.; D];
        self.prediction = [0.; D];
        self.selected = None;
    }
    pub fn reset(&mut self) {
        if self.dirty.is_empty(){
            self.traces.fill(Traces::default());
        }else{
            for g in self.touched.drain(..){
                self.traces[g]=Traces::default();
                self.dirty[g]=false;
            }
        }
        self.reset_shared();
    }
}
#[derive(Clone)]
pub struct Network {
    pub(crate) config: Config,
    pub(crate) weights: Vec<f32>,
    pub(crate) live: usize,
    pub(crate) steps: u64,
    pub(crate) stage: u64,
    pub(crate) reference: f32,
    pub(crate) recent: f32,
}

fn dot(a: &[f32], b: &Frame) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn project(w: &[f32], x: &Frame) -> Frame {
    std::array::from_fn(|j| dot(&w[j * D..][..D], x).tanh())
}
fn local(group: usize) -> usize {
    BASE + group * LOCAL
}

struct Step {
    input: Signal,
    group: usize,
    prior: Frame,
    old: Traces,
    new: Traces,
    x: Frame,
    encoded:Frame,
    error: Frame,
    v: Frame,
    fast: Frame,
    slow: Frame,
    gain: f32,
    h: Frame,
    forecast: Frame,
}

impl Network {
    pub fn new(config: Config) -> Result<Self> {
        config.validate()?;
        let mut rng = Rng::new(config.seed);
        let mut weights = vec![0.; local(config.populations)];
        for w in &mut weights {
            *w = (rng.float() - 0.5) * 0.5;
        }
        weights[BIAS..VECTOR].fill(0.);
        for block in weights[BASE..].chunks_exact_mut(LOCAL) {
            for j in 0..D {
                block[j * D + j] += 0.5;
                block[KEY + D + j] = -1.0;
                block[KEY + 3 * D + j] = 0.4;
                block[KEY + 4 * D + j] = -3.0;
            }
        }
        Ok(Self {
            config,
            weights,
            live: config.initial,
            steps: 0,
            stage: 0,
            reference: 0.,
            recent: 0.,
        })
    }
    pub fn config(&self) -> Config {
        self.config
    }
    pub fn trained_steps(&self) -> u64 {
        self.steps
    }
    pub fn eligible(&self) -> usize {
        self.live
    }
    pub fn parameter_count(&self) -> usize {
        self.weights.len()
    }
    pub fn state(&self) -> State {
        State {
            traces: vec![Traces::default(); self.config.populations],
            dirty:if self.config.populations>64{vec![false;self.config.populations]}else{Vec::new()},
            touched:Vec::new(),
            representation: [0.; D],
            prediction: [0.; D],
            selected: None,
        }
    }
    fn encode(&self, s: Signal) -> Frame {
        match s {
            Signal::Channels(v) => v,
            _ => {
                let start = ENCODE + s.row().unwrap() * D;
                std::array::from_fn(|j| self.weights[start + j].tanh())
            }
        }
    }
    fn check(&self, state: &State) -> Result<()> {
        if state.traces.len() != self.config.populations {
            return Err("state size mismatch".into());
        }
        Ok(())
    }
    /// Causal inference. Neither this call nor a readout changes any weights.
    pub fn observe(&self, state: &mut State, input: Signal) -> Result<()> {
        self.check(state)?;
        input.validate()?;
        self.forward(state, input);
        Ok(())
    }
    pub fn channels(&self, state: &State) -> Frame {
        project(&self.weights[VECTOR..FORECAST], &state.representation)
    }
    /// Roll the same latent map forward without observing future inputs or
    /// changing session state. Only the first step is used during inference.
    pub fn predict_latent(&self, state: &State, horizon: usize) -> Result<Frame> {
        self.check(state)?;
        if self.config.latent_weight == 0.
            || !(1..=4).contains(&horizon)
            || state.selected.is_none()
        {
            return Err(
                "latent prediction requires an observation, prediction enabled and horizon 1..=4"
                    .into(),
            );
        }
        let mut z = state.prediction;
        for _ in 1..horizon {
            z = project(&self.weights[FORECAST..BASE], &z);
        }
        Ok(z)
    }
    pub fn symbols(&self, state: &State) -> [f32; 256] {
        self.distribution(&state.representation)
    }
    fn distribution(&self, h: &Frame) -> [f32; 256] {
        let mut y: [f32; 256] = std::array::from_fn(|j| {
            self.weights[BIAS + j] + dot(&self.weights[DECODE + j * D..][..D], h)
        });
        let max = y.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut z = 0.;
        for x in &mut y {
            *x = (*x - max).exp();
            z += *x;
        }
        for x in &mut y {
            *x /= z;
        }
        y
    }
    fn forward(&self, state: &mut State, input: Signal) -> Step {
        let prior = state.representation;
        let u = self.encode(input);
        // The forecast comes exclusively from the previous observation.
        let error: Frame = std::array::from_fn(|j| u[j] - state.prediction[j]);
        let x: Frame = std::array::from_fn(|j| {
            (u[j] + 0.25 * error[j] + 0.4 * prior[j] + 0.15 * u[j] * prior[j]).tanh()
        });
        let mut group = 0;
        let mut best = f32::NEG_INFINITY;
        for g in 0..self.live {
            let score = dot(&self.weights[local(g) + KEY..][..D], &x);
            if score > best {
                best = score;
                group = g;
            }
        }
        let w = &self.weights[local(group)..][..LOCAL];
        let old = state.traces[group];
        let gain = sigmoid(best);
        let mut v = [0.; D];
        let mut fast = [0.; D];
        let mut slow = [0.; D];
        let mut new = Traces::default();
        let mut h = [0.; D];
        for j in 0..D {
            let k = KEY + j;
            v[j] = (dot(&w[j * D..][..D], &x)
                + dot(&w[M + j * D..][..D], &prior)
                + w[k + 6 * D] * x[j] * old.chemical[j]
                + 0.2 * old.protein[j])
                .tanh();
            if self.config.retention {
                fast[j] = sigmoid(w[k + D] + w[k + 2 * D] * v[j] + w[k + 3 * D] * error[j].abs());
                slow[j] = sigmoid(w[k + 4 * D] + w[k + 5 * D] * fast[j]);
                new.chemical[j] = old.chemical[j] + fast[j] * (v[j] - old.chemical[j]);
                new.protein[j] = old.protein[j] + slow[j] * (new.chemical[j] - old.protein[j]);
            }
            h[j] = (x[j] + gain * (v[j] + 0.6 * new.chemical[j] + 0.4 * new.protein[j])).tanh();
        }
        let forecast = if self.config.latent_weight > 0. {
            project(&self.weights[FORECAST..BASE], &h)
        } else {
            [0.; D]
        };
        state.traces[group] = new;
        if !state.dirty.is_empty()&&!state.dirty[group]{
            state.dirty[group]=true;
            state.touched.push(group);
        }
        state.selected = Some(group);
        state.representation = h;
        state.prediction = forecast;
        Step {
            input,
            group,
            prior,
            old,
            new,
            x,
            encoded:u,
            error,
            v,
            fast,
            slow,
            gain,
            h,
            forecast,
        }
    }
}
