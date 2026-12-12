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
pub use crate::train::{DeviceNetwork,DeviceReadout};
pub use learning::{Credit, Trainer, Loss, Rates};
pub const D: usize = 16;
pub type Frame = [f32; D];
// Width 16 aliases keep the existing public API and GPU layout unchanged.
pub type Network = Fabric<D>;
pub type State = FabricState<D>;
pub type Learner = Trainer<D>;

/// Inspect only the header for CLI dispatch; load still verifies full integrity.
pub fn checkpoint_width(path:&std::path::Path)->Result<usize>{
    use std::io::Read;
    let mut file=std::fs::File::open(path)?;
    let mut header=[0u8;12];file.read_exact(&mut header)?;
    let version=u32::from_le_bytes(header[8..12].try_into()?);
    match (&header[..8],version){
        (b"SYNTHR08",8)=>Ok(16),
        (b"SYNTHR09",9)=>{
            let mut raw=[0u8;4];file.read_exact(&mut raw)?;
            let w=u32::from_le_bytes(raw) as usize;
            if matches!(w,16|32|64|128){Ok(w)}else{Err("unsupported checkpoint width".into())}
        }
        _=>Err("expected continuous substrate checkpoint".into())
    }
}

struct Layout<const W: usize>;
impl<const W: usize> Layout<W> {
    const M: usize = W * W;
    const ENCODE: usize = 0;
    const DECODE: usize = 257 * W;
    const BIAS: usize = Self::DECODE + 256 * W;
    const VECTOR: usize = Self::BIAS + 256;
    const FORECAST: usize = Self::VECTOR + D * W;
    const BASE: usize = Self::FORECAST + W * W;
    const KEY: usize = 2 * W * W;
    const LOCAL: usize = Self::KEY + 7 * W;
}
pub(crate) const BASE:usize=Layout::<D>::BASE;
pub(crate) const LOCAL:usize=Layout::<D>::LOCAL;
pub(crate) const DECODE:usize=Layout::<D>::DECODE;
#[cfg(test)] const BIAS:usize=Layout::<D>::BIAS;
pub(crate) const VECTOR:usize=Layout::<D>::VECTOR;
#[cfg(test)] const FORECAST:usize=Layout::<D>::FORECAST;
#[cfg(test)] const KEY:usize=Layout::<D>::KEY;
#[cfg(test)] const M:usize=Layout::<D>::M;
#[cfg(test)] fn local(g:usize)->usize{local_at::<D>(g)}

/// Experimental architecture options persisted in version 9 checkpoints.
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub struct Architecture {
    pub relational:bool,
    pub hierarchical:bool,
    pub gradual_growth:bool,
    pub binding:bool,
    pub factorized:bool,
    pub balanced:bool,
    pub mature_growth:bool,
}
impl Architecture {
    pub(crate) fn bits(self)->u32{
        u32::from(self.relational)|u32::from(self.hierarchical)<<1|u32::from(self.gradual_growth)<<2
            |u32::from(self.binding)<<3|u32::from(self.factorized)<<4|u32::from(self.balanced)<<5|u32::from(self.mature_growth)<<6
    }
    pub(crate) fn from_bits(bits:u32)->Result<Self>{
        if bits>127{return Err("unknown substrate architecture flags".into());}
        Ok(Self{relational:bits&1!=0,hierarchical:bits&2!=0,gradual_growth:bits&4!=0,
            binding:bits&8!=0,factorized:bits&16!=0,balanced:bits&32!=0,mature_growth:bits&64!=0})
    }
}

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
        if !(1..=16384).contains(&self.populations)
            || !(1..=self.populations).contains(&self.initial)
            || !(0.0..=1.0).contains(&self.latent_weight)
        {
            return Err("invalid population or latent prediction configuration".into());
        }
        Ok(())
    }
}
#[derive(Clone, Copy)]
struct Traces<const W:usize> {
    chemical: [f32; W],
    protein: [f32; W],
}
impl<const W:usize> Default for Traces<W>{fn default()->Self{Self{chemical:[0.;W],protein:[0.;W]}}}
#[derive(Clone)]
pub struct FabricState<const W:usize> {
    traces: Vec<Traces<W>>,
    dirty:Vec<bool>,
    touched:Vec<usize>,
    representation: [f32; W],
    prediction: [f32; W],
    selected: Option<usize>,
    previous:[f32;W],
    has_previous:bool,
    // Fast associative synapses are session activity, not stored weights.
    binding:Vec<f32>,
    route_visits:Vec<u32>,
}
impl<const W:usize> FabricState<W> {
    pub fn representation(&self) -> &[f32; W] {
        &self.representation
    }
    pub fn predicted_latent(&self) -> &[f32; W] {
        &self.prediction
    }
    pub fn selected(&self) -> Option<usize> {
        self.selected
    }
    /// Forget shared context and its prediction without discarding local memory.
    pub fn reset_shared(&mut self) {
        self.representation = [0.; W];
        self.prediction = [0.; W];
        self.selected = None;
        self.previous=[0.;W];
        self.has_previous=false;
        self.binding.fill(0.);
        self.route_visits.fill(0);
    }
    pub fn reset(&mut self) {
        if self.dirty.is_empty(){
            self.traces.fill(Traces::<W>::default());
        }else{
            for g in self.touched.drain(..){
                self.traces[g]=Traces::<W>::default();
                self.dirty[g]=false;
            }
        }
        self.reset_shared();
    }
}
#[derive(Clone)]
pub struct Fabric<const W:usize> {
    pub(crate) config: Config,
    pub(crate) architecture:Architecture,
    pub(crate) weights: Vec<f32>,
    pub(crate) live: usize,
    pub(crate) steps: u64,
    pub(crate) stage: u64,
    pub(crate) reference: f32,
    pub(crate) recent: f32,
}

fn dot<const W:usize>(a: &[f32], b: &[f32; W]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn project<const W:usize>(w: &[f32], x: &[f32; W]) -> [f32; W] {
    std::array::from_fn(|j| dot(&w[j * W..][..W], x).tanh())
}
const RANK:usize=4;
fn factor_project<const W:usize>(w:&[f32],x:&[f32;W])->[f32;W]{
    let z:[f32;RANK]=std::array::from_fn(|r|dot(&w[r*W..][..W],x));
    std::array::from_fn(|j|(0..RANK).map(|r|w[RANK*W+j*RANK+r]*z[r]).sum())
}
fn local_at<const W:usize>(group: usize) -> usize {
    Layout::<W>::BASE + group * Layout::<W>::LOCAL
}

struct Step<const W:usize> {
    input: Signal,
    group: usize,
    coarse:Option<usize>,
    context:[f32;W],
    previous:[f32;W],
    related:bool,
    prior: [f32; W],
    old: Traces<W>,
    new: Traces<W>,
    x: [f32; W],
    encoded:[f32; W],
    error: [f32; W],
    v: [f32; W],
    fast: [f32; W],
    slow: [f32; W],
    gain: f32,
    h: [f32; W],
    forecast: [f32; W],
}

impl<const W:usize> Fabric<W> {
    pub fn new(config: Config) -> Result<Self> {
        Self::with_architecture(config,Architecture::default())
    }
    pub fn with_architecture(config:Config,architecture:Architecture)->Result<Self>{
        config.validate()?;
        if !matches!(W,16|32|64|128){return Err("substrate width must be 16, 32, 64 or 128".into());}
        let mut model=Self::allocate(config,architecture)?;
        let mut rng=Rng::new(config.seed);
        let weights=&mut model.weights;
        let scale=if W==16{0.5}else{0.5*(16./W as f32).sqrt()};
        for w in weights.iter_mut() {
            *w = (rng.float() - 0.5) * scale;
        }
        weights[Layout::<W>::BIAS..Layout::<W>::VECTOR].fill(0.);
        for block in weights[Layout::<W>::BASE..].chunks_exact_mut(Layout::<W>::LOCAL) {
            if architecture.factorized{
                // Each dense matrix reserves its legacy span for checkpoint
                // compatibility. Only the first 2*W*RANK coefficients are used.
                for matrix in block[..2*W*W].chunks_exact_mut(W*W){
                    matrix[2*W*RANK..].fill(0.);
                }
            }
            for j in 0..W {
                if !architecture.factorized{block[j * W + j] += 0.5;}
                block[Layout::<W>::KEY + W + j] = -1.0;
                block[Layout::<W>::KEY + 3 * W + j] = 0.4;
                block[Layout::<W>::KEY + 4 * W + j] = -3.0;
            }
        }
        Ok(model)
    }
    /// Allocate without randomized initialization for validated checkpoint loads.
    pub(crate) fn allocation_count(config:Config)->Result<usize>{
        config.validate()?;
        if !matches!(W,16|32|64|128){return Err("invalid substrate width".into());}
        Ok(local_at::<W>(config.populations))
    }
    pub(crate) fn allocate(config:Config,architecture:Architecture)->Result<Self>{
        config.validate()?;
        if !matches!(W,16|32|64|128){return Err("invalid substrate width".into());}
        let count=Self::allocation_count(config)?;
        let mut weights=Vec::new();
        weights.try_reserve_exact(count).map_err(|e|format!("cannot allocate {} FP32 parameters: {e}",count))?;
        weights.resize(count,0.);
        Ok(Self {
            config,
            architecture,
            weights,
            live: config.initial,
            steps: 0,
            stage: 0,
            reference: 0.,
            recent: 0.,
        })
    }
    pub fn width(&self)->usize{W}
    pub fn architecture(&self)->Architecture{self.architecture}
    pub fn routing_keys(&self)->usize{if self.architecture.hierarchical && self.live>32 {(self.live+31)/32+32}else{self.live}}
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
    pub fn effective_parameter_count(&self)->usize{
        self.weights.len()-if self.architecture.factorized{self.config.populations*(2*W*W-4*W*RANK)}else{0}
    }
    pub fn recurrent_projection_parameters(&self)->usize{
        if self.architecture.factorized{4*W*RANK}else{2*W*W}
    }
    pub fn state(&self) -> FabricState<W> {
        FabricState {
            traces: vec![Traces::<W>::default(); self.config.populations],
            dirty:if self.config.populations>64{vec![false;self.config.populations]}else{Vec::new()},
            touched:Vec::new(),
            representation: [0.; W],
            prediction: [0.; W],
            selected: None,
            previous:[0.;W],
            has_previous:false,
            binding:if self.architecture.binding{vec![0.;W*W]}else{Vec::new()},
            route_visits:if self.architecture.balanced{vec![0;self.config.populations]}else{Vec::new()},
        }
    }
    fn encode(&self, s: Signal) -> [f32; W] {
        match s {
            Signal::Channels(v) => std::array::from_fn(|j|v.get(j).copied().unwrap_or(0.)),
            _ => {
                let start = Layout::<W>::ENCODE + s.row().unwrap() * W;
                std::array::from_fn(|j| self.weights[start + j].tanh())
            }
        }
    }
    fn check(&self, state: &FabricState<W>) -> Result<()> {
        if state.traces.len() != self.config.populations
            ||state.binding.len()!=(if self.architecture.binding{W*W}else{0})
            ||state.route_visits.len()!=(if self.architecture.balanced{self.config.populations}else{0}) {
            return Err("state size mismatch".into());
        }
        Ok(())
    }
    /// Causal inference. Neither this call nor a readout changes any weights.
    pub fn observe(&self, state: &mut FabricState<W>, input: Signal) -> Result<()> {
        self.check(state)?;
        input.validate()?;
        self.forward(state, input);
        Ok(())
    }
    pub fn channels(&self, state: &FabricState<W>) -> Frame {
        std::array::from_fn(|j|dot(&self.weights[Layout::<W>::VECTOR+j*W..][..W],&state.representation).tanh())
    }
    /// Roll the same latent map forward without observing future inputs or
    /// changing session state. Only the first step is used during inference.
    pub fn predict_latent(&self, state: &FabricState<W>, horizon: usize) -> Result<[f32; W]> {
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
            z = project(&self.weights[Layout::<W>::FORECAST..Layout::<W>::BASE], &z);
        }
        Ok(z)
    }
    /// Frozen recurrence readout update, matching the optional GPU trainer.
    /// No growth, retention, plasticity or recurrent parameters are updated.
    pub fn fit_symbol_readout(&mut self,inputs:&[Signal],targets:&[u8],steps:usize,lr:f32)->Result<()>{
        if self.config.growth_window!=0 || !(1..=256).contains(&steps) || inputs.is_empty()
            || inputs.len()>512 || inputs.len()!=targets.len() || inputs.len()%steps!=0
            || !(0.0..=1.0).contains(&lr) || lr==0. {
            return Err("invalid frozen readout batch or model must use fixed eligibility".into());
        }
        let total=self.steps.checked_add(inputs.len() as u64).ok_or("readout exposure overflow")?;
        for &x in inputs{x.validate()?;}
        let mut grad=vec![0.;Layout::<W>::VECTOR-Layout::<W>::DECODE];
        let mut state=self.state();
        for (i,(&x,&target)) in inputs.iter().zip(targets).enumerate(){
            if i%steps==0{state.reset();}
            self.observe(&mut state,x)?;
            let mut p=self.symbols(&state);p[target as usize]-=1.;
            for(j,&d)in p.iter().enumerate(){
                grad[256*W+j]+=d;
                for k in 0..W{grad[j*W+k]+=d*state.representation[k];}
            }
        }
        let norm=grad.iter().map(|x|x*x).sum::<f32>().sqrt();
        if !norm.is_finite(){return Err("nonfinite readout gradient".into());}
        let eta=lr/(inputs.len() as f32).max(norm);
        for (w,d) in self.weights[Layout::<W>::DECODE..Layout::<W>::VECTOR].iter_mut().zip(grad){
            *w=(*w-eta*d).clamp(-8.,8.);
        }
        self.steps=total;
        Ok(())
    }
    pub fn symbols(&self, state: &FabricState<W>) -> [f32; 256] {
        self.distribution(&state.representation)
    }
    fn distribution(&self, h: &[f32; W]) -> [f32; 256] {
        let mut y: [f32; 256] = std::array::from_fn(|j| {
            self.weights[Layout::<W>::BIAS + j] + dot(&self.weights[Layout::<W>::DECODE + j * W..][..W], h)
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
    fn forward(&self, state: &mut FabricState<W>, input: Signal) -> Step<W> {
        let prior = state.representation;
        let u = self.encode(input);
        // The forecast comes exclusively from the previous observation.
        let error: [f32; W] = std::array::from_fn(|j| u[j] - state.prediction[j]);
        let related=self.architecture.relational && state.has_previous && input!=Signal::Start;
        let previous=state.previous;
        // Causal difference and product features; the learned local/context
        // projections combine them with retained neural activity.
        let mut context=if related{std::array::from_fn(|j|prior[j]+0.5*(u[j]-previous[j]))}else{prior};
        if self.architecture.binding && input!=Signal::Start{
            // Query before writing the transition. A decayed delta rule binds
            // distributed activity without retaining tokens or positions.
            for (j,row) in state.binding.chunks_exact(W).enumerate(){
                context[j]+=0.5*dot(row,&u).tanh();
            }
            if state.has_previous{
                let eta=0.5/(dot(&previous,&previous)+0.05);
                for(j,row)in state.binding.chunks_exact_mut(W).enumerate(){
                    let error=u[j]-dot(row,&previous);
                    for(k,w)in row.iter_mut().enumerate(){*w=(0.98 * *w+eta*error*previous[k]).clamp(-4.,4.);}
                }
            }
        }
        let x: [f32; W] = std::array::from_fn(|j| {
            let z=u[j]+0.25*error[j]+0.4*prior[j]+0.15*u[j]*prior[j];
            if related{(z+0.25*(u[j]-previous[j])+0.25*u[j]*previous[j]).tanh()}else{z.tanh()}
        });
        let mut group = 0;
        let mut best = f32::NEG_INFINITY;
        let (begin,end,coarse,coarse_score)=if self.architecture.hierarchical && self.live>32{
            let mut leader=0;
            let mut value=f32::NEG_INFINITY;
            for g in (0..self.live).step_by(32){
                let score=dot(&self.weights[local_at::<W>(g)+Layout::<W>::KEY..][..W],&x);
                if score>value{leader=g;value=score;}
            }
            (leader,(leader+32).min(self.live),Some(leader),0.5*value)
        }else{(0,self.live,None,0.)};
        let mut priority=f32::NEG_INFINITY;
        for g in begin..end {
            let score = dot(&self.weights[local_at::<W>(g) + Layout::<W>::KEY..][..W], &x);
            let adjusted=if self.architecture.balanced{score-0.08*(1.+state.route_visits[g]as f32).ln()}else{score};
            if adjusted > priority {
                priority=adjusted;
                best = score;
                group = g;
            }
        }
        if self.architecture.balanced{state.route_visits[group]=state.route_visits[group].saturating_add(1);}
        let w = &self.weights[local_at::<W>(group)..][..Layout::<W>::LOCAL];
        let old = state.traces[group];
        let gain = sigmoid(if coarse.is_some(){best+coarse_score}else{best});
        let mut v = [0.; W];
        let mut fast = [0.; W];
        let mut slow = [0.; W];
        let mut new = Traces::<W>::default();
        let mut h = [0.; W];
        let (left,right)=if self.architecture.factorized{
            (factor_project(w,&x),factor_project(&w[Layout::<W>::M..],&context))
        }else{([0.;W],[0.;W])};
        for j in 0..W {
            let k = Layout::<W>::KEY + j;
            let projected=if self.architecture.factorized{left[j]+right[j]}else{
                dot(&w[j*W..][..W],&x)+dot(&w[Layout::<W>::M+j*W..][..W],&context)
            };
            v[j] = (projected
                + w[k + 6 * W] * x[j] * old.chemical[j]
                + 0.2 * old.protein[j])
                .tanh();
            if self.config.retention {
                fast[j] = sigmoid(w[k + W] + w[k + 2 * W] * v[j] + w[k + 3 * W] * error[j].abs());
                slow[j] = sigmoid(w[k + 4 * W] + w[k + 5 * W] * fast[j]);
                new.chemical[j] = old.chemical[j] + fast[j] * (v[j] - old.chemical[j]);
                new.protein[j] = old.protein[j] + slow[j] * (new.chemical[j] - old.protein[j]);
            }
            h[j] = (x[j] + gain * (v[j] + 0.6 * new.chemical[j] + 0.4 * new.protein[j])).tanh();
        }
        let forecast = if self.config.latent_weight > 0. {
            project(&self.weights[Layout::<W>::FORECAST..Layout::<W>::BASE], &h)
        } else {
            [0.; W]
        };
        state.traces[group] = new;
        if !state.dirty.is_empty()&&!state.dirty[group]{
            state.dirty[group]=true;
            state.touched.push(group);
        }
        state.selected = Some(group);
        state.representation = h;
        state.prediction = forecast;
        if self.architecture.relational||self.architecture.binding{state.previous=u;state.has_previous=input!=Signal::Start;}
        Step {
            input,
            group,
            coarse,
            context,
            previous,
            related,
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
