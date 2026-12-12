//! Sparse Electrochemical State Fabric (SESF) reference implementation.
//! Byte-level, recurrent, explicitly routed and independent of Transformers.

use std::fs::File;
use std::path::Path;

use crate::{format, Result};

pub(crate) mod memory;
pub(crate) mod fabric;
pub(crate) mod consolidation;
pub(crate) mod hierarchy;
mod development;
pub use development::Development;
pub(crate) mod chunk;

pub const VOCAB: usize = 256;
pub const INPUTS: usize = VOCAB + 1;
pub const START: u16 = 256;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub groups: usize,
    pub active: usize,
    pub width: usize,
    pub chunk: usize,
    pub seed: u64,
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        if self.groups == 0 || self.groups > 16384
            || (usize::BITS<64 && self.groups>256)
            || self.active == 0 || self.active > self.groups
            || self.width == 0 || self.width > 4096
            || self.chunk == 0 || self.chunk > 4096
            || self.groups.checked_mul(self.width).unwrap_or(usize::MAX) > 2_097_152
            || self.parameter_count() > 1_125_000_000
        {
            return Err("invalid model dimensions; check groups, active, width and chunk".into());
        }
        Ok(())
    }

    pub fn parameter_count(&self) -> usize {
        self.groups * (self.width * (INPUTS + VOCAB + 8)) + INPUTS * self.groups + VOCAB
    }
}

impl Default for Config {
    fn default() -> Self {
        Self { groups: 8, active: 2, width: 32, chunk: 32, seed: 73 }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Group {
    pub embed: Vec<f32>,
    pub head: Vec<f32>,
    pub electrical: Vec<f32>,
    pub chemical: Vec<f32>,
    pub protein: Vec<f32>,
    pub lateral: Vec<f32>,
    pub relay: Vec<f32>,
    pub gate: Vec<f32>,
    pub chemical_decay: Vec<f32>,
    pub protein_decay: Vec<f32>,
}

impl Group {
    pub(crate) fn zero(width: usize) -> Self {
        Self {
            embed: vec![0.0; INPUTS * width], head: vec![0.0; VOCAB * width],
            electrical: vec![0.0; width], chemical: vec![0.0; width],
            protein: vec![0.0; width], lateral: vec![0.0; width],
            relay: vec![0.0; width], gate: vec![0.0; width],
            chemical_decay: vec![0.0; width], protein_decay: vec![0.0; width],
        }
    }

    pub(crate) fn arrays(&self) -> [&[f32]; 10] {
        [&self.embed, &self.head, &self.electrical, &self.chemical,
         &self.protein, &self.lateral, &self.relay, &self.gate,
         &self.chemical_decay, &self.protein_decay]
    }

    pub(crate) fn arrays_mut(&mut self) -> [&mut [f32]; 10] {
        [&mut self.embed, &mut self.head, &mut self.electrical, &mut self.chemical,
         &mut self.protein, &mut self.lateral, &mut self.relay, &mut self.gate,
         &mut self.chemical_decay, &mut self.protein_decay]
    }

    pub(crate) fn floats(width: usize) -> usize {
        width * (INPUTS + VOCAB + 8)
    }
}

/// Select which weights a streaming observation may update.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OnlineUpdate {
    All,
    ReadoutOnly,
    BiasOnly,
}

#[derive(Clone)]
pub struct Model {
    pub(crate) fabric: fabric::Fabric,
    pub config: Config,
    pub trained_bytes: u64,
    pub(crate) route_every: Option<usize>,
    pub(crate) router: Vec<f32>,
    pub(crate) bias: [f32; VOCAB],
    pub(crate) groups: Vec<Group>,
    pub(crate) memory: Option<memory::Weights>,
}

/// Fast, session-local plasticity: three bounded scalars per neuron.
#[derive(Clone, Debug)]
struct Plasticity {
    activity: Vec<f32>,
    excitability: Vec<f32>,
    lateral: Vec<f32>,
}

impl Plasticity {
    fn new(units: usize) -> Self {
        Self { activity: vec![0.0; units], excitability: vec![0.0; units],
            lateral: vec![0.0; units] }
    }

    fn update(&mut self, i: usize, pre: f32, post: f32, surprise: f32) {
        // Slow activity homeostasis and a bounded, decaying Hebbian trace.
        let energy = post * post;
        self.activity[i] += 0.01 * (energy - self.activity[i]);
        self.excitability[i] = (0.999 * self.excitability[i]
            + 0.002 * (0.1 - self.activity[i])).clamp(-0.2, 0.2);
        // Surprise gates plasticity; sustained activity reduces its gain.
        let eta = 0.02 * (1.0 + surprise.clamp(0.0, 3.0)) / (1.0 + self.activity[i]);
        self.lateral[i] = (0.995 * self.lateral[i] + eta * pre * post).clamp(-0.25, 0.25);
    }
}

#[derive(Clone, Debug)]
pub struct Session {
    fabric: fabric::State,
    hierarchy: hierarchy::State,
    chunk: chunk::State,
    wide_chunk:chunk::State,
    bank_visits:Vec<u64>,
    pool: Vec<Vec<CellTrace>>,
    v: Vec<f32>,
    pub(crate) c: Vec<f32>,
    pub(crate) p: Vec<f32>,
    pub(crate) bus: Vec<f32>,
    previous_bus: Vec<f32>,
    routing_energy: Vec<f32>,
    energy_width: usize,
    pub(crate) selected: Vec<usize>,
    pub(crate) ticks: u64,
    pub(crate) surprise: f32,
    plasticity: Option<Plasticity>,
    memory: Option<Box<memory::Memory>>,
}

impl Session {
    pub fn new(config: &Config) -> Self {
        let units = config.groups * config.width;
        Self {
            fabric: fabric::State::default(), hierarchy: hierarchy::State::default(), chunk:chunk::State::default(), wide_chunk:chunk::State::default(), bank_visits:Vec::new(), pool: Vec::new(),
            v: vec![0.0; units], c: vec![0.0; units], p: vec![0.0; units],
            bus: vec![0.0; config.width],
            previous_bus: vec![0.0; config.width],
            routing_energy: Vec::new(),
            energy_width: 0,
            selected: Vec::new(),
            ticks: 0, surprise: 0.0, plasticity: None, memory: None,
        }
    }

    /// Group IDs used by the latest prediction, in processing order.
    ///
    /// Empty before the session's first prediction. The selection may be
    /// carried forward between routing ticks.
    pub fn active_groups(&self) -> &[usize] {
        &self.selected
    }

    pub fn retrieval_count(&self) -> u64 { self.fabric.lookups }
    pub fn routing_count(&self) -> u64 { self.fabric.decisions }
    pub fn group_updates(&self) -> u64 { self.fabric.updates }
    pub fn chunk_decisions(&self)->[u64;2] {self.chunk.decisions}
    pub fn wide_chunk_statistics(&self)->(u64,[u64;2],[u64;2]){(self.wide_chunk.steps,self.wide_chunk.decisions,self.wide_chunk.boundaries)}
    pub fn hierarchy_statistics(&self)->(u64,[f64;2],[u64;2]) {
        if self.chunk.steps>0 {(self.chunk.steps,self.chunk.writes,self.chunk.boundaries)}
        else {(self.hierarchy.steps,self.hierarchy.writes,self.hierarchy.boundaries)}
    }

    pub(crate) fn recycle(&mut self, trace: Trace) { self.pool.push(trace.cells); }

    /// Target probabilities from the latest prediction with retrieval removed
    /// and with uniform retrieval. Both use the same underlying recurrent state.
    pub fn memory_controls(&self, target: u8) -> Option<(f32, f32)> {
        self.memory.as_ref().map(|memory| memory.controls(target))
    }

    /// Enable autonomous fast adaptation. Resetting the session discards these traces.
    pub fn enable_plasticity(&mut self) {
        if self.plasticity.is_none() {
            self.plasticity = Some(Plasticity::new(self.v.len()));
        }
    }

    pub fn observe(&mut self, probabilities: &[f32; VOCAB], observed: u8) {
        let nll = -probabilities[observed as usize].max(1e-30).ln();
        self.fabric.last_loss=(nll/5.54518).min(3.0);
        self.surprise = 0.95 * self.surprise + 0.05 * (nll / 5.54518).min(3.0);
    }

    fn prediction_error(&self, mut p: [f32; VOCAB], target: u8) -> [f32; VOCAB] {
        if let Some(memory) = &self.memory {
            return memory.error(target, p[target as usize]);
        }
        p[target as usize] -= 1.0;
        p
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CellTrace {
    pub index: usize,
    pub old_v: Vec<f32>,
    pub old_c: Vec<f32>,
    pub old_p: Vec<f32>,
    pub new_v: Vec<f32>,
    pub features: Vec<f32>,
    pub new_c: Vec<f32>,
    pub activation: Vec<f32>,
    pub(crate) activation_slope: Option<Vec<f32>>,
    pub gate: Vec<f32>,
    pub rc: Vec<f32>,
    pub rp: Vec<f32>,
    pub gain: f32,
}

impl CellTrace {
    pub fn readout(&self)->&[f32]{
        if self.features.is_empty(){&self.new_v}else{&self.features}
    }
}

pub(crate) struct Trace {
    pub hierarchy: Option<Box<hierarchy::Trace>>,
    pub chunk: Option<Box<chunk::Trace>>,
    pub wide_chunk:Option<Box<chunk::Trace>>,
    pub slow: Vec<f32>,
    pub memory: Option<Box<memory::Gradient>>,
    pub input: u16,
    pub target: u8,
    pub cells: Vec<CellTrace>,
    pub old_bus: Vec<f32>,
    pub probabilities: [f32; VOCAB],
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) }
    else { let e = x.exp(); e / (1.0 + e) }
}

pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self { Self(seed.max(1)) }
    pub(crate) fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub(crate) fn float(&mut self) -> f32 {
        ((self.next() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

impl Model {
    pub fn new(config: Config) -> Result<Self> {
        config.validate()?;
        let mut rng = Rng::new(config.seed);
        let mut groups = Vec::with_capacity(config.groups);
        for _ in 0..config.groups {
            let mut g = Group::zero(config.width);
            for x in &mut g.embed { *x = (rng.float() - 0.5) * 0.12; }
            for x in &mut g.head { *x = (rng.float() - 0.5) * 0.08; }
            for j in 0..config.width {
                g.electrical[j] = 0.35 + rng.float() * 0.1;
                g.chemical[j] = 0.10 + rng.float() * 0.05;
                g.protein[j] = 0.05 + rng.float() * 0.03;
                g.lateral[j] = (rng.float() - 0.5) * 0.12;
                g.relay[j] = (rng.float() - 0.5) * 0.12;
                g.gate[j] = -0.3;
                g.chemical_decay[j] = 2.2;
                g.protein_decay[j] = 4.5;
            }
            groups.push(g);
        }
        let router = (0..INPUTS * config.groups)
            .map(|_| (rng.float() - 0.5) * 0.12).collect();
        Ok(Self { config, trained_bytes: 0, route_every: None, router, bias: [0.0; VOCAB], groups, memory: None, fabric: Default::default() })
    }

    /// Initialize diverse retention horizons before training. Uses the same
    /// parameter layout and update equations as the reference architecture.
    pub fn initialize_temporal_bands(&mut self) -> Result<()> {
        if self.trained_bytes != 0 {
            return Err("temporal initialization requires an untrained model".into());
        }
        let chemical = [2.0_f32, 8.0, 16.0, 32.0];
        let protein = [16.0_f32, 64.0, 128.0, 256.0];
        for group in &mut self.groups {
            for j in 0..self.config.width {
                let band = j % 4;
                group.chemical_decay[j] = (chemical[band] - 1.0).ln();
                group.protein_decay[j] = (protein[band] - 1.0).ln();
            }
        }
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let mut source = format::open(path)?;
        let mut groups = Vec::with_capacity(source.config.groups);
        for i in 0..source.config.groups {
            groups.push(format::read_group(&mut source.file, &source.config, source.group_offset, i)?);
        }
        Ok(Self {
            config: source.config, trained_bytes: source.trained_bytes,
            route_every: source.route_every, router: source.router, bias: source.bias, groups,
            memory: source.memory,
            fabric: source.fabric,
        })
    }

    pub fn save(&self, path: &Path) -> Result<()> { format::save(self, path) }

    /// Enable the experimental associative readout. Start a fresh session afterwards.
    pub fn enable_memory(&mut self) { self.memory.get_or_insert(memory::INITIAL); }

    pub fn has_memory(&self) -> bool { self.memory.is_some() }

    /// Attach independently testable SESF pathways. Existing weights are never reset.
    pub fn enable_pathways(&mut self, spec: &str) -> Result<()> {
        let mut f = fabric::Fabric::parse(&self.config, spec)?;
        if self.fabric.flags == f.flags { return Ok(()); }
        if self.fabric.flags != 0 {
            if !f.hierarchy_extension_of(&self.fabric) {return Err("cannot replace learned SESF pathways".into());}
        }
        if f.selective() { self.enable_memory(); }
        if let Some(spec)=self.development(){f.configure(&self.config,spec,self.trained_bytes)?;}
        self.fabric = f;
        Ok(())
    }

    pub fn pathways(&self) -> String { self.fabric.spec() }

    /// Frozen counterfactuals. Consume the model so an ablation cannot be saved.
    pub fn diagnose_integrated(mut self, data: &[u8]) -> Result<Vec<(&'static str, f64, f64)>> {
        if data.is_empty() || data.len()>65536 || !self.fabric.chunk_mode().is_some_and(|m|m.integrated() && !m.wide()) {
            return Err("diagnosis requires a single integrated stream and 1 to 65536 validation bytes".into());
        }
        let mut rows=Vec::new();
        let width=self.config.width;
        let original=self.fabric.weights.clone();
        for (label,range) in [
            ("intact",0..0), ("reset128",0..0), ("shared128",0..0), ("slow128",0..0), ("groups128",0..0),
            ("no_decoder",chunk::PARAMS-VOCAB*chunk::D..chunk::PARAMS),
            ("no_input",chunk::PARAMS..chunk::PARAMS+width),
            ("no_context",chunk::PARAMS+width..chunk::PARAMS+2*width),
            ("no_drive",chunk::PARAMS..chunk::PARAMS+2*width),
        ] {
            self.fabric.weights.copy_from_slice(&original);
            self.fabric.weights[range].fill(0.);
            let mut session=self.session();
            let mut input=START;
            let mut bits=0.;
            let mut tail=0.;
            for (i,&byte) in data.iter().enumerate() {
                if i>0 && i%128==0 {
                    match label {
                        "reset128"=>{session=self.session();input=START;}
                        "shared128"=>session.chunk=chunk::State::default(),
                        "slow128"=>session.chunk.reset_slow(),
                        "groups128"=>{session.v.fill(0.);session.c.fill(0.);session.p.fill(0.);session.bus.fill(0.);}
                        _=>{}
                    }
                }
                let p=self.predict(&mut session,input);
                let loss=-f64::from(p[byte as usize].max(1e-30)).log2();
                bits+=loss;
                if loss>10. {tail+=loss;}
                session.observe(&p,byte);
                input=u16::from(byte);
            }
            rows.push((label,bits/data.len() as f64,tail/data.len() as f64));
        }
        Ok(rows)
    }

    pub fn parameter_count(&self) -> usize {
        self.config.parameter_count() + self.memory.map_or(0, |_| memory::PARAMS) + self.fabric.weights.len()
    }

    /// Set a routing cadence independent of the training window.
    /// Existing sessions should be discarded when changing this setting.
    pub fn set_routing_interval(&mut self, bytes: usize) -> Result<()> {
        validate_routing_interval(bytes)?;
        self.route_every = (bytes != self.config.chunk).then_some(bytes);
        Ok(())
    }

    pub fn routing_interval(&self) -> usize {
        self.route_every.unwrap_or(self.config.chunk)
    }

    pub fn session(&self) -> Session { Session::new(&self.config) }

    pub fn predict(&self, session: &mut Session, input: u16) -> [f32; VOCAB] {
        self.fabric.prepare(
            &self.config,
            &self.router,
            session,
            input,
            self.routing_interval(),
        );
        evolve::<false, _>(
            &self.config,
            &self.router,
            &self.bias,
            self.memory.as_ref(),
            &self.fabric,
            session,
            input,
            |i| &self.groups[i],
        )
        .probabilities
    }

    /// Predict before learning from an externally observed byte. Only routed
    /// neurons and their synapses are updated; no backward time window is kept.
    /// The permanent parameters can be saved in a Synthera checkpoint.
    pub fn adapt_step(&mut self, session: &mut Session, input: u16, observed: u8,
                      lr: f32) -> Result<[f32; VOCAB]> {
        self.adapt_step_with_update(session, input, observed, lr, OnlineUpdate::All)
    }

    /// Streaming control with the same prediction and fast traces as `adapt_step`.
    /// `ReadoutOnly` updates the output projection and bias, leaving recurrent
    /// weights and the router fixed. `BiasOnly` also freezes the projection.
    pub fn adapt_step_with_update(
        &mut self,
        session: &mut Session,
        input: u16,
        observed: u8,
        lr: f32,
        update: OnlineUpdate,
    ) -> Result<[f32; VOCAB]> {
        if !(lr.is_finite() && lr > 0.0 && lr <= 0.1) {
            return Err("online learning rate must be in (0, 0.1]".into());
        }
        if input as usize >= INPUTS || session.v.len() != self.config.groups * self.config.width
            || session.bus.len() != self.config.width {
            return Err("invalid online input or session dimensions".into());
        }
        if (self.fabric.trace_readout() || self.fabric.mesh() || self.fabric.hierarchy()) && update == OnlineUpdate::All {
            return Err("trace and mesh pathways require backpropagation for full adaptation; use readout-only or bias-only".into());
        }
        let count = self.trained_bytes.checked_add(1).ok_or("training byte count overflow")?;
        session.enable_plasticity();
        // Bias-only updates need probabilities and live session state, but no
        // saved neuron snapshots. Both paths advance the same recurrence.
        let trace =
            (update != OnlineUpdate::BiasOnly).then(|| self.trace(session, input, observed));
        let probabilities = trace
            .as_ref()
            .map_or_else(|| self.predict(session, input), |trace| trace.probabilities);
        let error = session.prediction_error(probabilities, observed);
        if let Some(trace) = trace {
            let width = self.config.width;
            let scale = ((trace.cells.len().max(1) * width) as f32).sqrt().recip();
            let update_recurrence = update == OnlineUpdate::All;
            // Negative cross entropy gradient at the readout. Each neuron receives
            // its own teaching signal through its existing readout synapses.
            let mut signals = if update_recurrence {
                vec![0.0; width]
            } else {
                Vec::new()
            };
            for cell in &trace.cells {
                let group = &mut self.groups[cell.index];
                signals.fill(0.0);
                update_readout_rows(
                    &mut group.head,
                    cell.readout(),
                    &error,
                    cell.gain,
                    scale,
                    lr,
                    &mut signals,
                );
                for (j, &signal) in signals.iter().enumerate() {
                    let mut electric = signal * cell.gain * scale;
                    if self.fabric.enhanced() {
                        electric *= consolidation::SCALE * (1.-cell.features[j].powi(2));
                    }
                    // Local eligibility only: no backpropagation through time.
                    let drive = electric
                        * cell.gate[j]
                        * cell
                            .activation_slope
                            .as_ref()
                            .map_or_else(|| 1.0 - cell.activation[j].powi(2), |s| s[j]);
                    let neighbor = cell.old_v[(j + width - 1) % width];
                    local_step(&mut group.embed[input as usize * width + j], lr, drive);
                    local_step(&mut group.electrical[j], lr, drive * cell.old_v[j]);
                    local_step(&mut group.chemical[j], lr, drive * cell.old_c[j]);
                    local_step(&mut group.protein[j], lr, drive * cell.old_p[j]);
                    local_step(&mut group.lateral[j], lr, drive * neighbor);
                    local_step(&mut group.relay[j], lr, drive * trace.old_bus[j]);
                    let gate = cell.gate[j];
                    local_step(
                        &mut group.gate[j],
                        lr,
                        electric * (cell.activation[j] - cell.old_v[j]) * gate * (1.0 - gate),
                    );
                }
            }
        }
        for (bias, delta) in self.bias.iter_mut().zip(error) {
            local_step(bias, lr, delta);
        }
        session.observe(&probabilities, observed);
        self.trained_bytes = count;
        self.advance_development();
        Ok(probabilities)
    }

    // Separate streaming kernel: full adaptation does not enter this method
    // or the bounded projection loop.
    pub(crate) fn adapt_stream_readout_step(
        &mut self,
        session: &mut Session,
        input: u16,
        observed: u8,
        lr: f32,
    ) -> Result<[f32; VOCAB]> {
        if self.fabric.enhanced() {
            return self.adapt_step_with_update(session,input,observed,lr,OnlineUpdate::ReadoutOnly);
        }
        if !(lr.is_finite() && lr > 0.0 && lr <= 0.1) {
            return Err("online learning rate must be in (0, 0.1]".into());
        }
        // The stream owns this session and only passes byte values or START.
        let count = self
            .trained_bytes
            .checked_add(1)
            .ok_or("training byte count overflow")?;
        session.enable_plasticity();
        let probabilities = self.predict(session, input);
        let error = session.prediction_error(probabilities, observed);
        let width = self.config.width;
        let scale = ((session.selected.len() * width) as f32).sqrt().recip();
        let row = &self.router[input as usize * self.config.groups..][..self.config.groups];
        for &g in &session.selected {
            let start = g * width;
            update_bounded_projection(
                &mut self.groups[g].head,
                &session.v[start..start + width],
                &error,
                2.0 * sigmoid(row[g]+session.fabric.offsets.get(g).copied().unwrap_or(0.)),
                scale,
                lr,
            );
        }
        for (bias, delta) in self.bias.iter_mut().zip(error) {
            local_step(bias, lr, delta);
        }
        session.observe(&probabilities, observed);
        self.trained_bytes = count;
        self.advance_development();
        Ok(probabilities)
    }

    pub(crate) fn trace(&self, session: &mut Session, input: u16, target: u8) -> Trace {
        self.fabric.prepare(
            &self.config,
            &self.router,
            session,
            input,
            self.routing_interval(),
        );
        let mut trace = evolve::<true, _>(
            &self.config,
            &self.router,
            &self.bias,
            self.memory.as_ref(),
            &self.fabric,
            session,
            input,
            |i| &self.groups[i],
        );
        self.finish_trace(&mut trace, session, target);
        trace
    }

    fn finish_trace(&self, trace: &mut Trace, session: &Session, target: u8) {
        trace.target = target;
        if let (Some(weights), Some(state)) = (&self.memory, &session.memory) {
            trace.memory = Some(Box::new(state.gradient(weights, target, trace.probabilities[target as usize])));
        }
    }
    /// Research-only override: control hard selection, not group gains or dynamics.
    #[cfg(test)]
    pub(crate) fn trace_on_group(
        &self,
        session: &mut Session,
        input: u16,
        target: u8,
        group: usize,
    ) -> Trace {
        assert_eq!(self.config.active, 1);
        assert!(group < self.config.groups);
        session.selected.clear();
        session.selected.push(group);
        session.energy_width = 0;
        let mut trace = evolve::<true, _>(
            &self.config,
            &self.router,
            &self.bias,
            self.memory.as_ref(),
            &self.fabric,
            session,
            input,
            |i| &self.groups[i],
        );
        self.finish_trace(&mut trace, session, target);
        trace
    }
}

/// Only router, output bias, recurrent state and at most cache_groups group blocks
/// are resident. Cold group weights are sought from the same .synthera artifact.
pub struct LazyModel {
    fabric: fabric::Fabric,
    memory: Option<memory::Weights>,
    pub config: Config,
    pub trained_bytes: u64,
    pub file_bytes: u64,
    route_every: Option<usize>,
    router: Vec<f32>,
    bias: [f32; VOCAB],
    file: File,
    offset: u64,
    blocks: Vec<Option<Group>>,
    last_use: Vec<u64>,
    clock: u64,
    cache_groups: usize,
}

impl LazyModel {
    pub fn load(path: &Path, cache_groups: usize) -> Result<Self> {
        Self::from_header(format::open(path)?, cache_groups)
    }

    /// Validate the checkpoint once and size the cache from its routing configuration.
    pub fn load_for_inference(path: &Path, cache: Option<usize>) -> Result<Self> {
        let source = format::open(path)?;
        let slots = cache.unwrap_or(source.config.active);
        if slots < source.config.active {
            return Err("cache-groups must accommodate all active groups".into());
        }
        Self::from_header(source, slots)
    }

    fn from_header(source: format::Header, cache_groups: usize) -> Result<Self> {
        let count = source.config.groups;
        if cache_groups == 0 || cache_groups > count {
            return Err("cache-groups must be between 1 and total groups".into());
        }
        Ok(Self {
            config: source.config, trained_bytes: source.trained_bytes,
            file_bytes: source.file_bytes, route_every: source.route_every,
            memory: source.memory,
            fabric: source.fabric,
            router: source.router, bias: source.bias,
            file: source.file, offset: source.group_offset,
            blocks: vec![None; count], last_use: vec![0; count],
            clock: 0, cache_groups,
        })
    }

    pub fn session(&self) -> Session { Session::new(&self.config) }

    pub fn routing_interval(&self) -> usize {
        self.route_every.unwrap_or(self.config.chunk)
    }

    pub fn parameter_count(&self) -> usize {
        self.config.parameter_count() + self.memory.map_or(0, |_| memory::PARAMS) + self.fabric.weights.len()
    }

    pub fn checkpoint_version(&self) -> u32 {
        if self.fabric.development.is_some() {
            7
        } else if self.fabric.flags != 0 {
            6
        } else if self.memory.is_some() {
            5
        } else if self.route_every.is_some() {
            4
        } else {
            3
        }
    }

    pub fn resident_groups(&self) -> usize {
        self.blocks.iter().filter(|b| b.is_some()).count()
    }

    fn ensure(&mut self, indexes: &[usize]) -> Result<()> {
        for &i in indexes {
            self.clock += 1;
            if self.blocks[i].is_none() {
                if self.resident_groups() >= self.cache_groups {
                    let victim = (0..self.blocks.len())
                        .filter(|j| self.blocks[*j].is_some() && !indexes.contains(j))
                        .min_by_key(|j| self.last_use[*j])
                        .ok_or("cache too small for the selected group set")?;
                    let block = self.blocks[victim].as_mut().expect("resident victim");
                    if block.electrical.len() == self.config.width {
                        // Publish the slot at its new ID only after a complete read.
                        if let Err(err) = format::read_group_into(
                            &mut self.file,
                            &self.config,
                            self.offset,
                            i,
                            block,
                        ) {
                            // Some arrays may already contain weights for the new ID.
                            self.blocks[victim] = None;
                            return Err(err);
                        }
                        self.blocks.swap(victim, i);
                    } else {
                        self.blocks[victim] = None;
                        self.blocks[i] = Some(format::read_group(
                            &mut self.file,
                            &self.config,
                            self.offset,
                            i,
                        )?);
                    }
                } else {
                    self.blocks[i] = Some(format::read_group(
                        &mut self.file,
                        &self.config,
                        self.offset,
                        i,
                    )?);
                }
            }
            self.last_use[i] = self.clock;
        }
        Ok(())
    }

    pub fn predict(&mut self, session: &mut Session, input: u16) -> Result<[f32; VOCAB]> {
        self.fabric.prepare(
            &self.config,
            &self.router,
            session,
            input,
            self.routing_interval(),
        );
        self.ensure(&session.selected)?;
        Ok(evolve::<false, _>(
            &self.config,
            &self.router,
            &self.bias,
            self.memory.as_ref(),
            &self.fabric,
            session,
            input,
            |i| self.blocks[i].as_ref().expect("routed group loaded"),
        )
        .probabilities)
    }
}

// Bound the per-observation change without abruptly clipping pre-trained weights.
fn local_step(weight: &mut f32, lr: f32, gradient: f32) {
    if gradient.is_finite() {
        *weight -= lr * gradient.clamp(-1.0, 1.0);
    }
}

// The head is stored as [output byte][neuron]. Keep reads and writes
// contiguous while accumulating each neuron's signal in the same byte order.
fn update_readout_rows(
    head: &mut [f32],
    activations: &[f32],
    error: &[f32; VOCAB],
    gain: f32,
    scale: f32,
    lr: f32,
    signals: &mut [f32],
) {
    for (row, &delta) in head.chunks_exact_mut(activations.len()).zip(error) {
        let gradient = delta * gain * scale;
        if signals.is_empty() {
            for (weight, &activity) in row.iter_mut().zip(activations) {
                local_step(weight, lr, gradient * activity);
            }
        } else {
            for ((weight, &activity), signal) in row.iter_mut().zip(activations).zip(&mut *signals)
            {
                *signal += delta * *weight;
                local_step(weight, lr, gradient * activity);
            }
        }
    }
}

fn update_bounded_projection(
    head: &mut [f32],
    activations: &[f32],
    error: &[f32; VOCAB],
    gain: f32,
    scale: f32,
    lr: f32,
) {
    let bounded_activity = activations.iter().all(|v| v.abs() <= 1.0);
    for (row, &delta) in head.chunks_exact_mut(activations.len()).zip(error) {
        let gradient = delta * gain * scale;
        if bounded_activity && gradient.abs() <= 1.0 {
            // Finite factors bounded by one cannot produce a nonfinite or
            // out-of-range product. Keep the original multiplication order.
            for (weight, &activity) in row.iter_mut().zip(activations) {
                *weight -= lr * (gradient * activity);
            }
        } else {
            for (weight, &activity) in row.iter_mut().zip(activations) {
                local_step(weight, lr, gradient * activity);
            }
        }
    }
}

pub(crate) fn validate_routing_interval(bytes: usize) -> Result<()> {
    if !(1..=4096).contains(&bytes) {
        return Err("routing interval must be between 1 and 4096 bytes".into());
    }
    Ok(())
}

fn route(config: &Config, router: &[f32], session: &mut Session, input: u16, route_every: usize) {
    assert!(
        (input as usize) < INPUTS,
        "input must be a byte or START token"
    );
    if route_every != 1 {
        session.energy_width = 0;
        if session.ticks % route_every as u64 != 0 {
            return;
        }
    }
    let energy = |g| {
        let offset = g * config.width;
        session.v[offset..offset + config.width]
            .iter()
            .map(|v| v.abs())
            .sum::<f32>()
            / config.width as f32
    };
    let row = &router[input as usize * config.groups..][..config.groups];
    if route_every != 1 {
        let scores = row
            .iter()
            .enumerate()
            .map(|(g, &weight)| (g, weight + 0.08 * energy(g) + session.fabric.offsets.get(g).copied().unwrap_or(0.)));
        select_groups(config.active, &mut session.selected, scores);
        return;
    }
    // Between consecutive routing ticks only the previous active groups
    // could have changed voltages. Recompute the rest on cache invalidation.
    if session.energy_width == config.width && session.routing_energy.len() == config.groups {
        for &g in &session.selected {
            session.routing_energy[g] = energy(g);
        }
    } else {
        session.routing_energy.resize(config.groups, 0.0);
        for g in 0..config.groups {
            session.routing_energy[g] = energy(g);
        }
        session.energy_width = config.width;
    }
    let scores = row
        .iter()
        .zip(&session.routing_energy)
        .enumerate()
        .map(|(g, (&weight, &energy))| (g, weight + 0.08 * energy + session.fabric.offsets.get(g).copied().unwrap_or(0.)));
    select_groups(config.active, &mut session.selected, scores);
}

// Fixed contextual bank assignment, learned selection within the bank.
// The previous byte is observed context, never the prediction target.
fn route_banked(config: &Config, router: &[f32], session: &mut Session, input: u16, live:Option<usize>) {
    let banks = config.groups.div_ceil(64);
    let key = (u64::from(session.fabric.previous_input)*257+u64::from(input))
        .wrapping_mul(0x9e3779b97f4a7c15);
    let bank = ((key ^ (key >> 32)) % live.unwrap_or(banks) as u64) as usize;
    route_bank(config,router,session,input,bank,banks);
}

pub(crate) fn bank_of(group:usize,groups:usize)->usize {
    ((group+1)*groups.div_ceil(64)-1)/groups
}
fn route_semantic(config:&Config,router:&[f32],session:&mut Session,input:u16,w:&[f32],mode:chunk::Mode,live:Option<usize>){
    let banks=live.unwrap_or(config.groups.div_ceil(64));
    let context=session.chunk.context();
    // Deterministic sparse exploration, independent of the prediction target.
    if mode.stable(){session.bank_visits.resize(banks,0);}
    let bank=if session.ticks%16==0 {((session.ticks/16)%banks as u64) as usize}
        else {(0..banks).map(|b|{
            let score=chunk::bounded_bank_score(w,config.width,b,input,&context,mode);
            let penalty=if mode.stable(){0.10*((1.+session.bank_visits[b] as f32)/(1.+session.ticks as f32/banks as f32)).ln()}else{0.};
            (b,score-penalty)
        }).max_by(|a,b|a.1.total_cmp(&b.1).then_with(||b.0.cmp(&a.0))).unwrap().0};
    if mode.stable(){session.bank_visits[bank]+=1;}
    route_bank(config,router,session,input,bank,config.groups.div_ceil(64));
}
fn route_bank(config:&Config,router:&[f32],session:&mut Session,input:u16,bank:usize,banks:usize){
    let begin = bank*config.groups/banks;
    let end = (bank+1)*config.groups/banks;
    let row = &router[input as usize*config.groups..][..config.groups];
    let scores = (begin..end).map(|g| {
        let offset = g*config.width;
        let energy = session.v[offset..offset+config.width].iter().map(|v|v.abs()).sum::<f32>()/config.width as f32;
        (g,row[g]+0.08*energy)
    });
    select_groups(config.active,&mut session.selected,scores);
    session.energy_width=0;
}

fn select_groups(
    active: usize,
    selected: &mut Vec<usize>,
    scores: impl Iterator<Item = (usize, f32)>,
) {
    let order =
        |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    selected.clear();
    if active == 1 {
        let (best, _) = scores.min_by(order).expect("validated at least one group");
        selected.push(best);
        return;
    }
    if active == 2 {
        let mut scores = scores;
        let mut best = scores.next().expect("validated at least two groups");
        let mut second = scores.next().expect("validated at least two groups");
        if order(&second, &best).is_lt() {
            std::mem::swap(&mut best, &mut second);
        }
        // Keep the best ordered pair without collecting or partitioning all
        // scores; use the same total order as the general top-k path.
        for entry in scores {
            if order(&entry, &second).is_lt() {
                if order(&entry, &best).is_lt() {
                    second = best;
                    best = entry;
                } else {
                    second = entry;
                }
            }
        }
        selected.extend([best.0, second.0]);
        return;
    }
    let mut ranks: Vec<_> = scores.collect();
    if active < ranks.len() {
        ranks.select_nth_unstable_by(active, order);
        ranks.truncate(active);
    }
    // Preserve the exact processing order, including lower IDs on ties:
    // reordering active groups could change floating-point accumulation.
    ranks.sort_unstable_by(order);
    selected.extend(ranks.into_iter().map(|(i, _)| i));
}

// Fixed row widths let the compiler unroll the dot product without changing
// its accumulation order or the on-disk readout layout.
fn add_fixed_logits<const W: usize>(
    logits: &mut [f32; VOCAB],
    weights: &[f32],
    voltages: &[f32; W],
    factor: f32,
) {
    for (logit, row) in logits.iter_mut().zip(weights.chunks_exact(W)) {
        let row: &[f32; W] = row.try_into().expect("full projection row");
        *logit += factor * row.iter().zip(voltages).map(|(w, v)| w * v).sum::<f32>();
    }
}

// Inference advances the same recurrence without constructing per-cell traces.
// Training keeps its owned snapshots for subsequent updates and backward passes.
fn evolve<'a, const RECORD: bool, F: Fn(usize) -> &'a Group>(
    config: &Config,
    router: &[f32],
    bias: &[f32; VOCAB],
    memory: Option<&memory::Weights>,
    fabric: &fabric::Fabric,
    session: &mut Session,
    input: u16,
    group: F,
) -> Trace {
    let width = config.width;
    std::mem::swap(&mut session.bus, &mut session.previous_bus);
    session.bus.fill(0.0);
    let old_bus = if RECORD {
        session.previous_bus.clone()
    } else {
        Vec::new()
    };
    let mut cells = if RECORD {
        session.pool.pop().unwrap_or_else(|| Vec::with_capacity(config.active))
    } else {
        Vec::new()
    };
    let mut logits = *bias;
    let integrated=fabric.chunk_mode().is_some_and(chunk::Mode::integrated);
    let shared_context=if integrated {session.chunk.context()}else{[0.;chunk::D]};
    let active=session.selected.len();
    cells.truncate(active);
    let scale = ((active.max(1) * width) as f32).sqrt().recip();
    if fabric.enhanced(){session.fabric.readout.resize(width,0.);}
    for (slot, &g) in session.selected.iter().enumerate() {
        let b = group(g);
        let begin = g * width;
        let range = begin..begin + width;
        let semantic_gain=if let Some(mode)=fabric.chunk_mode().filter(|m|m.semantic()){
            chunk::bounded_bank_score(fabric.hierarchy_weights(),width,bank_of(g,config.groups),input,&shared_context,mode)
        }else{0.};
        let gain = 2.0 * sigmoid(router[input as usize * config.groups + g]
            + session.fabric.offsets.get(g).copied().unwrap_or(0.)+semantic_gain);
        let mut record = RECORD.then(|| {
            if slot == cells.len() {
                cells.push(CellTrace {
                    index:g, gain,
                    features:if fabric.enhanced(){vec![0.;width]}else{Vec::new()},
                    old_v:vec![0.;width],old_c:vec![0.;width],old_p:vec![0.;width],
                    new_v:vec![0.;width],new_c:vec![0.;width],activation:vec![0.;width],
                    activation_slope:session.plasticity.as_ref().map(|_|vec![0.;width]),
                    gate:vec![0.;width],rc:vec![0.;width],rp:vec![0.;width],
                });
            }
            let old = &mut cells[slot];
            old.index = g;
            old.gain = gain;
            old.old_v.copy_from_slice(&session.v[range.clone()]);
            old.old_c.copy_from_slice(&session.c[range.clone()]);
            old.old_p.copy_from_slice(&session.p[range.clone()]);
            old
        });
        // Read the left neighbor's old voltage even after overwriting it in
        // place. The first neuron wraps to the group's last old voltage.
        if fabric.mesh() {
            session.fabric.old_group.resize(width, 0.0);
            session.fabric.old_group.copy_from_slice(&session.v[range.clone()]);
        }
        let mut neighbor = session.v[range.end - 1];
        for j in 0..width {
            let i = begin + j;
            let (old_v, old_c, old_p) = (session.v[i], session.c[i], session.p[i]);
            let (excitability, fast_lateral) = session
                .plasticity
                .as_ref()
                .map_or((0.0, 0.0), |p| (p.excitability[i], p.lateral[i]));
            let drive = b.embed[input as usize * width + j]
                + b.electrical[j] * old_v
                + b.chemical[j] * old_c
                + b.protein[j] * old_p
                + (b.lateral[j] + fast_lateral) * neighbor
                + b.relay[j] * session.previous_bus[j]
                + fabric.extra(&session.fabric, g, j)
                + if let Some(mode)=fabric.chunk_mode().filter(|m|m.integrated()) {chunk::bounded_drive(fabric.hierarchy_weights(),width,j,input,&shared_context,mode)}else{0.};
            let drive = if fabric.mesh() { drive + fabric.mesh_drive(g, j, &session.fabric.old_group, &session.previous_bus) } else { drive };
            let activation = (drive * (1.0 + excitability)).tanh();
            let gate = sigmoid(b.gate[j] + 0.12 * old_p + 0.20 * session.surprise);
            let new_v = old_v + gate * (activation - old_v);
            let (rc,rp,new_c,new_p)=if fabric.consolidates(){
                let w=fabric.composition(j);
                let context=session.previous_bus[(j+width-1)%width];
                let c=consolidation::Stage::write(new_v,old_c,context,b.chemical_decay[j],session.fabric.novelty,w);
                let p=consolidation::Stage::write(c.next,old_p,context,b.protein_decay[j],session.fabric.novelty,&w[4..]);
                session.fabric.readout[j]=(consolidation::SCALE*(new_v+w[8]*c.next+w[9]*p.next)).tanh();
                (c.retain,p.retain,c.next,p.next)
            }else{
                let rc = sigmoid(b.chemical_decay[j]);
                let rp = sigmoid(b.protein_decay[j]);
                let c = rc * old_c + (1.0 - rc) * new_v;
                let p = rp * old_p + (1. - rp) * c;
                if fabric.trace_readout() {
                    let w = fabric.trace_weights(j);
                    session.fabric.readout[j] =
                        (consolidation::SCALE * (new_v + w[0] * c + w[1] * p)).tanh();
                } else if fabric.enhanced() {
                    session.fabric.readout[j] = (consolidation::SCALE * new_v).tanh();
                }
                (rc, rp, c, p)
            };
            session.v[i] = new_v;
            session.c[i] = new_c;
            session.p[i] = new_p;
            session.bus[j] += new_v / active as f32;
            if let Some(p) = &mut session.plasticity {
                p.update(i, neighbor, new_v, session.surprise);
            }
            neighbor = old_v;
            if let Some(cell) = &mut record {
                cell.new_v[j] = new_v;
                cell.new_c[j] = new_c;
                cell.activation[j] = activation;
                if let Some(slope) = &mut cell.activation_slope {
                    slope[j] = (1.0 - activation.powi(2)) * (1.0 + excitability);
                }
                cell.gate[j] = gate;
                cell.rc[j] = rc;
                cell.rp[j] = rp;
            }
        }
        let voltages = if fabric.enhanced(){
            if let Some(cell)=record {cell.features.copy_from_slice(&session.fabric.readout);}
            &session.fabric.readout[..]
        }else{&session.v[range]};
        let factor = gain * scale;
        if let Ok(v) = <&[f32; 8]>::try_from(voltages) {
            add_fixed_logits(&mut logits, &b.head, v, factor);
        } else if let Ok(v) = <&[f32; 32]>::try_from(voltages) {
            add_fixed_logits(&mut logits, &b.head, v, factor);
        } else if let Ok(v) = <&[f32; 16]>::try_from(voltages) {
            add_fixed_logits(&mut logits, &b.head, v, factor);
        } else {
            for (y, logit) in logits.iter_mut().enumerate() {
                let row = &b.head[y * width..(y + 1) * width];
                *logit += factor * row.iter().zip(voltages).map(|(w, v)| w * v).sum::<f32>();
            }
        }
    }
    let chunk_trace=if let Some(mode)=fabric.chunk_mode(){
        chunk::forward(fabric.hierarchy_weights(),&mut session.chunk,input,&session.bus,&mut logits,mode,RECORD)
    }else{None};
    let wide_trace=if fabric.chunk_mode().is_some_and(chunk::Mode::wide){
        let at=chunk::wide_offset(width,config.groups.div_ceil(64));
        chunk::forward(&fabric.hierarchy_weights()[at..],&mut session.wide_chunk,input,&session.bus,&mut logits,chunk::Mode::Stable,RECORD)
    }else{None};
    let hierarchy_trace=if fabric.hierarchy() && fabric.chunk_mode().is_none(){
        hierarchy::forward(fabric.hierarchy_weights(),&mut session.hierarchy,input,&session.bus,&mut logits,fabric.fixed_hierarchy(),fabric.hard_hierarchy(),RECORD)
    }else{None};
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0f32;
    for v in &mut logits {
        *v = (*v - maximum).exp();
        total += *v;
    }
    for v in &mut logits {
        *v /= total;
    }
    let mut slow = Vec::new();
    if fabric.scales() {
        if RECORD {
            slow.reserve_exact(4 * width);
            slow.extend_from_slice(&session.fabric.slow);
            slow.extend_from_slice(&session.bus);
        }
        fabric.advance(&mut session.fabric, &session.bus);
    }
    if let Some(weights) = memory {
        let selective = fabric.selective();
        let query = !selective || (session.ticks >= 8 && session.ticks % 4 == 0
            && logits.iter().copied().fold(0.0, f32::max) < 0.5);
        if query && session.ticks != 0 { session.fabric.lookups += 1; }
        session.memory.get_or_insert_with(Default::default)
            .read(weights, &session.bus, input, &mut logits, selective, query);
    }
    session.ticks += 1;
    Trace {
        hierarchy: hierarchy_trace,
        chunk:chunk_trace,
        wide_chunk:wide_trace,
        slow,
        memory: None,
        input,
        target: 0,
        cells,
        old_bus,
        probabilities: logits,
    }
}

#[cfg(test)]
mod plasticity_tests {
    use super::*;

    #[test]
    fn fixed_width_logits_match_dynamic_rows_bit_for_bit() {
        fn check<const W: usize>() {
            let mut rng = Rng::new(73);
            let weights: Vec<_> = (0..VOCAB * W).map(|_| rng.float() * 2.0 - 1.0).collect();
            let input: [f32; W] = std::array::from_fn(|_| rng.float() * 2.0 - 1.0);
            for v in [input, [0.0; W], [-0.0; W]] {
                let mut actual = std::array::from_fn(|i| (i as f32 - 128.0) / 128.0);
                let mut expected = actual;
                for (y, logit) in expected.iter_mut().enumerate() {
                    let row = &weights[y * W..(y + 1) * W];
                    let dot: f32 = row.iter().zip(&v).map(|(w, v)| w * v).sum();
                    *logit += 0.173 * dot;
                }
                add_fixed_logits(&mut actual, &weights, &v, 0.173);
                assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
            }
        }
        check::<8>();
        check::<16>();
        check::<32>();
    }

    #[test]
    fn lazy_replacement_reuses_storage_and_discards_failed_loads() {
        use std::fs::{self, OpenOptions};
        use std::io::{Seek, SeekFrom, Write};
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "synthera-lazy-reuse-{}-{stamp}.synthera",
            std::process::id()
        ));
        let eager = Model::new(Config {
            groups: 3,
            active: 1,
            width: 8,
            chunk: 1,
            seed: 73,
        })
        .unwrap();
        eager.save(&path).unwrap();
        let mut lazy = LazyModel::load(&path, 1).unwrap();
        lazy.ensure(&[0]).unwrap();
        let ptrs = lazy.blocks[0]
            .as_ref()
            .unwrap()
            .arrays()
            .map(|w| w.as_ptr());
        lazy.ensure(&[1]).unwrap();
        assert!(lazy.blocks[0].is_none());
        let reused = lazy.blocks[1].as_ref().unwrap().arrays();
        assert_eq!(ptrs, reused.map(|w| w.as_ptr()));
        assert_eq!(reused, eager.groups[1].arrays());

        // Fail late in a load, after the victim's other arrays changed.
        let mut writable = OpenOptions::new().write(true).open(&path).unwrap();
        let last = lazy.offset + (3 * Group::floats(8) - 1) as u64 * 4;
        writable.seek(SeekFrom::Start(last)).unwrap();
        writable.write_all(&f32::NAN.to_le_bytes()).unwrap();
        drop(writable);
        assert!(lazy.ensure(&[2]).is_err());
        assert_eq!(lazy.resident_groups(), 0);
        lazy.ensure(&[1]).unwrap();
        assert_eq!(
            lazy.blocks[1].as_ref().unwrap().arrays(),
            eager.groups[1].arrays()
        );
        drop(lazy);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn prediction_matches_traced_forward_with_and_without_plasticity() {
        for (width, active) in [(1, 1), (8, 2), (13, 3)] {
            let model = Model::new(Config {
                width,
                active,
                groups: 4,
                chunk: 3,
                seed: 73,
            })
            .unwrap();
            for plastic in [false, true] {
                let mut traced = model.session();
                if plastic {
                    traced.enable_plasticity();
                }
                let mut inference = traced.clone();
                let mut previous = START;
                for observed in (0..=u8::MAX).rev() {
                    let trace = model.trace(&mut traced, previous, observed);
                    let predicted = model.predict(&mut inference, previous);
                    assert_eq!(
                        predicted.map(f32::to_bits),
                        trace.probabilities.map(f32::to_bits)
                    );
                    assert_eq!(inference.selected, traced.selected);
                    inference.observe(&predicted, observed);
                    traced.observe(&trace.probabilities, observed);
                    previous = observed as u16;
                }
            }
        }
    }

    #[test]
    fn sparse_dispatch_matches_full_sort_order() {
        for group_count in [1, 2, 17, 256] {
            for active in [1, 2.min(group_count), group_count] {
                let config = Config {
                    groups: group_count,
                    active,
                    width: 3,
                    chunk: 4,
                    seed: 73,
                };
                let mut state = Session::new(&config);
                let mut router = vec![0.0; INPUTS * group_count];
                for (i, weight) in router.iter_mut().enumerate() {
                    *weight = ((i * 11) % 29) as f32 * 0.007;
                }
                for (i, voltage) in state.v.iter_mut().enumerate() {
                    *voltage = (i % 9) as f32 * -0.125;
                }

                for input in [START, u16::from(b'a'), u16::from(b'b')] {
                    let mut expected: Vec<_> = (0..group_count)
                        .map(|g| {
                            let v = &state.v[g * 3..g * 3 + 3];
                            let energy = v.iter().map(|x| x.abs()).sum::<f32>() / 3.0;
                            (g, router[input as usize * group_count + g] + 0.08 * energy)
                        })
                        .collect();
                    expected.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let expected: Vec<_> = expected[..active].iter().map(|x| x.0).collect();
                    route(&config, &router, &mut state, input, config.chunk);
                    assert_eq!(state.selected, expected);

                    state.ticks += 1;
                    route(&config, &router, &mut state, u16::from(b'z'), config.chunk);
                    assert_eq!(state.selected, expected);
                    state.ticks += 3;
                }

                router.fill(0.0);
                let mut state = Session::new(&config);
                route(&config, &router, &mut state, START, config.chunk);
                assert_eq!(state.selected, (0..active).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn cached_routing_matches_full_sort_during_recurrence() {
        for active in [1, 2, 3, 8] {
            let mut model = Model::new(Config {
                groups: 8,
                active,
                width: 8,
                chunk: 4,
                seed: 73,
            })
            .unwrap();
            let mut session = model.session();
            session.enable_plasticity();
            let mut input = START;
            for i in 0..256 {
                // Exercise invalidation when switching to the normal cadence
                // and then resuming every-byte routing on the same session.
                let interval = if (73..151).contains(&i) { 4 } else { 1 };
                model.set_routing_interval(interval).unwrap();
                let expected = if session.ticks % interval as u64 == 0 {
                    let row = &model.router[input as usize * 8..][..8];
                    let mut ranks: Vec<_> = session
                        .v
                        .chunks_exact(8)
                        .zip(row)
                        .enumerate()
                        .map(|(g, (v, weight))| {
                            let mean = v.iter().map(|x| x.abs()).sum::<f32>() / 8.0;
                            (g, weight + 0.08 * mean)
                        })
                        .collect();
                    ranks.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    ranks[..active].iter().map(|(g, _)| *g).collect()
                } else {
                    session.selected.clone()
                };
                let p = model.predict(&mut session, input);
                assert_eq!(session.selected, expected, "active={active}, step={i}");
                let byte = ((i * 29 + i / 3) % 256) as u8;
                session.observe(&p, byte);
                input = u16::from(byte);
            }
        }
    }

    #[test]
    fn top_two_keeps_earlier_ties_after_promotions() {
        let config = Config {
            groups: 6,
            active: 2,
            width: 1,
            chunk: 1,
            seed: 73,
        };
        let mut state = Session::new(&config);
        let mut router = vec![0.0; INPUTS * config.groups];
        router[..6].copy_from_slice(&[-2.0, 0.5, 0.5, 1.0, 1.0, 1.0]);
        route(&config, &router, &mut state, 0, config.chunk);
        assert_eq!(state.selected, [3, 4]);
        router[..6].copy_from_slice(&[-9.0, -8.0, -8.0, -7.0, -12.0, -10.0]);
        route(&config, &router, &mut state, 0, config.chunk);
        assert_eq!(state.selected, [3, 1]);
    }

    #[test]
    fn contiguous_readout_matches_neuron_first_update_bit_for_bit() {
        for width in [1, 7, 32] {
            let head: Vec<_> = (0..VOCAB * width)
                .map(|i| (i % 31) as f32 / 17.0 - 0.9)
                .collect();
            let activations: Vec<_> = (0..width).map(|i| (i % 7) as f32 / 4.0 - 0.8).collect();
            let error: [f32; VOCAB] = std::array::from_fn(|i| (i % 11) as f32 / 7.0 - 0.5);
            let (gain, scale, lr) = (1.13, 0.17, 0.01);
            let mut expected = head.clone();
            let mut expected_signals = vec![0.0; width];
            for j in 0..width {
                for (byte, &delta) in error.iter().enumerate() {
                    let weight = &mut expected[byte * width + j];
                    expected_signals[j] += delta * *weight;
                    local_step(weight, lr, delta * gain * scale * activations[j]);
                }
            }

            let mut full = head.clone();
            let mut signals = vec![0.0; width];
            update_readout_rows(
                &mut full,
                &activations,
                &error,
                gain,
                scale,
                lr,
                &mut signals,
            );
            let mut readout = head;
            update_readout_rows(&mut readout, &activations, &error, gain, scale, lr, &mut []);
            for (full, (readout, expected)) in full.iter().zip(readout.iter().zip(expected.iter()))
            {
                assert_eq!(full.to_bits(), expected.to_bits());
                assert_eq!(readout.to_bits(), expected.to_bits());
            }
            for (actual, expected) in signals.iter().zip(expected_signals.iter()) {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn adaptive_activation_slope_matches_finite_difference() {
        let cfg = Config { groups: 1, active: 1, width: 4, chunk: 1, seed: 73 };
        let model = Model::new(cfg).unwrap();
        for excitability in [-0.2_f32, 0.0, 0.2] {
            let mut session = model.session();
            session.enable_plasticity();
            session.plasticity.as_mut().unwrap().excitability.fill(excitability);
            let trace = model.trace(&mut session, START, b'a');
            let cell = &trace.cells[0];
            let epsilon = 0.001_f32;
            for j in 0..model.config.width {
                let drive = model.groups[cell.index].embed[START as usize * model.config.width + j];
                let plus = ((drive + epsilon) * (1.0 + excitability)).tanh();
                let minus = ((drive - epsilon) * (1.0 + excitability)).tanh();
                let numerical = (plus - minus) / (2.0 * epsilon);
                assert!((cell.activation_slope.as_ref().unwrap()[j] - numerical).abs() < 0.0002);
            }
        }
    }

    #[test]
    fn autonomous_traces_are_bounded_and_session_local() {
        let cfg = Config { groups: 2, active: 1, width: 4, chunk: 1, seed: 73 };
        let model = Model::new(cfg).unwrap();
        let mut a = model.session();
        let b = model.session();
        a.enable_plasticity();
        for _ in 0..1000 {
            let p = model.predict(&mut a, b'a' as u16);
            assert!(p.iter().all(|x| x.is_finite()));
            a.observe(&p, b'a');
        }
        let p = a.plasticity.as_ref().unwrap();
        assert!(p.excitability.iter().any(|x| x.abs() > 0.0));
        assert!(p.excitability.iter().all(|x| x.abs() <= 0.2));
        assert!(p.lateral.iter().all(|x| x.abs() <= 0.25));
        assert!(b.plasticity.is_none());
    }

    #[test]
    fn trace_free_bias_updates_match_traced_bias_updates_bit_for_bit() {
        let config = Config {
            groups: 4,
            active: 2,
            width: 7,
            chunk: 4,
            seed: 73,
        };
        let mut baseline = Model::new(config.clone()).unwrap();
        let mut fast = Model::new(config).unwrap();
        let mut base_session = baseline.session();
        base_session.enable_plasticity();
        let mut fast_session = fast.session();
        let mut input = START;
        let lr = 0.01;
        for observed in (0..=u8::MAX).rev() {
            let trace = baseline.trace(&mut base_session, input, observed);
            let mut error = trace.probabilities;
            error[observed as usize] -= 1.0;
            for (bias, delta) in baseline.bias.iter_mut().zip(error) {
                local_step(bias, lr, delta);
            }
            base_session.observe(&trace.probabilities, observed);
            let prediction = fast
                .adapt_step_with_update(
                    &mut fast_session,
                    input,
                    observed,
                    lr,
                    OnlineUpdate::BiasOnly,
                )
                .unwrap();
            assert_eq!(
                prediction.map(f32::to_bits),
                trace.probabilities.map(f32::to_bits)
            );
            assert_eq!(fast.bias.map(f32::to_bits), baseline.bias.map(f32::to_bits));
            input = observed as u16;
        }
        assert_eq!(fast.trained_bytes, 256);
    }

    #[test]
    fn bias_only_adaptation_changes_no_neuron_or_router_weights() {
        let cfg = Config {
            groups: 2,
            active: 1,
            width: 4,
            chunk: 1,
            seed: 73,
        };
        let initial = Model::new(cfg).unwrap();
        let mut model = initial.clone();
        let mut session = model.session();
        let mut reference = initial.session();
        reference.enable_plasticity();
        let expected_first = initial.predict(&mut reference, START);
        for (index, &observed) in b"abracadabra".iter().enumerate() {
            let probabilities = model
                .adapt_step_with_update(&mut session, START, observed, 0.01, OnlineUpdate::BiasOnly)
                .unwrap();
            if index == 0 {
                assert_eq!(probabilities, expected_first);
            }
        }
        assert_ne!(model.bias, initial.bias);
        assert_eq!(model.router, initial.router);
        assert_eq!(model.trained_bytes, 11);
        assert!(session.plasticity.is_some());
        for (adapted, original) in model.groups.iter().zip(&initial.groups) {
            assert_eq!(adapted.arrays(), original.arrays());
        }
    }

    #[test]
    fn streaming_readout_matches_original_at_every_step() {
        let config = Config {
            groups: 4,
            active: 2,
            width: 7,
            chunk: 3,
            seed: 73,
        };
        let mut reference = Model::new(config.clone()).unwrap();
        let mut candidate = Model::new(config).unwrap();
        let mut a = reference.session();
        let mut b = candidate.session();
        let mut input = START;
        for target in (0..=u8::MAX).rev() {
            let old = reference
                .adapt_step_with_update(&mut a, input, target, 0.01, OnlineUpdate::ReadoutOnly)
                .unwrap();
            let new = candidate
                .adapt_stream_readout_step(&mut b, input, target, 0.01)
                .unwrap();
            assert_eq!(old.map(f32::to_bits), new.map(f32::to_bits));
            assert_eq!(
                reference.bias.map(f32::to_bits),
                candidate.bias.map(f32::to_bits)
            );
            input = target as u16;
        }
        assert_eq!(candidate.trained_bytes, reference.trained_bytes);
        for (group_a, group_b) in reference.groups.iter().zip(&candidate.groups) {
            assert!(group_a
                .head
                .iter()
                .zip(&group_b.head)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    fn bounded_projection_matches_clipped_and_nonfinite_rows() {
        let errors = [0.0, -0.0, 1.0, -1.0, 2.0, f32::INFINITY, f32::NAN];
        let error = std::array::from_fn(|i| errors[i % errors.len()]);
        for voltages in [
            [1.0, -1.0, -0.0, 0.5],
            [1.05, f32::INFINITY, f32::NAN, -2.0],
        ] {
            let mut candidate = vec![0.125; VOCAB * voltages.len()];
            let mut reference = candidate.clone();
            update_readout_rows(&mut reference, &voltages, &error, 1.0, 1.0, 0.03, &mut []);
            update_bounded_projection(&mut candidate, &voltages, &error, 1.0, 1.0, 0.03);
            assert!(candidate
                .iter()
                .zip(reference)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    fn readout_only_matches_full_projection_update_without_touching_recurrence() {
        let initial = Model::new(Config {
            groups: 2,
            active: 1,
            width: 4,
            chunk: 1,
            seed: 73,
        })
        .unwrap();
        let mut full = initial.clone();
        let mut readout = initial.clone();
        let mut full_session = initial.session();
        let mut readout_session = initial.session();

        let all = full.adapt_step(&mut full_session, START, b'a', 0.04).unwrap();
        let partial = readout
            .adapt_step_with_update(&mut readout_session, START, b'a', 0.04, OnlineUpdate::ReadoutOnly)
            .unwrap();
        assert_eq!(all, partial);
        assert_eq!(full.bias, readout.bias);
        assert_ne!(initial.bias, readout.bias);
        assert_eq!(initial.router, readout.router);
        assert_eq!(readout.trained_bytes, 1);
        assert!(initial
            .groups
            .iter()
            .zip(&readout.groups)
            .any(|(a, b)| a.head != b.head));
        for ((original, updated), all) in
            initial.groups.iter().zip(&readout.groups).zip(&full.groups)
        {
            assert_eq!(updated.head, all.head);
            let [original_embed, _, original_recurrence @ ..] = original.arrays();
            let [updated_embed, _, updated_recurrence @ ..] = updated.arrays();
            assert_eq!(original_embed, updated_embed);
            assert_eq!(original_recurrence, updated_recurrence);
        }
    }

    #[test]
    fn local_learning_updates_neurons_without_a_training_window() {
        let cfg = Config { groups: 2, active: 1, width: 4, chunk: 1, seed: 73 };
        let mut model = Model::new(cfg).unwrap();
        let initial = model.clone();
        let mut session = model.session();
        let first = model.adapt_step(&mut session, b'a' as u16, b'b', 0.05).unwrap();
        let mut last = first;
        for _ in 0..255 {
            last = model.adapt_step(&mut session, b'a' as u16, b'b', 0.05).unwrap();
        }
        assert!(last[b'b' as usize] > first[b'b' as usize]);
        assert_eq!(model.trained_bytes, 256);
        assert!(model.groups.iter().zip(&initial.groups).any(|(a,b)| a.embed != b.embed));
        assert!(model.groups.iter().zip(&initial.groups).any(|(a,b)| a.head != b.head));
        assert_eq!(model.router, initial.router);
        let before = model.trained_bytes;
        assert!(model.adapt_step(&mut session, START, 0, f32::NAN).is_err());
        assert_eq!(model.trained_bytes, before);
    }
}

#[cfg(test)]
#[path = "frozen_probe.rs"]
mod frozen_probe;

#[cfg(test)]
mod banked_tests {
    use super::*;
    #[test]
    fn billion_shape_is_valid_without_allocating_model() -> Result<()> {
        let cfg=Config{groups:15000,active:1,width:128,chunk:64,seed:73};
        cfg.validate()?;
        assert_eq!(cfg.parameter_count(),1_004_175_256);
        Ok(())
    }
    #[test]
    fn banked_routing_is_deterministic_and_bounded() -> Result<()> {
        let mut model=Model::new(Config{groups:129,active:1,width:4,chunk:1,seed:73})?;
        model.enable_pathways("electric,banked")?;
        let(mut a,mut b)=(model.session(),model.session());
        let mut input=START;
        let mut seen=std::collections::BTreeSet::new();
        for byte in 0..=255u8 {
            assert_eq!(model.predict(&mut a,input),model.predict(&mut b,input));
            assert_eq!(a.active_groups(),b.active_groups());
            seen.extend(a.active_groups().iter().copied());
            input=u16::from(byte);
        }
        assert!(seen.len()>3);
        Ok(())
    }
}

#[cfg(test)]
mod hierarchy_integration_tests {
    use super::*;
    #[test]
    fn banked_hierarchy_upgrade_is_neutral_and_lazy_matches()->Result<()> {
        let mut original=Model::new(Config{groups:129,active:1,width:8,chunk:1,seed:73})?;
        original.enable_pathways("electric,banked")?;
        let mut expanded=original.clone();
        expanded.enable_pathways("electric,banked,hierarchy")?;
        assert_eq!(expanded.parameter_count()-original.parameter_count(),hierarchy::PARAMS);
        let (mut a,mut b)=(original.session(),expanded.session());
        let mut input=START;
        let data=b"the tree beside the road";
        for &byte in data {
            let p=original.predict(&mut a,input);let q=expanded.predict(&mut b,input);
            assert_eq!(p,q);
            a.observe(&p,byte);b.observe(&q,byte);input=u16::from(byte);
        }
        assert_eq!(b.hierarchy_statistics().0,data.len() as u64);
        assert!(expanded.enable_pathways("electric,banked,hierarchy-fixed").is_err());
        *expanded.fabric.weights.last_mut().unwrap()=0.2;
        let dir=std::env::temp_dir().join(format!("synthera-hierarchy-{}",std::process::id()));
        std::fs::create_dir(&dir)?;
        let result=(||->Result<()>{
            let path=dir.join("model.synthera");expanded.save(&path)?;
            let loaded=Model::load(&path)?;let mut lazy=LazyModel::load(&path,2)?;
            let(mut a,mut b)=(loaded.session(),lazy.session());
            let mut input=START;
            for &byte in b"the branch of a tree" {
                let p=loaded.predict(&mut a,input);let q=lazy.predict(&mut b,input)?;
                assert_eq!(p,q);a.observe(&p,byte);b.observe(&q,byte);input=u16::from(byte);
            }
            Ok(())
        })();
        std::fs::remove_dir_all(dir)?;result
    }
}

#[cfg(test)]
mod chunk_integration_tests {
    use super::*;
    #[test]
    fn chunk_upgrade_neutral_and_lazy_parity()->Result<()>{
        let mut original=Model::new(Config{groups:129,active:1,width:8,chunk:1,seed:73})?;
        original.enable_pathways("electric,banked")?;
        let mut expanded=original.clone();
        expanded.enable_pathways("electric,banked,chunk")?;
        assert_eq!(expanded.parameter_count()-original.parameter_count(),chunk::PARAMS);
        let (mut a,mut b)=(original.session(),expanded.session());
        let mut input=START;
        for &byte in b"a tree grows beside the river" {
            let p=original.predict(&mut a,input);let q=expanded.predict(&mut b,input);
            assert_eq!(p,q);
            a.observe(&p,byte);b.observe(&q,byte);input=u16::from(byte);
        }
        *expanded.fabric.weights.last_mut().unwrap()=0.2;
        let dir=std::env::temp_dir().join(format!("synthera-chunk-{}",std::process::id()));
        std::fs::create_dir(&dir)?;
        let result=(||->Result<()>{
            let path=dir.join("model.synthera");expanded.save(&path)?;
            let loaded=Model::load(&path)?;let mut lazy=LazyModel::load(&path,2)?;
            let(mut a,mut b)=(loaded.session(),lazy.session());
            let mut input=START;
            for &byte in b"the branch of a tree near the water"{
                let p=loaded.predict(&mut a,input);let q=lazy.predict(&mut b,input)?;
                assert_eq!(p,q);a.observe(&p,byte);b.observe(&q,byte);input=u16::from(byte);
            }
            Ok(())
        })();
        std::fs::remove_dir_all(dir)?;result
    }
}

#[cfg(test)]
#[test]
fn integrated_chunk_neutral_and_semantic_routes_bounded()->Result<()>{
    let cfg=Config{groups:129,active:1,width:8,chunk:1,seed:73};
    let mut base=Model::new(cfg.clone())?;base.enable_pathways("electric,banked")?;
    let mut integrated=base.clone();integrated.enable_pathways("electric,banked,chunk-integrated")?;
    assert_eq!(integrated.parameter_count()-base.parameter_count(),chunk::PARAMS+16);
    let(mut a,mut b)=(base.session(),integrated.session());
    for &byte in b"a shared representation"{
        assert_eq!(base.predict(&mut a,u16::from(byte)),integrated.predict(&mut b,u16::from(byte)));
    }
    assert!(base.enable_pathways("electric,banked,chunk-semantic").is_err());
    let mut semantic=Model::new(cfg)?;semantic.enable_pathways("electric,banked,chunk-semantic")?;
    let mut session=semantic.session();let mut banks=[false;3];
    for i in 0..64 {
        semantic.predict(&mut session,(i%7) as u16);
        assert_eq!(session.selected.len(),1);
        banks[bank_of(session.selected[0],129)]=true;
    }
    assert!(banks.into_iter().all(|b|b));
    Ok(())
}

#[cfg(test)]
#[test]
fn stable_and_wide_checkpoints_match_lazy_predictions()->Result<()>{
    let dir=std::env::temp_dir().join(format!("synthera-stable-wide-{}",std::process::id()));
    std::fs::create_dir(&dir)?;
    let result=(||->Result<()>{
        for spec in ["electric,banked,chunk-stable","electric,banked,chunk-wide"]{
            let mut model=Model::new(Config{groups:129,active:1,width:8,chunk:1,seed:73})?;
            model.enable_pathways(spec)?;
            *model.fabric.weights.last_mut().unwrap()=0.15;
            let path=dir.join(format!("{spec}.synthera"));model.save(&path)?;
            let full=Model::load(&path)?;let mut lazy=LazyModel::load(&path,2)?;
            let(mut a,mut b)=(full.session(),lazy.session());
            let mut input=START;
            for &byte in b"a shared representation of a branch beside the river"{
                let p=full.predict(&mut a,input);let q=lazy.predict(&mut b,input)?;
                assert_eq!(p,q);a.observe(&p,byte);b.observe(&q,byte);input=u16::from(byte);
            }
            if spec.ends_with("wide"){assert!(a.wide_chunk_statistics().0>0);}
        }
        Ok(())
    })();
    std::fs::remove_dir_all(dir)?;result
}
