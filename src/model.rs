//! Sparse Electrochemical State Fabric (SESF) reference implementation.
//! Byte-level, recurrent, explicitly routed and independent of Transformers.

use std::fs::File;
use std::path::Path;

use crate::{format, Result};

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
        if self.groups == 0 || self.groups > 256
            || self.active == 0 || self.active > self.groups
            || self.width == 0 || self.width > 4096
            || self.chunk == 0 || self.chunk > 4096
            || self.groups.checked_mul(self.width).unwrap_or(usize::MAX) > 262_144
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

#[derive(Clone)]
pub struct Model {
    pub config: Config,
    pub trained_bytes: u64,
    pub(crate) router: Vec<f32>,
    pub(crate) bias: [f32; VOCAB],
    pub(crate) groups: Vec<Group>,
}

#[derive(Clone, Debug)]
pub struct Session {
    pub(crate) v: Vec<f32>,
    pub(crate) c: Vec<f32>,
    pub(crate) p: Vec<f32>,
    pub(crate) bus: Vec<f32>,
    pub(crate) selected: Vec<usize>,
    pub(crate) ticks: u64,
    pub(crate) surprise: f32,
}

impl Session {
    pub fn new(config: &Config) -> Self {
        let units = config.groups * config.width;
        Self {
            v: vec![0.0; units], c: vec![0.0; units], p: vec![0.0; units],
            bus: vec![0.0; config.width], selected: Vec::new(),
            ticks: 0, surprise: 0.0,
        }
    }

    pub fn observe(&mut self, probabilities: &[f32; VOCAB], observed: u8) {
        let nll = -probabilities[observed as usize].max(1e-30).ln();
        self.surprise = 0.95 * self.surprise + 0.05 * (nll / 5.54518).min(3.0);
    }
}

#[derive(Clone)]
pub(crate) struct CellTrace {
    pub index: usize,
    pub old_v: Vec<f32>,
    pub old_c: Vec<f32>,
    pub old_p: Vec<f32>,
    pub new_v: Vec<f32>,
    pub new_c: Vec<f32>,
    pub activation: Vec<f32>,
    pub gate: Vec<f32>,
    pub rc: Vec<f32>,
    pub rp: Vec<f32>,
    pub gain: f32,
}

pub(crate) struct Trace {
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
        Ok(Self { config, trained_bytes: 0, router, bias: [0.0; VOCAB], groups })
    }

    pub fn load(path: &Path) -> Result<Self> {
        let mut source = format::open(path)?;
        let mut groups = Vec::with_capacity(source.config.groups);
        for i in 0..source.config.groups {
            groups.push(format::read_group(&mut source.file, &source.config, source.group_offset, i)?);
        }
        Ok(Self {
            config: source.config, trained_bytes: source.trained_bytes,
            router: source.router, bias: source.bias, groups,
        })
    }

    pub fn save(&self, path: &Path) -> Result<()> { format::save(self, path) }

    pub fn session(&self) -> Session { Session::new(&self.config) }

    pub fn predict(&self, session: &mut Session, input: u16) -> [f32; VOCAB] {
        route(&self.config, &self.router, session, input);
        evolve(&self.config, &self.router, &self.bias, session, input,
               |i| &self.groups[i]).probabilities
    }

    pub(crate) fn trace(&self, session: &mut Session, input: u16, target: u8) -> Trace {
        route(&self.config, &self.router, session, input);
        let mut trace = evolve(&self.config, &self.router, &self.bias, session, input,
                               |i| &self.groups[i]);
        trace.target = target;
        trace
    }
}

/// Only router, output bias, recurrent state and at most cache_groups group blocks
/// are resident. Cold group weights are sought from the same .synthera artifact.
pub struct LazyModel {
    pub config: Config,
    pub trained_bytes: u64,
    pub file_bytes: u64,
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
        let source = format::open(path)?;
        let count = source.config.groups;
        if cache_groups == 0 || cache_groups > count {
            return Err("cache-groups must be between 1 and total groups".into());
        }
        Ok(Self {
            config: source.config, trained_bytes: source.trained_bytes,
            file_bytes: source.file_bytes, router: source.router, bias: source.bias,
            file: source.file, offset: source.group_offset,
            blocks: vec![None; count], last_use: vec![0; count],
            clock: 0, cache_groups,
        })
    }

    pub fn session(&self) -> Session { Session::new(&self.config) }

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
                    self.blocks[victim] = None;
                }
                self.blocks[i] = Some(format::read_group(
                    &mut self.file, &self.config, self.offset, i)?);
            }
            self.last_use[i] = self.clock;
        }
        Ok(())
    }

    pub fn predict(&mut self, session: &mut Session, input: u16) -> Result<[f32; VOCAB]> {
        route(&self.config, &self.router, session, input);
        self.ensure(&session.selected)?;
        Ok(evolve(&self.config, &self.router, &self.bias, session, input,
                  |i| self.blocks[i].as_ref().expect("routed group loaded")).probabilities)
    }
}

fn route(config: &Config, router: &[f32], session: &mut Session, input: u16) {
    assert!((input as usize) < INPUTS, "input must be a byte or START token");
    if session.ticks % config.chunk as u64 != 0 { return; }
    let mut ranks: Vec<(usize, f32)> = (0..config.groups).map(|g| {
        let offset = g * config.width;
        let energy = session.v[offset..offset + config.width].iter()
            .map(|v| v.abs()).sum::<f32>() / config.width as f32;
        (g, router[input as usize * config.groups + g] + 0.08 * energy)
    }).collect();
    ranks.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    session.selected = ranks.iter().take(config.active).map(|(i, _)| *i).collect();
}

fn evolve<'a, F: Fn(usize) -> &'a Group>(
    config: &Config, router: &[f32], bias: &[f32; VOCAB],
    session: &mut Session, input: u16, group: F,
) -> Trace {
    let width = config.width;
    let old_bus = session.bus.clone();
    let mut cells = Vec::with_capacity(config.active);
    session.bus.fill(0.0);
    let mut logits = *bias;
    let scale = ((config.active * width) as f32).sqrt().recip();
    for &g in &session.selected {
        let b = group(g);
        let begin = g * width;
        let old_v = session.v[begin..begin + width].to_vec();
        let old_c = session.c[begin..begin + width].to_vec();
        let old_p = session.p[begin..begin + width].to_vec();
        let mut new_v = vec![0.0; width];
        let mut new_c = vec![0.0; width];
        let mut activation = vec![0.0; width];
        let mut gate = vec![0.0; width];
        let mut rc = vec![0.0; width];
        let mut rp = vec![0.0; width];
        for j in 0..width {
            let neighbor = old_v[(j + width - 1) % width];
            let drive = b.embed[input as usize * width + j]
                + b.electrical[j] * old_v[j]
                + b.chemical[j] * old_c[j]
                + b.protein[j] * old_p[j]
                + b.lateral[j] * neighbor
                + b.relay[j] * old_bus[j];
            activation[j] = drive.tanh();
            gate[j] = sigmoid(b.gate[j] + 0.12 * old_p[j] + 0.20 * session.surprise);
            rc[j] = sigmoid(b.chemical_decay[j]);
            rp[j] = sigmoid(b.protein_decay[j]);
            new_v[j] = old_v[j] + gate[j] * (activation[j] - old_v[j]);
            new_c[j] = rc[j] * old_c[j] + (1.0 - rc[j]) * new_v[j];
            let new_p = rp[j] * old_p[j] + (1.0 - rp[j]) * new_c[j];
            session.v[begin + j] = new_v[j];
            session.c[begin + j] = new_c[j];
            session.p[begin + j] = new_p;
            session.bus[j] += new_v[j] / config.active as f32;
        }
        let gain = 2.0 * sigmoid(router[input as usize * config.groups + g]);
        for (y, logit) in logits.iter_mut().enumerate() {
            let row = &b.head[y * width..(y + 1) * width];
            *logit += gain * scale * row.iter().zip(&new_v)
                .map(|(w, v)| w * v).sum::<f32>();
        }
        cells.push(CellTrace {
            index: g, old_v, old_c, old_p, new_v, new_c, activation, gate, rc, rp, gain,
        });
    }
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0f32;
    for v in &mut logits { *v = (*v - maximum).exp(); total += *v; }
    for v in &mut logits { *v /= total; }
    session.ticks += 1;
    Trace { input, target: 0, cells, old_bus, probabilities: logits }
}
