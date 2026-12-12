//! Optional SESF pathways. Only enabled pathways occupy checkpoint space.
use super::{route, sigmoid, Config, Session, Trace, INPUTS};
use crate::Result;

const SCALES: u32 = 1;
const CONTEXT: u32 = 2;
const LINK: u32 = 4;
const REFRESH: u32 = 8;
const SELECTIVE: u32 = 16;
const ELECTRIC: u32 = 32;
const CONSOLIDATE: u32 = 64;
const RECRUIT: u32 = 128;
pub(crate) const RETRIEVAL: u32 = 256;
const TRACE_READOUT: u32 = 512;
const NAMES: [(&str, u32); 9] = [
    ("scales", SCALES),
    ("context", CONTEXT),
    ("relay", LINK),
    ("refresh", REFRESH),
    ("selective", SELECTIVE),
    ("electric", ELECTRIC),
    ("consolidate", CONSOLIDATE),
    ("recruit", RECRUIT),
    ("trace", TRACE_READOUT),
];
const HORIZONS: [f32; 3] = [8., 64., 256.];
const CHANNELS: usize = 4;

#[derive(Clone, Default)]
pub(crate) struct Fabric {
    pub flags: u32,
    pub weights: Vec<f32>,
    route_offset: usize,
    link_offset: usize,
    composition_offset: usize,
}

#[derive(Clone, Default, Debug)]
pub(super) struct State {
    pub slow: Vec<f32>,
    pub offsets: Vec<f32>,
    pub drive: Vec<f32>,
    pub compressed: [f32; CHANNELS],
    // Exponential average of the fraction of new groups for a given input.
    changes: Vec<f32>,
    previous: Vec<usize>,
    skipped: usize,
    pub decisions: u64,
    pub lookups: u64,
    pub last_loss: f32,
    pub novelty: f32,
    pub readout: Vec<f32>,
    pub updates: u64,
    candidates: Vec<usize>,
}

pub(crate) fn compress(bus: &[f32]) -> [f32; CHANNELS] {
    let mut value = [0.; CHANNELS];
    for (i, x) in bus.iter().enumerate() {
        value[i % CHANNELS] += x;
    }
    let scale = 1.0 / bus.len().div_ceil(CHANNELS) as f32;
    value.map(|x| x * scale)
}

impl Fabric {
    pub fn parse(cfg: &Config, spec: &str) -> Result<Self> {
        if spec == "none" {
            return Ok(Self::default());
        }
        let mut flags = 0;
        for name in spec.split(',') {
            let &(_, bit) = NAMES
                .iter()
                .find(|(n, _)| *n == name)
                .ok_or("unknown SESF pathway")?;
            if flags & bit != 0 {
                return Err("duplicate SESF pathway".into());
            }
            flags |= bit;
        }
        Self::new(cfg, flags)
    }

    pub fn new(cfg: &Config, flags: u32) -> Result<Self> {
        if flags == 0 || flags & !(255 | TRACE_READOUT) != 0 {
            return Err("invalid SESF pathway flags".into());
        }
        let mut weights = Vec::new();
        if flags & SCALES != 0 {
            for horizon in HORIZONS {
                // Per lane: retention logit, content coefficient, residual read.
                for _ in 0..cfg.width {
                    weights.extend([-(horizon - 1.).ln(), 0., 0.]);
                }
            }
        }
        let route_offset = weights.len();
        if flags & CONTEXT != 0 {
            weights.resize(weights.len() + cfg.groups, 0.);
        }
        let link_offset = weights.len();
        if flags & LINK != 0 {
            weights.resize(weights.len() + CHANNELS * cfg.groups, 0.);
        }
        if (flags & (ELECTRIC | CONSOLIDATE | TRACE_READOUT)).count_ones() > 1 {
            return Err("choose electric, consolidate or trace".into());
        }
        let composition_offset = weights.len();
        if flags & CONSOLIDATE != 0 {
            for _ in 0..cfg.width {
                weights.extend_from_slice(&super::consolidation::INITIAL);
            }
        }
        if flags & TRACE_READOUT != 0 {
            // Direct linear access to the existing traces; initially identical to electric.
            weights.resize(weights.len() + 2 * cfg.width, 0.);
        }
        Ok(Self {
            flags,
            weights,
            route_offset,
            link_offset,
            composition_offset,
        })
    }
    pub fn spec(&self) -> String {
        if self.flags == 0 {
            return "none".into();
        }
        NAMES
            .iter()
            .filter(|(_, bit)| self.flags & bit != 0)
            .map(|(name, _)| *name)
            .collect::<Vec<_>>()
            .join(",")
    }
    pub fn selective(&self) -> bool {
        self.flags & SELECTIVE != 0
    }
    pub fn scales(&self) -> bool {
        self.flags & SCALES != 0
    }
    fn contextual(&self) -> bool {
        self.flags & CONTEXT != 0
    }
    pub fn linked(&self) -> bool {
        self.flags & LINK != 0
    }
    pub fn enhanced(&self) -> bool {
        self.flags & (ELECTRIC | CONSOLIDATE | TRACE_READOUT) != 0
    }
    pub fn consolidates(&self) -> bool {
        self.flags & CONSOLIDATE != 0
    }
    pub fn recruits(&self) -> bool {
        self.flags & RECRUIT != 0
    }
    pub fn trace_readout(&self) -> bool {
        self.flags & TRACE_READOUT != 0
    }
    pub fn trace_weights(&self, j: usize) -> &[f32] {
        &self.weights[self.composition_offset + 2 * j..][..2]
    }
    pub fn trace_gradient<'a>(&self, j: usize, d: &'a mut [f32]) -> &'a mut [f32] {
        &mut d[self.composition_offset + 2 * j..][..2]
    }
    pub fn composition(&self, j: usize) -> &[f32] {
        &self.weights[self.composition_offset + 10 * j..][..10]
    }
    pub fn composition_gradient<'a>(&self, j: usize, d: &'a mut [f32]) -> &'a mut [f32] {
        &mut d[self.composition_offset + 10 * j..][..10]
    }

    pub(super) fn prepare(
        &self,
        cfg: &Config,
        router: &[f32],
        s: &mut Session,
        input: u16,
        every: usize,
    ) {
        if self.recruits() && !s.fabric.candidates.is_empty() {
            s.selected.clone_from(&s.fabric.candidates);
        }
        self.dispatch(cfg, router, s, input, every);
        if self.recruits() {
            s.fabric.candidates.clone_from(&s.selected);
            // Only the previous prediction and the byte just observed enter the decision.
            // Untrained, nearly uniform predictions receive the full active budget.
            let threshold = (0.95 * s.surprise).clamp(0.2, 0.95);
            let known =
                input != super::START && s.fabric.last_loss > 0. && s.fabric.last_loss < threshold;
            if known {
                s.selected.truncate(1);
            }
            s.fabric.novelty = if known {
                -0.5
            } else {
                (s.fabric.last_loss - threshold).clamp(0., 1.)
            };
        }
        s.fabric.updates += s.selected.len() as u64;
    }

    fn dispatch(&self, cfg: &Config, router: &[f32], s: &mut Session, input: u16, every: usize) {
        if self.flags == 0 {
            if s.ticks % every as u64 == 0 {
                s.fabric.decisions += 1;
            }
            route(cfg, router, s, input, every);
            return;
        }
        let st = &mut s.fabric;
        if self.scales() {
            st.slow.resize(3 * cfg.width, 0.);
            st.drive.resize(cfg.width, 0.);
            st.drive.fill(0.);
            for (i, &m) in st.slow.iter().enumerate() {
                st.drive[i % cfg.width] += self.weights[3 * i + 2] * m;
            }
        }
        if self.linked() || self.contextual() {
            st.compressed = compress(&s.bus);
        }
        if self.contextual() {
            st.offsets.resize(cfg.groups, 0.);
            for (g, offset) in st.offsets.iter_mut().enumerate() {
                *offset = self.weights[self.route_offset + g] * st.compressed[g % CHANNELS];
            }
        }
        if s.ticks % every as u64 != 0 {
            return;
        }
        let learn = self.flags & REFRESH != 0;
        if learn {
            st.changes.resize(INPUTS, 1.);
            // Force periodic observations even on a long run of stable inputs.
            if !s.selected.is_empty() && st.skipped < 3 && st.changes[input as usize] < 0.65 {
                st.skipped += 1;
                s.energy_width = 0;
                return;
            }
            st.previous.clone_from(&s.selected);
            st.skipped = 0;
        }
        st.decisions += 1;
        route(cfg, router, s, input, every);
        if learn {
            let changed = s
                .selected
                .iter()
                .filter(|g| !s.fabric.previous.contains(g))
                .count() as f32
                / cfg.active as f32;
            let p = &mut s.fabric.changes[input as usize];
            *p += 0.25 * (changed - *p);
        }
    }

    pub(super) fn extra(&self, st: &State, g: usize, j: usize) -> f32 {
        let mut x = if self.scales() { st.drive[j] } else { 0. };
        if self.linked() {
            let c = j % CHANNELS;
            x += self.weights[self.link_offset + g * CHANNELS + c].tanh() * st.compressed[c];
        }
        x
    }

    pub(super) fn advance(&self, st: &mut State, bus: &[f32]) {
        if !self.scales() {
            return;
        }
        for (i, m) in st.slow.iter_mut().enumerate() {
            let x = bus[i % bus.len()];
            let w = &self.weights[3 * i..];
            let write = sigmoid(w[0] + w[1] * x);
            *m += write * (x - *m);
        }
    }
}

// Reverse the shared state once per byte, before visiting the contributing groups.
pub(crate) struct Backward {
    pub grad: Vec<f32>,
    slow: Vec<f32>,
    compressed: [f32; CHANNELS],
}
impl Backward {
    pub fn new(f: &Fabric) -> Self {
        Self {
            grad: vec![0.; f.weights.len()],
            slow: vec![0.; f.route_offset / 3],
            compressed: [0.; CHANNELS],
        }
    }
    pub fn begin(&mut self, f: &Fabric, step: &Trace, dbus: &mut [f32], detach: bool) {
        if detach {
            self.slow.fill(0.);
        }
        self.compressed = [0.; CHANNELS];
        for (i, d) in self.slow.iter_mut().enumerate() {
            let j = i % dbus.len();
            let x = step.slow[f.route_offset / 3 + j];
            let w = &f.weights[3 * i..];
            let write = sigmoid(w[0] + w[1] * x);
            let gate = *d * (x - step.slow[i]) * write * (1. - write);
            self.grad[3 * i] += gate;
            self.grad[3 * i + 1] += gate * x;
            dbus[j] += *d * write + gate * w[1];
            *d *= 1. - write;
        }
    }
    pub fn gain(&mut self, f: &Fabric, g: usize, delta: f32, features: &[f32; CHANNELS]) {
        if f.contextual() {
            let i = f.route_offset + g;
            self.grad[i] += delta * features[g % CHANNELS];
            self.compressed[g % CHANNELS] += delta * f.weights[i];
        }
    }
    pub fn drive(
        &mut self,
        f: &Fabric,
        step: &Trace,
        g: usize,
        j: usize,
        delta: f32,
        features: &[f32; CHANNELS],
    ) {
        if f.scales() {
            for k in 0..3 {
                let i = k * step.old_bus.len() + j;
                self.grad[3 * i + 2] += delta * step.slow[i];
                self.slow[i] += delta * f.weights[3 * i + 2];
            }
        }
        if f.linked() {
            let c = j % CHANNELS;
            let i = f.link_offset + g * CHANNELS + c;
            let gate = f.weights[i].tanh();
            self.grad[i] += delta * features[c] * (1. - gate * gate);
            self.compressed[c] += delta * gate;
        }
    }
    pub fn finish(&self, previous: &mut [f32]) {
        let scale = 1. / previous.len().div_ceil(CHANNELS) as f32;
        for (i, p) in previous.iter_mut().enumerate() {
            *p += self.compressed[i % CHANNELS] * scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Model, START};

    #[test]
    fn neutral_initialization_and_conditional_compute() {
        let cfg = Config {
            groups: 3,
            active: 2,
            width: 5,
            chunk: 1,
            seed: 73,
        };
        let base = Model::new(cfg).unwrap();
        let mut expanded = base.clone();
        expanded.enable_pathways("scales,context,relay").unwrap();
        let (mut a, mut b) = (base.session(), expanded.session());
        for input in std::iter::once(START).chain((0..64).map(|x| x % 13)) {
            assert_eq!(base.predict(&mut a, input), expanded.predict(&mut b, input));
            assert_eq!(a.active_groups(), b.active_groups());
        }
        let mut sparse = base.clone();
        sparse.enable_pathways("refresh,selective").unwrap();
        let mut state = sparse.session();
        for _ in 0..200 {
            sparse.predict(&mut state, 65);
        }
        assert!((50..100).contains(&state.routing_count()));
        assert!((1..=50).contains(&state.retrieval_count()));
        assert!(sparse.enable_pathways("relay").is_err());
        assert!(Fabric::parse(&base.config, "relay,relay").is_err());
        assert!(Fabric::parse(&base.config, "unknown").is_err());
    }

    #[test]
    fn surprise_recruits_groups_without_a_history_store() {
        let mut model = Model::new(Config {
            chunk: 8,
            ..Default::default()
        })
        .unwrap();
        model.enable_pathways("consolidate,recruit").unwrap();
        assert!(!model.has_memory());
        let mut s = model.session();
        model.predict(&mut s, START);
        let mut p = [0.; 256];
        p[7] = 0.99;
        p[14] = 0.01;
        s.observe(&p, 7);
        model.predict(&mut s, 7);
        assert_eq!(s.active_groups().len(), 1);
        s.observe(&p, 14);
        model.predict(&mut s, 14);
        assert_eq!(s.active_groups().len(), 2);
        assert_eq!(s.retrieval_count(), 0);
        assert!(s.memory.is_none());
    }

    #[test]
    fn shared_state_adjoint_matches_numerical_derivative() {
        let cfg = Config {
            groups: 1,
            active: 1,
            width: 2,
            chunk: 1,
            seed: 73,
        };
        let mut model = Model::new(cfg).unwrap();
        model.enable_pathways("scales,context,relay").unwrap();
        for w in &mut model.fabric.weights {
            if *w == 0. {
                *w = 0.31;
            }
        }
        let mut state = model.session();
        state.fabric.slow = vec![0.3, -0.6, 0.5, -0.2, -0.4, 0.8];
        state.bus = vec![0.4, -0.7];
        let loss = |model: &Model| {
            let mut s = state.clone();
            let t = model.trace(&mut s, START, 0);
            f64::from(t.cells[0].gain)
                + s.bus
                    .iter()
                    .chain(&s.fabric.slow)
                    .map(|&x| f64::from(x))
                    .sum::<f64>()
        };
        let mut s = state.clone();
        let t = model.trace(&mut s, START, 0);
        let f = &model.fabric;
        let mut adj = Backward::new(f);
        adj.slow.fill(1.);
        let mut dbus = [1.; 2];
        adj.begin(f, &t, &mut dbus, false);
        let cell = &t.cells[0];
        adj.gain(
            f,
            0,
            cell.gain * (1. - cell.gain * 0.5),
            &s.fabric.compressed,
        );
        for (j, d) in dbus.into_iter().enumerate() {
            adj.drive(
                f,
                &t,
                0,
                j,
                d * cell.gate[j] * (1. - cell.activation[j].powi(2)),
                &s.fabric.compressed,
            );
        }
        for (i, g) in adj.grad.iter().enumerate() {
            let mut alt = model.clone();
            alt.fabric.weights[i] += 0.005;
            let plus = loss(&alt);
            alt.fabric.weights[i] -= 0.01;
            let estimate = (plus - loss(&alt)) / 0.01;
            assert!(
                (estimate - f64::from(*g)).abs() < 0.0001,
                "weight {i}: {g} vs {estimate}"
            );
        }
    }
}
