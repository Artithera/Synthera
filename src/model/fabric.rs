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
const MESH: u32 = 1024;
const BIND: u32 = 2048;
const REWIRE: u32 = 4096;
const BANKED: u32 = 8192;
const HIERARCHY:u32=16384;
const HIERARCHY_FIXED:u32=32768;
const HIERARCHY_HARD:u32=65536;
const CHUNK:u32=131072;
const CHUNK_FIXED:u32=262144;
const CHUNK_LOCAL:u32=524288;
const CHUNK_ORDERED:u32=1<<20;
const CHUNK_INTEGRATED:u32=1<<21;
const CHUNK_SEMANTIC:u32=1<<22;
const CHUNK_STABLE:u32=1<<23;
const CHUNK_WIDE:u32=1<<24;
const CHUNKS:u32=CHUNK|CHUNK_FIXED|CHUNK_LOCAL|CHUNK_ORDERED|CHUNK_INTEGRATED|CHUNK_SEMANTIC|CHUNK_STABLE|CHUNK_WIDE;
const HIERARCHIES:u32=HIERARCHY|HIERARCHY_FIXED|HIERARCHY_HARD|CHUNKS;
const NAMES: [(&str, u32); 24] = [
    ("scales", SCALES),
    ("context", CONTEXT),
    ("relay", LINK),
    ("refresh", REFRESH),
    ("selective", SELECTIVE),
    ("electric", ELECTRIC),
    ("consolidate", CONSOLIDATE),
    ("recruit", RECRUIT),
    ("trace", TRACE_READOUT),
    ("mesh", MESH),
    ("bind", BIND),
    ("rewire", REWIRE),
    ("banked", BANKED),
    ("hierarchy",HIERARCHY),
    ("hierarchy-fixed",HIERARCHY_FIXED),
    ("hierarchy-hard",HIERARCHY_HARD),
    ("chunk",CHUNK),
    ("chunk-fixed",CHUNK_FIXED),
    ("chunk-local",CHUNK_LOCAL),
    ("chunk-ordered",CHUNK_ORDERED),
    ("chunk-integrated",CHUNK_INTEGRATED),
    ("chunk-semantic",CHUNK_SEMANTIC),
    ("chunk-stable",CHUNK_STABLE),
    ("chunk-wide",CHUNK_WIDE),
];
const HORIZONS: [f32; 3] = [8., 64., 256.];
const CHANNELS: usize = 4;

#[derive(Clone, Default)]
pub(crate) struct Fabric {
    pub development: Option<super::Development>,
    pub live_banks: Option<usize>,
    pub flags: u32,
    pub weights: Vec<f32>,
    route_offset: usize,
    link_offset: usize,
    composition_offset: usize,
    mesh_offset: usize,
    source_offset: usize,
    hierarchy_offset:usize,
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
    pub old_group: Vec<f32>,
    pub updates: u64,
    pub previous_input: u16,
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
        if flags == 0 || flags & !(255 | TRACE_READOUT | MESH | BIND | REWIRE | BANKED | HIERARCHIES) != 0 {
            return Err("invalid SESF pathway flags".into());
        }
        if flags & BANKED != 0 && (flags & !(BANKED | ELECTRIC | HIERARCHIES) != 0 || cfg.active > cfg.groups/cfg.groups.div_ceil(64)) {
            return Err("banked supports standard/electric and hierarchy only, with active groups fitting every bank".into());
        }
        if flags&HIERARCHIES!=0 && ((flags&HIERARCHIES).count_ones()!=1 || flags&!(ELECTRIC|BANKED|HIERARCHIES)!=0) {
            return Err("hierarchy supports electric/banked only; choose learned or fixed gates".into());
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
        if flags & (BIND | REWIRE) != 0 && flags & MESH == 0 {
            return Err("bind and rewire require mesh".into());
        }
        if flags & MESH != 0 && cfg.width < 4 {
            return Err("mesh requires width of at least four".into());
        }
        let mesh_offset = weights.len();
        let units = cfg.groups * cfg.width;
        if flags & MESH != 0 {
            let stride = if flags & BIND != 0 { 5 } else { 4 };
            weights.resize(weights.len() + stride * units, 0.0);
        }
        let source_offset = weights.len();
        if flags & REWIRE != 0 {
            for i in 0..units {
                let j = i % cfg.width;
                weights.extend([((j + 1) % cfg.width) as f32,
                    ((j + cfg.width / 2) % cfg.width) as f32]);
            }
        }
        let hierarchy_offset=weights.len();
        if flags&CHUNKS!=0 {
            weights.extend(super::chunk::initialize(cfg.seed));
            if let Some(mode)=Self::mode(flags){
                if mode.semantic() && flags&BANKED==0 {return Err("semantic routing requires banked pathways".into());}
                super::chunk::extend(&mut weights,cfg.width,cfg.groups.div_ceil(64),mode,cfg.seed);
            }
        }
        else if flags&HIERARCHIES!=0 {weights.extend(super::hierarchy::initialize(cfg.seed));}
        Ok(Self {
            development: None,
            live_banks: None,
            flags,
            weights,
            route_offset,
            link_offset,
            composition_offset,
            mesh_offset,
            source_offset,
            hierarchy_offset,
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
    pub fn banked(&self) -> bool { self.flags & BANKED != 0 }
    pub fn hierarchy(&self)->bool {self.flags&HIERARCHIES!=0}
    pub fn fixed_hierarchy(&self)->bool {self.flags&HIERARCHY_FIXED!=0}
    pub fn hard_hierarchy(&self)->bool {self.flags&HIERARCHY_HARD!=0}
    fn mode(flags:u32)->Option<super::chunk::Mode>{
        use super::chunk::Mode;
        match flags&CHUNKS {CHUNK=>Some(Mode::Learned),CHUNK_FIXED=>Some(Mode::Fixed),CHUNK_LOCAL=>Some(Mode::Local),CHUNK_ORDERED=>Some(Mode::Ordered),CHUNK_INTEGRATED=>Some(Mode::Integrated),CHUNK_SEMANTIC=>Some(Mode::Semantic),CHUNK_STABLE=>Some(Mode::Stable),CHUNK_WIDE=>Some(Mode::Wide),_=>None}
    }
    pub fn chunk_mode(&self)->Option<super::chunk::Mode>{Self::mode(self.flags)}
    pub fn hierarchy_weights(&self)->&[f32]{&self.weights[self.hierarchy_offset..]}
    pub fn hierarchy_gradient<'a>(&self,grad:&'a mut[f32])->&'a mut[f32]{&mut grad[self.hierarchy_offset..]}
    pub fn hierarchy_extension_of(&self,old:&Self)->bool {
        self.hierarchy() && !self.chunk_mode().is_some_and(super::chunk::Mode::semantic) && !old.hierarchy() && self.flags&!HIERARCHIES==old.flags && old.weights.is_empty()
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
    pub fn mesh(&self) -> bool {
        self.flags & MESH != 0
    }
    fn binding(&self) -> bool {
        self.flags & BIND != 0
    }
    fn rewires(&self) -> bool {
        self.flags & REWIRE != 0
    }
    fn mesh_stride(&self) -> usize {
        if self.binding() { 5 } else { 4 }
    }
    fn mesh_sources(&self, width: usize, group: usize, j: usize) -> [usize; 2] {
        if self.rewires() {
            let at = self.source_offset + 2 * (group * width + j);
            [self.weights[at] as usize, self.weights[at + 1] as usize]
        } else {
            [(j + 1) % width, (j + width / 2) % width]
        }
    }
    pub(crate) fn validate_sources(&self, cfg: &Config) -> Result<()> {
        if self.rewires() {
            for (i, pair) in self.weights[self.source_offset..].chunks_exact(2).enumerate() {
                let j = i % cfg.width;
                let neighbor = (j + cfg.width - 1) % cfg.width;
                if pair.iter().any(|&x| !x.is_finite() || x < 0.0
                    || x >= cfg.width as f32 || x.fract() != 0.0
                    || x as usize == j || x as usize == neighbor) || pair[0] == pair[1] {
                    return Err("invalid mesh source index".into());
                }
            }
        }
        Ok(())
    }
    pub(super) fn mesh_drive(&self, group: usize, j: usize, old: &[f32], bus: &[f32]) -> f32 {
        let width = old.len();
        let [a, b] = self.mesh_sources(width, group, j);
        let at = self.mesh_offset + (group * width + j) * self.mesh_stride();
        let w = &self.weights[at..at + self.mesh_stride()];
        let x = old[a];
        let y = old[b];
        let u = bus[(j + 1) % width];
        let v = bus[(j + width / 2) % width];
        let mut drive = w[0] * x + w[1] * y + w[2] * u + w[3] * v;
        if self.binding() { drive += w[4] * 16.0 * x * y; }
        drive
    }
    // Rewire only weak local edges at bounded optimizer boundaries. Indices
    // are checkpointed in the fabric vector, never differentiated.
    pub(crate) fn rewire(&mut self, cfg: &Config, bytes: u64, velocity: &mut [f32]) {
        if !self.rewires() || bytes == 0 || bytes % 4096 != 0 { return; }
        let stride = self.mesh_stride();
        let round = bytes / 4096;
        for g in 0..cfg.groups {
            let j = ((round as usize).wrapping_add(g.wrapping_mul(7))) % cfg.width;
            let at = self.mesh_offset + (g * cfg.width + j) * stride;
            let k = usize::from(self.weights[at + 1].abs() < self.weights[at].abs());
            let current = self.mesh_sources(cfg.width, g, j);
            if self.weights[at + k].abs() > 0.02 { continue; }
            let neighbor = (j + cfg.width - 1) % cfg.width;
            let start = ((round as usize).wrapping_mul(13).wrapping_add(g.wrapping_mul(17)).wrapping_add(j)) % cfg.width;
            if let Some(source) = (0..cfg.width).map(|d| (start + d) % cfg.width)
                .find(|&s| s != j && s != neighbor && !current.contains(&s)) {
                self.weights[self.source_offset + 2 * (g * cfg.width + j) + k] = source as f32;
                self.weights[at + k] = 0.0;
                if !velocity.is_empty() { velocity[at + k] = 0.0; }
            }
        }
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
        if self.live_banks==Some(0) {
            s.selected.clear();
            s.fabric.previous_input=input;
            return;
        }
        if self.recruits() && !s.fabric.candidates.is_empty() {
            s.selected.clone_from(&s.fabric.candidates);
        }
        self.dispatch(cfg, router, s, input, every);
        s.fabric.previous_input = input;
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
        if s.ticks % every as u64 != 0 && !s.selected.is_empty() {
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
        if let Some(mode)=self.chunk_mode().filter(|m|m.semantic()) {
            super::route_semantic(cfg,router,s,input,self.hierarchy_weights(),mode,self.live_banks);
        }else if self.banked() { super::route_banked(cfg,router,s,input,self.live_banks); }
        else { route(cfg, router, s, input, every); }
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
    pub fn mesh_drive(&mut self, f: &Fabric, group: usize, j: usize, delta: f32,
                      old: &[f32], bus: &[f32], prior: &mut [f32], previous: &mut [f32]) {
        let width = old.len();
        let [a, b] = f.mesh_sources(width, group, j);
        let u = (j + 1) % width;
        let v = (j + width / 2) % width;
        let at = f.mesh_offset + (group * width + j) * f.mesh_stride();
        let w = &f.weights[at..at + f.mesh_stride()];
        let d = &mut self.grad[at..at + f.mesh_stride()];
        d[0] += delta * old[a];
        d[1] += delta * old[b];
        d[2] += delta * bus[u];
        d[3] += delta * bus[v];
        prior[a] += delta * w[0];
        prior[b] += delta * w[1];
        previous[u] += delta * w[2];
        previous[v] += delta * w[3];
        if f.binding() {
            d[4] += delta * 16.0 * old[a] * old[b];
            prior[a] += delta * w[4] * 16.0 * old[b];
            prior[b] += delta * w[4] * 16.0 * old[a];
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
    fn rewiring_changes_only_weak_edges_and_resets_their_momentum() {
        let cfg = Config { groups: 2, active: 1, width: 8, chunk: 1, seed: 73 };
        let mut f = Fabric::parse(&cfg, "electric,mesh,rewire").unwrap();
        let old = f.weights.clone();
        let mut momentum = vec![0.1; f.weights.len()];
        f.rewire(&cfg, 4095, &mut momentum);
        assert_eq!(f.weights, old);
        f.rewire(&cfg, 4096, &mut momentum);
        assert_ne!(f.weights, old);
        f.validate_sources(&cfg).unwrap();
        let changed = f.weights[f.source_offset..].iter().zip(&old[f.source_offset..])
            .filter(|(a, b)| a != b).count();
        assert_eq!(changed, cfg.groups);
        assert_eq!(momentum.iter().filter(|&&x| x == 0.0).count(), cfg.groups);
        let mut invalid = f.clone();
        invalid.weights[f.source_offset] = cfg.width as f32;
        assert!(invalid.validate_sources(&cfg).is_err());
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
