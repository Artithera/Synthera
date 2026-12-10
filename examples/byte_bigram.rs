//! Byte count baselines and recurrent blends. Fit only on explicit training files.

use std::{
    collections::{HashMap, VecDeque},
    env,
    fs::File,
    io::{self, Read},
    mem::size_of,
    path::{Path, PathBuf},
};
use synthera::{train::corpus_files, LazyModel, Model, Result};

const BYTES: usize = 256;
const START: usize = BYTES;
const PRIOR: f64 = 16.0;

// A sparse entry takes up to 16 bytes on 64-bit targets, so a dense
// 256-count row is no more expensive once 128 entries are insufficient.
const SPARSE_LIMIT: usize = 128;

enum CountRow {
    Sparse(Vec<(u8, u64)>),
    Dense(Box<[u64; BYTES]>),
}

impl CountRow {
    fn increment(&mut self, byte: u8) {
        match self {
            Self::Dense(counts) => counts[usize::from(byte)] += 1,
            Self::Sparse(entries) => match entries.binary_search_by_key(&byte, |item| item.0) {
                Ok(i) => entries[i].1 += 1,
                Err(i) if entries.len() < SPARSE_LIMIT => entries.insert(i, (byte, 1)),
                Err(_) => {
                    let mut dense = Box::new([0; BYTES]);
                    for &(key, count) in entries.iter() {
                        dense[usize::from(key)] = count;
                    }
                    dense[usize::from(byte)] = 1;
                    *self = Self::Dense(dense);
                }
            },
        }
    }

    fn count(&self, byte: u8) -> u64 {
        match self {
            Self::Dense(counts) => counts[usize::from(byte)],
            Self::Sparse(entries) => entries
                .binary_search_by_key(&byte, |item| item.0)
                .map_or(0, |i| entries[i].1),
        }
    }

    fn heap_bytes(&self) -> usize {
        match self {
            Self::Dense(_) => size_of::<[u64; BYTES]>(),
            Self::Sparse(entries) => entries.capacity() * size_of::<(u8, u64)>(),
        }
    }
}

struct Bigram {
    counts: Vec<CountRow>,
    rows: [u64; BYTES + 1],
    bytes: [u64; BYTES],
    total: u64,
}

impl Bigram {
    fn new() -> Self {
        Self {
            counts: (0..=BYTES).map(|_| CountRow::Sparse(Vec::new())).collect(),
            rows: [0; BYTES + 1],
            bytes: [0; BYTES],
            total: 0,
        }
    }

    fn fit(&mut self, stream: impl Read) -> Result<()> {
        visit(stream, |previous, byte| {
            self.counts[previous].increment(byte as u8);
            self.rows[previous] += 1;
            self.bytes[byte] += 1;
            self.total += 1;
            Ok(())
        })
    }

    fn unigram(&self, byte: usize) -> f64 {
        (self.bytes[byte] as f64 + 1.0) / (self.total as f64 + BYTES as f64)
    }

    fn probability(&self, previous: usize, byte: usize) -> f64 {
        let unigram = self.unigram(byte);
        (self.counts[previous].count(byte as u8) as f64 + PRIOR * unigram)
            / (self.rows[previous] as f64 + PRIOR)
    }

    // Retained row storage, including capacity, not process RSS or allocator overhead.
    fn table_heap_bytes(&self) -> usize {
        self.counts.capacity() * size_of::<CountRow>()
            + self.counts.iter().map(CountRow::heap_bytes).sum::<usize>()
    }

    #[cfg(test)]
    fn evaluate(&self, stream: impl Read) -> Result<(u64, f64, f64)> {
        self.evaluate_streams([Ok(stream)])
    }

    fn evaluate_streams(
        &self,
        streams: impl IntoIterator<Item = io::Result<impl Read>>,
    ) -> Result<(u64, f64, f64)> {
        let mut best = [0; BYTES + 1];
        for (previous, winner) in best.iter_mut().enumerate() {
            for byte in 1..BYTES {
                if self.probability(previous, byte) > self.probability(previous, *winner) {
                    *winner = byte;
                }
            }
        }
        let (mut bytes, mut bits, mut hits) = (0, 0.0, 0);
        for stream in streams {
            visit(stream?, |previous, byte| {
                bytes += 1;
                bits -= self.probability(previous, byte).log2();
                hits += u64::from(best[previous] == byte);
                Ok(())
            })?;
        }
        if bytes == 0 {
            return Err("held-out input is empty".into());
        }
        Ok((bytes, bits / bytes as f64, hits as f64 / bytes as f64))
    }
}

fn visit(mut stream: impl Read, mut step: impl FnMut(usize, usize) -> Result<()>) -> Result<()> {
    let mut previous = START;
    let mut buffer = [0u8; 8192];
    loop {
        let n = match stream.read(&mut buffer) {
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if n == 0 {
            break;
        }
        for &byte in &buffer[..n] {
            let byte = usize::from(byte);
            step(previous, byte)?;
            previous = byte;
        }
    }
    Ok(())
}

fn fit_files(
    inputs: impl Iterator<Item = PathBuf>,
    excluded: &[&std::path::Path],
) -> Result<Bigram> {
    let mut model = Bigram::new();
    for input in inputs {
        let input = input.canonicalize()?;
        if excluded.iter().any(|path| *path == input) {
            return Err("calibration or held-out path must not be in the training inputs".into());
        }
        model.fit(File::open(input)?)?;
    }
    if model.total == 0 {
        return Err("training inputs are empty or missing".into());
    }
    Ok(model)
}

const CACHE_WINDOW: usize = 4096;
const CACHE_PRIOR: f64 = 16.0;
type Transition = (u16, u8);

struct RecentCounts {
    window: usize,
    history: VecDeque<Transition>,
    counts: HashMap<Transition, u16>,
    row_totals: [u16; BYTES + 1],
}

impl RecentCounts {
    fn new(window: usize) -> Self {
        assert!((1..=u16::MAX as usize).contains(&window));
        Self {
            window,
            history: VecDeque::new(),
            counts: HashMap::new(),
            row_totals: [0; BYTES + 1],
        }
    }

    fn probability(&self, previous: usize, byte: usize, frozen: f64) -> f64 {
        let count = self
            .counts
            .get(&(previous as u16, byte as u8))
            .copied()
            .unwrap_or(0);
        (f64::from(count) + CACHE_PRIOR * frozen)
            / (f64::from(self.row_totals[previous]) + CACHE_PRIOR)
    }

    fn observe(&mut self, previous: usize, byte: usize) {
        if self.history.len() == self.window {
            let expired = self.history.pop_front().expect("full cache has history");
            let count = self.counts.get_mut(&expired).expect("history has a count");
            *count -= 1;
            if *count == 0 {
                self.counts.remove(&expired);
            }
            self.row_totals[usize::from(expired.0)] -= 1;
        }
        let transition = (previous as u16, byte as u8);
        self.history.push_back(transition);
        *self.counts.entry(transition).or_default() += 1;
        self.row_totals[previous] += 1;
    }
}

fn score_recent(frozen: &Bigram, stream: impl Read, window: usize) -> Result<(u64, f64, f64)> {
    let mut cache = RecentCounts::new(window);
    let (mut bytes, mut frozen_bits, mut recent_bits) = (0, 0.0, 0.0);
    visit(stream, |previous, byte| {
        let prior = frozen.probability(previous, byte);
        frozen_bits -= prior.log2();
        recent_bits -= cache.probability(previous, byte, prior).log2();
        cache.observe(previous, byte);
        bytes += 1;
        Ok(())
    })?;
    if bytes == 0 {
        return Err("held-out input is empty".into());
    }
    Ok((
        bytes,
        frozen_bits / bytes as f64,
        recent_bits / bytes as f64,
    ))
}

fn run_recent(mut args: impl Iterator<Item = PathBuf>) -> Result<()> {
    let usage = "usage: byte_bigram --recent <test-file> <training-file> [...]";
    let test = args.next().ok_or(usage)?.canonicalize()?;
    let frozen = fit_files(args, &[&test])?;
    let (bytes, frozen_bpb, recent_bpb) = score_recent(&frozen, File::open(test)?, CACHE_WINDOW)?;
    println!(
        "prequential: bytes={bytes} window={CACHE_WINDOW} frozen_bpb={frozen_bpb:.6} recent_bpb={recent_bpb:.6}"
    );
    Ok(())
}

// Sparse, bounded two-byte context model. The low eight bits of a key
// hold the target; the other sixteen hold the two preceding bytes.
struct RecentPairs {
    window: usize,
    older: usize,
    history: VecDeque<u32>,
    counts: HashMap<u32, u16>,
    row_totals: HashMap<u16, u16>,
}

impl RecentPairs {
    fn new(window: usize) -> Self {
        assert!((1..=u16::MAX as usize).contains(&window));
        Self {
            window,
            older: START,
            history: VecDeque::new(),
            counts: HashMap::new(),
            row_totals: HashMap::new(),
        }
    }

    fn context(&self, previous: usize) -> Option<u16> {
        (self.older != START).then_some(((self.older as u16) << 8) | previous as u16)
    }

    fn predict(&self, previous: usize, byte: usize, backoff: f64) -> f64 {
        self.context(previous)
            .map_or(backoff, |key| self.probability(key, byte as u8, backoff))
    }

    fn observe_byte(&mut self, previous: usize, byte: usize) {
        if let Some(key) = self.context(previous) {
            self.observe(key, byte as u8);
        }
        self.older = previous;
    }

    fn probability(&self, context: u16, byte: u8, backoff: f64) -> f64 {
        let Some(&total) = self.row_totals.get(&context) else {
            return backoff;
        };
        let key = (u32::from(context) << 8) | u32::from(byte);
        let count = self.counts.get(&key).copied().unwrap_or(0);
        (f64::from(count) + CACHE_PRIOR * backoff) / (f64::from(total) + CACHE_PRIOR)
    }

    fn observe(&mut self, context: u16, byte: u8) {
        if self.history.len() == self.window {
            let key = self.history.pop_front().expect("full cache has history");
            decrement(&mut self.counts, key);
            decrement(&mut self.row_totals, (key >> 8) as u16);
        }
        let key = (u32::from(context) << 8) | u32::from(byte);
        self.history.push_back(key);
        *self.counts.entry(key).or_default() += 1;
        *self.row_totals.entry(context).or_default() += 1;
    }
}

fn decrement<K: std::hash::Hash + Eq>(counts: &mut HashMap<K, u16>, key: K) {
    let mut entry = match counts.entry(key) {
        std::collections::hash_map::Entry::Occupied(entry) => entry,
        std::collections::hash_map::Entry::Vacant(_) => unreachable!("history has a count"),
    };
    *entry.get_mut() -= 1;
    if *entry.get() == 0 {
        entry.remove();
    }
}

fn score_recent_pairs(
    frozen: &Bigram,
    stream: impl Read,
    window: usize,
) -> Result<(u64, f64, f64)> {
    let mut first = RecentCounts::new(window);
    let mut second = RecentPairs::new(window);
    let (mut bytes, mut first_bits, mut second_bits) = (0, 0.0, 0.0);
    visit(stream, |previous, byte| {
        let backoff = first.probability(previous, byte, frozen.probability(previous, byte));
        first_bits -= backoff.log2();
        second_bits -= second.predict(previous, byte, backoff).log2();
        second.observe_byte(previous, byte);
        first.observe(previous, byte);
        bytes += 1;
        Ok(())
    })?;
    if bytes == 0 {
        return Err("held-out input is empty".into());
    }
    Ok((bytes, first_bits / bytes as f64, second_bits / bytes as f64))
}

fn run_recent_pairs(mut args: impl Iterator<Item = PathBuf>) -> Result<()> {
    let usage = "usage: byte_bigram --recent-order2 <test-file> <training-file> [...]";
    let test = args.next().ok_or(usage)?.canonicalize()?;
    let frozen = fit_files(args, &[&test])?;
    let (bytes, recent_bpb, order2_bpb) =
        score_recent_pairs(&frozen, File::open(test)?, CACHE_WINDOW)?;
    println!(
        "prequential: bytes={bytes} window={CACHE_WINDOW} recent_bpb={recent_bpb:.6} order2_bpb={order2_bpb:.6}"
    );
    Ok(())
}

const BLEND_GRID: [f64; 11] = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

const RECENT_BLEND_GRID: [f64; 21] = [
    0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75,
    0.80, 0.85, 0.90, 0.95, 1.0,
];

// Retain the order-1 grid and resolve smaller additions near zero.
const PAIR_BLEND_GRID: [f64; 26] = [
    0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0,
];

#[derive(Clone, Copy)]
enum CountMode {
    Frozen,
    Recent,
    RecentPairs { reset_neural: bool },
}

fn mix_probability(first_order: f64, recurrent: f64, recurrent_weight: f64) -> f64 {
    (1.0 - recurrent_weight) * first_order + recurrent_weight * recurrent
}

// Reset predictions depend only on the explicit input and one frozen
// model. Keep exact f32 rows, lazily, and reuse them across the two scans.
struct ResetRows {
    rows: [Option<Box<[f32; BYTES]>>; BYTES + 1],
}

impl ResetRows {
    fn new() -> Self {
        Self {
            rows: [const { None }; BYTES + 1],
        }
    }

    fn row(&mut self, model: &mut LazyModel, previous: usize) -> Result<&[f32; BYTES]> {
        let entry = &mut self.rows[previous];
        if entry.is_none() {
            let mut fresh = model.session();
            *entry = Some(Box::new(model.predict(&mut fresh, previous as u16)?));
        }
        Ok(entry.as_deref().expect("successful prediction fills row"))
    }
}

struct NeuralScorer<'a> {
    model: &'a mut LazyModel,
    reset_rows: ResetRows,
}

impl<'a> NeuralScorer<'a> {
    fn new(model: &'a mut LazyModel) -> Self {
        Self {
            model,
            reset_rows: ResetRows::new(),
        }
    }
}

fn score_mixture<const N: usize>(
    first_order: &Bigram,
    recurrent: &mut NeuralScorer<'_>,
    stream: impl Read,
    weights: [f64; N],
    mode: CountMode,
) -> Result<(u64, [f64; N])> {
    let mut cache = (!matches!(mode, CountMode::Frozen)).then(|| RecentCounts::new(CACHE_WINDOW));
    let mut pairs =
        matches!(mode, CountMode::RecentPairs { .. }).then(|| RecentPairs::new(CACHE_WINDOW));
    let reset_neural = matches!(mode, CountMode::RecentPairs { reset_neural: true });
    let mut loss = [0.0; N];
    let mut bytes = 0u64;
    let mut score = |previous, target, p: f64| -> Result<()> {
        if !p.is_finite() || p < 0.0 {
            return Err("model returned an invalid probability".into());
        }
        let frozen = first_order.probability(previous, target);
        let q = cache.as_ref().map_or(frozen, |counts| {
            counts.probability(previous, target, frozen)
        });
        let q = pairs
            .as_ref()
            .map_or(q, |counts| counts.predict(previous, target, q));
        for (sum, weight) in loss.iter_mut().zip(weights) {
            *sum -= mix_probability(q, p, weight).max(1e-30).log2();
        }
        if let Some(counts) = &mut pairs {
            counts.observe_byte(previous, target);
        }
        if let Some(counts) = &mut cache {
            counts.observe(previous, target);
        }
        bytes += 1;
        Ok(())
    };
    if reset_neural {
        visit(stream, |previous, target| {
            let row = recurrent.reset_rows.row(recurrent.model, previous)?;
            score(previous, target, f64::from(row[target]))
        })?;
    } else {
        let mut state = recurrent.model.session();
        visit(stream, |previous, target| {
            let raw = recurrent.model.predict(&mut state, previous as u16)?;
            score(previous, target, f64::from(raw[target]))?;
            // The blend is output-only; the model sees its original probabilities.
            state.observe(&raw, target as u8);
            Ok(())
        })?;
    }
    if bytes == 0 {
        return Err("calibration or test input is empty".into());
    }
    Ok((bytes, loss.map(|loss| loss / bytes as f64)))
}

fn blend_weight<const N: usize>(weights: [f64; N], bpb: [f64; N]) -> f64 {
    weights
        .into_iter()
        .zip(bpb)
        .min_by(|(wa, a), (wb, b)| a.total_cmp(b).then_with(|| wa.total_cmp(wb)))
        .expect("blend grid is not empty")
        .0
}

// Independent output mixtures with a static unigram or bigram. The
// cache itself has exactly the same prior, history and update rule.
fn score_count_blends<const N: usize>(
    first_order: &Bigram,
    stream: impl Read,
    unigram_weights: [f64; N],
    bigram_weights: [f64; N],
    order2: bool,
) -> Result<(u64, [f64; N], [f64; N])> {
    let mut cache = RecentCounts::new(CACHE_WINDOW);
    let mut pairs = order2.then(|| RecentPairs::new(CACHE_WINDOW));
    let (mut bytes, mut unigram_loss, mut bigram_loss) = (0, [0.0; N], [0.0; N]);
    visit(stream, |previous, target| {
        let bigram = first_order.probability(previous, target);
        let unigram = first_order.unigram(target);
        let recent = cache.probability(previous, target, bigram);
        let recent = pairs
            .as_ref()
            .map_or(recent, |counts| counts.predict(previous, target, recent));
        for (sum, weight) in unigram_loss.iter_mut().zip(unigram_weights) {
            *sum -= mix_probability(recent, unigram, weight).log2();
        }
        for (sum, weight) in bigram_loss.iter_mut().zip(bigram_weights) {
            *sum -= mix_probability(recent, bigram, weight).log2();
        }
        if let Some(counts) = &mut pairs {
            counts.observe_byte(previous, target);
        }
        cache.observe(previous, target);
        bytes += 1;
        Ok(())
    })?;
    if bytes == 0 {
        return Err("calibration or test input is empty".into());
    }
    Ok((
        bytes,
        unigram_loss.map(|loss| loss / bytes as f64),
        bigram_loss.map(|loss| loss / bytes as f64),
    ))
}

fn run_count_blends<const N: usize>(
    mut args: impl Iterator<Item = PathBuf>,
    grid: [f64; N],
    order2: bool,
) -> Result<()> {
    let usage =
        "usage: byte_bigram [--mix-counts|--mix-order2-counts] <calibration-file> <test-file> <training-file> [...]";
    let calibration = args.next().ok_or(usage)?.canonicalize()?;
    let test = args.next().ok_or(usage)?.canonicalize()?;
    if test == calibration {
        return Err("test path must not also be used for calibration".into());
    }
    let counts = fit_files(args, &[&calibration, &test])?;
    let (calibration_bytes, unigram_cal, bigram_cal) =
        score_count_blends(&counts, File::open(calibration)?, grid, grid, order2)?;
    let unigram_weight = blend_weight(grid, unigram_cal);
    let bigram_weight = blend_weight(grid, bigram_cal);
    let (test_bytes, [recent_bpb, unigram_blend_bpb], [_, bigram_blend_bpb]) = score_count_blends(
        &counts,
        File::open(test)?,
        [0.0, unigram_weight],
        [0.0, bigram_weight],
        order2,
    )?;
    let (label, digits) = if order2 {
        ("order2_bpb", 3)
    } else {
        ("recent_bpb", 2)
    };
    println!(
        "prequential: calibration_bytes={calibration_bytes} test_bytes={test_bytes} window={CACHE_WINDOW} {label}={recent_bpb:.6} unigram_weight={unigram_weight:.digits$} unigram_blend_bpb={unigram_blend_bpb:.6} bigram_weight={bigram_weight:.digits$} bigram_blend_bpb={bigram_blend_bpb:.6}"
    );
    Ok(())
}

fn calibrate<const N: usize>(
    first_order: &Bigram,
    recurrent: &mut NeuralScorer<'_>,
    stream: impl Read,
    grid: [f64; N],
    mode: CountMode,
) -> Result<(u64, f64)> {
    let (bytes, bpb) = score_mixture(first_order, recurrent, stream, grid, mode)?;
    Ok((bytes, blend_weight(grid, bpb)))
}

fn run_mixture(mut args: impl Iterator<Item = PathBuf>, mode: CountMode) -> Result<()> {
    let usage = "usage: byte_bigram [--mix|--mix-recent|--mix-recent-order2|--mix-recent-order2-reset] <model.synthera> <calibration-file> <test-file> <training-file> [...]";
    let checkpoint = args.next().ok_or(usage)?;
    let calibration = args.next().ok_or(usage)?.canonicalize()?;
    let test = args.next().ok_or(usage)?.canonicalize()?;
    if test == calibration {
        return Err("test path must not also be used for calibration".into());
    }
    let first_order = fit_files(args, &[&calibration, &test])?;
    let probe = LazyModel::load(&checkpoint, 1)?;
    let mut model = LazyModel::load(&checkpoint, probe.config.active)?;
    let mut recurrent = NeuralScorer::new(&mut model);
    let calibration = File::open(calibration)?;
    let (calibration_bytes, selected) = match mode {
        CountMode::Frozen => {
            calibrate(&first_order, &mut recurrent, calibration, BLEND_GRID, mode)?
        }
        CountMode::Recent => calibrate(
            &first_order,
            &mut recurrent,
            calibration,
            RECENT_BLEND_GRID,
            mode,
        )?,
        CountMode::RecentPairs { .. } => calibrate(
            &first_order,
            &mut recurrent,
            calibration,
            PAIR_BLEND_GRID,
            mode,
        )?,
    };
    let (test_bytes, [counts_bpb, recurrent_bpb, blend_bpb, fixed_005_bpb]) = score_mixture(
        &first_order,
        &mut recurrent,
        File::open(test)?,
        [0.0, 1.0, selected, 0.05],
        mode,
    )?;
    match mode {
        CountMode::Recent => {
            println!(
                "prequential: calibration_bytes={calibration_bytes} test_bytes={test_bytes} window={CACHE_WINDOW} recurrent_weight={selected:.2} recent_bpb={counts_bpb:.6} recurrent_bpb={recurrent_bpb:.6} blend_bpb={blend_bpb:.6}"
            );
            return Ok(());
        }
        CountMode::RecentPairs { reset_neural } => {
            let tag = if reset_neural {
                " neural_context=previous_byte"
            } else {
                ""
            };
            println!(
                "prequential: calibration_bytes={calibration_bytes} test_bytes={test_bytes} window={CACHE_WINDOW} recurrent_weight={selected:.3} order2_bpb={counts_bpb:.6} recurrent_bpb={recurrent_bpb:.6} blend_bpb={blend_bpb:.6} fixed_005_bpb={fixed_005_bpb:.6}{tag}"
            );
            return Ok(());
        }
        CountMode::Frozen => {}
    }
    println!(
        "calibration_bytes={calibration_bytes} test_bytes={test_bytes} recurrent_weight={selected:.1} first_order_bpb={counts_bpb:.6} recurrent_bpb={recurrent_bpb:.6} blend_bpb={blend_bpb:.6} table_heap_bytes={}",
        first_order.table_heap_bytes()
    );
    Ok(())
}

// Compare the same stateful neural predictor with and without online
// updates. The output-only blends share the identical causal count stream.
fn score_online_blends<const N: usize>(
    counts: &Bigram,
    base: &Model,
    stream: impl Read,
    frozen_weights: [f64; N],
    online_weights: [f64; N],
) -> Result<(u64, [f64; N], [f64; N])> {
    let mut online = base.clone();
    let (mut frozen_session, mut online_session) = (base.session(), online.session());
    let mut first = RecentCounts::new(CACHE_WINDOW);
    let mut second = RecentPairs::new(CACHE_WINDOW);
    let (mut bytes, mut frozen_loss, mut online_loss) = (0, [0.0; N], [0.0; N]);
    visit(stream, |previous, target| {
        let backoff = first.probability(previous, target, counts.probability(previous, target));
        let q = second.predict(previous, target, backoff);
        let frozen = base.predict(&mut frozen_session, previous as u16);
        // adapt_step returns the prediction from before its weight/trace update.
        let adapted =
            online.adapt_step(&mut online_session, previous as u16, target as u8, 0.01)?;
        let (p, a) = (f64::from(frozen[target]), f64::from(adapted[target]));
        if [p, a].iter().any(|x| !x.is_finite() || *x < 0.0) {
            return Err("model returned an invalid probability".into());
        }
        for (sum, weight) in frozen_loss.iter_mut().zip(frozen_weights) {
            *sum -= mix_probability(q, p, weight).max(1e-30).log2();
        }
        for (sum, weight) in online_loss.iter_mut().zip(online_weights) {
            *sum -= mix_probability(q, a, weight).max(1e-30).log2();
        }
        frozen_session.observe(&frozen, target as u8);
        second.observe_byte(previous, target);
        first.observe(previous, target);
        bytes += 1;
        Ok(())
    })?;
    if bytes == 0 {
        return Err("calibration or test input is empty".into());
    }
    Ok((
        bytes,
        frozen_loss.map(|loss| loss / bytes as f64),
        online_loss.map(|loss| loss / bytes as f64),
    ))
}

fn run_online_blends(mut args: impl Iterator<Item = PathBuf>) -> Result<()> {
    let usage = "usage: byte_bigram --mix-recent-order2-online <model.synthera> <calibration-file> <test-file> <training-file> [...]";
    let model = args.next().ok_or(usage)?;
    let calibration = args.next().ok_or(usage)?.canonicalize()?;
    let test = args.next().ok_or(usage)?.canonicalize()?;
    if test == calibration {
        return Err("test path must not also be used for calibration".into());
    }
    let counts = fit_files(args, &[&calibration, &test])?;
    let model = Model::load(&model)?;
    let grid = PAIR_BLEND_GRID;
    let (calibration_bytes, frozen_cal, online_cal) =
        score_online_blends(&counts, &model, File::open(calibration)?, grid, grid)?;
    let frozen_weight = blend_weight(grid, frozen_cal);
    let online_weight = blend_weight(grid, online_cal);
    let (
        test_bytes,
        [order2, frozen, frozen_blend, frozen_fixed],
        [_, online, online_blend, online_fixed],
    ) = score_online_blends(
        &counts,
        &model,
        File::open(test)?,
        [0.0, 1.0, frozen_weight, 0.03],
        [0.0, 1.0, online_weight, 0.03],
    )?;
    println!(
        "prequential: calibration_bytes={calibration_bytes} test_bytes={test_bytes} window={CACHE_WINDOW} learning_rate=0.01 order2_bpb={order2:.6} frozen_bpb={frozen:.6} online_bpb={online:.6} frozen_weight={frozen_weight:.3} online_weight={online_weight:.3} frozen_blend_bpb={frozen_blend:.6} online_blend_bpb={online_blend:.6} frozen_fixed_003_bpb={frozen_fixed:.6} online_fixed_003_bpb={online_fixed:.6}"
    );
    Ok(())
}

fn run_frozen(held_out: &Path, inputs: impl Iterator<Item = PathBuf>) -> Result<()> {
    let test = corpus_files(&held_out.canonicalize()?)?
        .into_iter()
        .map(|file| file.canonicalize())
        .collect::<io::Result<Vec<_>>>()?;
    let excluded: Vec<_> = test.iter().map(PathBuf::as_path).collect();
    let mut fit = Vec::new();
    for input in inputs {
        fit.extend(corpus_files(&input.canonicalize()?)?);
    }
    let model = fit_files(fit.into_iter(), &excluded)?;
    let (bytes, bpb, accuracy) = model.evaluate_streams(test.iter().map(File::open))?;
    println!(
        "first-order held-out: train_bytes={} bytes={bytes} bpb={bpb:.5} next_byte_accuracy={accuracy:.4} table_heap_bytes={}",
        model.total, model.table_heap_bytes()
    );
    Ok(())
}

fn main() -> Result<()> {
    let usage =
        "usage: byte_bigram <held-out-file-or-directory> <training-file-or-directory> [...]";
    let mut args = env::args_os().skip(1).map(PathBuf::from);
    let first = args.next().ok_or(usage)?;
    if first.as_os_str() == "--mix" {
        return run_mixture(args, CountMode::Frozen);
    }
    if first.as_os_str() == "--mix-recent" {
        return run_mixture(args, CountMode::Recent);
    }
    if first.as_os_str() == "--mix-recent-order2" {
        return run_mixture(
            args,
            CountMode::RecentPairs {
                reset_neural: false,
            },
        );
    }
    if first.as_os_str() == "--mix-recent-order2-reset" {
        return run_mixture(args, CountMode::RecentPairs { reset_neural: true });
    }
    if first.as_os_str() == "--mix-recent-order2-online" {
        return run_online_blends(args);
    }
    if first.as_os_str() == "--mix-counts" {
        return run_count_blends(args, RECENT_BLEND_GRID, false);
    }
    if first.as_os_str() == "--mix-order2-counts" {
        return run_count_blends(args, PAIR_BLEND_GRID, true);
    }
    if first.as_os_str() == "--recent" {
        return run_recent(args);
    }
    if first.as_os_str() == "--recent-order2" {
        return run_recent_pairs(args);
    }
    run_frozen(&first, args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn online_blends_score_before_update_and_start_each_stream_afresh() {
        let base = Model::new(synthera::Config {
            groups: 2,
            active: 1,
            width: 8,
            chunk: 32,
            seed: 73,
        })
        .unwrap();
        let mut counts = Bigram::new();
        counts.fit(&b"abab test zz"[..]).unwrap();
        let stream = &b"abababaababa"[..];
        let weights = [0.0, 1.0, 0.03];
        let first = score_online_blends(&counts, &base, stream, weights, weights).unwrap();
        let (_, _, count_bpb) = score_recent_pairs(&counts, stream, CACHE_WINDOW).unwrap();
        assert_eq!(first.1[0], count_bpb);
        assert_eq!(first.2[0], count_bpb);
        assert_eq!(first.0, stream.len() as u64);
        assert_ne!(first.1[1], first.2[1]);

        let (_, [frozen], [online]) =
            score_online_blends(&counts, &base, &stream[..1], [1.0], [1.0]).unwrap();
        assert_eq!(
            frozen, online,
            "the current target cannot help its own score"
        );
        assert_eq!(
            first,
            score_online_blends(&counts, &base, stream, weights, weights).unwrap()
        );
        assert_eq!(base.trained_bytes, 0);
    }

    #[test]
    fn pair_blend_preserves_the_count_and_recurrent_endpoints_and_resets() {
        use synthera::{Config, Model};

        let model = Model::new(Config {
            groups: 2,
            active: 1,
            width: 8,
            chunk: 32,
            seed: 73,
        })
        .unwrap();
        let path = env::temp_dir().join(format!(
            "synthera-pair-blend-test-{}.synthera",
            std::process::id()
        ));
        model.save(&path).unwrap();
        let mut lazy = LazyModel::load(&path, 1).unwrap();
        let mut scorer = NeuralScorer::new(&mut lazy);
        let mut frozen = Bigram::new();
        frozen.fit(&b"abab test zz"[..]).unwrap();
        let stream = &b"ababa bab zabab"[..];
        let (_, _, counts) = score_recent_pairs(&frozen, stream, CACHE_WINDOW).unwrap();
        let (_, [neural]) =
            score_mixture(&frozen, &mut scorer, stream, [1.0], CountMode::Frozen).unwrap();
        for _ in 0..2 {
            let (_, [count_endpoint, neural_endpoint, blended]) = score_mixture(
                &frozen,
                &mut scorer,
                stream,
                [0.0, 1.0, 0.05],
                CountMode::RecentPairs {
                    reset_neural: false,
                },
            )
            .unwrap();
            assert_eq!(count_endpoint, counts);
            assert_eq!(neural_endpoint, neural);
            assert!(blended.is_finite());
        }
        let (_, [count_endpoint, reset_endpoint, reset_blend]) = score_mixture(
            &frozen,
            &mut scorer,
            stream,
            [0.0, 1.0, 0.03],
            CountMode::RecentPairs { reset_neural: true },
        )
        .unwrap();
        // Check rows on first use and in reverse with a warm cache,
        // including START and byte values absent from the tiny stream.
        for previous in (0..=START).chain((0..=START).rev()) {
            let mut fresh = scorer.model.session();
            let direct = scorer.model.predict(&mut fresh, previous as u16).unwrap();
            let memo = scorer.reset_rows.row(scorer.model, previous).unwrap();
            assert_eq!(memo.map(f32::to_bits), direct.map(f32::to_bits));
        }
        let (mut expected, mut expected_blend) = (0.0, 0.0);
        let mut first = RecentCounts::new(CACHE_WINDOW);
        let mut second = RecentPairs::new(CACHE_WINDOW);
        visit(stream, |previous, target| {
            let mut fresh = lazy.session();
            let p = f64::from(lazy.predict(&mut fresh, previous as u16)?[target]);
            let backoff = first.probability(previous, target, frozen.probability(previous, target));
            let q = second.predict(previous, target, backoff);
            expected -= p.max(1e-30).log2();
            expected_blend -= mix_probability(q, p, 0.03).max(1e-30).log2();
            first.observe(previous, target);
            second.observe_byte(previous, target);
            Ok(())
        })
        .unwrap();
        assert_eq!(count_endpoint, counts);
        assert_eq!(reset_endpoint, expected / stream.len() as f64);
        assert_eq!(reset_blend, expected_blend / stream.len() as f64);
        drop(lazy);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn recent_pairs_distinguish_contexts_and_expire_empty_rows() {
        let mut second = RecentPairs::new(2);
        let xy = u16::from_be_bytes(*b"xy");
        let zy = u16::from_be_bytes(*b"zy");
        assert_eq!(second.probability(xy, b'a', 0.25), 0.25);
        second.observe(xy, b'a');
        assert_eq!(second.probability(xy, b'a', 0.25), 5.0 / 17.0);
        assert_eq!(second.probability(zy, b'a', 0.25), 0.25);
        second.observe(zy, b'b');
        second.observe(zy, b'b');
        assert_eq!(second.counts.len(), 1);
        assert_eq!(second.row_totals.get(&xy), None);
        assert_eq!(second.probability(xy, b'a', 0.25), 0.25);
        assert_eq!(second.probability(zy, b'b', 0.25), 6.0 / 18.0);
        let mass: f64 = (0..=u8::MAX)
            .map(|byte| second.probability(zy, byte, 1.0 / 256.0))
            .sum();
        assert!((mass - 1.0).abs() < 1e-12);
    }

    #[test]
    fn recent_pair_scoring_keeps_first_order_control_and_scores_before_observing() {
        let mut frozen = Bigram::new();
        frozen.fit(&b"ababba"[..]).unwrap();
        let (bytes, first, second) = score_recent_pairs(&frozen, &b"aba"[..], 3).unwrap();
        assert_eq!(bytes, 3);
        assert_eq!(first, second);
        let (_, _, matched_first) = score_recent(&frozen, &b"abababab"[..], 3).unwrap();
        let (_, first, second) = score_recent_pairs(&frozen, &b"abababab"[..], 3).unwrap();
        assert_eq!(first, matched_first);
        assert!(second < first);
    }

    #[test]
    fn recent_cache_expires_counts_and_does_not_learn_the_current_target_early() {
        let a = usize::from(b'a');
        let b = usize::from(b'b');
        let mut recent = RecentCounts::new(2);
        assert!((recent.probability(a, b, 0.25) - 0.25).abs() < 1e-12);
        recent.observe(a, b);
        assert!((recent.probability(a, b, 0.25) - 5.0 / 17.0).abs() < 1e-12);
        recent.observe(a, a);
        recent.observe(a, a);
        assert_eq!(recent.row_totals[a], 2);
        assert!(!recent.counts.contains_key(&(a as u16, b as u8)));
        assert!((recent.probability(a, b, 0.25) - 4.0 / 18.0).abs() < 1e-12);

        let mut frozen = Bigram::new();
        frozen.fit(&b"aba"[..]).unwrap();
        let (_, static_bpb, cached_bpb) = score_recent(&frozen, &b"a"[..], 2).unwrap();
        assert_eq!(static_bpb, cached_bpb);
        assert_eq!(frozen.total, 3);
    }

    #[test]
    fn count_blend_endpoints_match_the_independent_baselines() {
        let mut frozen = Bigram::new();
        frozen.fit(&b"abaabb"[..]).unwrap();
        let test = b"abcab";
        let (_, frozen_bpb, recent_bpb) = score_recent(&frozen, &test[..], CACHE_WINDOW).unwrap();
        let (_, [uru, unigram_bpb], [bru, bigram_bpb]) =
            score_count_blends(&frozen, &test[..], [0.0, 1.0], [0.0, 1.0], false).unwrap();
        let expected_unigram = -test
            .iter()
            .map(|&b| frozen.unigram(b.into()).log2())
            .sum::<f64>()
            / test.len() as f64;
        assert_eq!(uru, recent_bpb);
        assert_eq!(bru, recent_bpb);
        assert_eq!(bigram_bpb, frozen_bpb);
        assert_eq!(unigram_bpb, expected_unigram);
        let (_, _, order2_bpb) = score_recent_pairs(&frozen, &test[..], CACHE_WINDOW).unwrap();
        let (_, [uni_base, uni], [bi_base, bi]) =
            score_count_blends(&frozen, &test[..], [0.0, 1.0], [0.0, 1.0], true).unwrap();
        assert_eq!([uni_base, bi_base], [order2_bpb; 2]);
        assert_eq!([uni, bi], [unigram_bpb, bigram_bpb]);
        assert!(score_count_blends(&frozen, &[][..], [0.0], [0.0], false).is_err());
    }

    #[test]
    fn count_row_matches_dense_counts_during_and_after_promotion() {
        let mut row = CountRow::Sparse(Vec::new());
        let mut dense = [0u64; BYTES];
        for byte in (0..=u8::MAX).rev() {
            for _ in 0..(byte % 7 + 1) {
                row.increment(byte);
                dense[usize::from(byte)] += 1;
            }
            for (i, &count) in dense.iter().enumerate() {
                assert_eq!(row.count(i as u8), count);
            }
        }
        assert!(matches!(row, CountRow::Dense(_)));
    }

    #[test]
    fn blend_endpoints_are_the_original_probabilities_and_grid_uses_only_given_losses() {
        assert_eq!(mix_probability(0.1, 0.7, 0.0), 0.1);
        assert_eq!(mix_probability(0.1, 0.7, 1.0), 0.7);
        assert!((mix_probability(0.1, 0.7, 0.5) - 0.4).abs() < 1e-12);
        let mut bpb = [3.0; BLEND_GRID.len()];
        assert_eq!(blend_weight(BLEND_GRID, bpb), 0.0);
        bpb[7] = 2.9;
        assert_eq!(blend_weight(BLEND_GRID, bpb), 0.7);
        let mut recent_bpb = [3.0; RECENT_BLEND_GRID.len()];
        recent_bpb[1] = 2.99;
        assert_eq!(blend_weight(RECENT_BLEND_GRID, recent_bpb), 0.05);
    }

    #[test]
    fn rows_normalize_and_unseen_context_uses_smoothed_unigram() {
        let mut model = Bigram::new();
        model.fit(&b"aba"[..]).unwrap();
        let a = usize::from(b'a');
        for previous in [START, a, usize::from(b'z')] {
            let sum: f64 = (0..BYTES).map(|b| model.probability(previous, b)).sum();
            assert!((sum - 1.0).abs() < 1e-12);
        }
        let prior = 3.0 / 259.0;
        assert_eq!(model.probability(usize::from(b'z'), a), prior);
        assert!((model.probability(a, a) - PRIOR * prior / 17.0).abs() < 1e-12);
        assert_eq!(model.evaluate(&b"aba"[..]).unwrap().2, 1.0);
    }

    #[test]
    fn file_boundaries_reset_context_but_read_buffer_boundaries_do_not() {
        let mut model = Bigram::new();
        model.fit(&vec![b'a'; 8193][..]).unwrap();
        model.fit(&b"b"[..]).unwrap();
        assert_eq!(model.counts[START].count(b'b'), 1);
        assert_eq!(model.counts[usize::from(b'a')].count(b'b'), 0);
        assert_eq!(model.counts[usize::from(b'a')].count(b'a'), 8192);
        assert!(model.evaluate(&b""[..]).is_err());
    }

    #[test]
    fn multi_file_scores_use_byte_weights_and_fresh_start_contexts() {
        let mut model = Bigram::new();
        model.fit(&b"aaaaaaaaaab"[..]).unwrap();
        model.fit(&b"bc"[..]).unwrap();

        let first = &b"aab"[..];
        let second = &b"bc"[..];
        let empty = &b""[..];
        let (n1, b1, a1) = model.evaluate(first).unwrap();
        let (n2, b2, a2) = model.evaluate(second).unwrap();
        let (n, bpb, accuracy) = model
            .evaluate_streams([Ok(first), Ok(empty), Ok(second)])
            .unwrap();
        assert_eq!(n, n1 + n2);
        assert!((bpb - (n1 as f64 * b1 + n2 as f64 * b2) / n as f64).abs() < 1e-12);
        assert_eq!(accuracy, (n1 as f64 * a1 + n2 as f64 * a2) / n as f64);
        assert_ne!(bpb, model.evaluate(&b"aabbc"[..]).unwrap().1);
        assert!(model.evaluate_streams([Ok(empty), Ok(empty)]).is_err());
    }

    #[test]
    fn frozen_directory_mode_rejects_nested_held_out_paths_in_fit() {
        let dir = env::temp_dir().join(format!("synthera-bigram-dir-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let valid = dir.join("nested");
        std::fs::create_dir(&valid).unwrap();
        let fit = dir.join("fit");
        std::fs::create_dir(&fit).unwrap();
        std::fs::write(fit.join("doc.txt"), b"fit only").unwrap();
        std::fs::write(valid.join("heldout.txt"), b"held out").unwrap();

        let score = run_frozen(&valid, [fit].into_iter());
        let overlap = run_frozen(&valid, [dir.clone()].into_iter());
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(score.is_ok());
        assert!(overlap.unwrap_err().to_string().contains("held-out path"));
    }

    #[test]
    fn evaluating_never_learns_held_out_transitions() {
        let mut model = Bigram::new();
        model.fit(&b"aaa"[..]).unwrap();
        let p_start = model.probability(START, usize::from(b'z'));
        let p_after_z = model.probability(usize::from(b'z'), usize::from(b'z'));
        let (_, bpb, _) = model.evaluate(&b"zzz"[..]).unwrap();
        assert!((bpb - (-p_start.log2() - 2.0 * p_after_z.log2()) / 3.0).abs() < 1e-12);
        assert_eq!(model.total, 3);
    }
}
