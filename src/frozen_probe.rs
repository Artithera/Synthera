//! Test-only next-byte probe. Never changes model weights or the feedback path.
use super::{evolve, Model, START};
use std::{collections::BTreeMap, env, fs, path::Path};

const GROUPS: usize = 8;
const WIDTH: usize = 32;
const ACTIVE: usize = 2;
const INPUTS: usize = GROUPS * WIDTH;
const VOCAB: usize = 256;
const BATCH: usize = 128;
const EPOCHS: usize = 8;
const LR: f32 = 0.015;
const L2: f32 = 0.001;

struct Example {
    group: [usize; ACTIVE],
    feature: [[f32; WIDTH]; ACTIVE],
    previous: u16,
    previous2: u16,
    target: u8,
    original_p: f32,
}

fn examples(model: &Model, bytes: &[u8], reset: bool) -> Vec<Example> {
    extract_examples(model, bytes, reset, None, true)
}

fn extract_examples(
    model: &Model,
    bytes: &[u8],
    reset: bool,
    routes: Option<&[Example]>,
    check_native: bool,
) -> Vec<Example> {
    if let Some(routes) = routes {
        assert_eq!(routes.len(), bytes.len());
    }
    assert_eq!(
        (model.config.groups, model.config.width, model.config.active),
        (GROUPS, WIDTH, ACTIVE)
    );
    let mut s = model.session();
    let mut check = model.session();
    let mut input = START;
    let mut result = Vec::with_capacity(bytes.len());
    for (index, &target) in bytes.iter().enumerate() {
        if reset {
            s = model.session();
            if check_native && index < 256 {
                check = model.session();
            }
        }
        let trace = if let Some(routes) = routes {
            let donor = &routes[index];
            assert_eq!((donor.previous, donor.target), (input, target));
            s.selected.clear();
            s.selected.extend_from_slice(&donor.group);
            evolve::<true, _>(
                &model.config,
                &model.router,
                &model.bias,
                model.memory.as_ref(),
                &model.fabric,
                &mut s,
                input,
                |i| &model.groups[i],
            )
        } else {
            model.trace(&mut s, input, target)
        };
        if check_native && index < 256 {
            let predicted = model.predict(&mut check, input);
            assert_eq!(
                predicted.map(f32::to_bits),
                trace.probabilities.map(f32::to_bits)
            );
            check.observe(&predicted, target);
        }
        let mut e = Example {
            group: [0; ACTIVE],
            feature: [[0.0; WIDTH]; ACTIVE],
            previous: input,
            previous2: if index < 2 {
                START
            } else {
                bytes[index - 2].into()
            },
            target,
            original_p: trace.probabilities[target as usize],
        };
        for (k, cell) in trace.cells.iter().enumerate() {
            e.group[k] = cell.index;
            for (v, &voltage) in e.feature[k].iter_mut().zip(&cell.new_v) {
                *v = (cell.gain * ((ACTIVE * WIDTH) as f32).sqrt().recip()) * voltage;
            }
        }
        assert_eq!(trace.cells.len(), ACTIVE);
        assert_ne!(e.group[0], e.group[1]);
        if let Some(routes) = routes {
            assert_eq!(e.group, routes[index].group);
        }
        s.observe(&trace.probabilities, target);
        input = target.into();
        result.push(e);
    }
    result
}

fn selected_pair(e: &Example) -> u16 {
    (1 << e.group[0]) | (1 << e.group[1])
}

fn routing_stats(es: &[Example], baseline: &[u16]) -> (usize, usize, usize) {
    assert_eq!(es.len(), baseline.len());
    let mut seen = [false; 1 << GROUPS];
    let (mut changes, mut mismatches) = (0, 0);
    let mut previous = None;
    for (e, &default) in es.iter().zip(baseline) {
        let pair = selected_pair(e);
        seen[pair as usize] = true;
        changes += usize::from(previous.is_some_and(|p| p != pair));
        mismatches += usize::from(pair != default);
        previous = Some(pair);
    }
    (seen.into_iter().filter(|&x| x).count(), changes, mismatches)
}

fn common_rms(a: &[Example], b: &[Example]) -> [f32; INPUTS] {
    let mut scale = [0.0f64; INPUTS];
    for e in a.iter().chain(b) {
        for (&group, values) in e.group.iter().zip(&e.feature) {
            for (s, &x) in scale[group * WIDTH..][..WIDTH].iter_mut().zip(values) {
                *s += f64::from(x).powi(2);
            }
        }
    }
    scale.map(|x| ((x / (a.len() + b.len()) as f64).sqrt() as f32).max(0.001))
}

fn normalize(es: &mut [Example], rms: &[f32; INPUTS]) {
    for e in es {
        for (&group, values) in e.group.iter().zip(&mut e.feature) {
            for (v, &s) in values.iter_mut().zip(&rms[group * WIDTH..][..WIDTH]) {
                *v /= s;
            }
        }
    }
}

struct RefCounts {
    unigram: [f64; VOCAB],
    counts: [[u32; VOCAB]; VOCAB],
    previous: [u32; VOCAB],
    classes: Vec<usize>,
}
impl RefCounts {
    fn new(bytes: &[u8]) -> Self {
        let mut counts = [[0; VOCAB]; VOCAB];
        let mut previous = [0; VOCAB];
        let mut marginal = [0; VOCAB];
        for &b in bytes {
            marginal[b as usize] += 1;
        }
        for e in bytes.windows(2) {
            counts[e[0] as usize][e[1] as usize] += 1;
            previous[e[0] as usize] += 1;
        }
        Self {
            unigram: marginal.map(|n| (n + 1) as f64 / (bytes.len() + VOCAB) as f64),
            counts,
            previous,
            classes: (0..VOCAB).filter(|&i| marginal[i] > 0).collect(),
        }
    }
    fn bigram(&self, e: &Example) -> f64 {
        self.bigram_probability(e.previous, e.target as usize)
    }

    fn bigram_probability(&self, previous: u16, target: usize) -> f64 {
        let u = self.unigram[target];
        if previous == START {
            u
        } else {
            let a = previous as usize;
            (f64::from(self.counts[a][target]) + 16.0 * u) / (f64::from(self.previous[a]) + 16.0)
        }
    }
}

type History = (u16, u16);

struct TriCounts(BTreeMap<History, ([u32; VOCAB], u32)>);

impl TriCounts {
    fn new(bytes: &[u8]) -> Self {
        let mut counts = BTreeMap::new();
        for w in bytes.windows(3) {
            let (row, total) = counts
                .entry((w[0].into(), w[1].into()))
                .or_insert(([0; VOCAB], 0));
            row[w[2] as usize] += 1;
            *total += 1;
        }
        Self(counts)
    }

    fn probability(&self, reference: &RefCounts, history: History, byte: usize) -> f64 {
        let backoff = reference.bigram_probability(history.1, byte);
        self.0.get(&history).map_or(backoff, |(row, total)| {
            (f64::from(row[byte]) + 16.0 * backoff) / (f64::from(*total) + 16.0)
        })
    }

    fn prior(&self, reference: &RefCounts) -> BTreeMap<History, PriorRow> {
        self.0
            .keys()
            .map(|&key| {
                (
                    key,
                    PriorRow::new(
                        reference,
                        std::array::from_fn(|b| self.probability(reference, key, b)),
                    ),
                )
            })
            .collect()
    }

    fn bpb(&self, reference: &RefCounts, es: &[Example]) -> f64 {
        es.iter()
            .map(|e| {
                -self
                    .probability(reference, (e.previous2, e.previous), e.target.into())
                    .log2()
            })
            .sum::<f64>()
            / es.len() as f64
    }
}

fn dot(w: &[f32], x: &[f32; WIDTH]) -> f32 {
    let mut acc = [0.0; 8];
    for (wc, xc) in w.chunks_exact(8).zip(x.chunks_exact(8)) {
        for j in 0..8 {
            acc[j] += wc[j] * xc[j];
        }
    }
    acc.into_iter().sum()
}

struct PriorRow {
    logp: [f32; VOCAB],
    missing_mass: f32,
}

impl PriorRow {
    fn new(reference: &RefCounts, probabilities: [f64; VOCAB]) -> Self {
        // Fit-unseen targets all have the same smoothed probability in a row:
        // no unigram or bigram observations. That value is also the row minimum.
        let minimum = probabilities.iter().copied().fold(f64::INFINITY, f64::min);
        Self {
            logp: probabilities.map(|p| p.ln() as f32),
            missing_mass: ((VOCAB - reference.classes.len()) as f64 * minimum) as f32,
        }
    }
}

struct Probe<'a> {
    reference: &'a RefCounts,
    weights: Vec<f32>,
    prior: Vec<PriorRow>,
    trigram: Option<&'a BTreeMap<History, PriorRow>>,
}
impl<'a> Probe<'a> {
    fn new(reference: &'a RefCounts) -> Self {
        Self::with_prior(reference, false)
    }

    fn with_prior(reference: &'a RefCounts, bigram: bool) -> Self {
        let prior = if bigram {
            (0..=START)
                .map(|previous| {
                    PriorRow::new(
                        reference,
                        std::array::from_fn(|b| reference.bigram_probability(previous, b)),
                    )
                })
                .collect()
        } else {
            vec![PriorRow::new(reference, reference.unigram)]
        };
        Self {
            reference,
            weights: vec![0.0; reference.classes.len() * INPUTS],
            prior,
            trigram: None,
        }
    }

    fn with_trigram(reference: &'a RefCounts, prior: &'a BTreeMap<History, PriorRow>) -> Self {
        let mut probe = Self::with_prior(reference, true);
        probe.trigram = Some(prior);
        probe
    }

    fn context_row(&self, e: &Example) -> &PriorRow {
        if let Some(row) = self
            .trigram
            .and_then(|rows| rows.get(&(e.previous2, e.previous)))
        {
            row
        } else {
            self.prior_row(e.previous)
        }
    }

    fn prior_row(&self, previous: u16) -> &PriorRow {
        &self.prior[if self.prior.len() == 1 {
            0
        } else {
            previous as usize
        }]
    }

    fn distribution(&self, e: &Example, p: &mut [f32; VOCAB]) -> f32 {
        let prior = self.context_row(e);
        let mut largest = f32::NEG_INFINITY;
        for ((row, &class), v) in self
            .weights
            .chunks_exact(INPUTS)
            .zip(&self.reference.classes)
            .zip(&mut *p)
        {
            let mut logit = prior.logp[class];
            for (&g, x) in e.group.iter().zip(&e.feature) {
                logit += dot(&row[g * WIDTH..][..WIDTH], x);
            }
            *v = logit;
            largest = largest.max(logit);
        }
        let mut sum = prior.missing_mass * (-largest).exp();
        let fitted = &mut p[..self.reference.classes.len()];
        for v in &mut *fitted {
            *v = (*v - largest).exp();
            sum += *v;
        }
        for v in fitted {
            *v /= sum;
        }
        largest + sum.ln()
    }

    fn add_gradient(&self, e: &Example, p: &[f32; VOCAB], gradient: &mut [f32]) {
        for ((grad, &class), &z) in gradient
            .chunks_exact_mut(INPUTS)
            .zip(&self.reference.classes)
            .zip(p)
        {
            let g = z - u8::from(e.target as usize == class) as f32;
            for (&index, x) in e.group.iter().zip(&e.feature) {
                for (v, &feature) in grad[index * WIDTH..][..WIDTH].iter_mut().zip(x) {
                    *v += g * feature;
                }
            }
        }
    }

    fn fit(&mut self, ex: &[Example], shuffled: bool) {
        let mut gradient = vec![0.0; self.weights.len()];
        let mut first = gradient.clone();
        let mut second = gradient.clone();
        let mut b1: f32 = 1.0;
        let mut b2: f32 = 1.0;
        let mut p = [0.0; VOCAB];
        let mut order: Vec<_> = (0..ex.len()).collect();
        let mut rng = super::Rng::new(741257);
        for _ in 0..EPOCHS {
            if shuffled {
                for i in (1..order.len()).rev() {
                    order.swap(i, (rng.next() % (i as u64 + 1)) as usize);
                }
            }
            for batch in order.chunks(BATCH) {
                gradient.fill(0.0);
                for &i in batch {
                    let e = &ex[i];
                    self.distribution(e, &mut p);
                    self.add_gradient(e, &p, &mut gradient);
                }
                b1 *= 0.9;
                b2 *= 0.999;
                let rate = LR * (1.0 - b2).sqrt() / (1.0 - b1);
                for (((w, m), v), &g) in self
                    .weights
                    .iter_mut()
                    .zip(&mut first)
                    .zip(&mut second)
                    .zip(&gradient)
                {
                    let g = g / batch.len() as f32 + L2 * *w;
                    *m = 0.9 * *m + 0.1 * g;
                    *v = 0.999 * *v + 0.001 * g * g;
                    *w -= rate * *m / (v.sqrt() + 1.0e-8);
                    assert!(w.is_finite());
                }
            }
        }
    }

    fn loss(&self, e: &Example, p: &[f32; VOCAB], log_z: f32) -> f64 {
        self.reference
            .classes
            .binary_search(&(e.target as usize))
            .map(|y| -f64::from(p[y]).ln())
            .unwrap_or_else(|_| {
                let fixed_logp = self.context_row(e).logp[e.target as usize];
                f64::from(log_z - fixed_logp)
            })
    }

    fn mean_loss(&self, es: &[Example]) -> f64 {
        let mut p = [0.0; VOCAB];
        es.iter()
            .map(|e| {
                let log_z = self.distribution(e, &mut p);
                self.loss(e, &p, log_z)
            })
            .sum::<f64>()
            / es.len() as f64
    }

    fn penalty(&self) -> f64 {
        0.5 * f64::from(L2)
            * self
                .weights
                .iter()
                .map(|&w| f64::from(w).powi(2))
                .sum::<f64>()
    }

    // Return (fit objective, development BPB, accepted rate) at each step,
    // including zero. Development only selects a checkpoint, not step sizes.
    fn fit_monotone(&mut self, fit: &[Example], dev: &[Example]) -> (usize, Vec<[f64; 3]>) {
        assert!(self.weights.iter().all(|&w| w == 0.0));
        let mut best = self.weights.clone();
        let mut gradient = best.clone();
        let mut p = [0.0; VOCAB];
        let mut objective = self.mean_loss(fit);
        let mut best_dev = self.mean_loss(dev) / std::f64::consts::LN_2;
        let mut best_step = 0;
        let mut history = vec![[objective, best_dev, 0.0]];
        let mut rate = 1.0_f32;
        for step in 1..=12 {
            gradient.fill(0.0);
            for e in fit {
                self.distribution(e, &mut p);
                self.add_gradient(e, &p, &mut gradient);
            }
            for (g, &w) in gradient.iter_mut().zip(&self.weights) {
                *g = *g / fit.len() as f32 + L2 * w;
            }
            let old = self.weights.clone();
            let mut accepted = false;
            for _ in 0..=8 {
                for ((w, &prior), &g) in self.weights.iter_mut().zip(&old).zip(&gradient) {
                    *w = prior - rate * g;
                }
                let candidate = self.mean_loss(fit) + self.penalty();
                if candidate < objective - 1e-9 {
                    objective = candidate;
                    accepted = true;
                    break;
                }
                rate *= 0.5;
            }
            if !accepted {
                break;
            }
            let dev_loss = self.mean_loss(dev) / std::f64::consts::LN_2;
            history.push([objective, dev_loss, f64::from(rate)]);
            if dev_loss < best_dev - 1e-7 {
                best_dev = dev_loss;
                best.clone_from(&self.weights);
                best_step = step;
            }
        }
        self.weights = best;
        (best_step, history)
    }

    fn scores(&self, es: &[Example]) -> [f64; 4] {
        let mut sum = [0.0; 4];
        let mut p = [0.0; VOCAB];
        for e in es {
            let log_z = self.distribution(e, &mut p);
            let prob_loss = self
                .reference
                .classes
                .binary_search(&(e.target as usize))
                .map(|y| -f64::from(p[y]).log2())
                .unwrap_or_else(|_| {
                    let fixed_logp = self.context_row(e).logp[e.target as usize];
                    f64::from(log_z - fixed_logp) / std::f64::consts::LN_2
                });
            let terms = [
                prob_loss,
                -f64::from(e.original_p).log2(),
                -self.reference.unigram[e.target as usize].log2(),
                -self.reference.bigram(e).log2(),
            ];
            for (s, x) in sum.iter_mut().zip(terms) {
                assert!(x.is_finite());
                *s += x;
            }
        }
        sum.map(|s| s / es.len() as f64)
    }
}

const HELDOUTS: [&str; 4] = ["shakespeare-33", "shakespeare-55", "austen-14", "austen-34"];

fn probe_inputs(root: &Path) -> (Vec<u8>, Vec<(&'static str, Vec<u8>)>) {
    let fit = fs::read(root.join("fit")).unwrap();
    assert_eq!(fit.len(), 32779);
    let heldouts = HELDOUTS
        .into_iter()
        .map(|name| {
            let bytes = fs::read(root.join(name)).unwrap();
            assert_eq!(bytes.len(), 16384);
            (name, bytes)
        })
        .collect();
    (fit, heldouts)
}

#[test]
#[ignore = "explicit same-corpus, frozen-checkpoint benchmark; requires SYNTHERA_PROBE_DIR"]
fn frozen_next_byte_probe() {
    let root = env::var_os("SYNTHERA_PROBE_DIR").expect("probe input directory");
    let root = Path::new(&root);
    let (fit, heldouts) = probe_inputs(root);
    let compare_cadence = env::var_os("SYNTHERA_PROBE_CADENCE").is_some();
    let r = RefCounts::new(&fit);
    println!("PROBE_CLASSES,{}", r.classes.len());
    for seed in [73, 101, 199] {
        let path = root.join(format!("{seed}.synthera"));
        let model = Model::load(&path).unwrap();
        assert_eq!(model.config.seed, seed);
        assert_eq!(model.trained_bytes, 524464);
        assert_eq!(model.routing_interval(), 32);
        let full = examples(&model, &fit, false);
        let reset = examples(&model, &fit, true);
        // Keep the original two-arm fit scaler, so earlier scores remain comparable.
        let rms = common_rms(&full, &reset);
        let mut arms = vec![
            ("full", &model, full, false),
            ("reset", &model, reset, true),
        ];
        let mut route1;
        if compare_cadence {
            route1 = Model::load(&path).unwrap();
            route1.set_routing_interval(1).unwrap();
            assert_eq!(route1.routing_interval(), 1);
            arms.push(("route1", &route1, examples(&route1, &fit, false), false));
        }
        let mut default_pairs = Vec::<Vec<u16>>::new();
        for (name, model, mut es, reset_each_byte) in arms {
            normalize(&mut es, &rms);
            let mut scored = Vec::new();
            for (i, (heldout, bytes)) in heldouts.iter().enumerate() {
                let mut held = examples(model, bytes, reset_each_byte);
                if compare_cadence {
                    if name == "full" {
                        default_pairs.push(held.iter().map(selected_pair).collect());
                    }
                    let (unique, switches, mismatches) = routing_stats(&held, &default_pairs[i]);
                    println!(
                        "PROBE_ROUTES,{seed},{name},{heldout},{unique},{switches},{mismatches}"
                    );
                }
                normalize(&mut held, &rms);
                scored.push((heldout, held));
            }
            let orders: &[_] = if compare_cadence {
                &["shuffled"]
            } else {
                &["ordered", "shuffled"]
            };
            for &order in orders {
                let mut probe = Probe::new(&r);
                let before = probe.scores(&es);
                assert!((before[0] - before[2]).abs() < 0.00001);
                probe.fit(&es, order == "shuffled");
                let after = probe.scores(&es);
                println!(
                    "PROBE_FIT,{seed},{name},{order},{:.8},{:.8}",
                    before[0], after[0]
                );
                for (heldout, held) in &scored {
                    let [probe, original, unigram, bigram] = probe.scores(held);
                    println!("PROBE_SCORE,{seed},{name},{order},{heldout},{probe:.8},{original:.8},{unigram:.8},{bigram:.8}");
                }
            }
        }
    }
}

fn assert_replay_parity(native: &[Example], replay: &[Example]) {
    assert_eq!(native.len(), replay.len());
    for (a, b) in native.iter().zip(replay) {
        assert_eq!(a.group, b.group);
        assert_eq!(
            (a.previous2, a.previous, a.target),
            (b.previous2, b.previous, b.target)
        );
        assert_eq!(a.original_p.to_bits(), b.original_p.to_bits());
        assert_eq!(
            a.feature.map(|row| row.map(f32::to_bits)),
            b.feature.map(|row| row.map(f32::to_bits))
        );
    }
}

fn crossed_routes(model: &Model, bytes: &[u8]) -> [Vec<Example>; 4] {
    let streaming = examples(model, bytes, false);
    let reset = examples(model, bytes, true);
    let streaming_streaming = extract_examples(model, bytes, false, Some(&streaming), true);
    let reset_reset = extract_examples(model, bytes, true, Some(&reset), true);
    assert_replay_parity(&streaming, &streaming_streaming);
    assert_replay_parity(&reset, &reset_reset);
    let reset_streaming = extract_examples(model, bytes, true, Some(&streaming), false);
    let streaming_reset = extract_examples(model, bytes, false, Some(&reset), false);
    [
        streaming_streaming,
        reset_streaming,
        streaming_reset,
        reset_reset,
    ]
}

#[test]
#[ignore = "matched frozen routing replay; requires SYNTHERA_PROBE_DIR"]
fn replay_ordered_groups_probe() {
    let root = env::var_os("SYNTHERA_PROBE_DIR").expect("probe input directory");
    let root = Path::new(&root);
    let (fit, heldouts) = probe_inputs(root);
    let reference = RefCounts::new(&fit);
    let residual = env::var_os("SYNTHERA_PROBE_BIGRAM").is_some();
    let baseline = if residual { 3 } else { 2 };
    let exact_reference = residual.then(|| Probe::with_prior(&reference, true));
    let arm_names = [
        "stream-stream",
        "reset-stream",
        "stream-reset",
        "reset-reset",
    ];
    for seed in [73, 101, 199] {
        let model = Model::load(&root.join(format!("{seed}.synthera"))).unwrap();
        assert_eq!(model.config.seed, seed);
        assert_eq!(model.trained_bytes, 524464);
        assert_eq!(model.routing_interval(), 32);
        let mut fitted = crossed_routes(&model, &fit);
        let rms = common_rms(&fitted[0], &fitted[3]);
        let heads: Vec<_> = fitted
            .iter_mut()
            .zip(arm_names)
            .map(|(es, name)| {
                normalize(es, &rms);
                let mut probe = Probe::with_prior(&reference, residual);
                let init = probe.scores(es);
                assert!((init[0] - init[baseline]).abs() < 0.00001);
                probe.fit(es, true);
                if residual {
                    println!(
                        "RESIDUAL_FIT,{seed},{name},{:.8},{:.8}",
                        init[baseline],
                        probe.scores(es)[0]
                    );
                }
                probe
            })
            .collect();
        for (heldout, bytes) in &heldouts {
            let streams = crossed_routes(&model, bytes);
            for ((name, mut es), probe) in arm_names.into_iter().zip(streams).zip(&heads) {
                normalize(&mut es, &rms);
                if let Some(p) = &exact_reference {
                    let init = p.scores(&es);
                    assert!((init[0] - init[3]).abs() < 0.00001);
                }
                let [probe, original, unigram, bigram] = probe.scores(&es);
                let tag = if residual {
                    "RESIDUAL_SCORE"
                } else {
                    "REPLAY_SCORE"
                };
                println!("{tag},{seed},{name},{heldout},{probe:.8},{original:.8},{unigram:.8},{bigram:.8}");
            }
        }
    }
}

#[test]
#[ignore = "development-selected residual benchmark; requires SYNTHERA_PROBE_DIR"]
fn monotone_bigram_residual_probe() {
    let root = env::var_os("SYNTHERA_PROBE_DIR").expect("probe input directory");
    let root = Path::new(&root);
    let (fit, heldouts) = probe_inputs(root);
    let dev = fs::read(root.join("shakespeare-3")).unwrap();
    assert_eq!(dev.len(), 16384);
    let reference = RefCounts::new(&fit);
    for seed in [73, 101, 199] {
        let model = Model::load(&root.join(format!("{seed}.synthera"))).unwrap();
        assert_eq!(model.config.seed, seed);
        assert_eq!(model.trained_bytes, 524464);
        assert_eq!(model.routing_interval(), 32);
        let mut fitted = crossed_routes(&model, &fit);
        let rms = common_rms(&fitted[0], &fitted[3]);
        let mut development = crossed_routes(&model, &dev);
        let heads: Vec<_> = ["stream-stream", "reset-stream"]
            .into_iter()
            .zip(fitted.iter_mut().zip(&mut development))
            .map(|(name, (fit, dev))| {
                normalize(fit, &rms);
                normalize(dev, &rms);
                let mut probe = Probe::with_prior(&reference, true);
                let init = probe.scores(fit);
                assert!((init[0] - init[3]).abs() < 0.00001);
                let init_dev = probe.scores(dev);
                assert!((init_dev[0] - init_dev[3]).abs() < 0.00001);
                let (step, history) = probe.fit_monotone(fit, dev);
                for (i, &[objective, dev, rate]) in history.iter().enumerate() {
                    println!("MONOTONE_PATH,{seed},{name},{i},{objective:.9},{dev:.9},{rate:.9}");
                }
                let score = probe.scores(fit)[0];
                println!(
                    "MONOTONE_SELECTED,{seed},{name},{step},{:.9},{score:.9}",
                    init[0]
                );
                (name, probe)
            })
            .collect();
        for (heldout, bytes) in &heldouts {
            for ((name, probe), mut es) in heads.iter().zip(crossed_routes(&model, bytes)) {
                normalize(&mut es, &rms);
                let [probe, _, _, bigram] = probe.scores(&es);
                println!("MONOTONE_SCORE,{seed},{name},{heldout},{probe:.9},{bigram:.9}");
            }
        }
    }
}

#[test]
#[ignore = "trigram-offset comparison on fresh excerpts; requires SYNTHERA_PROBE_DIR"]
fn fresh_trigram_residual_probe() {
    let root = env::var_os("SYNTHERA_PROBE_DIR").expect("probe input directory");
    let root = Path::new(&root);
    let fit = fs::read(root.join("fit")).unwrap();
    assert_eq!(fit.len(), 32779);
    let block = |name: &str| {
        let bytes = fs::read(root.join(name)).unwrap();
        assert_eq!(bytes.len(), 16384);
        bytes
    };
    let dev = block("shakespeare-3");
    let reference = RefCounts::new(&fit);
    let trigram = TriCounts::new(&fit);
    let prior = trigram.prior(&reference);
    for seed in [73, 101, 199] {
        let model = Model::load(&root.join(format!("{seed}.synthera"))).unwrap();
        assert_eq!(model.config.seed, seed);
        assert_eq!(model.trained_bytes, 524464);
        assert_eq!(model.routing_interval(), 32);
        let mut fitted = crossed_routes(&model, &fit);
        let rms = common_rms(&fitted[0], &fitted[3]);
        let mut development = crossed_routes(&model, &dev);
        let heads: Vec<_> = ["stream", "reset"]
            .into_iter()
            .zip(fitted.iter_mut().zip(&mut development))
            .map(|(name, (fit, dev))| {
                normalize(fit, &rms);
                normalize(dev, &rms);
                let mut probes = [Probe::with_prior(&reference, true), Probe::with_trigram(&reference, &prior)];
                for (offset, probe) in ["bigram", "trigram"].into_iter().zip(&mut probes) {
                    let baseline = |es: &[Example]| if offset == "bigram" {probe.scores(es)[3]} else {trigram.bpb(&reference, es)};
                    let fit_baseline = baseline(fit);
                    assert!((probe.scores(fit)[0] - fit_baseline).abs() < 1e-5);
                    assert!((probe.scores(dev)[0] - baseline(dev)).abs() < 1e-5);
                    let (step, history) = probe.fit_monotone(fit, dev);
                    let score = probe.scores(fit)[0];
                    println!("TRIGRAM_SELECTED,{seed},{name},{offset},{step},{fit_baseline:.9},{score:.9},{:.9},{:.9}", history[0][1], history[step][1]);
                }
                (name, probes)
            })
            .collect();
        let zero = Probe::with_trigram(&reference, &prior);
        for heldout in ["shakespeare-27", "shakespeare-59", "austen-15", "austen-32"] {
            for ((name, probes), mut es) in
                heads.iter().zip(crossed_routes(&model, &block(heldout)))
            {
                normalize(&mut es, &rms);
                let trigram_score = trigram.bpb(&reference, &es);
                assert!((zero.scores(&es)[0] - trigram_score).abs() < 1e-5);
                let [bigram_residual, _, _, bigram_score] = probes[0].scores(&es);
                let trigram_residual = probes[1].scores(&es)[0];
                println!("TRIGRAM_SCORE,{seed},{name},{heldout},{bigram_score:.9},{bigram_residual:.9},{trigram_score:.9},{trigram_residual:.9}");
            }
        }
    }
}

#[test]
fn trigram_offset_uses_exact_backoff_and_normalizes() {
    let fit = [0, 1, 2, 0, 1, 2, 0, 1, 3];
    let reference = RefCounts::new(&fit);
    let trigram = TriCounts::new(&fit);
    let row = trigram.prior(&reference);
    let mut probe = Probe::with_trigram(&reference, &row);
    assert_eq!(
        trigram.probability(&reference, (0, 1), 2),
        (2.0 + 16.0 * reference.bigram_probability(1, 2)) / 19.0
    );
    // Observed pair, unseen pair, one-byte history and excerpt start.
    for (a, b) in [(0, 1), (1, 0), (START, 1), (START, START)] {
        let e = Example {
            group: [0, 1],
            feature: [[0.5; WIDTH]; ACTIVE],
            previous: b,
            previous2: a,
            target: 2,
            original_p: 0.1,
        };
        let mut p = [0.0; VOCAB];
        probe.weights.fill(0.0);
        probe.distribution(&e, &mut p);
        for (i, &c) in reference.classes.iter().enumerate() {
            assert!((f64::from(p[i]) - trigram.probability(&reference, (a, b), c)).abs() < 1e-6);
        }
        assert!(
            (probe.mean_loss(std::slice::from_ref(&e)) / std::f64::consts::LN_2
                - trigram.bpb(&reference, std::slice::from_ref(&e)))
            .abs()
                < 1e-6
        );
        probe.weights[0] = 0.5;
        let log_z = probe.distribution(&e, &mut p);
        let mass = p[..reference.classes.len()].iter().sum::<f32>()
            + probe.context_row(&e).missing_mass * (-log_z).exp();
        assert!((mass - 1.0).abs() < 1e-6);
    }
}

#[test]
fn monotone_residual_keeps_zero_when_fit_does_not_generalize() {
    let reference = RefCounts::new(&[0, 1].repeat(32));
    let example = |target| Example {
        group: [0, 1],
        feature: [[0.125; WIDTH]; ACTIVE],
        previous: START,
        previous2: START,
        target,
        original_p: 0.5,
    };
    let fit = [example(0)];
    let mut probe = Probe::with_prior(&reference, true);
    let initial = probe.mean_loss(&fit);
    let (step, history) = probe.fit_monotone(&fit, &[example(1)]);
    assert_eq!(step, 0);
    assert!(history.len() > 1);
    assert!(history.windows(2).all(|w| w[1][0] < w[0][0]));
    assert_eq!(probe.mean_loss(&fit), initial);

    let (step, history) = probe.fit_monotone(&fit, &fit);
    assert!(step > 0);
    assert!(history.iter().all(|row| history[step][1] <= row[1] + 1e-7));
    assert_eq!(
        probe.mean_loss(&fit) / std::f64::consts::LN_2,
        history[step][1]
    );
    assert!(probe.mean_loss(&fit) < initial);
}

#[test]
fn replay_matches_own_routes_and_uses_crossed_order() {
    let model = Model::new(super::Config {
        groups: GROUPS,
        width: WIDTH,
        active: ACTIVE,
        chunk: 32,
        seed: 73,
    })
    .unwrap();
    let bytes: Vec<_> = (0..512).map(|i| (i % 53) as u8).collect();
    let [full, reset_full, full_reset, reset] = crossed_routes(&model, &bytes);
    assert!(full.iter().zip(&reset).any(|(a, b)| a.group != b.group));
    for (a, b) in full
        .iter()
        .zip(&reset_full)
        .chain(reset.iter().zip(&full_reset))
    {
        assert_eq!(a.group, b.group);
    }
}

#[test]
fn probe_learns_a_simple_feature_with_unobserved_classes() {
    let reference = RefCounts::new(b"aabb");
    let mut features = Vec::new();
    for i in 0..256 {
        let mut x = [[0.0; WIDTH]; ACTIVE];
        x[0][0] = if i % 2 == 0 { 1.0 } else { -1.0 };
        features.push(Example {
            group: [0, 1],
            feature: x,
            previous: START,
            previous2: START,
            target: if i % 2 == 0 { b'a' } else { b'b' },
            original_p: 1.0 / VOCAB as f32,
        });
    }
    let mut p = Probe::new(&reference);
    let initial = p.scores(&features)[0];
    p.fit(&features, true);
    assert!(p.scores(&features)[0] + 0.25 < initial);
    features[0].target = b'c';
    assert!(p.scores(&features[..1])[0].is_finite());
}

#[test]
fn bigram_probe_starts_at_reference_and_preserves_total_mass() {
    let reference = RefCounts::new(b"aabbaaabba");
    let mut probe = Probe::with_prior(&reference, true);
    let mut e = Example {
        group: [0, 1],
        feature: [[0.25; WIDTH]; ACTIVE],
        previous: START,
        previous2: START,
        target: b'a',
        original_p: 1.0 / VOCAB as f32,
    };
    let mut p = [0.0; VOCAB];
    for trained in [false, true] {
        if trained {
            probe.fit(std::slice::from_ref(&e), true);
        }
        for previous in [START, b'a'.into(), b'c'.into()] {
            e.previous = previous;
            let log_z = probe.distribution(&e, &mut p);
            let fixed = probe.prior_row(previous);
            let mut sum = 0.0;
            for target in 0..VOCAB {
                let prob = match reference.classes.binary_search(&target) {
                    Ok(y) => p[y],
                    Err(_) => (fixed.logp[target] - log_z).exp(),
                };
                sum += f64::from(prob);
                if !trained {
                    let expected = reference.bigram_probability(previous, target);
                    assert!((f64::from(prob) - expected).abs() < 0.000001);
                }
            }
            assert!((sum - 1.0).abs() < 0.000001);
        }
    }
}

#[path = "frozen_probe/context_horizon.rs"]
mod context_horizon;
