//! Test-only, bounded prequential lookup on literal byte suffixes.
use super::*;
use crate::train::Metrics;
use std::{collections::VecDeque, mem::size_of};

const MAX_ORDER: usize = 16;
const CACHE_CAPACITY: usize = 4096;
const PRIOR_MASS: f64 = 4.0;

struct Entry {
    key: [u8; MAX_ORDER],
    target: u8,
}

struct Cache {
    mask: u128,
    capacity: usize,
    ring: VecDeque<Entry>,
}

impl Cache {
    fn new(order: usize, capacity: usize) -> Self {
        assert!((1..=MAX_ORDER).contains(&order) && capacity > 0);
        Self {
            mask: u128::MAX >> (8 * (MAX_ORDER - order)),
            capacity,
            ring: VecDeque::with_capacity(capacity),
        }
    }

    fn key(&self, history: u128) -> [u8; MAX_ORDER] {
        (history & self.mask).to_le_bytes()
    }

    fn counts(&self, history: u128) -> ([u32; VOCAB], u32) {
        let key = self.key(history);
        let mut counts = [0; VOCAB];
        let mut hits = 0;
        for row in &self.ring {
            if row.key == key {
                counts[row.target as usize] += 1;
                hits += 1;
            }
        }
        (counts, hits)
    }

    fn observe(&mut self, history: u128, target: u8) {
        if self.ring.len() == self.capacity {
            self.ring.pop_front();
        }
        self.ring.push_back(Entry {
            key: self.key(history),
            target,
        });
    }
}

fn distribution(prior: &[f64; VOCAB], (counts, total): &([u32; VOCAB], u32)) -> [f32; VOCAB] {
    if *total == 0 {
        return prior.map(|p| p as f32);
    }
    let denom = PRIOR_MASS + f64::from(*total);
    std::array::from_fn(|y| ((PRIOR_MASS * prior[y] + f64::from(counts[y])) / denom) as f32)
}

#[derive(Default)]
struct ResultRow {
    all: Metrics,
    covered: u64,
    // On the same covered positions, evaluate frozen, 2-byte and own cache.
    paired: [f64; 3],
}

fn evaluate_caches(
    bytes: &[u8],
    fit: &RefCounts,
    trigram: &TriCounts,
) -> (Metrics, [ResultRow; 3], usize) {
    let mut frozen = Metrics::default();
    let mut results: [ResultRow; 3] = std::array::from_fn(|_| ResultRow::default());
    let mut caches = [2, 8, 16].map(|order| Cache::new(order, CACHE_CAPACITY));
    let slots = caches[0].ring.capacity();
    assert!(caches.iter().all(|cache| cache.ring.capacity() == slots));
    let storage = slots * size_of::<Entry>();

    let mut history = 0_u128;
    let (mut previous, mut input) = (START, START);
    for (index, &target) in bytes.iter().enumerate() {
        let prior = std::array::from_fn(|y| trigram.probability(fit, (previous, input), y));
        let p = prior.map(|v| v as f32);
        let counts = caches.each_ref().map(|cache| cache.counts(history));
        assert!(counts[0].1 >= counts[1].1 && counts[1].1 >= counts[2].1);
        let predictions = counts.each_ref().map(|c| distribution(&prior, c));
        frozen.record(&p, target);
        let y = target as usize;
        for (i, result) in results.iter_mut().enumerate() {
            result.all.record(&predictions[i], target);
            if counts[i].1 != 0 {
                result.covered += 1;
                let probabilities = [p[y], predictions[0][y], predictions[i][y]];
                for (bits, prob) in result.paired.iter_mut().zip(probabilities) {
                    *bits -= f64::from(prob).log2();
                }
            }
        }

        // All arms record the exact same eligible positions. A prediction
        // must be complete before its target can enter any cache.
        if index >= MAX_ORDER {
            for cache in &mut caches {
                cache.observe(history, target);
            }
        }
        history = (history << 8) | u128::from(target);
        previous = input;
        input = target.into();
    }
    (frozen, results, storage)
}

#[test]
fn longer_suffix_distinguishes_short_alias_and_evicts_fifo() {
    let mut short = Cache::new(2, 2);
    let mut long = Cache::new(16, 2);
    let a = u128::from_be_bytes(*b"aaaaaaaaaaaaaaXY");
    let b = u128::from_be_bytes(*b"baaaaaaaaaaaaaXY");
    for cache in [&mut short, &mut long] {
        assert_eq!(cache.counts(a).1, 0);
        cache.observe(a, b'0');
    }
    assert_eq!(short.counts(b).0[b'0' as usize], 1);
    assert_eq!(long.counts(b).1, 0);
    long.observe(b, b'1');
    assert_eq!(long.counts(a).1, 1);
    long.observe(b, b'2');
    assert_eq!(long.counts(a).1, 0);
    let (counts, total) = long.counts(b);
    assert_eq!(
        (total, counts[b'1' as usize], counts[b'2' as usize]),
        (2, 1, 1)
    );

    let prior = [1.0 / VOCAB as f64; VOCAB];
    let p = distribution(&prior, &(counts, total));
    assert!((p.into_iter().map(f64::from).sum::<f64>() - 1.0).abs() < 1e-7);
    assert!(p[b'1' as usize] > p[b'0' as usize]);
}

#[test]
fn prequential_caches_cannot_hit_before_an_eligible_answer_is_observed() {
    let fit = RefCounts::new(b"abc");
    let trigram = TriCounts::new(b"abc");
    let (frozen, arms, _) = evaluate_caches(&[b'a'; MAX_ORDER + 1], &fit, &trigram);
    for arm in &arms {
        assert_eq!(arm.covered, 0);
        assert_eq!(
            arm.all.negative_log_likelihood,
            frozen.negative_log_likelihood
        );
    }
    let (_, arms, allocated) = evaluate_caches(&[b'a'; MAX_ORDER + 2], &fit, &trigram);
    assert!(arms.iter().all(|arm| arm.covered == 1));
    assert_eq!(allocated, CACHE_CAPACITY * (MAX_ORDER + 1));
}

#[test]
#[ignore = "pinned held-out literal suffix lookup; requires SYNTHERA_HORIZON_DIR"]
fn heldout_bounded_suffix_lookup() {
    let PinnedCorpus {
        fit_path,
        fit,
        test,
    } = pinned_corpus();
    let cross = checked_input(
        fit_path.parent().unwrap(),
        "cross",
        16_384,
        "3844ad67cae45b48caa6a813ad7747b2a99dca38bbef9ee9f9b9369bef90522d",
    );
    let reference = RefCounts::new(&fit);
    let trigram = TriCounts::new(&fit);
    for (name, bytes) in test.into_iter().chain([("cross", cross)]) {
        let (frozen, arms, allocated) = evaluate_caches(&bytes, &reference, &trigram);
        for (order, arm) in [2, 8, 16].into_iter().zip(arms) {
            assert_eq!(arm.all.bytes, bytes.len() as u64);
            let [prior_hit, short_hit, own_hit] = arm.paired.map(|nll| nll / arm.covered as f64);
            println!("SUFFIX_CACHE,{name},{order},{},{allocated},{},{:.9},{:.9},{:.9},{:.9},{prior_hit:.9},{short_hit:.9},{own_hit:.9}",
                arm.all.bytes,
                arm.covered,
                frozen.bits_per_byte(),
                arm.all.bits_per_byte(),
                frozen.accuracy(),
                arm.all.accuracy(),
            );
        }
    }
}
