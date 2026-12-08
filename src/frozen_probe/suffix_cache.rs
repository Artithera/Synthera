//! Test-only, bounded prequential lookup on literal byte suffixes.
use super::*;
use crate::train::Metrics;
use std::{collections::VecDeque, mem::size_of};

const MAX_ORDER: usize = 16;
const CACHE_CAPACITY: usize = 4096;
const PRIOR_MASS: f64 = 4.0;

struct Entry<const N: usize = MAX_ORDER> {
    key: [u8; N],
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

type Counts = ([u32; VOCAB], u32);

fn shared_counts(cache: &Cache, history: u128) -> (Counts, Counts) {
    let key = cache.key(history);
    let (mut short, mut long) = (([0; VOCAB], 0), ([0; VOCAB], 0));
    for row in &cache.ring {
        if row.key[..2] == key[..2] {
            let y = row.target as usize;
            short.0[y] += 1;
            short.1 += 1;
            if row.key == key {
                long.0[y] += 1;
                long.1 += 1;
            }
        }
    }
    (short, long)
}

fn backoff_counts<'a>(short: &'a Counts, long: &'a Counts) -> &'a Counts {
    if long.1 > 0 {
        long
    } else {
        short
    }
}

#[test]
fn shared_suffix_counts_match_separate_rings_with_rollover() {
    let capacity = 3;
    let (mut short, mut long) = (Cache::new(2, capacity), Cache::new(8, capacity));
    let a = u64::from_be_bytes(*b"aaaaaaXY") as u128;
    let b = u64::from_be_bytes(*b"bbbbbbXY") as u128;
    let c = u64::from_be_bytes(*b"ccccccYZ") as u128;
    let input = [(a, b'0'), (b, b'1'), (b, b'2'), (c, b'3'), (c, b'4')];
    for (history, target) in input {
        for query in [a, b, c] {
            let (s, l) = shared_counts(&long, query);
            assert_eq!(s, short.counts(query));
            assert_eq!(l, long.counts(query));
            let selected = backoff_counts(&s, &l);
            assert_eq!(*selected, if l.1 > 0 { l } else { s });
        }
        short.observe(history, target);
        long.observe(history, target);
    }
    let (s, l) = shared_counts(&long, a);
    assert_eq!(
        (s.1, l.1, backoff_counts(&s, &l).0[b'2' as usize]),
        (1, 0, 1)
    );
    let (s, l) = shared_counts(&long, c);
    assert_eq!((s.1, l.1, backoff_counts(&s, &l).1), (2, 2, 2));
}

#[test]
#[ignore = "pinned held-out suffix backoff; requires SYNTHERA_HORIZON_DIR"]
fn heldout_shared_suffix_backoff() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let fit = backoff_fit(root);
    let fit_counts = RefCounts::new(&fit);
    let prior_counts = TriCounts::new(&fit);
    for (name, len, sha) in BACKOFF_TEST {
        let bytes = checked_input(root, name, len, sha);
        let mut cache = Cache::new(8, CACHE_CAPACITY);
        let payload_bytes = cache.ring.capacity() * size_of::<Entry>();
        assert_eq!(payload_bytes, 68 * 1024);
        let mut all: [Metrics; 4] = std::array::from_fn(|_| Metrics::default());
        let mut coverage = [0_u64; 3]; // neither, short-only, long
        let (mut previous, mut input, mut history) = (START, START, 0_u128);
        for (index, target) in bytes.into_iter().enumerate() {
            let prior = std::array::from_fn(|y| {
                prior_counts.probability(&fit_counts, (previous, input), y)
            });
            let (short, long) = shared_counts(&cache, history);
            coverage[usize::from(short.1 > 0) + usize::from(long.1 > 0)] += 1;
            let arm = [
                prior.map(|v| v as f32),
                distribution(&prior, &short),
                distribution(&prior, &long),
                distribution(&prior, backoff_counts(&short, &long)),
            ];
            for (metrics, prediction) in all.iter_mut().zip(&arm) {
                metrics.record(prediction, target);
            }
            if index >= MAX_ORDER {
                cache.observe(history, target);
            }
            history = (history << 8) | u128::from(target);
            (previous, input) = (input, target.into());
        }
        assert_eq!(coverage.iter().sum::<u64>(), len as u64);
        for (label, metric) in ["frozen", "short", "long", "backoff"].into_iter().zip(all) {
            println!(
                "SUFFIX_BACKOFF,{name},{label},{len},{payload_bytes},{},{},{},{:.9},{:.9}",
                coverage[0],
                coverage[1],
                coverage[2],
                metric.bits_per_byte(),
                metric.accuracy()
            );
        }
    }
}

fn backoff_fit(root: &Path) -> Vec<u8> {
    checked_input(
        root,
        "fit",
        32768,
        "6fc6a081973e8c62b32cfb1e126924f76629733f7592d9db0b4f69130e29b63b",
    )
}

const BACKOFF_TEST: [(&str, usize, &str); 3] = [
    (
        "online_tail",
        16384,
        "9f3ef05bd0a350c6e412f9b9ca7779fdc4fed64006b7b86ab5d71459fed15e5c",
    ),
    (
        "cross_tail",
        7788,
        "7bd313a5f70b2b1521ac53c47dc7acfe1d4405168e350e74ea9613fd1624142d",
    ),
    (
        "readme",
        8192,
        "5e1db82fdd63d6de05319e53e95521b88288709cea047653ef555012ef86c4b8",
    ),
];

#[path = "suffix_index.rs"]
mod suffix_index;
