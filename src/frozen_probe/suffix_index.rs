//! Test-only bucket index for the existing literal suffix backoff predictor.
use super::*;
use std::{hint::black_box, time::Instant};

const BUCKETS: usize = 4096;
const NIL: u16 = u16::MAX;

struct Bucket {
    first: u16,
    last: u16,
}

struct BucketCache<const N: usize> {
    rows: Vec<Entry<N>>,
    link: Vec<u16>,
    buckets: Vec<Bucket>,
    next_slot: usize,
}

fn bucket(short: u16) -> usize {
    (u32::from(short).wrapping_mul(0x9e37_79b1) >> 20) as usize
}

fn key8<const N: usize>(history: u128) -> [u8; N] {
    u128::from(history as u64).to_le_bytes()[..N]
        .try_into()
        .unwrap()
}

fn short_key(key: &[u8]) -> u16 {
    u16::from_le_bytes([key[0], key[1]])
}

impl<const N: usize> BucketCache<N> {
    fn new(capacity: usize) -> Self {
        assert!(matches!(N, 8 | MAX_ORDER) && capacity > 0 && capacity <= usize::from(NIL));
        Self {
            rows: Vec::with_capacity(capacity),
            link: vec![NIL; capacity],
            buckets: (0..BUCKETS)
                .map(|_| Bucket {
                    first: NIL,
                    last: NIL,
                })
                .collect(),
            next_slot: 0,
        }
    }

    fn counts(&self, history: u128) -> (Counts, Counts) {
        let key = key8::<N>(history);
        let short_key = short_key(&key);
        let (mut short, mut long) = (([0; VOCAB], 0), ([0; VOCAB], 0));
        let mut slot = self.buckets[bucket(short_key)].first;
        while slot != NIL {
            let row = &self.rows[usize::from(slot)];
            if row.key[..2] == key[..2] {
                let y = row.target as usize;
                short.0[y] += 1;
                short.1 += 1;
                if row.key == key {
                    long.0[y] += 1;
                    long.1 += 1;
                }
            }
            slot = self.link[usize::from(slot)];
        }
        (short, long)
    }

    fn observe(&mut self, history: u128, target: u8) {
        let i = self.next_slot;
        let slot = i as u16;
        let row = Entry {
            key: key8(history),
            target,
        };
        let dest = bucket(short_key(&row.key));
        if i < self.rows.len() {
            // Buckets and the observation ring are both oldest-first, so the
            // ring's oldest row is also first in its bucket.
            let old = &mut self.buckets[bucket(short_key(&self.rows[i].key))];
            debug_assert_eq!(old.first, slot);
            old.first = self.link[i];
            if old.first == NIL {
                old.last = NIL;
            }
            self.rows[i] = row;
        } else {
            self.rows.push(row);
        }
        self.link[i] = NIL;
        let new = &mut self.buckets[dest];
        if new.last == NIL {
            new.first = slot;
        } else {
            self.link[usize::from(new.last)] = slot;
        }
        new.last = slot;
        self.next_slot = (i + 1) % self.link.len();
    }

    fn payload_bytes(&self) -> usize {
        self.rows.capacity() * size_of::<Entry<N>>()
            + self.link.capacity() * size_of::<u16>()
            + self.buckets.capacity() * size_of::<Bucket>()
    }
}

struct PackedScan {
    ring: VecDeque<Entry<8>>,
    capacity: usize,
}

impl PackedScan {
    fn new(capacity: usize) -> Self {
        Self {
            ring: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    fn counts(&self, history: u128) -> (Counts, Counts) {
        let key = key8::<8>(history);
        let (mut short, mut long) = (([0; VOCAB], 0), ([0; VOCAB], 0));
        for row in &self.ring {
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

    fn observe(&mut self, history: u128, target: u8) {
        if self.ring.len() == self.capacity {
            self.ring.pop_front();
        }
        self.ring.push_back(Entry {
            key: key8(history),
            target,
        });
    }
}

struct Controls {
    scan: Cache,
    packed_scan: PackedScan,
    index: BucketCache<MAX_ORDER>,
    packed_index: BucketCache<8>,
}

impl Controls {
    fn new(capacity: usize) -> Self {
        Self {
            scan: Cache::new(8, capacity),
            packed_scan: PackedScan::new(capacity),
            index: BucketCache::new(capacity),
            packed_index: BucketCache::new(capacity),
        }
    }

    fn assert_histograms(&self, history: u128, position: usize) {
        let expected = shared_counts(&self.scan, history);
        assert_eq!(
            self.index.counts(history),
            expected,
            "wide index byte {position}"
        );
        assert_eq!(
            self.packed_scan.counts(history),
            expected,
            "compact scan byte {position}"
        );
        assert_eq!(
            self.packed_index.counts(history),
            expected,
            "compact index byte {position}"
        );
    }

    fn observe(&mut self, history: u128, target: u8) {
        self.scan.observe(history, target);
        self.packed_scan.observe(history, target);
        self.index.observe(history, target);
        self.packed_index.observe(history, target);
    }

    fn payload_bytes(&self) -> [usize; 4] {
        [
            self.scan.ring.capacity() * size_of::<Entry>(),
            self.index.payload_bytes(),
            self.packed_scan.ring.capacity() * size_of::<Entry<8>>(),
            self.packed_index.payload_bytes(),
        ]
    }
}

#[test]
fn bucket_suffix_cache_filters_collisions_and_preserves_fifo() {
    let collision = (1..=u16::MAX).find(|&s| bucket(s) == bucket(0)).unwrap();
    let keys = [0, u128::from(collision), 1 << 16, 1, 1 << 64];
    for cap in [1, 2, 4, 9] {
        let mut controls = Controls::new(cap);
        for i in 0..200 {
            for &key in &keys {
                controls.assert_histograms(key, i);
            }
            let history = keys[(i * 7 + i / 4) % keys.len()];
            controls.observe(history, i as u8);
        }
    }
    assert_eq!(size_of::<Entry<8>>(), 9);
}

fn assert_trace(bytes: &[u8]) {
    let mut controls = Controls::new(CACHE_CAPACITY);
    let mut history = 0;
    for (i, &target) in bytes.iter().enumerate() {
        controls.assert_histograms(history, i);
        if i >= MAX_ORDER {
            controls.observe(history, target);
        }
        history = (history << 8) | u128::from(target);
    }
}

fn score_path<C>(
    mut cache: C,
    bytes: &[u8],
    fit: &RefCounts,
    trigram: &TriCounts,
    counts: impl Fn(&C, u128) -> (Counts, Counts),
    observe: impl Fn(&mut C, u128, u8),
) -> (u128, Metrics) {
    let mut metrics = Metrics::default();
    let (mut previous, mut input, mut history) = (START, START, 0_u128);
    let start = Instant::now();
    for (i, &target) in bytes.iter().enumerate() {
        let prior = std::array::from_fn(|y| trigram.probability(fit, (previous, input), y));
        let (short, long) = counts(&cache, history);
        metrics.record(&distribution(&prior, backoff_counts(&short, &long)), target);
        if i >= MAX_ORDER {
            observe(&mut cache, history, target);
        }
        history = (history << 8) | u128::from(target);
        (previous, input) = (input, target.into());
    }
    (start.elapsed().as_nanos(), black_box(metrics))
}

#[test]
#[ignore = "pinned suffix-index timing; requires SYNTHERA_HORIZON_DIR"]
fn heldout_exact_suffix_index() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let fit = backoff_fit(root);
    let reference = RefCounts::new(&fit);
    let prior = TriCounts::new(&fit);
    const REPS: usize = 8;
    const LABELS: [&str; 4] = ["wide_scan", "wide_index", "compact_scan", "compact_index"];
    // Each arm appears twice in every order position across measured passes.
    const ORDER: [[usize; 4]; 4] = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];
    for (name, len, sha) in BACKOFF_TEST {
        let bytes = checked_input(root, name, len, sha);
        assert_trace(&bytes);
        let payload = Controls::new(CACHE_CAPACITY).payload_bytes();
        assert_eq!(payload, [68, 92, 36, 60].map(|kib| kib * 1024));
        let measure = |arm| match arm {
            0 => score_path(
                Cache::new(8, CACHE_CAPACITY),
                &bytes,
                &reference,
                &prior,
                shared_counts,
                Cache::observe,
            ),
            1 => score_path(
                BucketCache::<MAX_ORDER>::new(CACHE_CAPACITY),
                &bytes,
                &reference,
                &prior,
                BucketCache::counts,
                BucketCache::observe,
            ),
            2 => score_path(
                PackedScan::new(CACHE_CAPACITY),
                &bytes,
                &reference,
                &prior,
                PackedScan::counts,
                PackedScan::observe,
            ),
            3 => score_path(
                BucketCache::<8>::new(CACHE_CAPACITY),
                &bytes,
                &reference,
                &prior,
                BucketCache::counts,
                BucketCache::observe,
            ),
            _ => unreachable!(),
        };
        let mut elapsed = [[0; REPS]; 4];
        let mut reference_score = None;
        for i in 0..=REPS {
            for arm in ORDER[i % ORDER.len()] {
                let (ns, score) = measure(arm);
                assert_eq!(score.bytes, len as u64);
                let outcome = (score.negative_log_likelihood, score.accuracy());
                assert_eq!(outcome, *reference_score.get_or_insert(outcome));
                if i == 0 {
                    println!(
                        "PACKED_SCORE,{name},{},{len},{},{:.9},{:.9}",
                        LABELS[arm],
                        payload[arm],
                        score.bits_per_byte(),
                        score.accuracy()
                    );
                } else {
                    elapsed[arm][i - 1] = ns;
                }
            }
        }
        for (arm, mut ns) in elapsed.into_iter().enumerate() {
            ns.sort_unstable();
            let median = (ns[REPS / 2 - 1] + ns[REPS / 2]) / 2;
            println!(
                "PACKED_TIME,{name},{},{REPS},{median},{},{}",
                LABELS[arm],
                ns[0],
                ns[REPS - 1],
            );
        }
    }
}

const TRANSFER_TEST: [(&str, &str); 3] = [
    (
        "model_rs",
        "ff73d18e5cb42c54fcae46824428a20e6ca0a74c75a6ab49ed3c36a8585f01a5",
    ),
    (
        "train_rs",
        "2ddfa0691f8fea05b0cffe52d4fc555beea8dd3193b9a9b61de6e7db98189380",
    ),
    (
        "online_third",
        "03656589acbf4f4ac1369698341d1cf0edf5e92022bc0e8d9489ba94f0dae627",
    ),
];

#[test]
#[ignore = "pinned unseen Rust/prose excerpts; requires SYNTHERA_HORIZON_DIR"]
fn heldout_suffix_backoff_source_transfer() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let fit = backoff_fit(root);
    let reference = RefCounts::new(&fit);
    let trigram = TriCounts::new(&fit);
    for (name, sha) in TRANSFER_TEST {
        let bytes = checked_input(root, name, 16_384, sha);
        assert_trace(&bytes);
        let mut cache = BucketCache::<8>::new(CACHE_CAPACITY);
        assert_eq!(cache.payload_bytes(), 60 * 1024);
        let mut all: [Metrics; 4] = std::array::from_fn(|_| Metrics::default());
        let mut tranches: [[Metrics; 4]; 3] =
            std::array::from_fn(|_| std::array::from_fn(|_| Metrics::default()));
        let (mut previous, mut input, mut history) = (START, START, 0_u128);
        for (i, &target) in bytes.iter().enumerate() {
            let prior =
                std::array::from_fn(|y| trigram.probability(&reference, (previous, input), y));
            let (short, long) = cache.counts(history);
            let tranche = usize::from(short.1 > 0) + usize::from(long.1 > 0);
            let arms = [
                prior.map(|p| p as f32),
                distribution(&prior, &short),
                distribution(&prior, &long),
                distribution(&prior, backoff_counts(&short, &long)),
            ];
            for (j, arm) in arms.iter().enumerate() {
                all[j].record(arm, target);
                tranches[tranche][j].record(arm, target);
            }
            if i >= MAX_ORDER {
                cache.observe(history, target);
            }
            history = (history << 8) | u128::from(target);
            (previous, input) = (input, target.into());
        }
        let labels = ["frozen", "short", "long", "backoff"];
        for (label, row) in labels.into_iter().zip(all) {
            assert_eq!(row.bytes, bytes.len() as u64);
            println!(
                "TRANSFER_SCORE,{name},{label},{},{:.9},{:.9}",
                row.bytes,
                row.bits_per_byte(),
                row.accuracy()
            );
        }
        for (label, row) in ["none", "short_only", "long"].into_iter().zip(tranches) {
            if row[0].bytes != 0 {
                let [frozen, short, long, backoff] = row.each_ref().map(|m| m.bits_per_byte());
                println!(
                    "TRANSFER_COVER,{name},{label},{},{frozen:.9},{short:.9},{long:.9},{backoff:.9}",
                    row[0].bytes
                );
            }
        }
    }
}

fn mix_distributions(short: &[f32; VOCAB], long: &[f32; VOCAB], long_weight: f64) -> [f32; VOCAB] {
    if long_weight == 0.0 {
        return *short;
    }
    std::array::from_fn(|y| {
        ((1.0 - long_weight) * f64::from(short[y]) + long_weight * f64::from(long[y])) as f32
    })
}

fn count_weight(long_count: u32) -> f64 {
    let n = f64::from(long_count);
    n / (n + PRIOR_MASS)
}

#[test]
fn long_match_mixing_shrinks_rare_matches_without_changing_no_hit() {
    let mut short = [0.0; VOCAB];
    let mut long = [0.0; VOCAB];
    short[0] = 1.0;
    long[1] = 1.0;
    assert_eq!(mix_distributions(&short, &long, count_weight(0)), short);
    let singleton = mix_distributions(&short, &long, count_weight(1));
    assert_eq!((singleton[0], singleton[1]), (0.8, 0.2));
    assert_eq!(singleton.iter().sum::<f32>(), 1.0);
    assert_eq!(count_weight(4), 0.5);
    assert!(count_weight(16) > count_weight(4));
}

const BLEND_TEST: [(&str, &str, usize, &str); 3] = [
    (
        "test",
        "model_second",
        16_384,
        "001a5ca8a6b8b7104a7ef601202b62c971f10c43651ff707bf77e5bd1cbd1896",
    ),
    (
        "test",
        "train_tail",
        11_348,
        "42b7e2cac5e32924d3f4297aa36a6d711b46904a22cd6ebbd13ca0369b5adc63",
    ),
    (
        "test",
        "architecture_fifth",
        16_384,
        "1bced0d2643e4c7b6654978c581ad96103fc94df8549c8d6b0ea8d9aca4f03f0",
    ),
];

#[test]
#[ignore = "pinned development and confirmation slices; requires SYNTHERA_HORIZON_DIR"]
fn heldout_suffix_count_interpolation() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let fit = backoff_fit(root);
    let reference = RefCounts::new(&fit);
    let trigram = TriCounts::new(&fit);
    let dev = TRANSFER_TEST.map(|(name, sha)| ("dev", name, 16_384, sha));
    let names = ["short", "hard", "half", "count"];
    for (split, name, len, sha) in dev.into_iter().chain(BLEND_TEST) {
        let bytes = checked_input(root, name, len, sha);
        if split == "test" {
            assert_trace(&bytes);
        }
        let mut cache = BucketCache::<8>::new(CACHE_CAPACITY);
        assert_eq!(cache.payload_bytes(), 60 * 1024);
        let mut total: [Metrics; 4] = std::array::from_fn(|_| Metrics::default());
        let mut hit_bins: [[Metrics; 4]; 5] =
            std::array::from_fn(|_| std::array::from_fn(|_| Metrics::default()));
        let (mut previous, mut input, mut history) = (START, START, 0_u128);
        for (i, &target) in bytes.iter().enumerate() {
            let prior =
                std::array::from_fn(|y| trigram.probability(&reference, (previous, input), y));
            let (short, long) = cache.counts(history);
            let p_short = distribution(&prior, &short);
            let p_long = distribution(&prior, &long);
            let w_half = if long.1 == 0 { 0.0 } else { 0.5 };
            let p = [
                p_short,
                if long.1 == 0 { p_short } else { p_long },
                mix_distributions(&p_short, &p_long, w_half),
                mix_distributions(&p_short, &p_long, count_weight(long.1)),
            ];
            let bin = match long.1 {
                0 => 0,
                1 => 1,
                2..=3 => 2,
                4..=7 => 3,
                _ => 4,
            };
            for (j, arm) in p.iter().enumerate() {
                total[j].record(arm, target);
                hit_bins[bin][j].record(arm, target);
            }
            if i >= MAX_ORDER {
                cache.observe(history, target);
            }
            history = (history << 8) | u128::from(target);
            (previous, input) = (input, target.into());
        }
        for (label, m) in names.into_iter().zip(total) {
            assert_eq!(m.bytes, len as u64);
            println!(
                "BLEND_SCORE,{split},{name},{label},{len},{:.9},{:.9}",
                m.bits_per_byte(),
                m.accuracy()
            );
        }
        assert_eq!(hit_bins.iter().map(|b| b[0].bytes).sum::<u64>(), len as u64);
        for (label, bin) in ["0", "1", "2-3", "4-7", "8+"].into_iter().zip(hit_bins) {
            if bin[0].bytes > 0 {
                let [short, hard, half, count] = bin.each_ref().map(|m| m.bits_per_byte());
                println!(
                    "BLEND_BIN,{split},{name},{label},{},{short:.9},{hard:.9},{half:.9},{count:.9}",
                    bin[0].bytes
                );
            }
        }
    }
}

#[test]
#[ignore = "paired frozen-prior domain control; requires SYNTHERA_HORIZON_DIR"]
fn heldout_suffix_prior_domain_control() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let prose = backoff_fit(root);
    let rust = checked_input(
        root,
        "fit_rust",
        32_768,
        "d28858291b91747d79114e1140618e5073b9d797829e891ba50f00e76b25b903",
    );
    let dev = TRANSFER_TEST.map(|(name, sha)| ("dev", name, 16_384, sha));
    for (domain, corpus) in [("prose", prose), ("rust", rust)] {
        // Only one frozen table is resident at a time. Replay the same
        // causally ordered cache independently for each prior.
        let fit = RefCounts::new(&corpus);
        let trigram = TriCounts::new(&corpus);
        for (split, name, len, sha) in dev.into_iter().chain(BLEND_TEST) {
            let bytes = checked_input(root, name, len, sha);
            let mut cache = BucketCache::<8>::new(CACHE_CAPACITY);
            let mut score: [Metrics; 4] = std::array::from_fn(|_| Metrics::default());
            let [mut hard_single, mut half_single] = [Metrics::default(), Metrics::default()];
            let (mut previous, mut input, mut history) = (START, START, 0_u128);
            for (i, &target) in bytes.iter().enumerate() {
                let (short, long) = cache.counts(history);
                let prior =
                    std::array::from_fn(|y| trigram.probability(&fit, (previous, input), y));
                let p_short = distribution(&prior, &short);
                let p_long = distribution(&prior, &long);
                let (p_hard, p_half) = if long.1 == 0 {
                    (p_short, p_short)
                } else {
                    (p_long, mix_distributions(&p_short, &p_long, 0.5))
                };
                for (meter, p) in
                    score
                        .iter_mut()
                        .zip([prior.map(|value| value as f32), p_short, p_hard, p_half])
                {
                    meter.record(&p, target);
                }
                if long.1 == 1 {
                    hard_single.record(&p_hard, target);
                    half_single.record(&p_half, target);
                }
                if i >= MAX_ORDER {
                    cache.observe(history, target);
                }
                history = (history << 8) | u128::from(target);
                (previous, input) = (input, target.into());
            }
            for (label, meter) in ["frozen", "short", "hard", "half"].into_iter().zip(score) {
                assert_eq!(meter.bytes, len as u64);
                println!(
                    "PRIOR_SCORE,{split},{name},{domain},{label},{len},{:.9},{:.9}",
                    meter.bits_per_byte(),
                    meter.accuracy()
                );
            }
            println!(
                "PRIOR_SINGLE,{split},{name},{domain},{},{:.9},{:.9}",
                hard_single.bytes,
                hard_single.bits_per_byte(),
                half_single.bits_per_byte()
            );
        }
    }
}

const SELECTOR_BLOCK: usize = 4096;
const SELECTOR_ARMS: [&str; 5] = ["prose", "rust", "equal", "causal", "label"];

fn selector_weight(log_odds: f64) -> f64 {
    1.0 / (1.0 + (-log_odds).exp())
}

fn selector_update(log_odds: f64, prose: f64, rust: f64) -> f64 {
    // Discount the previous log odds with a 64-byte half-life. Limit
    // confidence to 99:1 so a stale expert cannot dominate indefinitely.
    let limit = 99.0_f64.ln();
    (log_odds * (-std::f64::consts::LN_2 / 64.0).exp() + (rust / prose).ln()).clamp(-limit, limit)
}

#[test]
fn selector_updates_only_future_predictions() {
    let neutral = selector_weight(0.0);
    assert_eq!(neutral, 0.5);
    let first = 0.25 * (1.0 - neutral) + 0.5 * neutral;
    assert_eq!(first, 0.375);
    let after = selector_update(0.0, 0.25, 0.5);
    assert!((selector_weight(after) - 2.0 / 3.0).abs() < 1e-12);
    assert!(selector_update(after, 0.5, 0.5) < after);
    assert!((selector_weight(selector_update(0.0, 1e-12, 1.0)) - 0.99).abs() < 1e-12);
}

// The probability of the actual target is sufficient for log loss; no top-1
// statistic can be recovered from these traces. History persists at each join.
fn selector_trace(reference: &RefCounts, trigram: &TriCounts, bytes: &[u8]) -> Vec<f64> {
    let (mut previous, mut input) = (START, START);
    bytes
        .iter()
        .map(|&target| {
            let p = trigram.probability(reference, (previous, input), usize::from(target));
            (previous, input) = (input, target.into());
            p
        })
        .collect()
}

#[test]
#[ignore = "pinned mixed-domain frozen-prior scoring; requires SYNTHERA_HORIZON_DIR"]
fn heldout_causal_prior_selector() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let rust = checked_input(
        root,
        "fit_rust",
        32_768,
        "d28858291b91747d79114e1140618e5073b9d797829e891ba50f00e76b25b903",
    );
    let prose = backoff_fit(root);
    let inputs = BLEND_TEST.map(|(_, name, len, sha)| checked_input(root, name, len, sha));
    let (_, online_sha) = TRANSFER_TEST[2];
    let online = checked_input(root, "online_third", 16_384, online_sha);
    let streams = [[0, 2, 1, 3], [3, 1, 2, 0]].map(|order| {
        let inputs = [&inputs[0], &inputs[1], &inputs[2], &online];
        let offset = usize::from(order[0] == 3) * SELECTOR_BLOCK;
        let bytes: Vec<_> = order
            .into_iter()
            .flat_map(|i| inputs[i][offset..offset + SELECTOR_BLOCK].iter().copied())
            .collect();
        (order, bytes)
    });
    let [prose_predictions, rust_predictions] = [prose, rust].map(|corpus| {
        let ref_counts = RefCounts::new(&corpus);
        let trigram = TriCounts::new(&corpus);
        println!(
            "SELECT_MEM,{},{},{}",
            std::mem::size_of::<RefCounts>(),
            std::mem::size_of::<TriCounts>(),
            trigram.0.len()
        );
        streams
            .each_ref()
            .map(|(_, bytes)| selector_trace(&ref_counts, &trigram, bytes))
    });
    for (j, (order, bytes)) in streams.iter().enumerate() {
        let mut odds = 0.0;
        let mut bins = [[0.0; 5]; 4];
        let mut counts = [0_u32; 4];
        for i in 0..bytes.len() {
            let block = i / SELECTOR_BLOCK;
            let pos = i % SELECTOR_BLOCK;
            let rust_block = order[block] < 2;
            let bin = if block == 0 {
                0
            } else if pos < 64 {
                1
            } else if pos < 256 {
                2
            } else {
                3
            };
            let (p, q) = (prose_predictions[j][i], rust_predictions[j][i]);
            let w = selector_weight(odds);
            for (total, probability) in bins[bin].iter_mut().zip([
                p,
                q,
                (p + q) * 0.5,
                p * (1.0 - w) + q * w,
                if rust_block { q } else { p },
            ]) {
                assert!(probability.is_finite() && probability > 0.0 && probability <= 1.0);
                *total -= probability.log2();
            }
            counts[bin] += 1;
            odds = selector_update(odds, p, q);
        }
        assert_eq!(counts, [4096, 192, 576, 11520]);
        for (k, arm) in SELECTOR_ARMS.into_iter().enumerate() {
            let overall = bins.iter().map(|loss| loss[k]).sum::<f64>() / bytes.len() as f64;
            let [initial, early, middle, late] =
                std::array::from_fn(|i| bins[i][k] / f64::from(counts[i]));
            println!(
                "SELECT_SCORE,{j},{arm},{overall:.9},{initial:.9},{early:.9},{middle:.9},{late:.9}"
            );
        }
    }
}

#[derive(Clone)]
struct CompactPriorRow {
    context: u16,
    total: u16,
    counts: [u16; VOCAB],
}

fn compact_history(previous: u8, input: u8) -> u16 {
    u16::from_be_bytes([previous, input])
}

fn fit_compact_rows(corpora: &[&[u8]], limit: usize) -> Vec<CompactPriorRow> {
    let mut rows = std::collections::BTreeMap::new();
    for corpus in corpora {
        for triple in corpus.windows(3) {
            let context = compact_history(triple[0], triple[1]);
            let row = rows.entry(context).or_insert(CompactPriorRow {
                context,
                total: 0,
                counts: [0; VOCAB],
            });
            row.total = row.total.checked_add(1).unwrap();
            let count = &mut row.counts[usize::from(triple[2])];
            *count = count.checked_add(1).unwrap();
        }
    }
    let mut ranked: Vec<_> = rows.into_values().collect();
    ranked.sort_unstable_by_key(|row| (std::cmp::Reverse(row.total), row.context));
    ranked.truncate(limit);
    ranked.sort_unstable_by_key(|row| row.context);
    ranked
}

fn compact_prior_p(
    rows: &[CompactPriorRow],
    marginal: &[f64; VOCAB],
    key: Option<u16>,
    target: u8,
) -> (f64, bool) {
    let target = usize::from(target);
    let backoff = marginal[target];
    let index = key.and_then(|context| rows.binary_search_by_key(&context, |row| row.context).ok());
    index.map_or((backoff, false), |i| {
        let row = &rows[i];
        let p = (f64::from(row.counts[target]) + 16.0 * backoff) / (f64::from(row.total) + 16.0);
        (p, true)
    })
}

#[test]
fn compact_prior_rows_normalize_and_never_join_fit_inputs() {
    let rows = fit_compact_rows(&[b"abcabc", b"abc"], 2);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].context, compact_history(b'a', b'b'));
    assert_eq!(rows[0].total, 3);
    assert_eq!(rows[1].context, compact_history(b'b', b'c'));
    assert_eq!(rows[1].total, 1);
    let marginal = [1.0 / VOCAB as f64; VOCAB];
    for key in [None, Some(rows[0].context), Some(0)] {
        let sum: f64 = (0..VOCAB)
            .map(|byte| {
                let (p, hit) = compact_prior_p(&rows, &marginal, key, byte as u8);
                assert_eq!(hit, key == Some(rows[0].context));
                p
            })
            .sum();
        assert!((sum - 1.0).abs() < 1e-12);
    }
}

const COMPACT_SOURCES: [(&str, &str); 4] = [
    (
        "prose_cross",
        "d971efd7d6bdc612f861ea11aa8e91d414f3b9b1d0153912d6c35fc0e20784b4",
    ),
    (
        "prose_cpu",
        "93aae152443d8c2a0aa7dbb098cc2adc287c2d74391f1dbcbd39d50b205e81d5",
    ),
    (
        "rust_cli",
        "70042dc8106e2cad40008e71fce7d3dba3a05aec57a810d35d6dd8bcabdd2853",
    ),
    (
        "rust_format",
        "f975f557bc27e21d0a76edb1510525789c59f5532314bcb43f51b28d50d80dce",
    ),
];

#[test]
#[ignore = "memory-matched prior probe; requires pinned SYNTHERA_HORIZON_DIR data"]
fn heldout_memory_matched_prior_mixture() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let prose = backoff_fit(root);
    let rust = checked_input(
        root,
        "fit_rust",
        32_768,
        "d28858291b91747d79114e1140618e5073b9d797829e891ba50f00e76b25b903",
    );
    let mut marginal = [1.0; VOCAB];
    for &byte in prose.iter().chain(&rust) {
        marginal[usize::from(byte)] += 1.0;
    }
    for count in &mut marginal {
        *count /= (prose.len() + rust.len() + VOCAB) as f64;
    }
    let pooled = fit_compact_rows(&[&prose, &rust], 256).into_boxed_slice();
    let mut specialists = fit_compact_rows(&[&prose], 128);
    specialists.extend(fit_compact_rows(&[&rust], 128));
    let specialists = specialists.into_boxed_slice();
    assert_eq!(pooled.len(), 256);
    assert_eq!(specialists.len(), pooled.len());
    let (prose_rows, rust_rows) = specialists.split_at(128);
    let fitted_bytes = std::mem::size_of_val(pooled.as_ref())
        + std::mem::size_of_val(&pooled)
        + std::mem::size_of_val(&marginal);
    println!("COMPACT_MEM,{fitted_bytes},{}", std::mem::size_of::<f64>());
    let fixtures = COMPACT_SOURCES.map(|(name, sha)| checked_input(root, name, 8192, sha));
    let segments = [
        (0, 512),
        (2, 2048),
        (1, 1792),
        (3, 1024),
        (0, 3072),
        (2, 1536),
        (1, 1024),
        (3, 2560),
    ];
    for trial in 0..2 {
        let mut cursor = [trial * 4096; 4];
        let (mut seen, mut history, mut odds) = (0, 0_u16, 0.0);
        let mut counts = [0; 5];
        let mut loss = [[0.0; 3]; 5];
        let mut support = [(0_u32, [0.0; 3]); 8];
        for j in 0..segments.len() {
            let (source, len) = segments[if trial == 0 {
                j
            } else {
                segments.len() - 1 - j
            }];
            let end = cursor[source] + len;
            assert!(end <= (trial + 1) * 4096);
            for (offset, &byte) in fixtures[source][cursor[source]..end].iter().enumerate() {
                let key = (seen >= 2).then_some(history);
                let (p, prose_hit) = compact_prior_p(prose_rows, &marginal, key, byte);
                let (q, rust_hit) = compact_prior_p(rust_rows, &marginal, key, byte);
                let (baseline, pooled_hit) = compact_prior_p(&pooled, &marginal, key, byte);
                let w = selector_weight(odds);
                let scores = [baseline, (p + q) * 0.5, p * (1.0 - w) + q * w];
                // This is retrospective accounting only; no bin affects the predictions.
                let mask = (usize::from(pooled_hit) << 2)
                    | (usize::from(prose_hit) << 1)
                    | usize::from(rust_hit);
                support[mask].0 += 1;
                let bin = if source < 2 { 1 } else { 3 } + usize::from(j == 0 || offset >= 64);
                for (a, value) in scores.into_iter().enumerate() {
                    assert!(value > 0.0 && value <= 1.0);
                    let bits = -value.log2();
                    loss[0][a] += bits;
                    loss[bin][a] += bits;
                    support[mask].1[a] += bits;
                }
                counts[0] += 1;
                counts[bin] += 1;
                odds = selector_update(odds, p, q);
                history = (history << 8) | u16::from(byte);
                seen += 1;
            }
            cursor[source] = end;
        }
        assert_eq!(counts[0], counts[1..].iter().sum());
        let support_n: u32 = support.iter().map(|(n, _)| n).sum();
        assert_eq!(counts[0], support_n);
        for arm in 0..3 {
            let sum: f64 = support.iter().map(|(_, loss)| loss[arm]).sum();
            assert!((loss[0][arm] - sum).abs() / f64::from(support_n) < 1e-10);
        }
        assert!((support[0].1[0] - support[0].1[2]).abs() < 1e-10);
        for (mask, (n, bits)) in support.into_iter().enumerate() {
            if n == 0 {
                continue;
            }
            let [pooled, equal, causal] = bits.map(|value| value / f64::from(n));
            let contribution = (bits[2] - bits[0]) / f64::from(support_n);
            println!(
                "COMPACT_SUPPORT,{trial},{mask:03b},{n},{pooled:.9},{equal:.9},{causal:.9},{contribution:.9}"
            );
        }
        for ((bin, n), sums) in [
            "all",
            "to_prose_64",
            "other_prose",
            "to_rust_64",
            "other_rust",
        ]
        .into_iter()
        .zip(counts)
        .zip(loss)
        {
            assert!(n > 0);
            let [pooled, equal, causal] = sums.map(|bits| bits / f64::from(n));
            println!("COMPACT_SCORE,{trial},{bin},{n},{pooled:.9},{equal:.9},{causal:.9}");
        }
    }
}

struct SparsePriorRows {
    keys: Box<[u16]>,
    totals: Box<[u16]>,
    starts: Box<[u32]>,
    symbols: Box<[u8]>,
    counts: Box<[u16]>,
}

impl SparsePriorRows {
    fn from_dense(rows: &[CompactPriorRow]) -> Self {
        let mut starts = vec![0];
        let mut symbols = Vec::new();
        let mut counts = Vec::new();
        for row in rows {
            for (byte, &count) in row.counts.iter().enumerate() {
                if count != 0 {
                    symbols.push(byte as u8);
                    counts.push(count);
                }
            }
            starts.push(u32::try_from(symbols.len()).unwrap());
        }
        Self {
            keys: rows.iter().map(|row| row.context).collect(),
            totals: rows.iter().map(|row| row.total).collect(),
            starts: starts.into_boxed_slice(),
            symbols: symbols.into_boxed_slice(),
            counts: counts.into_boxed_slice(),
        }
    }

    fn fitted_bytes(&self, marginal: &[f64; VOCAB]) -> usize {
        std::mem::size_of_val(self)
            + std::mem::size_of_val(self.keys.as_ref())
            + std::mem::size_of_val(self.totals.as_ref())
            + std::mem::size_of_val(self.starts.as_ref())
            + std::mem::size_of_val(self.symbols.as_ref())
            + std::mem::size_of_val(self.counts.as_ref())
            + std::mem::size_of_val(marginal)
    }

    fn probability(&self, marginal: &[f64; VOCAB], key: Option<u16>, target: u8) -> f64 {
        let backoff = marginal[usize::from(target)];
        let index = key.and_then(|context| self.keys.binary_search(&context).ok());
        index.map_or(backoff, |i| {
            let start = self.starts[i] as usize;
            let end = self.starts[i + 1] as usize;
            let count = self.symbols[start..end]
                .binary_search(&target)
                .map_or(0, |offset| self.counts[start + offset]);
            (f64::from(count) + 16.0 * backoff) / (f64::from(self.totals[i]) + 16.0)
        })
    }
}

#[test]
fn exact_sparse_prior_preserves_context_and_successor_misses() {
    let dense = fit_compact_rows(&[&[0, 255, 0, 0, 255, 254, 255, 0, 0]], 8);
    let sparse = SparsePriorRows::from_dense(&dense);
    let marginal = [1.0 / VOCAB as f64; VOCAB];
    for key in [None, Some(123)]
        .into_iter()
        .chain(dense.iter().map(|r| Some(r.context)))
    {
        for target in 0..=u8::MAX {
            assert_eq!(
                compact_prior_p(&dense, &marginal, key, target).0.to_bits(),
                sparse.probability(&marginal, key, target).to_bits()
            );
        }
    }
}

struct RankedPriorRows {
    keys: Box<[u16]>,
    totals: Box<[u16]>,
    starts: Box<[u32]>,
    masks: Box<[[u64; 4]]>,
    counts: Box<[u16]>,
}

impl RankedPriorRows {
    // The payload can hold at most 65,536 * 256 counts. Reserve a high
    // offset bit for frozen-only rows without allocating a parallel key set.
    const FROZEN_ONLY: u32 = 1 << 31;

    fn allows_correction(&self, index: usize) -> bool {
        self.starts[index] & Self::FROZEN_ONLY == 0
    }

    fn from_dense(rows: &[CompactPriorRow]) -> Self {
        let mut starts = vec![0];
        let mut masks = Vec::new();
        let mut counts = Vec::new();
        for row in rows {
            let mut mask = [0_u64; 4];
            for (byte, &count) in row.counts.iter().enumerate() {
                if count != 0 {
                    mask[byte / 64] |= 1_u64 << (byte % 64);
                    counts.push(count);
                }
            }
            masks.push(mask);
            let offset = u32::try_from(counts.len()).unwrap();
            assert!(offset < Self::FROZEN_ONLY);
            starts.push(offset);
        }
        Self {
            keys: rows.iter().map(|row| row.context).collect(),
            totals: rows.iter().map(|row| row.total).collect(),
            starts: starts.into_boxed_slice(),
            masks: masks.into_boxed_slice(),
            counts: counts.into_boxed_slice(),
        }
    }

    fn fitted_bytes(&self, marginal: &[f64; VOCAB]) -> usize {
        std::mem::size_of_val(self)
            + std::mem::size_of_val(self.keys.as_ref())
            + std::mem::size_of_val(self.totals.as_ref())
            + std::mem::size_of_val(self.starts.as_ref())
            + std::mem::size_of_val(self.masks.as_ref())
            + std::mem::size_of_val(self.counts.as_ref())
            + std::mem::size_of_val(marginal)
    }

    fn probability(&self, marginal: &[f64; VOCAB], key: Option<u16>, target: u8) -> f64 {
        let index = key.and_then(|context| self.keys.binary_search(&context).ok());
        self.probability_for_row(marginal, index, target)
    }

    fn probability_for_row(
        &self,
        marginal: &[f64; VOCAB],
        index: Option<usize>,
        target: u8,
    ) -> f64 {
        let byte = usize::from(target);
        let backoff = marginal[byte];
        index.map_or(backoff, |i| {
            let word = byte / 64;
            let flag = 1_u64 << (byte % 64);
            let mask = &self.masks[i];
            let count = if mask[word] & flag == 0 {
                0
            } else {
                let previous_words: u32 = mask[..word].iter().map(|x| x.count_ones()).sum();
                let lower_bits = (mask[word] & (flag - 1)).count_ones();
                let start = (self.starts[i] & !Self::FROZEN_ONLY) as usize;
                self.counts[start + (previous_words + lower_bits) as usize]
            };
            (f64::from(count) + 16.0 * backoff) / (f64::from(self.totals[i]) + 16.0)
        })
    }
}

#[test]
fn bitmap_rank_preserves_counts_at_every_word_boundary() {
    let mut row = CompactPriorRow {
        context: 0xabcd,
        total: 0,
        counts: [0; VOCAB],
    };
    for (i, byte) in [0, 1, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255]
        .into_iter()
        .enumerate()
    {
        let count = i as u16 + 1;
        row.counts[byte] = count;
        row.total += count;
    }
    let dense = [row];
    let ranked = RankedPriorRows::from_dense(&dense);
    let marginal = [1.0 / VOCAB as f64; VOCAB];
    for key in [None, Some(0xffff), Some(dense[0].context)] {
        for byte in 0..=u8::MAX {
            assert_eq!(
                compact_prior_p(&dense, &marginal, key, byte).0.to_bits(),
                ranked.probability(&marginal, key, byte).to_bits()
            );
        }
    }
}

fn time_prior_lookup(
    trace: &[(Option<u16>, u8)],
    predict: impl Fn(Option<u16>, u8) -> f64,
) -> u128 {
    let t = Instant::now();
    for _ in 0..32 {
        let sum: f64 = black_box(trace)
            .iter()
            .map(|&(key, target)| predict(key, target))
            .sum();
        black_box(sum);
    }
    t.elapsed().as_nanos()
}

#[test]
#[ignore = "matched dense and sparse lookup; requires SYNTHERA_HORIZON_DIR pinned data"]
fn heldout_exact_sparse_pooled_prior() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let prose = backoff_fit(root);
    let rust = checked_input(
        root,
        "fit_rust",
        32_768,
        "d28858291b91747d79114e1140618e5073b9d797829e891ba50f00e76b25b903",
    );
    let mut marginal = [1.0; VOCAB];
    for &byte in prose.iter().chain(&rust) {
        marginal[usize::from(byte)] += 1.0;
    }
    for count in &mut marginal {
        *count /= (prose.len() + rust.len() + VOCAB) as f64;
    }
    let dense = fit_compact_rows(&[&prose, &rust], 256).into_boxed_slice();
    let sparse = SparsePriorRows::from_dense(&dense);
    let ranked = RankedPriorRows::from_dense(&dense);
    let dense_bytes = std::mem::size_of_val(&dense)
        + std::mem::size_of_val(dense.as_ref())
        + std::mem::size_of_val(&marginal);
    println!(
        "SPARSE_SIZE,{},{},{},{}",
        dense.len(),
        sparse.symbols.len(),
        dense_bytes,
        sparse.fitted_bytes(&marginal)
    );
    println!("RANKED_SIZE,{}", ranked.fitted_bytes(&marginal));
    let d = |key, byte| compact_prior_p(&dense, &marginal, key, byte).0;
    let s = |key, byte| sparse.probability(&marginal, key, byte);
    let r = |key, byte| ranked.probability(&marginal, key, byte);
    let identical = |key, byte| {
        let p = d(key, byte);
        assert_eq!(p.to_bits(), s(key, byte).to_bits());
        assert_eq!(p.to_bits(), r(key, byte).to_bits());
        p
    };
    for key in [None]
        .into_iter()
        .chain(dense.iter().map(|row| Some(row.context)))
    {
        for byte in 0..=u8::MAX {
            identical(key, byte);
        }
    }
    for key in 0..=u16::MAX {
        identical(Some(key), 0);
    }
    for (name, sha) in COMPACT_SOURCES {
        let bytes = checked_input(root, name, 8192, sha);
        let trace: Vec<_> = bytes
            .iter()
            .enumerate()
            .map(|(i, &byte)| {
                let key = (i >= 2).then(|| compact_history(bytes[i - 2], bytes[i - 1]));
                (key, byte)
            })
            .collect();
        let loss: f64 = trace
            .iter()
            .map(|&(key, byte)| -identical(key, byte).log2())
            .sum();
        println!(
            "SPARSE_SCORE,{name},{},{:.9}",
            bytes.len(),
            loss / bytes.len() as f64
        );
        let mut times = [[0; 15]; 3];
        let time = |arm| match arm {
            0 => time_prior_lookup(&trace, d),
            1 => time_prior_lookup(&trace, s),
            _ => time_prior_lookup(&trace, r),
        };
        for arm in 0..3 {
            time(arm);
        }
        for round in 0..15 {
            for slot in 0..3 {
                let arm = (round + slot) % 3;
                times[arm][round] = time(arm);
            }
        }
        for (label, mut ns) in ["dense", "sparse", "ranked"].into_iter().zip(times) {
            ns.sort_unstable();
            let per_byte = |i: usize| ns[i] as f64 / (32 * trace.len()) as f64;
            println!(
                "SPARSE_TIME,{name},{label},{:.4},{:.4},{:.4}",
                per_byte(7),
                per_byte(0),
                per_byte(14)
            );
        }
    }
}

const ONLINE_BUDGET: usize = 4096;
const HYBRID_SLOTS: usize = 64;
const HYBRID_FROZEN_BUDGET: usize = ONLINE_BUDGET / 2;

#[derive(Default, Clone, Copy)]
struct LocalPriorSlot {
    key: u16,
    len: u8,
    next: u8,
    bytes: [u8; 28],
}

impl LocalPriorSlot {
    fn predict<const K: u32>(&self, key: u16, target: u8, base: f64) -> f64 {
        if self.len == 0 || self.key != key {
            return base;
        }
        let hits = self.bytes[..usize::from(self.len)]
            .iter()
            .filter(|&&b| b == target)
            .count();
        (hits as f64 + f64::from(K) * base) / (f64::from(self.len) + f64::from(K))
    }

    fn observe(&mut self, key: u16, target: u8) {
        if self.key != key {
            *self = Self {
                key,
                ..Self::default()
            };
        }
        self.bytes[usize::from(self.next)] = target;
        self.next = (self.next + 1) % self.bytes.len() as u8;
        self.len = (self.len + 1).min(self.bytes.len() as u8);
    }
}

type LocalPrior = [LocalPriorSlot; 128];

fn local_prior_index(key: u16, shift: u32) -> usize {
    (u32::from(key).wrapping_mul(0x9e37_79b1) >> shift) as usize
}

#[test]
fn local_prior_is_exact_key_and_retains_28_matching_observations() {
    let mut slot = LocalPriorSlot::default();
    let base = 0.25;
    assert_eq!(slot.predict::<16>(123, 7, base), base);
    slot.observe(123, 7);
    assert_eq!(slot.predict::<16>(123, 7, base), 5.0 / 17.0);
    assert_eq!(slot.predict::<32>(123, 7, base), 9.0 / 33.0);
    let total: f64 = (0..=u8::MAX)
        .map(|byte| slot.predict::<32>(123, byte, 1.0 / VOCAB as f64))
        .sum();
    assert!((total - 1.0).abs() < 1e-12);
    for _ in 0..28 {
        slot.observe(123, 8);
    }
    assert_eq!(slot.predict::<16>(123, 7, base), 4.0 / 44.0);
    assert_eq!(slot.predict::<16>(123, 8, base), 32.0 / 44.0);
    let collision = (0..=u16::MAX)
        .find(|&key| key != 123 && local_prior_index(key, 25) == local_prior_index(123, 25))
        .unwrap();
    assert_eq!(slot.predict::<16>(collision, 8, base), base);
    slot.observe(collision, 8);
    assert_eq!(slot.predict::<16>(123, 8, base), base);
    assert_eq!(slot.predict::<16>(collision, 8, base), 5.0 / 17.0);
    assert_eq!(std::mem::size_of::<LocalPrior>(), ONLINE_BUDGET);
    assert_eq!(
        std::mem::size_of::<[LocalPriorSlot; HYBRID_SLOTS]>(),
        ONLINE_BUDGET / 2
    );
    for key in 0..=u16::MAX {
        assert_eq!(local_prior_index(key, 26), local_prior_index(key, 25) / 2);
    }
}

// Spatial order encodes recency: way zero is newest, the last way is the
// victim. No extra per-slot or per-bucket metadata.
fn step_prior_cache<const WAYS: usize, const K: u32>(
    local: &mut [LocalPriorSlot],
    start: usize,
    key: u16,
    target: u8,
    base: f64,
) -> (f64, u8) {
    let bucket = &mut local[start..start + WAYS];
    let way = bucket
        .iter()
        .position(|slot| slot.len != 0 && slot.key == key);
    let used = way.map_or(0, |i| bucket[i].len);
    let p = way.map_or(base, |i| bucket[i].predict::<K>(key, target, base));
    let i = way.unwrap_or(WAYS - 1);
    bucket[i].observe(key, target);
    // For two ways this is one swap; the one-way control does not move.
    if i != 0 {
        bucket[..=i].rotate_right(1);
    }
    (p, used)
}

#[test]
fn two_way_prior_moves_hits_to_front_and_evicts_only_lru() {
    let mut slots = [LocalPriorSlot::default(); HYBRID_SLOTS];
    assert_eq!(std::mem::size_of_val(&slots), HYBRID_FROZEN_BUDGET);
    let a = 0;
    let mut colliders = (1..=u16::MAX).filter(|&k| local_prior_index(k, 27) == 0);
    let b = colliders.next().unwrap();
    let c = colliders.next().unwrap();
    let mut step = |key, target| {
        let (p, used) = step_prior_cache::<2, 16>(&mut slots, 0, key, target, 0.25);
        (p, used != 0)
    };
    assert_eq!(step(a, 7), (0.25, false));
    assert_eq!(step(b, 8), (0.25, false));
    assert_eq!(step(a, 7), (5.0 / 17.0, true));
    assert_eq!(step(c, 9), (0.25, false));
    assert_eq!(step(a, 7), (6.0 / 18.0, true));
    assert_eq!(step(b, 8), (0.25, false));
    assert_eq!(step(a, 8), (4.0 / 19.0, true));
}

fn score_prior_budget(
    stream: &[(u8, usize)],
    model: &RankedPriorRows,
    marginal: &[f64; VOCAB],
    local: Option<&mut [LocalPriorSlot]>,
    audit: impl FnMut(usize, Option<(usize, bool)>, f64, f64),
) -> ([f64; 5], [u32; 5]) {
    score_prior_budget_ways::<1, 16>(stream, model, marginal, local, audit)
}

fn score_prior_budget_ways<const WAYS: usize, const K: u32>(
    stream: &[(u8, usize)],
    model: &RankedPriorRows,
    marginal: &[f64; VOCAB],
    local: Option<&mut [LocalPriorSlot]>,
    mut audit: impl FnMut(usize, Option<(usize, bool)>, f64, f64),
) -> ([f64; 5], [u32; 5]) {
    score_prior_budget_history::<WAYS, K>(stream, model, marginal, local, |i, event, base, p| {
        audit(i, event.map(|(bucket, used)| (bucket, used != 0)), base, p);
    })
}

fn score_prior_budget_history<const WAYS: usize, const K: u32>(
    stream: &[(u8, usize)],
    model: &RankedPriorRows,
    marginal: &[f64; VOCAB],
    local: Option<&mut [LocalPriorSlot]>,
    audit: impl FnMut(usize, Option<(usize, u8)>, f64, f64),
) -> ([f64; 5], [u32; 5]) {
    score_prior_budget_with_reset::<WAYS, K>(stream, model, marginal, local, None, audit)
}

fn score_prior_budget_with_reset<const WAYS: usize, const K: u32>(
    stream: &[(u8, usize)],
    model: &RankedPriorRows,
    marginal: &[f64; VOCAB],
    local: Option<&mut [LocalPriorSlot]>,
    reset_at: Option<usize>,
    audit: impl FnMut(usize, Option<(usize, u8)>, f64, f64),
) -> ([f64; 5], [u32; 5]) {
    score_prior_budget_reset_if::<WAYS, K>(
        stream,
        model,
        marginal,
        local,
        |i| reset_at == Some(i),
        audit,
    )
}

fn score_prior_budget_reset_if<const WAYS: usize, const K: u32>(
    stream: &[(u8, usize)],
    model: &RankedPriorRows,
    marginal: &[f64; VOCAB],
    mut local: Option<&mut [LocalPriorSlot]>,
    mut reset_before: impl FnMut(usize) -> bool,
    mut audit: impl FnMut(usize, Option<(usize, u8)>, f64, f64),
) -> ([f64; 5], [u32; 5]) {
    let mut bits = [0.0; 5];
    let mut counts = [0; 5];
    let shift = local.as_ref().map_or(25, |slots| {
        assert!(matches!(WAYS, 1 | 2) && slots.len() % WAYS == 0);
        let buckets = slots.len() / WAYS;
        assert!(buckets > 1 && buckets.is_power_of_two());
        u32::BITS - buckets.ilog2()
    });
    let mut history = 0_u16;
    for (i, &(byte, bin)) in stream.iter().enumerate() {
        if reset_before(i) {
            local
                .as_deref_mut()
                .expect("reset requires cache")
                .fill(LocalPriorSlot::default());
        }
        let row = (i >= 2)
            .then(|| model.keys.binary_search(&history).ok())
            .flatten();
        let base_p = model.probability_for_row(marginal, row, byte);
        let (p, touched) = if let Some(local) = local
            .as_deref_mut()
            .filter(|_| row.is_some_and(|index| model.allows_correction(index)))
        {
            let index = local_prior_index(history, shift) * WAYS;
            let (p, used) = step_prior_cache::<WAYS, K>(local, index, history, byte, base_p);
            (p, Some((index, used)))
        } else {
            (base_p, None)
        };
        audit(i, touched, base_p, p);
        let loss = -p.log2();
        bits[0] += loss;
        bits[bin] += loss;
        counts[0] += 1;
        counts[bin] += 1;
        history = (history << 8) | u16::from(byte);
    }
    (bits, counts)
}

fn score_budget_arm(
    stream: &[(u8, usize)],
    model: &RankedPriorRows,
    marginal: &[f64; VOCAB],
    learn: bool,
) -> ([f64; 5], [u32; 5]) {
    if learn {
        let mut local = [LocalPriorSlot::default(); 128];
        score_prior_budget(stream, model, marginal, Some(&mut local), |_, _, _, _| {})
    } else {
        score_prior_budget(stream, model, marginal, None, |_, _, _, _| {})
    }
}

struct PriorBudgetModels {
    base: RankedPriorRows,
    expanded: RankedPriorRows,
    hybrid: RankedPriorRows,
    marginal: [f64; VOCAB],
    extra: usize,
    hybrid_extra: usize,
}

fn prior_budget_models(root: &Path) -> PriorBudgetModels {
    let prose = backoff_fit(root);
    let rust = checked_input(
        root,
        "fit_rust",
        32_768,
        "d28858291b91747d79114e1140618e5073b9d797829e891ba50f00e76b25b903",
    );
    let mut marginal = [1.0; VOCAB];
    for &byte in prose.iter().chain(&rust) {
        marginal[usize::from(byte)] += 1.0;
    }
    for count in &mut marginal {
        *count /= (prose.len() + rust.len() + VOCAB) as f64;
    }
    let base = RankedPriorRows::from_dense(&fit_compact_rows(&[&prose, &rust], 256));
    let mut ranked = fit_compact_rows(&[&prose, &rust], 65_536);
    ranked.sort_unstable_by_key(|row| (std::cmp::Reverse(row.total), row.context));
    let expand = |budget, static_extra| {
        let mut extra = 0;
        let mut limit = base.keys.len();
        for row in &ranked[limit..] {
            // One key, total, offset and 256-bit mask, then only nonzero counts.
            let row_bytes = 40 + 2 * row.counts.iter().filter(|&&n| n != 0).count();
            if extra + row_bytes > budget {
                break;
            }
            extra += row_bytes;
            limit += 1;
        }
        let mut selected = ranked[..limit].to_vec();
        selected.sort_unstable_by_key(|row| row.context);
        let mut model = RankedPriorRows::from_dense(&selected);
        for (i, key) in model.keys.iter().enumerate() {
            if static_extra && base.keys.binary_search(key).is_err() {
                model.starts[i] |= RankedPriorRows::FROZEN_ONLY;
            }
        }
        assert_eq!(
            model.fitted_bytes(&marginal),
            base.fitted_bytes(&marginal) + extra
        );
        for &key in &base.keys {
            for byte in 0..=u8::MAX {
                assert_eq!(
                    base.probability(&marginal, Some(key), byte),
                    model.probability(&marginal, Some(key), byte)
                );
            }
        }
        (model, extra)
    };
    let (expanded, extra) = expand(ONLINE_BUDGET, false);
    let (hybrid, hybrid_extra) = expand(HYBRID_FROZEN_BUDGET, true);
    for (i, &key) in hybrid.keys.iter().enumerate() {
        assert_eq!(
            hybrid.allows_correction(i),
            base.keys.binary_search(&key).is_ok()
        );
        for byte in 0..=u8::MAX {
            assert_eq!(
                hybrid.probability(&marginal, Some(key), byte),
                expanded.probability(&marginal, Some(key), byte)
            );
        }
    }
    PriorBudgetModels {
        base,
        expanded,
        hybrid,
        marginal,
        extra,
        hybrid_extra,
    }
}

impl PriorBudgetModels {
    fn score_hybrid(&self, stream: &[(u8, usize)]) -> ([f64; 5], [u32; 5]) {
        let mut local = [LocalPriorSlot::default(); HYBRID_SLOTS];
        score_prior_budget(
            stream,
            &self.hybrid,
            &self.marginal,
            Some(&mut local),
            |_, _, _, _| {},
        )
    }

    fn print_hybrid_scores(&self, schedule: &str, stream: &[(u8, usize)]) {
        let (bits, counts) = self.score_hybrid(stream);
        assert_eq!(counts[0] as usize, stream.len());
        for ((bin, n), value) in PRIOR_BINS.into_iter().zip(counts).zip(bits) {
            assert!(n > 0);
            println!(
                "HYBRID_SCORE,{schedule},{bin},{n},{:.9}",
                value / f64::from(n)
            );
        }
    }
}

// Test-fixture audit only. Rows partition actual two-byte histories; the
// exact-hit flags are measured before the target is observed.
fn audit_prior_allocation(models: &PriorBudgetModels, schedule: &str, stream: &[(u8, usize)]) {
    let mut observations = vec![([0.0; 4], [false; 2]); stream.len()];
    let mut online_slots = [LocalPriorSlot::default(); 128];
    let mut hybrid_slots = [LocalPriorSlot::default(); HYBRID_SLOTS];
    let arms = [
        (&models.base, None),
        (&models.expanded, None),
        (&models.base, Some(online_slots.as_mut_slice())),
        (&models.hybrid, Some(hybrid_slots.as_mut_slice())),
    ];
    let mut losses = [[0.0; 5]; 4];
    let mut counts = [0; 5];
    for (a, (model, slots)) in arms.into_iter().enumerate() {
        let (bits, n) =
            score_prior_budget(stream, model, &models.marginal, slots, |i, hit, _, p| {
                observations[i].0[a] = -p.log2();
                if a >= 2 {
                    observations[i].1[a - 2] = hit.is_some_and(|(_, exact)| exact);
                }
            });
        if a == 0 {
            counts = n;
        } else {
            assert_eq!(counts, n);
        }
        losses[a] = bits;
    }

    // The first four categories subdivide base-row events by exact cache hit.
    const CATEGORIES: [&str; 7] = [
        "base_neither",
        "base_hybrid",
        "base_online",
        "base_both",
        "shared_extra",
        "frozen_extra",
        "no_row",
    ];
    let mut totals = [[(0_u32, [0.0; 4]); CATEGORIES.len()]; 5];
    let mut history = 0_u16;
    for (i, (&(b, bin), (cost, hit))) in stream.iter().zip(observations).enumerate() {
        let category = if i < 2 {
            6
        } else if models.base.keys.binary_search(&history).is_ok() {
            usize::from(hit[0]) * 2 + usize::from(hit[1])
        } else if models.hybrid.keys.binary_search(&history).is_ok() {
            4
        } else if models.expanded.keys.binary_search(&history).is_ok() {
            5
        } else {
            6
        };
        if category < 4 {
            assert_eq!(cost[0], cost[1]);
        } else {
            assert_eq!(hit, [false; 2]);
            assert_eq!(cost[0], cost[2]);
            if category == 4 {
                assert_eq!(cost[1], cost[3]);
            } else {
                assert_eq!(cost[0], cost[3]);
                if category == 6 {
                    assert_eq!(cost[0], cost[1]);
                }
            }
        }
        for scope in [0, bin] {
            let (n, sum) = &mut totals[scope][category];
            *n += 1;
            for (total, bits) in sum.iter_mut().zip(cost) {
                *total += bits;
            }
        }
        history = (history << 8) | u16::from(b);
    }

    for (bin, rows) in totals.iter().enumerate() {
        assert_eq!(rows.iter().map(|(n, _)| n).sum::<u32>(), counts[bin]);
        for (a, arm) in losses.iter().enumerate() {
            let sum: f64 = rows.iter().map(|(_, cost)| cost[a]).sum();
            assert!((sum - arm[bin]).abs() < 1e-8);
        }
        let n = f64::from(counts[bin]);
        for ((seen, [base, frozen, online, hybrid]), label) in rows.iter().zip(CATEGORIES) {
            // Denominator is the entire bin so these signed contributions add.
            println!(
                "ALLOC_ATTR,{schedule},{},{label},{seen},{},{:.9},{:.9},{:.9}",
                PRIOR_BINS[bin],
                counts[bin],
                (base - frozen) / n,
                (base - online) / n,
                (base - hybrid) / n
            );
        }
    }
}

// Test-only matched-memory comparison: two bytes of history are traded for
// a pending exact key. Its validity flag uses an unused bit in the cursor.
#[derive(Clone, Copy, Default)]
struct PendingPriorSlot {
    key: u16,
    pending_key: u16,
    len: u8,
    next: u8,
    bytes: [u8; 26],
}

impl PendingPriorSlot {
    const PENDING: u8 = 128;

    fn step<const DEFER: bool>(&mut self, key: u16, byte: u8, base: f64) -> (f64, bool) {
        let hit = self.len != 0 && self.key == key;
        let p = if hit {
            let hits = self.bytes[..usize::from(self.len)]
                .iter()
                .filter(|&&b| b == byte)
                .count();
            (hits as f64 + 16.0 * base) / (f64::from(self.len) + 16.0)
        } else {
            base
        };
        if !hit {
            let repeat = self.next & Self::PENDING != 0 && self.pending_key == key;
            if DEFER && self.len != 0 && !repeat {
                self.pending_key = key;
                self.next |= Self::PENDING;
                return (p, hit);
            }
            *self = Self {
                key,
                ..Self::default()
            };
        }
        let pos = self.next & !Self::PENDING;
        self.bytes[usize::from(pos)] = byte;
        self.next = (self.next & Self::PENDING) | ((pos + 1) % self.bytes.len() as u8);
        self.len = (self.len + 1).min(self.bytes.len() as u8);
        (p, hit)
    }
}

#[test]
fn pending_prior_charges_two_bytes_and_requires_two_matching_misses() {
    assert_eq!(
        std::mem::size_of::<PendingPriorSlot>(),
        std::mem::size_of::<LocalPriorSlot>()
    );
    let mut slot = PendingPriorSlot::default();
    let base = 0.25;
    assert_eq!(slot.step::<true>(1, 7, base), (base, false));
    assert_eq!(slot.step::<true>(0, 8, base), (base, false));
    assert_eq!(slot.step::<true>(1, 7, base), (5.0 / 17.0, true));
    assert_eq!(slot.step::<true>(0, 8, base), (base, false));
    assert_eq!(slot.step::<true>(0, 8, base), (5.0 / 17.0, true));
    for i in 0..80 {
        // Interleaved one-off keys may replace the pending key but must not
        // change the resident's hit count or corrupt the wrapping cursor.
        let key = if i % 2 == 0 { 1 } else { 2 };
        assert_eq!(slot.step::<true>(key, 9, base), (base, false));
        assert!(slot.step::<true>(0, 8, base).1);
    }
    assert_eq!(slot.step::<true>(0, 8, base), (30.0 / 42.0, true));
    let mut immediate = PendingPriorSlot::default();
    immediate.step::<false>(1, 7, base);
    immediate.step::<false>(0, 8, base);
    assert!(!immediate.step::<false>(1, 7, base).1);
}

fn score_pending_prior<const DEFER: bool>(
    models: &PriorBudgetModels,
    stream: &[(u8, usize)],
) -> (f64, u32) {
    let mut cache = [PendingPriorSlot::default(); HYBRID_SLOTS];
    assert_eq!(std::mem::size_of_val(&cache), HYBRID_FROZEN_BUDGET);
    let mut history = 0_u16;
    let mut loss = 0.0;
    let mut hits = 0;
    for (i, &(byte, _)) in stream.iter().enumerate() {
        let row = (i >= 2)
            .then(|| models.hybrid.keys.binary_search(&history).ok())
            .flatten();
        let base = models
            .hybrid
            .probability_for_row(&models.marginal, row, byte);
        let (p, hit) = if row.is_some_and(|index| models.hybrid.allows_correction(index)) {
            let index = local_prior_index(history, 26);
            cache[index].step::<DEFER>(history, byte, base)
        } else {
            (base, false)
        };
        loss -= p.log2();
        hits += u32::from(hit);
        history = (history << 8) | u16::from(byte);
    }
    (loss / stream.len() as f64, hits)
}

fn compare_prior_cache_placement(
    models: &PriorBudgetModels,
    schedule: &str,
    stream: &[(u8, usize)],
) {
    struct CacheScores {
        bits: [f64; 5],
        counts: [u32; 5],
        eligible: [u32; 5],
        hits: [u32; 5],
        // Test-only trace records the pre-update occupancy of the exact key.
        touched: Vec<Option<(usize, u8)>>,
        loss: Vec<f64>,
    }

    fn run<const WAYS: usize, const K: u32>(
        models: &PriorBudgetModels,
        stream: &[(u8, usize)],
    ) -> CacheScores {
        let mut local = [LocalPriorSlot::default(); HYBRID_SLOTS];
        let mut eligible = [0; 5];
        let mut hits = [0; 5];
        let mut touched = Vec::with_capacity(stream.len());
        let mut loss = Vec::with_capacity(stream.len());
        let (bits, counts) = score_prior_budget_history::<WAYS, K>(
            stream,
            &models.hybrid,
            &models.marginal,
            Some(&mut local),
            |i, event, _, p| {
                touched.push(event);
                loss.push(-p.log2());
                if let Some((_, used)) = event {
                    for bin in [0, stream[i].1] {
                        eligible[bin] += 1;
                        hits[bin] += u32::from(used != 0);
                    }
                }
            },
        );
        CacheScores {
            bits,
            counts,
            eligible,
            hits,
            touched,
            loss,
        }
    }
    let direct = run::<1, 16>(models, stream);
    let (immediate26, immediate_hits) = score_pending_prior::<false>(models, stream);
    let (deferred26, deferred_hits) = score_pending_prior::<true>(models, stream);
    let direct28 = direct.bits[0] / stream.len() as f64;
    println!(
        "CACHE_ADMISSION,{schedule},{},{},{immediate_hits},{deferred_hits},{direct28:.9},{immediate26:.9},{deferred26:.9}",
        stream.len(),
        direct.hits[0]
    );
    let two_way = run::<2, 16>(models, stream);
    let direct_strong = run::<1, 32>(models, stream);
    let two_strong = run::<2, 32>(models, stream);
    let (frozen, counts) = score_budget_arm(stream, &models.expanded, &models.marginal, false);
    for (old, strong) in [(&direct, &direct_strong), (&two_way, &two_strong)] {
        assert_eq!(old.counts, counts);
        assert_eq!(old.counts, strong.counts);
        assert_eq!(old.touched, strong.touched);
    }
    for (layout, old, strong) in [
        ("direct", &direct, &direct_strong),
        ("two_way", &two_way, &two_strong),
    ] {
        // Audit the same causal histories at both weights. Last timestamp
        // is looked up before recording the current observation.
        let mut last = vec![None; 1 << 16];
        let mut history = 0_u16;
        let mut strata = [[[(0_u32, 0.0_f64); 3]; 2]; 5];
        // Hindsight bound: select 32 only at a full hit and only if
        // the actual next byte gets higher probability. This abuses the
        // target on purpose to upper-bound any causal 16/32 selection.
        let mut headroom = [(0_u32, 0_u32, 0.0_f64); 5];
        for (i, &(byte, bin)) in stream.iter().enumerate() {
            let diff = strong.loss[i] - old.loss[i];
            if let Some((_, used)) = old.touched[i] {
                let previous = last[usize::from(history)].replace(i);
                if used != 0 {
                    let age = usize::from(i - previous.expect("hit had a prior touch") > 64);
                    let fill = match used {
                        1..=7 => 0,
                        8..=27 => 1,
                        28 => 2,
                        _ => unreachable!("ring has at most 28 observations"),
                    };
                    for scope in [0, bin] {
                        strata[scope][age][fill].0 += 1;
                        strata[scope][age][fill].1 += diff;
                        if used == 28 {
                            let (full, wins, savings) = &mut headroom[scope];
                            *full += 1;
                            *wins += u32::from(diff < 0.0);
                            *savings += (-diff).max(0.0);
                        }
                    }
                } else {
                    assert_eq!(diff, 0.0);
                }
            } else {
                assert_eq!(diff, 0.0);
            }
            history = (history << 8) | u16::from(byte);
        }
        for (scope, bin) in PRIOR_BINS.into_iter().enumerate() {
            let (full, wins, savings) = headroom[scope];
            let n = counts[scope];
            let baseline = old.bits[scope] / f64::from(n);
            let max_gain = savings / f64::from(n);
            let extra_frozen = frozen[scope] / f64::from(n);
            assert_eq!(full, strata[scope][0][2].0 + strata[scope][1][2].0);
            assert!(wins <= full && full <= old.hits[scope]);
            assert!(max_gain >= 0.0 && max_gain <= baseline);
            if wins == 0 {
                assert_eq!(max_gain, 0.0);
            }
            println!(
                "FULL_WEIGHT_BOUND,{schedule},{layout},{bin},{n},{full},{wins},{baseline:.9},{max_gain:.9},{extra_frozen:.9}"
            );
            let rows = strata[scope].iter().flatten();
            assert_eq!(rows.clone().map(|x| x.0).sum::<u32>(), old.hits[scope]);
            let sum: f64 = rows.map(|x| x.1).sum();
            assert!((sum - (strong.bits[scope] - old.bits[scope])).abs() < 1e-8);
            for (age, by_fill) in ["at_most_64", "over_64"].into_iter().zip(strata[scope]) {
                for (fill, (n, delta)) in ["1_to_7", "8_to_27", "full"].into_iter().zip(by_fill) {
                    let all = counts[scope];
                    println!(
                        "WEIGHT_HISTORY,{schedule},{layout},{bin},{age},{fill},{n},{all},{:.9}",
                        delta / f64::from(all)
                    );
                }
            }
        }
    }
    assert_eq!(direct.eligible, two_way.eligible);
    assert_eq!((direct.bits, counts), models.score_hybrid(stream));
    for (i, bin) in PRIOR_BINS.into_iter().enumerate() {
        let eligible = direct.eligible[i];
        assert!(direct.hits[i] <= eligible && two_way.hits[i] <= eligible);
        let n = counts[i];
        println!(
            "CACHE_PLACEMENT,{schedule},{bin},{n},{},{},{},{:.9},{:.9}",
            eligible,
            direct.hits[i],
            two_way.hits[i],
            direct.bits[i] / f64::from(n),
            two_way.bits[i] / f64::from(n),
        );
        let [f, d16, d32, t16, t32] = [
            frozen[i],
            direct.bits[i],
            direct_strong.bits[i],
            two_way.bits[i],
            two_strong.bits[i],
        ]
        .map(|sum| sum / f64::from(n));
        println!("CACHE_WEIGHT,{schedule},{bin},{n},{f:.9},{d16:.9},{d32:.9},{t16:.9},{t32:.9}");
    }
}

const PRIOR_BINS: [&str; 5] = [
    "all",
    "to_prose_64",
    "other_prose",
    "to_rust_64",
    "other_rust",
];

#[test]
#[ignore = "matched extra bytes for fixed coverage or online counts; requires SYNTHERA_HORIZON_DIR"]
fn heldout_ranked_prior_online_budget() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    let PriorBudgetModels {
        base,
        expanded,
        marginal,
        extra,
        ..
    } = &models;
    println!(
        "ONLINE_MEM,256,{},{},{extra},{ONLINE_BUDGET}",
        expanded.keys.len(),
        base.fitted_bytes(marginal)
    );
    let mutable = std::mem::size_of::<[LocalPriorSlot; HYBRID_SLOTS]>();
    let used = models.hybrid_extra + mutable;
    println!(
        "HYBRID_MEM,{},{},{mutable},{used},{}",
        models.hybrid.keys.len(),
        models.hybrid_extra,
        ONLINE_BUDGET - used,
    );

    let fixtures = [
        (
            "readme",
            "236007b0fe5ddc3edb72fb24055055486c2daa2263b8a72e1ae89437f14e3e16",
        ),
        (
            "research",
            "1a36d7c3bbe085a84ff0b25358ba6029138bee848ec8779e83f903cd0419a36c",
        ),
        (
            "net",
            "46d4a3e1a0584b4cf53208e03af5e5ba0e4bf1fc2f3b53610393bf38a86bb655",
        ),
        (
            "corpus",
            "82bd1189a64dfe1e02cd67f13184a7080c2c34e6333143da70fc80297fb02da6",
        ),
    ]
    .map(|(name, sha)| checked_input(root, name, 4096, sha));
    let segments = [
        (0, 256),
        (2, 768),
        (1, 1280),
        (3, 256),
        (0, 1536),
        (2, 768),
        (1, 512),
        (3, 1536),
    ];
    let labels = ["base", "expanded", "online"];

    for panel in 0..2 {
        let mut cursor = [2048 * panel; 4];
        let mut stream = Vec::new();
        for j in 0..segments.len() {
            let (source, len) = segments[if panel == 0 {
                j
            } else {
                segments.len() - 1 - j
            }];
            let end = cursor[source] + len;
            assert!(end <= 2048 * (panel + 1));
            stream.extend(
                fixtures[source][cursor[source]..end]
                    .iter()
                    .enumerate()
                    .map(|(pos, &byte)| {
                        let bin =
                            (if source < 2 { 1 } else { 3 }) + usize::from(j == 0 || pos >= 64);
                        (byte, bin)
                    }),
            );
            cursor[source] = end;
        }
        let schedule = format!("uneven,{panel}");
        models.print_hybrid_scores(&schedule, &stream);
        audit_prior_allocation(&models, &schedule, &stream);
        compare_prior_cache_placement(&models, &schedule, &stream);
        let arms = [(base, false), (expanded, false), (base, true)];
        for ((model, learn), label) in arms.into_iter().zip(labels) {
            let (bits, counts) = score_budget_arm(&stream, model, marginal, learn);
            assert_eq!(counts[0], 6912);
            for ((bin, n), value) in PRIOR_BINS.into_iter().zip(counts).zip(bits) {
                assert!(n > 0);
                println!(
                    "ONLINE_SCORE,{panel},{label},{bin},{n},{:.9}",
                    value / f64::from(n)
                );
            }
        }
        let mut timings = [[0_u128; 9]; 3];
        for round in 0..9 {
            for offset in 0..3 {
                let arm = (round + offset) % 3;
                let (model, learn) = arms[arm];
                let start = Instant::now();
                for _ in 0..16 {
                    black_box(score_budget_arm(black_box(&stream), model, marginal, learn));
                }
                timings[arm][round] = start.elapsed().as_nanos();
            }
        }
        for (label, mut ns) in labels.into_iter().zip(timings) {
            ns.sort_unstable();
            let per_byte = |i: usize| ns[i] as f64 / (16 * stream.len()) as f64;
            println!(
                "ONLINE_TIME,{panel},{label},{:.4},{:.4},{:.4}",
                per_byte(4),
                per_byte(0),
                per_byte(8)
            );
        }
    }
}

#[test]
#[ignore = "short-switch confirmation on pinned inputs; requires SYNTHERA_HORIZON_DIR"]
fn heldout_ranked_prior_switch_diagnostic() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    let PriorBudgetModels {
        base,
        expanded,
        marginal,
        extra,
        ..
    } = &models;
    assert_eq!(base.keys.len(), 256);
    assert_eq!(expanded.keys.len(), 332);
    assert_eq!(*extra, 4046);
    let sources = [
        (
            "data_notes",
            "5c997f18b835533b8e270dc2cb9061769baaa6d1b4c8ff70d42126832cb57c9d",
        ),
        (
            "security_notes",
            "56b4a97c87b783488a6038ac3cb34cbfc761ed803c01d7a5a45858ff1634222c",
        ),
        (
            "byte_example",
            "2baa4ca567b87d60cb7d4434c41956a5a00f9c7b0de97414f7bdf8c9872c5680",
        ),
        (
            "studio_app",
            "c10f37984c423cb37d4965d9de9f4a0df5420a3820a4050974352b943f577249",
        ),
    ]
    .map(|(name, sha)| checked_input(root, name, 1536, sha));
    for panel in 0..2 {
        for block in [96, 384] {
            let stream = prior_switch_stream(&sources, panel, block);
            let schedule = format!("switch,{panel},{block}");
            models.print_hybrid_scores(&schedule, &stream);
            audit_prior_allocation(&models, &schedule, &stream);
            compare_prior_cache_placement(&models, &schedule, &stream);
            let (fixed, counts) = score_budget_arm(&stream, base, marginal, false);
            let (expanded, expanded_counts) = score_budget_arm(&stream, expanded, marginal, false);
            assert_eq!(counts, expanded_counts);
            assert_eq!(counts[0], 3072);
            let mut local = [LocalPriorSlot::default(); 128];
            let mut last = [None::<usize>; 128];
            let mut diag = [[(0_u32, 0.0); 3]; 2];
            let (online, online_counts) = score_prior_budget(
                &stream,
                base,
                marginal,
                Some(&mut local),
                |i, touched, p0, p| {
                    let block_start = i / block * block;
                    let bucket = match touched {
                        Some((slot, hit)) => {
                            let bucket = if hit {
                                if last[slot].unwrap() < block_start {
                                    1
                                } else {
                                    2
                                }
                            } else {
                                0
                            };
                            last[slot] = Some(i);
                            bucket
                        }
                        None => 0,
                    };
                    // Auditing only. Last-touch timestamps and the join offset
                    // are never consumed by the models or their reset logic.
                    if i >= block && i - block_start < 64 {
                        let into = usize::from(stream[i].1 == 3);
                        diag[into][bucket].0 += 1;
                        diag[into][bucket].1 += p0.log2() - p.log2();
                    }
                },
            );
            assert_eq!(counts, online_counts);
            // The audit does not affect the prediction path.
            assert_eq!(online, score_budget_arm(&stream, base, marginal, true).0);
            for (bin, label) in PRIOR_BINS.into_iter().enumerate() {
                let n = counts[bin];
                let [f, e, o] =
                    [fixed[bin], expanded[bin], online[bin]].map(|bits| bits / f64::from(n));
                println!("SWITCH_SCORE,{panel},{block},{label},{n},{f:.9},{e:.9},{o:.9}");
            }
            for (direction, group) in ["prose", "rust"].into_iter().zip(diag) {
                let n: u32 = group.iter().map(|(n, _)| n).sum();
                assert_eq!(n, counts[if direction == "prose" { 1 } else { 3 }]);
                for (label, (size, excess)) in ["no_match", "last_before", "last_within"]
                    .into_iter()
                    .zip(group)
                {
                    println!(
                        "SWITCH_SUPPORT,{panel},{block},{direction},{label},{size},{:.9}",
                        excess / f64::from(n)
                    );
                }
            }
        }
    }
}

fn prior_switch_stream(sources: &[Vec<u8>; 4], panel: usize, block: usize) -> Vec<(u8, usize)> {
    let first = panel * 768;
    let mut order = [0, 2, 1, 3];
    if panel == 1 {
        order.reverse();
    }
    let mut stream = Vec::with_capacity(3072);
    for at in (first..first + 768).step_by(block) {
        for source in order {
            let first_block = stream.is_empty();
            let into = if source < 2 { 1 } else { 3 };
            stream.extend(
                sources[source][at..at + block]
                    .iter()
                    .enumerate()
                    .map(|(pos, &byte)| (byte, into + usize::from(first_block || pos >= 64))),
            );
        }
    }
    stream
}

#[test]
#[ignore = "frozen-allocation transfer on new pinned excerpts; requires SYNTHERA_HORIZON_DIR"]
fn heldout_ranked_prior_allocation_transfer() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    let sources = [
        (
            "transfer_agents",
            "180ce47d5fe1767829ad0b98d01be0c362ff589acd5637ea3ec04f5bdc358dda",
        ),
        (
            "transfer_readme_tail",
            "6a7a8da6fe7344cdf82f1b1bea5a38751bdef2e4318d1fe86da90c39aeb19049",
        ),
        (
            "transfer_calibrate",
            "7fdbd57eed705788fc04569c80faee40c27d1142b37f7349b2ba972642448389",
        ),
        (
            "transfer_tests",
            "8b516d69a089b0868adbe77d31dc12f2c9b79e08738a3708d6105dec357276e4",
        ),
    ]
    .map(|(name, sha)| checked_input(root, name, 1536, sha));

    for panel in 0..2 {
        for block in [96, 384] {
            let stream = prior_switch_stream(&sources, panel, block);
            let base = score_budget_arm(&stream, &models.base, &models.marginal, false);
            let frozen = score_budget_arm(&stream, &models.expanded, &models.marginal, false);
            let online = score_budget_arm(&stream, &models.base, &models.marginal, true);
            let hybrid = models.score_hybrid(&stream);
            let schedule = format!("transfer,{panel},{block}");
            audit_prior_allocation(&models, &schedule, &stream);
            compare_prior_cache_placement(&models, &schedule, &stream);
            assert_eq!(base.1[0], 3072);
            for (loss, counts) in [frozen, online, hybrid] {
                assert_eq!(counts, base.1);
                assert!(loss.iter().all(|value| value.is_finite()));
            }
            for (i, label) in PRIOR_BINS.into_iter().enumerate() {
                let n = base.1[i];
                assert!(n > 0);
                let [b, f, o, h] = [base.0[i], frozen.0[i], online.0[i], hybrid.0[i]]
                    .map(|bits| bits / f64::from(n));
                println!("TRANSFER_SCORE,{panel},{block},{label},{n},{b:.9},{f:.9},{o:.9},{h:.9}");
            }
        }
    }
}

// Exact single-key Bernoulli control. This is an evaluator oracle, never
// knowledge available to the cache and not a natural byte-stream model.
fn binary_count_mass(n: usize, q: f64) -> Vec<f64> {
    let mut mass = vec![(1.0 - q).powi(n as i32)];
    for k in 0..n {
        mass.push(mass[k] * ((n - k) as f64 / (k + 1) as f64) * (q / (1.0 - q)));
    }
    assert!((mass.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    mass
}

fn saturated_weight_control(before: f64, after: f64, observed_after: usize) -> [f64; 2] {
    const RING: usize = 28;
    let old = binary_count_mass(RING - observed_after, before);
    let new = binary_count_mass(observed_after, after);
    let mut score = [0.0; 2];
    for (x, m1) in old.into_iter().enumerate() {
        for (y, &m2) in new.iter().enumerate() {
            let mut slot = LocalPriorSlot::default();
            for i in 0..RING {
                slot.observe(7, u8::from(i < x + y));
            }
            let (p16, p32) = (slot.predict::<16>(7, 1, 0.5), slot.predict::<32>(7, 1, 0.5));
            for (k, p) in [p16, p32].into_iter().enumerate() {
                score[k] -= m1 * m2 * (after * p.log2() + (1.0 - after) * (1.0 - p).log2());
            }
        }
    }
    score
}

#[test]
fn saturated_prior_weight_has_opposite_effect_under_calibration_and_shift() {
    let scenarios = [
        ("stationary_calibrated", 0.5, 0.5),
        ("stationary_shifted", 0.875, 0.875),
        ("shift_away", 0.5, 0.875),
        ("shift_back", 0.875, 0.5),
    ];
    for (label, before, after) in scenarios {
        for t in [0, 7, 14, 28] {
            let [k16, k32] = saturated_weight_control(before, after, t);
            let oracle = -after * after.log2() - (1.0 - after) * (1.0 - after).log2();
            assert!(k16 >= oracle && k32 >= oracle);
            if after == 0.5 {
                assert!(k32 < k16);
            } else if before == after || t == 28 {
                assert!(k16 < k32);
            }
            if before != after && t == 28 {
                assert_eq!([k16, k32], saturated_weight_control(after, after, 0));
            }
            println!(
                "SATURATED_CONTROL,{label},{t},{oracle:.9},{k16:.9},{k32:.9},{:.9}",
                k32 - k16
            );
        }
    }
}

#[test]
fn chronological_halves_bound_weight_choice_beyond_saturated_counts() {
    // Balanced, synthetic alternatives with identical occupancy and total
    // count laws: 14 observations from each regime, in opposite order.
    // All minima are evaluator bounds on choosing an existing weight, not
    // a gate to use on unknown, potentially nonbinary streams.
    const HALF: usize = 14;
    const KEY: u16 = 7;
    let calibrated = binary_count_mass(HALF, 0.5);
    let shifted = binary_count_mass(HALF, 0.875);
    let conditional_loss: [[[f64; 2]; 2]; 2 * HALF + 1] = std::array::from_fn(|count| {
        let mut slot = LocalPriorSlot::default();
        for i in 0..2 * HALF {
            slot.observe(KEY, u8::from(i < count));
        }
        let p = [
            slot.predict::<16>(KEY, 1, 0.5),
            slot.predict::<32>(KEY, 1, 0.5),
        ];
        [0.875, 0.5].map(|q| p.map(|v| -q * v.log2() - (1.0 - q) * (1.0 - v).log2()))
    });

    let best = |loss: [f64; 2]| loss[0].min(loss[1]);
    let mut count_mass = [[0.0; 2]; 2 * HALF + 1];
    let mut by_count = [[0.0; 2]; 2 * HALF + 1];
    let mut by_world = [[0.0; 2]; 2];
    let mut ordered = 0.0;
    for x in 0..=HALF {
        for y in 0..=HALF {
            let count = x + y;
            let mass = [calibrated[x] * shifted[y], shifted[x] * calibrated[y]];
            let mut pair = [0.0; 2];
            for (world, m) in mass.into_iter().enumerate() {
                count_mass[count][world] += m;
                for (arm, loss) in pair.iter_mut().enumerate() {
                    let weighted = 0.5 * m * conditional_loss[count][world][arm];
                    *loss += weighted;
                    by_world[world][arm] += weighted;
                }
            }
            for (sum, loss) in by_count[count].iter_mut().zip(pair) {
                *sum += loss;
            }
            ordered += best(pair);
        }
    }
    assert!(count_mass.iter().all(|[a, b]| (a - b).abs() < 1e-12));
    let counts: f64 = by_count.into_iter().map(best).sum();
    let fixed = [0, 1].map(|arm| by_world.iter().map(|row| row[arm]).sum::<f64>());
    let known_world: f64 = by_world.into_iter().map(best).sum();
    assert!(known_world <= ordered && ordered < counts && counts < best(fixed));
    assert!((counts - ordered) > 0.01);
    assert!(best(fixed) - counts < 0.001);
    println!(
        "CHRONOLOGY_CONTROL,fixed16={:.9},fixed32={:.9},counts={counts:.9},ordered={ordered:.9},known_world={known_world:.9}",
        fixed[0], fixed[1]
    );
}

const EXTERNAL_LEGAL_EXCERPTS: [(&str, &str); 4] = [
    (
        "Apache-2.0",
        "d3d4204c5945ff7ac784118bab19298a96a193393b5cb4519580a347bfe34ac8",
    ),
    (
        "Artistic",
        "845edde5ea03dd803f2867e76a4bf5887f8537fc0efcae5e95e72806eab2b482",
    ),
    (
        "GFDL-1.3",
        "9637529cc0b601a184f4e7648b97a542a0bb89eceeee8b58fe31f8cfd3501ad3",
    ),
    (
        "MPL-2.0",
        "4898eff46016e92feb028caf4544eece7440e7fccabd6c48c8312e3e9145ccbc",
    ),
];

const EXTERNAL_PYTHON_EXCERPTS: [(&str, &str); 4] = [
    (
        "calendar",
        "21ca73d6f9f075f81524a25cdcb04db848505736b1a71074dc64f5928ef3582a",
    ),
    (
        "difflib",
        "135cc2b01af0bc2a3478508c9aeeb412df42e028a11d59d47ea668f5626ca6b9",
    ),
    (
        "statistics",
        "2302a9fd84693c2ffb62e5f60bf8437903e119fab1ddd83f2cfe29bff3489a10",
    ),
    (
        "textwrap",
        "b51dde8b43da792e553358269ba3804d30685d26744f81caac6555c88a179698",
    ),
];

#[test]
#[ignore = "external legal-text transfer on pinned local excerpts; requires SYNTHERA_HORIZON_DIR"]
fn heldout_external_legal_prior_transfer() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    let fit = backoff_fit(root);
    let fit_rust = checked_input(
        root,
        "fit_rust",
        32_768,
        "d28858291b91747d79114e1140618e5073b9d797829e891ba50f00e76b25b903",
    );
    let seen: std::collections::BTreeSet<_> = fit.windows(64).chain(fit_rust.windows(64)).collect();

    fn cache<const WAYS: usize>(models: &PriorBudgetModels, stream: &[(u8, usize)]) -> [f64; 3] {
        let mut local16 = [LocalPriorSlot::default(); HYBRID_SLOTS];
        let mut local32 = local16;
        let mut trace = Vec::with_capacity(stream.len());
        let (fixed, n) = score_prior_budget_history::<WAYS, 16>(
            stream,
            &models.hybrid,
            &models.marginal,
            Some(&mut local16),
            |_, event, _, p| trace.push((event, p)),
        );
        let mut full = 0;
        let mut saved = 0.0;
        score_prior_budget_history::<WAYS, 32>(
            stream,
            &models.hybrid,
            &models.marginal,
            Some(&mut local32),
            |i, event, _, p| {
                assert_eq!(event, trace[i].0);
                if event.is_some_and(|(_, used)| used == 28) {
                    full += 1;
                    saved += (p.log2() - trace[i].1.log2()).max(0.0);
                }
            },
        );
        assert_eq!(n[0] as usize, stream.len());
        [
            fixed[0] / f64::from(n[0]),
            f64::from(full),
            saved / f64::from(n[0]),
        ]
    }

    for (label, digest) in EXTERNAL_LEGAL_EXCERPTS {
        let data = checked_input(root, &format!("legal-{label}"), 4096, digest);
        assert!(data.windows(64).all(|window| !seen.contains(window)));
        // Each file is scored cold, once, without artificial switches.
        let stream: Vec<_> = data.into_iter().map(|byte| (byte, 2)).collect();
        let [base, frozen, online] = [
            (&models.base, false),
            (&models.expanded, false),
            (&models.base, true),
        ]
        .map(|(model, learn)| {
            let (bits, n) = score_budget_arm(&stream, model, &models.marginal, learn);
            assert_eq!(n[0], 4096);
            bits[0] / f64::from(n[0])
        });
        let [direct, full_d, ceiling_d] = cache::<1>(&models, &stream);
        let [two_way, full_t, ceiling_t] = cache::<2>(&models, &stream);
        let (immediate, hits_i) = score_pending_prior::<false>(&models, &stream);
        let (deferred, hits_f) = score_pending_prior::<true>(&models, &stream);
        println!(
            "LEGAL_TRANSFER,{label},4096,{base:.9},{frozen:.9},{online:.9},{direct:.9},{two_way:.9},{immediate:.9},{deferred:.9},{hits_i},{hits_f},{full_d:.0},{full_t:.0},{ceiling_d:.9},{ceiling_t:.9}"
        );
    }
}

#[test]
#[ignore = "external Python source transfer on pinned installed excerpts; requires SYNTHERA_HORIZON_DIR"]
fn heldout_external_python_prior_transfer() {
    external_python_prior_transfer(false);
}

#[test]
#[ignore = "matched cache reset on pinned installed excerpts; requires SYNTHERA_HORIZON_DIR"]
fn heldout_external_python_matched_reset() {
    external_python_prior_transfer(true);
}

fn external_python_prior_transfer(matched_reset: bool) {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    let fit = backoff_fit(root);
    let fit_rust = checked_input(
        root,
        "fit_rust",
        32_768,
        "d28858291b91747d79114e1140618e5073b9d797829e891ba50f00e76b25b903",
    );
    let seen: std::collections::BTreeSet<_> = fit.windows(64).chain(fit_rust.windows(64)).collect();
    for (label, digest) in EXTERNAL_PYTHON_EXCERPTS {
        let data = checked_input(root, &format!("python-{label}"), 4096, digest);
        assert!(data.windows(64).all(|window| !seen.contains(window)));
        if matched_reset {
            compare_python_cache_reset(label, &models, &data);
            continue;
        }
        let stream: Vec<_> = data
            .into_iter()
            .enumerate()
            .map(|(i, byte)| (byte, 1 + usize::from(i >= 512)))
            .collect();

        let (base, n) = score_budget_arm(&stream, &models.base, &models.marginal, false);
        let (frozen, measured) =
            score_budget_arm(&stream, &models.expanded, &models.marginal, false);
        assert_eq!(n, measured);
        let mut covered = [0_u32; 5];
        let mut eligible = [0_u32; 5];
        let mut hits = [0_u32; 5];
        let mut local = [LocalPriorSlot::default(); 128];
        let (online, measured) = score_prior_budget(
            &stream,
            &models.base,
            &models.marginal,
            Some(&mut local),
            |i, hit, _, _| {
                let bin = stream[i].1;
                let extra = if i < 2 {
                    false
                } else {
                    let key = u16::from_be_bytes([stream[i - 2].0, stream[i - 1].0]);
                    hit.is_none() && models.expanded.keys.binary_search(&key).is_ok()
                };
                for scope in [0, bin] {
                    covered[scope] += u32::from(extra);
                    eligible[scope] += u32::from(hit.is_some());
                    hits[scope] += u32::from(hit.is_some_and(|(_, exact)| exact));
                }
            },
        );
        assert_eq!(n, measured);
        assert_eq!(n, [4096, 512, 3584, 0, 0]);
        for (i, phase) in ["all", "first512", "rest"].into_iter().enumerate() {
            assert!(hits[i] <= eligible[i] && covered[i] + eligible[i] <= n[i]);
            let [b, f, o] = [base[i], frozen[i], online[i]].map(|bits| bits / f64::from(n[i]));
            println!(
                "PYTHON_TRANSFER,{label},{phase},{},{},{},{},{b:.9},{f:.9},{o:.9}",
                n[i], covered[i], eligible[i], hits[i]
            );
        }
    }
}

fn compare_python_cache_reset(label: &str, models: &PriorBudgetModels, data: &[u8]) {
    const RESET_AT: usize = 512;
    let stream: Vec<_> = data
        .iter()
        .enumerate()
        .map(|(i, &byte)| {
            let bin = match i {
                0..=511 => 1,
                512..=639 => 2,
                640..=1023 => 3,
                _ => 4,
            };
            (byte, bin)
        })
        .collect();
    let mut cache = [LocalPriorSlot::default(); 128];
    let mut carry = Vec::with_capacity(data.len());
    let (carried, n) = score_prior_budget_history::<1, 16>(
        &stream,
        &models.base,
        &models.marginal,
        Some(&mut cache),
        |_, _, base, p| carry.push((base, p)),
    );
    cache.fill(LocalPriorSlot::default());
    let (reset, measured) = score_prior_budget_with_reset::<1, 16>(
        &stream,
        &models.base,
        &models.marginal,
        Some(&mut cache),
        Some(RESET_AT),
        |i, event, base, p| {
            assert_eq!(base.to_bits(), carry[i].0.to_bits());
            if i < RESET_AT {
                assert_eq!(p.to_bits(), carry[i].1.to_bits());
            } else if i == RESET_AT {
                assert_eq!(p.to_bits(), base.to_bits());
                assert!(event.is_none_or(|(_, count)| count == 0));
            }
        },
    );
    assert_eq!(n, measured);
    let (fixed, measured) = score_budget_arm(&stream, &models.expanded, &models.marginal, false);
    assert_eq!(n, measured);
    assert_eq!(n, [4096, 512, 128, 384, 3072]);
    for (phase, range) in [
        ("post512", 2..5),
        ("first128", 2..3),
        ("next384", 3..4),
        ("tail3072", 4..5),
    ] {
        let count: u32 = n[range.clone()].iter().sum();
        let [c, r, f] = [carried, reset, fixed]
            .map(|x| x[range.clone()].iter().sum::<f64>() / f64::from(count));
        println!("CACHE_RESET,{label},{phase},{count},{c:.9},{r:.9},{f:.9}");
    }
}

#[test]
#[ignore = "release-only wall time on pinned external excerpts; requires SYNTHERA_HORIZON_DIR"]
fn heldout_external_prior_timing() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    let fit = backoff_fit(root);
    let fit_rust = checked_input(
        root,
        "fit_rust",
        32_768,
        "d28858291b91747d79114e1140618e5073b9d797829e891ba50f00e76b25b903",
    );
    let seen: std::collections::BTreeSet<_> = fit.windows(64).chain(fit_rust.windows(64)).collect();
    for (group, files) in [
        ("legal", EXTERNAL_LEGAL_EXCERPTS),
        ("python", EXTERNAL_PYTHON_EXCERPTS),
    ] {
        for (label, digest) in files {
            let data = checked_input(root, &format!("{group}-{label}"), 4096, digest);
            assert!(data.windows(64).all(|window| !seen.contains(window)));
            let stream: Vec<_> = data.into_iter().map(|byte| (byte, 2)).collect();
            time_external_prior_arms(group, label, &models, &stream);
        }
    }
}

fn time_external_prior_arms(
    group: &str,
    label: &str,
    models: &PriorBudgetModels,
    stream: &[(u8, usize)],
) {
    const ROUNDS: usize = 9;
    const REPEATS: usize = 64;
    let arms = [(&models.expanded, false), (&models.base, true)];
    let score = |arm: usize| {
        let (model, learn) = arms[arm];
        score_budget_arm(black_box(stream), model, &models.marginal, learn)
    };
    // Prime instruction/data caches and retain deterministic scores separately.
    let [fixed, online] = [0, 1].map(|arm| {
        let (bits, n) = score(arm);
        assert_eq!(n[0] as usize, stream.len());
        bits[0] / f64::from(n[0])
    });
    println!(
        "EXTERNAL_COST_SCORE,{group},{label},{},{fixed:.9},{online:.9}",
        stream.len()
    );
    let mut timings = [[0_u128; 2]; ROUNDS];
    for (round, time) in timings.iter_mut().enumerate() {
        for offset in 0..2 {
            let arm = (round + offset) % 2;
            let start = Instant::now();
            for _ in 0..REPEATS {
                black_box(score(arm));
            }
            time[arm] = start.elapsed().as_nanos();
        }
        let n = (REPEATS * stream.len()) as f64;
        let [f, o] = time.map(|x| x as f64 / n);
        println!(
            "EXTERNAL_COST_TIME,{group},{label},{round},{f:.4},{o:.4},{:.6}",
            o / f
        );
    }
}

const EXTERNAL_METADATA_EXCERPTS: [(&str, &str); 8] = [
    (
        "charset-normalizer",
        "208a6f95e65e9315cfffee5c6a3d1df31c92d290f1c160b4547087fd71b882b6",
    ),
    (
        "fonttools",
        "53da61a9c7962538b8dee9d6be9bc02b738ef852542a2247bf5bfbe258dcee42",
    ),
    (
        "more-itertools",
        "398f1d5d3e549eae3fe8d0f373be9eeb1922d83841fe369212f8a526c6bbdac8",
    ),
    (
        "pdfplumber",
        "a4dbad8c131a5da155fd55e463adbfd20ffe279e732cc1371907fe82518fc36a",
    ),
    (
        "pydantic",
        "ca28f6487346ac131d56af7961b3ca58e7845ef20f99acad72ab251941cbd25f",
    ),
    (
        "pypdfium2",
        "0715296a1a64d8fd825dfce56d6cd3ebf70aa9def6e26acb96566d887f2abd46",
    ),
    (
        "svgelements",
        "3951b0a213db91e7de89e65839d2c3b502a2f46ad79d2f39baa34d769ae92293",
    ),
    (
        "yarl",
        "e6deed8fa2b9fb6fc5719a55ed9003c4c4d8ea16675b5c60b1594a2e52f7cf97",
    ),
];

#[test]
#[ignore = "longer pinned package descriptions; requires SYNTHERA_HORIZON_DIR"]
fn heldout_external_metadata_prior_transfer() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    let fit = backoff_fit(root);
    let fit_rust = checked_input(
        root,
        "fit_rust",
        32_768,
        "d28858291b91747d79114e1140618e5073b9d797829e891ba50f00e76b25b903",
    );
    let seen: std::collections::BTreeSet<_> = fit.windows(64).chain(fit_rust.windows(64)).collect();
    for (label, digest) in EXTERNAL_METADATA_EXCERPTS {
        let data = checked_input(root, &format!("metadata-{label}"), 32_768, digest);
        assert!(data.windows(64).all(|w| !seen.contains(w)));
        compare_external_carry("METADATA_TRANSFER", label, &models, &data);
    }
}

const EXTERNAL_NATIVE_EXCERPTS: [(&str, &str); 4] = [
    (
        "qgis-install",
        "c70b1e8126e20472f50a29889131fbeb2876c9f7e2caa7012068a2add5f981fe",
    ),
    (
        "vim-version9",
        "ef599659406e0f1b7a2477931f51a0971503b5ea55f7235385f544ff3e639424",
    ),
    (
        "inkscape-authors",
        "c6985f022c61079b0d4bf8594fada656f7010edef742a5b767dafdef28e559e5",
    ),
    (
        "prrte-cli",
        "7d77587270053f4a8e25a6ceabc185eee4ae7e400dbd06f9c764593b56f42555",
    ),
];

#[test]
#[ignore = "pinned external application docs; requires SYNTHERA_HORIZON_DIR"]
fn heldout_external_native_prior_transfer() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    let fit = backoff_fit(root);
    let fit_rust = checked_input(
        root,
        "fit_rust",
        32_768,
        "d28858291b91747d79114e1140618e5073b9d797829e891ba50f00e76b25b903",
    );
    let fit_windows: std::collections::BTreeSet<_> =
        fit.windows(64).chain(fit_rust.windows(64)).collect();
    for (label, digest) in EXTERNAL_NATIVE_EXCERPTS {
        let data = checked_input(root, &format!("native-{label}"), 32_768, digest);
        assert!(
            data.windows(64).all(|w| !fit_windows.contains(w)),
            "{label}"
        );
        compare_external_carry("NATIVE_TRANSFER", label, &models, &data);
    }
}

#[test]
#[ignore = "matched prequential context-order control on pinned external docs"]
fn heldout_external_online_context_order() {
    external_online_context_order(compare_online_context_order);
}

#[test]
#[ignore = "collision attribution on pinned external docs; not a memory-matched candidate"]
fn heldout_external_online_collision_replay() {
    external_online_context_order(replay_key_collisions);
}

#[test]
#[ignore = "matched 4096-byte dedicated-slot probe on pinned external docs"]
fn heldout_external_online_static_slots() {
    external_online_context_order(compare_static_slots);
}

fn external_online_context_order(compare: fn(&PriorBudgetModels, &str, &str, &[u8])) {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    for (cohort, excerpts) in [
        ("native", EXTERNAL_NATIVE_EXCERPTS.as_slice()),
        ("metadata", EXTERNAL_METADATA_EXCERPTS.as_slice()),
    ] {
        for &(label, digest) in excerpts {
            let d = checked_input(root, &format!("{cohort}-{label}"), 32_768, digest);
            compare(&models, cohort, label, &d);
        }
    }
}

fn compare_online_context_order(
    models: &PriorBudgetModels,
    cohort: &str,
    label: &str,
    data: &[u8],
) {
    // All arms carry the same frozen two-byte prior. Only the cache key
    // differs; update the short-key arm only where the long-key arm observes.
    let stream: Vec<_> = data
        .iter()
        .enumerate()
        .map(|(i, &b)| (b, if i < 4096 { 1 } else { 2 }))
        .collect();
    let (fixed, n) = score_budget_arm(&stream, &models.expanded, &models.marginal, false);
    let mut previous = 0_u8;
    let mut long = [LocalPriorSlot::default(); 128];
    let mut short = [LocalPriorSlot::default(); 128];
    assert_eq!(std::mem::size_of_val(&short), ONLINE_BUDGET);
    assert_eq!(std::mem::size_of_val(&long), ONLINE_BUDGET);
    let mut audit = [[0.0; 2]; 3];
    let mut hits = [[0_u32; 2]; 3];
    let (long_bits, long_n) = score_prior_budget_history::<1, 16>(
        &stream,
        &models.base,
        &models.marginal,
        Some(&mut long),
        |i, event, base, long_p| {
            let (byte, bin) = stream[i];
            let (short_p, short_used, long_used) = if let Some((_, long_used)) = event {
                assert!(i >= 2);
                let key = u16::from(previous);
                let (short_p, short_used) = step_prior_cache::<1, 16>(
                    &mut short,
                    local_prior_index(key, 25),
                    key,
                    byte,
                    base,
                );
                (short_p, short_used, long_used)
            } else {
                assert_eq!(long_p.to_bits(), base.to_bits());
                (base, 0, 0)
            };
            assert!(short_p > 0.0 && short_p <= 1.0);
            for scope in [0, bin] {
                audit[scope][0] -= base.log2();
                audit[scope][1] -= short_p.log2();
                hits[scope][0] += u32::from(short_used > 0);
                hits[scope][1] += u32::from(long_used > 0);
            }
            previous = byte;
        },
    );
    assert_eq!(n, long_n);
    assert_eq!(n, [32_768, 4096, 28_672, 0, 0]);
    for (i, scope) in ["all", "first4k", "last28k"].into_iter().enumerate() {
        let [b, f, s, l] =
            [audit[i][0], fixed[i], audit[i][1], long_bits[i]].map(|sum| sum / f64::from(n[i]));
        let [short_hits, long_hits] = hits[i];
        println!(
            "ONLINE_CONTEXT_ORDER,{cohort},{label},{scope},{},{b:.9},{f:.9},{s:.9},{l:.9},{short_hits},{long_hits}",
            n[i],
        );
    }
}

fn replay_key_collisions(models: &PriorBudgetModels, cohort: &str, label: &str, data: &[u8]) {
    // Two pooled-key arrays for the bounded replay and the direct reference;
    // the long direct reference indexes the same 256 admitted frozen rows.
    assert_eq!(models.base.keys.len(), 256);
    let stream: Vec<_> = data.iter().map(|&b| (b, 1)).collect();
    let mut bounded_two = [LocalPriorSlot::default(); 128];
    let mut bounded_one = [LocalPriorSlot::default(); 128];
    let mut direct_one = [LocalPriorSlot::default(); 256];
    let mut direct_two = [LocalPriorSlot::default(); 256];
    assert_eq!(std::mem::size_of_val(&bounded_two), ONLINE_BUDGET);
    assert_eq!(std::mem::size_of_val(&bounded_one), ONLINE_BUDGET);
    assert_eq!(std::mem::size_of_val(&direct_two), 2 * ONLINE_BUDGET);
    assert_eq!(std::mem::size_of_val(&direct_one), 2 * ONLINE_BUDGET);
    let mut history = 0_u16;
    let mut audit_bits = [0.0; 3];
    let mut hits = [0_u32; 4];
    let mut collision_bits = [0.0; 2];
    let mut missed = [0_u32; 2];
    let (bounded_long_bits, n) = score_prior_budget_history::<1, 16>(
        &stream,
        &models.base,
        &models.marginal,
        Some(&mut bounded_two),
        |i, active, base, long| {
            let byte = data[i];
            if let Some((_, bounded_used)) = active {
                let low = history & 0xff;
                let row = models.base.keys.binary_search(&history).unwrap();
                let (p1, n1) = step_prior_cache::<1, 16>(
                    &mut bounded_one,
                    local_prior_index(low, 25),
                    low,
                    byte,
                    base,
                );
                let (p2, n2) =
                    step_prior_cache::<1, 16>(&mut direct_one, usize::from(low), low, byte, base);
                let (p3, n3) = step_prior_cache::<1, 16>(&mut direct_two, row, history, byte, base);
                assert!(n1 <= n2 && bounded_used <= n3);
                if n1 == n2 {
                    assert_eq!(p1.to_bits(), p2.to_bits());
                }
                if bounded_used == n3 {
                    assert_eq!(long.to_bits(), p3.to_bits());
                }
                for (out, p) in audit_bits.iter_mut().zip([p1, p2, p3]) {
                    *out -= p.log2();
                }
                for (out, used) in hits.iter_mut().zip([n1, bounded_used, n2, n3]) {
                    *out += u32::from(used > 0);
                }
                for (arm, (n, direct, bounded, unbounded)) in
                    [(n1, n2, p1, p2), (bounded_used, n3, long, p3)]
                        .into_iter()
                        .enumerate()
                {
                    if n < direct {
                        missed[arm] += 1;
                        collision_bits[arm] += unbounded.log2() - bounded.log2();
                    }
                }
            } else {
                for out in &mut audit_bits {
                    *out -= base.log2();
                }
            }
            history = (history << 8) | u16::from(byte);
        },
    );
    let [b1, b2, d1, d2] = [
        audit_bits[0],
        bounded_long_bits[0],
        audit_bits[1],
        audit_bits[2],
    ];
    assert!(((b1 - d1) - collision_bits[0]).abs() < 1e-7);
    assert!(((b2 - d2) - collision_bits[1]).abs() < 1e-7);
    let [b1, b2, d1, d2] = [b1, b2, d1, d2].map(|x| x / f64::from(n[0]));
    let [h1, h2, u1, u2] = hits;
    let [m1, m2] = missed;
    println!(
        "COLLISION_REPLAY,{cohort},{label},{},{b1:.9},{b2:.9},{d1:.9},{d2:.9},{h1},{h2},{u1},{u2},{m1},{m2}",
        n[0],
    );
}

#[derive(Clone, Copy, Default)]
struct DedicatedPriorSlot {
    bytes: [u8; 28],
    len: u8,
    next: u8,
}

impl DedicatedPriorSlot {
    fn step(&mut self, byte: u8, base: f64) -> (f64, bool) {
        let hit = self.len > 0;
        let p = if hit {
            let matches = self.bytes[..usize::from(self.len)]
                .iter()
                .filter(|&&b| b == byte)
                .count();
            (matches as f64 + 16.0 * base) / (f64::from(self.len) + 16.0)
        } else {
            base
        };
        self.bytes[usize::from(self.next)] = byte;
        self.next = (self.next + 1) % self.bytes.len() as u8;
        self.len = (self.len + 1).min(self.bytes.len() as u8);
        (p, hit)
    }
}

struct StaticPriorSlots {
    row_to_slot: [u8; 256],
    slots: [DedicatedPriorSlot; 128],
}

struct MixedPriorSlots {
    mask: [u64; 4],
    dedicated: [DedicatedPriorSlot; 64],
    shared: [LocalPriorSlot; 64],
}

impl MixedPriorSlots {
    fn step(&mut self, row: usize, key: u16, byte: u8, base: f64) -> (f64, bool) {
        let word = row / 64;
        let bit = 1_u64 << (row % 64);
        if self.mask[word] & bit == 0 {
            let (p, used) = step_prior_cache::<1, 16>(
                &mut self.shared,
                local_prior_index(key, 26),
                key,
                byte,
                base,
            );
            return (p, used != 0);
        }
        let rank = self.mask[..word]
            .iter()
            .map(|w| w.count_ones())
            .sum::<u32>()
            + (self.mask[word] & (bit - 1)).count_ones();
        self.dedicated[rank as usize].step(byte, base)
    }
}

const FRESH_STRUCTURED_EXCERPTS: [(&str, &str); 4] = [
    (
        "gdal-datum",
        "04f5574a371e7ad75ee58ff631c7fca31c65b1ee5f50b86f655824ed8b1c3441",
    ),
    (
        "unicode-names",
        "1b3e97378ee1943f0c669f366276909241b3cf300fe12660c3f3e833aec26cc6",
    ),
    (
        "libstdcpp-vector",
        "8a4e4e649ba6627dc3633826114e09a46158dc39915c16fa8f487f4aadb47f52",
    ),
    (
        "pgfplots-macros",
        "1d4feb1a231053fb152cef542a979c6beaed2900c2565a5ced160dc89338d01e",
    ),
];

#[test]
#[ignore = "one predeclared mixed-cache split on fresh pinned structured text"]
fn heldout_external_online_mixed_slots() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    let fit = backoff_fit(root);
    let fit_rust = checked_input(
        root,
        "fit_rust",
        32_768,
        "d28858291b91747d79114e1140618e5073b9d797829e891ba50f00e76b25b903",
    );
    let seen: std::collections::BTreeSet<_> = fit.windows(64).chain(fit_rust.windows(64)).collect();
    for (label, digest) in FRESH_STRUCTURED_EXCERPTS {
        let data = checked_input(root, &format!("fresh-{label}"), 32_768, digest);
        assert!(data.windows(64).all(|w| !seen.contains(w)), "{label}");
        compare_slot_allocation(&models, "structured", label, &data, true);
    }
}

const INKSCAPE_LOCALES: [(&str, &str); 4] = [
    (
        "de",
        "c01bee5e1944f31cb1d4a0a51a4e9f3442386b85a8c22da0f31d5c771987dd08",
    ),
    (
        "es",
        "04c72f22beb0fb15027ad77ffdf18d9c3135e016f6cff7050fb62ac89472719f",
    ),
    (
        "ru",
        "c83de757724a586c8f151b0ecc193858277a3b9c528746bfbfd6b4b3f886906b",
    ),
    (
        "ja",
        "77d8e60df3537e8f5b6534ba13daf00d1e155516c7fad6aa2ea179dd0bc7408c",
    ),
];

#[test]
#[ignore = "unchanged mixed allocation on pinned localized application messages"]
fn heldout_external_online_locale_transfer() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    let fit = backoff_fit(root);
    let fit_rust = checked_input(
        root,
        "fit_rust",
        32_768,
        "d28858291b91747d79114e1140618e5073b9d797829e891ba50f00e76b25b903",
    );
    let seen: std::collections::BTreeSet<_> = fit.windows(64).chain(fit_rust.windows(64)).collect();
    for (locale, digest) in INKSCAPE_LOCALES {
        let data = checked_input(root, &format!("locale-{locale}"), 32_768, digest);
        assert!(data.windows(64).all(|w| !seen.contains(w)), "{locale}");
        compare_slot_allocation(&models, "inkscape-locale", locale, &data, true);
    }
}

const GTK_LOCALES: [(&str, &str); 4] = [
    (
        "de",
        "1dfda40bab8d35a195a0f6375ab6f7183cde0a9226fd13ec2141c7727d84f84f",
    ),
    (
        "es",
        "6b5b566684c4130f45b721de9ee7bdbfd00bfe4d3f9388878d476a41c2aea864",
    ),
    (
        "ru",
        "1910c862a39599489f651f1278bfd01309bb2fae8d214188e05c2f3b8a2bc497",
    ),
    (
        "ja",
        "42ac16208465c311a6e5032ccc2ecfe2e04bb9dee2b5b577ceb2a3efd587e9ac",
    ),
];

#[test]
#[ignore = "matched 4 KiB online caches on pinned translated messages"]
fn heldout_external_online_locale_open_gate() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    let fit = backoff_fit(root);
    let fit_rust = checked_input(
        root,
        "fit_rust",
        32_768,
        "d28858291b91747d79114e1140618e5073b9d797829e891ba50f00e76b25b903",
    );
    let seen: std::collections::BTreeSet<_> = fit.windows(64).chain(fit_rust.windows(64)).collect();
    for (cohort, n, inputs) in [
        ("locale", 32_768, INKSCAPE_LOCALES),
        ("gtk", 16_384, GTK_LOCALES),
    ] {
        for (label, sha) in inputs {
            let data = checked_input(root, &format!("{cohort}-{label}"), n, sha);
            assert!(data.windows(64).all(|w| !seen.contains(w)), "{label}");
            compare_open_gate(&models, &data, cohort, label);
        }
    }
}

fn compare_open_gate(models: &PriorBudgetModels, data: &[u8], cohort: &str, label: &str) {
    compare_cache_admission::<false, false>(models, data, cohort, label);
}

fn compare_cache_admission<const PROTECT: bool, const EXPIRE: bool>(
    models: &PriorBudgetModels,
    data: &[u8],
    cohort: &str,
    label: &str,
) {
    let mut gated = [LocalPriorSlot::default(); 128];
    let mut open = gated;
    let mut protected = gated;
    let mut leased = gated;
    assert_eq!(std::mem::size_of_val(&leased), ONLINE_BUDGET);
    let (mut leased_bits, mut leased_rejects) = (0.0, 0);
    let mut leased_gain = [0.0; 2];
    assert_eq!(std::mem::size_of_val(&protected), ONLINE_BUDGET);
    let (mut protected_bits, mut rejects) = (0.0, 0);
    assert_eq!(std::mem::size_of_val(&gated), ONLINE_BUDGET);
    assert_eq!(std::mem::size_of_val(&open), ONLINE_BUDGET);
    let mut history = 0_u16;
    let (mut eligible, mut new_hits) = (0, 0);
    let mut totals = [0.0; 3];
    let mut loss_gain = [0.0; 2];
    for (i, &byte) in data.iter().enumerate() {
        let row = (i >= 2)
            .then(|| models.base.keys.binary_search(&history).ok())
            .flatten();
        let base = models.base.probability_for_row(&models.marginal, row, byte);
        let gate = row.is_some_and(|r| models.base.allows_correction(r));
        let slot = local_prior_index(history, 25);
        let old = if gate {
            eligible += 1;
            step_prior_cache::<1, 16>(&mut gated, slot, history, byte, base).0
        } else {
            base
        };
        let new = if i >= 2 {
            let (p, used) = step_prior_cache::<1, 16>(&mut open, slot, history, byte, base);
            assert!(used != 0 || p.to_bits() == base.to_bits());
            new_hits += usize::from(!gate && used != 0);
            p
        } else {
            base
        };
        if PROTECT {
            let resident = &protected[slot];
            let protected_resident = !gate
                && resident.len != 0
                && resident.key != history
                && models
                    .base
                    .keys
                    .binary_search(&resident.key)
                    .is_ok_and(|r| models.base.allows_correction(r));
            let p = if i < 2 || protected_resident {
                rejects += usize::from(i >= 2);
                base
            } else {
                step_prior_cache::<1, 16>(&mut protected, slot, history, byte, base).0
            };
            if gate {
                assert_eq!(p.to_bits(), old.to_bits());
            }
            protected_bits -= p.log2();
        }
        if EXPIRE {
            if i % 512 == 0 {
                expire_prior_leases(&mut leased);
            }
            let (p, rejected) = if i >= 2 {
                step_leased_prior(&mut leased[slot], history, byte, base, gate)
            } else {
                (base, false)
            };
            leased_bits -= p.log2();
            leased_rejects += usize::from(rejected);
            leased_gain[usize::from(gate)] += p.log2() - new.log2();
        }
        let bits = [base, old, new].map(|p| -p.log2());
        for (total, value) in totals.iter_mut().zip(bits) {
            *total += value;
        }
        loss_gain[usize::from(gate)] += bits[1] - bits[2];
        history = (history << 8) | u16::from(byte);
    }
    let mut reference_slots = [LocalPriorSlot::default(); 128];
    let reference = score_online_timing_arm(models, data, |_, key, byte, base| {
        step_prior_cache::<1, 16>(
            &mut reference_slots,
            local_prior_index(key, 25),
            key,
            byte,
            base,
        )
        .0
    });
    assert_eq!(totals[1].to_bits(), reference.to_bits());
    let n = data.len() as f64;
    let pinned = gated.iter().filter(|slot| slot.len != 0).count();
    let [frozen, gated, open] = totals.map(|v| v / n);
    let [new_gain, old_gain] = loss_gain.map(|v| v / n);
    assert!((new_gain + old_gain - (gated - open)).abs() < 1e-10);
    if EXPIRE {
        let leased = leased_bits / n;
        let [gain_new, gain_old] = leased_gain.map(|v| v / n);
        assert!((gain_new + gain_old - (open - leased)).abs() < 1e-10);
        println!(
            "LOCALE_EXPIRING_GATE,{cohort},{label},{},{gated:.9},{open:.9},{:.9},{leased:.9},{rejects},{leased_rejects},{gain_old:.9},{gain_new:.9}",
            data.len(),
            protected_bits / n,
        );
        return;
    }
    if PROTECT {
        let protected = protected_bits / n;
        println!(
            "LOCALE_PROTECTED_GATE,{cohort},{label},{},{gated:.9},{open:.9},{protected:.9},{rejects},{pinned}",
            data.len(),
        );
        return;
    }
    println!(
        "LOCALE_OPEN_GATE,{cohort},{label},{},{frozen:.9},{gated:.9},{open:.9},{eligible},{new_hits},{new_gain:.9},{old_gain:.9}",
        data.len(),
    );
}

const BLENDER_LOCALES: [(&str, &str); 4] = [
    (
        "de",
        "a2788095ae9120f6c69d97fdcf50da604087c76585a5df62e5874e42d7625afe",
    ),
    (
        "es",
        "88ff9ce05a1824ad2ad9be1182155d4949314a9d36a4c408ee820d1fad5832af",
    ),
    (
        "ru",
        "465a274a81f043a7dd13404d16b0dffc523ac6df2a95b34f8e5a08c6f22fbdfd",
    ),
    (
        "ja",
        "8faafc6633bb185347abbc12fd8ba26b1cc2f03614390c8321070b66f2c7b5a4",
    ),
];

#[test]
#[ignore = "test whether fitted keys crowd out novel keys when protected"]
fn heldout_external_online_locale_protected_gate() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    let fit = backoff_fit(root);
    let fit_rust = checked_input(
        root,
        "fit_rust",
        32_768,
        "d28858291b91747d79114e1140618e5073b9d797829e891ba50f00e76b25b903",
    );
    let seen: std::collections::BTreeSet<_> = fit.windows(64).chain(fit_rust.windows(64)).collect();
    for (cohort, n, inputs) in [
        ("locale", 32_768, INKSCAPE_LOCALES),
        ("gtk", 16_384, GTK_LOCALES),
        ("blender", 16_384, BLENDER_LOCALES),
    ] {
        for (label, sha) in inputs {
            let data = checked_input(root, &format!("{cohort}-{label}"), n, sha);
            assert!(data.windows(64).all(|w| !seen.contains(w)), "{label}");
            compare_cache_admission::<true, false>(&models, &data, cohort, label);
        }
    }
}

// The observation count is at most 28, so its high bit can carry a lease.
const PRIOR_LEASE: u8 = 0x80;

fn expire_prior_leases(cache: &mut [LocalPriorSlot]) {
    for slot in cache {
        slot.len &= !PRIOR_LEASE;
    }
}

fn step_leased_prior(
    slot: &mut LocalPriorSlot,
    key: u16,
    byte: u8,
    base: f64,
    eligible: bool,
) -> (f64, bool) {
    if !eligible && slot.key != key && slot.len & PRIOR_LEASE != 0 {
        return (base, true);
    }
    slot.len &= !PRIOR_LEASE;
    let p = step_prior_cache::<1, 16>(std::slice::from_mut(slot), 0, key, byte, base).0;
    if eligible {
        slot.len |= PRIOR_LEASE;
    }
    (p, false)
}

#[test]
fn prior_lease_expires_without_resetting_counts() {
    let mut slot = LocalPriorSlot::default();
    let base = 0.25;
    assert_eq!(
        step_leased_prior(&mut slot, 2, 5, base, true),
        (base, false)
    );
    assert_eq!(
        step_leased_prior(&mut slot, 3, 7, base, false),
        (base, true)
    );
    expire_prior_leases(std::slice::from_mut(&mut slot));
    assert_eq!(slot.predict::<16>(2, 5, base), 5.0 / 17.0);
    assert_eq!(
        step_leased_prior(&mut slot, 3, 7, base, false),
        (base, false)
    );
    assert_eq!(
        step_leased_prior(&mut slot, 3, 7, base, false),
        (5.0 / 17.0, false)
    );
    assert_eq!(
        step_leased_prior(&mut slot, 2, 5, base, true),
        (base, false)
    );
    assert_eq!(
        step_leased_prior(&mut slot, 4, 5, base, true),
        (base, false)
    );
}

const GIMP_LOCALES: [(&str, &str); 4] = [
    (
        "de",
        "5badea3e136f09897bda0572438b06fec7d5e6ba17c3be22deffc95c2d22ac84",
    ),
    (
        "es",
        "52730e125defabbd6501fbe57bcc7f4710a15e4e2e3b45b0e4434661deb044c4",
    ),
    (
        "ru",
        "9263a0f26430523c23a6699a9b92ca5ee52c61a02fae4083d65c0ff34716cd9f",
    ),
    (
        "ja",
        "04195c70103ad374e603c93b9fa0564802625bc6b256bdf3752fe3973a25c703",
    ),
];

#[test]
#[ignore = "test a fixed 512-byte protection epoch on pinned translated messages"]
fn heldout_external_online_locale_expiring_gate() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    let fit = backoff_fit(root);
    let fit_rust = checked_input(
        root,
        "fit_rust",
        32_768,
        "d28858291b91747d79114e1140618e5073b9d797829e891ba50f00e76b25b903",
    );
    let seen: std::collections::BTreeSet<_> = fit.windows(64).chain(fit_rust.windows(64)).collect();
    for (cohort, n, inputs) in [
        ("locale", 32_768, INKSCAPE_LOCALES),
        ("gtk", 16_384, GTK_LOCALES),
        ("blender", 16_384, BLENDER_LOCALES),
        ("gimp", 16_384, GIMP_LOCALES),
    ] {
        for (label, sha) in inputs {
            let data = checked_input(root, &format!("{cohort}-{label}"), n, sha);
            assert!(data.windows(64).all(|w| !seen.contains(w)), "{label}");
            compare_cache_admission::<true, true>(&models, &data, cohort, label);
        }
    }
}

const NONCATALOG_EXCERPTS: [(&str, &str); 4] = [
    (
        "perl-pod",
        "03263fb8025717e15525d5eb8372de0c68b2d430610a39d6bbb109e776a8c0df",
    ),
    (
        "libpsl-html",
        "44a25c3cb296863bada64f7d645eedb8f4db0dd8fa64596bd283203ad8eb28bc",
    ),
    (
        "tcl-clock",
        "935f761dd406bdda5fc97791ece5f6ea4cfe7d1fc2dd6dfe63852d86da4da162",
    ),
    (
        "tz-table",
        "931431a1f273b71fb5f3165c27ce4c8d4fb5795515071b768fed9b7bcb9fad39",
    ),
];

#[test]
#[ignore = "test the open 4 KiB cache on pinned inputs outside translation catalogs"]
fn heldout_external_online_noncatalog_open_gate() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    let fit = backoff_fit(root);
    let fit_rust = checked_input(
        root,
        "fit_rust",
        32_768,
        "d28858291b91747d79114e1140618e5073b9d797829e891ba50f00e76b25b903",
    );
    let seen: std::collections::BTreeSet<_> = fit.windows(64).chain(fit_rust.windows(64)).collect();
    for (label, sha) in NONCATALOG_EXCERPTS {
        let data = checked_input(root, &format!("plain-{label}"), 16_384, sha);
        assert!(data.windows(64).all(|w| !seen.contains(w)), "{label}");
        compare_open_gate(&models, &data, "noncatalog", label);
    }
}

#[test]
#[ignore = "held-out 4 KiB open cache with matched target bytes and all prefix sources"]
fn heldout_external_online_open_carry() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    let mut inputs = Vec::new();
    for (cohort, excerpts) in [("plain", NONCATALOG_EXCERPTS), ("gimp", GIMP_LOCALES)] {
        for (label, sha) in excerpts {
            let name = format!("{cohort}-{label}");
            let data = checked_input(root, &name, 16_384, sha);
            inputs.push((name, data));
        }
    }
    let empty = [LocalPriorSlot::default(); 128];
    assert_eq!(std::mem::size_of_val(&empty), ONLINE_BUDGET);
    let cached: Vec<_> = inputs
        .iter()
        .map(|(_, data)| {
            let mut slots = empty;
            score_open_carry(&models, &data[..8192], &mut slots);
            slots
        })
        .collect();
    for (i, (target, data)) in inputs.iter().enumerate() {
        let continuation = &data[8192..];
        let cold = score_open_carry(&models, continuation, &mut { empty });
        for (j, (prefix, _)) in inputs.iter().enumerate() {
            let warm = score_open_carry(&models, continuation, &mut { cached[j] });
            let initial_delta = (warm[0] - cold[0]) / 256.0;
            let tail_delta = (warm[1] - cold[1]) / 7934.0;
            let whole_delta = (warm.iter().sum::<f64>() - cold.iter().sum::<f64>()) / 8190.0;
            let relation = if i == j { "same" } else { "other" };
            println!(
                "OPEN_CARRY,{target},{prefix},{relation},{initial_delta:.9},{tail_delta:.9},{whole_delta:.9}"
            );
        }
    }
}

#[test]
#[ignore = "held-out known-source cache partition with matched total slot budget"]
fn heldout_external_online_source_partition() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    const RECURRING: [(&str, &str); 4] = [
        (
            "gpl",
            "2ba05f8ada602691021369411d5131f25bfc386e3e0c58d69ee71cb2c3a392de",
        ),
        (
            "openssl",
            "c91e136672d5a7cc1041f060b64d57e734b2aab763cc38dae2b8e247e9a0fc03",
        ),
        (
            "tk-text",
            "248708d6e51fef3010c86b18d620f57db9d28100807974091fb31d1947a0317c",
        ),
        (
            "xkb",
            "d23781039b0352fcefaa3e29e398a6929cef983eb884e00d0d860793e0cac82e",
        ),
    ];
    for (cohort, excerpts) in [("plain", NONCATALOG_EXCERPTS), ("recurring", RECURRING)] {
        let inputs: Vec<_> = excerpts
            .into_iter()
            .map(|(label, sha)| {
                (
                    label,
                    checked_input(root, &format!("{cohort}-{label}"), 16_384, sha),
                )
            })
            .collect();
        compare_source_partitions(&models, cohort, &inputs);
    }
}

fn compare_source_partitions(models: &PriorBudgetModels, cohort: &str, inputs: &[(&str, Vec<u8>)]) {
    let empty = [LocalPriorSlot::default(); 128];
    for a in 0..inputs.len() {
        for b in (a + 1)..inputs.len() {
            for (first, second) in [(a, b), (b, a)] {
                let mut shared = empty;
                let mut partition = empty;
                assert_eq!(std::mem::size_of_val(&shared), ONLINE_BUDGET);
                assert_eq!(std::mem::size_of_val(&partition), ONLINE_BUDGET);
                for round in 0..4 {
                    for (source, index) in [first, second].into_iter().enumerate() {
                        let (label, data) = &inputs[index];
                        let segment = &data[round * 4096..(round + 1) * 4096];
                        let h = score_open_slots(models, segment, &mut shared, 25);
                        let p = score_open_slots(
                            models,
                            segment,
                            &mut partition[source * 64..(source + 1) * 64],
                            26,
                        );
                        let c = score_open_slots(models, segment, &mut { empty }, 25);
                        let c64 = score_open_slots(models, segment, &mut { empty }[..64], 26);
                        if round == 0 {
                            assert_eq!(p, c64);
                        }
                        if round == 0 && source == 0 {
                            assert_eq!(h, c);
                        }
                        let bpb = |x: [f64; 2]| x.iter().sum::<f64>() / (segment.len() - 2) as f64;
                        println!("SOURCE_PARTITION,{cohort},{},{},{round},{label},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9}", inputs[first].0, inputs[second].0, bpb(h), bpb(p), bpb(c), bpb(c64), h[0]/256.0, p[0]/256.0, c[0]/256.0, c64[0]/256.0);
                    }
                }
            }
        }
    }
}

fn score_open_carry(
    models: &PriorBudgetModels,
    data: &[u8],
    slots: &mut [LocalPriorSlot; 128],
) -> [f64; 2] {
    score_open_slots(models, data, slots, 25)
}

fn score_open_slots(
    models: &PriorBudgetModels,
    data: &[u8],
    slots: &mut [LocalPriorSlot],
    shift: u32,
) -> [f64; 2] {
    let mut history = u16::from_be_bytes([data[0], data[1]]);
    let mut bits = [0.0; 2];
    for (i, &byte) in data[2..].iter().enumerate() {
        let row = models.base.keys.binary_search(&history).ok();
        let base = models.base.probability_for_row(&models.marginal, row, byte);
        let p = step_prior_cache::<1, 16>(
            slots,
            local_prior_index(history, shift),
            history,
            byte,
            base,
        )
        .0;
        bits[usize::from(i >= 256)] -= p.log2();
        history = (history << 8) | u16::from(byte);
    }
    bits
}

#[test]
#[ignore = "paired CPU timing on pinned structured and application text"]
fn heldout_external_online_mixed_timing() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    let mut order: [usize; 256] = std::array::from_fn(|i| i);
    assert_eq!(models.base.keys.len(), order.len());
    order.sort_unstable_by_key(|&i| {
        (
            std::cmp::Reverse(models.base.totals[i]),
            models.base.keys[i],
        )
    });
    let mut mask = [0_u64; 4];
    for &row in &order[..64] {
        mask[row / 64] |= 1_u64 << (row % 64);
    }
    for (cohort, excerpts) in [
        ("fresh", FRESH_STRUCTURED_EXCERPTS.as_slice()),
        ("native", EXTERNAL_NATIVE_EXCERPTS.as_slice()),
    ] {
        for &(label, digest) in excerpts {
            let data = checked_input(root, &format!("{cohort}-{label}"), 32_768, digest);
            time_online_mixed(&models, mask, &data, cohort, label);
        }
    }
}

fn score_online_timing_arm(
    models: &PriorBudgetModels,
    data: &[u8],
    mut step: impl FnMut(usize, u16, u8, f64) -> f64,
) -> f64 {
    let mut bits = 0.0;
    let mut history = 0_u16;
    for (i, &byte) in data.iter().enumerate() {
        let row = (i >= 2)
            .then(|| models.base.keys.binary_search(&history).ok())
            .flatten();
        let base = models.base.probability_for_row(&models.marginal, row, byte);
        let p = if let Some(row) = row.filter(|&index| models.base.allows_correction(index)) {
            step(row, history, byte, base)
        } else {
            base
        };
        bits -= p.log2();
        history = (history << 8) | u16::from(byte);
    }
    bits
}

fn time_online_mixed(
    models: &PriorBudgetModels,
    mask: [u64; 4],
    data: &[u8],
    cohort: &str,
    label: &str,
) {
    const REPS: usize = 48;
    const ROUNDS: usize = 9;
    let hashed = || {
        let mut slots = [LocalPriorSlot::default(); 128];
        score_online_timing_arm(black_box(models), black_box(data), |_, key, byte, base| {
            step_prior_cache::<1, 16>(&mut slots, local_prior_index(key, 25), key, byte, base).0
        })
    };
    let mixed = || {
        let mut slots = MixedPriorSlots {
            mask,
            dedicated: [DedicatedPriorSlot::default(); 64],
            shared: [LocalPriorSlot::default(); 64],
        };
        score_online_timing_arm(
            black_box(models),
            black_box(data),
            |row, key, byte, base| slots.step(row, key, byte, base).0,
        )
    };
    let h = hashed();
    let m = mixed();
    let ref_stream: Vec<_> = data.iter().map(|&b| (b, 1)).collect();
    let mut ref_cache = [LocalPriorSlot::default(); 128];
    let (reference, _) = score_prior_budget_history::<1, 16>(
        &ref_stream,
        &models.base,
        &models.marginal,
        Some(&mut ref_cache),
        |_, _, _, _| {},
    );
    assert_eq!(h.to_bits(), reference[0].to_bits());
    println!(
        "MIXED_TIMING_SCORE,{cohort},{label},{},{:.9},{:.9}",
        data.len(),
        h / data.len() as f64,
        m / data.len() as f64
    );
    let measure = |expected: f64, arm: &dyn Fn() -> f64| {
        let start = Instant::now();
        for _ in 0..REPS {
            assert_eq!(black_box(arm()).to_bits(), expected.to_bits());
        }
        start.elapsed().as_nanos() as f64 / (REPS * data.len()) as f64
    };
    for round in 0..ROUNDS {
        let (a, b) = if round % 2 == 0 {
            (measure(h, &hashed), measure(m, &mixed))
        } else {
            let b = measure(m, &mixed);
            (measure(h, &hashed), b)
        };
        println!(
            "MIXED_TIMING_PAIR,{cohort},{label},{round},{a:.4},{b:.4},{:.8}",
            b / a
        );
    }
}

fn compare_static_slots(models: &PriorBudgetModels, cohort: &str, label: &str, data: &[u8]) {
    compare_slot_allocation(models, cohort, label, data, false);
}

fn compare_slot_allocation(
    models: &PriorBudgetModels,
    cohort: &str,
    label: &str,
    data: &[u8],
    test_mix: bool,
) {
    assert_eq!(models.base.keys.len(), 256);
    let mut order: [usize; 256] = std::array::from_fn(|i| i);
    order.sort_unstable_by_key(|&i| {
        (
            std::cmp::Reverse(models.base.totals[i]),
            models.base.keys[i],
        )
    });
    let mut selected = StaticPriorSlots {
        row_to_slot: [u8::MAX; 256],
        slots: [DedicatedPriorSlot::default(); 128],
    };
    for (slot, &row) in order[..128].iter().enumerate() {
        selected.row_to_slot[row] = slot as u8;
    }
    assert_eq!(std::mem::size_of_val(&selected), ONLINE_BUDGET);
    let mut mixed = MixedPriorSlots {
        mask: [0; 4],
        dedicated: [DedicatedPriorSlot::default(); 64],
        shared: [LocalPriorSlot::default(); 64],
    };
    for &row in &order[..64] {
        mixed.mask[row / 64] |= 1_u64 << (row % 64);
    }
    assert_eq!(mixed.mask.iter().map(|w| w.count_ones()).sum::<u32>(), 64);
    assert_eq!(std::mem::size_of_val(&mixed), 4000);
    let mut mix_bits = 0.0;
    let mut mix_hits = 0_u32;
    let mut mix_dedicated = 0_u32;
    let mut bounded = [LocalPriorSlot::default(); 128];
    let mut all_rows = [LocalPriorSlot::default(); 256];
    let stream: Vec<_> = data.iter().map(|&byte| (byte, 1)).collect();
    let mut history = 0_u16;
    let mut extra_bits = [0.0; 2];
    let mut tally = [0_u32; 5];
    let (bounded_bits, n) = score_prior_budget_history::<1, 16>(
        &stream,
        &models.base,
        &models.marginal,
        Some(&mut bounded),
        |i, active, base, _| {
            let byte = data[i];
            let (chosen_p, all_p) = if let Some((_, used)) = active {
                let row = models.base.keys.binary_search(&history).unwrap();
                let (all_p, all_used) =
                    step_prior_cache::<1, 16>(&mut all_rows, row, history, byte, base);
                tally[0] += 1;
                tally[1] += u32::from(used != 0);
                tally[4] += u32::from(all_used != 0);
                let index = selected.row_to_slot[row];
                let chosen_p = if index == u8::MAX {
                    base
                } else {
                    let (p, hit) = selected.slots[usize::from(index)].step(byte, base);
                    assert_eq!(p.to_bits(), all_p.to_bits());
                    assert_eq!(hit, all_used != 0);
                    tally[2] += 1;
                    tally[3] += u32::from(hit);
                    p
                };
                if test_mix {
                    let (p, hit) = mixed.step(row, history, byte, base);
                    if mixed.mask[row / 64] & (1_u64 << (row % 64)) != 0 {
                        assert_eq!(p.to_bits(), all_p.to_bits());
                        assert_eq!(hit, all_used != 0);
                        mix_dedicated += 1;
                    }
                    mix_bits -= p.log2();
                    mix_hits += u32::from(hit);
                }
                (chosen_p, all_p)
            } else {
                if test_mix {
                    mix_bits -= base.log2();
                }
                (base, base)
            };
            extra_bits[0] -= chosen_p.log2();
            extra_bits[1] -= all_p.log2();
            history = (history << 8) | u16::from(byte);
        },
    );
    let [hashed, chosen, all] =
        [bounded_bits[0], extra_bits[0], extra_bits[1]].map(|v| v / f64::from(n[0]));
    let [eligible, hash_hits, selected_rows, select_hits, all_hits] = tally;
    if test_mix {
        let mix = mix_bits / f64::from(n[0]);
        println!(
            "MIXED_SLOT_TRANSFER,{cohort},{label},{},{hashed:.9},{chosen:.9},{mix:.9},{all:.9},{eligible},{hash_hits},{selected_rows},{select_hits},{mix_hits},{mix_dedicated},{all_hits}",
            n[0],
        );
        return;
    }
    println!(
        "STATIC_SLOT_TRANSFER,{cohort},{label},{},{hashed:.9},{chosen:.9},{all:.9},{eligible},{hash_hits},{selected_rows},{select_hits},{all_hits}",
        n[0],
    );
}

fn compare_external_carry(row_kind: &str, label: &str, models: &PriorBudgetModels, data: &[u8]) {
    const BLOCK: usize = 4096;
    let stream: Vec<_> = data
        .iter()
        .enumerate()
        .map(|(i, &b)| {
            let bin = match i / BLOCK {
                0 => 1,
                1 => 2,
                2 | 3 => 3,
                _ => 4,
            };
            (b, bin)
        })
        .collect();
    let (frozen, n) = score_budget_arm(&stream, &models.expanded, &models.marginal, false);
    assert_eq!(n, [32_768, 4096, 4096, 8192, 16_384]);
    let mut local = [LocalPriorSlot::default(); 128];
    let mut trace = Vec::with_capacity(stream.len());
    let (carry, nc) = score_prior_budget_history::<1, 16>(
        &stream,
        &models.base,
        &models.marginal,
        Some(&mut local),
        |_, _, b, p| trace.push((b.to_bits(), p.to_bits())),
    );
    local.fill(LocalPriorSlot::default());
    let (reset, nr) = score_prior_budget_reset_if::<1, 16>(
        &stream,
        &models.base,
        &models.marginal,
        Some(&mut local),
        |i| i != 0 && i % BLOCK == 0,
        |i, event, base, p| {
            assert_eq!(base.to_bits(), trace[i].0);
            if i < BLOCK {
                assert_eq!(p.to_bits(), trace[i].1);
            } else if i % BLOCK == 0 {
                assert_eq!(p.to_bits(), base.to_bits());
                assert!(event.is_none_or(|(_, used)| used == 0));
            }
        },
    );
    assert_eq!(n, nc);
    assert_eq!(n, nr);
    for (i, scope) in ["all", "first4k", "next4k", "next8k", "last16k"]
        .into_iter()
        .enumerate()
    {
        let [f, c, r] = [frozen, carry, reset].map(|bits| bits[i] / f64::from(n[i]));
        println!("{row_kind},{label},{scope},{},{f:.9},{c:.9},{r:.9}", n[i]);
    }
}

#[test]
#[ignore = "matched external domain switches; requires SYNTHERA_HORIZON_DIR"]
fn heldout_external_domain_break() {
    external_domain_break(false);
}

#[test]
#[ignore = "causal reset diagnostic on pinned external shifts; requires SYNTHERA_HORIZON_DIR"]
fn heldout_external_domain_break_online_trigger() {
    external_domain_break(true);
}

fn external_domain_break(test_online_trigger: bool) {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    for (i, (label, digest)) in EXTERNAL_METADATA_EXCERPTS.into_iter().enumerate() {
        let data = checked_input(root, &format!("metadata-{label}"), 32_768, digest);
        let (legal, ld) = EXTERNAL_LEGAL_EXCERPTS[i % 4];
        let (python, pd) = EXTERNAL_PYTHON_EXCERPTS[i % 4];
        let legal_data = checked_input(root, &format!("legal-{legal}"), 4096, ld);
        let python_data = checked_input(root, &format!("python-{python}"), 4096, pd);
        let (mut reset_p, mut base_p) = (Vec::new(), Vec::new());
        for (group, prefix_name, previous) in [
            ("same", label, &data[..4096]),
            ("legal", legal, legal_data.as_slice()),
            ("python", python, python_data.as_slice()),
        ] {
            if test_online_trigger {
                compare_domain_reset_trigger(
                    label,
                    group,
                    prefix_name,
                    &models,
                    previous,
                    &data[..8192],
                );
                continue;
            }
            let score = compare_domain_break(
                &models,
                previous,
                &data[..8192],
                (group == "same", &mut reset_p, &mut base_p),
            );
            for (scope, (n, carry, reset)) in ["target", "first128", "next384", "tail3584"]
                .into_iter()
                .zip(score)
            {
                println!(
                    "DOMAIN_BREAK,{label},{group},{prefix_name},{scope},{n},{carry:.9},{reset:.9}"
                );
            }
        }
    }
}

fn compare_domain_break(
    models: &PriorBudgetModels,
    previous: &[u8],
    reference: &[u8],
    (initial, reset_trace, base_trace): (bool, &mut Vec<u64>, &mut Vec<u64>),
) -> [(u32, f64, f64); 4] {
    const JOIN: usize = 4096;
    let stream = domain_break_stream(previous, reference);
    let mut local = [LocalPriorSlot::default(); 128];
    let mut preamble = Vec::with_capacity(JOIN);
    let (carry, nc) = score_prior_budget_history::<1, 16>(
        &stream,
        &models.base,
        &models.marginal,
        Some(&mut local),
        |i, _, base, p| {
            if i < JOIN {
                preamble.push(p.to_bits());
            } else if initial {
                base_trace.push(base.to_bits());
            } else {
                assert_eq!(base_trace[i - JOIN], base.to_bits());
            }
        },
    );
    local.fill(LocalPriorSlot::default());
    let (reset, nr) = score_prior_budget_with_reset::<1, 16>(
        &stream,
        &models.base,
        &models.marginal,
        Some(&mut local),
        Some(JOIN),
        |i, event, base, p| {
            if i < JOIN {
                assert_eq!(preamble[i], p.to_bits());
            } else {
                assert_eq!(base_trace[i - JOIN], base.to_bits());
                if i == JOIN {
                    assert_eq!(p.to_bits(), base.to_bits());
                    assert!(event.is_none_or(|(_, used)| used == 0));
                }
                if initial {
                    reset_trace.push(p.to_bits());
                } else {
                    assert_eq!(reset_trace[i - JOIN], p.to_bits());
                }
            }
        },
    );
    assert_eq!(nc, [8192, 4096, 128, 384, 3584]);
    assert_eq!(nc, nr);
    [2..5, 2..3, 3..4, 4..5].map(|window| {
        let n: u32 = nc[window.clone()].iter().sum();
        let bpb = |bits: [f64; 5]| bits[window.clone()].iter().sum::<f64>() / f64::from(n);
        (n, bpb(carry), bpb(reset))
    })
}

fn domain_break_stream(previous: &[u8], reference: &[u8]) -> Vec<(u8, usize)> {
    const JOIN: usize = 4096;
    assert_eq!(previous.len(), JOIN);
    previous[..JOIN - 2]
        .iter()
        .chain(&reference[JOIN - 2..])
        .enumerate()
        .map(|(i, &b)| {
            let bin = match i {
                0..=4095 => 1,
                4096..=4223 => 2,
                4224..=4607 => 3,
                _ => 4,
            };
            (b, bin)
        })
        .collect()
}

fn compare_domain_reset_trigger(
    label: &str,
    group: &str,
    prefix: &str,
    models: &PriorBudgetModels,
    previous: &[u8],
    reference: &[u8],
) {
    use std::cell::Cell;
    const JOIN: usize = 4096;
    const BLOCK: usize = 128;
    const OFFSET: usize = 64;
    const THRESHOLD_BITS: f64 = 4.0;
    let stream = domain_break_stream(previous, reference);
    let score = |at| {
        let mut local = [LocalPriorSlot::default(); 128];
        score_prior_budget_with_reset::<1, 16>(
            &stream,
            &models.base,
            &models.marginal,
            Some(&mut local),
            at,
            |_, _, _, _| {},
        )
    };
    let (carry, n) = score(None);
    let (known, nk) = score(Some(JOIN));
    let (late, nl) = score(Some(JOIN + OFFSET));

    let scheduled = Cell::new(None);
    let mut local = [LocalPriorSlot::default(); 128];
    let mut regret = 0.0;
    let mut triggers = Vec::new();
    let (policy, np) = score_prior_budget_reset_if::<1, 16>(
        &stream,
        &models.base,
        &models.marginal,
        Some(&mut local),
        |i| scheduled.get() == Some(i),
        |i, event, base, p| {
            if scheduled.get() == Some(i) {
                assert_eq!(p.to_bits(), base.to_bits());
                assert!(event.is_none_or(|(_, used)| used == 0));
                triggers.push(i);
            }
            regret += base.log2() - p.log2();
            let next = i + 1;
            if next % BLOCK == OFFSET {
                if next >= BLOCK + OFFSET && regret > THRESHOLD_BITS {
                    scheduled.set(Some(next));
                }
                regret = 0.0;
            }
        },
    );
    assert_eq!(n, nk);
    assert_eq!(n, nl);
    assert_eq!(n, np);
    assert!(triggers
        .iter()
        .all(|i| i % BLOCK == OFFSET && *i >= BLOCK + OFFSET));
    let before = triggers.iter().filter(|&&i| i < JOIN).count();
    let after = triggers.len() - before;
    let delay = triggers
        .iter()
        .find(|&&i| i >= JOIN)
        .map_or(-1, |&i| (i - JOIN) as isize);
    assert!(delay != 0);
    println!("CAUSAL_RESET_EVENT,{label},{group},{prefix},{before},{after},{delay}");
    for (scope, range) in [
        ("all", 0..1),
        ("target", 2..5),
        ("first128", 2..3),
        ("next384", 3..4),
        ("tail3584", 4..5),
    ] {
        let count: u32 = n[range.clone()].iter().sum();
        let [c, k, l, p] = [carry, known, late, policy]
            .map(|b| b[range.clone()].iter().sum::<f64>() / f64::from(count));
        println!(
            "CAUSAL_RESET_SCORE,{label},{group},{prefix},{scope},{count},{c:.9},{k:.9},{l:.9},{p:.9}"
        );
    }
}

#[test]
#[ignore = "held-out shared cache with a small reserve for known recurring sources"]
fn heldout_external_online_source_reserve() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    const INPUTS: [(&str, &str); 4] = [
        (
            "bigint",
            "4e3f4a3a7a057a6d960dcb26d3e43e75a353920b2263924db51f8d320ed23c5f",
        ),
        (
            "dis",
            "bc767d8471151b6f376b562bfc98ff6a06f1c7b1e16e44d8424c6725ec202295",
        ),
        (
            "jquery",
            "f74d098ffa791a9bb295e139270f80e77faf57970b2dbe4aa1d2f1d2c9da9552",
        ),
        (
            "iso",
            "f3bfa8f9ff0c3ffd338094925a8b9ce453fe1efd394b3c204f4cbd27a81fb3c0",
        ),
    ];
    let inputs: Vec<_> = INPUTS
        .into_iter()
        .map(|(label, sha)| {
            (
                label,
                checked_input(root, &format!("reserve-{label}"), 16_384, sha),
            )
        })
        .collect();
    let empty = [LocalPriorSlot::default(); 128];
    for a in 0..inputs.len() {
        for b in (a + 1)..inputs.len() {
            for (first, second) in [(a, b), (b, a)] {
                let mut global = empty;
                let mut hybrid = empty;
                assert_eq!(std::mem::size_of_val(&hybrid), ONLINE_BUDGET);
                for round in 0..4 {
                    for (source, ix) in [first, second].into_iter().enumerate() {
                        let (label, data) = &inputs[ix];
                        let chunk = &data[round * 4096..(round + 1) * 4096];
                        let full = score_open_carry(&models, chunk, &mut global);
                        let cold = score_open_carry(&models, chunk, &mut { empty });
                        let (shared, reserves) = hybrid.split_at_mut(112);
                        let (reduced, excess, hits) = score_source_reserve(
                            &models,
                            chunk,
                            shared,
                            &mut reserves[source * 8..(source + 1) * 8],
                        );
                        let bpb = |x: [f64; 2]| x.iter().sum::<f64>() / (chunk.len() - 2) as f64;
                        let hybrid = bpb(reduced) + bpb(excess);
                        let early = |x: [f64; 2]| x[0] / 256.0;
                        println!("SOURCE_RESERVE,{},{},{round},{label},{:.9},{:.9},{:.9},{hybrid:.9},{:.9},{:.9},{:.9},{:.9},{},{}",
                            inputs[first].0, inputs[second].0, bpb(full), bpb(cold), bpb(reduced),
                            early(full), early(cold), early(reduced), early(reduced) + early(excess), hits[0], hits[1]);
                    }
                }
            }
        }
    }
}

fn score_source_reserve(
    models: &PriorBudgetModels,
    data: &[u8],
    shared: &mut [LocalPriorSlot],
    reserve: &mut [LocalPriorSlot],
) -> ([f64; 2], [f64; 2], [usize; 2]) {
    let mut history = u16::from_be_bytes([data[0], data[1]]);
    let mut bits = [0.0; 2];
    let mut extra_bits = [0.0; 2];
    let mut hits = [0; 2];
    for (i, &byte) in data[2..].iter().enumerate() {
        let row = models.base.keys.binary_search(&history).ok();
        let base = models.base.probability_for_row(&models.marginal, row, byte);
        let hash = u64::from(u32::from(history).wrapping_mul(0x9e37_79b1));
        let j = ((hash * shared.len() as u64) >> 32) as usize;
        let k = ((hash * reserve.len() as u64) >> 32) as usize;
        let (p, n) = step_prior_cache::<1, 16>(shared, j, history, byte, base);
        let (q, m) = step_prior_cache::<1, 16>(reserve, k, history, byte, base);
        let bin = usize::from(i >= 256);
        bits[bin] -= p.log2();
        if n == 0 && m != 0 {
            extra_bits[bin] += p.log2() - q.log2();
            hits[bin] += 1;
        }
        history = (history << 8) | u16::from(byte);
    }
    (bits, extra_bits, hits)
}

#[test]
#[ignore = "held-out open-cache capacity crossed with four prespecified index maps"]
fn heldout_external_online_hash_capacity() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    const INPUTS: [(&str, &str); 4] = [
        (
            "cpan",
            "f9a9130438a57f0b53461b8365a9242f6cb333d65998a18a41dd77578eed5d48",
        ),
        (
            "inspect",
            "73b11c89eb591efa6b81795e031d1eff058384b73f9b8ab86531666682430d6f",
        ),
        (
            "linux-input",
            "ac642a3ec394be631994d38073afef3f31ddb28045d0f2c86745020d46c89cf8",
        ),
        (
            "iso639",
            "c27b40627e20afefe33fdb75dab1d75989313c14253d601de4632ca943dcaabf",
        ),
    ];
    const MAPS: [u32; 4] = [0x9e37_79b1, 0x85eb_ca6b, 0xc2b2_ae35, 0x27d4_eb2f];
    for (label, sha) in INPUTS {
        let data = checked_input(root, &format!("hash-{label}"), 16_384, sha);
        let mut reference = [LocalPriorSlot::default(); 128];
        let reference_bits = score_open_carry(&models, &data, &mut reference);
        for (map, &multiplier) in MAPS.iter().enumerate() {
            for capacity in [112, 128] {
                let mut slots = [LocalPriorSlot::default(); 128];
                let (bits, hits, conflicts) =
                    score_hash_ways::<1>(&models, &data, &mut slots[..capacity], multiplier);
                if map == 0 && capacity == 128 {
                    assert_eq!(bits, reference_bits);
                }
                println!(
                    "HASH_CAPACITY,{label},{map},{capacity},{:.9},{:.9},{hits},{conflicts}",
                    bits.iter().sum::<f64>() / (data.len() - 2) as f64,
                    bits[0] / 256.0,
                );
            }
        }
    }
}

fn score_hash_ways<const WAYS: usize>(
    models: &PriorBudgetModels,
    data: &[u8],
    slots: &mut [LocalPriorSlot],
    multiplier: u32,
) -> ([f64; 2], usize, usize) {
    let mut history = u16::from_be_bytes([data[0], data[1]]);
    let mut bits = [0.0; 2];
    let (mut hits, mut conflicts) = (0, 0);
    for (i, &byte) in data[2..].iter().enumerate() {
        let row = models.base.keys.binary_search(&history).ok();
        let base = models.base.probability_for_row(&models.marginal, row, byte);
        let hash = u64::from(u32::from(history).wrapping_mul(multiplier));
        let index = (((hash * (slots.len() / WAYS) as u64) >> 32) as usize) * WAYS;
        // Empty slots trail nonempty slots under the LRU rotation.
        let occupied = slots[index + WAYS - 1].len != 0;
        let (p, n) = step_prior_cache::<WAYS, 16>(slots, index, history, byte, base);
        hits += usize::from(n != 0);
        conflicts += usize::from(occupied && n == 0);
        bits[usize::from(i >= 256)] -= p.log2();
        history = (history << 8) | u16::from(byte);
    }
    (bits, hits, conflicts)
}

const HASH_WAYS_EXCERPTS: [(&str, &str); 4] = [
    (
        "mime",
        "a4a63d0cb68824bef0c0d61628ca55d2c0d3535a2947f1d06f932956adeeb302",
    ),
    (
        "tzrules",
        "bd5cd087565497b3ac5a9bfaf4e92edfeb4af7de723ced09e48fbec531e3d533",
    ),
    (
        "argparse",
        "ea46366b194198840d9e9e5bc0f90bd0df2dd60762e6ab47c3e3bdf61455b6e8",
    ),
    (
        "perltest",
        "5eb522920e4ee9b2f8d06fbfb213081c042e2f4ac8ea6e6e126fa96d59360f4f",
    ),
];

#[test]
#[ignore = "held-out open-cache layout sensitivity at two ways and equal payload"]
fn heldout_external_online_hash_ways() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    const MAPS: [u32; 4] = [0x9e37_79b1, 0x85eb_ca6b, 0xc2b2_ae35, 0x27d4_eb2f];
    for (label, sha) in HASH_WAYS_EXCERPTS {
        let data = checked_input(root, &format!("ways-{label}"), 16_384, sha);
        for (map, &multiplier) in MAPS.iter().enumerate() {
            let mut direct = [LocalPriorSlot::default(); 128];
            let mut paired = [LocalPriorSlot::default(); 128];
            assert_eq!(std::mem::size_of_val(&direct), ONLINE_BUDGET);
            assert_eq!(std::mem::size_of_val(&paired), ONLINE_BUDGET);
            let (d, dh, dc) = score_hash_ways::<1>(&models, &data, &mut direct, multiplier);
            let (p, ph, pc) = score_hash_ways::<2>(&models, &data, &mut paired, multiplier);
            let n = (data.len() - 2) as f64;
            println!(
                "HASH_WAYS,{label},{map},{:.9},{:.9},{:.9},{:.9},{dh},{ph},{dc},{pc}",
                d.iter().sum::<f64>() / n,
                p.iter().sum::<f64>() / n,
                d[0] / 256.0,
                p[0] / 256.0,
            );
        }
    }
}

#[test]
#[ignore = "paired CPU time for one-way and two-way open scoring at 4 KiB"]
fn heldout_external_online_hash_ways_timing() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    const REPS: usize = 32;
    for (label, sha) in HASH_WAYS_EXCERPTS {
        let bytes = checked_input(root, &format!("ways-{label}"), 16_384, sha);
        for (map, multiplier) in [(0, 0x9e37_79b1), (2, 0xc2b2_ae35)] {
            let d = timeable_hash_score::<1>(&models, &bytes, multiplier);
            let p = timeable_hash_score::<2>(&models, &bytes, multiplier);
            let mut slots = [LocalPriorSlot::default(); 128];
            assert_eq!(
                d,
                score_hash_ways::<1>(&models, &bytes, &mut slots, multiplier).0
            );
            slots.fill(LocalPriorSlot::default());
            assert_eq!(
                p,
                score_hash_ways::<2>(&models, &bytes, &mut slots, multiplier).0
            );
            let n = (bytes.len() - 2) as f64;
            println!(
                "WAYS_TIMING_SCORE,{label},{map},{:.9},{:.9}",
                d.iter().sum::<f64>() / n,
                p.iter().sum::<f64>() / n
            );
            let direct = || {
                timeable_hash_score::<1>(
                    black_box(&models),
                    black_box(&bytes),
                    black_box(multiplier),
                )
            };
            let paired = || {
                timeable_hash_score::<2>(
                    black_box(&models),
                    black_box(&bytes),
                    black_box(multiplier),
                )
            };
            let measure = |score: [f64; 2], arm: &dyn Fn() -> [f64; 2]| {
                let t = Instant::now();
                for _ in 0..REPS {
                    assert_eq!(black_box(arm()), score);
                }
                t.elapsed().as_nanos() as f64 / (REPS as f64 * n)
            };
            for round in 0..8 {
                let (a, b) = if (round + map / 2) % 2 == 0 {
                    (measure(d, &direct), measure(p, &paired))
                } else {
                    let b = measure(p, &paired);
                    (measure(d, &direct), b)
                };
                println!(
                    "WAYS_TIMING_PAIR,{label},{map},{round},{a:.4},{b:.4},{:.8}",
                    b / a
                );
            }
        }
    }
}

fn timeable_hash_score<const WAYS: usize>(
    models: &PriorBudgetModels,
    data: &[u8],
    multiplier: u32,
) -> [f64; 2] {
    let mut slots = [LocalPriorSlot::default(); 128];
    let mut history = u16::from_be_bytes([data[0], data[1]]);
    let mut bits = [0.0; 2];
    for (i, &byte) in data[2..].iter().enumerate() {
        let row = models.base.keys.binary_search(&history).ok();
        let base = models.base.probability_for_row(&models.marginal, row, byte);
        let hash = u64::from(u32::from(history).wrapping_mul(multiplier));
        let index = (((hash * (slots.len() / WAYS) as u64) >> 32) as usize) * WAYS;
        let (p, _) = step_prior_cache::<WAYS, 16>(&mut slots, index, history, byte, base);
        bits[usize::from(i >= 256)] -= p.log2();
        history = (history << 8) | u16::from(byte);
    }
    bits
}

fn timeable_stationary_score<const STATIONARY: bool>(
    models: &PriorBudgetModels,
    data: &[u8],
    multiplier: u32,
) -> [f64; 2] {
    let mut slots = [LocalPriorSlot::default(); 128];
    let mut history = u16::from_be_bytes([data[0], data[1]]);
    let mut bits = [0.0; 2];
    for (i, &byte) in data[2..].iter().enumerate() {
        let row = models.base.keys.binary_search(&history).ok();
        let base = models.base.probability_for_row(&models.marginal, row, byte);
        let hash = u64::from(u32::from(history).wrapping_mul(multiplier));
        let index = ((hash >> 26) as usize) * 2;
        let (p, _) = if STATIONARY {
            step_stationary(&mut slots, index, history, byte, base)
        } else {
            step_prior_cache::<2, 16>(&mut slots, index, history, byte, base)
        };
        bits[usize::from(i >= 256)] -= p.log2();
        history = (history << 8) | u16::from(byte);
    }
    bits
}

fn step_stationary(
    slots: &mut [LocalPriorSlot; 128],
    index: usize,
    key: u16,
    byte: u8,
    base: f64,
) -> (f64, u8) {
    // The cursor uses values 0..28. Its high bit carries the physical MRU slot.
    const SECOND_MRU: u8 = 0x80;
    let mru = usize::from(slots[index].next & SECOND_MRU != 0);
    let first = index + mru;
    let second = index + (mru ^ 1);
    let hit_first = slots[first].len != 0 && slots[first].key == key;
    let i = if hit_first { first } else { second };
    let used = if slots[i].key == key { slots[i].len } else { 0 };
    let p = slots[i].predict::<16>(key, byte, base);
    slots[i].next &= !SECOND_MRU;
    slots[i].observe(key, byte);
    slots[index].next = (slots[index].next & !SECOND_MRU) | if i == index { 0 } else { SECOND_MRU };
    (p, used)
}

fn verify_stationary(models: &PriorBudgetModels, data: &[u8], multiplier: u32) {
    let mut canonical = [LocalPriorSlot::default(); 128];
    let mut stationary = canonical;
    let mut history = u16::from_be_bytes([data[0], data[1]]);
    for &byte in &data[2..] {
        let row = models.base.keys.binary_search(&history).ok();
        let base = models.base.probability_for_row(&models.marginal, row, byte);
        let index = ((u32::from(history).wrapping_mul(multiplier) >> 26) as usize) * 2;
        let a = step_prior_cache::<2, 16>(&mut canonical, index, history, byte, base);
        let b = step_stationary(&mut stationary, index, history, byte, base);
        assert_eq!((a.0.to_bits(), a.1), (b.0.to_bits(), b.1));
        let mru = usize::from(stationary[index].next & 0x80 != 0);
        for k in 0..2 {
            let a = canonical[index + k];
            let b = stationary[index + (mru ^ k)];
            assert_eq!(
                (a.key, a.len, a.next, a.bytes),
                (b.key, b.len, b.next & 0x7f, b.bytes)
            );
        }
        history = (history << 8) | u16::from(byte);
    }
}

#[test]
#[ignore = "paired CPU timing of physical slot movement versus packed recency"]
fn heldout_external_online_two_way_stationary_timing() {
    let root = env::var_os("SYNTHERA_HORIZON_DIR").expect("pinned input directory");
    let root = Path::new(&root);
    let models = prior_budget_models(root);
    const REPS: usize = 48;
    let empty = [LocalPriorSlot::default(); 128];
    assert_eq!(std::mem::size_of_val(&empty), ONLINE_BUDGET);
    for (label, sha) in HASH_WAYS_EXCERPTS {
        let data = checked_input(root, &format!("ways-{label}"), 16_384, sha);
        for (map, multiplier) in [(0, 0x9e37_79b1), (2, 0xc2b2_ae35)] {
            verify_stationary(&models, &data, multiplier);
            let rotate = || {
                timeable_stationary_score::<false>(
                    black_box(&models),
                    black_box(&data),
                    black_box(multiplier),
                )
            };
            let tagged = || {
                timeable_stationary_score::<true>(
                    black_box(&models),
                    black_box(&data),
                    black_box(multiplier),
                )
            };
            let expected = rotate();
            assert_eq!(expected.map(f64::to_bits), tagged().map(f64::to_bits));
            let n = (data.len() - 2) as f64;
            println!(
                "STATIONARY_SCORE,{label},{map},{:.9}",
                expected.iter().sum::<f64>() / n
            );
            let measure = |arm: &dyn Fn() -> [f64; 2]| {
                let t = Instant::now();
                for _ in 0..REPS {
                    assert_eq!(
                        black_box(arm()).map(f64::to_bits),
                        expected.map(f64::to_bits)
                    );
                }
                t.elapsed().as_nanos() as f64 / (REPS as f64 * n)
            };
            for round in 0..8 {
                let (a, b) = if (round + map / 2) % 2 == 0 {
                    (measure(&rotate), measure(&tagged))
                } else {
                    let b = measure(&tagged);
                    (measure(&rotate), b)
                };
                println!(
                    "STATIONARY_PAIR,{label},{map},{round},{a:.4},{b:.4},{:.8}",
                    b / a
                );
            }
        }
    }
}
