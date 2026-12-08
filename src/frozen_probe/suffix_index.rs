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
