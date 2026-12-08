//! Test-only bucket index for the existing literal suffix backoff predictor.
use super::*;
use std::{hint::black_box, time::Instant};

const BUCKETS: usize = 4096;
const NIL: u16 = u16::MAX;

struct Bucket {
    first: u16,
    last: u16,
}

struct BucketCache {
    rows: Vec<Entry>,
    link: Vec<u16>,
    buckets: Vec<Bucket>,
    next_slot: usize,
}

fn bucket(short: u16) -> usize {
    (u32::from(short).wrapping_mul(0x9e37_79b1) >> 20) as usize
}

fn short_key(key: &[u8; MAX_ORDER]) -> u16 {
    u16::from_le_bytes([key[0], key[1]])
}

impl BucketCache {
    fn new(capacity: usize) -> Self {
        assert!(capacity > 0 && capacity <= usize::from(NIL));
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
        let key = u128::from(history as u64).to_le_bytes();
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
            key: u128::from(history as u64).to_le_bytes(),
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
        self.rows.capacity() * size_of::<Entry>()
            + self.link.capacity() * size_of::<u16>()
            + self.buckets.capacity() * size_of::<Bucket>()
    }
}

#[test]
fn bucket_suffix_cache_filters_collisions_and_preserves_fifo() {
    let collision = (1..=u16::MAX).find(|&s| bucket(s) == bucket(0)).unwrap();
    let keys = [0, u128::from(collision), 1 << 16, 1, 1 << 64];
    for cap in [1, 2, 4, 9] {
        let mut scan = Cache::new(8, cap);
        let mut indexed = BucketCache::new(cap);
        for i in 0..200 {
            for &key in &keys {
                assert_eq!(indexed.counts(key), shared_counts(&scan, key));
            }
            let history = keys[(i * 7 + i / 4) % keys.len()];
            scan.observe(history, i as u8);
            indexed.observe(history, i as u8);
        }
    }
}

fn assert_trace(bytes: &[u8]) {
    let mut scan = Cache::new(8, CACHE_CAPACITY);
    let mut indexed = BucketCache::new(CACHE_CAPACITY);
    let mut history = 0;
    for (i, &target) in bytes.iter().enumerate() {
        assert_eq!(
            indexed.counts(history),
            shared_counts(&scan, history),
            "histograms differ at byte {i}"
        );
        if i >= MAX_ORDER {
            scan.observe(history, target);
            indexed.observe(history, target);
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
    const REPS: usize = 7;
    for (name, len, sha) in BACKOFF_TEST {
        let bytes = checked_input(root, name, len, sha);
        assert_trace(&bytes);
        let scan_bytes = Cache::new(8, CACHE_CAPACITY).ring.capacity() * size_of::<Entry>();
        let index_bytes = BucketCache::new(CACHE_CAPACITY).payload_bytes();
        assert_eq!((scan_bytes, index_bytes), (68 * 1024, 92 * 1024));
        let scan = || {
            score_path(
                Cache::new(8, CACHE_CAPACITY),
                &bytes,
                &reference,
                &prior,
                shared_counts,
                Cache::observe,
            )
        };
        let indexed = || {
            score_path(
                BucketCache::new(CACHE_CAPACITY),
                &bytes,
                &reference,
                &prior,
                BucketCache::counts,
                BucketCache::observe,
            )
        };
        let (mut scan_ns, mut index_ns) = ([0; REPS], [0; REPS]);
        for i in 0..=REPS {
            let ((st, sm), (it, im)) = if i % 2 == 0 {
                (scan(), indexed())
            } else {
                let (it, im) = indexed();
                (scan(), (it, im))
            };
            assert_eq!(sm.bytes, len as u64);
            assert_eq!(sm.bytes, im.bytes);
            assert_eq!(sm.negative_log_likelihood, im.negative_log_likelihood);
            assert_eq!(sm.accuracy(), im.accuracy());
            if i == 0 {
                println!(
                    "INDEX_SCORE,{name},{len},{scan_bytes},{index_bytes},{:.9},{:.9}",
                    sm.bits_per_byte(),
                    sm.accuracy()
                );
            } else {
                scan_ns[i - 1] = st;
                index_ns[i - 1] = it;
            }
        }
        scan_ns.sort_unstable();
        index_ns.sort_unstable();
        println!(
            "INDEX_TIME,{name},{REPS},{},{},{},{},{},{}",
            scan_ns[REPS / 2],
            index_ns[REPS / 2],
            scan_ns[0],
            scan_ns[REPS - 1],
            index_ns[0],
            index_ns[REPS - 1],
        );
    }
}
