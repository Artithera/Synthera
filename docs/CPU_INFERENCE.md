# Trace-free inference

The eager and lazy predictors advance the same recurrence as training,
without allocating the per-neuron training snapshots on each byte.
The session keeps one additional width-sized float buffer for the
previous relay bus. As the current group's voltages are overwritten,
the forward loop carries the preceding neuron's old voltage, including
the wrap from the last neuron to the first. Training still records the
snapshots it needs. Routing, group cache policy and checkpoint layout
are unchanged.

## CPU spot check

These are median bytes per second from three alternating old/new
pairs on an AMD EPYC 9V74 Linux worker, with release builds using Rust
1.85.0. All group weights could stay in memory; this is not a benchmark
of cold group reads, trained-model quality, or peak process memory.

| Width / groups / active | Evaluation | Before | After | Change |
| --- | --- | ---: | ---: | ---: |
| 8 / 2 / 1 | Frozen | 370,639 | 389,581 | +5.1% |
| 8 / 2 / 1 | Session plasticity | 369,972 | 398,034 | +7.6% |
| 32 / 8 / 2 | Frozen | 94,242 | 98,971 | +5.0% |

One width-32 pair and one width-8 plastic pair were marginally slower
after the change, so these medians are a spot check, not a speed
guarantee. All recorded BPB and accuracy fields in these pairs matched.
Separate before/after training and full online adaptation produced
byte-identical checkpoints at widths 8, 32 and 64 on the first 16 KiB.
A unit test checks exact prediction bits against traced forward passes
with and without plasticity, including width one.

To reproduce, build the parent and candidate with
`cargo build --locked --release --bin synthera`; put their executable
paths in `OLD` and `NEW`. In a fresh scratch directory, create the 512 KiB
input and run each before/after pair three times, reversing order on
the second pair:

```bash
line='SYNTHERA routes byte sequences and updates its recurrent state.'
for ((i = 0; i < 16384; i++)); do printf '%s\n' "$line"; done > stream.long
head -c 524288 stream.long > stream
"$OLD" init --seed 73 --width 8 --groups 2 --active 1 --chunk 32 --out w8.synthera
"$OLD" init --seed 73 --width 32 --groups 8 --active 2 --chunk 32 --out w32.synthera
for cmd in "$OLD" "$NEW"; do
  "$cmd" eval --model w8.synthera --data stream --cache-groups 2
  "$cmd" eval --model w8.synthera --data stream --cache-groups 2 --adaptive
  "$cmd" eval --model w32.synthera --data stream --cache-groups 8
done
```

## Two-group routing without a temporary ranking vector

When exactly two groups are active, a single scan keeps the winner
and runner-up under the same score order as general top-k. This
avoids building a temporary vector and partitioning it. The lower
group ID still wins a score tie, including ties after a later group
takes first place. All other active counts keep their old paths.

Using the first 128 KiB from the same synthetic stream above, five
alternating release-build pairs on an AMD EPYC 9V74 Linux worker gave
these median rates. The cache capacity equalled the number of groups:

| Width / groups / active / chunk | Before (bytes/s) | After | Change |
| --- | ---: | ---: | ---: |
| 1 / 256 / 2 / 1 | 261,956 | 301,656 | +15.2% |
| 8 / 64 / 2 / 1 | 254,791 | 275,287 | +8.0% |
| 32 / 8 / 2 / 32 | 96,468 | 98,442 | +2.0% |

The larger gains are on deliberate every-byte routing workloads.
The default-shaped model routes less often, and one of its five pairs
ran slightly slower. Reported loss and accuracy matched. Starting from
the same three initial checkpoints, one epoch of training and a pass
of full online adaptation at learning rate 0.01 produced byte-identical
before/after checkpoints on the first 8 KiB.

Reuse the `OLD` and `NEW` procedure above with this change and its parent.
Create the three models with the table settings and seed 73, using the
old binary. Run `eval --model <path> --data stream-128 --cache-groups <groups>`
five times for each binary and model, alternating which binary runs first
in each pair. Create `stream-128` with `head -c 131072 stream`.

## Trace-free bias-only adaptation

Bias-only adaptation updates the output bias but not the readout or
recurrent weights. It now uses the prediction path without retaining
training snapshots. Session plasticity still advances on each byte,
and the reported probability is computed before the observed byte
changes the bias. The full and readout-only modes still keep their
training traces.

Five alternating release-build pairs on an AMD EPYC 9V74 Linux worker
gave the following median rates for `adapt --bias-only` on a 64 KiB
synthetic text stream. All models use seed 73 and chunk 32.

| Width / groups / active | Before (bytes/s) | After | Change | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| 8 / 2 / 1 | 351,634 | 363,006 | +3.2% | 3/5 |
| 32 / 8 / 2 | 89,732 | 95,653 | +6.6% | 5/5 |
| 64 / 8 / 4 | 21,966 | 22,070 | +0.5% | 4/5 |

Every bias-only output checkpoint matched byte for byte, as did shorter
full and readout-only comparisons at each shape. The latter were
correctness checks, not speed measurements. The width-64 median gain
is small enough to treat as effectively flat in this spot check.

To reproduce, use release binaries from before and after the change.
Make the 8 KiB warmup file by taking the first 8,192 bytes of the
repeated inference sentence above. Make the 64 KiB adaptation file
from the first 65,536 bytes of the repeated sentence
`New byte streams let us compare local learning and prediction cost.`
with one LF after each copy. Initialize each shape and train on the
warmup with the old binary for one epoch at learning rate 0.04. Start
each paired `adapt --bias-only --lr 0.01` run from that same model,
and use a fresh output path each time.

## Bounded projection updates in readout-only streams

The streaming readout-only mode needs the current neuron activations
but does not update neuron or router weights. It uses current session
state instead of keeping training snapshots. For each output row,
the update skips per-weight clipping only when the gradient factor
and every activation are finite and within `[-1, 1]`. Their product
cannot escape that interval. Other values use the original checked
update, and the multiplication order is unchanged. Full adaptation
still calls the original recurrent step; mode selection is outside the
byte loop. The public single-step method also retains its original path.

Use the warmup checkpoints and adaptation sentence above. Score 32 KiB
instead of 64 KiB with `--readout-only --lr 0.01`. Five alternating
before/after release-build pairs on an AMD EPYC 9V74 Linux worker gave
these median rates:

| Width / groups / active | Before (bytes/s) | After | Change |
| --- | ---: | ---: | ---: |
| 8 / 2 / 1 | 208,912 | 320,399 | +53.4% |
| 32 / 8 / 2 | 38,780 | 78,534 | +102.5% |
| 64 / 8 / 4 | 10,153 | 19,280 | +89.9% |

All paired readout-only checkpoints matched byte for byte. Separate
tests compare the new kernel with the original on saturated and
nonfinite inputs and compare every prediction in a readout stream.

As a control, the same full-adaptation command without the mode flag
produced identical checkpoints and median throughput changes of +0.9%,
−1.5% and −0.1%, respectively. Those controls used seven alternating
128 KiB pairs at width 8 and five 32 KiB pairs at widths 32 and 64.
The reported gains are specific to readout-only streaming.

## Cache budget for every-byte routing

For the eight-group, two-active, width-eight pilot, the smaller
cache cost much more throughput when the model rerouted every
byte. Raising `--cache-groups` from 2 to 8 made the same v4
checkpoint 3.3× faster in this CPU spot check without changing
its held-out loss. The standard cadence was less sensitive.

| Resident group limit | Group weights at limit | Every byte (bytes/s) | Every 32 bytes (bytes/s) |
| ---: | ---: | ---: | ---: |
| 2 | 32.6 KiB | 87,958 | 291,756 |
| 4 | 65.1 KiB | 117,132 | 290,016 |
| 8 | 130.3 KiB | 292,962 | 302,219 |

These are medians of five timed Linux release runs per setting
after one warmup, pinned to one AMD EPYC 9V74 CPU. Group weights
exclude router, session and other process memory. Loss and
accuracy were identical across cache limits for each checkpoint.
The two models were trained at their respective cadences with
the same seed and 32-byte training window; on this held-out
stream they scored 4.151 and 4.686 BPB respectively. This is a
one-seed, one-stream tradeoff, not a filesystem benchmark:
the warmed runs do not imply these group reloads hit physical
storage. When benchmarking the faster cadence, report the cache
limit alongside throughput.

Use the pinned Shakespeare input in [Research](RESEARCH.md) and
the release CLI path in `S`. In a fresh directory:

```bash
set -e
head -c 131072 shakespeare > source
dd if=shakespeare of=heldout bs=16384 skip=40 count=4
for r in 1 32; do
  "$S" init --width 8 --groups 8 --active 2 --chunk 32 --route-every "$r" --seed 73 --out "$r.init"
  "$S" train --model "$r.init" --data source --epochs 12 --lr 0.04 --out "$r.synthera"
  for cache in 2 4 8; do
    for i in {0..5}; do
      "$S" eval --model "$r.synthera" --data heldout --cache-groups "$cache"
    done
  done
done
```

Use the same CPU affinity for all timing runs if available.
Ignore the first rate per setting and take the median of the
remaining five.

### Where a larger cache recovers the sparse speed advantage

In the [equal-size compiler benchmark](ARCHITECTURE.md#two-versus-eight-active-groups-at-equal-stored-capacity),
keep the two-active checkpoint fixed and test cache limits of 2, 4, 6,
and 8. Compare against the all-active model with eight resident groups.
Both have eight groups of width eight and run with the same stored
parameter count. The second timing stream uses Shakespeare, a different
input domain for the same Rust-trained checkpoints.

| Two-active cache slots | Weight budget | Rust excerpts, speed ratio | Shakespeare, speed ratio |
| ---: | ---: | ---: | ---: |
| 2 | 32.6 KiB | 0.77–0.83× | 0.62–0.65× |
| 4 | 65.1 KiB | 0.99–1.05× | 0.79–0.87× |
| 6 | 97.7 KiB | 1.40–1.45× | 1.13–1.37× |
| 8 | 130.3 KiB | 2.07–2.18× | 2.10–2.15× |

Ratios compare sparse to all-active throughput; each range spans the
three per-seed medians. With four slots, sparse was roughly tied on Rust and slower on
Shakespeare. Six was the smallest tested limit that won every paired
trial on both inputs.
The reported sparse loss and accuracy were identical across all
four limits for each stream and seed. Weight budgets exclude router,
session, allocator and process overhead; they aren't peak RSS.

A separate instrumented run counted lazy group loads, including first
loads. On the Rust stream, the 2-, 4-, 6-, and 8-slot limits incurred
137,821–144,603, 85,353–93,556, 35,491–42,925, and 8 loads,
respectively. At six slots, Shakespeare still needed 51,571–72,737 loads. The all-active model loaded only eight groups. These were
warmed runs; reloads do not imply physical disk reads.

Recreate the epoch-12 checkpoints and 128 KiB `timing-stream` with
the linked recipe. For the literary stream, extract zero-based blocks
40–47 from the pinned Shakespeare file used above:

```bash
dd if=shakespeare of=timing-literary bs=16384 skip=40 count=8
```

Use the Rust 1.85.0 release CLI, Linux and one pinned EPYC 9V74 CPU.
Warm each arm once per seed and stream. In five rounds, rotate the
order of the all-active arm followed by the four sparse limits in
ascending order, starting one slot later for each round. Compare user
plus system CPU seconds with the all-active run from the same round.
To reproduce the load counts, use a separate scratch build with a
zeroed counter on `LazyModel`, increment it only on a miss inside
`ensure`, and print after `eval`. Do not time the instrumented binary.

## Reuse routing energy between consecutive byte decisions

Every-byte routing now updates the mean absolute voltage for the
previously active groups and reuses the other means. Inactive groups
have not changed since the previous decision. That keeps the same
addition order inside each mean, router scores, and tie breaks.
Longer intervals retain the full recomputation on routing ticks.
The first every-byte decision allocates one float per group in the
session. Checkpoints contain no cache state and need no conversion.

On one pinned AMD EPYC 9V74 core, a two-group lazy cache was
**8–14% faster** across three width-eight checkpoints trained
with every-byte routing (median of five paired trials per seed).
The same seed-73 checkpoint gained 2% with all eight groups
resident. An interval-32, width-eight untrained control with all
eight groups resident moved about −2%. These are warm-cache,
single-stream results, not a claim about other CPUs. The CLI loss
and accuracy stayed unchanged, and training the seed-73 model
from scratch produced a byte-identical checkpoint.

Compare release builds from before and after the change. From the
[pinned Shakespeare file](CROSS_DOMAIN_ADAPTATION.md), fit the first
131,072 bytes for three epochs at rate 0.04. Hold out 16 KiB blocks
48–51 as one 64 KiB stream. Initialize with `--groups 8 --active 2
--width 8 --chunk 32 --route-every 1` and seeds 73, 101, and 199.
Use `eval --cache-groups 2` and alternate which binary runs first.

### Refill a cache slot without reallocating its weights

When the lazy cache evicts a same-width group, it now refills
that group's ten existing weight buffers instead of allocating
new ones. The group becomes visible under its new ID only after
all weights pass validation. A failed refill drops the partially
written block. This changes neither resident capacity nor the
checkpoint format.

In the same 64 KiB, two-group-cache benchmark above, this step
alone increased throughput by **4–12%** across three trained
width-eight seeds (four alternating pairs after warmup, repeated
with the stream pinned to two different cores on the same CPU).
The reported BPB and accuracy were unchanged. With eight groups
resident or an untrained width-32 checkpoint, the measured gains were
about 1% in the first run, within the spread of paired results.

## Fixed-width CPU readout

At widths 8, 16, and 32, the readout exposes the row width to the
compiler. It uses the same dot-product order and weight layout, with no
new allocation or checkpoint change. Other widths use the general loop.

On an AMD EPYC 9V74 with all eight groups resident, the change increased
frozen evaluation throughput by **32–47% at width 8** and **58–70% at
width 32** (median of five paired runs per seed and core, range across
three seeds and two pinned cores). Width 8 with a two-group cache
improved 7% and 17% in the seed-73 runs; more of its time still goes to
reloading weights. In untrained single-seed controls at interval 32,
width 32 gained 69% and the unchanged width-16 path moved 4% within
the spread of the pairs. These are single-stream results from one CPU,
not a guarantee on other hardware.

Compare Linux release builds made with Rust 1.85.0. Use the
[pinned Shakespeare input](CROSS_DOMAIN_ADAPTATION.md), fit the first
128 KiB for three epochs at rate 0.04, and evaluate one 128 KiB stream
(blocks 40–47 of size 16 KiB). Initialize eight groups, two active,
32-byte training windows, `--route-every 1`, widths 8 and 32, and
seeds 73, 101, and 199. Keep the checkpoint and cache limit identical
between builds. Warm up each binary, pin both to the same core, and
alternate which runs first. Report median paired change using
`eval --cache-groups 8` or the stated smaller limit.

All compared loss and accuracy reports matched. For each width, a
separate two-epoch run starting from the same seed-73 checkpoint and
training on 4 KiB produced byte-identical weights. A release unit test
also compares every output logit's bits with the general loop.

### Width 16 follow-up

Specializing width 16 increased throughput by **22–50%** with all
eight groups resident and **11–13%** with a two-group cache in the
seed-73 runs. Width 64 did not justify a specialization: its results
were mixed, and the experimental build that specialized both widths
also slowed the existing width-8 path. It remains on the general loop.

Repeat the procedure above with the first 32 KiB as the fit stream
for two epochs and use blocks 48–51 as a 64 KiB evaluation stream.
Use five alternating pairs after warmup. Measure bytes per CPU
second (user plus system CPU time for each CLI process), then
take the median paired change. Results span three seeds and two
pinned EPYC 9V74 cores for the eight-group cache, and one seed on
those same cores for the two-group cache. Wall-clock results were
similar in these runs. Single-seed controls at widths 8, 13, and 32
showed no slowdown with the width-16-only change. Held-out reports
and a short training checkpoint matched before and after.
