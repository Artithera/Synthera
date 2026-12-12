# Sparse Electrochemical State Fabric (SESF) v0.1

This page describes the original byte engine. See the [continuous substrate](SUBSTRATE.md) for shared observation interfaces, latent prediction and learned retention, and [development experiments](DEVELOPMENT.md) for population recruitment in the byte engine.

## Motivation and invariants

Synthera was redesigned from a narrow symbolic/cognitive application into a **trainable reusable sequence model**. SESF is a single computational substrate, not a controller composed of fixed planner, language or memory modules. Its biological terminology is analogy only. No physical electrical chemistry, protein synthesis, biological claim of equivalence or frontier-scale result is asserted.

The design goal is to learn better predictors sooner and deliver more capable responses with less compute and RAM. Bounded recurrence, sparse local processing, independent control of resident weights and multiple time scales are ways to test that goal. Measure their [quality and resource costs](RESEARCH.md#how-to-compare-changes) together. Stored file size is secondary to the actual cost of running the model.

## Computational graph

With `G` interchangeable groups and `d` state channels per group, select `k` groups at the start of each `C`-byte chunk. Default `G=8, k=2, C=32`. Unselected groups do not perform embedding projection, state updates or output projection. The selected groups share a low bandwidth relay vector `b` of width `d`. The state vectors for all groups remain allocated (to permit cheap reactivation), but this bounded state is **not an attention key/value cache**.

For a selected group `g`, cell `j`, input byte `x`, old electrical `v`, chemical `c`, proteinlike `p`, and previous global relay `b`:

```text
z[g,j] = E[g,x,j] + we[g,j]*v[g,j] + wc[g,j]*c[g,j]
       + wp[g,j]*p[g,j] + wl[g,j]*v[g,(j-1) mod d] + wb[g,j]*b[j]

a[g,j] = sigmoid(gate[g,j] + 0.12*p[g,j] + 0.20*surprise)
r[g,j] = sigmoid(rc[g,j])                  # learned chemical retention
s[g,j] = sigmoid(rp[g,j])                  # learned proteinlike retention
v'[g,j] = v[g,j] + a[g,j]*(tanh(z[g,j]) - v[g,j])
c'[g,j] = r[g,j]*c[g,j] + (1-r[g,j])*v'[g,j]
p'[g,j] = s[g,j]*p[g,j] + (1-s[g,j])*c'[g,j]

b'[j] = mean(v'[g,j] for g in selected groups)
gain[g,x] = 2*sigmoid(router[x,g])
logit[y] = bias[y] + sum(g selected) gain[g,x] * dot(H[g,y,:],v'[g,:]) / sqrt(k*d)
P(y|history) = softmax(logit)[y]
```

Each group in this version has its own learned embedding `E`, output head `H`, recurrent couplings and retention parameters. For fixed `G,d,k`, inference uses constant recurrent state space and time linear in sequence length. It computes all 256 byte logits each step. Later versions support [GPU acceleration](GPU_TRAINING.md) for selected configurations.

At the start of a chunk, score each group with `router[previous_input,g] + 0.08*mean(abs(electrical_state[g]))`. Select the highest `k` scores, with deterministic tie breaking. The router is input conditioned, and its contribution to selected group output is trained through differentiable `gain`, while hard selection itself uses a stop gradient. The mild selected score penalty discourages permanent monopoly but does not guarantee load balance. This is **a heuristic hard routing policy**, not an unbiased policy gradient or soft mixture of experts.

`surprise` is an EMA of the **already observed** next-byte negative log likelihood divided by `ln(256)`; it controls next-step gating. It is detached from the backprop graph and never accesses future labels during generation. This is a simple neuromodulation analog, not a chemical simulator.

## Learning

Training examples are raw byte streams with an initial start-of-document marker. For each observed target `y_t`, the model processes previous input `x_{t-1}` and emits the distribution for `y_t`, then incorporates `y_t` at the following step. There is no future-token leakage. Recurrent state resets across documents and is carried across chunks *within* a document.

Loss is teacher-forced cross entropy. Manual reverse-mode differentiation propagates across all active steps of a chunk through `v, c, p` and the shared relay, accounting for identity-state propagation across skipped groups. The output head and selected routing gain receive gradients. Gradients are averaged per chunk and globally clipped before FP32 SGD; no Adam optimizer, parallel scans or gradient accumulation across documents. `C` is both routing interval and BPTT horizon. Routing decisions and surprise are detached. The router is not fully end-to-end trained through the top-k choice. Long-range temporal gradients are truncated, although the forward state persists.

Group parameter count: `G * d * (257 + 256 + 8)`; router: `257 * G`; output bias: `256`. Group work is proportional to `k*d*256`, and the selection step scans electrical group state once per chunk. The runtime and gradient memory cost should be profiled rather than inferred from nominal active parameter counts.

## Inference memory / portable checkpoint

A single `.synthera` file contains magic `SYNTHR03`, format version 3, validated dimensions, seed, cumulative trained byte count, output bias, router, and contiguous **independently addressable group blocks**, followed by an FNV64 integrity checksum. All scalar parameters are little-endian FP32, all sizes computed from validated metadata. An entire checkpoint may be up to 8 GiB (safety bound); nonfinite parameter values and mismatched checksums fail validation. The checksum protects against accidental corruption, **not adversarial tampering**. Treat files from unknown sources as untrusted data.

`LazyModel` checks the file once, then only reads active group blocks into a bounded LRU. Resident memory is approximately `O(G*d + G*257 + k*d*(257+256+8))` FP32 values plus the small logits and temporary activation buffers, rather than `O(G*d*(257+256+8))` weights. On a switch, filesystem I/O adds latency. `Model::load` deliberately loads all weights for training. There is **no automatic per-parameter quantization, page mapping, mmap or GPU VRAM backend yet**.

To opt in to a routing interval separate from the 32-byte
training window, initialize a new model with e.g.:

```bash
synthera init --groups 8 --active 2 --width 8 --chunk 32 --route-every 1 --out separate.synthera
synthera inspect --model separate.synthera
```

This opt-in writes `SYNTHR04` (version 4), adding a validated
four-byte routing interval before the bias. Training, continuation,
eager and lazy inference all use the saved cadence automatically.
Default initialization, including when the requested cadence equals
the training window, still writes the byte-compatible v3 layout.
This build also reads and writes `SYNTHR05` for the optional associative
memory. It stores the routing interval, four FP32 similarity coefficients
and one FP32 gate logit before the bias. Older builds cannot open v5.
With all extensions off the v3 and v4 layouts are unchanged.

`SYNTHR06` stores the routing interval, a u32 pathway mask and the FP32
parameters required by the enabled [SESF experiments](SESF2.md). The mask
persists inference behavior even for options with no additional weights.
The order is shared scales, contextual routing, compressed relay, local
composition, optional associative weights, then the ordinary bias, router
and group blocks. Missing sections consume no space. Unknown bits and
conflicting readouts are rejected. Neither session traces nor training
buffers are serialized. No extension is enabled on older files by loading.

Saving stages a new file and atomically publishes it through a hard link on the same filesystem, refusing to overwrite any existing destination. The user must choose a new file for continued training. Checkpoints store no hidden session state or optimizer moments, and are resumable at document boundaries. Exact continuation through a partially read file is not supported.

## Evaluation and falsification

Use held-out files with deduplicated training material. The built-in benchmark trains identically initialized models in two modes: sparse `k` and all-groups `G`. Report cross entropy as **bits per byte**, accuracy, training and inference throughput, elapsed wall time, parameter count, and process peak RSS if available. At fixed total parameter count, sparse and dense-execution modes receive different computational budgets. Process RSS peak is cumulative, not the exact resident model allocation.

Required follow-up experiments: (1) scaling curves at matched tokens and FLOPs; (2) a similarly sized Transformer and RWKV/Mamba external baseline; (3) ablate each `c,p,surprise,relay,router` mechanism independently; (4) multi-seed evaluation; (5) long-context retrieval and continual-learning forgetting; (6) disk-cache miss/latency profiles; (7) numerical training stability and precision experiments. Do not claim equal intelligence at a fraction of the compute without reproducing that result.

### Does more stored capacity help at fixed active width?

Not in this pilot. With two active groups of width eight per byte,
moving from two total groups to four or eight raised held-out loss
in every seed/excerpt comparison. Compared with two total groups,
four-group models' excerpt means were 0.038–0.054 BPB
worse, and the eight-group means were 0.043–0.060 BPB worse.
The first-order byte reference, fit once to the same training
bytes, still won on every excerpt.

| Held-out 16 KiB excerpt | 2 total groups | 4 total groups | 8 total groups | First-order byte reference |
| --- | ---: | ---: | ---: | ---: |
| Shakespeare block 42 | 4.982 | 5.034 | 5.040 | 4.014 |
| Shakespeare block 60 | 4.843 | 4.897 | 4.903 | 3.821 |
| Austen block 12 | 4.805 | 4.843 | 4.848 | 4.382 |
| Austen block 28 | 4.697 | 4.739 | 4.744 | 4.152 |

Losses are bits per byte, averaged across seeds 73, 101 and 199
except for the deterministic reference. Training used three epochs
over the same 128 KiB Shakespeare prefix at rate 0.04 and chunk 32.
The two-group condition has no inactive groups; the other two route
among more stored groups. Active neurons per byte and data exposure
are matched, but total parameters, router work, and exact initialized
weights are not. This does not isolate the effect of routing from
how often each group gets trained.

One CPU-pinned Linux spot check (seed 73, separate 128 KiB
Shakespeare block range) measured about 303k, 308k and 300k
bytes/s for two, four and eight total groups respectively. Those
are six-run medians after warmup; no speed advantage is established.
The checkpoint files were 36,476, 71,876 and 142,676 bytes. Each
lazy cache could hold all its groups and did reach that occupancy
on this stream, so the measurements do not represent disk churn
or an equal-resident-memory budget.

Reproduce with the pinned [Shakespeare](RESEARCH.md) and
[Austen](CROSS_DOMAIN_ADAPTATION.md#reproduce) inputs. Set `S` to the
release CLI and `B` to the release `byte_bigram` example, then run
in a new directory alongside the input files:

```bash
set -e
head -c 131072 shakespeare > source
for f in shakespeare-{42,60} austen-{12,28}; do
  dd if="${f%-*}" of="$f" bs=16384 skip="${f##*-}" count=1
  "$B" "$f" source
done
for seed in 73 101 199; do
  mkdir "$seed"
  for g in 2 4 8; do
    model="$seed/$g.synthera"
    "$S" init --groups "$g" --active 2 --width 8 --chunk 32 --seed "$seed" --out "$seed/$g.init"
    "$S" train --model "$seed/$g.init" --data source --epochs 3 --lr 0.04 --out "$model"
    for f in shakespeare-{42,60} austen-{12,28}; do
      "$S" eval --model "$model" --data "$f" --cache-groups "$g"
    done
  done
done
```

For the timing stand-alone comparison, extract eight 16 KiB blocks
starting at Shakespeare block 25 (zero-indexed). Score that stream
with seed 73 as above, pin to the same CPU, and rotate model order
across six measured rounds after warming up each model once.

### Does longer training close the stored-capacity gap?

Not at an equal epoch budget in this pilot. With the same two
active groups per byte, the eight-group model improved after
replaying the training prefix, but the two-group model still led
in all 12 seed/excerpt comparisons at epochs 3, 6, and 12. The
mean gap grew from 0.052 BPB at epoch 3 to 0.390 at epoch 6, then
narrowed to 0.349 at epoch 12. The eight-group model at epoch 12
did beat the two-group model at epoch 3 in every comparison, but
that used four times as many training byte exposures.

| 16 KiB excerpt | 2 groups, 6 epochs | 2 groups, 12 epochs | 8 groups, 6 epochs | 8 groups, 12 epochs | Frozen first-order counts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shakespeare block 42 | 4.564 | 4.150 | 4.971 | 4.560 | 4.014 |
| Shakespeare block 60 | 4.431 | 4.035 | 4.834 | 4.429 | 3.821 |
| Austen block 12 | 4.470 | 4.248 | 4.832 | 4.538 | 4.382 |
| Austen block 28 | 4.333 | 4.095 | 4.721 | 4.398 | 4.152 |

Mean BPB across seeds 73, 101 and 199, except deterministic
counts. The two-group model at epoch 12 beat the frozen
first-order reference in five of six Austen results, but not
on Shakespeare. That is a cross-author result against a frozen
reference, not a win over the stronger adaptive count baselines.

Only the number of repeated passes changed relative to the
preceding pilot; the prefix, excerpts, shape within each arm,
and 0.04 training rate stayed fixed. No validation checkpoint
was selected. Average possible group exposure is not observed
per-group utilization, and matching epochs is not matching
router work. The result does not establish why the larger
model learns more slowly or what happens with more unique text.

With the same pinned inputs and split files from the preceding
experiment, run this in new output directories:

```bash
set -e
for seed in 73 101 199; do
  d="long-$seed"; mkdir "$d"
  for g in 2 8; do
    model="$d/$g.init"
    "$S" init --groups "$g" --active 2 --width 8 --chunk 32 --seed "$seed" --out "$model"
    prev=0
    for e in 3 6 12; do
      next="$d/$g-$e.synthera"
      "$S" train --model "$model" --data source --epochs "$((e-prev))" --lr 0.04 --out "$next"
      model="$next"; prev="$e"
      for f in shakespeare-{42,60} austen-{12,28}; do
        "$S" eval --model "$model" --data "$f" --cache-groups "$g"
      done
    done
  done
done
```

### Measure which groups actually run

Use the frozen inference diagnostic on any of the checkpoints
above. It counts every scored byte for the groups that processed
it, including the last partial routing chunk.

```bash
cargo run --locked --release --example route_usage -- long-73/8-12.synthera shakespeare-42
```

`active_bytes` is the count for one group, and `stream_share` is
that count divided by the scored byte count. Shares sum to the
number of active groups, not one, because each byte uses several
groups. To measure the fraction of all assignments accounted for
by the top two groups, divide their summed counts by the sum of
all group counts. The diagnostic loads weights eagerly and does
not update them. It measures held-out selection, not actual
training-time exposure or lazy-cache behavior.

On Shakespeare block 42, the top two groups of the eight-group
models accounted for 38.6–41.1% of all assignments across three
seeds at epoch 3, rising to 75.1–85.7% at epoch 12. The reported
BPB matched normal evaluation to its printed precision. This
shows that use concentrated on this excerpt; it does not show
that concentration caused the eight-group model's higher loss.

### Can a trained checkpoint route more often at inference?

The `route_usage` diagnostic can override how many bytes elapse
between routing decisions without editing the checkpoint. On the
eight-group, two-active checkpoints trained for 12 epochs above,
an independent Shakespeare block 25 selected routing every byte
for all three seeds from intervals 1, 8, 32 and 128. Against the
trained interval of 32, that setting saved 0.009–0.030 BPB on all
12 held-out seed/excerpt comparisons (0.018 BPB mean).

| 16 KiB excerpt | Every byte | Every 8 bytes | Every 32 bytes | Every 128 bytes |
| --- | ---: | ---: | ---: | ---: |
| Shakespeare block 42 | 4.545 | 4.556 | 4.560 | 4.565 |
| Shakespeare block 60 | 4.409 | 4.424 | 4.429 | 4.431 |
| Austen block 12 | 4.521 | 4.540 | 4.538 | 4.538 |
| Austen block 28 | 4.377 | 4.392 | 4.398 | 4.402 |

Cells average seeds 73, 101 and 199. More frequent routing did
not spread use: the top two groups' mean assignment share rose
from about 82% to 84% under the every-byte setting. It still did
not close the gap to the two-group neural model or the frozen
first-order baseline. This is a frozen inference comparison, not
an ablation of training sequence length or a general default.

In one CPU-pinned seed-73 Linux timing check on 128 KiB of
Shakespeare (blocks 25–32), every-byte routing took about 2%
longer by median paired wall time. Seven alternating release
pairs after warmup included eager model loading and diagnostic
counting. This small difference is not a production throughput
claim; the cost could grow for more groups or a tighter lazy
cache.

To reproduce, build the release example and point `R` to the
executable. With the existing test files and checkpoints, run:

```bash
set -e
dd if=shakespeare of=shakespeare-25 bs=16384 skip=25 count=1
for seed in 73 101 199; do
  for interval in 1 8 32 128; do
    for f in shakespeare-{25,42,60} austen-{12,28}; do
      "$R" "long-$seed/8-12.synthera" "$f" --route-every "$interval" > "$seed.$interval.$f"
    done
  done
done
```

Use the lowest block-25 BPB per seed (shorter interval on ties),
then compare its results on the other four excerpts to interval
32. Omitting the flag keeps the checkpoint setting.

### What if training also routes every byte?

Routing every byte **during training and evaluation** improved the
eight-group model without shortening its 32-byte backpropagation
window. With inference fixed at every byte, the training change
saved 0.227–0.423 BPB across all 12 comparisons after three
epochs, and 0.140–0.497 BPB across all 12 after twelve epochs.
But evaluating the new checkpoints at the original 32-byte
routing interval made them markedly worse. Training and
inference cadence cannot be treated as interchangeable here.

| Held-out excerpt after 12 epochs | Train 32, eval 32 | Train 32, eval 1 | Train 1, eval 32 | Train 1, eval 1 |
| --- | ---: | ---: | ---: | ---: |
| Shakespeare block 42 | 4.560 | 4.545 | 5.406 | 4.166 |
| Shakespeare block 60 | 4.429 | 4.409 | 5.235 | 4.060 |
| Austen block 12 | 4.538 | 4.521 | 5.241 | 4.328 |
| Austen block 28 | 4.398 | 4.377 | 5.146 | 4.161 |

Cells are mean bits per byte across seeds 73, 101 and 199 using
the same initial weights for each training pair, the same
128 KiB prefix, two active groups of width eight, and rate
0.04. With every-byte routing at both stages, the top two
groups handled 38–39% of assignments, compared with 83–85%
under every-byte evaluation of the standard checkpoints.
Neither attention nor an extra context channel was added.
The smaller two-group model at 12 epochs still had lower loss
on all four excerpt means. This test does not isolate why
group usage changed, or establish a general routing default.

For reproducibility, the standard build was
`6bd8dcefb9abb7036eee35cbb34e5176eac88742`. In a **separate
scratch checkout** of that commit, remove only this guard
from `fn route` in `src/model.rs`:

```rust
if session.ticks % config.chunk as u64 != 0 {
    return;
}
```

Build the release `synthera` binary in each checkout. Run the
preceding longer-training commands separately for each build,
using only the eight-group arm, the same seed per pair, and
3 epochs followed by 9 more. Keep `--chunk 32` in both
builds so gradient accumulation and truncation still span
32 bytes. For evaluation, use the **unmodified build** of
`route_usage` on both sets of checkpoints with
`--route-every 1` and `--route-every 32`, on the same four
excerpts. The scratch build does not encode its override in
the checkpoint; these files require explicit inference
selection and are not release artifacts.

### Does every-byte routing transfer to source code?

Yes, on these held-out Rust parser excerpts. With the same two active
groups of width eight, routing every byte in the eight-group model
saved 0.065–0.294 BPB versus routing every 32 bytes after three
epochs, and 0.348–0.925 BPB after twelve. Both ranges cover all
12 seed/excerpt pairs, with training and evaluation cadence matched.

| Held-out block after 12 epochs | Eight groups, train/eval 32 | Eight groups, train 32/eval 1 | Eight groups, train/eval 1 | Two groups, both active | Online order 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Expression 1 | 3.774 | 3.673 | 3.339 | 3.604 | 2.454 |
| Expression 3 | 3.380 | 3.315 | 3.010 | 3.146 | 2.265 |
| Type 0 | 4.385 | 4.143 | 3.769 | 3.856 | 2.657 |
| Type 1 | 4.009 | 3.910 | 3.533 | 3.634 | 2.641 |

Neural cells are means across seeds 73, 101 and 199. At twelve epochs,
every-byte routing also beat the two-group model in all 12 pairs
by 0.069–0.563 BPB (mean 0.147), unlike the earlier literary excerpt
means. At three epochs it won 10 of 12. This matches the active width
and byte budget, not total parameters (35,656 vs. 9,106) or runtime.
The inexpensive order-2 predictor still beat every neural result.

With evaluation held at every byte, changing the training cadence
to match saved 0.279–0.416 BPB in all 12 comparisons at twelve
epochs. Evaluating those same every-byte checkpoints at 32 bytes
instead added 1.251–1.482 BPB. The backpropagation window stayed at
32 bytes throughout, and no default changed.

The fit stream is all 130,905 bytes of Rust 1.85.0's `item.rs`; eval
starts with a fresh session on each 16 KiB block from `expr.rs` and
`ty.rs`. The [pinned parser sources and hashes](ONLINE_ADAPTATION.md#does-the-neural-edge-survive-matched-in-domain-priors)
are the same as in the matched-domain adaptation experiment. The
neural models never update their weights on the test bytes. The
count baseline uses the same fit file and updates counts only
**after** scoring each test byte; it is a useful practical baseline,
not a frozen or parameter-matched control. These files share a crate,
so this does not establish transfer across projects or languages.

Run on `8f7ee086e32d525d7b87dc4c2ab717ffcd7e912a` with Rust 1.85.0.
Build with `cargo build --locked --release --bin synthera --example
route_usage --example byte_bigram`. In a scratch directory alongside
the three raw files, set `S`, `R` and `B` to the absolute release paths:

```bash
set -e
for spec in expr:1 expr:3 ty:0 ty:1; do
  file=${spec%:*}; block=${spec#*:}
  dd if="$file.rs" of="$file-$block" bs=16384 skip="$block" count=1
  test "$(wc -c < "$file-$block")" -eq 16384
  "$B" --recent-order2 "$file-$block" item.rs
done
test "$(wc -c < item.rs)" -eq 130905
for seed in 73 101 199; do
  for arm in dense 32 1; do
    groups=8; interval=$arm
    if [ "$arm" = dense ]; then groups=2; interval=32; fi
    dir="$arm-$seed"; mkdir "$dir"
    "$S" init --groups "$groups" --active 2 --width 8 --chunk 32 \
      --route-every "$interval" --seed "$seed" --out "$dir/init.synthera"
    "$S" train --model "$dir/init.synthera" --data item.rs \
      --out "$dir/3.synthera" --epochs 3 --lr 0.04
    "$S" train --model "$dir/3.synthera" --data item.rs \
      --out "$dir/12.synthera" --epochs 9 --lr 0.04
    for epoch in 3 12; do
      for block in expr-1 expr-3 ty-0 ty-1; do
        "$R" "$dir/$epoch.synthera" "$block"
        if [ "$arm" = 32 ]; then
          "$R" "$dir/$epoch.synthera" "$block" --route-every 1
        elif [ "$arm" = 1 ]; then
          "$R" "$dir/$epoch.synthera" "$block" --route-every 32
        fi
      done
    done
  done
done
```

### Cross-project check: Rust compiler to syn

The same compiler-trained checkpoints transferred to four held-out
excerpts from [syn 2.0.106](https://docs.rs/crate/syn/2.0.106/source/src/).
After twelve epochs, routing every byte at both stages beat
32-byte routing in all 12 seed/excerpt pairs by 0.327–0.404 BPB
(mean 0.368). The gain was already 0.062–0.268 BPB at three epochs.
Holding evaluation at every byte still favored training every byte
by 0.250–0.312 BPB after twelve epochs. Inference routing alone
does not explain the result.

| syn block, twelve epochs | Eight groups, train/eval 32 | Eight groups, train 32/eval 1 | Eight groups, train/eval 1 | Two groups, both active | Online order 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Item 1 | 4.326 | 4.220 | 3.938 | 5.415 | 2.325 |
| Item 3 | 3.456 | 3.374 | 3.080 | 3.120 | 1.939 |
| Type 0 | 4.013 | 3.920 | 3.650 | 3.740 | 2.252 |
| Type 1 | 3.377 | 3.302 | 3.032 | 3.100 | 1.789 |

These are three-seed means, except deterministic counts. The
every-byte model also beat the two-group comparison in all 12
pairs after twelve epochs (median gain 0.073 BPB). One poor
two-group run on Item 1 (seed 101, 7.184 BPB, checked with both
eager and lazy inference) inflates its mean. The cheaper adaptive
count baseline still led on every excerpt. No syn code was used
for weight training. This tests transfer to another Rust parser,
not other languages or unrelated code, and matches active width
rather than total parameters or compute.

Rebuild the checkpoints with the preceding recipe, keeping
rustc's `item.rs` as the training input and the count prior. Extract
only the two raw files below from the
[pinned crate](https://static.crates.io/crates/syn/syn-2.0.106.crate)
(SHA-256 `ede7c438028d4436d71104916910f5bb611972c5cfd7f89b8300a8186e6fada6`).
Score blocks from the new files, with a fresh session per block:

```bash
set -e
tar -xzOf syn-2.0.106.crate syn-2.0.106/src/item.rs > syn-item
tar -xzOf syn-2.0.106.crate syn-2.0.106/src/ty.rs > syn-ty
test "$(git hash-object syn-item)" = 1716f5137afb8d230c8243a947ce7fa7ef9a8cfc
test "$(git hash-object syn-ty)" = c093f5877b3c9f571cae3054c25f0576eb13239c
for spec in item:1 item:3 ty:0 ty:1; do
  file=${spec%:*}; index=${spec#*:}; block="syn-$file-$index"
  dd if="syn-$file" of="$block" bs=16384 skip="$index" count=1
  test "$(wc -c < "$block")" -eq 16384
  "$B" --recent-order2 "$block" item.rs
  for seed in 73 101 199; do
    for epoch in 3 12; do
      "$R" "dense-$seed/$epoch.synthera" "$block"
      "$R" "32-$seed/$epoch.synthera" "$block"
      "$R" "32-$seed/$epoch.synthera" "$block" --route-every 1
      "$R" "1-$seed/$epoch.synthera" "$block"
    done
  done
done
```

### Is the dense outlier caused by recurrent state?

For the twelve-epoch two-group checkpoint at seed 101, resetting the
session on syn Item 1 **once after 32 bytes** lowered loss from 7.184
to 4.026 BPB; resetting every 32 bytes only brought it to 4.524.
Both tests keep the weights and the previous observed byte unchanged.
The failure was not limited to a short patch: with no resets, each
consecutive 1 KiB segment scored between 5.566 and 7.701 BPB.

| Checkpoint, syn Item 1 | No reset | Once after 1 | Once after 32 | Once after 256 | Every 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense, seed 101, epoch 12 | 7.184 | 7.184 | 4.026 | 4.077 | 4.524 |

The difference between resetting after 1 and after 32 bytes shows
sensitivity to the early state trajectory, not a generally bad weight
fit or a bad stretch of test bytes alone. This does not pinpoint which
state variable matters. The intervention can also induce failure: for
the same checkpoint on syn Type 0, one reset after 256 bytes raised
loss from 3.809 to 10.101 BPB. A single reset after 32 bytes was
nearly neutral on that block, but helped all three twelve-epoch dense
checkpoints on Item 1. The largest single-reset change across the
twelve sparse seed/excerpt pairs at twelve epochs was less than 0.007 BPB.

At twelve epochs, periodic 32-byte resets helped
the dense model on Item 1 for all three seeds but hurt on all nine other
seed/excerpt pairs (0.228–0.556 BPB). They also hurt the every-byte
sparse model on all twelve pairs (0.288–0.956 BPB). This is a
diagnostic, not a reason to reset sessions by default.

Use the same checkpoints and four syn blocks as above. Build the
diagnostic with `cargo build --locked --release --example context_reset`.
Set `C` to its absolute path, and run from the scratch data directory:

```bash
for arm in dense 1; do
  for seed in 73 101 199; do
    for epoch in 3 12; do
      model="$arm-$seed/$epoch.synthera"
      "$C" "$model" syn-item-1 syn-item-3 syn-ty-0 syn-ty-1
      "$C" --once "$model" syn-item-1 syn-item-3 syn-ty-0 syn-ty-1
    done
  done
done
# Recover the unreset loss for each 1 KiB segment by subtracting
# successive cumulative losses (prefix bytes × prefix BPB).
for i in $(seq 1 16); do
  head -c "$((i * 1024))" syn-item-1 > syn-item-1-prefix
  "$C" dense-101/12.synthera syn-item-1-prefix | grep '^reset_every=0 '
done
```

### A lower late training rate did not resolve dense instability

Keep the three-epoch dense checkpoints above and change only the
learning rate for the remaining nine epochs, from 0.04 to 0.01.
Evaluate both the four syn blocks and the four held-out rustc blocks
from the routing study, with frozen weights.

| Late training rate | syn unreset mean BPB | rustc unreset mean BPB | Largest absolute single-reset shift |
| --- | ---: | ---: | ---: |
| 0.04 | 3.844 | 3.560 | 8.065 |
| 0.01 | 3.905 | 3.975 | 2.162 |

Each mean covers three seeds and four excerpts. The smaller rate
reduced the worst observed reset sensitivity but did not reduce
its frequency: 14 of 72 single-reset scores moved by more than
0.1 BPB at **each** rate (24 seed/excerpt pairs, three offsets).
It improved unreset loss in only 2 of 24 comparisons. In particular,
seed 101 on rustc Expr 1 worsened from 3.468 to 5.439 BPB;
one reset after 32 bytes brought the lower-rate result back to 3.749.
Conversely, on rustc Type 0 the same reset sent the higher-rate
checkpoint from 3.859 to 11.924 BPB. A lower rate can move the
failure rather than eliminate it. This small sweep does not establish
whether other schedules or training objectives would help.

Use the exact scratch inputs and block splits above. In these commands,
`expr-1 expr-3 ty-0 ty-1` are the original rustc blocks; use their
prefixed counterparts for syn. As above, `S` and `C` are the absolute
release paths to the CLI and reset diagnostic.

```bash
for seed in 73 101 199; do
  dir="dense-$seed"
  "$S" train --model "$dir/3.synthera" --data item.rs \
    --out "$dir/12-lr001.synthera" --epochs 9 --lr 0.01
  for model in "$dir/12.synthera" "$dir/12-lr001.synthera"; do
    "$C" --once "$model" expr-1 expr-3 ty-0 ty-1 \
      syn-item-1 syn-item-3 syn-ty-0 syn-ty-1
  done
done
```

### A single signal does not explain the dense reset failures

Repeat the twelve-epoch 0.04 runs with a single intervention after 32
or 256 bytes, clearing selected session variables instead of starting
a new session. At the intervention, leave the previous byte, routing
clock, and surprise value untouched; weights stay frozen. Both offsets
fall on routing boundaries for the dense model; the sparse model
routes on every byte.

| Seed 101 excerpt and offset | No reset | Voltage + both traces | Same plus relay bus | Full reset |
| --- | ---: | ---: | ---: | ---: |
| syn Item 1, 32 | 7.184 | 4.026 | 4.026 | 4.026 |
| syn Item 1, 256 | 7.184 | 6.127 | 4.077 | 4.077 |
| rustc Type 0, 32 | 3.859 | 3.859 | 11.924 | 11.924 |

On rustc Type 0, clearing just the relay bus changed loss by less than
0.001 BPB for seed 101. But clearing it **together** with voltage and
both traces reproduced the full-reset failure on all three dense seeds.
For syn Item 1, clearing just the two slow traces at byte 256 made
seed 101 worse (7.184 to 8.977); clearing voltage with them reversed
the direction of the effect. Across eight excerpts, three seeds, and
two offsets, the tested partial and full resets each moved sparse loss
by less than 0.007 BPB. The sparse comparison differs in both routing
and total parameters. These are interactions at particular states and
offsets, not evidence for deleting a signal or adopting periodic resets.

To reproduce, add this temporary method to `impl Session` in a scratch
checkout. The relay consumes the current `bus` after a swap; the old
buffer is overwritten before it can be read again.

```rust
pub fn probe_reset(&mut self, mask: u32) {
    if mask & 1 != 0 { self.v.fill(0.0); self.energy_width = 0; }
    if mask & 2 != 0 { self.c.fill(0.0); }
    if mask & 4 != 0 { self.p.fill(0.0); }
    if mask & 8 != 0 { self.bus.fill(0.0); }
}
```

In `examples/context_reset.rs`, replace the assignment
`*session = model.session()` in the scoring loop with
`session.probe_reset(MASK)`. Build and run `context_reset --once` with
the same checkpoints and eight excerpts above. Use masks 7 and 15 for
the two partial resets in the table, 8 for the bus alone, and 6 for
the slow traces. Keep the unmodified example as the full-reset control.
Discard the scratch changes afterwards.

### Preventing the relay from learning did not stabilize the dense model

A partial reset can involve the relay without the relay being necessary
for the failure. To separate those questions, retrain from scratch with
the relay weights fixed at zero, rather than dropping the relay only
at evaluation. Use the same seeds, compiler fit stream, twelve-epoch
0.04 schedule and eight held-out blocks as above.

| Model | rustc BPB, baseline → no relay | syn BPB, baseline → no relay |
| --- | ---: | ---: |
| Dense, two groups | 3.560 → 3.775 | 3.844 → 4.352 |
| Sparse, eight groups, every-byte routing | 3.413 → 3.500 | 3.425 → 3.516 |

Each mean covers three seeds and four excerpts without resetting.
Removing the relay worsened all 24 sparse comparisons, by
0.006–0.215 BPB. In the dense model, the number of single-reset scores
moving by more than 0.1 BPB rose from 14 to 16 out of 72.
On rustc Type 0 (seed 101), the 32-byte reset raised loss from 3.905
to 11.798 BPB even with no learned relay. The large response therefore
can occur without that pathway. This does not show that the relay is
irrelevant: it helped held-out prediction in this sparse setup.

For a scratch build, replace the relay initialization inside
`Model::new` with the following. Consuming the same draw keeps the
other initial weights aligned with the baseline.

```rust
let _ = rng.float();
g.relay[j] = 0.0;
```

In `src/train.rs`, remove only
`grad.relay[j] += drive_grad * step.old_bus[j];`. This rules out
offline relay learning, and the checkpoint's relay weights remain at
zero. It also removes that gradient from global clipping, so this
tests training without a learned relay, not just its forward effect.
Keep the rest unchanged, run the dense and every-byte arms above,
and run `context_reset --once` using both sets of checkpoints.
Do not use online adaptation, which has a separate update rule.
No defaults or file formats were changed.

### Bounding voltage self-feedback reduced some dense failures

Repeat the matched dense and sparse retraining, but keep the relay
and limit each learned electrical self-feedback weight to
`[-0.6, 0.6]` after each offline SGD update. Start both arms from the
same checkpoint. This limits one feedback pathway, not the combined
recurrent dynamics.

| Epoch 12 comparison | Unbounded | Bounded |
| --- | ---: | ---: |
| Dense, syn mean BPB | 3.844 | 3.503 |
| Dense, rustc mean BPB | 3.560 | 3.527 |
| Dense single-reset shifts over 0.1 BPB (absolute) | 14 / 72 | 4 / 72 |
| Sparse, syn mean BPB | 3.425 | 3.439 |
| Sparse, rustc mean BPB | 3.413 | 3.417 |

The dense mean gain is concentrated in a few cases: only 11 of 24
unreset comparisons improved, and the median change was small.
The seed-101 syn Item 1 outlier fell from 7.184 to 4.017 BPB without
an evaluation reset. On rustc Type 0, a single reset after 32 bytes
still sent the bounded model from 3.852 to 11.651. No sparse reset
moved loss by 0.1 BPB at either setting. This cap is a candidate
stability control for the dense model, not a general default.

To reproduce, add this loop in a scratch copy of `src/train.rs` at
the end of the `if let Some(gradient) = gradient` block, immediately
after applying the weights' SGD updates in the backward pass:

```rust
for w in &mut model.groups[g].electrical {
    *w = w.clamp(-0.6, 0.6);
}
```

Rebuild the training CLI and repeat the same 3+9 epochs and
`context_reset --once` evaluations as in the relay experiment,
without disabling the relay. Use the unmodified CLI for evaluation.
At epoch 12 the dense baseline's largest electrical weight magnitude
was 1.328–1.393 across seeds, versus 0.6 in the bounded checkpoints.
These are frozen evaluations and do not exercise online updates.

### The dense feedback cap made little difference on literary text

Apply the same preselected 0.6 cap to a new fit domain, without
tuning it on the evaluation text. Fit the first 128 KiB of the
pinned Shakespeare input and score disjoint Shakespeare blocks
42 and 60 and cross-author Austen blocks 12 and 28. Keep the
width, routing, seeds, 3+9 epochs, rate, and reset offsets from
the compiler experiment.

| Epoch 12 score | Unbounded BPB | Bounded BPB |
| --- | ---: | ---: |
| Dense, Shakespeare | 4.0921 | 4.0865 |
| Dense, Austen | 4.1712 | 4.1694 |
| Sparse, Shakespeare | 4.1129 | 4.1118 |
| Sparse, Austen | 4.2445 | 4.2500 |

Each cell averages six frozen excerpt scores (two excerpts and three
seeds). In the dense runs at epoch 12, none of the 36 single-reset
comparisons in either arm shifted by 0.1 BPB. The largest absolute
shift was 0.00262 BPB without the cap and 0.00136 with it. The largest
unbounded dense electrical weights were 1.236–1.338, so the cap
was active despite its small effect on held-out loss (less than
0.010 BPB on every dense seed/excerpt pair). Across the sparse pairs, the largest absolute reset shift in either
arm was 0.00379 BPB. The large compiler
reset failures did not recur here even without the cap. This does
not establish stability on other literary checkpoints or make the
cap a default.

Use the [pinned literary inputs and zero-based splits above](#does-more-stored-capacity-help-at-fixed-active-width).
Set `S` and `T` to the unmodified and scratch capped release CLIs,
respectively, and `C` to the unmodified release `context_reset`
example. Run with a fresh output directory:

```bash
set -e
head -c 131072 shakespeare > fit
for seed in 73 101 199; do
  for groups in 2 8; do
    interval=32; if [ "$groups" = 8 ]; then interval=1; fi
    dir="literary-$groups-$seed"; mkdir "$dir"
    "$S" init --groups "$groups" --active 2 --width 8 --chunk 32 \
      --route-every "$interval" --seed "$seed" --out "$dir/init.synthera"
    for arm in base cap; do
      trainer="$S"; if [ "$arm" = cap ]; then trainer="$T"; fi
      model="$dir/init.synthera"
      for epoch in 3 12; do
        n=3; if [ "$epoch" = 12 ]; then n=9; fi
        next="$dir/$arm-$epoch.synthera"
        "$trainer" train --model "$model" --data fit --out "$next" \
          --epochs "$n" --lr 0.04
        "$C" --once "$next" shakespeare-42 shakespeare-60 austen-12 austen-28
        model="$next"
      done
    done
  done
done
```

### Two versus eight active groups at equal stored capacity

The earlier compiler comparison held active width fixed but did
not match total parameters. Here both checkpoints contain eight
groups of width eight (35,656 parameters, 142,680 bytes), and
are identical at initialization apart from active count and the
checksum. Keep the route interval at one byte and the truncation
window at 32 bytes. Compare activating two groups versus all eight.
This matches stored weights, not active compute: it also changes
the model's active-count-dependent output scaling and relay average.

Fit the same pinned `rustc` Item parser and score the same four
`rustc` and four `syn` held-out excerpts described above. No adaptive updates or
inference resets were used for the scores in the table.

| Epochs | Held-out source | Two active BPB | Eight active BPB |
| ---: | --- | ---: | ---: |
| 3 | rustc | 3.978 | 4.091 |
| 3 | syn | 3.913 | 4.018 |
| 12 | rustc | 3.413 | 3.807 |
| 12 | syn | 3.425 | 3.762 |

Each cell averages four 16 KiB excerpts across seeds 73, 101
and 199. The two-active model had lower loss on all 24 pairs at both epochs.
At epoch 12 the gains were 0.296–0.445 BPB (median 0.369).
The all-active arm was not separately tuned, and the earlier adaptive
order-2 baseline still had lower loss than either model on these
excerpts. This is not a comparison at equal training time.

For throughput, the unmodified lazy CLI scored one 128 KiB stream
formed by concatenating the eight held-out excerpts. These continuous
timing scores are not used in the table. With Rust 1.85.0 release
builds, one pinned AMD EPYC 9V74 Linux CPU and a warmed filesystem
cache, take the median throughput ratio across five alternating
process pairs per seed using user plus system CPU time:

| Sparse cache slots | All-active cache slots | Two-active / all-active throughput, across seed medians |
| ---: | ---: | ---: |
| 2 | 8 | 0.77–0.81× |
| 8 | 8 | 2.08–2.11× |

The ranking flipped when the sparse cache had just two slots.
Cache slots bound the resident weight groups; they do not measure
peak process memory. This is a CPU spot check on one machine, not
a general speed or quality claim.

Build `synthera` and `context_reset` in release mode. Set `S` and
`C` to their absolute paths and use the exact pinned compiler and
syn splits above. For each arm:

```bash
set -e
for seed in 73 101 199; do
  for active in 2 8; do
    dir="matched-$active-$seed"; mkdir "$dir"
    model="$dir/init.synthera"
    "$S" init --groups 8 --active "$active" --width 8 --chunk 32 \
      --route-every 1 --seed "$seed" --out "$model"
    for total in 3 12; do
      n=3; if [ "$total" = 12 ]; then n=9; fi
      next="$dir/$total.synthera"
      "$S" train --model "$model" --data item.rs --epochs "$n" --lr 0.04 --out "$next"
      "$C" --once "$next" expr-1 expr-3 ty-0 ty-1 syn-item-1 syn-item-3 syn-ty-0 syn-ty-1
      model="$next"
    done
  done
done
cat expr-1 expr-3 ty-0 ty-1 syn-item-1 syn-item-3 syn-ty-0 syn-ty-1 > timing-stream
# Pin to one available CPU. Warm each arm, then alternate order in five pairs.
# Repeat for seeds 101 and 199 and for a cache of eight in both arms.
time taskset -c 0 "$S" eval --model matched-2-73/12.synthera --data timing-stream --cache-groups 2
time taskset -c 0 "$S" eval --model matched-8-73/12.synthera --data timing-stream --cache-groups 8
```

#### Equal-capacity replication on literary text

Repeat the two-active versus eight-active comparison on a new fit
domain. Keep the same eight width-eight groups, identical seeded
weights, 32-byte training windows, every-byte routing, and 3+9 epoch
schedule at rate 0.04. Replace the compiler fit stream with the first
128 KiB of the pinned Shakespeare input. Score fresh sessions on
Shakespeare blocks 42 and 60 and Austen blocks 12 and 28.

| Epochs | Held-out author | Two active BPB | Eight active BPB |
| ---: | --- | ---: | ---: |
| 3 | Shakespeare | 4.620 | 4.968 |
| 3 | Austen | 4.479 | 4.793 |
| 12 | Shakespeare | 4.113 | 4.490 |
| 12 | Austen | 4.245 | 4.472 |

Each cell averages both excerpts over seeds 73, 101 and 199.
The two-active model won all 12 pairs at both stages. At epoch
12, the gains were 0.191–0.414 BPB (median 0.292). A single
reset after 1, 32, or 256 bytes moved no score by more than
0.0021 BPB in either arm at either stage. The adaptive order-2
count reference, which learns from previous evaluation bytes
after scoring them, still scored better on every excerpt
(3.250–3.302 BPB).

The fit budget and stored parameter count are matched, not active
compute or the output scaling. Neither arm was tuned separately.
This measures one literary fit stream and these four test excerpts,
not the best achievable quality of either routing mode.

Use the [pinned literary files and zero-based splits above](#does-more-stored-capacity-help-at-fixed-active-width).
Repeat the preceding initialization and training loop using
`head -c 131072 shakespeare > fit` and `--data fit` instead of
`item.rs`. In the `context_reset --once` calls, replace the Rust
excerpts with `shakespeare-42 shakespeare-60 austen-12 austen-28`
and compare `reset_after=0` for the table. For each new excerpt,
the count reference uses `byte_bigram --recent-order2 "$excerpt" fit`.

#### Freezing the router weights

For the compiler-trained, eight-group, two-active model above,
freeze the initial per-byte router weights while training every
other parameter normally. Route selection still depends on voltage
and the initial byte scores. The router weights also scale each
selected group's contribution at the readout, so this test changes
both the learned score and gain, not just the hard selection.

| Epochs | Held-out source | Updated router BPB | Frozen router BPB |
| ---: | --- | ---: | ---: |
| 3 | rustc | 3.978 | 4.079 |
| 3 | syn | 3.913 | 4.015 |
| 12 | rustc | 3.413 | 3.711 |
| 12 | syn | 3.425 | 3.699 |

Cells average four 16 KiB excerpts across three seeds. Freezing increased
loss in all 24 pairs at both stages. At epoch 12 the difference
was 0.212–0.338 BPB (median 0.289).

On the combined 128 KiB stream at epoch 12, the two busiest groups
handled 44.8–47.9% with router updates and 51.5–57.6% with fixed logits of all group assignments. The exposure counts
come from one continuous session and are not used to compute the
loss table. These results do not isolate the readout gain signal
from usage balancing, and the route is not static when logits are
frozen.

To reproduce, in a scratch `src/train.rs` remove only the update
of `model.router` after calculating `eta`:

```rust
for (v, d) in model.router.iter_mut().zip(gr) { *v -= eta * d; }
```

Leave router gradient calculation and its contribution to the
global clipping norm intact. Initialize both arms from the same
seed file and use the compiler fit and scoring recipe above, with
seeds 73, 101 and 199, 3+9 epochs at 0.04 and no inference reset.
Use the unmodified release `route_usage` example to score each
excerpt independently and to count assignments on `timing-stream`.
The frozen arm's router bytes match its initialization exactly.
Do not run online updates in this experiment.

#### Which router update helps?

The frozen-router comparison removes two update signals at once.
The usual router step contains a prediction-loss gradient through
each selected group's readout gain, and a small usage penalty for
selected groups on the first byte of the training window. Separate
them in a three-arm fit: both terms, gain gradient only, and usage
penalty only. All arms still compute both terms for the global
clipping norm so the clipping rule itself is unchanged. The norm
may still diverge when the arms follow different state trajectories.

| Epochs | Held-out source | Both BPB | Gain only BPB | Usage only BPB |
| ---: | --- | ---: | ---: | ---: |
| 3 | rustc | 3.978 | 3.983 | 4.160 |
| 3 | syn | 3.913 | 3.921 | 4.119 |
| 12 | rustc | 3.413 | 3.420 | 3.835 |
| 12 | syn | 3.425 | 3.443 | 3.829 |

Each cell averages three seeds and four excerpts. At epoch 12, gain-only
was 0.013 BPB worse on average than the usual update, compared
with 0.286 BPB worse when freezing both terms in the previous test.
That recovers about 96% of the average improvement over freezing.
Gain-only beat the usual update on 10 of 24 pairs, but one syn
Type 0 comparison lost 0.119 BPB. Usage-only worsened all 24
comparisons by 0.329–0.526 BPB.

On the combined timing stream at epoch 12, the two busiest groups
accounted for 44.8–47.9% with both terms, 43.8–49.4% with
gain-only, and 32.2–43.9% with usage-only of assignments. This is an exposure statistic,
not a quality metric: the most even arm had the worst loss. The gain gradient changes the same logits
used for group selection; the ablation does not show that training
the gains alone, without changes to selection, would be sufficient.

Repeat the preceding compiler setup and evaluate the same
unmodified `route_usage` release example. Use the exact same
initial files for all three training arms. In one scratch build
for gain-only, add `let router_update = gr.clone();` immediately
before the first-window balancing block and change `zip(gr)` in
the router SGD update to `zip(router_update)`. In a separate
scratch build for usage-only, replace just the router SGD loop:

```rust
if let Some(first) = window.first() {
    for cell in &first.cells {
        model.router[first.input as usize * cfg.groups + cell.index] -= eta * 0.01;
    }
}
```

Both scratch builds leave the gradient accumulation and the
norm calculation unchanged. Do not enable online updates or
use the scratch checkpoints as release artifacts.

#### Is the two-active setting the best sparse point?

Test two, three and four active groups at a fixed eight
width-eight groups (35,656 parameters, 142,680 bytes on disk).
Within each seed, the initial bias, router and group weight
bytes are identical. Use the same first 128 KiB of pinned
Shakespeare text, 3+9 epochs, seeds 73/101/199, rate 0.04,
chunk 32 and per-byte routing as the literary comparison
above. Score fresh sessions on Shakespeare blocks 42/60 and
Austen blocks 12/28 with an eight-group cache and no online
learning.

| Epochs | Held-out author | Two active BPB | Three active BPB | Four active BPB |
| ---: | --- | ---: | ---: | ---: |
| 3 | Shakespeare | 4.620 | 4.676 | 4.817 |
| 3 | Austen | 4.479 | 4.514 | 4.647 |
| 12 | Shakespeare | 4.113 | 4.074 | 4.052 |
| 12 | Austen | 4.245 | 4.242 | 4.196 |

Each cell averages two excerpts per seed across three seeds.
Four active lost to two in all 12 comparisons at epoch 3
(mean cost 0.182 BPB), then won ten at epoch 12 (mean gain
0.055 BPB; differences range from a 0.153 gain to a 0.042
cost). Three active won six of 12 late comparisons and
improved mean loss by 0.021 BPB. The group budget ordering
depends on training progress, not just on stored size.
The earlier two-versus-eight result therefore does not imply
that two active beats every intermediate budget.

At epoch 12, the mean of the three per-seed median Linux CPU
rates was 367k, 312k and 267k bytes/s for two, three and four
active, respectively, on one pinned EPYC 9V74 vCPU. Four
active improved mean late loss on this sample but processed
27% fewer bytes per CPU second than two active. Thus there
is no single winner in this pilot: two active is faster, while
four active has lower mean late BPB. This is neither a
compute-matched training comparison nor a universal optimum.
Changing active count also changes projection scaling and
training dynamics, so this does not isolate a causal mechanism.

To reproduce, use the preceding literary fit/excerpt recipe.
For each group budget, initialize with
`synthera init --groups 8 --active A --width 8 --chunk 32 --route-every 1 --seed S --out init.synthera`.
Train from `init.synthera` for three epochs at `--lr 0.04`,
then resume for nine more. Use a separate directory for each
budget/seed, and score each checkpoint with one
`synthera eval --cache-groups 8` invocation per held-out
excerpt. For timing only, concatenate the four test excerpts
in block order 42, 60, 12, 28, warm each arm, then rotate and reverse arm
order across five repeats pinned to one core. Measure CPU
time of the whole eval process, including checkpoint load.

#### Does four active still win under a training CPU cap?

Keep the preceding literary setup, but compare the latest
completed whole-epoch checkpoint under each pre-set cap
(10 and 20 CPU seconds) rather than equal epoch counts.
Train with successive one-epoch CLI invocations at the same
rate, alternated by arm within seed, with each pair pinned
to the same EPYC 9V74 vCPU. Sum child user and system CPU
time of the training commands, including checkpoint I/O and
process overhead; exclude initialization and evaluation.
Select checkpoints by CPU time before scoring the held-out
excerpts, not by BPB. For seed 73 with two active, three
one-epoch invocations gave a byte-identical checkpoint to
one three-epoch invocation.

| CPU cap | Held-out author | Two active BPB | Four active BPB |
| ---: | --- | ---: | ---: |
| 10 s | Shakespeare | 4.408 | 4.953 |
| 10 s | Austen | 4.330 | 4.768 |
| 20 s | Shakespeare | 4.139 | 4.411 |
| 20 s | Austen | 4.246 | 4.343 |

Means pool two excerpts per author and three seeds.
In seed order 73/101/199, two active completed 4/5/4 epochs
at the 10 s cap and 10/10/10 at 20 s. Four active completed
3/2/2 and 5/5/5. The 20 s checkpoints used
19.268/18.234/19.318 s and 16.951/18.582/17.388 s,
respectively; a shared ceiling does not imply identical time.
Two active won all 12 at the 10 s cap (mean 0.491 BPB advantage)
and 11 of 12 at 20 s (mean 0.185). As a sensitivity check,
granting four active its first checkpoint over the 20 s cap
(20.421–22.068 s) reduced that mean gap to 0.094 BPB; two
active still won 10 of 12.

The earlier equal-epoch result and this comparison answer
different questions: four active can improve loss after the same
number of passes, but under these CPU caps two active saw more
training bytes and achieved lower loss. This does not locate a
crossover at larger budgets or establish the best budget for
other corpora or CPUs. No default changes.

#### What do learned gains contribute at inference?

Replay the output projection after each ordinary prediction, using
the **same selected groups in the same order, voltages, and bias**.
Compare the learned factors `2 * sigmoid(router[input, group])`
with two counterfactuals: every gain set to 1, and every selected
gain set to the arithmetic mean of the learned gains for that byte.
Only the ordinary prediction updates surprise, so these three
scores use one recurrent trajectory, not three independently
evolved models. No online learning is enabled.

| Epochs | Held-out source | Learned BPB | Unit BPB | Equal-mean BPB |
| ---: | --- | ---: | ---: | ---: |
| 3 | rustc | 3.978 | 4.133 | 3.986 |
| 3 | syn | 3.913 | 4.079 | 3.920 |
| 12 | rustc | 3.413 | 3.643 | 3.437 |
| 12 | syn | 3.425 | 3.633 | 3.446 |

Each cell averages three seeds and four excerpts. Both replacements
increased loss in all 24 pairs at each epoch. After epoch 12,
unit gain cost 0.219 BPB on average (range 0.104–0.324); giving
both selected groups the same learned mean cost 0.023 BPB
(range 0.011–0.032). The shared gain retained about 90% of the
average advantage over unit gain. The learned factors therefore
help directly at readout on this trajectory, mostly through
their common scale relative to the unscaled bias, with a
smaller benefit from unequal weighting. This does not quantify
how much of the separate training-time ablation came from
routing, or establish that equal gains would work if used
during training or fed back during inference.

To reproduce, use the ordinary checkpoints from the preceding
compiler recipe (seeds 73, 101, 199; 3+9 epochs; 0.04;
8 groups, width 8, 2 active, route interval 1, chunk 32).
Start a fresh session for each 16 KiB excerpt. In a scratch
helper in `src/model.rs`, call `predict` once and rebuild logits
from `self.bias` using `add_fixed_logits::<8>` for every
`session.selected` group and its updated `session.v` slice,
with each test gain times the usual `1/sqrt(active * width)`
scale. Use the same max-subtracted softmax as `evolve`.
The replay with original gains must match `predict` bit for bit.
Record each distribution against the next observed byte, then
call `observe` once with only the original distribution.

#### Is one calibrated gain enough?

Repeat the fixed-trajectory replay with a fourth arm: one positive
constant gain per checkpoint, shared across groups and bytes.
Choose it on a disjoint calibration excerpt (the first 16 KiB of
rustc's `stmt.rs` at the same pinned Rust 1.85.0 commit;
excerpt SHA-256
`23dcc0c9ff94b496334ab4d267127b2182788cf0bb16fb9fe9e80a250b41658e`).
Try gains from 0.800 through 2.500 in steps of 0.025 and select
the minimum calibration BPB. The ordinary model alone determines
routing, voltages, and surprise for each calibration and test
trajectory. Calibration changes no checkpoint weights. Score
the winning constant on the eight existing, separate held-out
16 KiB excerpts, restarting the session for each. Leave the
unscaled bias, accumulation order, and projection scale unchanged.

| Epochs | Held-out source | Learned BPB | Unit BPB | Equal-mean BPB | Constant BPB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3 | rustc | 3.978 | 4.133 | 3.986 | 3.968 |
| 3 | syn | 3.913 | 4.079 | 3.920 | 3.916 |
| 12 | rustc | 3.413 | 3.643 | 3.437 | 3.463 |
| 12 | syn | 3.425 | 3.633 | 3.446 | 3.485 |

In seed order 73/101/199 the calibrated gains were
1.925/1.875/1.625 at epoch 3 and 1.725/1.700/1.500 at epoch 12.
The constant beat unit gain on all 24 pairs at both checkpoints.
At epoch 3 it beat the per-byte equal mean in 22 of 24 pairs
and the learned gains in 16 of 24, averaging 0.004 BPB better
than learned. At epoch 12 it kept about 75% of the mean advantage
of learned over unit gain but lost to both the per-byte mean
and learned gains in all 24 pairs. The mean gap to the per-byte
mean was 0.033 BPB, and to learned gains 0.055 BPB.
This supports a contextual contribution beyond a fixed scalar
for these later checkpoints. It does not rule out fit-domain
mismatch from the single calibration file, test a different
training rule, or show that replacing gains in the live feedback
loop would preserve those scores.

#### Does the gain result transfer to prose?

Repeat the fixed-trajectory comparison with the ordinary
two-active literary checkpoints above (seeds 73, 101, 199,
8 groups of width 8, 3+9 epochs). Fit on the first 128 KiB of
Shakespeare. Select the one constant per checkpoint using the
same 0.800–2.500 grid on Shakespeare block 25 (zero-based 16 KiB
blocks; SHA-256
`539854bdbafcf89e52f64a6db1d62673e02bb3fc37602fbe246a3b73ab24d6a7`).
Evaluate Shakespeare blocks 42 and 60 and Austen blocks 12 and
28, using fresh sessions and no online updates. Check that
replaying the learned gains reproduces every predicted
probability bit for bit. Only the original prediction drives
the recurrence and surprise.

| Epochs | Held-out author | Learned BPB | Unit BPB | Equal-mean BPB | Constant BPB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3 | Shakespeare | 4.620 | 4.674 | 4.625 | 4.607 |
| 3 | Austen | 4.479 | 4.533 | 4.485 | 4.471 |
| 12 | Shakespeare | 4.113 | 4.274 | 4.140 | 4.197 |
| 12 | Austen | 4.245 | 4.347 | 4.269 | 4.312 |

Each cell averages three seeds and two excerpts. In seed order
73/101/199, the calibrated gains were 1.575/1.525/1.900 at
epoch 3 and 1.350/1.450/1.450 at epoch 12. The constant beat
learned gains in 8 of 12 pairs at epoch 3 (mean advantage
0.010 BPB) and lost all 12 at epoch 12 (mean cost 0.076 BPB,
range 0.057–0.106). At epoch 12 the constant retained 42%
of the learned improvement over unit gain, versus 75% in the
compiler run; the per-byte equal mean retained 81% on prose.
Both late effects were present on Shakespeare itself as well
as on Austen, so author mismatch alone cannot explain them.

This replicates the early-to-late change in which readout
works best, but not the amount of benefit retained by the
constant. It does not show how changing the live feedback
trajectory, fitting on more calibration text, or training
without the gains would affect loss.

### Packing recorded recurrent state: measured tradeoff

Training records per-cell state for the backward pass. The candidate
packed old voltage, chemical and protein state, new chemical state,
activation, slope, gate and both decay factors into a vector of
per-neuron records. It kept the new-voltage vector separate and
contiguous for repeated reads by the output head. This reduced vector
constructions from nine to two per recorded cell in ordinary training.
Checkpoint layout and unrecorded prediction were unchanged.

The release A/B compared against `1c82cf4` with Rust 1.85.0 on one
pinned AMD EPYC 9V74 logical CPU. Each invocation started from the same
seeded checkpoint and trained one epoch at learning rate .04 on the
first 128 KiB of the Shakespeare data used above. Eight groups, width
eight, chunk 32, one-byte routing, seeds 73/101/199. The five timed pairs
per seed and active count alternated launch order after warm-up. CPU
time was child user plus system time, including model load and save.
Held-out scores agreed at CLI precision on Shakespeare blocks 42/60
and Austen blocks 12/28 concatenated in that order, and the checkpoint
bytes matched on every pair.

| Active groups | Faster candidate pairs | Median paired CPU saving | Pair range |
| ---: | ---: | ---: | ---: |
| 2 | 10/15 | 0.985% | −4.893% to +7.937% |
| 4 | 15/15 | 4.756% | +1.282% to +9.392% |

The width-eight result is clearer with four groups. The two-active
difference is small relative to variation. Separately, an instrumented
Linux run on the first 32,779 training bytes (a partial final chunk)
counted process calls to malloc/calloc/realloc: at width eight and two
active groups, 972,672 to 513,766 for offline training and 754,036 to
229,572 for online adaptation. This shows allocator traffic, not a
proportional runtime or memory improvement; those instrumented runs
are excluded from the timing table. No new corpus or checkpoint is
part of the change.

The secondary comparison used the same 32,779-byte training prefix
and seed 73 in five uninstrumented alternating pairs. The default
width 32, two active groups, chunk 32 was slower in all five pairs
(median 4.905% more CPU). At width 32, four active groups and chunk
1024, candidate CPU saving was 0.688% at the median; no peak RSS
difference was resolved by the process high-water measurement.
Width 13 offline and online smoke tests also matched checkpoint bytes.

**Decision:** Keep the existing layout. Fewer allocations and a
width-eight improvement did not prevent a regression at the default
width. A future implementation should first profile the default shape
and preserve its runtime, not promote the narrow result to a general
training speedup.

### Iterating contiguous output-gradient rows

The default-configuration profile of `c138b0e` points to the backward
output-head pass, not recurrence snapshots, as the largest measured
cost of offline training. This change uses contiguous rows for output
weights and their gradients, borrows the active group's state gradient
once, and reuses the same scaled byte error across a row. It preserves
the order of the FP32 multiplications and all additions, including the
routing-gain projection and contributions to each state-gradient lane.
No parameter layout, checkpoint format, inference or online
adaptation code changes.

The timing comparison used Rust 1.85.0 release binaries on one pinned
AMD EPYC 9V74 logical CPU. Each invocation loaded the identical seeded
model and ran one BPTT epoch, learning rate .04, on the first 32,779
bytes of the pinned Shakespeare text above. Eight groups, two active groups, chunk 32,
and seeds 73/101/199 for the main comparison. After a warm-up,
build order was rotated between pairs. The metric is child user plus
system CPU time including model load and save, not isolated kernel
time. The non-chunk-aligned input exercises the final partial window.

| Width | Route interval (bytes) | Faster candidate pairs | Median CPU saving | Pair range |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 32 | 15/15 | 46.2% | 41.5% to 48.7% |
| 32 | 1 | 13/13 | 42.2% | 38.0% to 48.6% |
| 8 | 1 | 15/15 | 35.2% | 28.6% to 39.1% |

At the actual default (width 32, route interval 32), median CPU time
was 1.416 s before and 0.773 s after. Two width-32,
one-byte-route repetitions were excluded from timing because they
overlapped a local build or its startup. A separately instrumented
baseline assigned 78% of elapsed training time to
backward output-head work at the default configuration; the
instrumented process used +6.5% CPU at the paired median
relative to the ordinary baseline. These timers locate the hotspot
approximately and do not enter the before/after times.

All completed matched runs produced identical checkpoint bytes, including
both checkpoint versions, plus a width-13 / chunk-29 smoke comparison.
Held-out BPB and next-byte accuracy matched at CLI precision on
Shakespeare's separate 16 KiB block 42 (zero-indexed). This is a
runtime change for offline BPTT, not a learning-quality, memory,
inference, or cross-platform speed claim.

### Does the output-gradient speedup improve held-out loss at equal CPU budgets?

Compare the pre-change build `c138b0e` with `bd5f854` after the
contiguous-row rewrite. Both use the exact default configuration
(eight groups, two active, width 32, 32-byte routing/truncation)
and Rust 1.85.0 release on one pinned AMD EPYC 9V74 logical CPU.
For each of seeds 73, 101 and 199, do two timing pairs in opposite
launch orders after warming up both builds. Fit the first 32,779
Shakespeare bytes at learning rate .04. Each measured command loads
the preceding checkpoint, fits one epoch and writes a new file;
sum child user plus system CPU, including load/save but excluding
init, warm-up and evaluation. For each 4 s or 8 s cap use the last
whole epoch that fits, selected on CPU time only. Score separate
unseen 16 KiB blocks 42 and 60 of Shakespeare and 12 and 28 of
Austen (zero-indexed; pinned corpora above).

| CPU cap | Original epochs | Contiguous-row epochs | Shakespeare BPB gain | Austen BPB gain | Overall BPB gain | Lower-loss comparisons |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 s | 2 | 4–5 | 0.343 | 0.359 | 0.351 | 24/24 |
| 8 s | 4–5 | 9–10 | 0.146 | 0.119 | 0.133 | 24/24 |

Gains are original minus optimized BPB, averaged over seeds,
timing repeats and blocks; the comparisons reuse the same three
seeds and four blocks, not independent samples. At every jointly
observed epoch the checkpoint hashes matched, so the quality
difference comes from fitting more of the same epochs, not
changing the learning rule. Giving the original build its first
whole checkpoint *above* the cap still left the optimized build
ahead in all 24 comparisons at each cap; mean gains were
0.144 BPB at 4 s and 0.087 BPB at 8 s. This guards against a
result
driven only by how the whole-epoch cutoff rounds.

This is a short, CPU-limited literary benchmark. It does not
measure general training quality, asymptotic loss, wall time
under concurrent load or Windows performance.

### Default-width two versus four active groups at equal CPU budgets

The earlier narrow-model result does not establish that four active
groups are worth their cost at the default width and route interval.
Compare two and four active groups from the same initialized
parameters (verified equal serialized weights and biases), with
eight stored groups, width 32 and 32-byte routing/truncation.
Active count also changes the existing readout scaling and routing;
this is not a readout-scale-matched ablation.

Use main `b2c0235`, Rust 1.85.0 release and one pinned AMD EPYC
9V74 logical CPU. Fit the first 32,779 bytes of the pinned Shakespeare
source above at learning rate .04. Use seeds 73, 101 and 199 with
two timing pairs in opposite launch orders, after a warm-up. Each
measured command loads the last checkpoint, fits one epoch and
saves a new checkpoint. At each CPU cap, score the latest whole
epoch that fits, using accumulated process user plus system CPU
time including load/save but not init, warm-up or evaluation.
Evaluate separate zero-indexed 16 KiB Shakespeare blocks 33/55
and Austen blocks 14/34, with session reset per block.

| Comparison | Two-active epochs | Four-active epochs | BPB difference (four minus two) | Two-active wins |
| ---: | ---: | ---: | ---: | ---: |
| 6 s | 7 | 3–4 | +0.1733 | 24/24 |
| 12 s | 15 | 7–8 | +0.0726 | 24/24 |
| 4 epochs | 4 | 4 | -0.0002 | 0/24 |
| 8 epochs | 8 | 8 | -0.0003 | 0/24 |

Positive differences favor two groups. The 24 paired comparisons
per row reuse three seeds across four blocks and two timing repeats;
they are not independent samples. With four groups given their first
whole epoch beyond each cap, two still won 24/24
and 24/24 comparisons, with mean BPB gaps of
0.0954 and 0.0542. Each arm's same-seed checkpoint
hashes matched between its timed repeats at every jointly observed epoch.

Keep two active groups as the default for this short CPU-limited
prose benchmark. The equal-epoch comparison is distinct from the
fixed-budget result. Neither tests long-training behavior, other
corpora, Windows timing or a different routing rule.

### Narrower groups at matched active and stored unit counts

Compare 8 groups of width 32 (2 active) with 16 groups of width 16
(4 active). Both have 256 stored and 64 active recurrent units,
25% group activation and the same projection scale. Routing and
truncation remain at 32 bytes. This changes the group boundaries,
shared relay width and candidate pool together, so it cannot isolate
why a layout wins. The 16-group model has 2,056 more router weights;
its checkpoint is 551,028 bytes versus 542,804. Matching seed does
not match each initial weight across layouts.

Use main `cf59512`, Rust 1.85.0 release and one pinned AMD EPYC
9V74 logical CPU. Keep the pinned first 32,779 Shakespeare bytes,
.04 learning rate, seeds 73/101/199, separate held-out blocks
(Shakespeare 33/55 and Austen 14/34) and checkpoint-per-epoch CPU
timing from the preceding benchmark. Compare two post-warm-up
timing repeats with reversed arm order for each seed. Choose the
latest whole checkpoint within each budget using CPU time alone.
Independently score checkpoints at four and eight epochs.

| Comparison | 8×32 epochs | 16×16 epochs | BPB (16×16 minus 8×32) | Wins (8×32 / 16×16) |
| ---: | ---: | ---: | ---: | ---: |
| 6 s | 7–8 | 7 | +0.0153 | 24 / 0 |
| 12 s | 15–16 | 15 | +0.0022 | 24 / 0 |
| 4 epochs | 4 | 4 | +0.0000 | 10 / 8 |
| 8 epochs | 8 | 8 | +0.0000 | 16 / 4 |

Positive differences favor 8×32. The 24 comparisons per row reuse
three seeds, four blocks and two timing repeats. They are not
independent samples. Median CPU time for eight completed epochs
was 5.987 s at 8×32 and 6.151 s at 16×16
(median paired CPU saving for 16×16: -2.67%). Both layouts gave
matching checkpoint hashes across timing repeats at matched
same-seed epochs within that layout. The narrower layout did not
improve held-out loss at either CPU cap on average.
Giving 16×16 its first full epoch beyond the cap changes the mean
gaps to -0.0076 and -0.0021 BPB, respectively. At matched epochs,
all score differences were within 0.00004 BPB. On this fit, the
CPU-cap result is sensitive to the whole-epoch cutoff.

This is a short CPU-limited prose test. It does not establish an
architecture-wide advantage, measure peak RSS, or test Windows CPU
time. No default changes follow from this benchmark alone.

#### How much loss reduction comes from the recurrent readout?

The preceding equal-epoch grouping result does not by itself show
whether either model learned to use sequence context. On the same
trained 8×32, two-active checkpoints, compare frozen streaming
predictions with the softmax of the checkpoint's global byte bias
alone. This removes the entire state-dependent logit contribution,
including the previous byte and routing-dependent gains, for scoring
only. It does not replace predictions fed to `Session::observe` or
alter the trained recurrence. Separately, score the full model
with a fresh session before each prediction, still passing the
previous observed byte; this also resets the routing clock and
surprise trace, so it is not an isolated synaptic-memory ablation.

| Epochs | Held-out author | Full | Bias only | Reset every byte | Fit unigram | Fit bigram |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Shakespeare | 8.000006 | 8.000000 | 7.999959 | 4.792460 | 3.865223 |
| 0 | Austen | 8.000008 | 8.000000 | 7.999961 | 4.793236 | 4.157633 |
| 8 | Shakespeare | 4.980465 | 4.980787 | 4.980557 | 4.792460 | 3.865223 |
| 8 | Austen | 4.815591 | 4.815944 | 4.815725 | 4.793236 | 4.157633 |
| 15 | Shakespeare | 4.895884 | 4.896419 | 4.895994 | 4.792460 | 3.865223 |
| 15 | Austen | 4.762096 | 4.762673 | 4.762265 | 4.793236 | 4.157633 |

Entries are mean BPB across seeds 73/101/199 and both 16 KiB
excerpts per author, each scored from a fresh session. At epoch 15
the full model beats its bias by 0.000465–0.000623 BPB across
the 12 pairs. Resetting every byte costs 0.000061–0.000201 BPB
relative to full; mean costs for resets every 32 and 256 bytes
are 0.000067 and 0.000023 BPB. Three seeds share the same text
and are not independent datasets. The bias reproduces nearly all
the measured training gain in this short fit, not all the model's
predictive distribution. The frozen bigram beats the full model
by 0.596–1.083 BPB at epoch 15 in every pair. The unigram beats
all six Shakespeare pairs, but none of the six Austen pairs
at that epoch, so it is not a uniform floor across domains.

**Reproduce:** Use the checksummed Shakespeare and Austen files
and pinned splits from the two preceding benchmarks. Train the
default 8×32, two-active, 32-byte chunk and routing interval on
the first 32,779 Shakespeare bytes, at rate .04, one CLI epoch
per invocation to new checkpoints, retaining init and epochs
8 and 15. Use the same seed list above. Build with
`cargo build --release --locked --bin synthera --example context_reset`
(Rust 1.85.0 here), then run `context_reset MODEL EXCERPT...`
without `--once`; compare `reset_every=0` and `reset_every=1`.
For these v3 checkpoints, verify `SYNTHR03` and load the 256
little-endian float32 global logits using
`struct.unpack_from("<256f", checkpoint_bytes, 44)`. Subtract
the largest logit, exponentiate, normalize and average negative
log-base-2 probability over targets. Both count references are
fit-only and frozen: unigram `u[b]=(count[b]+1)/(N+256)`;
bigram `(count[a,b]+16*u[b])/(count_out[a]+16)`. Use unigram
for the first byte of an excerpt and unseen predecessors.

This result isolates the contribution of the learned readout
on one short run family, not what recurrent models can learn with
longer training, different data or alternative losses. It does
not change any runtime defaults. Test whether a larger fit or a
readout-specific training control grows the gain over the static
baselines before spending more compute on group sizing.

#### Does fitting the byte bias first free up contextual learning?

The previous audit found that a global byte bias explained nearly
all the short-fit loss improvement. Could the model learn more
context if it started with a good bias instead of learning byte
frequencies from scratch? Compare three matched arms: the standard
zero-initialized trainable bias, a fit-only add-one unigram bias that
remains trainable, and the same fit-only bias held fixed. All other
starting weights are identical within each seed. The frozen arm
suppresses only the offline bias update, retaining the bias gradient
in the shared clipping norm so no other optimizer rule changes.
This is a control for the bias update, not a test of every optimizer
or bias-specific learning rate.

| Epochs | Held-out author | Zero bias, learned | Fit bias, learned | Fit bias, fixed | Fit unigram | Fit bigram |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | Shakespeare | 4.98046 | 4.79272 | 4.79222 | 4.79246 | 3.86522 |
| 8 | Austen | 4.81559 | 4.79345 | 4.79298 | 4.79324 | 4.15763 |
| 15 | Shakespeare | 4.89588 | 4.79271 | 4.79201 | 4.79246 | 3.86522 |
| 15 | Austen | 4.76210 | 4.79450 | 4.79276 | 4.79324 | 4.15763 |

Means in bits per byte (lower is better) across three seeds and two
16 KiB blocks per author. At epoch 15, pre-fitting and fixing the
bias reduces Shakespeare loss by 0.104 BPB relative to the standard
arm, but raises Austen loss by 0.031 BPB. Relative to the
fit-initialized trainable arm, fixing the bias wins 12/12 pairs,
by 0.00122 BPB on average. The mean gains over each arm's own
bias-only score are 0.00056, 0.00047 and 0.00046 BPB respectively
(table order). The fixed arm's gain over its bias differs from
the fit-initialized trainable arm's by less than 0.00003 BPB in every
pair. These scores combine the
preceding-byte and recurrent contributions and do not isolate either.

The fit-only bigram beats all 36 epoch-15 model/seed/excerpt
comparisons by 0.596–1.083 BPB. The median epoch-15 CPU costs
are 11.43, 11.32 and 11.47 s respectively. The seeds share the
same fit corpus and excerpts; these comparisons are not independent
samples. The results do not support the claim that fitting the global
bias from scratch is the primary reason for weak contextual gains
under this short training budget. They do not establish that
longer training, a more diverse fit, or a different optimizer
cannot improve the state-dependent readout.

**Reproduce:** Use Rust 1.85.0 on the base of this comparison
(`a963c3c`), default 8×32 groups/width, two active groups, 32-byte
chunk and routing interval, and seeds 73, 101, 199. Use the pinned
corpus hashes and four test excerpts above. Fit only the first
32,779 Shakespeare bytes, at learning rate .04, one CLI epoch per
invocation, writing separate checkpoints for 15 epochs. Keep epochs
0, 8 and 15. For the two fit-initialized arms, change only the 256
little-endian float32 bias logits at v3 byte offset 44 to
`ln((count[b]+1)/(N+256))`. Recompute the trailing little-endian u64
FNV-1a over bytes preceding the checksum (offset basis
`0xcbf29ce484222325`, prime `0x100000001b3`). For the frozen arm,
build a scratch copy with only the `model.bias` update loop removed
from `src/train.rs`; use unchanged code to score all arms.
Verify the fixed bias bytes at each scored checkpoint and compare
full evaluation against a softmax of the stored bias alone and the
fit-only bigram above. The standard arm matched the earlier
checkpoints byte for byte. Timing uses cumulative child user plus
system CPU on one logical core, with a warm-up and rotating arm
order; it is not a replicated speed benchmark.

Next test whether a longer **fit prefix** improves over each
model's own bias when total bytes processed are matched (more unique
bytes versus more passes), without changing width, routing or the
held-out blocks. The older 128 KiB result also used a narrower
model and a different routing schedule, so it does not settle this.

#### More unique fit bytes versus more passes at the same budget

The short fit produced very little gain over the learned byte bias,
even when the bias began near its fitted value. Test whether more
unique text helps the context channel without increasing the number
of training bytes seen. Compare the first 32,779 Shakespeare bytes
for 8 and 16 passes against the first 131,116 Shakespeare bytes for
2 and 4 passes. Both arms see 262,232 and 524,464 bytes at the scored
checkpoints. In each seed they start from the same v3 checkpoint,
including router, recurrent weights and zero bias. No held-out
scores are used to select a checkpoint.

| Bytes seen | Held-out author | Short full | Long full | Short own-bias gain | Long own-bias gain |
| ---: | --- | ---: | ---: | ---: | ---: |
| 262,232 | Shakespeare | 4.980465 | 4.976899 | 0.000322 | 0.000330 |
| 262,232 | Austen | 4.815591 | 4.821762 | 0.000353 | 0.000365 |
| 524,464 | Shakespeare | 4.889759 | 4.884883 | 0.000576 | 0.000591 |
| 524,464 | Austen | 4.759613 | 4.767894 | 0.000620 | 0.000639 |

Loss is in bits per byte; entries average three seeds and two
16 KiB excerpts per author. At the final budget the longer arm's
full loss changes by -0.00488 BPB on Shakespeare and +0.00828 on
Austen (long minus short, so positive is worse). Its gain over
its own global bias changes by +0.000017 BPB on average
(range -0.000001 to +0.000030). Keeping only the preceding byte
and resetting the rest of the session before each prediction costs
0.000150 BPB in the short arm and 0.000169 in the long arm on
average. This reset also removes routing and surprise history, so
it is not a selective measure of recurrent memory alone.

Each frozen count reference uses only its arm's fit prefix:

| Held-out author | Short unigram | Long unigram | Short bigram | Long bigram |
| --- | ---: | ---: | ---: | ---: |
| Shakespeare | 4.79246 | 4.78067 | 3.86522 | 3.88060 |
| Austen | 4.79324 | 4.84717 | 4.15763 | 4.23748 |

The matching-prefix bigram beats every final model/excerpt/seed
pair (24/24) by 0.520–1.077 BPB. The bigram gap is smaller for the
long arm, but its count baseline is worse on both authors. The
longer prefix has different byte and transition frequencies, not
just more observations of the same distribution. At an equal number of seen bytes, this
particular text expansion did not materially improve context gain.
The test does not rule out gains from a different corpus, corpus
ordering or more optimization. The seeds share the same texts.

Median final training CPU costs were 12.21 s short and 11.99 s
long. Long and short have four versus sixteen file starts and
16,392 versus 16,400 optimizer windows (one partial window per
pass). CPU totals include different numbers of checkpoint saves and
are descriptive, not a separate matched-time performance claim.

**Reproduce:** Use base `0982cb0`, Rust 1.85.0 release, seeds
73/101/199 and the previous default 8×32, two-active,
32-byte chunk and routing interval. Use the pinned Shakespeare and
Austen sources and held-out blocks 33/55 and 14/34 respectively.
Take the literal prefixes described above, using the shorter
prefix as the start of the longer one. Train at .04, each pass a
separate CLI invocation that loads the last checkpoint and writes
a new one. Score frozen with `context_reset` (no `--once`); use
`reset_every=0` for full. Check that the trained-byte counter and
v3 checksum match and that the short arm reproduces the archived
same-seed checkpoints at epochs 8 and 15 byte for byte. Score the
same excerpt against the checkpoint's static bias softmax and the
add-one unigram and smoothed bigram independently fitted to each
prefix by the formulas above. Child user plus system CPU is
accumulated per training arm on one pinned logical core, in
alternating order after warm-up; this includes loading and saving.

Next, keep the sequence features fixed and test how much held-out
loss a separately fitted readout can recover from them. Compare
against the byte-only baselines and a previous-byte-only control
so a better readout cannot be mistaken for longer memory.

#### Can a separate readout recover information from frozen state?

The default short-fit model barely beats its learned byte bias, so
test whether the existing state contains useful information that
the native head does not read out. Freeze the full model at each
of the three short-prefix 16-pass checkpoints above (524,464
bytes seen). A test-only probe reconstructs its features: active
group voltages multiplied by the native gain and readout scale,
with zeros for inactive groups. Trace the ordinary session and a
fresh session before each prediction. Both get the previous
observed byte; only the ordinary session carries state, its routing
clock and surprise history. Feed each trajectory's original native
predictions into its observe step, never the probe's predictions.
Trace probabilities matched the corresponding native path bit for
bit on the first 256 bytes of each fit and holdout stream.

Fit two equal-size softmax heads on frozen features from the same
32,779-byte fit prefix. Both use the same fit-only per-coordinate
RMS from the two trajectories (floor .001), fixed log add-one
unigram logits and zero residual weights. Only the 58 fit-observed
output rows have learnable weights; probabilities still normalize
over all 256 bytes. Train for eight passes with batch size 128,
Adam (.015, .9/.999, epsilon 1e-8) and L2 gradient .001 × weight.
As an order sensitivity check after the ordered pilot, repeat with
a deterministic shuffle of already-traced fit rows each pass. That
doesn't change the input order or any feature on either trajectory.
Score the final fixed heads; no held-out sample fits or selects
weights or scales.

| Fit row order | Held-out author | Native full | Full-state probe | Previous-byte reset probe | Fit-only bigram |
| --- | --- | ---: | ---: | ---: | ---: |
| Ordered | Shakespeare | 4.88976 | 5.48583 | 4.30473 | 3.86522 |
| Ordered | Austen | 4.75961 | 5.63104 | 4.48304 | 4.15763 |
| Shuffled | Shakespeare | 4.88976 | 5.03919 | 4.27433 | 3.86522 |
| Shuffled | Austen | 4.75961 | 5.21471 | 4.46818 | 4.15763 |

Values are bits per byte; each author row averages three seeds
and two unseen excerpts. Shuffling improves the full-state probe,
but it still loses to the ordinary native full model in all 12
comparisons (mean cost 0.302 BPB). The shuffled reset probe beats
native full on all 12 (mean gain 0.453 BPB) and the corresponding
full-state probe on all 12 (mean gain 0.756 BPB), but loses to
the fit-only bigram on all 12 (mean cost 0.360 BPB). Native scores
themselves change only about 0.00015 BPB with the reset, so the
probe gap is not an improvement in native scoring caused by reset
alone. The ordered results give the same ranking. The ordered full
fit even fails to beat its initialization for one seed; shuffling
lowers fit loss in all arms and seeds, but does not remove the
held-out gap.

This is evidence that the immediately preceding byte contributes
decodable information under the reset condition and that the
linear probe did not generalize from the default full-state
trajectory in this setup. Reset changes routing and surprise as
well as history; this does not show that stored history is
intrinsically harmful or that the probe would improve a deployed
model. The shared text and selected optimizer limit generalization.
Next isolate routing cadence from history retention, then check
whether retained state helps a residual probe over the fit bigram.

**Reproduce:** Use the previous benchmark's three `short-16`
checkpoints named `73.synthera`, `101.synthera` and
`199.synthera`, the 32,779-byte training prefix named `fit`,
and held-out files `shakespeare-33`, `shakespeare-55`,
`austen-14` and `austen-34` in one directory. Use the pinned raw
corpora and verified v3 weights above. Run from the repository:

```bash
SYNTHERA_PROBE_DIR=/path/to/inputs cargo test --release --locked --lib \
  frozen_next_byte_probe -- --ignored --nocapture
```

The test-only harness prints `PROBE_FIT` and `PROBE_SCORE` rows.
The optional diagnostic is ignored by normal CI; the corresponding
synthetic unit test still runs. No runtime API, production model,
or portable checkpoint format changes.

#### Does routing every byte explain the reset probe's advantage?

Keep the same three frozen checkpoints, fit bytes and holdouts. Add
a streaming arm that routes every byte but never resets its session.
Only its routing cadence changes; training window, weights, observed
bytes, and native-feedback protocol stay fixed. The existing reset
arm reinitializes the session for each prediction, but still receives
the previous byte. All three probes use the same shuffled-fit solver
and the original full/reset fit-only RMS scaler. All 24 shuffled
control score rows reproduce the previous run to eight decimal
places, and native trace parity is checked in all three arms.

| Held-out author | Streaming route-32 probe | Streaming route-1 probe | Reset probe | Fit-only bigram |
| --- | ---: | ---: | ---: | ---: |
| Shakespeare | 5.03919 | 5.48061 | 4.27433 | 3.86522 |
| Austen | 5.21471 | 5.60162 | 4.46818 | 4.15763 |

Each row is held-out BPB, averaged over the same six seed/excerpt
scores. The route-1 probe loses to the route-32 probe in all 12
paired comparisons (mean cost 0.41416 BPB, range 0.27178–0.64753)
and loses to reset by 1.16986 BPB on average. Route-1 native scoring,
by contrast, improves by just 0.00038 BPB on average. Route-1 fit
loss also remains higher than route-32 for all three seeds with
this fixed solver and scaler; this is not a comparison of optimal
decoders.

The selected unordered group pair changes on 2.86% of adjacent
held-out bytes with route-32, 93.30% with route-1, and 93.65% with
reset (mean across seeds/excerpts). Matching the frequency of
frequent selection changes does not recover the reset probe's
advantage. It does not ensure the same groups were selected at
the same positions: the router uses retained voltages, and selected
groups subsequently change the recurrent trajectory. This rules
out routing frequency alone as a sufficient explanation here, not
a role for routing decisions or an advantage for all resets. The
next diagnostic should replay identical ordered group selections
in both trajectories before testing incremental prediction over
the fit-only bigram.

**Reproduce:** Run the preceding probe command with
`SYNTHERA_PROBE_CADENCE=1` to enable the three-arm comparison
using only shuffled fit rows. `PROBE_ROUTES` records distinct
unordered pairs, pair changes between adjacent predictions, and
positions selecting a different pair from route-32. The denominator
for changes is excerpt length minus one; for mismatches it is
excerpt length. Production behavior is unchanged.

#### Does the reset advantage survive identical group selections?

Record the ordered group IDs at every byte from two unmodified
donors: the streaming route-32 session and the previous-byte reset
session. On the same bytes and frozen weights, cross each recorded
route sequence with both state policies. The replay sets the group
IDs before the native evolution step and bypasses only the router.
It preserves the previous observed byte and feeds each arm's own
native probabilities back into that arm. Self-replay matched all
extracted features and target probabilities bit for bit over every
stream; the full native probability vector was also checked on the
first 256 predictions of each self-replay. Both matched control
arms reproduce the preceding 24 held-out score rows to eight
decimal places. All four probes again share the original two-arm
fit-only RMS and the same shuffled fit and solver.

| Held-out author | State retained, streaming routes | State reset, streaming routes | State retained, reset routes | State reset, reset routes | Fit-only bigram |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shakespeare | 5.03919 | 4.33666 | 5.53413 | 4.27433 | 3.86522 |
| Austen | 5.21471 | 4.47917 | 5.63212 | 4.46818 | 4.15763 |

Each row is mean held-out probe BPB over six seed/excerpt scores.
Holding the route sequence fixed, state reset improved the probe
by 0.71904 BPB on streaming routes (range 0.66983–0.80647) and
1.21187 BPB on reset routes (range 1.01769–1.39547), winning all
12 comparisons with each schedule. Changing to reset routes hurt
the retained-state probe by 0.45617 BPB on average but improved
the reset-state probe by 0.03666 BPB on average (8 of 12). The
state contrast is therefore not just a result of routing selection,
but its magnitude depends on the schedule.

The native head behaved differently: with the same routes, resetting
slightly worsened its BPB (mean +0.00023 on streaming routes,
+0.00076 on reset routes). Even the best average probe remains
0.35983 BPB behind the simple bigram. This pins down an effect of
the full session reset on this frozen linear readout, not an effect
of recurrence alone: the reset also clears surprise, bus and
traces. It does not establish that history is generally harmful,
that an optimized native model would benefit from resetting, or
that routing is irrelevant. The next test is a residual probe
above a fixed fit-only bigram to check whether features contribute
predictive information beyond the preceding byte.

**Reproduce:** Use the same probe inputs and run:

```bash
SYNTHERA_PROBE_DIR=/path/to/inputs cargo test --release --locked --lib \
  replay_ordered_groups_probe -- --ignored --nocapture
```

In `REPLAY_SCORE`, the label names state policy first and route
donor second. The benchmark is ignored by default; a synthetic
matched-route test runs in ordinary CI. No production change.

#### Do frozen features improve a fixed bigram?

Reuse the four matched-route arms above. Replace each probe's
unigram intercept with the log probability from the same frozen,
fit-only smoothed bigram used as its comparator. The learned
linear residual starts at zero and changes only fit-observed
output rows; all 256 bytes still normalize, including the
predecessor-specific probability mass of unseen targets. START
and unseen predecessors use unigram backoff. Verify zero
residual agrees with the exact bigram on fit and holdout streams
within 0.00001 BPB. Keep the checkpoints, donor routes, fit-only
feature scale, shuffled order, optimizer and eight fit passes
unchanged. No held-out row adjusts or selects a weight.

| Held-out author | Retained / stream routes | Reset / stream routes | Retained / reset routes | Reset / reset routes | Frozen bigram |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shakespeare | 4.76503 | 4.30128 | 5.46264 | 4.32837 | 3.86522 |
| Austen | 5.01642 | 4.53087 | 5.58564 | 4.56688 | 4.15763 |

Values are BPB, averaged over three seeds and two held-out
excerpts for each author. None of the 48 fitted residual
comparisons beats the zero-residual bigram. The best average arm
(reset state with streaming donor routes) still loses by
0.40465 BPB (paired range 0.35507–0.44372). Across all 12
seed/arm combinations, the final residual also worsens the
fit-prefix score relative to its 3.44260 BPB initialization. The
mean fit penalties by table arm are 0.36003, 0.26839, 0.98041
and 0.37837 BPB respectively.

This rejects the tested fixed-solver readout as an improvement
over the bigram, but does not show that the features contain no
predictive information. Because even fit loss worsens, the earlier
unigram-probe optimizer is not a fair test of the best attainable
residual. A lower-variance fit or a dev-selected shrinkage path
that includes zero is the next discriminating test. It should
use a separate development block for selection and leave all
four final holdouts untouched.

**Reproduce:** Use the preceding ordered route replay command with
`SYNTHERA_PROBE_BIGRAM=1`. It adds `RESIDUAL_FIT` and
`RESIDUAL_SCORE` rows. The default replay mode reproduces all
48 earlier score rows at the printed precision. A synthetic
test checks conditional probabilities and normalization at
initialization and after fitting. No production change.

#### Does a stable residual fit recover a streaming-state advantage?

Keep the same three frozen checkpoints, fit prefix, fit-only RMS
scales and frozen bigram. Compare retained and reset state with
the **same ordered streaming donor routes**. Fit the linear
residual from zero using at most 12 deterministic full-batch
gradient steps on mean cross-entropy (nats) plus
`0.001 / 2 * sum(weight^2)`. Start at rate 1; halve it up to
eight times per step until the fit objective falls by more than
`1e-9`, reusing the accepted rate at the next step. Stop if none
passes. Select the checkpoint with the best development BPB,
including step zero and preferring the earlier step for
improvements no larger than `1e-7` BPB. Development uses a
separate 16 KiB Shakespeare block 3, outside the probe and model
fit prefix. The final four blocks do not select weights or steps.

| Held-out author | Retained / stream routes | Reset / stream routes | Frozen bigram |
| --- | ---: | ---: | ---: |
| Shakespeare | 3.82196 | 3.86538 | 3.86522 |
| Austen | 4.12193 | 4.15773 | 4.15763 |

Values are BPB, averaged over three seeds and two excerpts per
author. All six fit objectives decreased at every accepted step.
Retained state selected step 12 for every seed: fit BPB moved
from 3.44260 to 3.33946–3.35899 and development BPB from 3.51568
to 3.45407–3.46364. Retained state beat the bigram on all 12
paired test rows by a mean 0.03948 BPB (range 0.02892–0.05157).
Reset state selected steps 1, 1, and 0 (seeds 73, 101, 199).
It was essentially level with the bigram (0.00012 BPB worse on
average; paired differences −0.00019 to +0.00052 BPB).

The large loss with the previous solver hid a modest predictive
signal in the retained features. This is an offline readout,
not an improvement to the shipping model. The rows share
checkpoints and text; the same four holdouts were used in earlier
exploratory runs. These measurements do not distinguish learned
long-range structure from readily decodable recent-byte context.
A stronger next check is a fit-only smoothed trigram on a fresh
test split, with the same streaming/reset comparison.

**Reproduce:** Add `shakespeare-3` to the existing fixed inputs
using zero-based 16 KiB block 3 of the pinned Shakespeare file
(`dd bs=16384 skip=3 count=1`; SHA-256
`965b4b110b0536f8ff59582b1a80a232df3650d3e9caf1fd15718586c1194496`).

```bash
SYNTHERA_PROBE_DIR=/path/to/inputs cargo test --release --locked --lib \
  monotone_bigram_residual_probe -- --ignored --nocapture
```

The benchmark took 24 seconds on one cloud CPU, excluding
compilation. The ordinary test suite checks that the optimizer
keeps the baseline when fit improvement does not generalize.
No production change.

#### Does the retained-state gain survive a fit-only trigram?

Keep the same checkpoints, training prefix, shared feature scales,
12-step solver, development block 3 and ordered streaming route
donors. Give the readout an explicit two-byte history through a
frozen trigram offset. Its probabilities interpolate each pair's
fit counts with 16 pseudocounts from the fit-only bigram; unseen
pairs and one-byte histories fall back to bigram, and excerpt
start uses unigram. The reset and retained arms receive identical
offsets. Verify that zero residual agrees with the exact
comparator, including normalization over all 256 output bytes.
Select steps separately on development, including zero.

| Fresh test excerpts | Bigram | Bigram + retained | Trigram | Trigram + retained | Trigram + reset |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shakespeare | 3.77286 | 3.72855 | 3.35176 | 3.35499 | 3.35199 |
| Austen | 4.24808 | 4.20961 | 3.87575 | 3.87549 | 3.87561 |

Values are BPB, averaged over three seeds and two new 16 KiB
excerpts per author. Retained state beat bigram on 12/12 rows
(mean gain 0.04139 BPB); reset state with bigram was 0.00028 BPB
worse than bigram on average. Trigram alone beat the best
bigram-based head on all 12 paired rows by 0.35533 BPB on
average. With a trigram offset, retained state improved
development by 0.00379–0.00462 BPB (selected steps 10/10/12),
but worsened test by 0.00149 BPB on average (paired range
−0.00224 to +0.00459 BPB, 3/12 wins). Reset test was essentially
level (+0.00005 BPB average).

The gain over bigram replicates, but this readout does not add
reliable predictive value over the stronger explicit short-context
baseline. The result does not prove that two-byte history is the
only information in the features, or that the model cannot learn
longer dependencies. Excerpts are disjoint but reuse the same
books, and seeds share test rows. No production changes.

**Reproduce:** Use the preceding fixed inputs, plus the following
zero-based 16 KiB blocks from the same pinned files:

| Input filename | SHA-256 |
| --- | --- |
| shakespeare-27 | `439afddcc5b937053218385c4a8827551a58f0ce2ffae434fe87320556349ef1` |
| shakespeare-59 | `a14c9811826da5ccb3f9c9afeb373e7507c740fef3bbadb67cede236677e9a83` |
| austen-15 | `78dd227b167a2bd657ff385d9e3c4315fa627216796b9c6ff317de28e80708af` |
| austen-32 | `f6d7084d59187aec3ee78db7fb259d40da8bf5ebc253acbf5eb7bb449979a43b` |

```bash
SYNTHERA_PROBE_DIR=/path/to/inputs cargo test --release --locked --lib \
  fresh_trigram_residual_probe -- --ignored --nocapture
```

The benchmark took 34 seconds on one cloud CPU, excluding
compilation. The ordinary suite checks exact smoothing,
fall-back behavior and normalization after a nonzero residual.

#### Does delayed-cue training add information beyond the untrained state?

Compare the same seeded initial and trained checkpoints on the
[delayed cue task](../src/train/delayed_credit/distractors.rs).
Train the second checkpoint on 8,192 lag-2 episodes followed by
8,192 lag-5 episodes with mixed punctuation and competing cue
letters. Both replies get exactly the same suffix for each
filler string. The correct class depends only on the initial
cue, not on the latest A/B in the filler or any suffix-only
n-gram. Score the conditional reply (0 or 1) before observing
it. For the no-history control, start a fresh session on the
same final query byte.

Use a separate linear logistic readout of the final gain-weighted
voltages, zero-filled for inactive groups. Fit on balanced
cue pairs with checkpoint-specific fit means and a shared
fit-only RMS scale. The dev split selects 0, 8, 32 or 128
full-batch steps (rate .2; L2 .01; zero is the 1-bit null).
Filler strings are distinct across readout fit, dev and test.
The model could have seen the lag-5 fillers in training; lags
17 and 33 use longer sequences than any model training episode.

| Cue-to-reply steps | Initialized, probe bits | Trained, probe bits | Trained, native bits | Trained, native accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 0.79916 | 0.01093 | 0.01495 | 100.00% |
| 17 | 0.99062 | 0.01909 | 0.02437 | 99.87% |
| 33 | 0.99902 | 0.03771 | 0.04166 | 99.48% |

Rows show seed means (73, 101, 199), with 16 filler pairs per
seed at lag 5 and 128 each at lags 17 and 33. In all nine
seed/lag comparisons, the trained probe beat its initialized
counterpart. At lag 33, paired gains were 0.90029–0.99206
bits per reply. Initialized native accuracy averaged 50.00%
at lag 33; resetting either checkpoint's session returned the
probe to exactly 1 bit and 50% at every lag. Native scores
for retained state match the existing delayed-cue evaluator.

Training the checkpoint made the cue much more recoverable
under matched suffixes, and the native head could read it.
This is a two-choice synthetic task with one relevant initial
cue. It does not isolate which learned parameter changes mediate
the gain, prove flexible memory updates or improve measured
text BPB. No production changes.

```bash
cargo test --release --locked --lib delayed_cue_learned_reservoir_probe -- --ignored --nocapture
```

The benchmark takes about two seconds on one cloud CPU, excluding
compilation. A regular test checks disjoint filler splits and
verifies that resetting yields identical features for both cues.

#### Can readout training alone explain the delayed-cue gain?

Hold the router, embeddings and recurrent parameters at their seeded
values. After each production sequence update, keep only the output
heads and bias in the readout-only arm. Compare with the full update
and the untrained initialization on the same curriculum above. The
two trained arms share episode order, filler draws, learning rate
and objective (8,192 episodes at each training lag, 2 and 5).
Forward trajectories need not match: head changes can affect the
session's surprise signal. A unit test verifies identical first-step
heads and bias and unchanged upstream weights; the benchmark checks
upstream weights bitwise after the curriculum.

| Cue-to-reply steps | Initialized probe bits | Readout-only probe bits | Full probe bits | Readout-only native bits / accuracy | Full native bits / accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.81176 | 0.80858 | 0.00772 | 0.99747 / 64.58% | 0.01495 / 100.00% |
| 17 | 0.99179 | 0.99092 | 0.02107 | 0.99966 / 51.17% | 0.02437 / 99.87% |
| 33 | 0.99915 | 0.99905 | 0.03571 | 0.99991 / 50.13% | 0.04166 / 99.48% |

Means over seeds 73, 101 and 199. Use the same paired fillers,
fit/dev/test partitions and step-selection rule as above; the shared
fit-only scale now includes the readout-only arm, so compare offline
probe bits within this table. The native scores do not depend on that
scale. Full training beat readout-only on both scores at every
seed and lag; at lag 33 the native gap ranged from 0.89115 to
0.99267 bits per reply. Resetting erased the cue signal in all three
arms (probe: 1 bit, 50%; native: 50%, with arm-specific bias).

Readout-only learned a weak native reply preference at lag 5 but
did not reproduce the large out-of-training-length gain. The
matched procedure needed upstream parameter updates for this
result. This does not isolate routing from recurrent changes,
rule out all other training procedures, or measure a text BPB gain.
No production code or checkpoint format changed. Next compare
router-only and group-parameter updates at the same training budget.

```bash
cargo test --release --locked --lib delayed_cue_readout_only_probe -- --ignored --nocapture
```

On one cloud CPU, the benchmark finished in about 3.6 seconds after
compilation. A repeat matched all 54 output rows; the prior four-arm
probe also reproduced its original 36 rows.

#### Where do the useful delayed-cue updates occur?

Keep output heads and bias trainable in all four arms. Independently
allow or freeze the router and non-head group arrays at initialization.
The latter include embeddings and recurrent parameters. Use the same
episode order, learning rate and scoring procedure as the readout-only
comparison. A frozen router still routes; only its weights are fixed.
The benchmark checks the frozen arrays bitwise, and the unit test
checks that all unfrozen arrays match the first full update.

| Cue-to-reply steps | Readout only | + Router | + Group arrays | + Both |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 0.99747 / 64.58% | 0.99853 / 61.46% | 0.04506 / 100.00% | 0.01495 / 100.00% |
| 17 | 0.99966 / 51.17% | 0.99980 / 51.56% | 0.94981 / 83.33% | 0.02437 / 99.87% |
| 33 | 0.99991 / 50.13% | 0.99994 / 50.26% | 0.95801 / 83.20% | 0.04166 / 99.48% |

Cells are mean native conditional bits per reply and accuracy, over
seeds 73, 101 and 199. The means for group updates hide an important
split: at lag 33 with the router frozen, native loss was 2.78371 bits
for seed 73 (50% accuracy), but only 0.03329 and 0.05703 bits for
101 and 199 (100% and 99.61%). Adding router updates reduced the
seed-73 loss to 0.00897 bits; in seed 199, it raised loss to 0.10881.
Training router weights without non-head group updates did not match
the long-lag gain in any seed.

The separate, dev-selected logistic probe scored 0.99886 bits with
router updates alone, 0.30801 with group updates, and 0.03509 with
both at lag 33 (same seeds, common fit-only scaling within this table).
In seed 73 the group-updated model's probe scored 0.85996 bits: some
cue information was recoverable even while its native head performed
worse than the 1-bit null. Reset controls lost the cue across all arms.

Group-parameter learning supported long recall with a fixed router in
two seeds. The effect of learning the router depended on the seed and
the other trainable weights. This comparison does not separate
embeddings from recurrent dynamics or explain why the seed-73
combination failed. It does not measure text BPB. Next test whether
a router swap at evaluation transfers the gain or whether it depends
on training the weights together.

```bash
cargo test --release --locked --lib delayed_cue_router_group_factorial -- --ignored --nocapture
```

About 6.5 seconds on one cloud CPU after compilation. A repeat
reproduced all 72 rows. The prior readout benchmark also reproduced
all 54 rows; native scores for the overlapping arms matched exactly.

#### Does the trained router transfer at evaluation?

For each seed, reproduce the group-trained (seeded router) and
fully trained checkpoints above. Cross the two same-seed router
arrays with the two recipients. The recipient's heads, bias,
embeddings, recurrent weights and routing interval remain bitwise
unchanged. No training occurs after the swap. Both originals are
evaluated alongside both transplants, on identical paired fillers.

| Seed, lag 33 | Group-trained, seeded router | Group-trained, learned router | Full-trained, seeded router | Full-trained, learned router |
| ---: | ---: | ---: | ---: | ---: |
| 73 | 2.78371 / 50.00% | 1.02323 / 50.00% | 1.00181 / 50.00% | 0.00897 / 100.00% |
| 101 | 0.03329 / 100.00% | 0.00104 / 100.00% | 0.09077 / 100.00% | 0.00720 / 100.00% |
| 199 | 0.05703 / 99.61% | 1.08730 / 50.00% | 1.03884 / 50.00% | 0.10881 / 98.44% |

Cells are native conditional bits per reply and accuracy. The
learned router alone didn't restore accurate recall in seed 73:
loss fell but accuracy remained at chance. In seed 199 either swap
removed accurate recall, while seed 101 retained 100% accuracy in
all four pairings. The same two seeds lost accurate long-lag recall
when the fully trained checkpoint received the seeded router at lag 17.

For seeds 73 and 199, both swaps also brought the separately fitted
lag-33 probe to about 0.999 bits, rather than merely making the native
readout miss an intact, easy-to-decode cue. The probe uses the same
fit/dev/test patterns and one shared fit-only scale across the four
pairings and reset arms. All resets returned probe loss to 1 bit
and both accuracies to 50%.

The learned router is not a drop-in explanation of the training
gain. Two seeds showed a strong dependence on which router was
paired with the remaining checkpoint; the third tolerated the swap.
This does not rule out other training schedules or prove simultaneous
training is required. It is a synthetic task, not text BPB evidence.
Next split the router's START row from the other rows: the 64-step
routing interval in this setup lets START determine the selected
group over each tested episode, while later rows can still scale gains.

```bash
cargo test --release --locked --lib delayed_cue_router_graft_report -- --ignored --nocapture
```

About 3.6 seconds on one cloud CPU after compilation. A repeat
matched all 72 rows, the prior factorial matched all 72 rows,
and the original arms' native scores matched the prior factorial.

#### Was the swap failure a wrong group or a different gain?

Split the router transplant into the START row and all byte rows and
evaluate the same checkpoints and cue pairs as above. With a 64-step
interval, each episode uses one group from START to reply; a traced
31-filler episode verifies this for every arm. Byte rows can still
alter gains on later steps. For a choice-only control, force the
donor's START winner by changing only the losing logit if needed.
The new winner uses its own recipient START logit. For a gain-only
control, copy the donor logit for the recipient winner and keep that
group selected. Neither control copies later byte rows.

| Fully trained recipient at lag 33 | Original | Donor group choice only | Donor START gain only | Donor byte rows only |
| ---: | ---: | ---: | ---: | ---: |
| Seed 73 | 0.00897 / 100.00% | 1.00174 / 50.00% | 0.00897 / 100.00% | 0.09712 / 100.00% |
| Seed 101 | 0.00720 / 100.00% | 0.00720 / 100.00% | 0.00720 / 100.00% | 0.09077 / 100.00% |
| Seed 199 | 0.10881 / 98.44% | 1.03888 / 50.00% | 0.10881 / 98.44% | 0.22529 / 98.44% |

Cells show native conditional bits per reply and accuracy. Seed 73
switched from group 0 to 1 and seed 199 switched from group 1 to 0;
seed 101 kept group 0. The choice-only control reproduced the whole
START-row swap within 0.000001 native bits per reply in all 18
seed/lag/recipient comparisons. Changing only START gain matched
original accuracy in all 18 and changed native loss by less than
0.000001 bits. Swapping byte rows changed confidence but not
accuracy in these comparisons. At lag 33, the separately fitted
probe also rose to about 1 bit when the choice changed in either
fully trained seed. All reset controls lost the cue signal.

In this fixed-route synthetic task, the route swap erased recall
because it changed which group processed the episode, not because
it copied different gains. This doesn't show that gain is irrelevant
to training, or that one-group retention transfers to streams that
reselect groups mid-episode. Next test matched training with shorter
routing intervals and measure both recall and actual route changes.

```bash
cargo test --release --locked --lib delayed_cue_router_start_split -- --ignored --nocapture
```

About 6.1 seconds on one cloud CPU after compilation. The repeat
matched all 216 score rows and 36 route records; the earlier
whole-router comparison also reproduced all 72 rows.

#### Do shorter routing intervals produce cross-group recall?

Train with routing decisions every 4 or 64 byte steps at identical
seeds, update budgets and episode order, with one of two groups active.
Cross both training intervals with both evaluation intervals without
changing weights. Trace the active group on every step through the
reply. An independent prediction pass checks the traced native loss
and accuracy. A unit test forces a group change at step 4 to verify
the switch counter.

| Cue-to-reply steps | Trained at 64 | Trained at 4 |
| ---: | ---: | ---: |
| 5 | 0.01495 / 100.00% | 0.02434 / 100.00% |
| 17 | 0.02437 / 99.87% | 0.82401 / 83.33% |
| 33 | 0.04166 / 99.48% | 0.83665 / 83.33% |

Cells show mean native conditional bits per reply and accuracy
across seeds 73, 101 and 199. For each trained checkpoint, both
evaluation intervals gave identical native and probe scores on these
patterns. At interval 4, **none of 3,264 traced episode evaluations**
changed group, including the reply step. The count includes both
cue classes and repeats the same test patterns across checkpoints;
it is not a count of independent samples. Thus more opportunities
to reselect did not actually exercise cross-group transfer here.

At lag 33, training at interval 4 kept 100% native accuracy for
seeds 73 and 101 but reduced seed 199 from 98.44% to 50%.
A separately fitted probe for the latter recovered 78.91% at
0.73672 bits per reply, versus its native 2.41956 bits. It uses
the common fit/dev/test partitions, not training on the test
labels. Reset controls gave 50% accuracy and 1-bit probe loss.

The interval affected how the checkpoints learned under this
curriculum, but a shorter evaluation interval alone neither induced
switches nor changed recall. The routing audit is at evaluation,
not a claim that training never switched. This is not evidence
for or against memory across a verified switch. Next force a
mid-episode group change under matched inputs and compare a
return-to-original-group arm with a reply in the other group.

```bash
cargo test --release --locked --lib delayed_cue_routing_interval_report -- --ignored --nocapture
```

About 4.3 seconds on one cloud CPU after compilation. A repeat
matched all 72 probe rows and 108 route-stratum rows. Native
interval-64 controls matched the earlier fully trained benchmark.

#### What happens when the group really changes?

Keep each trained interval-64 checkpoint frozen. Force the group
on every evaluation step using the usual recurrence and learned
gains. All arms start in the checkpoint's normal group, with the
same input and cue pairs. At the halfway step, either stay put,
take one step in the other group, or take a long detour in the
other group. The two long-detour arms see identical histories
until the reply, where one returns and one stays. Check the
observed group and switch count on every episode.

| At lag 33 | Native bits / accuracy | Fitted probe bits / accuracy |
| --- | ---: | ---: |
| Fixed control | 0.04166 / 99.48% | 0.04233 / 99.48% |
| One-step detour, then return | 0.20823 / 95.83% | 0.13527 / 95.83% |
| Long detour, return at reply | 0.04059 / 99.61% | 0.04634 / 99.61% |
| Long detour, reply in other group | 1.01887 / 50.00% | 0.97489 / 65.36% |

Means over seeds 73, 101 and 199 using the same test pairs.
The native head was at chance in the other group at lags 5, 17
and 33 in every seed. The held-out fitted probe decoded some
cue information there: 98.96% at lag 5 (filler strings can
overlap model training), 82.55% at lag 17 and 65.36% at lag 33.
Probe fits use paired suffixes, a shared fit-only scale and
dev step selection. Reset uses the very same reply group
without any history and returns both accuracies to 50%.

Recall survived the long detour when read back from the
original group. The other group carried weaker decodable
information, but its native head did not use it on this task.
A single-step detour also hurt seed 199 at long lags, so the
effect is not a simple function of time spent away. These
checkpoints were not trained with forced switches, and this
test does not isolate the route of the transferred signal.
Next check whether clearing the shared relay at the switch
reduces the cue signal in the receiving group.

```bash
cargo test --release --locked --lib delayed_cue_forced_switch_report -- --ignored --nocapture
```

About 2.4 seconds on one cloud CPU after compilation. All 72
score rows repeated exactly; all 180 earlier interval and
switch-audit rows reproduced as well. The forced-fixed arm
matched ordinary native scoring. The override is compiled only
for tests.

#### Does the shared relay carry the cue across the switch?

With the same frozen checkpoints and paired input suffixes, cross
fixed versus switch-to-other with one intact versus cleared relay
input at the midpoint. Clear only the current outgoing bus before
the usual recurrence swaps it into the incoming buffer. The state
and gains entering that tick are otherwise identical; subsequent
states can diverge. The same-group cut controls for how sensitive
ordinary cue maintenance is to a one-tick relay interruption.

| Lag | Other group, intact probe bits / accuracy | Other group, relay cut probe bits / accuracy | Fixed group, intact → cut probe accuracy |
| ---: | ---: | ---: | ---: |
| 5 | 0.69521 / 94.79% | 1.00000 / 50.00% | 100.00% → 96.88% |
| 17 | 0.90096 / 84.64% | 0.99705 / 55.34% | 99.87% → 95.18% |
| 33 | 0.97986 / 67.71% | 0.99236 / 59.51% | 99.48% → 97.14% |

Means over seeds 73, 101 and 199. The intact and cut probes use
the same fit-only scaling across these four arms, so compare
probe scores within this table rather than against the earlier
switch table. Native scores in the intact controls match the
earlier benchmark exactly. The native other-group head stays
at 50% with or without the cut; the fixed group's lag-33 native
accuracy drops from 99.48% to 95.44%. No-history probe controls
give 1 bit and 50%. Lag-5 suffixes can overlap model training.

The single interruption reduced receiving-group probe accuracy
more than the fixed-group cut, with the clearest contrast at lags
5 and 17. This supports a contribution from the relay, not an
exclusive transfer mechanism: global surprise still enters the
update, and the zero vector can disrupt dynamics independently of
cue content. A matched next test is to transplant the opposite-cue
relay at the switch without replacing the recipient's surprise.

```bash
cargo test --release --locked --lib delayed_cue_relay_cut_report -- --ignored --nocapture
```

About 2.4 seconds on one cloud CPU after compilation. All 72 score
rows matched on repeat, and all 72 prior forced-switch rows were
unchanged. No production code or checkpoint format changed.

#### Does the receiving group follow the relay's cue?

Replace the outgoing bus at the midpoint switch with the bus
from a run with the **opposite cue**, using the same frozen
checkpoint, filler bytes and route. Copy nothing else: the
recipient retains its own state and surprise at the switch.
The intact control copies its own bus the same way. Fit and
select one probe per seed and lag exclusively on intact
fit/dev data; freeze it for both held-out arms.

| Lag | Intact: actual cue accuracy | Swapped: actual cue accuracy | Swapped: donor cue accuracy |
| ---: | ---: | ---: | ---: |
| 5 | 80.21% | 19.79% | 80.21% |
| 17 | 72.92% | 28.13% | 71.88% |
| 33 | 58.72% | 46.35% | 53.65% |

Means over seeds 73, 101 and 199 with identical test pairs.
The mean paired probe margin (cue-1 minus cue-0 logit) reversed
in all three seeds at lags 5 and 17. At lag 33 it reversed in
two seeds only; the mean log loss against the donor labels
was 0.99881 bits, near the 1-bit chance reference. At lag 17,
loss against the donor was 0.97191 bits after the swap, versus
0.97031 bits for intact predictions against the actual cue.
The two accuracies within a swapped arm are complements, not
independent results. The native head stayed at 50% throughout.

A matched nonzero bus can make the same probe follow the donor,
not just disrupt the recipient's cue. This identifies cue-dependent
information carried across the tested switch. It does not show
native use, exclusive mediation, or robust transfer at lag 33.
Lag-5 suffixes can overlap model training. Probe scaling differs
from the cut experiment, so compare scores within this experiment.
Next test whether recipient surprise accounts for part of the
small long-lag signal by crossing bus and surprise donors.

```bash
cargo test --release --locked --lib delayed_cue_relay_donor_report -- --ignored --nocapture
```

About 1.6 seconds on one cloud CPU after compilation. All 18
score rows repeated exactly; the 72 relay-cut rows were unchanged.
Only test code and documentation changed.

#### Does the global surprise signal carry cue information too?

At the same forced switch, independently choose same-cue or
opposite-cue donors for the incoming bus and for the scalar
surprise used by the gate. Keep the original recipient and
resume normal dynamics immediately after that boundary.
The intact-trained probe is fixed across all four arms.
Compare the paired logit gap (cue 1 minus cue 0) on each
held-out suffix; each donor effect averages its contrast
across the two settings of the other donor.

| Lag | Opposite bus: mean gap change | Opposite surprise: mean gap change |
| ---: | ---: | ---: |
| 5 | −0.60815 | −0.00045 |
| 17 | −0.17264 | −0.00451 |
| 33 | −0.02064 | −0.01229 |

Means over seeds 73, 101 and 199; smaller gaps favor the
opposite cue. At lag 33 both channel effects were negative
on all 128 matched suffixes in each seed. The bus had the
larger effect in seeds 73 and 101; surprise had the larger
effect in seed 199 (−0.02017 versus −0.00392). Absolute
decoding was weak: lag-33 original-cue probe accuracy was
58.72% intact, 53.65% with only surprise swapped, 46.35%
with only bus swapped, and 41.28% with both swapped. The
native head stayed at 50% in every arm.

The relay carried the stronger signal at 17 steps, but the
surprise input also contributed to the weak 33-step signal.
The effects are scoped to these frozen checkpoints and the
forced route; subsequent surprise evolves normally and can
differ. Complementary swaps exchange cue assignments, so
the paired-gap interaction cancels here by construction,
not because the dynamics are generally additive. Short
suffixes can overlap model training. Next test whether
training only the destination readout under matched forced
switches lets the native predictor use the available signal.

```bash
cargo test --release --locked --lib delayed_cue_relay_surprise_factorial -- --ignored --nocapture
```

About 1.7 seconds on one cloud CPU after compilation. All 36
score rows and 3,264 per-suffix gap rows repeated exactly.
All 18 prior donor rows were unchanged. No production code
or serialized model state changed.

#### Can the receiving group use its signal with only a new readout?

Replay each forced-switch prefix with the untouched checkpoint.
Fit a regularized change to only the destination's two reply
rows, using its native conditional log odds, matched cue pairs
and disjoint fit/dev/test suffixes. Keep the group state, gains
and shared biases fixed. At the reply, install the two rows in
a clone and score its actual probabilities on the frozen
prefix. Check that the reply features are identical and the
probabilities agree with the fitted log-odds change. Controls:
the original head, a fitted scalar reply offset alone, and the
same two-row fit with an exactly balanced set of pair-label flips.

| Lag | Original bits / accuracy | Offset only bits / accuracy | Receiving rows bits / accuracy | Flipped labels bits / accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 1.01897 / 50.00% | 0.99999 / 50.00% | 0.10118 / 100.00% | 1.00035 / 40.63% |
| 17 | 1.01888 / 50.00% | 1.00005 / 49.48% | 0.29150 / 99.22% | 1.00116 / 30.60% |
| 33 | 1.01887 / 50.00% | 1.00003 / 49.87% | 0.83392 / 72.01% | 1.00095 / 36.85% |

Means over three seeds; bits are per conditional binary reply,
not corpus BPB. At lag 33 the fitted head got 73.83%, 76.17% and
66.02% in seeds 73, 101 and 199. The offset and flipped-label
controls stayed near the 1-bit chance loss. At lag 5, suffixes
can overlap model training. Each lag has its own readout fit.

The receiving state was sufficient for much better **reply-only**
prediction here without changing recurrence. The fit is brittle:
all heads stayed at 50% with no prefix, but the fitted rows
became confidently wrong on those balanced resets (10.09 bits
at lag 33; 26.11 at lag 17). This is not a production change
or evidence that replacing the head throughout a sequence works.
Next include no-history examples during fit/dev and check the
tradeoff between reset calibration and retained cue recall.

```bash
cargo test --release --locked --lib delayed_cue_receiving_head_report -- --ignored --nocapture
```

About 1.9 seconds on one cloud CPU after compilation. All 72
score rows reproduced; the preceding 36 report and 3,264
paired gap rows were unchanged. No production model was saved.

#### Does a reset anchor correct the readout's overconfidence?

Give the same frozen-prefix fit an equal-weight reset term.
Use the same destination and reply byte with empty recurrent
history, and assign both labels equally to that **one** state.
Compare with the prior retained-only fit, using the same Newton
solver and ridge grid. Select the mixed fit on the equal-weight
development objective. For a separate test, replace the leading
cue with the same neutral byte in both label trials, while
still running the ordinary suffix and switch. This produces
label-free histories that were not used for calibration.

| Lag | Cue accuracy: retained-only → mixed | Exact reset bits: retained-only → mixed | Neutral-leading bits: retained-only → mixed |
| ---: | ---: | ---: | ---: |
| 5 | 100.00% → 100.00% | 15.51509 → 1.00003 | 2.45968 → 1.54969 |
| 17 | 99.22% → 92.19% | 26.10703 → 1.00002 | 1.59005 → 1.33276 |
| 33 | 72.01% → 70.18% | 10.09202 → 1.00000 | 1.10348 → 1.05737 |

Three-seed means. The mixed head's cue loss was 0.48250 bits
at lag 17 and 0.87006 at lag 33, against 1.01888 and 1.01887
for the unmodified head. All runs had 50% accuracy on both
no-cue controls by construction; excess bits there measure
overconfidence, not further loss of cue information.

The anchor restores near-50/50 probabilities at the exact
reset state, with a cost to cue prediction. It also reduced
overconfidence on the neutral-leading test, but did not
eliminate it: at lag 17 the unmodified head was only at
1.01884 bits on those histories. Repeating the reset feature
weighted the anchor; it did not add independent observations.
The result is reply-only and lag-specific, with short fillers
potentially overlapping training. Next test calibration with
varied no-cue prefixes and hold out a different neutral byte.

```bash
cargo test --release --locked --lib delayed_cue_receiving_reset_calibration -- --ignored --nocapture
```

About 1.9 seconds on one cloud CPU after compilation. All 81
score rows repeated; the 72 original head-fit rows were
unchanged. No production behavior or format changes.

#### Does calibration transfer to an unseen neutral prefix?

Keep the cue half of the fit and development objectives
unchanged. Instead of assigning the entire other half to
the exact reset state, assign one quarter to the reset and
one quarter to cue-free prefixes beginning with `C`.
Both labels receive the same features for each such prefix.
Use disjoint fit/development/test suffixes and keep `D` out
of both readout fit and selection. Both arms use the same
head, ridge grid and frozen histories.

| Lag | Cue bits: reset-only → varied | Held-out C bits | Unseen D bits |
| ---: | ---: | ---: | ---: |
| 5 | 0.19669 → 0.25054 | 1.54969 → 1.04989 | 1.58458 → 1.06120 |
| 17 | 0.48250 → 0.56790 | 1.33276 → 1.12099 | 1.33035 → 1.11801 |
| 33 | 0.87006 → 0.88924 | 1.05737 → 1.02961 | 1.05707 → 1.02944 |

Means over three seeds. Cue accuracy was 100% in both arms
at lag 5, 92.19% → 93.10% at lag 17, and 70.18% → 69.01%
at lag 33. The varied fit was worse on cue log loss at
every lag despite the small accuracy gain at lag 17.
Calibrated reset loss was within 0.00009 bits of 1 on
average at each lag. Both neutral tests are at 50% accuracy
by construction; 1 bit is the calibrated loss reference.

Neutral examples reduced overconfidence on both test bytes
in all three seeds at all three lags, without more fit
weight or a new readout feature. This generalizes across
two related cue-free prefixes, not arbitrary contexts.
The frozen reservoir may have seen related suffixes in
training. Next compare reply-only application with running
the same fitted head throughout the forced-route episode;
changing byte predictions can feed back through surprise.

```bash
cargo test --release --locked --lib delayed_cue_receiving_varied_calibration -- --ignored --nocapture
```

About 1.9 seconds on one cloud CPU after compilation. All 72
score rows reproduced, and all 81 prior calibration rows
were unchanged. No production behavior or model format changed.

### Does streaming the calibrated reply head change the state it reads?

Fit the same varied head once per seed and lag on unmodified
fit/development prefixes. On paired held-out examples compare
the unmodified head, the fitted head installed just for the
reply, and the fitted head installed for the whole episode.
Use identical forced routes and teacher-forced prefix bytes.
The switch, model weights outside the receiving output rows,
and per-arm ridge selection are not varied. Plasticity is off.

| Lag | Cue conditional bits: native / reply-only / streaming | Cue full-byte reply bits | Streaming cue accuracy |
| ---: | ---: | ---: | ---: |
| 5 | 1.01897 / 0.25054 / 0.25106 | 5.55326 / 4.17787 / 4.17964 | 100% |
| 17 | 1.01888 / 0.56790 / 0.57236 | 5.54184 / 4.91780 / 4.92638 | 92.84% |
| 33 | 1.01887 / 0.88924 / 0.88993 | 5.53806 / 5.39315 / 5.39389 | 69.01% |

Averages over seeds 73, 101 and 199. Reply-only accuracy
was 100%, 93.10% and 69.01%, respectively. Conditional loss
renormalizes to the two answer bytes; full-byte loss scores
the actual answer against all 256 entries, at the reply only.
Neither measures whole-stream language-model bits per byte.

Installing the head before the reply changed the surprise
state and receiving features. At lag 17 the cue examples
had mean absolute pre-reply surprise drift of 0.02337; the
largest paired feature-coordinate shift was 0.0006132
(gain-scaled voltage). The mean cue conditional penalty
versus reply-only was 0.00446 bits at lag 17, with a worst
single seed penalty of 0.01149. Exact resets matched the
reply-only arm exactly. Streaming did not remove residual
overconfidence: for unseen neutral D at lag 17, streaming
gave 1.11691 conditional bits against 1.01884 for native.

The reply gain therefore survives this short feedback loop,
but that is not evidence for general calibration or an
unforced routing benefit. Longer contexts, free-running
generation, and the full prefix loss were not tested. The
next useful gate is a disjoint held-out corpus comparison
that scores every byte, reports CPU cost, and separates any
routing or memory benefit from the artificial reply boundary.

```bash
cargo test --release --locked --lib delayed_cue_receiving_streaming_calibration -- --ignored --nocapture
```

About 2.85 seconds on one cloud CPU after compilation. All
108 score rows reproduced. All 72 earlier varied calibration
rows stayed identical. No production or model format changes.

### How much do older recurrent states help predict held-out text?

Use the native 256-way head on all bytes of two held-out
Synthera documentation excerpts. Train a fresh 8×32 model
with two active groups, chunk and route interval 32, and
15 passes at learning rate 0.04 on the same separate
32 KiB architecture excerpt for each seed (73, 101, 199).
No readout or cutoff was fitted to the held-out text.

Compare uninterrupted teacher forcing against fresh dynamic
state every 16 or 64 bytes. Both cutoffs keep the preceding
observed input byte and replay the uninterrupted model's
exact ordered group choices. Gains are still computed
from the same input and selected groups. Each arm observes
its own predictions, so resetting the state also removes
its accumulated surprise and relay history. The no-reset
replay control matches all native probabilities bitwise;
the 16- and 64-byte cutoffs agree in the first 16 positions
of every aligned 64-byte block.

| Held-out document | Full BPB | Reset-16 BPB | Reset-64 BPB | Fit-only trigram |
| --- | ---: | ---: | ---: | ---: |
| CPU inference | 5.04927093 | 5.04933221 | 5.04930433 | 3.19578747 |
| Online adaptation | 5.23122982 | 5.23127991 | 5.23125334 | 3.28526029 |

Mean of three seeds per document. Full history beat the
64-byte cutoff in all six pairs, but by only 0.000023 to
0.000038 BPB. In positions 16–63 of each aligned block,
the 64-byte arm beat the 16-byte arm by 0.00003717 BPB on
CPU inference and 0.00003544 BPB on online adaptation.
Top-1 accuracy was unchanged (15.12% and 15.70% across
arms on the two excerpts). The trigram, fitted to exactly
the same training bytes with the existing 16-pseudocount
bigram backoff, beat every neural arm by at least 1.85 BPB.

There is a small native loss contribution from older
state after matching the hard route, not a practical gain
on this fit. The forced route itself can carry older
information. This intervention does not measure the total
effect of removing history from the router and reservoir,
or identify which trace carries the effect. The two
held-outs are separate files in the same repository, not
independent domains, and share a few exact text windows
with the fit (0 and 11 matching 64-byte windows). Three
seeds reuse the same excerpts. No output-head changes,
production changes, or general-corpus claim.

**Reproduce:** Use only the existing Git blobs at the pinned
revision below. The benchmark verifies SHA-256 and lengths,
does not write any checkpoints, and takes about 37 seconds
on one cloud CPU after compilation. All 24 score rows
reproduced exactly in the second run.

```bash
pin=67fc790c4c22d65f6a3f1a0c170dfcd79c78215e
d=$(mktemp -d)
git show "$pin:docs/ARCHITECTURE.md" | head -c 32768 > "$d/fit"
git show "$pin:docs/CPU_INFERENCE.md" | head -c 16384 > "$d/cpu"
git show "$pin:docs/ONLINE_ADAPTATION.md" | head -c 16384 > "$d/online"
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_native_context_horizon -- --ignored --nocapture
```

### Does longer training credit make the older state more useful?

Keep the previous pinned fit and held-outs, now with fixed
64-byte optimizer windows and a 32-byte routing interval.
Both arms use identical seeded starts, 15 passes at 0.04,
full forward state, and one gradient normalization, clipping
decision and update per 64 bytes. In the shorter-credit arm
only, detach reverse voltage, chemical, protein and relay
gradients at the midpoint of each update. Hard routing and
surprise are stop-gradient in both arms. Each seed/arm saw
491,520 training bytes, 7,680 updates and no clipped steps.

| Held-out document | Native BPB: 32 credit | Native BPB: 64 credit | Reset-64 loss penalty: 32 / 64 credit | Fit-only trigram BPB |
| --- | ---: | ---: | ---: | ---: |
| CPU inference | 5.130553872 | 5.130552837 | 0.000029607 / 0.000030048 | 3.195787467 |
| Online adaptation | 5.341426549 | 5.341425045 | 0.000019373 / 0.000019629 | 3.285260291 |

Means over seeds 73, 101 and 199. The longer credit reduced
native loss in all six comparisons, by 0.000000801 to
0.000001882 BPB, with unchanged top-1 accuracy. Its gain
in the within-model full-history advantage over the
matched-route 64-byte reset was at most 0.000000600 BPB.
The trigram still led by over 1.93 BPB on both documents.

This is a practical null for extending credit from 32 to
64 under this training budget. Longer credit alone did
not make retained state substantially more useful. It
does not exclude a different objective, longer exposure
or stronger training signal. The 64-byte optimizer
cadence differs from the previous experiment's 32-byte
cadence, so compare credit lengths within this table, not
across the two experiments. The next useful question is
whether training the recurrent component to predict what
a fixed short-context model misses makes it more useful
than simply lengthening the gradient horizon.

Use the exact pinned inputs from the preceding benchmark:

```bash
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_matched_credit_span -- --ignored --nocapture
```

About 71 seconds on one cloud CPU after compilation. All
30 result rows matched exactly on a second run.
The full-span arm matches ordinary streaming training
bitwise on a test file with a partial last window. A second
test verifies the cut prevents a late loss from changing
the first input embedding without cutting the forward
state. The ordinary update retains its original uncut
behavior; model format and application defaults are unchanged.

### Can joint training predict what the trigram misses?

Freeze the previous fit-only trigram. Train a second
predictor on the next, nonoverlapping 32 KiB of the same
architecture file. The joint model adds native logits
to log trigram probabilities. All 256 normalized
probabilities drive both the loss gradient and observed
surprise. Initialize the output and bias rows to zero so
the first prediction is exactly the prior. Train 15
passes with rate 0.04 and 32-byte optimizer and route
intervals. Use the same fit bytes and update schedule
for a separately trained, context-independent bias
correction. Each learned arm sees 491,520 bytes;
each recurrent run made 15,360 updates with no clipping.

| Held-out excerpt | Frozen trigram | + fitted bias | + joint residual | Joint, reset every 16 bytes |
| --- | ---: | ---: | ---: | ---: |
| CPU inference | 3.195787471 | 3.186794593 | 3.186781878 | 3.186783256 |
| Online adaptation | 3.285260294 | 3.287899822 | 3.287887080 | 3.287889455 |

Bits per byte over all 16,384 positions in each excerpt,
averaged over seeds 73, 101 and 199 for the joint model.
Joint training improved on the bias-only fit in all six
pairs, but by only 0.0000113 to 0.0000154 BPB. Cutting
dynamic state every 16 bytes cost 0.0000010 to 0.0000033
BPB, at the joint stream's exact ordered routes with
the same explicit trigram context. On CPU inference the
full gain over the original trigram was about 0.00901
BPB; bias alone explains over 99.8% of that gain. On
online adaptation the learned correction worsened
trigram loss by about 0.00263 BPB. Top-1 accuracy did not
improve over frozen trigram on either excerpt.

This does not support a useful long-context gain from
this joint objective under the tested budget. The two
held-outs are related documents, and the reset keeps
older information that might be encoded in the selected
routes. It does not follow that the corpus lacks
predictable longer context. A useful next check is a
bounded exact suffix cache that sees only already scored
bytes, matched against a short-suffix cache with the
same storage budget and no future observations.

Use the preceding benchmark's pinned inputs and add
the residual training slice. Its SHA-256 is
`c5d89be9c1022daf02c850ec3ae11223b17940542a16d5138ad14eea0d1ae6e7`.

```bash
pin=80865b9fec4344a8c05c4404da45cb6c223fbc49
git show "$pin:docs/ARCHITECTURE.md" | head -c 65536 | tail -c 32768 > "$d/residual-fit"
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_joint_trigram_residual -- --ignored --nocapture
```

About 47 seconds after compilation on one cloud CPU. All
nine result rows reproduced exactly.
This is test-only; no production change or checkpoints.

### Can literal lookup find longer context the recurrent fit missed?

Keep the same frozen trigram from the preceding experiment.
After scoring a byte, add its preceding context and observed
answer to a first-in, first-out cache, resetting between
documents. Compare 2-, 8- and 16-byte exact keys in the same
4,096-slot, 68 KiB entry buffer per arm. All arms start
storing at byte position 16 (zero-based), so the shorter
keys get no extra entries. Each earlier answer for a
matching key gets one count; mix the counts with four
pseudocounts of the frozen trigram. With no match, use
the trigram unchanged. No learned gate or test-set tuning.

| Held-out excerpt | Frozen BPB | 2-byte BPB | 8-byte BPB | 16-byte BPB | 8-byte coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU inference | 3.19579 | 3.02470 | 2.97766 | 3.11678 | 17.93% |
| Online adaptation | 3.28526 | 2.97821 | 2.99935 | 3.17343 | 22.60% |
| Cross-domain adaptation | 3.17731 | 2.90519 | 2.84029 | 3.03761 | 25.23% |

The 8-byte arm lowers loss by 0.218–0.337 BPB and increases
top-1 accuracy by 5.51–8.07 percentage points versus
frozen trigram. The stronger 2-byte control beats the
8-byte arm on online adaptation when scoring every byte.
On exactly the positions where the 8-byte arm finds a
match, it beats the 2-byte arm by 0.475, 0.339 and 0.345
bits per byte, respectively. The 16-byte arm only covers
5.18–9.33% of positions. Its all-byte loss is worse than
the 8-byte arm on each excerpt, despite its precise matches.

Recent exact repeats provide useful longer context in
these texts that the prior recurrent fit did not exploit
at a comparable scale. This is an online lookup baseline,
not a learned memory result or a general language benchmark.
The documents come from the same repository, and copying
notation, headings and repeated phrases can contribute.
One useful next test is a predeclared long-to-short backoff
on fresh inputs, preserving the same observation budget
and measuring the cost of a faster exact index.

Use the earlier pinned fit, CPU and online excerpts;
add a new 16 KiB prefix from the pinned cross-domain
documentation. The benchmark validates all input hashes.

```bash
pin=b1c4aadd78d5c51afae198df5835fd6288577127
git show "$pin:docs/CROSS_DOMAIN_ADAPTATION.md" | head -c 16384 > "$d/cross"
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_bounded_suffix_lookup -- --ignored --nocapture
```

The test scans each buffer for exact matches, not a
production index. The nine deterministic score rows
reproduced in under one second on one cloud CPU after
compilation. No model weights, runtime or format changed.

### Does long-to-short backoff keep both gains?

One 4,096-slot FIFO stores the last eight context bytes and
the observed answer in the prior probe's 17-byte slots
(68 KiB of entry payload, excluding working arrays and the
shared trigram). Count exact eight-byte matches and their
two-byte suffixes in the same scan. Use the long counts
whenever any long match exists, otherwise use the short
counts, otherwise use the frozen trigram. The prior mass
remains four. The single-order controls read the same
observations, stored after scoring starting at index 16.
The buffer resets between excerpts. This rule was fixed
before scoring, with no held-out tuning.

| Held-out excerpt | Bytes | Frozen BPB | 2-byte BPB | 8-byte BPB | Backoff BPB | Backoff top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Online adaptation, second block | 16384 | 3.36321 | 3.09687 | 3.07357 | 3.03161 | 45.03% |
| Cross-domain adaptation, remainder | 7788 | 3.34371 | 3.16454 | 3.14715 | 3.11017 | 43.48% |
| README prefix | 8192 | 3.34701 | 3.14998 | 3.09061 | 3.06727 | 43.31% |

Backoff beats the best single order by 0.023–0.042 BPB
and 0.79–1.85 percentage points of top-1 accuracy.
Long matches cover 16.15–19.44% of bytes, and short-only
matches cover 71.49–72.25%. The held-out byte ranges
were not scored in the preceding probe. They are still
related technical writing: 107 and 76 distinct 64-byte
strings in the online and cross-domain excerpts also
appear in the fit or previous evaluation slices, versus
zero in the README excerpt. This is evidence for exact
lookup on these inputs, not learnt memory or generalization
to unrelated corpora.

Reproduce from the pinned Git revision (run from the repo
and set `d` to a writable directory outside it):

```bash
pin=c56049ca4f2434e73b21a914ab4f051f97a1ec79
mkdir -p "$d"
git show "$pin:docs/ARCHITECTURE.md" | head -c 32768 > "$d/fit"
git show "$pin:docs/ONLINE_ADAPTATION.md" | tail -c +16385 | head -c 16384 > "$d/online_tail"
git show "$pin:docs/CROSS_DOMAIN_ADAPTATION.md" | tail -c +16385 > "$d/cross_tail"
git show "$pin:README.md" | head -c 8192 > "$d/readme"
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_shared_suffix_backoff -- --ignored --nocapture
```

All input lengths and hashes are checked. Twelve score rows repeated exactly
across three runs; warm wall time for the entire four-arm
scoring run was about 0.28–0.30 s on one cloud CPU. That is
not an isolated lookup throughput measurement. Next, compare
a bounded exact index against the scan at identical scores,
reporting its actual storage overhead and CPU cost.

### Can a bounded index preserve the backoff predictor?

Index the same 4,096 observations by a hashed two-byte
suffix. Each of 4,096 bucket heads and tails points into
the observation ring, with one 16-bit next link per slot.
Bucket chains are oldest-first, so the outgoing ring
entry is always its bucket head and eviction takes
constant time. Test the actual two- and eight-byte
keys on every candidate, never treating a hash collision
as a match. Queries may still scan an entire full bucket:
this is not a worst-case speedup.

The score-then-observe loop uses the same inputs, cache
capacity, prior and expiry rule as the scan. Before each
timing series, every short and long histogram is checked
against the scan at every input byte. The unit test also
exercises intentionally colliding keys, empty lookups and
rollover at small capacities. All score rows repeated
exactly, and loss and accuracy match the preceding backoff
probe.

| Same held-out excerpt | Scan median ms | Indexed median ms | Speed ratio | Identical BPB |
| --- | ---: | ---: | ---: | ---: |
| Online adaptation, second block | 121.97 | 90.18 | 1.35× | 3.03161 |
| Cross-domain adaptation, remainder | 54.96 | 41.35 | 1.33× | 3.11017 |
| README prefix | 57.19 | 43.55 | 1.31× | 3.06727 |

Times are seven measured passes per arm after a warm-up,
alternating arm order, on one pinned AMD EPYC 9V74 CPU in
release Rust 1.85.0. They include lookup, trigram scoring,
metric updates and writes; they exclude setup and the
parity trace. Not a model inference or portability claim.
The index increases allocated array payload from 68 KiB
to 92 KiB (24 KiB of links and bucket endpoints, excluding
allocator metadata, working arrays and the shared prior).
The next test is whether smaller exact keys remove that
memory tradeoff without reducing throughput.

Prepare the same hash-checked inputs as above:

```bash
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_exact_suffix_index -- --ignored --nocapture
```

### Does the exact index need 92 KiB?

The old row stored an eight-byte key in a 16-byte array
and carried a one-byte answer. Drop the eight redundant
zero bytes, not any context. A Rust `[u8; 8]` plus `u8`
occupies nine bytes, with size checked in a unit test.
Compare both the linear scan and the same bucket index
with these compact rows and with the original wider rows.
All four use 4,096 observations, the same buckets for the
indexed arms, and the same frozen prior and scoring rule.
The existing collision/eviction test and the untimed
per-byte parity trace now compare all four arms.

| Same held-out excerpt | 68 KiB scan ms | 92 KiB index ms | 36 KiB scan ms | 60 KiB index ms |
| --- | ---: | ---: | ---: | ---: |
| Online adaptation, second block | 118.93 | 84.82 | 120.82 | 85.16 |
| Cross-domain adaptation, remainder | 55.40 | 41.01 | 55.69 | 40.48 |
| README prefix | 57.64 | 42.81 | 58.80 | 42.28 |

The compact index needs 60 KiB of cache arrays, down
32 KiB from the wide index and 8 KiB below the original
scan. It still needs 24 KiB more than the compact scan.
Across two series all short and long histograms matched,
as did all 12 score rows. Compact-index medians were within
2.5% of wide-index medians; that difference is not a claim
of faster indexing. It took about 27–30% less time than
the scan using the same compact rows (the 36 KiB arm).

Medians above are from the first of two series, each
eight passes per arm after warm-up, rotating order on one
pinned AMD EPYC 9V74 CPU (Rust 1.85.0 release). Use the
same `heldout_exact_suffix_index` command and pinned
inputs. Timed scope and storage accounting are unchanged.
The result is specific to these excerpts; it neither
establishes a production speedup nor controls for unrelated
writing styles. A separate hold-out set is a higher-value
next test than another layout change on these inputs.

### Does fixed suffix backoff transfer from prose to Rust?

Keep the same frozen prose trigram, 4,096 observations,
60 KiB indexed cache, four prior pseudocounts and fixed
8→2→trigram rule. Score previously unused 16 KiB blocks
from two Rust files and a later documentation block.
Reset the buffer for each block. The four arms see the
same bytes and eligible past observations. Before scoring,
require per-byte count parity with the linear scan.

| Fresh excerpt | Frozen BPB | 2-byte BPB | 8-byte BPB | Backoff BPB | 8-byte coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| `src/model.rs` prefix | 4.14604 | 2.57835 | 3.16837 | 2.57503 | 45.07% |
| `src/train.rs` prefix | 4.37812 | 2.93392 | 3.53635 | 2.93921 | 37.49% |
| Online adaptation, third block | 3.09465 | 2.82039 | 2.79026 | 2.71134 | 25.60% |

The fixed backoff beats frozen trigram on all three, but
does **not** reliably beat the best single order on code:
it gains only 0.00332 BPB on model code and loses
0.00528 BPB on training code versus 2-byte lookup.
Yet top-1 accuracy rises by 2.86 and 2.35 percentage
points on those excerpts, respectively. On long-hit
positions alone, the mean loss improvement over short
is +0.00737 in model code, −0.01409 in training code
and +0.42593 bits in the prose block. Higher long-match
coverage on code does not imply more useful probabilities;
this points to testing confidence in the long match
rather than adding more long capacity blindly.

No 64-byte string in either code prefix occurs in the
frozen fit or previous suffix evaluation blocks. The
later prose block has 196 distinct overlapping 64-byte
strings with those earlier inputs. No two of the three
new blocks share a 64-byte string. These checks exclude
exact long overlap, not shared style or shorter motifs.
All excerpts come from one project; the frozen prior is
prose-only, so the large gains versus frozen trigram on
code also reflect a weak out-of-domain baseline. This is
an engineering transfer check, not a general language
or learned-memory result.

Use the same pinned `fit` as before; add the following
hash-checked inputs to its directory:

```bash
pin=959e3d9cdd09998c200c6670399e0dc2b3d05ff2
git show "$pin:src/model.rs" | head -c 16384 > "$d/model_rs"
git show "$pin:src/train.rs" | head -c 16384 > "$d/train_rs"
git show "$pin:docs/ONLINE_ADAPTATION.md" | head -c 49152 | tail -c 16384 > "$d/online_third"
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_suffix_backoff_source_transfer -- --ignored --nocapture
```

All 21 score and coverage rows repeated exactly twice.
The next useful test is a prespecified count-based blend
against hard backoff and fixed short, with development
and final evaluation slices separated.

### Do rare long matches deserve less weight?

On a byte with a long match, compare hard backoff with
an equal mixture of the short and long predictions and
a count-based mixture with long weight `n8 / (n8 + 4)`.
The fixed 2-byte lookup is the fourth arm. Both mixtures
use only the short prediction when there is no long match.
All arms read the same exact histories, reuse the same
60 KiB buffer and four-pseudocount frozen prior, and add
the byte only after scoring. The two blend rules were
fixed before the confirmation runs. The preceding three
excerpts are the development panel; the table uses three
separate byte blocks. None of the mixture weights was
fitted on either panel.

| Confirmation excerpt | Bytes | Short BPB | Hard BPB | Equal blend BPB | Count blend BPB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Model Rust, second block | 16384 | 2.68051 | 2.66054 | 2.63463 | 2.63853 |
| Training Rust, remainder | 11348 | 2.62685 | 2.60230 | 2.56636 | 2.56700 |
| Architecture, fifth block | 16384 | 2.97515 | 2.90699 | 2.92112 | 2.93635 |

Both blends lower loss versus hard backoff on the two
fresh code blocks; the equal blend saves 0.026 and 0.036
BPB. The count rule does not beat the equal blend on any
confirmation block. Hard backoff wins on the prose, and
has the highest top-1 accuracy on all three new blocks.
The development panel also favors blending for code loss
and hard backoff for prose loss.

On fresh one-match positions, equal blending saves 0.161
and 0.173 bits versus hard backoff on code; it costs
0.042 on prose. Short lookup alone also beats hard
backoff on one-match code positions, but blending improves
on both. Count alone is not a portable measure of match
reliability. These are related repository texts; 447,
57, and zero distinct 64-byte strings overlap the fit,
prior code/prose evaluation or earlier recurrent fit
regions. The training tail shares 19 such strings with
the model block. A prose-only frozen prior may matter.
No generalization or runtime-speed claim follows.

Prepare the same fit and three development inputs as
above. Add the following hash-checked confirmation inputs:

```bash
pin=a17d38074db415846aa510d093a86748a4dbce58
git show "$pin:src/model.rs" | head -c 32768 | tail -c 16384 > "$d/model_second"
git show "$pin:src/train.rs" | tail -c +16385 > "$d/train_tail"
git show "$pin:docs/ARCHITECTURE.md" | head -c 81920 | tail -c 16384 > "$d/architecture_fifth"
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_suffix_count_interpolation -- --ignored --nocapture
```

All 54 score and match-count rows repeated exactly on one
CPU; the confirmation histograms also match the linear
cache. Next, control for fit domain before interpreting
the different behavior on repeated code and prose.

### Does the frozen prior explain the blend trade-off?

Swap only the 32 KiB corpus used to fit the frozen byte
trigram. Compare the original prose prefix with the first
32 KiB of `src/frozen_probe.rs`. The Rust fit shares zero
distinct 64-byte strings with the prose fit or any of the
six evaluation excerpts. Reuse the exact pinned development
and confirmation bytes, not as new quality evidence, but
to isolate the effect of changing the prior. For each fit,
replay the same 4,096-slot cache and compare frozen, short,
hard backoff and equal blending, with identical smoothing,
observation eligibility and reset boundaries.

| Confirmation excerpt | Frozen prose BPB | Frozen Rust BPB | Blend gain with prose fit | Blend gain with Rust fit |
| --- | ---: | ---: | ---: | ---: |
| Model Rust, second block | 3.93771 | 2.91512 | +0.02591 | −0.00249 |
| Training Rust, remainder | 4.22883 | 3.36431 | +0.03594 | +0.00692 |
| Architecture, fifth block | 3.15983 | 5.23664 | −0.01413 | +0.05989 |

Gain is hard-backoff BPB minus equal-blend BPB; negative
means hard backoff is better. On all six excerpts, blending
helps more when the fit and evaluated text are from different
domains. On the three held-out excerpts, every absolute
loss is still better when the frozen prior matches the
domain. Singleton long hits show the same interaction on
the confirmation panel: switching to the Rust prior reduces
the code blend gains from 0.161/0.173 to 0.038/0.066 bits,
and changes the prose effect from a 0.042-bit penalty to
a 0.429-bit benefit. Match frequency was identical; the
prior changed the value of the same evidence.

This tests one fit per domain in one repository. It
undercuts an explanation based on file type or match count
alone, but does not establish that domain mismatch is the
only cause or that any gate generalizes. Measure how fast
a prior selector can respond without knowing the domain
before treating a matched frozen prior as a deployable
baseline. Account separately for extra prior storage.

Prepare the same inputs as for the blend comparison, then
add the new 32 KiB fit (bytes are hash-checked):

```bash
pin=fb7056f82229cc822afef9aa454b04752995ee44
git show "$pin:src/frozen_probe.rs" | head -c 32768 > "$d/fit_rust"
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_suffix_prior_domain_control -- --ignored --nocapture
```

All 60 score and singleton rows repeated exactly on one CPU.
No production code, runtime-memory measurement or model
format changed.

### Causal frozen-prior selection on mixed streams

Does adapting a mixture from past prediction losses beat choosing one
frozen prior or averaging them? This prior-only probe isolates the
selector: no suffix FIFO, recurrence, parameter updates or genre labels
enter its predictions. It reuses the two separate 32 KiB frozen fits
above. Before each target, use the sigmoid of running log odds as the
Rust-prior weight. After scoring, discount the odds with a 64-byte
half-life, add the observed log probability ratio (Rust over prose) and
clip to ±ln(99). Start at equal weight and carry context and odds across
joins. The labeled reference chooses the matching fixed prior per block;
it is not an attainable causal baseline or a bound on mixtures.

Each 16 KiB stream alternates four 4 KiB blocks. Stream A takes the first
block of each pinned slice in order: model_second, architecture_fifth,
train_tail, online_third. B takes the second block from each in reverse
order. These are disjoint byte blocks from sources already used for
earlier probes, not a fresh external confirmation corpus. All arms see
the same concatenated bytes without join resets. Each stream has three
joins, and both directions are represented across streams.

| Stream | Prose only | Rust only | Equal | Causal | Label reference |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 3.369746 | 4.145765 | 3.081303 | 2.915113 | 3.021966 |
| B | 3.631125 | 4.288449 | 3.235091 | 3.080569 | 3.198477 |

Values are bits per byte (lower is better). Causal beat equal by 0.1662
and 0.1545 BPB overall. In bytes 0–63 after joins, it beat equal by
0.0858 BPB on A but lost by 0.0525 on B. For bytes 64–255 it beat equal
by 0.3182 and 0.1254; from byte 256 onward by 0.1938 and 0.1077. Aggregate
join windows mix both transition directions; the early window is not
evidence of a universal switching latency. The labeled reference can
lose because a mixture can hedge within a source.

The repeat runs reproduced all ten score rows and both size rows
exactly on one CPU. On this Linux build the second (Rust) expert adds
at least 1,538,752 bytes: inline reference plus trigram header (265,264)
and 1,234 map entries (4 byte key plus 1,028 byte row). That excludes
allocator and tree overhead and the reference class vector. The harness
replays experts separately and stores their target probabilities, so
this is a representation estimate, not deployment peak memory or
throughput. The probe measures only log loss, not top-1 accuracy. Fixed
switch spacing, two local documents per domain, and unequal total fit
data versus single-prior arms limit generalization. The causal and equal
arms use the same fits and storage. No production or model-format
changes. Next test whether a memory-matched compact mixture retains its
advantage at less regular joins and on independent source files.

Reuse the pinned inputs from the blend and prior-source comparisons:

```bash
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_causal_prior_selector -- --ignored --nocapture
```

### Compact priors at matched fitted storage

Does the adaptive mixture still win against a single pooled prior when
both get the same storage and fit examples? Keep the 256 most frequent
two-byte contexts from the pooled fit, or 128 per expert from its own
domain fit. Resolve ties by numeric context key. Each retained context
has dense u16 byte counts plus a u16 key and total. All arms share the
same add-one pooled unigram backoff with 16 pseudocounts; unseen or
dropped contexts use only that unigram. Fit trigrams within each input
file, never across the fit boundary. The two-expert arms are equal
weight and the unchanged 64-byte causal selector from above.

Every arm uses both pinned 32 KiB training inputs. The pooled and paired
layouts each occupy 134,160 fitted bytes on the measured 64-bit build:
256 rows × 516 bytes, one boxed-slice handle and the shared unigram
array. The causal arm adds one 8-byte running log-odds value. This is
fitted representation size, not allocation overhead, fit-time peak
memory or throughput. The probe scores target log loss only.

Four new held-out source files supply two disjoint 13,568-byte streams.
Alternate the eight blocks listed in the test (512–3,072 bytes). A
reads each file forwards from byte 0 in the given block order. B uses
the reversed block order, still reading bytes forwards within each
file from byte 4,096. Each stream carries context and selector state
across joins; no labels or boundary resets enter prediction. SHA-256
pins both fits and all four inputs. None of the four 8 KiB inputs share
an exact 64-byte span with either fit, but all files come from this repo.

| Stream | Pooled | Equal mix | Causal mix |
| --- | ---: | ---: | ---: |
| A | 4.093162 | 4.322843 | 4.233551 |
| B | 3.683862 | 3.942011 | 3.849881 |

Lower is better (bits per byte). Causal weighting helped the split
models by 0.0893 and 0.0921 BPB, but the pooled model still won by
0.1404 and 0.1660 BPB versus causal. Pooling also won in both directions
within 64 bytes of a join (192–256 bytes per bin); causal was slightly
worse than equal going into Rust on B (4.3634 vs 4.3395). All 11 size
and score rows repeat exactly across two one-CPU runs.

This is a negative deployment result for this row layout and budget,
not a disproof of adaptive selection. Relative to the prior-only
comparison above, the backing distribution, storage constraints and
test sources all changed. Within this experiment we cannot assign the
pooled gain to better coverage, more samples per row or both. Keep the
pooled predictor as the baseline. A useful next diagnostic is paired
loss on contexts covered by both layouts versus only one, to see
whether a shared base with a few local corrections is worth testing.

Reuse the same two fitted inputs as above. Add fresh held-out sources
from the base commit (no corpus bytes committed):

```bash
pin=646170f04943cd933bb8fc205f699fed468e6236
git show "$pin:docs/CROSS_DOMAIN_ADAPTATION.md" | head -c 8192 > "$d/prose_cross"
git show "$pin:docs/CPU_INFERENCE.md" | head -c 8192 > "$d/prose_cpu"
git show "$pin:src/main.rs" | head -c 8192 > "$d/rust_cli"
git show "$pin:src/format.rs" | head -c 8192 > "$d/rust_format"
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_memory_matched_prior_mixture -- --ignored --nocapture
```

#### Where pooling gains its advantage

Re-score the same #128 bytes with the same fitted rows and causal
selector. For each predicted byte, log which of the pooled, prose and
Rust tables retain its two-byte context. Bin labels are retrospective
only and never affect prediction. A bin's contribution is its total
causal loss minus its total pooled loss, divided by all 13,568 bytes
in that stream. Positive values favor pooling; rows sum to the
whole-stream difference.

| Retained row(s) | A bytes | A contribution (BPB) | B bytes | B contribution (BPB) |
| --- | ---: | ---: | ---: | ---: |
| None | 4,043 | 0.0000 | 3,473 | 0.0000 |
| Rust only | 4 | -0.0008 | 3 | +0.0004 |
| Pooled only | 1,120 | +0.1298 | 999 | +0.1249 |
| Pooled and Rust | 1,162 | +0.0210 | 1,212 | +0.0421 |
| Pooled and prose | 1,990 | +0.0304 | 1,996 | +0.0283 |
| All three | 5,249 | -0.0401 | 5,885 | -0.0297 |
| Total | 13,568 | +0.1404 | 13,568 | +0.1660 |

Contexts missing from both specialists account for roughly 92% and 75%
of the net pooled advantage (pooled-only row). Where both specialists
also retain the context, causal weighting instead beats pooling by
0.1036 and 0.0684 BPB within that bin. Equal weighting loses to pooling
there on both streams (+0.0361 and +0.0593 BPB). Nothing in this analysis
labels a context by the document type. The three-way-retained bin also
differs in context frequency and class composition, so this does not
show that retaining one more row would produce the same gain everywhere.

All 12 coverage rows repeated exactly; original 11 rows match the prior
run byte for byte. This is a decomposition of the same benchmark, not
an independent replication or a test of a hybrid. Protect shared
coverage before adding specialist state. An exact sparse representation
of nonzero counts would test whether the shared rows can first be made
cheaper without changing predictions or spending more storage.

#### Exact sparse storage for the pooled prior

Keep the same 256 fitted contexts, counts and unigram smoothing. The
dense baseline stores 256 slots per context. The sparse layout stores
only the 3,504 nonzero successors on this fit, in sorted per-context
ranges. Five boxed arrays hold keys, row totals, start offsets, successor
bytes and u16 counts. It returns zero count for a missing successor and
the same shared unigram for a missing context.

Including metadata, slice handles and the unigram, fitted storage falls
from 134,160 to 14,692 bytes (89.0% less) on the measured 64-bit build.
This does not measure allocator overhead, fit-time peak memory or the
complete Synthera model. The check compares probabilities bit for bit
for all 256 successor bytes for each retained context and initial
prediction, one byte across all 65,536 context keys, and every actual
target in four previously pinned 8,192-byte source excerpts. Quality
does not change: 3.9650, 3.8635, 3.7693 and 3.8731 BPB in excerpt order.
These are individual streams with their own fresh history, not the
uneven joins used above.

| Excerpt | Dense median ns/byte (runs 1 / 2) | Sparse median ns/byte (runs 1 / 2) |
| --- | ---: | ---: |
| Cross-domain prose | 13.84 / 13.59 | 14.92 / 14.72 |
| CPU prose | 11.98 / 12.12 | 15.27 / 15.39 |
| Rust CLI | 11.46 / 11.26 | 15.19 / 15.01 |
| Rust format | 11.53 / 11.54 | 14.74 / 15.13 |

One pinned AMD EPYC 9V74 cloud CPU, Rust 1.85 release build. Warm both
paths then alternate order over 15 paired timings per excerpt, 32
passes per sample. Timings sum probabilities over precomputed context and
target pairs; they exclude context construction, logarithms and the
rest of inference. The extra binary search costs 8–33% more median
lookup time across these samples. The measured trade-off is memory
against lookup speed, not better predictions or an end-to-end speedup.

Reuse both fits and the four pinned excerpts above:

```bash
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_exact_sparse_pooled_prior -- --ignored --nocapture
```

Next compare an exact successor bitset with popcount rank against
these two layouts, holding the data, probabilities, and timed work
fixed. A few more stored bytes are worthwhile only if they cut enough
lookup time to justify retaining the packed baseline for later work.

#### Bitmap rank avoids the second binary search

For each row, replace the sorted successor-byte array with a 256-bit
presence mask. For a present successor, count the set bits before it
to find its compact u16 count. Keep the same context search, row totals,
smoothing, counts and 256 fitted contexts. Absent successors still
have zero observed count; absent contexts fall back to the same
unigram. All original bit-for-bit checks pass with the third layout,
including boundary-byte tests for the four 64-bit mask words.

Fitted storage including the unigram and headers is **19,380 bytes**,
vs 14,692 for sorted sparse and 134,160 for dense. This is 4,688 bytes
more than sorted sparse and 85.6% less than dense. Accuracy is unchanged
on the same four 8 KiB excerpts. The updated benchmark uses the command
above and measures the same probability lookup and checksum. Warm all
three arms; rotate their order over 15 rounds, 32 passes each. Both
runs use Rust 1.85 release on one pinned AMD EPYC 9V74 CPU.

| Excerpt | Dense median ns/byte (runs 1 / 2) | Sorted sparse | Bitmap rank |
| --- | ---: | ---: | ---: |
| Cross-domain prose | 15.08 / 14.68 | 16.36 / 16.14 | 12.53 / 12.23 |
| CPU prose | 12.93 / 13.83 | 16.25 / 17.10 | 12.53 / 13.75 |
| Rust CLI | 12.77 / 14.71 | 16.40 / 17.11 | 12.17 / 12.61 |
| Rust format | 14.79 / 14.62 | 15.98 / 15.52 | 12.29 / 11.76 |

Bitmap rank cuts median lookup time by 19.6–26.3% against sorted sparse
in these matched runs. Medians are also lower than dense, but some
differences are small and timing ranges overlap. This supports the
bitmap layout as a speed-and-storage baseline on this CPU, not a
portable throughput claim. Sorted sparse is still smaller. Input
construction, allocator overhead and the rest of inference are not
measured. No production code or model-format changes.

Next hold the pooled contexts fixed and test whether a small budget
is better spent on adaptive corrections for those contexts or more
pooled contexts. Use held-out files not used to select the correction
rows, and keep the base, fit examples and incremental byte limit
matched. The layout result alone does not establish an adaptation gain.

### Spending 4 KiB on frozen coverage or local learning

Start with the same 256-context bitmap prior (19,380 fitted bytes).
Give each alternative at most 4,096 more bytes. Expanded coverage takes
the next 76 contexts by pooled fit frequency under the same layout
(4,046 extra bytes, with 50 unused). Online correction retains the
same base rows and uses 128 direct-mapped exact-key slots (4,096
bytes). A slot stores the last 28 observed successors for its current
two-byte context; a collision replaces the previous slot. If the base
retains that context, score with the slot counts plus 16 pseudocounts
from the frozen distribution, then update the slot. Otherwise leave
the base unchanged. No source label, boundary reset, or future byte is
used. The slot has no global age expiry.

Both use the same two fitted input files. Four fresh source paths supply
two disjoint 6,912-byte streams: 4 KiB pinned prefixes each from README,
research notes, Rust networking and corpus code. Uneven 256–1,536-byte
blocks alternate prose and Rust. A uses the first 2 KiB region from
each input; B reverses block order and uses the second 2 KiB region.
There is no exact 64-byte span shared between any of the four inputs
and either fit, though all are from this repository.

| Stream | 256 frozen rows | 332 frozen rows | 256 rows + online |
| --- | ---: | ---: | ---: |
| A | 4.371986 | 4.312876 | 4.181186 |
| B | 4.236538 | 4.160475 | 4.042787 |

Online improves on expanded by 0.1317 and 0.1177 BPB overall. The
first 64 bytes after joins are mixed: online is better in both pooled
direction bins of A and worse in both of B. These windows have only
192–256 bytes pooled over joins, so this is not a claim about typical
switch lag. All 31 size and score rows are identical across two runs.

Median scoring time versus expanded coverage was 9–22% longer for
online in the four matched panel/run comparisons (online 25.59–28.44
ns/byte; expanded 21.48–24.15). Rust 1.85 release, one pinned AMD EPYC
9V74, nine rotating rounds with 16 passes each, after correctness runs.
Timing includes history, scoring, local updates and per-bin accounting,
not an end-to-end model benchmark. Fitted/deployed state excludes
allocator overhead, corpus, traces and fit intermediates. This favors
a tiny exact-key online correction on these streams, not a change to
the production model. Next validate on additional source files and
check whether gains survive brief switches without relying on stale
slot evidence.

Reuse the two pinned fits and prepare the four source prefixes:

```bash
pin=2ecd031dbbc195ddac7a866c2004a45d711bc234
git show "$pin:README.md" | head -c 4096 > "$d/readme"
git show "$pin:docs/RESEARCH.md" | head -c 4096 > "$d/research"
git show "$pin:src/net.rs" | head -c 4096 > "$d/net"
git show "$pin:src/corpus.rs" | head -c 4096 > "$d/corpus"
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_ranked_prior_online_budget -- --ignored --nocapture
```

#### Online correction through shorter switches

Keep the three recipes above fixed and score two new, disjoint
3,072-byte panels from unused repository source paths. Each panel uses
768 bytes per input and arranges them into either 96- or 384-byte
alternating prose/Rust blocks. Within a panel the two schedules use
exactly the same bytes per source in their original order. They differ
in joins and in when those bytes arrive. No prediction reset is made
at joins. Both fit inputs and the 4 KiB ceiling are unchanged.

| Panel / block bytes | 256 frozen rows | 332 frozen rows | 256 rows + online |
| --- | ---: | ---: | ---: |
| A / 96 | 4.610091 | 4.556768 | 4.498858 |
| A / 384 | 4.577567 | 4.523665 | 4.452818 |
| B / 96 | 4.119742 | 4.056536 | 4.054924 |
| B / 384 | 4.090571 | 4.027720 | 3.997281 |

Online still lowers loss, but versus expanded coverage the lead
narrows from 0.0708 to 0.0579 BPB on A and from 0.0304 to 0.0016
on B at faster switches. In the first 64 bytes after joins the online
arm loses to expansion in three of eight direction/panel/schedule
bins. B loses going into Rust on both schedules. No general transition
advantage from two short same-repository panels.

The audit tags early matches by whether the slot was last updated
before or within the current block. That metadata never enters scoring
and the last update does not describe every count in the slot. Slots
last updated before the current block contribute less loss than the
256-row frozen base in seven of the eight bins; the exception is
B entering Rust with 384-byte blocks (+0.0301 BPB over that whole
early bin). Within-block matches also hurt in that exception. These
are contributions, not a test of expiring slots, and an unrestricted
expiry rule is not supported by this audit alone.

All 44 diagnostic rows repeated exactly on one CPU. The earlier 31
size/score rows still match #132 byte for byte. Diagnostics add no
inference state; no new timing claim or model-format changes. Next
compare spending part of the same 4 KiB on broader frozen coverage
and part on online correction, rather than dropping either one.

Reuse the two fitted inputs and add fresh pinned excerpts:

```bash
pin=2dbc65dda5421bb28667d7fba0766299f32b1a39
git show "$pin:data/README.md" | head -c 1536 > "$d/data_notes"
git show "$pin:SECURITY.md" | head -c 1536 > "$d/security_notes"
git show "$pin:examples/byte_bigram.rs" | head -c 1536 > "$d/byte_example"
git show "$pin:src/native/app.rs" | head -c 1536 > "$d/studio_app"
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_ranked_prior_switch_diagnostic -- --ignored --nocapture
```

### Split the extra 4 KiB between coverage and correction

Allocate a fixed 2,048 bytes to each use before scoring. The frozen
half adds 39 ranked contexts (295 total), including keys, totals,
offsets, masks and counts. The online half holds 64 exact-key 32-byte
slots, indexed by the high six bits of the same multiplicative hash.
Only the original 256 rows can update a slot. A high bit in the
existing row offset tags the 39 frozen-only rows, so no parallel
membership table is needed. Their fitted probabilities match the
332-row arm for all targets. The split uses exactly 4,096 extra bytes
(23,476 total fitted + mutable bytes on this host, not peak memory).
The full frozen and online arms use 4,046 and 4,096 extra bytes,
respectively. Pseudo-counts, ring length and score-before-update
ordering are unchanged.

Run the three earlier controls and the new arm on the same two
6,912-byte uneven streams and the same 3,072-byte panels at 96- and
384-byte switches. Do not reset at joins or supply source labels.
These are paired comparisons on reused fixtures, not an independent
replication.

| Stream | Base | Full frozen | Full online | Half split |
| --- | ---: | ---: | ---: | ---: |
| Uneven A | 4.371986 | 4.312876 | 4.181186 | 4.198762 |
| Uneven B | 4.236538 | 4.160475 | 4.042787 | 4.041312 |
| Switch A / 96 | 4.610091 | 4.556768 | 4.498858 | 4.518707 |
| Switch A / 384 | 4.577567 | 4.523665 | 4.452818 | 4.466541 |
| Switch B / 96 | 4.119742 | 4.056536 | 4.054924 | 4.041784 |
| Switch B / 384 | 4.090571 | 4.027720 | 3.997281 | 3.983337 |

The split beat full frozen on all six schedules, but no allocation
won everywhere. Compared with full online, the split lost on all A
schedules by 0.014–0.020 BPB, gained 0.013–0.014 BPB on B switches,
and was nearly tied on uneven B (0.0015 BPB lower). In the first 64
bytes after joins it beat both alternatives in four of 12 bins.
These outcomes do not establish that one split or switch rate
generalizes. The 31 new size/score rows repeat exactly, and all 75
earlier size, score and audit rows are unchanged. No new timing or
production-model claim.

Use the pinned excerpts from the two sections above in one directory:

```bash
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_ranked_prior_online_budget -- --ignored --nocapture
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_ranked_prior_switch_diagnostic -- --ignored --nocapture
```

Next freeze these allocations and evaluate them on new, disjoint prose
and Rust excerpts before picking a default or tuning the split.

### Check the fixed allocation on fresh content

Freeze the base, full frozen, full online and half split exactly as above;
reuse both fits. Select four fresh 1,536-byte excerpts before scoring:
the engineering contract, a later README slice, a calibration example
and integration tests. The README is a previously used path, but this
slice is beyond the earlier 8,192-byte prefix. It starts at the first
64-byte-aligned offset at or beyond 8,192 that passes the literal
overlap check. None of the four excerpts shares an exact 64-byte window
with either fit, the preceding allocation/switch stimuli, or another
new excerpt. This does not rule out smaller repeats or in-repo style
overlap. Keep the same panel ordering, block lengths and no-reset rule.
Each panel uses half of every excerpt; its two schedules reuse those bytes.

| New panel / block bytes | Base | Full frozen | Full online | Half split |
| --- | ---: | ---: | ---: | ---: |
| A / 96 | 4.313339 | 4.216551 | 4.267454 | 4.243104 |
| A / 384 | 4.285179 | 4.187770 | 4.236448 | 4.204872 |
| B / 96 | 3.765905 | 3.660035 | 3.731646 | 3.690701 |
| B / 384 | 3.723606 | 3.615965 | 3.664847 | 3.624719 |

Unlike all six prior schedules, full frozen coverage wins all four
new schedules overall. It beats the split by 0.009–0.031 BPB. The
split still beats full online in all four overall. In the first 64
bytes after joins, full frozen wins seven of eight bins: the split
wins entering prose on A / 384. Both panels show the overall reversal
at both rates. The new results establish sensitivity to excerpt choice,
not a general frozen advantage, because they still use only four paths
from the same repository. No timing or production-model claim. The 20
new rows repeat exactly; all 106 earlier size, score and audit rows
remain unchanged.

Next compare the loss contributions on common learner-eligible contexts
against contexts covered only by expansion to see what drives the
reversal, rather than tuning the split to these same four paths.

Use the original two fitted inputs, with these additional excerpts:

```bash
pin=e8362ce3a9163637846909d43c7b9783ed99f7d9
git show "$pin:AGENTS.md" | head -c 1536 > "$d/transfer_agents"
git show "$pin:README.md" | tail -c +8705 | head -c 1536 > "$d/transfer_readme_tail"
git show "$pin:examples/calibrate_bytes.rs" | head -c 1536 > "$d/transfer_calibrate"
git show "$pin:tests/integration.rs" | head -c 1536 > "$d/transfer_tests"
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_ranked_prior_allocation_transfer -- --ignored --nocapture
```

### Attribute the allocation reversal by context coverage

Replay the ten existing schedules with all four arms unchanged. Partition
each byte by its preceding two bytes: one of the original 256 rows, one
of 39 extra rows shared by frozen expansion and the split, one of the
37 rows exclusive to full expansion, or no fitted row. Split the first
category again by pre-update exact-key hits in the two correction caches.
Classification and loss accumulation are outside prediction. Contributions
are loss saved versus base, divided by all bytes in the bin, so groups
sum to overall or first-64 scores. The test checks the sum against each
arm and checks equal predictions wherever the paths are identical.

For full frozen versus the split, the shared 39 rows cancel exactly.
The comparison is the gain from the 37 exclusive rows minus the gain
from online correction with 64 slots:

| Matched streams (range over schedules) | Exclusive rows | 64-slot correction | Frozen minus split advantage |
| --- | ---: | ---: | ---: |
| Earlier uneven | 0.020–0.026 | 0.135–0.145 | −0.119 to −0.114 |
| Earlier switches | 0.017–0.023 | 0.032–0.080 | −0.057 to −0.015 |
| Fresh switches | 0.050–0.061 | 0.019–0.043 | +0.009 to +0.031 |

Values are bits per byte. Full frozen won on fresh inputs for two reasons:
its exclusive rows saved more, and local correction saved less than on
earlier switches, despite base rows being reached more often (70.6–76.5%
of bytes versus 67.8–70.4%). The exclusive rows fired on just 68–69 of
3,072 bytes on each fresh schedule. In the one fresh early bin the split
won (A / 384 into prose), the correction saved 0.063 BPB versus 0.017
from exclusive rows. The broader frozen advantage was not uniform within
a stream.

Full online had 355–372 hits per fresh schedule where the split missed
and saved only 0.003–0.014 BPB on those events. The split never hit when
full online missed: both see the same eligible updates, and each 64-slot
hash bucket combines two 128-slot buckets. The relatively small gain on
the extra hits is not evidence that collisions alone explain the fresh
reversal. On shared hits, the stored histories can also differ. The
result is a paired accounting of these fixtures, not a mechanism claim
about arbitrary input, cache associativity or the production model.

All 350 new audit rows repeated exactly; all 126 earlier non-timing rows
are unchanged. Use the prior pinned fixtures in one directory:

```bash
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_ranked_prior_ -- --ignored --nocapture --test-threads=1
```

Next hold the split at 39 added frozen rows and 64 correction slots, but
test one two-way placement policy with no extra storage, to distinguish
collision sensitivity from lower value even when a context matches.

### Two-way placement for the same 64 online slots

Keep the same 295 fitted rows, original 256 learner-eligible contexts,
2,048-byte cache, 28-observation rings and 16 fixed pseudo-counts.
Compare 64 direct-mapped buckets with 32 two-way buckets keyed by the
upper five bits of the same hash. The first slot in each pair is most
recently used. Score from the exact key before observing the byte, then
move a matching slot to the front or replace the least recent one.
Order is encoded by slot position; the fitted plus mutable increment
remains 4,096 bytes for both arms, excluding the test audit. Unit test
covers a cold key zero, three keys colliding, promotion and eviction.

| Schedule | Direct hits | Two-way hits | Direct BPB | Two-way BPB |
| --- | ---: | ---: | ---: | ---: |
| Uneven A | 2,325 | 2,509 | 4.198762 | 4.157046 |
| Uneven B | 2,250 | 2,560 | 4.041312 | 3.999933 |
| Earlier A / 96 | 905 | 1,000 | 4.518707 | 4.510991 |
| Earlier A / 384 | 956 | 1,103 | 4.466541 | 4.438406 |
| Earlier B / 96 | 972 | 1,036 | 4.041784 | 4.047232 |
| Earlier B / 384 | 1,024 | 1,138 | 3.983337 | 3.964886 |
| Fresh A / 96 | 867 | 958 | 4.243104 | 4.246118 |
| Fresh A / 384 | 934 | 1,056 | 4.204872 | 4.210635 |
| Fresh B / 96 | 971 | 1,050 | 3.690701 | 3.688995 |
| Fresh B / 384 | 1,081 | 1,166 | 3.624719 | 3.615692 |

Two-way placement raises overall exact-hit counts on all ten schedules
but lowers loss on seven. Both uneven streams gain about 0.041 BPB.
On fresh fixtures, the two-way split beats full frozen only on B / 384
and only by about 0.00027 BPB. Early after joins it raises hits in 19
of 20 direction bins but lowers loss in just six. In 13 bins, more
hits accompany higher loss. Matching a key is therefore not a
substitute for measuring the value of its stored counts; placement
changes retained histories, not just whether the cache hits.

The 50 new rows repeat exactly and all 476 earlier non-timing rows
match. Use the preceding pinned inputs and command; select
`CACHE_PLACEMENT` rows. This is a paired reuse of the same fixtures,
not independent replication or a throughput measurement. The second
key check and slot moves may cost CPU; no production change. Next
compare one predeclared stronger fixed-prior weight against 16 at both
placements to test whether it reduces early loss without changing
which keys survive.

### Double the frozen weight without changing the cache

Compare the original 16 frozen pseudo-counts with one predeclared
alternative, 32, in both the direct and two-way half-split arms.
Probability on a hit is `(local successor count + k × fitted
probability) / (local observation count + k)`. At a full 28-byte
ring, this lowers the local share from 64% to 47%. The fitted rows,
slot count, replacement, update timing and 4,096-byte increment are
unchanged; each placement has the exact same pre-update touch/hit
trace at both weights. On a miss the probability remains frozen.
The unit test checks the stronger formula and probability mass.

| Schedules | Direct: overall BPB increase | Two-way: overall BPB increase | Early bins helped, direct / two-way |
| --- | ---: | ---: | ---: |
| Earlier uneven (2) | 0.023–0.025 | 0.028–0.031 | 2/4 / 3/4 |
| Earlier switches (4) | 0.003–0.016 | 0.001–0.019 | 3/8 / 4/8 |
| Fresh switches (4) | 0.002–0.007 | 0.002–0.008 | 3/8 / 3/8 |

Doubling the fixed weight raised overall loss on every schedule at
each placement (20/20 comparisons). It lowered loss in only 8/20
direct and 10/20 two-way first-64 directional bins. The stronger
weight also erased the two-way arm's narrow advantage over full
frozen on fresh B / 384. These are paired results on the same
excerpts, not a search for the best weight. They reject 32 as a
blanket improvement in this test, not all more cautious updates.

The 50 new `CACHE_WEIGHT` rows repeated exactly and all 526 earlier
non-timing rows matched. Reuse the pinned inputs and command above.
Do not change the production model. Next, qualify an independent
held-out source or audit whether specific pre-existing history
states, rather than an entire switch bin, predict when extra
shrinkage helps; do not select another constant from these same
aggregate results.

### Where stronger frozen weighting helps or hurts

Do not fit another weight. Replay the same 16-vs-32 comparisons and
stratify each pre-update hit by occupancy (1–7, 8–27, or 28 retained
observations) and whether its exact key was last observed within 64
elapsed bytes. These cuts are fixed before scoring; 64 matches the
existing switch window, but age measures time since the key's previous
touch, not time since a source switch or the age of every count.
Neither age nor occupancy bin is used to select weights during scoring.
The test confirms identical occupancy traces for both weights, no
difference on misses, and exact hit counts plus a reconciled loss sum
in each original scoring bin.

The largest consistent penalty was on recent, lightly populated hits.
For those within 64 bytes with 1–7 observations, 32 increased pooled
loss in all ten schedules at both layouts. Recent full rings gave the
opposite tendency with far less support:

| Schedules | Direct: recent 1–7 | Two-way: recent 1–7 | Direct: recent full | Two-way: recent full |
| --- | ---: | ---: | ---: | ---: |
| Earlier uneven | +0.0724 (2,427) | +0.0819 (2,559) | −0.0214 (51) | −0.0409 (199) |
| Earlier switches | +0.0477 (2,077) | +0.0538 (2,254) | −0.0224 (123) | −0.0146 (260) |
| Fresh switches | +0.0289 (2,255) | +0.0299 (2,488) | −0.0369 (35) | −0.0378 (71) |

Table gives loss at 32 minus loss at 16, in bits per matching event
with event count in parentheses. These are descriptive pools; different
schedules can repeat the same excerpt. Recent full rings favored 32
overall in six of seven populated direct schedules and six of eight
two-way schedules. For older 1–7-hit histories, effects pooled by
schedule family range from −0.0013 to +0.1091 bits per matching event.
Even in the first 64 post-join bytes, the recent 1–7 group pooled
worse for each family and layout despite both signs in individual bins.
A blanket “old hits need more shrinkage” rule is not supported. The
full-ring result is a candidate for independent confirmation, not
proof of miscalibration or a validated adaptive weight.

All 600 `WEIGHT_HISTORY` rows repeated exactly; all 576 previous
non-timing rows matched. Each raw row uses the entire bin as
denominator so contributions add to the original BPB delta.
Reuse the pinned inputs and previous command. No mutable inference
state or production change. Before making a history-dependent choice,
evaluate a frozen rule on a new source with enough full-ring hits.

### A full ring is not enough to choose a weight

Use an exact, synthetic control before selecting an occupancy rule.
One resident key has a full 28-observation cache with binary successors
and a frozen probability of 0.5. Compare existing weights 16 and 32,
which isolates the only point where a full-ring-only policy would
differ from fixed 16. Evaluate two stationary distributions (true
probability 0.5 or 0.875) and switches between them. For each switch,
let 0, 7, 14 or 28 new observations replace old ones. There are no
collisions, evictions, source labels or fitted data in this control.

Enumerate the product of two binomial count distributions for the old
and new observations. For every possible resulting successor count,
call the same slot predictor as the benchmark and score the next
outcome under its true distribution. The true probabilities are used
only to compute expected loss, never by prediction. This is conditional
log loss in bits per successor, not corpus BPB:

| True regime | 32 minus 16 at 0 | At 7 | At 14 | At 28 |
| --- | ---: | ---: | ---: | ---: |
| Stationary 0.5 | −0.00499 | −0.00499 | −0.00499 | −0.00499 |
| Stationary 0.875 | +0.07241 | +0.07241 | +0.07241 | +0.07241 |
| 0.5 → 0.875 | −0.00499 | +0.02649 | +0.04944 | +0.07241 |
| 0.875 → 0.5 | −0.09798 | −0.05245 | −0.02447 | −0.00499 |

Negative favors 32. Stronger shrinkage helps when the frozen estimate
is calibrated or old observations pull in the wrong direction after a
return. It hurts once the local history carries useful evidence of a
persistent departure from the frozen estimate. The ring is full in
every cell, so fullness cannot distinguish the cases. This supplies
a counterexample to blanket full-ring weighting, not an estimate of
how frequently either effect occurs in real prose or code. No policy,
production score, or storage layout changed.

Reproduce with `cargo test --release --locked --lib
saturated_prior_weight -- --nocapture`. All 16 control rows repeated
exactly and all 1,176 pinned prior rows matched the unmodified base.
Next require a fresh natural holdout to judge how frequent these
regimes are; do not fit a new gate to this synthetic control.

### When counts hide which way the stream switched

Pair the 14-observation switch cases from the previous control: the old and
new halves are IID Bernoulli with probabilities 0.5 and 0.875, in opposite
order and with equal prior odds. Both worlds have the same total-count
distribution. A selector that sees only occupancy and the total successor
count cannot tell which world it is in, even with perfect calibration on this
mixture. It can still choose whichever of weights 16 and 32 has lower expected
loss for the observed count.

Exact binomial enumeration compares selection with different information.
Both predictors still use all 28 observations; only the selection information
changes. Selection is scored before the next outcome and only between these
two existing weights. All values are expected bits per binary successor:

| Information available to choose the weight | Loss |
| --- | ---: |
| Always 16 | 0.918181 |
| Always 32 | 0.930667 |
| Best choice for each total count | 0.917929 |
| Best choice for each pair of chronological half-counts | 0.906391 |
| Known switch direction, one weight per world | 0.905946 |

The two chronological counts lower loss by 0.011538 versus the best
total-count rule under this deliberately symmetric mixture. The selector
is given the midpoint and the two data-generating regimes; neither is known
on general text. This is an information bound, not a trained cache policy,
throughput result, or evidence that chronological selection improves natural
held-out data. It motivates testing whether recency adds predictive information
at fixed memory on an independent holdout, without fitting a gate here.
Reproduce with `cargo test --release --locked --lib
chronological_halves_bound -- --nocapture`.

### A ceiling for changing the weight only at full cache hits

The chronological control shows that order can matter at one full key.
To see whether that is large enough to matter across a stream, replay the
existing uneven, switch and transfer fixtures. Compare weights 16 and 32
on the same cache history with the same 64 slots. At a full hit, let a
hindsight calculation pick whichever weight gives the *observed next byte*
the higher probability. Elsewhere keep weight 16. Sum only the avoided
loss and divide by all scored bytes in the stream.

This uses the answer and is not a predictor. It bounds the gain available
to any rule restricted to using weight 16 or 32 only at full hits (or mixing
those two predictions at those hits), with everything else unchanged.
Whole-stream results across both layouts:

| Fixture family | Comparisons | No full hits | Maximum full-hit share | Largest possible gain (BPB) |
| --- | ---: | ---: | ---: | ---: |
| Uneven | 4 | 0 | 2.26% | 0.001765 |
| Short switches | 8 | 3 | 6.22% | 0.002094 |
| Transfer | 8 | 2 | 1.92% | 0.000928 |

On transfer the fixed frozen expansion beat the weight-16 split cache
in seven of eight whole-stream comparisons. Even hindsight did not change
any of those seven outcomes. The eighth already favored the two-way cache.
One transfer scope (not the whole stream) did change ordering under the
bound. The result confines the proposal: even a perfect full-hit-only
choice between these weights could do little on these pinned streams.
It says nothing about other weights, changing cache admission or history
length, or independent text where full hits might be more common.

Reproduce using the pinned inputs above:

```sh
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_ranked_prior_ -- --ignored --nocapture --test-threads=1 \
  | grep -o 'FULL_WEIGHT_BOUND.*' | sort
```

All 100 scope rows repeated exactly, and all 1,176 existing pinned rows
matched byte-for-byte. No production change. Measure full-hit incidence on
independent data before spending compute fitting a chronology-based gate.

### Delaying cache admission does not make every extra hit useful

Compare three direct-mapped caches using the same frozen rows, weight 16,
64 buckets, and 32 bytes per bucket (2,048 adaptive bytes). The original
inserts on the first eligible observation and keeps 28 successors. A
matched control inserts immediately but keeps 26. The delayed variant
uses the two reclaimed bytes for an exact pending key and one unused
cursor bit to mark it valid. Empty buckets fill immediately. Occupied
buckets preserve the resident until the same pending key misses again
without a different nonresident key intervening. Resident hits do not
clear the pending key. No successor from a rejected miss enters the ring.

On the ten existing pinned streams, delayed admission increased hits in
eight, but beat the matched immediate control in only five. Its loss
change ranged from −0.021318 to +0.007640 BPB. Shortening the ring alone
changed loss by at most 0.000162 BPB and never changed hit counts. On
transfer panel 0 with 384-byte blocks, admission gained 37 hits but made
loss 0.007640 BPB worse. The existing same-budget two-way layout still
beat the delayed variant on seven of ten streams.

These are paired comparisons on reused excerpts, not independent text
or throughput results. An extra hit can carry a poorer estimate of the
next byte, and preserving or delaying a key changes which evidence is
available. Optimize held-out loss rather than hit rate. No production
layout or prediction policy changed.

```sh
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_ranked_prior_ -- --ignored --nocapture --test-threads=1 \
  | grep -o 'CACHE_ADMISSION.*' | sort
```

All ten rows repeated exactly, and all 1,276 earlier score/size/audit
rows matched. A separate regression test covers exact pending key zero,
resident protection, admission on a repeat miss, wrap, and equal size.

### Transfer beyond the repository: four legal documents

Keep the original frozen fit (32 KiB of Synthera prose and 32 KiB of Rust)
unchanged. Score 4,096 bytes each from the installed Apache 2.0, Artistic,
GFDL 1.3, and MPL 2.0 license files, in native order with a fresh cache
for each document. The SHA-256 digests are pinned in the test. No exact
64-byte window from these excerpts appears in either fit input. This is
a narrow external-domain check, not a general natural-language benchmark
or a guarantee against shorter or paraphrased overlap. No corpus contents
were added to Git or fetched over the network.

BPB, lower is better. Frozen and online use the original roughly 4 KiB
extra budget comparison (4,046 and 4,096 bytes). The two-way split keeps
the fixed/online split from the earlier study:

| Document | Base frozen | Expanded frozen | Full online | Two-way split |
| --- | ---: | ---: | ---: | ---: |
| Apache 2.0 | 3.800938 | 3.764668 | 3.539158 | 3.642783 |
| Artistic | 3.740400 | 3.686092 | 3.556175 | 3.594805 |
| GFDL 1.3 | 4.058489 | 4.016821 | 3.848065 | 3.926204 |
| MPL 2.0 | 4.038493 | 3.993028 | 3.739614 | 3.843651 |

The full online allocation beats the fixed expansion by 0.130–0.253 BPB
here, opposite to the earlier same-repository transfer fixtures. Deferred
admission improves over the matched immediate 26-byte control in all four
documents, but beats the same-budget two-way split in only two. For the
direct and two-way splits, even the full-hit hindsight ceiling on
changing weight 16 to 32 reaches at most 0.003016 BPB. Budget allocation
looks more consequential than tuning that weight on these excerpts.
Keep the model unchanged pending more independent domains and cost
measurements for the online arm.

Reproduce with the previously pinned fit files in `$d` and local copies
of the named texts. This exact test rejects differently formatted copies:

```sh
for f in Apache-2.0 Artistic GFDL-1.3 MPL-2.0; do
  head -c 4096 "/usr/share/common-licenses/$f" > "$d/legal-$f"
done
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_legal_prior_transfer -- --ignored --nocapture --test-threads=1
```

All four score rows repeated exactly. All 1,286 previous pinned result
rows remained identical. No production change or throughput claim.

### External source code: online gain grows after a cold start

Keep the same fit and budget as in the legal-text test. Score bytes
4,096–8,191 from four locally installed CPython 3.12 standard-library
modules, with a cold cache at each start. Pin the actual excerpt bytes
and reject exact 64-byte windows shared with the original fit. No source
was downloaded or added to Git. This is a separate external domain, but
four modules from one standard library are not independent collections.

| Module | Base BPB | Expanded frozen BPB | Full online BPB | Frozen minus online, first 512 bytes | Frozen minus online, remaining 3,584 |
| --- | ---: | ---: | ---: | ---: | ---: |
| calendar | 4.349800 | 4.330288 | 3.743401 | +0.432508 | +0.608941 |
| difflib | 3.766531 | 3.727675 | 3.543085 | −0.004658 | +0.211625 |
| statistics | 4.190430 | 4.131939 | 3.924379 | +0.042299 | +0.231168 |
| textwrap | 3.775048 | 3.745826 | 3.430270 | +0.094694 | +0.347108 |

Full online lowers whole-excerpt loss by 0.185–0.587 BPB versus fixed
expansion. The difference is larger after the first 512 bytes in all four
excerpts. The additional frozen rows cover 2.54–5.42% of whole-stream
positions; full online has a resident context hit at 49.63–55.64%. Those
rates describe opportunities, not equivalent mechanisms or sufficient
explanations. Changes in text composition across the fixed boundary
mean this is not an isolated causal estimate of warm-up. A matched
reset at the *same* later positions could distinguish those effects.

Reproduce with the two pinned original fit files and the installed Python
library whose exact slice hashes match the test:

```sh
p=$(python3 -c 'import sysconfig; print(sysconfig.get_path("stdlib"))')
for f in calendar difflib statistics textwrap; do
  dd if="$p/$f.py" of="$d/python-$f" bs=4096 skip=1 count=1 status=none
done
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_python_prior_transfer -- --ignored --nocapture --test-threads=1
```

All 12 phase rows repeat exactly; 1,286 earlier score/size/audit rows and
the four legal-transfer rows are unchanged. No production or throughput claim.

### Matched reset: carryover helps, but the cache rebuilds its lead

On the same four Python slices, clear only the 4,096-byte online
cache just before byte index 512. Carry and reset score identical
positions with identical two-byte context, frozen fit, k=16, and
predict-before-observe order. Verify identical pre-reset predictions,
identical frozen probabilities throughout, and a frozen-only prediction
on the reset byte. The 4,046-byte fixed expansion never adapts.

| Module | Reset penalty, first 128 | Next 384 | Final 3,072 | All post-reset | Fixed minus reset online, all post-reset |
| --- | ---: | ---: | ---: | ---: | ---: |
| calendar | +0.228135 | +0.233574 | +0.020678 | +0.050897 | +0.558044 |
| difflib | +0.153959 | +0.019132 | +0.009722 | +0.015881 | +0.195744 |
| statistics | +0.037036 | +0.048568 | +0.005835 | +0.011528 | +0.219641 |
| textwrap | +0.119831 | +0.010489 | +0.006045 | +0.010585 | +0.336523 |

All values are bits per byte; a positive reset penalty means retaining
history helped. Resetting cost 0.037–0.228 BPB over the first 128 bytes
and only 0.006–0.021 BPB over the final 3,072. It removed about 3–8%
of the full post-boundary online lead over fixed expansion. Reset
online still beat fixed expansion over all 3,584 matched bytes in all
four excerpts, although fixed won the first 128 in two. This isolates
the effect of carrying state across one boundary, not how much of the
earlier warm-up difference was due to text composition. It does not
show that all reset boundaries are harmless or that online is faster.

Use the same pinned inputs as above:

```sh
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_python_matched_reset -- --ignored --nocapture --test-threads=1
```

All 16 matched rows repeat exactly; the original 12 Python, four legal,
and 1,286 earlier audit rows are unchanged. No production change.

### External prior: loss versus CPU scoring cost

Measure the fixed expansion (4,046 incremental bytes) versus the
full online cache (4,096 bytes) on the same eight pinned 4 KiB legal
and Python excerpts. The unchanged loss columns confirm the timing
harness is scoring the same predictions. On one pinned Linux x86-64
AMD EPYC 9V74 CPU, build with Rust 1.85.0 in release mode. Do one
untimed pass per arm, then nine paired rounds of 64 passes per arm
in alternating order. Each pass starts with empty online state.
The measurements include cache initialization, scoring, updating and
bin accounting, but exclude file I/O, fit and elapsed time between
arms. The deltas below use the median of paired wall-time ratios,
not the ratio of independent medians.

| Excerpt | Online BPB gain | Fixed ns/byte (median, runs 1 / 2) | Online ns/byte (median, runs 1 / 2) | Extra online time (runs 1 / 2) |
| --- | ---: | ---: | ---: | ---: |
| Apache-2.0 | 0.2255 | 22.46 / 25.49 | 26.43 / 27.35 | +18.1% / +8.1% |
| Artistic | 0.1299 | 22.46 / 25.56 | 26.16 / 27.34 | +17.4% / +8.8% |
| GFDL-1.3 | 0.1688 | 26.53 / 24.59 | 29.06 / 26.99 | +16.0% / +10.0% |
| MPL-2.0 | 0.2534 | 26.45 / 23.68 | 28.06 / 26.09 | +6.8% / +9.4% |
| calendar | 0.5869 | 22.83 / 21.21 | 25.30 / 26.29 | +12.8% / +23.6% |
| difflib | 0.1846 | 24.05 / 24.20 | 27.42 / 27.50 | +11.2% / +16.7% |
| statistics | 0.2076 | 24.76 / 22.41 | 26.64 / 25.37 | +2.3% / +15.1% |
| textwrap | 0.3156 | 22.57 / 21.87 | 25.69 / 26.91 | +19.1% / +22.1% |

Every excerpt's paired median is slower with online in both runs:
2.3–23.5% more scoring time for 0.130–0.587 BPB lower loss. Individual
rounds varied and sometimes favored online, so this is evidence of a
tradeoff on this host, not a stable per-file latency estimate. It does
not measure generation, training, end-to-end latency, peak RSS,
different hardware or wider-domain quality. The comparisons describe
incremental payloads, not allocator or process footprints.

Reproduce using the original fit and eight already pinned excerpts:

```sh
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_prior_timing -- --ignored --nocapture --test-threads=1
```

Pin the command to one permitted logical CPU for comparable timing and
repeat independently. Timing has no pass threshold. Eight new score
rows and the earlier 1,318 deterministic rows are unchanged across
timing runs or versus the prior fixtures, as applicable. No production
change.

### Longer package descriptions: sustained online gain with periodic resets

Use the first 32,768 body bytes from each of eight installed package
descriptions, not their metadata headers. Unlike the earlier Python
code excerpts, these are author-supplied prose, examples and markup
from separate projects, but they are still a curated Python ecosystem
cohort. No download or fitting on the descriptions. None shares a
64-byte window with either frozen fit; one all-hyphen window is shared
between two descriptions. Shorter or near-duplicate passages are not
ruled out.

Compare 4,046 B of fixed expansion against a 4,096 B online cache.
Start cold for every description; compare retaining the cache against
clearing only its slots every 4,096 bytes. All arms score identical
bytes in the same order, with the two-byte context carried through
each reset. Both online arms predict before observing and use the
same k=16 rule. The test verifies identical frozen probabilities, exact
online agreement before the first boundary, and base-only probability
on each reset byte.

| Package (installed version) | Fixed BPB | Online BPB | Periodic reset BPB |
| --- | ---: | ---: | ---: |
| charset-normalizer 3.5.3 | 4.432978 | 4.209299 | 4.235075 |
| fonttools 4.61.1 | 4.964676 | 4.583085 | 4.616724 |
| more-itertools 11.2.1 | 2.967419 | 2.221985 | 2.297774 |
| pdfplumber 0.11.9 | 4.474622 | 4.156397 | 4.184891 |
| pydantic 2.13.4 | 5.278311 | 4.513319 | 4.568988 |
| pypdfium2 5.13.0 | 4.575467 | 4.407679 | 4.432918 |
| svgelements 1.9.6 | 4.835164 | 4.471017 | 4.506530 |
| yarl 1.25.1 | 5.024517 | 4.581481 | 4.628184 |

Online reduces whole-description loss by 0.168–0.765 BPB in all
eight. Resetting seven times costs 0.025–0.076 BPB when averaged
over the whole description, retaining 85–93% of the loss gain over
fixed expansion. Both online arms beat fixed in all 32 disjoint
description/position bins. Repeated resets support a local adaptation
advantage in this cohort; the saved state still has a measurable
benefit. This is not evidence for arbitrary reset spacing, peak RSS,
throughput or general language modeling.

With the same already pinned fit files, prepare the fixtures from the
installed versions above in a local directory `$d`. The test rejects
metadata from different package descriptions by SHA-256.

```sh
python3 - "$d" <<'PYFIX'
import importlib.metadata as meta
import sys
from pathlib import Path
root = Path(sys.argv[1])
for name in ("charset-normalizer", "fonttools", "more-itertools", "pdfplumber",
             "pydantic", "pypdfium2", "svgelements", "yarl"):
    dist = meta.distribution(name)
    record, = (p for p in dist.files
               if p.name == "METADATA" and p.parent.suffix == ".dist-info")
    raw = dist.locate_file(record).read_bytes()
    header = raw.partition(b"\n\n")[0]
    sep = b"\r\n\r\n" if b"\r\n\r\n" in header else b"\n\n"
    desc = raw.split(sep, 1)[1]
    (root / f"metadata-{name}").write_bytes(desc[:32768])
PYFIX
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_metadata_prior_transfer -- --ignored --nocapture --test-threads=1
```

All 40 new rows repeat exactly; the previous 40 external rows and
1,286 earlier score/size/audit rows are unchanged. No production change.

### Matched domain breaks: carry helps within a document, but can hurt after a switch

Score bytes 4,096–8,191 of each of the same eight package descriptions.
Prime the identical 4,096-byte cache with one 4,096-byte preamble:
the preceding description bytes, a legal excerpt, or a Python source
excerpt. The sorted description order chooses index `i % 4` from each
previously established legal/Python array, independent of results.
For all three arms the last two preamble bytes are the true two bytes
before the target. At the boundary, carry the cache or reset only its
slots. Fit, k=16, target and predict-before-observe order stay fixed.
Reset target probabilities and the underlying frozen probabilities
agree bit-for-bit across all preambles. Exclude all preamble scores.

| Target | First 128: same / legal / Python | All 4,096: same / legal / Python |
| --- | ---: | ---: |
| charset-normalizer | -0.2714 / +0.0782 / +0.0937 | -0.0188 / +0.0160 / +0.0267 |
| fonttools | -0.5234 / +0.0146 / +0.0118 | -0.0294 / +0.0009 / +0.0106 |
| more-itertools | -0.0864 / +0.0000 / +0.0000 | -0.0805 / +0.0093 / +0.0178 |
| pdfplumber | -0.0094 / +0.0265 / +0.0333 | -0.0174 / +0.0090 / +0.0097 |
| pydantic | -0.6776 / +0.0378 / -0.0039 | -0.0547 / +0.0166 / +0.0207 |
| pypdfium2 | -0.2587 / -0.1611 / -0.0205 | -0.0371 / -0.0003 / +0.0042 |
| svgelements | -0.1812 / -0.0853 / +0.1161 | -0.0399 / +0.0003 / +0.0148 |
| yarl | -0.0455 / +0.0208 / -0.0016 | -0.0213 / -0.0070 / +0.0103 |

Values are carry minus reset in BPB; positive means reset is better.
Keeping within-description history helps on all eight, by
0.017–0.081 BPB over the target. Both mismatched sources reduce the
benefit in every matched comparison. Reset wins over 4,096 target
bytes after all eight Python preambles and six of eight legal
preambles, with at most 0.027 BPB saved. The first 128 positions are
more variable: after legal and Python preambles, reset wins 5/8 and
4/8 respectively, with one tie each. Thus this is an average switch
penalty, not a universal rule about the first bytes of a new document.
The two small fixed source panels and spliced boundaries do not
establish a blind reset policy, quantify natural transition rates or
test production throughput.

Reuse the exact package, legal, Python and fit fixtures:

```sh
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_domain_break -- --ignored --nocapture --test-threads=1
```

Both runs reproduce all 96 new rows, including bytes 128–511 and
512–4,095 of each target. The 80 earlier external and 1,286 earlier
score/size/audit rows are unchanged. No production change.

### A blind reset from past loss did not improve the full stream

On the 24 matched streams above, test one causal reset rule without
providing the join, source labels or future bytes. In disjoint 128-byte
blocks offset by 64 bytes from stream start, sum realized online loss
minus the original frozen base loss. If a completed block exceeds
four extra bits, clear only the cache before the *next* byte. Ignore
incomplete blocks. No threshold search. The 4,096-byte cache is
unchanged; the rule adds a running sum and decision state. No timing
claim. Compare to continuous carry and two controls that know the
join: reset immediately or 64 bytes later.

| Preamble (8 each) | Resets before / after join | Known reset target gain | Known +64 target gain | Blind target gain | Blind whole-stream gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| same | 3 / 2 | -0.037396 | -0.037176 | -0.005394 | -0.006050 |
| legal | 2 / 2 | +0.005574 | +0.001227 | -0.001528 | -0.002663 |
| python | 4 / 3 | +0.014366 | +0.009412 | +0.002946 | -0.003967 |

Gain is carry loss minus alternative loss, in BPB, averaged across
the eight equally long cases per row. The blind rule lost overall
in every group, including after Python switches where its target
average alone was positive. Counting only targets would hide some
of the cost of early resets. It reset during five of 16 switched
targets, and two of eight intact targets; no switched target reset
within the first 128 bytes. First post-switch resets occurred
192–1,344 bytes after the join. Even a known 64-byte delay preserves
about 66% of the immediate-reset gain on Python and 22% on legal, on
average. That control says delay matters, not that a detector could
achieve the same result. One rule on this small shared fixture set is
not evidence against every causal reset rule. Do not adopt it.

```sh
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_domain_break_online_trigger -- --ignored --nocapture --test-threads=1
```

The 144 new score/event rows repeated exactly; the previous 176
external and 1,286 earlier score/size/audit rows are unchanged. No
production change.

### Research roadmap

**Near term:** correctness tests, profiling, improved optimizer, data manifests and transparent benchmark output, fully learned sparse routing, sparse training gradient optimization, parameter-matched external baselines.

**Medium term:** byte-pair or learned tokenization embedded in the file, efficient grouped SIMD kernels, multicore CPU training, optional GPU kernels, offloaded training groups, quantized inference, mmap/prefetch, learned memory bank and learned multiscale adaptation.

**Long term:** larger scale corpora, continued training stability, nontext modalities sharing this substrate, distributed training, controlled comparisons to modern sequence models, model quality/latency/energy Pareto curves.

SESF is a hypothesis and runnable reference substrate, not a demonstrated successor to Transformers.
