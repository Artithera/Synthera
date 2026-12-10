# Pilot: continual adaptation from Shakespeare to Austen

Does updating recurrent weights improve held-out prediction beyond updating
output biases when the model switches to a different author and genre?

## Results

The three seeds (73, 101, 199) share the same byte ranges. Lower held-out
bits per byte (BPB) is better. Evaluation starts a fresh session for each
file, with weights frozen and transient plasticity off.

| Checkpoint | Shakespeare BPB, mean | Austen BPB, mean |
| --- | ---: | ---: |
| Before continuation | 5.12603 | 5.01346 |
| Continue on Shakespeare, full update | 4.80706 | 4.79563 |
| Switch to Austen, biases only | 5.05335 | 4.63974 |
| Switch to Austen, readout only | 5.04621 | 4.63468 |
| Switch to Austen, full update | 5.03333 | 4.60206 |

On held-out Austen, the bias-only arm captured about 91% of the full
update's BPB improvement versus the original checkpoint. The full update
beat bias-only in all three seeds by 0.017 to 0.075 BPB and beat readout-only
by 0.016 to 0.062 BPB. Continuing on Shakespeare for the same number of bytes
helped on both extracts, but less on Austen than switching the stream.
Switching also improved the Shakespeare extract over the original checkpoint,
though less than continuing on Shakespeare. Top-1 accuracy did not change
across checkpoints at the reported precision (15.74% Shakespeare, 15.59% Austen).

This is a two-book pilot, not independent replication across corpora. The
source is a curated collection and includes stage dialogue; the novel's
edition also differs in formatting and whitespace. The results do not isolate
topic from formatting, rule out forgetting elsewhere, or establish what
larger or better-trained models would do. There was no learning-rate sweep.
The equal-byte continuation is a data-exposure control, not an equal CPU
time control. The three Austen update modes all use the same transient
plasticity during adaptation; held-out evaluation disables it in every arm
to assess persistent changes only.

## Reproduce

Use these pinned raw byte sources, without newline normalization:

- [Tiny Shakespeare from char-rnn](https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt), saved as `shakespeare`. SHA-256: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.
- [Pride and Prejudice, Project Gutenberg text from GITenberg](https://raw.githubusercontent.com/GITenberg/Pride-and-Prejudice_1342/127ef90fd76284155dbcf94e2753a774e7e467d3/1342-0.txt), saved as `austen`. SHA-256: `48e0522844402a86a3ea98f0947ba85ea54838db3c59022299298ed968a5a163`.

Use a fresh directory for the inputs and output checkpoints. Build the CLI
from this repository with `cargo build --locked --release --bin synthera`.
In your experiment directory, point `S` to that binary and run:

```bash
set -e
dd if=shakespeare of=source-train.txt bs=16384 count=8
dd if=shakespeare of=source-adapt.txt bs=16384 skip=8 count=4
dd if=shakespeare of=source-holdout.txt bs=16384 skip=60 count=1
dd if=austen of=target-adapt.txt bs=16384 skip=4 count=4
dd if=austen of=target-holdout.txt bs=16384 skip=12 count=1

for seed in 73 101 199; do
  mkdir "$seed"
  "$S" init --groups 2 --active 1 --width 8 --chunk 32 --seed "$seed" \
    --out "$seed/init.synthera"
  "$S" train --model "$seed/init.synthera" --data source-train.txt \
    --out "$seed/base.synthera" --epochs 1 --lr 0.04
  for mode in source-full bias readout full; do
    data=target-adapt.txt
    args=()
    case "$mode" in
      source-full) data=source-adapt.txt ;;
      bias) args=(--bias-only) ;;
      readout) args=(--readout-only) ;;
    esac
    "$S" adapt --model "$seed/base.synthera" --data "$data" --lr 0.01 \
      --out "$seed/$mode.synthera" "${args[@]}"
  done
  for mode in base source-full bias readout full; do
    for corpus in source target; do
      "$S" eval --model "$seed/$mode.synthera" \
        --data "$corpus-holdout.txt" > "$seed/$mode.$corpus"
    done
  done
done
```

Summarize the `heldout:` rows, not the prequential adaptation scores.
Do not use the held-out ranges for training, adaptation, or selecting
hyperparameters.

## First-order byte reference

Fit a simple table of next-byte counts given the preceding byte, plus a
separate start-of-file row. Each row is smoothed with 16 pseudo-observations
distributed according to the add-one-smoothed training unigram. It never
updates on held-out bytes. For the continuation arms it pools counts from both
training files without counting an artificial transition across their boundary.

From the repository, build with
`cargo build --locked --release --example byte_bigram`. Use the experiment
directory and files above, with `B` set to that executable:

```bash
for held_out in source-holdout.txt target-holdout.txt; do
  "$B" "$held_out" source-train.txt
  "$B" "$held_out" source-train.txt source-adapt.txt
  "$B" "$held_out" source-train.txt target-adapt.txt
done
```

In plain frozen mode, pass directories to use the same file splits as
`synthera benchmark`, without combining files or expanding shell globs:

```bash
"$S" audit-split --train fit --eval heldout --check-passages
"$B" heldout fit
```

The reference resets the preceding byte at every file boundary and reports
byte-weighted loss and accuracy across the entire held-out split. The
directory scan recurses into subdirectories; keep extra files outside the
split. The reference rejects matching canonical fit and held-out paths,
but it does not detect copies with different names. Use the split audit
above for exact copies and indexed passages. Calibration and online modes
still take explicit files.

| Bytes used to fit the reference | Shakespeare BPB | Austen BPB |
| --- | ---: | ---: |
| Shakespeare train only, 128 KiB | 3.82106 | 4.38188 |
| Shakespeare train + Shakespeare continuation, 192 KiB | 3.74039 | 4.40113 |
| Shakespeare train + Austen continuation, 192 KiB | 3.83735 | 3.54270 |

On this split and model configuration the first-order reference with the same
two training excerpts beats the full recurrent update on held-out Austen:
3.54 vs. 4.60 BPB and 27.37% vs. 15.59% top-1 accuracy. The reference is
deterministic, and this comparison matches input byte budgets and file splits,
not model capacity, memory, or optimization. The original dense count table
used 514 KiB; see the compact replacement below. This result sets a reference
for this small pilot, not a conclusion about larger recurrent models.

## Equal-byte check: local updates versus ordinary training

Starting from the same Shakespeare checkpoints, continue once over the same
64 KiB Austen file. Compare the full online update to the ordinary truncated
backpropagation-through-time (BPTT) trainer at 0.01 (the online rate) and 0.04
(the ordinary trainer's default). Evaluate two disjoint held-out excerpts per
book, using the original split and one additional 16 KiB excerpt per book.

| Austen continuation | Shakespeare original | Austen original | Shakespeare additional | Austen additional |
| --- | ---: | ---: | ---: | ---: |
| None | 5.12603 | 5.01346 | 5.24711 | 4.91759 |
| BPTT, learning rate 0.01 | 5.09577 | 4.93999 | 5.21968 | 4.83948 |
| BPTT, learning rate 0.04 | 5.04997 | 4.80790 | 5.18069 | 4.70353 |
| Full local update, learning rate 0.01 | 5.03333 | 4.60206 | 5.18548 | 4.49644 |

Cells are mean BPB across the three seeds. The local update beat both tested
BPTT settings for every seed on both Austen excerpts. Compared with BPTT
at 0.04, the advantage was about 0.21 BPB on each Austen excerpt. The
Shakespeare results were close and did not consistently favor either
method. On one Linux CPU environment, training-only timers reported roughly
168–171 kB/s for local updates and 127–140 kB/s across the BPTT runs; these
short samples are not a general performance benchmark.

This compares training strategies at the same data budget, not the same
update budget: local adaptation updates after each of 65,536 bytes and enables
session plasticity, whereas the ordinary trainer takes 2,048 averaged
updates using 32-byte chunks with plasticity off. All evaluation is frozen
with plasticity off. The comparison neither isolates temporal credit nor
rules out better BPTT settings. The first-order baseline above still beats
both strategies on the original Austen excerpt.

After running the initial pilot, reuse its files and checkpoints with the
same CLI variable `S`:

```bash
set -e
for seed in 73 101 199; do
  for lr in 0.01 0.04; do
    "$S" train --model "$seed/base.synthera" --data target-adapt.txt \
      --out "$seed/bptt-$lr.synthera" --epochs 1 --lr "$lr" \
      > "$seed/bptt-$lr.train"
    for corpus in source target; do
      "$S" eval --model "$seed/bptt-$lr.synthera" \
        --data "$corpus-holdout.txt" > "$seed/bptt-$lr.$corpus"
    done
  done
done
dd if=shakespeare of=source-fresh.txt bs=16384 skip=42 count=1
dd if=austen of=target-fresh.txt bs=16384 skip=28 count=1
for seed in 73 101 199; do
  for mode in base full bptt-0.01 bptt-0.04; do
    for corpus in source target; do
      "$S" eval --model "$seed/$mode.synthera" \
        --data "$corpus-fresh.txt" > "$seed/$mode.$corpus-fresh"
    done
  done
done
```

## Does a wider state help at the same data budget?

Repeat the full-local arm at widths 8 and 32, keeping two groups (one active),
32-byte training chunks, three seeds, learning rates, and byte ranges fixed.
Both widths see 128 KiB of Shakespeare in the ordinary trainer and then
64 KiB of Austen through local updates. The same four held-out extracts
are scored with frozen weights and without session plasticity.

| Width | Parameters | Saved bytes | Shakespeare original | Shakespeare additional | Austen original | Austen additional |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 9,106 | 36,476 | 5.03333 | 5.18548 | 4.60206 | 4.49644 |
| 32 | 34,114 | 136,508 | 5.04987 | 5.20111 | 4.63551 | 4.53469 |

Losses are mean bits per byte after adaptation. The wider model did not
narrow the gap to the first-order baseline on the original Austen excerpt
(3.54270 BPB). Top-1 accuracy was identical at the displayed precision for all
four extracts. On this Linux CPU, median adaptation throughput over the three
runs was 166 kB/s at width 8 and 88 kB/s at width 32.

This compares widths under the same short training schedule, not at matched
compute or after convergence. Training rates were not tuned for either width.
In particular, these results are not evidence that greater capacity cannot
help with more data or a different schedule. They do not support spending
more memory on width alone for this short pilot.

Use the same pinned inputs and binary variable `S` in a fresh directory:

```bash
set -e
dd if=shakespeare of=source-train.txt bs=16384 count=8
dd if=austen of=target-adapt.txt bs=16384 skip=4 count=4
dd if=shakespeare of=source-holdout.txt bs=16384 skip=60 count=1
dd if=shakespeare of=source-fresh.txt bs=16384 skip=42 count=1
dd if=austen of=target-holdout.txt bs=16384 skip=12 count=1
dd if=austen of=target-fresh.txt bs=16384 skip=28 count=1
for width in 8 32; do
  for seed in 73 101 199; do
    d="$width-$seed"
    mkdir "$d"
    "$S" init --groups 2 --active 1 --width "$width" --chunk 32 \
      --seed "$seed" --out "$d/init.synthera" > "$d/init.log"
    "$S" train --model "$d/init.synthera" --data source-train.txt --epochs 1 \
      --lr 0.04 --out "$d/base.synthera" > "$d/train.log"
    "$S" adapt --model "$d/base.synthera" --data target-adapt.txt \
      --lr 0.01 --out "$d/full.synthera" > "$d/adapt.log"
    for mode in base full; do
      for split in source-holdout source-fresh target-holdout target-fresh; do
        "$S" eval --model "$d/$mode.synthera" --data "$split.txt" > "$d/$mode.$split"
      done
    done
  done
done
```

## Does replaying the same adaptation text close the gap?

Train the width-8 pilot on Shakespeare as above. Then make up to twelve
passes over exactly the same 64 KiB Austen excerpt, saving a new portable
checkpoint and resetting the session at each pass. Only persistent model
weights carry forward. Held-out evaluation uses the same four extracts and
is frozen. No replayed bytes appear in any of the four extracts.

| Austen passes | Shakespeare original | Shakespeare additional | Austen original | Austen additional |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 5.12603 | 5.24711 | 5.01346 | 4.91759 |
| 1 | 5.03333 | 5.18548 | 4.60206 | 4.49644 |
| 4 | 4.67002 | 4.79652 | 3.95306 | 3.78341 |
| 12 | 4.63941 | 4.75362 | 3.63591 | 3.54741 |
| First-order byte reference | 3.83735 | 4.04572 | 3.54270 | 3.51938 |

The table shows mean held-out BPB across three model seeds (the reference is
deterministic). Twelve passes closed most of the loss gap on both Austen
extracts but did not beat the first-order reference. They did beat its top-1
accuracy: 30.2% and 31.1% versus 27.4% and 27.8%. These metrics can differ:
getting more top choices right does not imply assigning more probability to
all the observed bytes. Shakespeare loss at pass 12 was better than before
adaptation for every seed on both extracts, though one seed worsened from
pass 4 to 12. That does not rule out forgetting elsewhere.

The models see the same unique training bytes as the reference, not the same
compute or number of byte exposures. The recurrent model processes 768 KiB
of Austen across its twelve passes; the reference counts the 64 KiB once.
This is not a general recommendation to replay training data twelve times.

In a fresh experiment directory, prepare the six split files using the
`dd` commands in the width experiment, and point `S` to the same CLI:

```bash
set -e
for seed in 73 101 199; do
  mkdir "$seed"
  "$S" init --groups 2 --active 1 --width 8 --chunk 32 --seed "$seed" \
    --out "$seed/init.synthera"
  "$S" train --model "$seed/init.synthera" --data source-train.txt --epochs 1 \
    --lr 0.04 --out "$seed/pass-0.synthera" > "$seed/train.log"
  for pass in {0..12}; do
    checkpoint="$seed/pass-$pass.synthera"
    if (( pass > 0 )); then
      "$S" adapt --model "$seed/pass-$((pass - 1)).synthera" --data target-adapt.txt \
        --lr 0.01 --out "$checkpoint" > "$seed/pass-$pass.adapt"
    fi
    case "$pass" in
      0|1|4|12)
        for split in source-holdout source-fresh target-holdout target-fresh; do
          "$S" eval --model "$checkpoint" --data "$split.txt" > "$seed/pass-$pass.$split"
        done ;;
    esac
  done
done
```

## Can calibration explain the remaining loss gap?

Fit a single temperature per checkpoint on a separate 16 KiB Austen
calibration extract. Temperature only rescales the output probabilities;
the recurrent state receives the original predictions and the checkpoint
is not modified. It cannot change the top-1 choice. The example selects the
lowest calibration BPB in a fixed grid of 0.60, 0.75, 0.90, 1.00, 1.10,
1.25, 1.50, 1.75, and 2.00, preferring the neutral setting on ties. It does
not try temperatures on the test extracts before selecting one.

Before any Austen adaptation, all three seeds selected 0.90, improving
held-out loss by mean 0.056 and 0.066 BPB on the two Austen extracts.
After twelve passes, all three selected 1.00, leaving both test results
unchanged. The tested global rescaling does not explain away the remaining
gap to the first-order reference. This is one calibration split and a
coarse grid, not proof of perfect calibration or a test of context-specific
calibration.

Build with `cargo build --locked --release --example calibrate_bytes`.
After the replay experiment, set `C` to the example binary and run in the
experiment directory:

```bash
dd if=austen of=target-calibration.txt bs=16384 skip=20 count=1
for seed in 73 101 199; do
  for pass in 0 12; do
    "$C" "$seed/pass-$pass.synthera" target-calibration.txt \
      target-holdout.txt target-fresh.txt
  done
done
```

Calibration uses bytes starting at offset 327,680. These do not intersect
the adaptation excerpt or either test excerpt. The executable rejects
reusing the same resolved path, but the caller must also ensure that
different files do not copy or overlap the same corpus bytes.

## Does retained session state help on real text?

Compare the same frozen checkpoints with their normal continuous sessions
and with full session resets after every 1, 32, or 256 scored bytes.
A reset discards session state but still supplies the preceding observed
byte as input. Model weights and checkpoint files are unchanged; the
ordinary causal observation step runs within each session.

This tests whether the existing session helps, not whether a separately
trained context-free model would do better. Resets also restart routing
cadence and surprise, so the measured difference is not attributable
solely to a particular recurrent state variable or to memory at a
specific distance. The periodic arms are not sliding windows.

Build with `cargo build --locked --release --example context_reset`.
After the replay experiment, point `R` at that executable and run:

```bash
for seed in 73 101 199; do
  "$R" "$seed/pass-12.synthera" target-holdout.txt target-fresh.txt \
    source-holdout.txt source-fresh.txt
done
```

The output row `reset_every=0` means no resets within a file.

| Session reset | Shakespeare original | Shakespeare additional | Austen original | Austen additional |
| --- | ---: | ---: | ---: | ---: |
| Never within file | 4.63941 | 4.75362 | 3.63591 | 3.54741 |
| Every byte | 4.73510 | 4.88318 | 4.04734 | 3.95031 |
| Every 32 bytes | 4.61182 | 4.70705 | 3.74206 | 3.64096 |
| Every 256 bytes | 4.60109 | 4.70112 | 3.68406 | 3.57950 |

All entries are mean BPB across the same three seeds. Continuous sessions
beat the previous-byte-only reset by about 0.40 BPB on both Austen excerpts,
and won against both periodic resets in every seed on both excerpts.
Continuous sessions did not give the lowest mean Shakespeare loss. Longer
retention therefore helped on the adaptation domain here, but it was not
uniformly beneficial across domains. The separately fitted first-order
reference still had lower Austen BPB than the continuous model.

## Does the replay result repeat on a different author?

Repeat the same width-8 replay protocol with Arthur Conan Doyle's
[The Adventures of Sherlock Holmes](https://www.gutenberg.org/ebooks/1661)
in place of Austen. The Shakespeare source, seeds, byte budgets, offsets,
learning rates and checkpoint schedule are unchanged. No Doyle results
were used to choose a setting or checkpoint.

| Doyle passes | Shakespeare original | Shakespeare additional | Doyle original | Doyle additional |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 5.12603 | 5.24711 | 4.99313 | 4.94735 |
| 1 | 4.98198 | 5.14488 | 4.55853 | 4.52264 |
| 4 | 4.58474 | 4.72196 | 3.85706 | 3.77865 |
| 12 | 4.48431 | 4.57307 | 3.58885 | 3.54960 |
| First-order byte reference | 3.83097 | 3.99684 | 3.57988 | 3.54489 |

Values are mean held-out bits per byte across three seeds, except the
deterministic reference. Twelve passes again nearly closed the loss gap
on both target excerpts but did not beat the baseline on average.
Top-1 accuracy favored the recurrent model: 31.14% and 30.89%, versus
28.33% and 27.92% for the baseline. The original Shakespeare passages
also improved from pass 0 in all three seeds. This is replication on a
second English literary target, not evidence across languages or tasks.
The reference counts the target excerpt once; the recurrent model
processes it twelve times, so compute and byte exposures are not matched.

Reproduce in a **new** experiment directory. Save the pinned raw
[GITenberg 1661.txt](https://raw.githubusercontent.com/GITenberg/The-Adventures-of-Sherlock-Holmes_1661/d490ffde92286c2c15c9f2bf793840e0c4b0b8c6/1661.txt)
as `doyle` without newline conversion. SHA-256:
`2a0ce5568625a304f54fbb6bfdeeadf527a1437254b5f0e06b5a9e233d4784a2`.
Use the six `dd` commands from the width experiment, replacing
`if=austen` with `if=doyle`. Keep the resulting file names, then run the
replay commands unchanged. For each of the four held-out files, run
`"$B" "$held_out" source-train.txt target-adapt.txt` with the first-order
example binary from above.

## Are the first-order and recurrent predictions complementary?

Test an output-only mixture of the previous-byte baseline and the
12-pass recurrent checkpoint. For each author and seed, choose a recurrent
weight from 0.0 to 1.0 in 0.1 increments using only the separate calibration
excerpt at offset 327,680. The resulting probability is the weighted
arithmetic mean of the two probabilities, not the mean of their losses.
Both component models are frozen on calibration and test, and Synthera's
session sees its own raw predictions, not the blended probabilities.

| Held-out excerpt | First-order BPB | Recurrent BPB | Blended BPB |
| --- | ---: | ---: | ---: |
| Austen original | 3.54270 | 3.63591 | 3.48448 |
| Austen additional | 3.51938 | 3.54741 | 3.44543 |
| Doyle original | 3.57988 | 3.58885 | 3.50355 |
| Doyle additional | 3.54489 | 3.54960 | 3.46748 |

Results average the same three seeds. The blend beat both components on
both excerpts for every seed and author. Calibration chose 40% recurrent
weight for all Austen seeds and 50%, 50%, and 20% on Doyle. This suggests
different useful information in the two predictors on these splits.
It does not show the recurrent model alone beat the count table. The
blend keeps both predictors in memory and incurs their combined cost.
It is opt-in research tooling, not a model-format or default change.

Build with `cargo build --locked --release --example byte_bigram`.
In each author's existing replay directory, point `B` at that executable
and set `INPUT` to the raw target text file (`austen` or `doyle`):

```bash
dd if="$INPUT" of=target-calibration.txt bs=16384 skip=20 count=1
for seed in 73 101 199; do
  for test in target-holdout.txt target-fresh.txt; do
    "$B" --mix "$seed/pass-12.synthera" target-calibration.txt "$test" \
      source-train.txt target-adapt.txt
  done
done
```

The command rejects repeated calibration or test paths across splits.
Callers must also ensure byte ranges do not overlap across distinct files.

### Count-table memory

The example now stores only observed transitions in each row, switching
a row to dense counts if it sees more than 128 distinct next bytes.
The counts, probabilities, and smoothing are unchanged. On these inputs,
the count table's retained heap storage fell from 526,336 bytes to 32,920
bytes (Shakespeare + Austen) and 33,240 bytes (Shakespeare + Doyle).
The standalone scores, blend weights and blended scores matched the
original table on both excerpts per author in a before/after check.

The output field `table_heap_bytes` counts reserved row storage including
spare vector capacity. It excludes fixed-size totals, allocator overhead,
temporary buffers and the recurrent model. This is an allocation-size
comparison, not peak process memory or a throughput claim.

## A simple online baseline: recent transition counts

Before comparing learned online updates, measure how much a small
non-neural cache can recover from the stream itself. The
[continuous-cache language model](https://arxiv.org/abs/1612.04426)
motivates the general idea of reusing recent observations. This control
is simpler: it stores only byte pairs, with no hidden-state similarity
or gradient updates.

Start each test file with an empty cache. For the preceding byte's row,
add counts from the last 4,096 observed transitions to 16
pseudo-observations distributed according to the frozen bigram row.
Score the current byte first, then add its transition and expire the
oldest if needed. The training counts never change. This is **prequential
evaluation**, not frozen held-out scoring, so compare to other methods
allowed to use the same observed prefix.

| Test excerpt | Shakespeare-only frozen BPB | Shakespeare-only + cache | Pooled frozen BPB | Pooled + cache |
| --- | ---: | ---: | ---: | ---: |
| Austen original | 4.38188 | 3.63170 | 3.54270 | 3.52503 |
| Austen additional | 4.15163 | 3.57903 | 3.51938 | 3.48318 |
| Doyle original | 4.31674 | 3.64691 | 3.57988 | 3.55105 |
| Doyle additional | 4.17974 | 3.59876 | 3.54489 | 3.52794 |

“Pooled” includes the separate 64 KiB target adaptation excerpt alongside
Shakespeare; the left pair has never seen target-author text before the
test starts. The cache recovered 0.57–0.75 BPB from those cold starts and
0.02–0.04 BPB with a pooled prior. Window and prior strength were kept
fixed; no model was fitted to these test excerpts in advance.

With `B` set to the release `byte_bigram` example, run in each prepared
author directory:

```bash
for test in target-holdout.txt target-fresh.txt; do
  "$B" --recent "$test" source-train.txt
  "$B" --recent "$test" source-train.txt target-adapt.txt
done
```
