# Same-stream comparison of online byte predictors

Does Synthera's online weight update beat a bounded recency baseline
when neither has seen target-author text in advance? Not at this scale:
the recent-count cache wins on all four streams, including the final
4 KiB. Full updates improve on frozen Synthera by 0.18–0.19 bits per
byte (BPB), but the cache is still roughly 1.15–1.20 BPB ahead.

Each method starts with only the same 128 KiB of Tiny Shakespeare
available for offline fitting. Each test stream starts afresh. Every
byte is scored before it becomes available to the predictor. Frozen
Synthera keeps recurrent session state but makes no weight updates.
Bias-only and full updates use learning rate 0.01; the cache uses
4,096 previous transitions and 16 prior pseudo-counts as in the
[baseline description](CROSS_DOMAIN_ADAPTATION.md#a-simple-online-baseline-recent-transition-counts).
Neural figures below are means over seeds 73, 101 and 199. The count
cache is deterministic. Lower is better.

| 16 KiB excerpt | Frozen | Bias only | Full update | Recent-count cache |
| --- | ---: | ---: | ---: | ---: |
| Austen block 12 | 5.014 | 4.851 | 4.834 | 3.632 |
| Austen block 28 | 4.918 | 4.743 | 4.725 | 3.579 |
| Doyle block 12 | 4.993 | 4.822 | 4.803 | 3.647 |
| Doyle block 28 | 4.947 | 4.777 | 4.758 | 3.599 |

| Excerpt | Frozen first → last 4 KiB | Bias only | Full update | Recent-count cache |
| --- | ---: | ---: | ---: | ---: |
| Austen block 12 | 4.990 → 4.932 | 4.923 → 4.692 | 4.915 → 4.670 | 3.780 → 3.603 |
| Austen block 28 | 5.020 → 4.891 | 4.959 → 4.628 | 4.952 → 4.604 | 3.688 → 3.552 |
| Doyle block 12 | 4.946 → 5.102 | 4.885 → 4.841 | 4.879 → 4.813 | 3.783 → 3.624 |
| Doyle block 28 | 4.914 → 4.932 | 4.834 → 4.680 | 4.826 → 4.653 | 3.628 → 3.562 |

Frozen scores can also change between windows because the text changes;
compare methods within the same window, not just their slopes. Full
updates beat bias-only by 0.006–0.042 BPB across the 12 individual
runs. The comparison controls available text, not compute or model
capacity. This is a single-pass English-text test of a small checkpoint
and fixed hyperparameters, not evidence about longer streams, larger
models or different domains. The frozen bigram already beats all of
these neural variants on the full excerpts (4.15–4.38 BPB), so the
cache's lead is not attributable to recency alone. A follow-up can test
whether the recurrent probabilities add value to the online cache,
with a blend weight chosen on a separate stream.

## Reproduce

Use the pinned and checksummed [Shakespeare and Austen
files](CROSS_DOMAIN_ADAPTATION.md#reproduce) and [Doyle
file](CROSS_DOMAIN_ADAPTATION.md#does-the-replay-result-repeat-on-a-different-author).
Build with `cargo build --locked --release --bin synthera --example byte_bigram`.
In a fresh scratch directory with raw inputs named `shakespeare`,
`austen` and `doyle`, set `S` and `B` to the absolute binary paths.

```bash
set -e
dd if=shakespeare of=source.txt bs=16384 count=8
for author in austen doyle; do
  for block in 12 28; do
    stem="$author-$block"
    dd if="$author" of="$stem.all" bs=16384 skip="$block" count=1
    head -c 4096 "$stem.all" > "$stem.first"
    head -c 12288 "$stem.all" > "$stem.prefix"
    for part in all first prefix; do
      f="$stem.$part"
      "$B" --recent "$f" source.txt > "$f.cache.log"
    done
  done
done
for seed in 73 101 199; do
  mkdir "$seed"
  "$S" init --groups 2 --active 1 --width 8 --chunk 32 --seed "$seed" \
    --out "$seed/init.synthera"
  "$S" train --model "$seed/init.synthera" --data source.txt \
    --out "$seed/base.synthera" --epochs 1 --lr 0.04
  for author in austen doyle; do
    for block in 12 28; do
      for part in all first prefix; do
        f="$author-$block.$part"
        "$S" eval --model "$seed/base.synthera" --data "$f" > "$seed/$f.frozen.log"
        "$S" adapt --model "$seed/base.synthera" --data "$f" --lr 0.01 \
          --bias-only --out "$seed/$f.bias.synthera" > "$seed/$f.bias.log"
        "$S" adapt --model "$seed/base.synthera" --data "$f" --lr 0.01 \
          --out "$seed/$f.full.synthera" > "$seed/$f.full.log"
      done
    done
  done
done
```

Use `bpb` in the neural reports and `recent_bpb` in the cache report.
The first 4 KiB is the `first` score. Recover the score of the last
4 KiB as `4 * all_bpb - 3 * prefix_bpb`, since both runs start with
the same checkpoint and make identical causal predictions on their
shared prefix. Printed BPB rounding affects this difference by at
most 0.000035 BPB. Do not score the tail as a separate input: that
would discard the learned prefix.

## Does the frozen neural model add to the recent-count cache?

Yes, modestly in this setup. An output-only blend with 5% frozen
Synthera and 95% recent counts beat the recent counts alone on every
test excerpt and all three seeds. This is not an online neural
weight-update result: only the count cache learns from each newly
observed byte. The neural predictor retains its ordinary recurrent
state without plasticity or weight updates.

Select the neural probability weight from 0 to 1 in steps of 0.05 by
score-before-observe loss on a separate 16 KiB calibration stream
(block 20). Start the test with a fresh neural session and an empty
cache; calibration transfers only the scalar weight. Calibrating
with Austen instead of Doyle, or vice versa, chose the same 0.05
weight for every seed at this grid resolution.

| Test excerpt | Recent counts alone (BPB) | Blend mean (BPB) | Blend gain across seeds (BPB) |
| --- | ---: | ---: | ---: |
| Austen block 12 | 3.631698 | 3.593673 | 0.038–0.039 |
| Austen block 28 | 3.579030 | 3.548960 | 0.030–0.031 |
| Doyle block 12 | 3.646911 | 3.600333 | 0.046–0.047 |
| Doyle block 28 | 3.598758 | 3.574137 | 0.024–0.025 |

This shows a held-out gain over this cache on two English books, not
a standalone neural win or a generalization claim. It does not show
that recurrence is necessary for the gain: a simpler smoothing
distribution might be competitive. The example also does more work
than the cache alone, because it runs both predictors.

After the reproduction above, keep each seed's Shakespeare-only
checkpoint and cut the two calibration inputs:

```bash
for author in austen doyle; do
  dd if="$author" of="$author-20.cal" bs=16384 skip=20 count=1
done
for seed in 73 101 199; do
  for author in austen doyle; do
    for block in 12 28; do
      for cal in austen doyle; do
        "$B" --mix-recent "$seed/base.synthera" "$cal-20.cal" \
          "$author-$block.all" source.txt
      done
    done
  done
done
```

## Can static smoothing recover the neural blend's gain?

Much of it can. Keep the recent cache unchanged, but replace the
frozen neural component with a smoothed source unigram or frozen
source bigram. Select each component's weight on the same 0.05 grid
and disjoint calibration streams as above. The unigram receives
weight 0.05 on both calibration authors; the bigram receives 0.15
on Austen and 0.20 on Doyle. Calibration transfers only the weight.

| Test excerpt | Recent alone | + unigram | + bigram (Austen / Doyle calibration) | + frozen Synthera (3-seed mean) |
| --- | ---: | ---: | ---: | ---: |
| Austen block 12 | 3.631698 | 3.605240 | 3.615457 / 3.615852 | 3.593673 |
| Austen block 28 | 3.579030 | 3.558392 | 3.564796 / 3.565692 | 3.548960 |
| Doyle block 12 | 3.646911 | 3.615399 | 3.627914 / 3.627582 | 3.600333 |
| Doyle block 28 | 3.598758 | 3.576178 | 3.579110 / 3.578347 | 3.574137 |

The unigram recovers 67–93% of the neural blend's improvement across
the individual excerpt/seed comparisons without running a recurrent
model. The neural blend still wins all 12 comparisons, by roughly
0.002–0.015 BPB versus the unigram blend. This is stronger evidence
for testing more cheap smoothing controls than for deploying the
neural blend. No model was retrained for this comparison, the grid was
unchanged, and the same test excerpts were reused for this follow-up;
these are not results on a new corpus or a CPU timing benchmark.

With the same prepared files as above (no checkpoint needed):

```bash
for author in austen doyle; do
  for block in 12 28; do
    for cal in austen doyle; do
      "$B" --mix-counts "$cal-20.cal" "$author-$block.all" source.txt
    done
  done
done
```

## Do the blend weights transfer to nonfiction?

Yes in these four excerpts, without calibrating on either test
author. Keep the same Shakespeare training and Austen block 20
calibration. Test the existing predictors on zero-based blocks 5 and
9 of two new works: Darwin's *On the Origin of Species* and Du Bois's
*The Souls of Black Folk*. Each block is 16 KiB; the predictors
score bytes before observing them and reset at the start of each block.

| Test excerpt | Recent alone (BPB) | + unigram | + bigram | + frozen Synthera (3-seed mean) |
| --- | ---: | ---: | ---: | ---: |
| Darwin block 5 | 3.580895 | 3.562791 | 3.571023 | 3.558968 |
| Darwin block 9 | 3.532548 | 3.514804 | 3.520193 | 3.511082 |
| Du Bois block 5 | 3.647001 | 3.617708 | 3.628556 | 3.610556 |
| Du Bois block 9 | 3.680564 | 3.648753 | 3.664374 | 3.644681 |

Austen calibration again selected unigram 0.05, bigram 0.15 and neural
0.05. Synthera's blend beat the unigram alternative in every seed and
excerpt, but only by 0.0033–0.0079 BPB. This supports transfer of the
small gain to these examples, not a deployment recommendation: neither
test text was seen at calibration, but both are historical English
books and only two excerpts per work were scored. The raw files use
CRLF line endings, retained here as part of the byte stream.

Use these pinned GITenberg copies of Project Gutenberg texts. Verify
checksums before slicing, and do not normalize line endings:

- [Darwin, #1228](https://raw.githubusercontent.com/GITenberg/On-the-Origin-of-Species-By-Means-of-Natural-Selection--13-Or-the-Preservation-of-Favoured-Rac__1228/6c66c461969417cb73d63645085f0c534ea4b972/1228.txt), saved as `darwin`.
  SHA-256: `82ee88e28d5f4662d03d2bfd09330d79cf860c090930d1774e23aa1609bf3730`.
- [Du Bois, #408](https://raw.githubusercontent.com/GITenberg/The-Souls-of-Black-Folk_408/3cea9665d80cf2b395bb7ed79e76d06459628aa0/408.txt), saved as `dubois`.
  SHA-256: `4995fcdaae56025b9243fcd787ad9864ffe3380705198d26954973452d5c38a2`.

Starting with the same `source.txt`, `austen-20.cal`, `B`, and
Shakespeare-only seed checkpoints as above:

```bash
for book in darwin dubois; do
  for block in 5 9; do
    f="$book-$block.txt"
    dd if="$book" of="$f" bs=16384 skip="$block" count=1
    "$B" --mix-counts austen-20.cal "$f" source.txt
    for seed in 73 101 199; do
      "$B" --mix-recent "$seed/base.synthera" austen-20.cal "$f" source.txt
    done
  done
done
```

## A stronger online baseline: two preceding bytes

Does one extra byte of context help a bounded count predictor? The
order-2 cache cut loss by 0.279–0.407 bits per byte on all eight
existing 16 KiB excerpts. This is a stronger baseline for testing
recurrent memory, not a change to Synthera's model.

The new layer counts targets after each **pair** of previous bytes.
Its probability is `(count + 16 × P1) / (context_total + 16)`, where
`P1` is the same score-before-observe order-1 probability used above.
No order-2 history is fitted offline. An unseen pair, or the first two
targets with insufficient history, uses `P1` unchanged. Each layer
keeps the most recent 4,096 eligible observations and starts empty per
file. The added layer stores at most 4,096 live contexts and 4,096 live
target keys rather than a dense three-byte table. These are bounds on
live entries, not measurements of allocator memory or process RSS.

| 16 KiB excerpt | Recent order 1 | Recent order 2 | BPB saved |
| --- | ---: | ---: | ---: |
| Austen block 12 | 3.631698 | 3.301884 | 0.329814 |
| Austen block 28 | 3.579030 | 3.250394 | 0.328636 |
| Doyle block 12 | 3.646911 | 3.367460 | 0.279451 |
| Doyle block 28 | 3.598758 | 3.312753 | 0.286005 |
| Darwin block 5 | 3.580895 | 3.174152 | 0.406743 |
| Darwin block 9 | 3.532548 | 3.140427 | 0.392121 |
| Du Bois block 5 | 3.647001 | 3.331552 | 0.315449 |
| Du Bois block 9 | 3.680564 | 3.328522 | 0.352042 |

Both predictors use the same frozen Shakespeare-only prior and score
the same target bytes. The prior strength of 16 was carried over from
order 1; there was no calibration or target-author fitting. The
comparison matches the observation horizon, not memory or compute:
the order-2 predictor also maintains the order-1 cache and makes extra
lookups. The excerpts are reused from the earlier studies above, so
this is not independent validation on new texts or a direct test of
whether the neural blend still helps.

Build with `cargo build --locked --release --example byte_bigram`.
Using the same checksummed sources and absolute example binary path
`B`, run from a scratch directory:

```bash
set -e
dd if=shakespeare of=source.txt bs=16384 count=8
for author in austen doyle darwin dubois; do
  case "$author" in
    austen|doyle) blocks='12 28' ;;
    darwin|dubois) blocks='5 9' ;;
  esac
  for block in $blocks; do
    f="$author-$block.order2-test"
    dd if="$author" of="$f" bs=16384 skip="$block" count=1
    "$B" --recent-order2 "$f" source.txt
    "$B" --recent "$f" source.txt
  done
done
```

The standalone order-1 control matched `recent_bpb` from
`--recent-order2` to all six printed decimals on all eight excerpts.

## Does the frozen neural blend still help order 2?

Yes on these excerpts. Calibration chose a **3% frozen Synthera**
weight for each of seeds 73, 101 and 199, and the mixture improved on
the order-2 count predictor in all 24 seed/excerpt comparisons
(0.036–0.062 BPB, rounded). The output mixture leaves the recurrent
state and the count updates unmodified. Only the count predictor
learns during the test; the neural model's weights stay frozen.

| 16 KiB excerpt | Order 2 | + calibrated frozen neural | + fixed 5% neural |
| --- | ---: | ---: | ---: |
| Austen block 12 | 3.301884 | 3.247137 | 3.249890 |
| Austen block 28 | 3.250394 | 3.203220 | 3.206730 |
| Doyle block 12 | 3.367460 | 3.305761 | 3.306484 |
| Doyle block 28 | 3.312753 | 3.271473 | 3.273897 |
| Darwin block 5 | 3.174152 | 3.137987 | 3.143611 |
| Darwin block 9 | 3.140427 | 3.103348 | 3.108171 |
| Du Bois block 5 | 3.331552 | 3.279759 | 3.281727 |
| Du Bois block 9 | 3.328522 | 3.280554 | 3.281815 |

Blend columns average the three seeds. Use only the 16 KiB Austen
block 20 to pick the weight on each seed: reuse the 0–1 grid in steps
of 0.05, adding 0.005, 0.01, 0.02, 0.03 and 0.04. For each stream,
start with empty count caches and a fresh recurrent session; carry
only the weight from calibration to test. The offline fit remains the
same first 128 KiB of Shakespeare for both predictors. A fixed 5%
blend also helped every run, so the gain did not depend on selecting
the exact grid point.

This does **not** isolate recurrent memory as the source of the
gain. The neural probabilities may also smooth rare events. The
order-1 study's static unigram control is not a matched order-2
control: a next test should compare cheap smoothing and a
context-reset neural blend with their own weights selected on the
same calibration stream. These are reused historical English
excerpts, not new independent validation or a speed comparison.

Build with `cargo build --locked --release --bin synthera --example byte_bigram`.
Use the same three checkpoints and `source.txt` from the first
reproduction above, and the same `*.order2-test` files from the
order-2 section:

```bash
set -e
dd if=austen of=austen-20.cal bs=16384 skip=20 count=1
for f in *.order2-test; do
  for seed in 73 101 199; do
    "$B" --mix-recent-order2 "$seed/base.synthera" austen-20.cal "$f" source.txt
  done
done
```

Check `order2_bpb`, `blend_bpb` and `fixed_005_bpb`. The 0% endpoint
matched standalone order-2 scores to all six printed decimals in all
24 runs.

## Does the order-2 blend gain require neural session history?

Almost none of the measured gain did. Reset the frozen Synthera
session before each prediction but still supply the previous byte.
The two count caches retain their ordinary history. Both blends
selected 3% neural weight using the same independent calibration
stream, with a separate fit of the weight for each variant and seed.

| 16 KiB excerpt | Order 2 | + full neural session | + previous-byte-only neural |
| --- | ---: | ---: | ---: |
| Austen block 12 | 3.301884 | 3.247137 | 3.247318 |
| Austen block 28 | 3.250394 | 3.203220 | 3.203400 |
| Doyle block 12 | 3.367460 | 3.305761 | 3.305800 |
| Doyle block 28 | 3.312753 | 3.271473 | 3.271765 |
| Darwin block 5 | 3.174152 | 3.137987 | 3.138265 |
| Darwin block 9 | 3.140427 | 3.103348 | 3.103635 |
| Du Bois block 5 | 3.331552 | 3.279759 | 3.279979 |
| Du Bois block 9 | 3.328522 | 3.280554 | 3.280850 |

Blend columns average seeds 73, 101 and 199. Resetting retained
99.5% of the mean improvement over counts alone (0.047017 versus
0.047238 BPB). The per-run difference, reset minus full, ranged from
−0.000022 to +0.000873 BPB. The full blend won 17 comparisons, the
reset blend won six, and one tied at the reported precision. The
count-only endpoint was unchanged, and both neural-only endpoints
matched the standalone `context_reset` example at six decimals in
all 24 cases.

This isolates whether retained **neural session** context is needed
for the gain in this mixture, not whether the complete predictor has
memory: the count baseline still adapts, and resetting restarts
neural routing as well as the hidden states. The remaining gain can
come from the learned one-byte-conditional probabilities; this does
not establish that simpler static smoothing can reproduce it. These
are the same short historical-English excerpts and frozen small
checkpoints as the original blend, not a general test of recurrent
memory or a runtime benchmark.

Using the same input files, binaries and checkpoints as above, rerun
both arms with separate calibration:

```bash
for f in *.order2-test; do
  for seed in 73 101 199; do
    for mode in --mix-recent-order2 --mix-recent-order2-reset; do
      "$B" "$mode" "$seed/base.synthera" austen-20.cal "$f" source.txt
    done
  done
done
```

## Can static smoothing replace the previous-byte neural blend?

A frozen unigram mixture recovered **77–95%** of the previous-byte
neural blend's gain across the eight excerpts, without evaluating any
neural weights. The neural blend still scored 0.0019–0.0142 BPB
better on the three-seed means, and its lead was positive for all 24
seed/excerpt comparisons. The unigram mixture beat the frozen bigram
mixture on every excerpt.

| 16 KiB excerpt | Order 2 | + frozen unigram | + frozen bigram | + previous-byte neural |
| --- | ---: | ---: | ---: | ---: |
| Austen block 12 | 3.301884 | 3.259327 | 3.278474 | 3.247318 |
| Austen block 28 | 3.250394 | 3.213478 | 3.227800 | 3.203400 |
| Doyle block 12 | 3.367460 | 3.319965 | 3.338289 | 3.305800 |
| Doyle block 28 | 3.312753 | 3.273702 | 3.284594 | 3.271765 |
| Darwin block 5 | 3.174152 | 3.144716 | 3.163105 | 3.138265 |
| Darwin block 9 | 3.140427 | 3.108895 | 3.123882 | 3.103635 |
| Du Bois block 5 | 3.331552 | 3.286924 | 3.301842 | 3.279979 |
| Du Bois block 9 | 3.328522 | 3.284382 | 3.306067 | 3.280850 |

These are separate output mixtures: unigram or bigram mass is added
to the same order-2 predictor, not used to change either rolling
cache. Both frozen count components fit only the same Shakespeare
prefix. On Austen block 20, the 26-point grid used for the neural
mixture selected 4% unigram and 10% bigram. Each cache starts empty
and scores before observing the next byte. The unblended endpoint
matched the standalone order-2 score to six printed decimals on
every excerpt.

The residual neural lead is over these particular cheap controls,
not all statistical smoothing. No test excerpt was used for
calibration, but the excerpts are reused historical English, and
these measurements compare prediction loss, not CPU time or memory.

Build with `cargo build --locked --release --example byte_bigram`.
Keep the same `*.order2-test`, `austen-20.cal`, `source.txt` and
absolute example binary path `B` as above:

```bash
for f in *.order2-test; do
  "$B" --mix-order2-counts austen-20.cal "$f" source.txt
done
```

## Does the neural edge transfer to code and technical documentation?

Yes on these four new excerpts. The previous-byte neural mixture
beat the best static mixture in all 12 seed/excerpt comparisons.
Its lead on the three-seed means was 0.052–0.078 BPB, compared with
0.0019–0.0142 BPB on the book excerpts above. For these two files,
mixing in a frozen bigram actually increased loss compared with
order 2 alone.

| 16 KiB excerpt | Order 2 | + frozen unigram | + frozen bigram | + previous-byte neural |
| --- | ---: | ---: | ---: | ---: |
| Rust parser block 1 | 2.728545 | 2.630248 | 2.748782 | 2.578705 |
| Rust parser block 3 | 2.558436 | 2.455854 | 2.573004 | 2.390648 |
| CommonMark block 1 | 2.624733 | 2.567576 | 2.652210 | 2.497719 |
| CommonMark block 3 | 2.942279 | 2.853294 | 2.949018 | 2.775400 |

Hold the fitting and calibration protocol fixed. The baseline and
frozen comparators fit the same first 128 KiB of Shakespeare. Start
each test excerpt with empty count caches, and select all blend
weights on Austen block 20. This transfers 4% frozen unigram, 10%
frozen bigram and 3% previous-byte neural; no weight is selected on
either new text. Score the next byte before updating the count
cache, as above.

Use these two untouched raw files. Do not normalize whitespace or
line endings. Excerpt indices are zero-based 16 KiB blocks.

- [Rust 1.85.0 expression parser source](https://raw.githubusercontent.com/rust-lang/rust/4d91de4e48198da2e33413efdcd9cd2cc0c46688/compiler/rustc_parse/src/parser/expr.rs), saved as `rust-expr`.
  SHA-256: `e67e7080bf951f320b6d7d1826a719e26a6dce47692fb3b6497b00d074d41fcd`.
- [CommonMark 0.31.2 specification and examples](https://raw.githubusercontent.com/commonmark/commonmark-spec/9103e341a973013013bb1a80e13567007c5cef6f/spec.txt), saved as `commonmark`.
  SHA-256: `257c41ad946f7a1414a499aca402a1aa8fdac3678532266611348c1cf54f4b80`.

This is a cross-domain check on one Rust file and one specification,
not a representative code or documentation benchmark. The
comparison gives both static controls the same out-of-domain
fitting and calibration as the neural blend; it does not show that
the neural mixture would still win with in-domain statistical
priors. The result also does not require a retained neural session
or measure runtime.

With the same `source.txt`, `austen-20.cal`, `B` and three
Shakespeare-only seed checkpoints as above, run from scratch:

```bash
set -e
for corpus in rust-expr commonmark; do
  for block in 1 3; do
    f="$corpus-$block.transfer-test"
    dd if="$corpus" of="$f" bs=16384 skip="$block" count=1
    test "$(wc -c < "$f")" -eq 16384
    "$B" --recent-order2 "$f" source.txt
    "$B" --mix-order2-counts austen-20.cal "$f" source.txt
    for seed in 73 101 199; do
      "$B" --mix-recent-order2-reset "$seed/base.synthera" austen-20.cal "$f" source.txt
    done
  done
done
```

The order-2 endpoint matched the standalone score to six decimals
for both static mixtures and every neural run.

## Can the previous-byte neural blend skip repeated inference?

The frozen, reset-mode neural predictor receives only the previous
byte (or the start marker) and a fresh session. Memoize its original
256 f32 probabilities for each input **on first use**, then reuse
that row across calibration and testing. Only model predictions are
shared: the calibration and test count caches remain separate and
start empty. The full-session mode still runs the recurrent model
for every byte. The memo is ephemeral: at most 257 KiB of floats,
plus 257 optional pointers and allocation overhead, with no change
to the checkpoint format.

A test compares all 257 rows bit for bit with fresh direct predictions,
including warm lookups. It also compares reset-mode loss against
direct scoring, including a nonzero blend. The benchmark's standard
output matched byte for byte for every release run, including all
reported losses, selected weights, and full-session controls.

### End-to-end timing

Paired release binaries built with Rust 1.85 on a Linux AMD EPYC
9V74 worker. The direct control is the parent revision, `8983800`.
Times include process startup, fitting the 128 KiB count prior,
calibration and scoring. Exclude one untimed invocation per binary,
then alternate which binary runs first. Rows are medians of nine
pairs at width 8 and seven at the larger widths. Width 8 is the
trained seed-73 checkpoint above; widths 32 and 64 are initialized
models used only to test timing. All use two groups and one active
group.

| Width | Calibration / test | Direct ms | Memoized ms | Speedup |
| --- | --- | ---: | ---: | ---: |
| 8 | 1 B / 1 B Rust | 2.638 | 2.564 | 1.03× |
| 8 | 64 B / 64 B Rust | 3.428 | 2.742 | 1.25× |
| 8 | 1 KiB / 1 KiB Rust | 12.199 | 3.810 | 3.20× |
| 8 | 16 KiB / 16 KiB Rust | 158.672 | 11.078 | 14.32× |
| 8 | 16 KiB / full Rust file | 789.167 | 43.281 | 18.23× |
| 8 | 16 KiB / 16 KiB CommonMark | 148.751 | 11.354 | 13.10× |
| 32 | 16 KiB / 16 KiB Rust | 431.844 | 13.608 | 31.73× |
| 64 | 16 KiB / 16 KiB Rust | 604.918 | 14.949 | 40.47× |

A 1-byte pair was process-startup limited; 64-byte streams showed a
small benefit and the 1 KiB result was clearly faster. At a fixed
16 KiB calibration, the difference between the full-file and 16 KiB
test medians gives an approximate incremental rate of 0.25 MB/s
direct versus 4.85 MB/s memoized. This is a wall-clock slope, not an
isolated hot-loop measurement.

The 16 KiB Austen/Rust pair needed 94 rows (94 KiB of float payload)
for 32,768 predictions, and the Austen/CommonMark pair needed 120.
In a separate 15-repeat setup measurement at width 8, with a fresh
lazy model per repeat, filling the 94 observed rows in input order
took a median 0.45 ms; filling all 257 sequentially took 1.28 ms.
This times fresh-session construction, inference and boxing, and
includes any lazy weight loads during prediction, not checkpoint open
time.

The full-session control kept identical scores, but its wall time
was 2.8–4.2% higher across the three widths in this sweep. The
speedup claim is for the reset-mode research example only, not the
core model or stateful inference.

To reproduce, build the release example in both revisions, copy
their binaries to distinct paths, and prepare the inputs as above.
Calibration uses a prefix of the usual Austen block 20. For Rust use
a same-length prefix beginning at byte 0, or the entire source file
for the full-file test. For CommonMark use block 1. Time repeated
commands of this form with either binary `B` and the same checkpoint:

```bash
head -c 16384 rust-expr > rust-first-16k
"$B" --mix-recent-order2-reset 73/base.synthera austen-20.cal rust-first-16k source.txt
```

For the width controls, initialize with `--groups 2 --active 1
--chunk 32 --seed 73` and the chosen width without training. To
measure row setup separately, open the frozen model, then time one
fresh session, prediction and boxed f32 row per distinct input
(including the file-start marker); exclude opening the checkpoint.

## Does the neural edge survive matched in-domain priors?

Not on these four Rust parser excerpts. With the same amount of
parser source available to every predictor, **the frozen unigram
blend beat the previous-byte neural blend in all 12 paired runs**.
The unigram lead on the three-seed means was 0.0066–0.0089 BPB. Both
still improved on bare order 2. The book-fitted neural blend had
beaten the book-fitted static blend on these same test bytes, but
even bare parser-fitted order 2 beat that book-fitted neural blend
on all four excerpts.

| Test excerpt | Parser order 2 | Parser + unigram | Parser + bigram | Parser + neural | Book + unigram | Book + neural |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Expression block 1 | 2.453524 | 2.422577 | 2.438524 | 2.431463 | 2.630226 | 2.578710 |
| Expression block 3 | 2.265117 | 2.229986 | 2.239528 | 2.236557 | 2.455827 | 2.390646 |
| Type block 0 | 2.657078 | 2.617803 | 2.634075 | 2.625655 | 2.881754 | 2.816899 |
| Type block 1 | 2.640931 | 2.608430 | 2.616220 | 2.615614 | 2.871159 | 2.806331 |

Unigram is the best static blend in both arms; neural values are
three-seed means. Independent calibration coincidentally chose
the same weights for both arms: 4% unigram, 10% bigram and 3%
neural on every seed. These comparisons match data budgets, not
model capacity or compute.

Match the amount of offline data exactly: all 130,905 raw bytes
of `item.rs` for the parser arm, versus the first 130,905 bytes
of Shakespeare for the book arm. Both the frozen count priors and
the three neural checkpoints get the corresponding fit file. The
parser arm calibrates on the first 16 KiB of `stmt.rs`; the book
arm uses Austen block 20. Test neither on a training or calibration
file. Both score before observing each target, preserve their
separate online count histories within the test, and use a
previous-byte-only neural predictor. Seeds and hyperparameters
are unchanged from the earlier experiment.

Use the expression parser file pinned above and these files from the
same Rust commit. Keep the raw bytes:

- [Item parser](https://raw.githubusercontent.com/rust-lang/rust/4d91de4e48198da2e33413efdcd9cd2cc0c46688/compiler/rustc_parse/src/parser/item.rs), saved as `rust-item`.
  SHA-256: `11adee287753b4247b0d07761286ee5ce05ce4d04686782459264e99e97606a9`.
- [Statement parser](https://raw.githubusercontent.com/rust-lang/rust/4d91de4e48198da2e33413efdcd9cd2cc0c46688/compiler/rustc_parse/src/parser/stmt.rs), saved as `rust-stmt`.
  SHA-256: `a12550346a25e3e15900fc35cad5db83cb5f91506ba4806a7095a6da3dcbb2a2`.
- [Type parser](https://raw.githubusercontent.com/rust-lang/rust/4d91de4e48198da2e33413efdcd9cd2cc0c46688/compiler/rustc_parse/src/parser/ty.rs), saved as `rust-ty`.
  SHA-256: `32d176cefb04b70cea417f0dc5852f50ff89796dd94325e6457f459c4ea4400a`.

This is a same-crate transfer with two held-out files, not a broad
comparison across programming languages or a test of full neural
state. The neural predictor does not learn from the test stream.
The order-2 count predictor still learns online in both mixtures.

With `S` and `B` set to the absolute release binary paths, run in
a fresh scratch directory:

```bash
set -e
cp rust-item rust-fit
test "$(wc -c < rust-fit)" -eq 130905
head -c 130905 shakespeare > book-fit
head -c 16384 rust-stmt > rust-cal
dd if=austen of=book-cal bs=16384 skip=20 count=1
for fit in rust book; do
  for seed in 73 101 199; do
    dir="$fit-$seed"
    mkdir "$dir"
    "$S" init --groups 2 --active 1 --width 8 --chunk 32 --seed "$seed" \
      --out "$dir/init.synthera"
    "$S" train --model "$dir/init.synthera" --data "$fit-fit" \
      --out "$dir/base.synthera" --epochs 1 --lr 0.04
  done
done
for corpus in expr ty; do
  case "$corpus" in expr) blocks='1 3' ;; ty) blocks='0 1' ;; esac
  for block in $blocks; do
    f="$corpus-$block.parser-test"
    dd if="rust-$corpus" of="$f" bs=16384 skip="$block" count=1
    test "$(wc -c < "$f")" -eq 16384
    for fit in rust book; do
      "$B" --recent-order2 "$f" "$fit-fit"
      "$B" --mix-order2-counts "$fit-cal" "$f" "$fit-fit"
      for seed in 73 101 199; do
        "$B" --mix-recent-order2-reset "$fit-$seed/base.synthera" \
          "$fit-cal" "$f" "$fit-fit"
      done
    done
  done
done
```

Both mixture commands matched the standalone order-2 endpoint to
six printed decimals in every run.

## Do local neural updates close the gap on in-domain parser data?

Not in this single-pass test. Full updates saved 0.150–0.177 BPB
against the same frozen checkpoint in all 12 seed/excerpt runs.
They also beat readout-only updates by 0.019–0.042 BPB. But the
order-2 cache with unigram smoothing was still 1.551–2.000 BPB
ahead on the excerpt means, with a substantial lead even at the
end of each stream. Transient plasticity alone slightly increased
loss in all 12 runs.

| 16 KiB parser excerpt | Frozen | Transient only | Bias only | Readout only | Full update | Order 2 | Order 2 + unigram |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Expression block 1 | 4.354 | 4.381 | 4.245 | 4.212 | 4.182 | 2.454 | 2.423 |
| Expression block 3 | 3.939 | 3.964 | 3.848 | 3.807 | 3.781 | 2.265 | 2.230 |
| Type block 0 | 4.788 | 4.811 | 4.666 | 4.641 | 4.618 | 2.657 | 2.618 |
| Type block 1 | 4.629 | 4.651 | 4.523 | 4.493 | 4.466 | 2.641 | 2.608 |

| Last 4 KiB of excerpt | Frozen | Full update | Order 2 + unigram |
| --- | ---: | ---: | ---: |
| Expression block 1 | 3.713 | 3.468 | 2.076 |
| Expression block 3 | 4.142 | 3.877 | 2.194 |
| Type block 0 | 4.708 | 4.454 | 2.528 |
| Type block 1 | 4.772 | 4.511 | 2.601 |

Use the same in-domain fit, test files and three width-8 seed
checkpoints as above; evaluate each method independently from its
original state. Persistent updates use the existing 0.01 learning
rate, not tuned on these streams. The count mixture retains its
existing 4% unigram weight chosen on the separate statement parser
calibration. All methods score each target before observing it.
The neural columns average the three seeds; the count columns are
deterministic.

This comparison controls fitting data and access to each test byte,
not capacity or compute. It compares standalone neural adaptation
with an adapted count predictor; it does not measure whether a
locally adapting **neural component in a blend** helps. It uses a
single small architecture configuration and four 16 KiB excerpts,
so it does not rule out gains at other sizes or training budgets.

### Reproduce the online comparison

Use the preceding parser reproduction to create `rust-fit`,
`rust-cal`, the three `rust-$seed/base.synthera` checkpoints and
the four `*.parser-test` files. With the same release binaries:

```bash
set -e
for source in *.parser-test; do
  cp "$source" "$source.all"
  head -c 12288 "$source" > "$source.prefix"
  for f in "$source.all" "$source.prefix"; do
    "$B" --mix-order2-counts rust-cal "$f" rust-fit > "$f.counts.log"
    for seed in 73 101 199; do
      dir="rust-$seed"
      "$S" eval --model "$dir/base.synthera" --data "$f" > "$dir/$f.frozen.log"
      "$S" eval --model "$dir/base.synthera" --data "$f" --adaptive > "$dir/$f.transient.log"
      for mode in bias readout full; do
        opts=()
        case "$mode" in bias) opts+=(--bias-only) ;; readout) opts+=(--readout-only) ;; esac
        "$S" adapt --model "$dir/base.synthera" --data "$f" --lr 0.01 "${opts[@]}" \
          --out "$dir/$f.$mode.synthera" > "$dir/$f.$mode.log"
      done
    done
  done
done
```

Read neural `bpb`, count `order2_bpb` and
`unigram_blend_bpb`. Recover the final 4 KiB loss as
`4 × all_bpb − 3 × prefix_bpb`, with up to 0.000035 BPB error
from rounding the neural reports. Do not start a fresh predictor
on the tail; doing so would discard learned context. Adapted
checkpoints are scratch outputs and are not reused or committed.

## Do local updates help inside the two-byte blend?

A little. On the same matched parser benchmark, allowing the
stateful neural component to adapt improved on a frozen stateful
component in all 12 paired runs. The gain was 0.0014–0.0035 BPB at
the same 3% neural weight, and 0.0020–0.0045 BPB when weights were
selected independently on the calibration stream. The simpler
unigram blend still beat every adapting neural blend in this test,
by 0.0018–0.0045 BPB on the four excerpt means.

| 16 KiB parser excerpt | Order 2 | + frozen neural | + adapting neural | + frozen unigram |
| --- | ---: | ---: | ---: | ---: |
| Expression block 1 | 2.453524 | 2.429739 | 2.427043 | 2.422577 |
| Expression block 3 | 2.265117 | 2.234416 | 2.232198 | 2.229986 |
| Type block 0 | 2.657078 | 2.623729 | 2.619651 | 2.617803 |
| Type block 1 | 2.640931 | 2.614160 | 2.611783 | 2.608430 |

Neural columns average seeds 73, 101 and 199. Unlike the earlier
previous-byte-only comparator, both neural paths keep their
sessions between predictions. The adapting path uses full
`adapt_step` updates at learning rate 0.01, including its transient
traces, and blends the **pre-update** probability with the same
order-2 count probability used by the frozen path. No mixed
probabilities feed back into either learner. The two scans start
independently from the same checkpoint and empty caches: only the
selected scalar blend weights transfer from calibration to test.
The statement parser calibration selected 3% frozen neural and
4% adapting neural on all three seeds, with the same 26-point grid.

This measures the built-in online adaptation procedure as a whole,
not the contribution of transient traces or any one weight update.
It is a loss comparison on four short, previously studied excerpts,
not a compute-matched test or evidence of transfer to larger
models or other domains.

Build with `cargo build --locked --release --bin synthera --example byte_bigram`.
Reuse the same matched parser fit, calibration, checkpoints and test
files from above:

```bash
for f in *.parser-test; do
  "$B" --mix-order2-counts rust-cal "$f" rust-fit
  for seed in 73 101 199; do
    "$B" --mix-recent-order2-online "rust-$seed/base.synthera" rust-cal "$f" rust-fit
  done
done
```

Use `frozen_blend_bpb` and `online_blend_bpb` for the independently
selected weights, and the `fixed_003_bpb` fields for the matched
3% comparison. The count-only and frozen-arm reports matched
the standalone comparators to all printed decimals. The neural-only
online score matched the standalone `adapt` report within 0.000006
BPB, the combined rounding precision of the two reports.

## Does calibrating the online learning rate close the parser gap?

It narrows the gap, but does not close it. The independent statement
parser calibration selected 0.1, the highest tested and highest
accepted rate, for all three seeds. Compared with the default 0.01,
that saved 0.296–0.384 BPB on the four held-out excerpts across all
12 seed/excerpt comparisons. The order-2 unigram blend still led by
1.25–1.64 BPB on the full-excerpt means and 1.07–1.51 on the final
4 KiB means.

| Parser excerpt | Full 0.01 | Full 0.1 | Order 2 + unigram | Last 4 KiB 0.01 | Last 4 KiB 0.1 | Last 4 KiB counts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Expression block 1 | 4.182 | 3.858 | 2.423 | 3.468 | 3.148 | 2.076 |
| Expression block 3 | 3.781 | 3.481 | 2.230 | 3.877 | 3.492 | 2.194 |
| Type block 0 | 4.618 | 4.254 | 2.618 | 4.454 | 4.036 | 2.528 |
| Type block 1 | 4.466 | 4.125 | 2.608 | 4.511 | 4.096 | 2.601 |

All selections used the same 16 KiB calibration bytes, scoring each
target before an update. Average calibration losses across the
three seeds were 4.387, 4.338, 4.231, 4.090 and 3.938 BPB at rates
0.001, 0.003, 0.01, 0.03 and 0.1 respectively. Each test starts
from the original parser-fitted checkpoint and fresh session; no
weights learned during calibration are reused. The count control is
unchanged, and tail scores use the preceding prefix method. This
one-domain, one-configuration sweep neither establishes a universal
default nor supports extrapolating beyond the permitted range.

To reproduce, use the same checkpoints, Rust files, and `S` from the
preceding parser experiments. In a fresh scratch run, after creating
`rust-cal` and the `*.parser-test` files:

```bash
set -e
score() { sed -n 's/.* bpb=\([^ ]*\).*/\1/p' "$1"; }
for seed in 73 101 199; do
  base="rust-$seed/base.synthera"
  for rate in 0.001 0.003 0.01 0.03 0.1; do
    p="rate-$seed-$rate"
    "$S" adapt --model "$base" --data rust-cal --lr "$rate" --out "$p.synthera" > "$p.log"
    printf '%s %s\n' "$rate" "$(score "$p.log")"
  done > "rates-$seed.tsv"
  rate=$(sort -g -k2,2 -k1,1 "rates-$seed.tsv" | head -n1 | cut -d' ' -f1)
  for f in *.parser-test; do
    head -c 12288 "$f" > "$f.prefix"
    for part in "$f" "$f.prefix"; do
      "$S" adapt --model "$base" --data "$part" --lr "$rate" \
        --out "$part.calibrated-$seed.synthera" > "$part.calibrated-$seed.log"
    done
  done
done
```

Repeat with the fixed 0.01 control as in the prior online test.

## Does the parser-selected rate transfer to books and wider models?

On these excerpts it does. Keeping the parser-selected 0.1 rate
fixed, without retuning on books, improved on 0.01 in all 24
seed/excerpt/width comparisons. The mean improvement was 0.378 BPB
at width 8 and 0.208 BPB at width 32. The final 4 KiB improved
in all 24 runs too. The order-2 unigram blend still won on every
excerpt, and the width-32 neural model did not beat width 8 under
this one-epoch, equal-data offline budget.

| 16 KiB excerpt | Width 8, 0.01 | Width 8, 0.1 | Width 32, 0.01 | Width 32, 0.1 | Order 2 + unigram |
| --- | ---: | ---: | ---: | ---: | ---: |
| Austen block 12 | 4.834 | 4.492 | 4.859 | 4.664 | 3.259 |
| Austen block 28 | 4.725 | 4.351 | 4.751 | 4.555 | 3.213 |
| Doyle block 12 | 4.803 | 4.407 | 4.830 | 4.607 | 3.320 |
| Doyle block 28 | 4.758 | 4.356 | 4.786 | 4.568 | 3.274 |

Across individual seeds, the whole-stream gain was 0.264–0.494
BPB at width 8 and 0.178–0.246 at width 32. The final 4 KiB gain
was 0.375–0.804 and 0.159–0.338 BPB respectively, using the same
prefix subtraction as above. This measures the fixed rate transfer,
not an optimum on these books. The excerpts are reused from earlier
English experiments, but none contributed to selecting the rate.
Only width changed between model shapes, not the number of groups,
routing interval, fit bytes, or initial training passes. This is
not a recommendation to change the production default.

Use the pinned Shakespeare, Austen and Doyle raw inputs above,
the same absolute release binary paths `S` and `B`, and a fresh
scratch directory to reproduce:

```bash
set -e
head -c 131072 shakespeare > source.txt
dd if=austen of=book-cal bs=16384 skip=20 count=1
for width in 8 32; do
  for seed in 73 101 199; do
    d="w$width-$seed"; mkdir "$d"
    "$S" init --groups 2 --active 1 --width "$width" --chunk 32 --seed "$seed" --out "$d/init.synthera"
    "$S" train --model "$d/init.synthera" --data source.txt --out "$d/base.synthera" --epochs 1 --lr 0.04
  done
done
for author in austen doyle; do
  for block in 12 28; do
    stem="$author-$block"
    dd if="$author" of="$stem.all" bs=16384 skip="$block" count=1
    head -c 12288 "$stem.all" > "$stem.prefix"
    for f in "$stem.all" "$stem.prefix"; do
      "$B" --mix-order2-counts book-cal "$f" source.txt
      for width in 8 32; do
        for seed in 73 101 199; do
          d="w$width-$seed"
          for rate in 0.01 0.1; do
            "$S" adapt --model "$d/base.synthera" --data "$f" --lr "$rate" \
              --out "$d/$f.$rate.synthera"
          done
        done
      done
    done
  done
done
```

## Does fast online adaptation still help after more replay?

The 0.1 online rate helped all 12 seed/excerpt comparisons after
one replay pass, but hurt 11 of 12 after twelve passes. The same
11 comparisons worsened on the final 4 KiB, so the reversal is
not just an early-stream penalty. The zero-update model after
twelve passes was better than the online model at one pass, but
it still lost to an order-2 count predictor on every seed and excerpt.

| 16 KiB excerpt | 1 pass frozen | 1 pass online | 4 passes frozen | 4 passes online | 12 passes frozen | 12 passes online | Order 2 + unigram |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Austen block 12 | 4.602 | 4.292 | 3.953 | 3.893 | 3.636 | 3.671 | 3.184 |
| Austen block 28 | 4.496 | 4.160 | 3.783 | 3.786 | 3.547 | 3.600 | 3.145 |
| Doyle block 12 | 4.559 | 4.201 | 3.857 | 3.826 | 3.589 | 3.611 | 3.251 |
| Doyle block 28 | 4.523 | 4.147 | 3.779 | 3.774 | 3.550 | 3.585 | 3.224 |

Each cell is bits per byte (BPB, lower is better), averaged over
seeds 73, 101 and 199 except for the deterministic count control.
At one pass, online saved 0.243–0.438 BPB per seed/excerpt over
frozen; at four passes it helped 8 of 12 and at twelve only one
(Doyle block 12, seed 73, by 0.003 BPB). The twelve-pass frozen
model remained 0.326–0.452 BPB behind counts on the excerpt means.
Both predictors saw the same unique fit bytes, but their compute
and repeat exposures were not matched. The two English books and
one small model shape do not establish a universal replay or rate
schedule. In particular, this comparison did not test smaller
online rates after replay.

Reproduce from the pinned Shakespeare, Austen and Doyle inputs
above. Use the absolute release binary paths `S` and `B` in a
fresh scratch directory. This reuses the width-8
[replay protocol](CROSS_DOMAIN_ADAPTATION.md#does-replaying-the-same-adaptation-text-close-the-gap):
each pass uses the same 64 KiB at 0.01, starts a fresh session and
carries only the checkpoint forward. Block 20 of each author is
used only to select the count predictor's unigram blend weight.
Test adaptation starts from a fresh copy of the selected checkpoint
and scores each target before its update. No test weights carry
across excerpts or into the replay sequence.

```bash
set -e
head -c 131072 shakespeare > source
for author in austen doyle; do
  dd if="$author" of="$author.replay" bs=16384 skip=4 count=4
  dd if="$author" of="$author.cal" bs=16384 skip=20 count=1
  for block in 12 28; do
    stem="$author-$block"
    dd if="$author" of="$stem.all" bs=16384 skip="$block" count=1
    head -c 12288 "$stem.all" > "$stem.prefix"
    for f in "$stem.all" "$stem.prefix"; do
      "$B" --mix-order2-counts "$author.cal" "$f" source "$author.replay" > "$f.count"
    done
  done
done
for seed in 73 101 199; do
  d="replay-$seed"; mkdir "$d"
  "$S" init --groups 2 --active 1 --width 8 --chunk 32 --seed "$seed" --out "$d/init.synthera"
  "$S" train --model "$d/init.synthera" --data source --epochs 1 --lr 0.04 --out "$d/base.synthera"
  for author in austen doyle; do
    checkpoint="$d/base.synthera"
    for pass in {1..12}; do
      next="$d/$author-$pass.synthera"
      "$S" adapt --model "$checkpoint" --data "$author.replay" --lr 0.01 --out "$next"
      checkpoint="$next"
      case "$pass" in 1|4|12)
        for f in "$author"-{12,28}.{all,prefix}; do
          "$S" eval --model "$checkpoint" --data "$f" > "$d/$f.$pass.frozen"
          "$S" adapt --model "$checkpoint" --data "$f" --lr 0.1 \
            --out "$d/$f.$pass.synthera" > "$d/$f.$pass.online"
        done ;;
      esac
    done
  done
done
```

Use `unigram_blend_bpb` from the count log and `bpb` from the
neural logs. Subtract three times the first 12 KiB BPB from four
times the full 16 KiB BPB for each final-4-KiB comparison.

## Can a smaller online rate help after twelve replay passes?

Yes, on four different held-out book excerpts. After twelve
passes, the fixed 0.01 rate improved on frozen evaluation in all
12 seed/excerpt comparisons by 0.015–0.222 BPB. The same
comparisons favored 0.1 in only two cases. Selecting a rate on
separate calibration text also helped in all 12 comparisons,
but did not improve on fixed 0.01 on average at twelve passes.

| Replay passes | Frozen | Fixed 0.01 | Fixed 0.1 | Calibration-selected |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4.5820 | 4.5523 | 4.2617 | 4.2617 |
| 4 | 3.8884 | 3.8701 | 3.8693 | 3.8607 |
| 12 | 3.6402 | 3.5980 | 3.6569 | 3.5994 |

Each cell averages BPB across seeds 73, 101 and 199 and 16 KiB
blocks 16 and 32 from each book. The calibration choices after
one pass were all 0.1. After four passes they were 0.1 three
times, 0.01 twice and frozen once. After twelve, 0.01 was
selected four times, 0.003 once (Austen seed 199) and 0.03 once
(Doyle seed 199). The separately calibrated order-2 unigram
blend remained ahead: 3.190, 3.201, 3.219 and 3.265 BPB on
Austen 16/32 and Doyle 16/32 respectively.

This tests a narrower claim than a rate schedule: after the
same fixed offline replay protocol, smaller test-time updates
can still be useful. Selection used same-author text and one
model shape, and the calibration sweep cost is not included in
the loss comparison. The tested 0.01 is already the CLI default;
there is no change to production behavior.

Run the preceding replay procedure in a fresh directory to
produce the named checkpoints. With the same pinned input files
and binary paths, compare rates as follows. Block 20 calibrates
the rate independently per author, seed and checkpoint. Blocks
16 and 32 are untouched by replay or calibration. Each call
starts from the original checkpoint, not the calibration output.

```bash
set -e
score() { sed -n 's/.* bpb=\([^ ]*\).*/\1/p' "$1"; }
for author in austen doyle; do
  for block in 16 32; do
    f="$author-$block"
    dd if="$author" of="$f" bs=16384 skip="$block" count=1
    "$B" --mix-order2-counts "$author.cal" "$f" source "$author.replay" > "$f.count"
  done
done
score_rate() {
  local model="$1" data="$2" lr="$3" out="$4"
  if [[ "$lr" == 0 ]]; then
    "$S" eval --model "$model" --data "$data" > "$out.log"
  else
    "$S" adapt --model "$model" --data "$data" --lr "$lr" \
      --out "$out.synthera" > "$out.log"
  fi
}
for seed in 73 101 199; do
  for author in austen doyle; do
    for pass in 1 4 12; do
      d="replay-$seed/$author-$pass"
      for lr in 0 0.003 0.01 0.03 0.1; do
        score_rate "$d.synthera" "$author.cal" "$lr" "$d.cal-$lr"
        printf '%s %s\n' "$lr" "$(score "$d.cal-$lr.log")"
      done > "$d.grid"
      lr=$(sort -g -k2,2 -k1,1 "$d.grid" | head -n1 | cut -d' ' -f1)
      for block in 16 32; do
        for pair in frozen:0 default:0.01 fast:0.1 "selected:$lr"; do
          score_rate "$d.synthera" "$author-$block" "${pair#*:}" "$d.$block.${pair%:*}"
        done
      done
    done
  done
done
```

## Which weights still need online updates after replay?

After twelve replay passes, readout-only updates recovered about
87% of the mean full-update improvement on the four held-out
book excerpts. Bias-only recovered 75%, and session-local
plasticity alone recovered 31%. Full updates beat readout-only
in 10 of 12 comparisons, by at most 0.031 BPB. The two exceptions
favored readout-only by less than 0.002 BPB.

| 16 KiB excerpt | Frozen | Transient only | Bias only | Readout only | Full |
| --- | ---: | ---: | ---: | ---: | ---: |
| Austen block 16 | 3.6638 | 3.6447 | 3.5967 | 3.5866 | 3.5750 |
| Austen block 32 | 3.6303 | 3.6156 | 3.6091 | 3.6067 | 3.6033 |
| Doyle block 16 | 3.5962 | 3.5856 | 3.5781 | 3.5745 | 3.5700 |
| Doyle block 32 | 3.6704 | 3.6620 | 3.6495 | 3.6454 | 3.6436 |

Cells are mean held-out bits per byte across seeds 73, 101 and
199. The mean loss penalty for restricting full updates to the
readout was 0.0053 BPB for whole excerpts and 0.0067 BPB for the
final 4 KiB. All persistent-update modes retain the same type of
session-local plasticity, so the mode comparison is about the
scope of persistent updates, not whether to enable transient
plasticity. The earlier order-2 count baseline still beats all
modes on every excerpt mean.

On the seed-73 Austen block 16 spot check, readout-only delivered
312,388 bytes/s versus 223,380 for full updates (about 40% faster).
Bias-only ran at 362,786 bytes/s. These are medians of nine
CPU-pinned, rotating-order Linux release runs on AMD EPYC 9V74,
after one warmup per mode, using the CLI's stream throughput.
That is a one-checkpoint speed spot check, not a general CPU or
Windows performance claim. No default changes follow from it.

Use the preceding replay and calibration protocols to prepare
`replay-$seed/$author-12.synthera` and the test files
`austen-{16,32}` and `doyle-{16,32}`; the calibrated rates are
not needed. Compare held-out loss using this additional loop:

```bash
set -e
for f in {austen,doyle}-{16,32}; do
  head -c 12288 "$f" > "$f.scope-prefix"
  for part in "$f" "$f.scope-prefix"; do
    for seed in 73 101 199; do
      model="replay-$seed/${f%-*}-12.synthera"
      p="replay-$seed/$part.scope"
      "$S" eval --model "$model" --data "$part" > "$p.frozen"
      "$S" eval --model "$model" --data "$part" --adaptive > "$p.transient"
      for mode in bias readout full; do
        opts=()
        case "$mode" in bias) opts+=(--bias-only) ;; readout) opts+=(--readout-only) ;; esac
        "$S" adapt --model "$model" --data "$part" --lr 0.01 "${opts[@]}" \
          --out "$p.$mode.synthera" > "$p.$mode"
      done
    done
  done
done
```

Score the first 12 KiB separately only to obtain the last 4 KiB
by prefix subtraction, as above. For the timing spot check,
use the same release binary and seed-73 Austen block 16, warm up
each update mode once, then repeat in nine rounds. Rotate the
order among bias/readout/full, readout/full/bias and full/bias/readout.
Pin to one CPU if available and use a new scratch output for
every measurement.
