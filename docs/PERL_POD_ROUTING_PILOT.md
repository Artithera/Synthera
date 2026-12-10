# Offline pilot: routing width on Perl documentation

Question: at a fixed model size and input budget, can sparse routing
improve its speed/quality tradeoff on unseen files outside the prior cache
benchmarks? Compare 1, 2, and 4 active groups out of 4 with width 16,
chunk 32, learning rate 0.04, and seeds 73, 101, 199. Measure after one
and six total passes; hold out entire documents. Score each held-out file
with a fresh frozen session and cache capacity four for every arm. Use a
frozen first-order byte count reference fit to the same unique training bytes.
Measure single-core final evaluations; no corpus downloads or model changes.

## Held-out loss

| Training passes | Held-out document | One active | Two active | Four active |
| ---: | --- | ---: | ---: | ---: |
| 1 | Localization article | 5.40737 | 5.40726 | 5.40694 |
| 1 | POD subclassing manual | 5.57736 | 5.57727 | 5.57694 |
| 6 | Localization article | 4.88984 | 4.88959 | 4.88721 |
| 6 | POD subclassing manual | 5.08024 | 5.07742 | 5.07260 |
| First-order reference | Localization article | 4.10056 | | |
| First-order reference | POD subclassing manual | 4.26422 | | |

Cells are mean bits per byte across three initialization seeds, except the
deterministic count reference. One active loses to four on all six seed/file
pairs at pass six, by 0.00064 to 0.01023 BPB (mean 0.00514). One versus two
changes sign across pairs. All recurrent arms at both checkpoints have the
same top-1 accuracy at displayed precision: 15.82% and 14.50%. The count
reference, at 22.27% and 21.45%, is much stronger on these files. Its 57,688
reported heap bytes and the model's 138,564 checkpoint bytes measure
different things; neither is peak RSS.

Every arm had 34,628 parameters and identical initial weights within seed;
only the active-count byte and checksum differ in the initial checkpoints.
All see 74,762 fit bytes per pass, in the same file order. Matching passes
does not match compute, gradient behavior, projection scaling or routing
coverage. The earlier literary intermediate-budget comparison found
larger and training-dependent differences; these two Perl documentation
files do not establish a generally safe one-group default. A stronger test
is loss at the same CPU training budget, on a separately sourced prose
corpus, after the model is more competitive with the count reference.

## CPU cost

| Seed | One active CPU seconds | Two active CPU seconds | Four active CPU seconds |
| ---: | ---: | ---: | ---: |
| 73 | 0.1984 | 0.2990 | 0.4326 |
| 101 | 0.1996 | 0.2788 | 0.4669 |
| 199 | 0.1917 | 0.2814 | 0.4551 |

For pass-six checkpoints, median of six evaluation processes per arm and
seed, Rust 1.85.0 release, one pinned AMD EPYC 9V74 Linux CPU. Evaluate the
whole held-out directory (70,204 bytes; sessions reset between files),
warm each arm once, then run all six permutations of active counts
within each seed. Measure process user plus system CPU time, including
checkpoint load. One active scored 2.18–2.37× as many bytes per CPU second
as four active. All evaluation runs kept all four groups resident; this
is not a cold-cache, lower-memory or general throughput result.

## Reproduce

Use the installed Perl 5.40.1 POD files, unmodified. In a new working
directory, verify the copied files match these digests:

```text
7b8c4b3e3b221e4f741ee17ea6078541bb1eb2a2d32a4aeef328bee2a63116ad  fit/compress.pod
90101bd4719f8d381b162eb5508ecf95aa7601ad1088d0453b182c9789917f4b  fit/encode.pod
a6a0b9f2039eea6932e362ab27ba254adc1f7ded9e7a270a97b773a32c0cb9d4  fit/version.pod
ee6fec798ccf976accf7be75049d2e8b1081ea2dd966d41c162d37c4bfab86a7  heldout/localization.pod
459dd2f50584ec33c518fa63fecc4b07181d1135a60eece8a7b2c0f28fea47ec  heldout/pod.pod
```

Build with `cargo build --release --locked --bin synthera --example byte_bigram`.
Point `S` and `B` at the resulting CLI and first-order example. Set `P` to the
installed Perl library root. The exact-file and indexed-passage audit
passed on this split; it cannot rule out shorter or paraphrased overlap.

```bash
set -eu
mkdir fit heldout
cp "$P/IO/Compress/FAQ.pod" fit/compress.pod
cp "$P/Encode/Supported.pod" fit/encode.pod
cp "$P/version/Internals.pod" fit/version.pod
cp "$P/Locale/Maketext/TPJ13.pod" heldout/localization.pod
cp "$P/Pod/Simple/Subclassing.pod" heldout/pod.pod
"$S" audit-split --train fit --eval heldout --check-passages
for f in heldout/*; do "$B" "$f" fit/*; done
for seed in 73 101 199; do
  for active in 1 2 4; do
    d="$seed-$active"
    mkdir "$d"
    "$S" init --groups 4 --active "$active" --width 16 --chunk 32 \
      --seed "$seed" --out "$d/init.synthera"
    "$S" train --model "$d/init.synthera" --data fit --epochs 1 \
      --lr 0.04 --out "$d/p1.synthera"
    "$S" train --model "$d/p1.synthera" --data fit --epochs 5 \
      --lr 0.04 --out "$d/p6.synthera"
    for p in p1 p6; do
      for f in heldout/*; do
        "$S" eval --model "$d/$p.synthera" --data "$f" --cache-groups 4
      done
    done
  done
done
```

## Similar total loss can hide different prediction mechanisms

To test whether the narrow loss gap meant that one and four active groups
made equally useful use of context, reuse the checkpoints above. Score the
two original held-out files plus two additional Perl documentation inputs.
Compare normal frozen scoring, scoring only the checkpoint's global byte
bias, and scoring after resetting the session before every byte. The reset
still passes the previous observed byte, but also clears routing and
surprise state; it is not an isolated ablation of synaptic memory.
Bias-only scoring is a readout counterfactual, not a new training run.

| Six-pass evaluation | Active groups | Bias-only minus full BPB | Reset-every-byte minus full BPB |
| --- | ---: | ---: | ---: |
| Original holdouts | 1 | +0.01646 | +0.02145 |
| Original holdouts | 2 | +0.03124 | +0.03227 |
| Original holdouts | 4 | +0.08237 | +0.07543 |
| New holdouts | 1 | +0.06208 | +0.04807 |
| New holdouts | 2 | +0.08234 | +0.06743 |
| New holdouts | 4 | +0.14035 | +0.12108 |

Each cell averages two files × three seeds, with equal weighting.
Larger positive values mean the omitted path helped more in the
ordinary forward pass. The four-active model loses more from each
ablation than the one-active arm in all 12 six-pass seed/file pairs.
Yet in all 12 pairs, the one-active global bias alone is better:
by 0.06078 BPB on average on the original files and 0.07958 on
the new ones. The four-active full model's larger gain over its own bias offsets
this disadvantage (0.06591 and 0.07826 BPB respectively).
The full-model gap, one minus four, is therefore only +0.00514 BPB
on the originals and -0.00132 on the new files. At pass one the
mean gains over bias are below 0.0015 BPB in each arm on both file
pairs. Equal total loss did not imply equal reliance on history.

This comparison does not identify why the bias differs after training.
Active count changes routing, projection scaling and the gradients.
It also does not imply the one-active model cannot learn context given
more compute. The first-order reference still beats every full-model
seed/arm on the two new inputs (reference 4.21414 and 4.25988 BPB versus
best observed full 4.95709 and 5.08094). The useful next comparison is
whether the stronger context path overtakes the cheaper path when
training is matched by CPU, not just passes, on additional sources.

### Reproduce the readout check

Using the same local Perl source tree and fit files, add the following
inputs without putting them in the fit directory:

```bash
mkdir fresh
dd if="$P/pod/perldiag.pod" of=fresh/diagnostics.pod bs=16384 skip=1 count=2
cp "$P/ExtUtils/MakeMaker/FAQ.pod" fresh/makemaker.pod
"$S" audit-split --train fit --eval fresh --check-passages
for f in fresh/*; do "$B" "$f" fit/*; done
```

```text
34fe76e70daca0b5f381b77f0cb126729a884b900b50a5401c48db61d3c08bb0  fresh/diagnostics.pod
3c78551bfd89c6dd9126aad82b59a943ecfe3de8cad1e1f90b1ed235c8fb3dbd  fresh/makemaker.pod
```

Build `cargo build --locked --release --example context_reset`.
Run `context_reset MODEL heldout/* fresh/*` for every seed, active
count and saved pass-one/pass-six checkpoint above. Compare
`reset_every=0` and `reset_every=1`; the full scores reproduced the
original CLI results to the precision of the printed fields. For
bias-only, verify the v3 checkpoint magic `SYNTHR03`, read 256
little-endian f32 logits starting at byte offset 44 and take their
softmax. For each input file, average negative log-base-2 probability
of its bytes. Use stable log-sum-exp and do not fit the bias to the
test files. The split audit passed for both holdout directories.

## Match the training CPU budget instead of the pass count

The previous scoring comparison held training bytes constant. To test
whether four active groups can use their stronger context contribution
under an equal CPU ceiling, compare one and four active groups from
the same initial checkpoints, with the same fit sources and rate.
Train one pass per CLI invocation on one pinned AMD EPYC 9V74 Linux
CPU, alternating arm order per round within each seed. Budget summed
child user plus system time including startup and checkpoint writes
but not evaluation. Preselect the last whole-pass checkpoint below
each of 10 and 20 CPU seconds, and separately the first above it,
without looking at any held-out scores.

| CPU ceiling | Held-out file pair | One active BPB | Four active BPB |
| ---: | --- | ---: | ---: |
| 10 s | Original: localization and POD | 4.889 | 5.019 |
| 10 s | Follow-up: diagnostics and MakeMaker | 4.921 | 5.087 |
| 10 s | New: CPAN metadata and Test tutorial | 4.975 | 5.139 |
| 20 s | Original: localization and POD | 4.688 | 4.923 |
| 20 s | Follow-up: diagnostics and MakeMaker | 4.715 | 4.957 |
| 20 s | New: CPAN metadata and Test tutorial | 4.774 | 5.005 |

Cells average two files × three seeds. One active wins every paired
seed/file comparison at each ceiling (18 per ceiling), including the two
new files where its mean advantage is 0.164 BPB at 10 s and 0.231 at 20 s.
Within 10 s one active finishes 16–17 passes versus 4–5 for four active;
within 20 s it finishes 33–35 versus 9–10. Actual 20 s selections used
19.829–19.876 CPU s for one active and 18.038–19.217 s for four.
Granting four active its first checkpoint **above** each ceiling while
keeping one active at or below it still favors one active on every pair.
The first-order reference remains stronger on both new files (4.18035
and 4.10002 BPB, respectively). Equal time is not equal data exposure:
the sparse arm could replay the same fit text more times. The outcome
does not show how these budgets compare on larger or more varied fits,
locate a crossover, or favor a new default.

### Reproduce the CPU ceiling comparison

Use the same fit inputs and initial checkpoints above, preserving the
source bytes and initial configuration. Add these new held-out inputs:

```bash
mkdir cpu-holdout
cp "$P/CPAN/Meta/History/Meta_1_4.pod" cpu-holdout/cpan-meta.pod
cp "$P/Test/Tutorial.pod" cpu-holdout/test-tutorial.pod
"$S" audit-split --train fit --eval cpu-holdout --check-passages
for f in cpu-holdout/*; do "$B" "$f" fit/*; done
```

```text
6b457c1b37931aee93231c7e195b49a30bfe2fd6b209a83b6800a0673ab5a528  cpu-holdout/cpan-meta.pod
c75ca5da3e428bc9ffd1a520d559cde2762dd275244be7924d2b819d30fe8c89  cpu-holdout/test-tutorial.pod
```

For each seed, run rounds of `synthera train --model PREVIOUS --data fit
--epochs 1 --lr 0.04 --out NEXT` for active counts 1 and 4, in that order
on odd rounds and reversed on even rounds. Pin both to the same CPU.
Take the difference in child user plus system CPU time immediately
before and after each synchronous invocation, for example with POSIX
`getrusage(RUSAGE_CHILDREN)`. Sum separately per seed and arm, and stop
each arm after its first checkpoint above 20 s. On this host the measured
cap selected different epochs by seed, so pick by measured time, not
the reported pass counts. Evaluate each selected checkpoint with
`synthera eval --model MODEL --data FILE --cache-groups 4`, one file per
invocation, no adaptation, and compare fresh-session BPB. No training
or evaluation files were shared across the split; the optional
passage check also passed on both new files.
