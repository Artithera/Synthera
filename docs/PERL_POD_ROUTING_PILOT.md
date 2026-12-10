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
