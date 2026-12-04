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
