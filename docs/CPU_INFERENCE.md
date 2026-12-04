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
