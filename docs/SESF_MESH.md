# Sparse connectivity research

## Verified direct trace study

Local results supplied by the project owner: 256 KiB TinyStories training, 4096 byte validation, three seeds (73, 101, 199), one pass, 3500 ms CPU snapshot. Arithmetic means:

| Arm | CPU cap BPB | Exposure BPB | Train bytes/s | Generate bytes/s |
|---|---:|---:|---:|---:|
| electric-one-momentum | 3.709512 | 3.657866 | 62799.8 | 114654.4 |
| electric-bands-one-momentum | 3.720142 | 3.649801 | 61062.3 | 110813.8 |
| trace-one-momentum | 3.735814 | 3.668889 | 60860.2 | 101504.5 |
| trace-bands-one-momentum | 3.744851 | 3.659020 | 57082.1 | 98407.8 |
| consolidate-one-momentum | 3.849975 | 3.736671 | 46799.8 | 82431.9 |
| standard | 5.675154 | 5.133279 | 38642.2 | 85602.2 |

The full exposure bigram scored 3.306286 BPB. Independent calculation on the exact archived train and validation bytes gives 2.366806 BPB for a trigram, 1.910135 for a 4-gram and 1.718943 for a 5-gram (fixed interpolation strength 16 at each higher order, with add-one bigram). These are prediction controls, not semantic systems. Their compute and memory were not matched to SESF in this calculation. Three of 2160 contextual pairs were solved at exposure; four of 90 generations were valid UTF8. Direct trace learning did not justify its cost. The electrical control is the next matched reference, not a proven replacement for a longer trained model. The comparison with standard SESF changes optimizer and population count too.

## Candidate mechanism

A single lane previously receives its own traces, one neighboring voltage and one relay lane. Mesh adds two nonadjacent local voltage sources and two displaced relay sources. Each destination has independently trained weights. The optional binding term adds a learned product of the two local signals. All weights start at zero so the electrical control and new model predict identically before learning.

The optional rewiring arm retains a constant edge budget. At completed optimizer windows aligned with 4096 cumulative training bytes, it visits one lane per group, replaces the weaker local edge if its magnitude is at most 0.02, chooses a deterministic alternative source distinct from self, immediate predecessor and both current sources, and resets that edge and its momentum. This is a bounded magnitude based heuristic, not RigL or gradient based growth. It is not guaranteed to increase useful specialization. The source indices are checkpointed and validated; their gradients and momentum remain zero. Width must be at least four. Rewiring is a no-op when no unused source is available.

At width 32, eight groups: mesh adds 1024 floats (4 KiB), binding adds 256 floats (1 KiB), and rewiring adds 512 encoded source indices (2 KiB). Inference copies the current active group's old voltage into reusable width-sized scratch; no history buffer or dense recurrent matrix is needed. Each active lane adds four weighted terms, plus an optional product. The relay still averages active populations; this is not unrestricted intergroup connectivity. All new pathways require backpropagation for full online adaptation; readout and bias updates remain available.

Research motivation: [Selfish Sparse RNN Training](https://proceedings.mlr.press/v139/liu21p.html) and [efficient sparse recurrent training](https://link.springer.com/article/10.1007/s00521-021-05727-y) investigate adaptive topology at fixed sparsity. This pilot uses a small structured candidate graph and a much simpler growth rule. No result from those papers establishes a benefit for SESF.

## Matched experiment

```bash
cargo build --release --locked --bins
./target/release/synthera-language.exe compare data/train/tinystories-v2.txt data/validation/tinystories-v2.txt experiments/mesh-study 256 2000 mesh
```

Eight arms, three seeds, same data, equal exposure and CPU cap. Compare electric vs mesh, mesh vs binding and rewiring, 128 vs 256 credit windows with matched electrical controls, and one vs two active groups. The longer window also changes optimizer update frequency. Rewiring uses fixed bounded connections and should be compared with static mesh, not conflated with learned activation routing. All arms use momentum, no retrieval, and the same initialization for shared weights. Inspect BPB, paired margins, generation, transfer, throughput and RAM. The harness also writes ngram-baselines.csv for every distinct training prefix after the neural processes exit, so the statistical baseline cannot contaminate neural worker peak memory or throughput. Its timing measures count construction plus scoring, not equal CPU training or generation. Run independent longer held out tests before selecting a default. A new output directory is required. Reduce the CPU cap if a fast arm finishes before it; the cap is a snapshot selection boundary, not the total run time.

The current study does not demonstrate semantic abstractions, specialization, synapse growth benefits or improved learning. Adaptive recruitment remains a separate prior experiment. Next stage: representation probes with unseen compositions, improved temporal credit, learned cross-population communication and causal hierarchical computation if justified by these results.
