# SESF 2.0 experiments

The question is whether computation spent on a byte can make a later prediction cheaper or more accurate, including when the model encounters familiar parts in a new combination. Each model still predicts **every raw byte**. There is no vocabulary of chunks, word detector or stored list of common phrases in the intrinsic model.

## Why change the recurrence?

[H Net](https://arxiv.org/abs/2507.07955) learns where to compress a sequence and process it at a coarser scale. [Hierarchical multiscale recurrent networks](https://arxiv.org/abs/1609.01704) also explore learning latent structure across different time scales. Here the unit of adaptation is the active neural population. The stream keeps its original length.

[Benna and Fusi](https://www.nature.com/articles/nn.4401) studied interactions among fast and slow variables in models of synaptic memory. [Kumaran, Hassabis and McClelland](https://stanford.edu/~jlmcc/papers/KumaranHassabisMcClelland16FinalMS.pdf) discuss the relationship between rapid encoding and slower learning of shared structure. These are design motivations. SESF traces are temporary activations. The only durable learning in these runs comes from gradient updates to model parameters. Evidence that human neurons [represent temporal structure in visual sequences](https://www.nature.com/articles/s41586-024-07973-1) cannot establish that this model learns linguistic concepts.

## What the options change

* `consolidate` updates each active neuron's chemical trace from voltage and then its protein trace from the new chemical state. Each stage uses the previous relay's adjacent lane, a product of incoming activity and retained state, and a learned retention gate. The shared rule uses ten coefficients per lane across groups. The groups keep separate state, embeddings, decay rates and feedback weights. Errors propagate through both stages and the relay within the credit window.
* `electric` uses the same nonlinear readout gain on voltage alone. It keeps the ordinary slower states in the recurrence. Comparing against this control tests whether the new cascade and direct access to its traces together justify their cost.
* `recruit` uses surprise from the byte **already observed**. Normalized loss below 95% of its running mean, with threshold bounded between 0.2 and 0.95, selects one group. Other bytes use the configured ceiling. With consolidation the same signal slows writes on familiar inputs and increases them on surprising inputs. The threshold is a heuristic. Prediction quality determines which inputs it treats as familiar. Call `Session::observe` after each byte.
* `scales` adds three shared relay traces with learned write gates initialized for roughly 8, 64 and 256 byte horizons. `context` conditions group scores and gains on the previous compressed relay. `relay` learns four additional channel gains per group. These three paths start with zero contributions. The electric and consolidation experiments intentionally change the initial readout.
* `refresh` estimates the fraction of newly selected groups per input in the session. It can reuse a stable selection for up to three scheduled decisions.
* `--memory on` provides a separate associative baseline. `selective` enables that memory but queries only every fourth step from step eight when the strongest vocabulary probability is below 0.5. It still records keys and recomputes lag similarities on demand. Both train the vocabulary prediction directly alongside the mixture. Neither is used in the intrinsic runs.

For one stage with incoming activity x, old trace h, previous relay input r and novelty n, the implementation in [consolidation.rs](../src/model/consolidation.rs) computes

```text
keep = sigmoid(decay - a * 16x - b * 256xh - n)
proposal = tanh(16 * (x + c * r + d * 16xh)) / 16
next = keep * h + (1 - keep) * proposal
readout = tanh(16 * (voltage + e * chemical + f * protein))
```

The composition operates at every active update. It imposes no names, lengths or boundaries on learned patterns. The design allows reuse. Demonstrating that it learns useful abstractions requires stronger evidence than a lower loss alone.

## Reproduce on Windows

Use a fresh output directory for each command after [preparing TinyStories](../README.md#run-the-tinystories-baseline). Run from the repository root in Git Bash.

```bash
cargo build --release --locked --bins
mkdir -p experiments
./target/release/synthera-language.exe compare data/train/tinystories-v2.txt data/validation/tinystories-v2.txt experiments/sesf2-pilot 32 300
./target/release/synthera-language.exe compare data/train/tinystories-v2.txt data/validation/tinystories-v2.txt experiments/sesf2-study 256 3500 intrinsic
cargo run --release --locked --example projection_gpu
```

Windows 11, Core i7 7700, Rust 1.100.1, release profile. Seeds 73, 101 and 199 each start from compatible seeded weights. Each configuration runs once per seed in its own process with rotated order. One pass, eight groups of width 32, two active unless specified, routing each byte, chunk 64, credit 128, learning rate 0.04. SGD is the control. Momentum uses 0.9 and resets at epoch boundaries. Training reuses group gradients and activation storage across windows. No test split was used.

Each worker keeps the latest completed progress snapshot within the CPU cap and continues to the full byte count. Selection uses no validation scores. The clock includes prior snapshot copies. Windows process CPU time is coarse, so recorded bytes can vary. Platforms without a process timer label the fallback wall clock. The worker checks a 60 second bound and the parent checks a 600 second bound between workers. The cap selects a snapshot, it does not include validation or sampling.

The two comparisons use the same 4096 validation bytes. Training SHA256 starts with `d39efca0ae55` for the pilot and `a4c351839659` for the larger study. Validation starts with `1a2cb0ae9fc3`. Each output manifest records full hashes. These short prefixes are development data. Do not compare these losses directly with the longer runs in the README.

## Pilot with 32 KiB and a 300 ms CPU cap

Columns after BPB at cap refer to full exposure. All numbers are arithmetic means over three seeds. Lower bits per byte is better. Groups per byte measures validation updates. Generation includes prompt processing. Paired wins require the right choice under both versions of the question.

| Configuration | Bytes at cap | BPB at cap | Full BPB | CPU s | Wall s | Train B/s | Generate B/s | Groups/B | Pairs / 120 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| standard | 10240 | 7.6926 | 7.0700 | 0.90 | 0.90 | 36362 | 81982 | 2.00 | 0.0 |
| scales | 9557 | 7.7124 | 7.0700 | 1.02 | 1.03 | 31951 | 70368 | 2.00 | 0.0 |
| memory | 5803 | 5.0422 | 3.8258 | 1.56 | 1.57 | 20939 | 53812 | 2.00 | 51.7 |
| context | 10240 | 7.6926 | 7.0700 | 0.92 | 0.94 | 35208 | 81135 | 2.00 | 0.0 |
| relay | 10581 | 7.6825 | 7.0700 | 0.89 | 0.91 | 36210 | 77129 | 2.00 | 0.0 |
| refresh | 10240 | 7.6925 | 7.0706 | 0.92 | 0.91 | 36083 | 69471 | 2.00 | 0.0 |
| selective | 7168 | 7.1060 | 6.0219 | 1.20 | 1.22 | 26968 | 60085 | 2.00 | 29.3 |
| momentum | 10240 | 6.0113 | 5.0019 | 0.93 | 0.96 | 34461 | 74993 | 2.00 | 0.0 |
| mixed | 9899 | 7.7068 | 7.0743 | 0.94 | 0.98 | 33446 | 83371 | 2.00 | 0.0 |
| credit64 | 9899 | 7.4155 | 6.3804 | 0.95 | 0.96 | 34317 | 83981 | 2.00 | 0.0 |
| auxiliary | 10240 | 7.6926 | 7.0700 | 0.91 | 0.92 | 35568 | 74229 | 2.00 | 0.0 |
| electric | 9899 | 7.6684 | 6.9434 | 0.95 | 0.96 | 34298 | 74392 | 2.00 | 0.0 |
| consolidate | 7851 | 7.7060 | 6.8357 | 1.21 | 1.22 | 26929 | 55324 | 2.00 | 0.0 |
| recruit | 9899 | 7.7030 | 7.0701 | 0.88 | 0.88 | 37704 | 85832 | 1.78 | 0.0 |
| intrinsic | 7851 | 7.7116 | 6.8571 | 1.12 | 1.12 | 29222 | 50428 | 1.75 | 0.0 |
| one | 16384 | 7.5151 | 7.0700 | 0.56 | 0.57 | 58346 | 113212 | 1.00 | 0.0 |
| consolidate-one | 13653 | 7.5241 | 6.9096 | 0.70 | 0.71 | 46188 | 90649 | 1.00 | 0.0 |

The frozen bigram with additive smoothing scored 3.5714 BPB on the ordinary full prefix. No arm beat that reference. None of the generated samples were valid UTF8. Retrieval won the most reversals but can exploit local copying. Conditional queries reduced that benefit. Consolidation improved loss at equal exposure over the electric control and lost at the CPU cap. The fixed single group was faster than adaptive recruitment.

The mixed curriculum substitutes at most one quarter of each of five stages with controlled examples covering spelling, relationships, causes and persistence, changed ownership, then continuation with explanation. Ordinary prose fills the rest. This changes the data at fixed length. The auxiliary arm alone uses a future word loss weight of 0.3. The shorter credit window also doubles update frequency. None of these comparisons establishes a general curriculum or credit assignment advantage.

## Follow up with 256 KiB and a 3500 ms CPU cap

Momentum had the strongest pilot loss among the configurations without retrieval. This exploratory comparison crosses the readouts with two groups, adaptive recruitment and one fixed group. The standard and memory rows retain SGD.

| Configuration | Bytes at cap | BPB at cap | Full BPB | CPU s | Wall s | Train B/s | Generate B/s | Groups/B | Pairs / 120 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| standard | 131072 | 5.6963 | 5.1333 | 7.13 | 7.23 | 36286 | 85623 | 2.00 | 0.0 |
| memory | 73045 | 3.6617 | 3.5541 | 12.04 | 12.13 | 21652 | 55969 | 2.00 | 42.3 |
| momentum | 130731 | 4.3367 | 3.9418 | 6.95 | 7.01 | 37416 | 65216 | 2.00 | 0.0 |
| electric-momentum | 115712 | 3.8945 | 3.6357 | 7.66 | 7.76 | 33826 | 67893 | 2.00 | 0.0 |
| consolidate-momentum | 87381 | 4.0026 | 3.6927 | 10.52 | 10.62 | 24871 | 49473 | 2.00 | 0.3 |
| electric-recruit-momentum | 146432 | 3.8271 | 3.6409 | 6.28 | 6.37 | 41149 | 82930 | 1.53 | 0.7 |
| intrinsic-momentum | 105813 | 3.9704 | 3.7172 | 8.34 | 8.44 | 31084 | 61795 | 1.52 | 0.7 |
| electric-one-momentum | 213675 | 3.7209 | 3.6579 | 4.29 | 4.30 | 60952 | 111725 | 1.00 | 0.0 |
| consolidate-one-momentum | 165205 | 3.8550 | 3.7367 | 5.52 | 5.55 | 47244 | 79002 | 1.00 | 0.7 |

At full exposure the frozen bigram scored **3.3063 BPB**. No candidate reached it at either snapshot. The one group electric readout with momentum had the lowest mean loss without retrieval at the CPU cap. It also generated the fastest. At equal exposure the two group electric variant had slightly lower mean loss. Neither solved any of the 120 paired questions at full exposure.

## What transfers to a new combination?

After scoring, split targets by the **preceding** eight bytes. For 2785 targets the full context appeared in the training prefix. For 1126 the two halves appeared separately but their combination was new. For 177 at least one half was absent. The first eight targets are excluded. These analysis windows never enter routing or training. Differences between bins may reflect different text difficulty. Compare models within a bin.

The table uses full exposure. Seed order is 73, 101, 199. Latency is the mean time through the first eager validation prediction including session initialization. RAM is the largest process peak sampled across the three workers, including evaluation and model copies. Historical wins and UTF8 counts are pooled. Repetition is the mean duplicate fraction of eight byte windows within a sample. Copy counts include matching 32 byte windows from training.

| Configuration | BPB by seed | Seen | Recombined | Unseen | First µs | MiB | Old / 24 | UTF8 / 15 | Repeat | Copy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| standard | 5.134 / 5.132 / 5.134 | 5.053 | 5.332 | 5.136 | 24.5 | 7.65 | 0 | 0 | 0.00000 | 0 |
| memory | 3.570 / 3.556 / 3.536 | 3.425 | 3.804 | 3.797 | 25.6 | 7.80 | 9 | 6 | 0.58635 | 0 |
| momentum | 3.887 / 4.044 / 3.894 | 3.821 | 4.207 | 4.119 | 17.5 | 7.91 | 0 | 0 | 0.00000 | 0 |
| electric-momentum | 3.696 / 3.636 / 3.575 | 3.502 | 3.926 | 3.855 | 25.3 | 7.96 | 0 | 3 | 0.00000 | 0 |
| consolidate-momentum | 3.778 / 3.672 / 3.629 | 3.561 | 3.978 | 3.904 | 20.1 | 7.96 | 0 | 2 | 0.00000 | 0 |
| electric-recruit-momentum | 3.660 / 3.649 / 3.614 | 3.500 | 3.959 | 3.795 | 24.9 | 7.98 | 0 | 2 | 0.00000 | 0 |
| intrinsic-momentum | 3.793 / 3.691 / 3.667 | 3.588 | 4.006 | 3.873 | 28.7 | 7.96 | 0 | 2 | 0.00000 | 0 |
| electric-one-momentum | 3.638 / 3.698 / 3.638 | 3.517 | 3.965 | 3.880 | 19.2 | 7.71 | 0 | 0 | 0.00027 | 0 |
| consolidate-one-momentum | 3.724 / 3.744 / 3.742 | 3.598 | 4.042 | 3.945 | 19.4 | 7.77 | 1 | 1 | 0.00000 | 0 |

Adaptive consolidation used **1.48 groups** on familiar contexts, **1.60** on recombined contexts and **1.62** on unfamiliar ones. The allocation moved in the intended direction. On recombinations it scored **4.006 BPB**, worse than **3.959** for the matched electric recruitment control. On full validation the cascade lost to the electrical control across all three seeds for each population policy. These results argue against paying for both nonlinear writes on every active step.

Of 60 pairs per category across seeds at full exposure, adaptive consolidation with momentum solved one order and one transfer pair. It solved zero binding, revision, cause and retention pairs. Retrieval with SGD solved 15, 30, 29, 2, 30 and 21 in binding, revision, order, cause, transfer and retention respectively. Its repetition rate of 58.6% and weak causal results make raw pair counts an insufficient basis for promotion.

## Interpreting the checks

The [challenge generator](../src/bin/language/reasoning.rs) creates 20 pairs in each of six categories. It swaps assignments while preserving answer candidates. The model must prefer the correct continuation on both sides by mean log probability including a space. Challenge names are checked against selected training and validation bytes. Templates and entities are separate from the curriculum. Multiple examples share a template. The 120 pairs measure sensitivity to changes in context, with no claim of 120 independent reasoning tasks. Retention here measures a delayed answer within one session.

Each checkpoint generates 256 bytes for each of five unseen prompts at temperature 0.8 with sampling seeds 42 through 46. Valid encoding and low copying alone cannot establish coherence. Inspection showed broken words and malformed output. No mechanism earned a default change. Future promotion requires repeated gains at equal cost, strong simple baselines, coherent novel text and independent test passages.

The local `results.csv` includes actual snapshot bytes, matched prefix bigram, top byte accuracy, timing, CPU, process peak, generation, route and retrieval counters, and wins by category. `first_bigram_hit_ms` checks only the two observed snapshots against the full training bigram. A blank indicates no measured crossing. Each worker writes raw margins, samples and context bins alongside its two checkpoints. Keep generated files outside Git.

## Optional Windows projection experiment

The [hardware example](../examples/windows/projection.rs) checks a deterministic 256 by 32 FP32 projection against Rust using Direct3D 11. On this machine with a GTX 1070, the maximum absolute difference across 256 scores was zero. Over 128 calls the CPU averaged 1.702 µs. A resident GPU buffer with dispatch, staging copy and synchronous readback averaged 50.498 µs. The larger of two [DXGI process memory samples](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/ns-dxgi1_4-dxgi_query_video_memory_info) was 10,379,264 local bytes. This is a sampled value. It does not measure peak VRAM.

This isolated experiment ran during the study on a shared desktop. Timing is indicative. It covers one projection shape, excludes shader compilation and uses a full buffer copy. It provides no evidence for accelerating one byte at a time this way. The production trainer and generator remain on CPU. Batched resident execution and equivalence of a full GPU model are untested.
