# Forecast horizons and computation

**Decision.** Keep sparse gradient storage and the revised projection loops. Keep longer prediction horizons, local credit and selective plasticity experimental. They did not reliably improve capability at equal cost. The default remains one step with full credit within the window. Existing checkpoints and the inference path are unchanged.

## Hypothesis

Given an observation encoding and recurrent context, can predicting a future encoding help the same population learn more reusable features? The [learner](../src/substrate/learning.rs) implements a constrained form of this idea.

```text
h_t = SESF(z_t, prior state)
p_1 = tanh(W h_t)
p_k = tanh(W p_{k-1})
```

Use `Learner::with_policy(Credit::Full, 4)?` to supervise offsets 1, 2 and 4. The existing forecast matrix serves every horizon. Each extra squared error term has half the weight of the first. Targets are detached encodings within the current window. Missing future targets are omitted. Only the first prediction enters the next transition. `Network::predict_latent(&state, k)` reads a forecast without mutating state. Clients must select the same training policy again on resume. These are forecasts of sensor values or learned symbol embeddings. The trials do not establish conceptual reasoning or prediction of action consequences.

[Contrastive predictive coding](https://arxiv.org/abs/1807.03748) and [multiple token prediction](https://arxiv.org/abs/2404.19737) motivated testing several horizons. Reusing one matrix avoids additional parameters and inference work. [Local objectives](https://proceedings.mlr.press/v119/belilovsky20a.html) motivated the local control, which treats prior state as constant when differentiating each transition. [Selective consolidation](https://arxiv.org/abs/1612.00796) and [adaptive computation time](https://arxiv.org/abs/1603.08983) motivated varying the span of temporal credit. Here selective credit stops at steps with forecast error below the prior moving mean and skips their population and input gradients. Output and forecast supervision continue. This is a heuristic on training work. Inference still observes every input and [conditional computation](https://arxiv.org/abs/1701.06538) selects one population. All populations share the same distributed representation with no domain labels.

## Reproduce

Run the following in Git Bash with the [existing corpus split and task definitions](SUBSTRATE.md). Use a fresh directory. The process CPU clock is required.

```bash
cargo build --release --locked --bin synthera-substrate
./target/release/synthera-substrate.exe compare data/diverse-v2/train/mixed.txt data/diverse-v2/validation/mixed.txt experiments/horizons-v1
```

The [comparison](../src/bin/substrate/compare.rs) writes calibration.csv and comparison.csv. Windows 11, Core i7 7700, one CPU thread, no GPU or VRAM allocation by either model. The 84 isolated runs cover seeds 73, 101 and 199. Each receives the same ordered episodes of 32 observations, the same two numerical channels embedded in 16 lanes or raw symbols, and 4,096 separate validation observations. A run records four exposure checkpoints and the first episode reaching 125 ms of process training CPU time. All 84 reported 125 ms. Timer resolution was 15.625 ms. Training excludes setup, evaluation and calibration.

The [Transformer controls](../src/bin/substrate/transformer.rs) use [causal attention](https://arxiv.org/abs/1706.03762), one head, width 16, one or two blocks, [RMS normalization](https://arxiv.org/abs/1910.07467), learned positions and a ReLU layer of width 32. They cache keys and values, reuse buffers and project into contiguous output lanes. They train all layers with clipped SGD. These are optimized small Rust CPU controls. Results cannot be extrapolated to larger models or accelerator libraries.

Each family tests rates 0.04, 0.15 and 0.4 on the first 4,096 training observations and scores the next 1,024 training observations with seed 73. Runs start fresh. All substrate arms inherit 0.4. Both Transformers use 0.4 for symbols and prose and 0.15 for math. Motion uses 0.15 for one block and 0.04 for two. The substrate retains its usual surprise multiplier.

## Results

Means across three seeds. Lower is better. Motion and math report coordinate RMSE. Symbols and prose report bits per symbol. The left value uses **16,384 observations** and the right uses **125 ms of training CPU**.

| Model | Motion | Math | Symbols | Prose |
| --- | ---: | ---: | ---: | ---: |
| Adaptive | 0.333 / 0.294 | 0.683 / 0.679 | 7.786 / 8.132 | 4.286 / 4.201 |
| Fixed two populations | 0.312 / 0.274 | 0.695 / 0.665 | 7.762 / 8.431 | 4.332 / 4.321 |
| Longer forecasts | 0.344 / 0.315 | 0.680 / 0.669 | 7.885 / 7.711 | 4.288 / 4.281 |
| Local credit | 0.361 / 0.311 | 0.724 / 0.688 | 8.418 / 8.796 | 4.237 / 4.178 |
| Selective credit | 0.363 / 0.326 | 0.722 / 0.732 | 8.679 / 9.089 | 4.454 / 4.446 |
| Transformer 1 | 0.405 / 0.418 | 0.641 / 0.569 | 11.793 / 11.471 | 4.239 / 4.233 |
| Transformer 2 | 0.390 / 0.382 | 0.631 / 0.591 | 11.875 / 11.444 | 4.253 / 4.176 |

At equal exposure longer forecasting reduced motion RMSE at offset two from 0.706 to 0.617 and at offset four from 0.922 to 0.853. Both improved for every seed. Immediate exact accuracy fell from 11.46% to 9.98% and training wall time rose from 49.2 to 65.2 ms. The gains do not justify a default change.

Local credit improved mean prose loss at equal exposure, driven by seed 199 alone. Selective credit kept 35% to 46% of population gradient steps across tasks and hurt all four primary metrics. The symbolic task exposes a generalization failure. Even uniform guessing over the 16 known letters costs only four bits per symbol.

### Time to a common target

Targets were fixed before running. The table gives mean training wall milliseconds to the first successful check at intervals of 4,096 observations through 16,384. A miss means no seed reached the target. A first check success gives only an upper bound.

| Target | Adaptive | Transformer 1 | Transformer 2 |
| --- | ---: | ---: | ---: |
| Motion RMSE ≤ 0.55 | 12.0 | 10.6 | 20.6 |
| Math RMSE ≤ 0.65 | Miss | 24.3 | 50.0 |
| Prose BPB ≤ 5 | 30.4 | 32.2 | 39.8 |

All reported successes above include three seeds. Only one adaptive seed cleared 4.5 bits on symbols, and neither Transformer did. Reaching a target once does not imply retention.

### Resource costs

For 16,384 prose bytes, adaptive training averaged 121.6 ms wall and 109.4 ms CPU. The controls averaged 123.4 and 130.2 ms for one block and 157.7 and 161.5 ms for two. Scoring 4,096 held out bytes took 20.6, 15.7 and 18.1 ms respectively, including metrics. The substrate has no demonstrated inference speed advantage here. Peak worker memory was about 6.9 to 7.0 MiB across the comparison. This includes process overhead. These measurements cannot establish a RAM advantage.

The substrate stores 18,960 weights and used 5,360 to 5,488 active weights per ordinary prose step at equal exposure. The controls stored 11,280 and 13,328 and used 6,432 and 8,480 respectively. The counts exclude activation arithmetic and attention over past states. The cost comparison uses process CPU time.

A separate paired run used the original `worker` command with identical 16 KiB data, default adaptive settings and all three seeds. Comparing the previous release with this build, all 12 checkpoint SHA256 hashes matched. Mean training wall milliseconds changed from 65.8 to 50.2 on motion, 65.2 to 52.1 on math, 188.6 to 141.3 on symbols and 191.2 to 141.8 on prose. The new trainer skips unused adapter rows and packs local gradients by visited population. With one population visited out of 1,024 it needs 624 local gradient values instead of 638,976. This reduction concerns gradient storage only. Timings are short local measurements and vary with machine load.
