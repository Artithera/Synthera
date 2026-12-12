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


## Next research phase: rule learning, shared credit and capacity

The original rule tests use single bit masks in training and unseen combinations at validation. Both symbol systems predict all 256 bytes. A high loss can therefore reflect poor probability mass on the relevant 16 symbols, poor discrimination within that alphabet, or both. The new diagnostic does not mask logits or supply a task label to the model.

The two new bounded studies reuse the existing data preparation, three seeds, 32 observation episodes, 16,384 equal exposure endpoint and 125 ms CPU endpoint. Each worker has a five second training CPU limit and a 30 second cooperative wall limit; the parent checks its 180 second bound between workers. All arms remain opt in.

```bash
cargo build --release --locked --bin synthera-substrate
S=./target/release/synthera-substrate.exe
"$S" rule-study data/diverse-v2/train/mixed.txt data/diverse-v2/validation/mixed.txt experiments/rule-study-v1
"$S" capacity-study data/diverse-v2/train/mixed.txt data/diverse-v2/validation/mixed.txt experiments/capacity-study-v1
```

Rule study: nine arms on symbols, math and prose (81 runs). Adaptive, fixed two and both Transformers are controls. Reset corrupts only shared representation and prediction every eight lifetime observations during training, leaving local traces and their gradients intact; validation never resets inside an episode. Forecast adds 0.25 times cross entropy through the existing symbol decoder applied to the forecast vector; it uses no extra parameters but costs another symbol projection. Combined enables both. Shared local cuts shared temporal gradients while preserving direct supervision and local population credit. Slow recurrent halves the local recurrent step after joint clipping, leaving other component rates unchanged. No candidate is promoted.

Capacity study: fixed two and fixed sixteen eligible among sixteen stored, two eligible among 1,024 stored, all 64, all 256, all 1,024 eligible, and the two block Transformer control (84 runs across all four tasks). All fabric arms still activate one population per step and use the original 16 dimensional state. The stored1024 arm isolates stored capacity and sparse reset cost from eligibility. Comparing all eligible arms measures routing and learning changes together; it does not isolate representation width or establish scalability against larger Transformers. The Transformer is a fixed small control, not parameter matched at larger capacities.

Additional comparison columns:

* Alphabet mass, conditional symbol bits and conditional symbol accuracy distinguish vocabulary allocation from within-alphabet prediction. They are evaluator diagnostics only; primary loss remains unmasked over 256 classes.
* After two metric and accuracy exclude the first two observations of each episode, when the unknown rule cannot yet be inferred from a transition.
* Visited populations and effective populations (exponential of visit entropy) measure actual validation routing.
* Seen replay metric, accuracy, mass and conditional bits rescore up to 4,096 already trained observations. These are deliberately in-sample diagnostics, never held out scores or model selection criteria.
* references.csv includes uniform, persistence, fitted bigram (16,384 train observations), and task-specific causal rule-family references. The latter infer the mask or modular increment from two preceding observations; they know the rule family and are not learned general intelligence baselines. For uniform predictions exact accuracy uses a deterministic tie break, not random sampling.

The timed comparison excludes replay scoring, calibration and validation from training measurements. If a candidate exhausts the finite pool before the CPU endpoint, its exposure rows remain valid and the missing CPU endpoint is reported. Never compare unmatched endpoints as equal compute.

Two arithmetic-preserving optimizations reuse the already computed input encoding during reverse credit and for contiguous forecast targets, and reset only visited population traces for networks above 64 populations. They add bounded scratch (16 floats per training trace and dirty flags/visited IDs for large sessions). Checkpoint format and default training objective remain unchanged. Speed and checkpoint parity require new measurements; no current-run performance or compilation result is claimed.


## Results of the rule and capacity pilots

Local Windows results for the preceding revision (7495791), supplied as the two comparison and reference CSV pairs, contain all 81 rule and 84 capacity runs. At 16,384 observations the adaptive symbol loss reached 7.786 bits on unseen masks against 1.578 on replayed training observations. Mean correct alphabet mass was 0.9491; conditional loss inside that alphabet was 7.6957 bits. This isolates a rule generalization failure rather than merely a failure to learn the symbol vocabulary. The causal references know the rule family and infer the unknown mask or increment from two previous observations; their success is not evidence of learned intelligence.

At the equal exposure language endpoint, combined shared resets and forecast decoder supervision reached 4.0978 BPB versus adaptive 4.2860, with mean training wall time 161.61 versus 109.83 ms. Forecast alone reached 4.1275 BPB. Both worsened held out symbolic loss. Combined also worsened modular arithmetic, and remains experimental.

At equal exposure, two eligible populations among 1,024 stored produced identical metrics to two eligible among sixteen stored; motion training took 41.41 versus 41.89 ms. Exposing all 1,024 increased motion training to 162.59 ms and worsened RMSE from 0.3119 to 0.4043. More stored parameters do not yet demonstrate more learned capacity. Peak memory grows with stored weights. These are short pilots on one machine.

## Relational, width, routing and transfer studies

```bash
cargo build --release --locked --bin synthera-substrate
S=./target/release/synthera-substrate.exe
"$S" relational-study data/diverse-v2/train/mixed.txt data/diverse-v2/validation/mixed.txt experiments/relations-v1
"$S" width-study data/diverse-v2/train/mixed.txt data/diverse-v2/validation/mixed.txt experiments/width-v1
"$S" routing-study data/diverse-v2/train/mixed.txt data/diverse-v2/validation/mixed.txt experiments/routing-v1
"$S" transfer-study experiments/transfer-v1
```

Run each study in a fresh directory. The first three reuse the matched exposure and CPU endpoints, separate worker processes, fixed seed order and training split calibration from the preceding experiments. The relational study compares the adaptive and fixed controls, combined forecast/reset, causal difference/product features, smoothing, sampled forecast decoder, their combinations, and the two block Transformer (108 runs). The width study fixes two eligible populations and varies internal width 16, 32, 64 and 128 against the existing small Transformer (60 runs). It tests representation capacity independently of stored population count, not parameter matched wider Transformers. The routing study compares flat and hierarchical eligibility at 256 and 1,024 plus fixed two and two growth schedules (84 runs). The two growth schedules share the hierarchical router and 2,048 observation minimum stage length. The new report columns describe internal width and an upper bound on routing key evaluations. Active parameter access remains an estimate, not a FLOP count.

The transfer study uses a new episodic binding task. Each episode demonstrates two distinct arbitrary key/value pairs and then queries one key. Held out pairs reverse the parity relationship used to construct training pairs; both counterfactual examples have the same query, but swap demonstrated values. No task labels enter the network. The evaluator compares both candidate outputs and separately reports exact predictions. Continuous sources use one active channel per observation; symbolic targets use distinct learned symbol embeddings. Six arms compare target only, equal total exposure target only, ordered or scrambled continuous pretraining, and ordered or scrambled pretraining with relation features. Each arm uses 1,024 target episodes and where applicable 1,024 source or extra target episodes. The source histogram is unchanged by scrambling. The report measures paired query success before and after target training, source retention and unseen symbol remapping as a separate diagnostic. The remapped symbol embeddings and outputs have not been trained, so failure cannot alone establish a lack of abstract knowledge. Training time excludes intervening evaluation. This is a bounded proof of concept (18 runs, cooperative 60 second parent limit), not broad general intelligence validation.

All new mechanisms remain experimental. No new quality, speed, compilation, Linux or physical GPU claim is made until tests and studies are run. Preserve the previous checkpoints and use the default model as a control.


## Latest measured results and decisions

The uploaded Windows comparison CSVs for revision 6017874 / 5e5f1d0 contain 252 relation, width and routing worker runs (108 + 60 + 84) and 18 transfer runs. At 16,384 observations, hierarchical routing at 1,024 eligible populations reduced mean training time from 184.45 to 66.13 ms on motion, 166.60 to 60.94 ms on mathematics, 230.00 to 126.76 ms on symbols and 223.19 to 121.32 ms on language. Language BPB worsened from 4.2316 to 4.3180. Width 128 required 1,817.63 ms versus 127.55 ms at width 16 for a small prose loss improvement (4.1800 versus 4.3316). Symbolic loss worsened from 7.7622 to 11.8908. Relational sampled forecast reached 4.1152 prose BPB in 136.04 ms versus adaptive 4.2860 in 110.34 ms; it substantially worsened unseen-symbol loss. The reversed-correlation binding benchmark yielded zero exact target accuracy across all arms; no demonstrated transfer. No variant replaces the default.

The physical GPU frozen readout test passed. CPU 66.0194 ms versus GPU 82.4688 ms (initialization 1513.3509 ms), both 6.688318 BPB, maximum probability error 2.68e-7, sampled VRAM 10.05 MiB, upload 1,222,592 bytes and readback 17,408 bytes over 64 dispatches. That is the serial baseline, not evidence of a GPU training speed advantage.

## Next experiments

```bash
S=./target/release/synthera-substrate.exe
T=data/diverse-v2/train/mixed.txt
V=data/diverse-v2/validation/mixed.txt
"$S" next-study "$T" "$V" experiments/next-v1
"$S" language-long-study "$T" "$V" experiments/language-long-v1
"$S" transfer-study experiments/transfer-v2
"$S" readout-study "$T" "$V" experiments/readout-v2
```

Next study: eight arms (96 workers), fixed, relation forecast, transient binding, rank-four width 32 and 64, hierarchical and balanced 1,024, and conservative growth. Use the same exposure and CPU endpoints. The longer language study uses four arms and three seeds, up to 128 KiB and one second CPU endpoint (if reached) with 16 KiB exposure checkpoints; compare fixed, combined, relation forecast and the two block Transformer. Each uses the same ordered corpus prefix. These are short bounded studies, not training of a large language model.

Transfer v2 separates familiar-distribution examples (may repeat training mappings), held-out within-distribution combinations (partition invariant under counterfactual swap), and reversed correlations. It adds binding-enabled ordered and scrambled pretraining controls. The remapped symbol test still uses unseen embeddings, and is secondary. All new experiments remain unvalidated until run.
