# A continuous substrate for Synthera

See the [forecast and Transformer study](HORIZONS.md) for the current training workspace, optional temporal objectives and matched CPU measurements. The measurements below describe the initial implementation.

The [experimental network](../src/substrate.rs) learns one recurrent transition from streams of observations. An observation is either a vector of 16 normalized numbers or one of 256 symbols. A stream may switch interfaces at any step. The experiment code knows the source of the observation. The router and recurrent populations receive no task label. Language remains a test of useful sequence learning.

**Decision.** Keep the continuous model available separately. The initial results favor it on some tasks. They also show poor generalization to unfamiliar symbolic rules, substantial forgetting and no consistent advantage for growing the number of populations. The original SESF engine remains available with existing checkpoints.

## Research basis

* [Rigotti and colleagues](https://www.nature.com/articles/nature12160) examined nonlinear combinations of task features in neural populations. Here a population mixes current activity, prior shared state and retained local activity multiplicatively. No feature is designated as a language or arithmetic neuron.
* [Lambon Ralph and colleagues](https://www.nature.com/articles/nrn.2016.150) discuss interaction between distributed representation and control in semantic cognition. Synthera uses shared interfaces around a common recurrent state. A common state alone does not demonstrate shared concepts.
* [Rao and Ballard](https://www.nature.com/articles/nn0199_79) modeled predictive feedback and residual signals in the visual system. Synthera feeds the discrepancy between the preceding prediction and current encoding into the next transition. This is a simplified recurrence with fast and slow state.
* [Assran and colleagues](https://arxiv.org/abs/2301.08243) investigated prediction in representation space. The substrate predicts the next encoded observation while maintaining direct output objectives. It has no token boundary search, attention matrix or history index.
* [Miconi, Stanley and Clune](https://proceedings.mlr.press/v80/miconi18a) studied learned plasticity. The retention gates here are learned. The learning rate adjustment is a separate bounded heuristic. These numerical mechanisms make no claim of biological equivalence.

## The recurrent transition

A single shared table encodes a symbol or the start marker. A continuous frame enters directly. Both interfaces feed the same 16 lanes. The current encoding, prediction residual, preceding representation and their interaction form the routing vector. A dot product with each eligible population key chooses one winner. Its score also controls a differentiable gain. Discrete selection is detached.

The winner computes two dense projections plus a product of input and previous chemical activity. A fast gate uses voltage and absolute residual. A slow gate uses the fast gate. Both update local traces by interpolation. Unselected groups hold their state without evaluating their transforms. Voltage and both traces contribute to a shared vector, which is available to the next population and to both output adapters.

A learned projection predicts the next encoded observation. Training minimizes categorical cross entropy or half squared channel error, plus a weighted squared forecast error. Symbol targets use the current shared embedding with its target gradient stopped. For a frame, the forecast target is the supplied normalized vector. This last case is prediction in sensor coordinates. There is no separately trained perceptual encoder. Gradients through recurrent state and the prediction residual are bounded to the training window.

The [learner](../src/substrate/learning.rs) clips the joint gradient, applies SGD and limits weights to ±8. It scales updates by a factor from 0.5 to 1.5 based on recent surprise. Disabling prediction removes the forecast and auxiliary gradient. In that control the residual reduces to the observation and its energy still influences the learning controller. The ablations can change routing, error history and growth together.

The default experiment stores 16 populations and starts with two eligible. After at least 512 observations in a stage, the eligible count can double once the moving forecast error is 5% below the first window of that stage. New populations inherit existing transformations with a small seeded perturbation to routing keys. Their session traces start empty. The reference is reset on expansion. A distribution change can trigger this rule. Lower residuals cannot by themselves establish mastery.

The model stores 18,960 parameters. In a full transition the selected population uses 624 weights, other competing keys use 16 each and the forecast uses 256. For a symbol input and symbol output the two adapters add 4,368 active parameters. A continuous input and vector output add 256. At 16 eligible populations these counts are 5,488 and 1,376 respectively. These are forward parameter accesses, excluding optimizer and scratch storage. The training workspace reserves bounded space for possible gradients and only updates touched populations. Session storage grows with population count, independent of sequence length.

## Train on custom observations

Use a fresh path for each model. Each line is one observation. `symbol` accepts an integer from 0 through 255. `frame` accepts exactly 16 finite numbers from minus one to one. Separate independent episodes with blank lines. There is no domain field. Use independent training and validation files. The CLI rejects identical paths and matching whole episodes. It does not detect every shared fragment or related example.

```text
symbol 65
frame 0.25 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0
symbol 66

frame 0.5 0.75 0 0 0 0 0 0 0 0 0 0 0 0 0 0
symbol 67
```

```bash
cargo build --release --locked --bin synthera-substrate
S=./target/release/synthera-substrate.exe
"$S" train-stream train.txt validation.txt first.synthera
"$S" train-stream other-train.txt other-validation.txt next.synthera first.synthera
"$S" predict-stream next.synthera observations.txt
```

Each invocation trains one pass with a 32 step credit window, a maximum of 65,536 observations per file and a cooperative 60 second training bound. Prediction reports the most likely next symbol and vector output for each episode. Each output is conditional on choosing that interface. The network does not choose which interface should respond. The Rust library exposes `Network`, `Signal`, `State` and `Learner` for custom sensors and training loops.

A version 8 `.synthera` file contains all adapters and population weights, configuration, exposure, active count and development statistics. Saving uses the same checked publication and integrity mechanism as earlier files. Session state and gradient scratch are transient. Resume at episode boundaries. The original model reader and Studio continue to support the byte formats through version 7. Version 8 requires the substrate API or CLI.

## Reproduce the studies

Use the mixed corpus split from the [hierarchy study](HIERARCHY.md). Commands below use Git Bash on Windows. Use fresh output directories. The CPU budget command requires a process CPU clock.

```bash
./target/release/synthera-substrate.exe study data/diverse-v2/train/mixed.txt data/diverse-v2/validation/mixed.txt experiments/substrate-first 16
./target/release/synthera-substrate.exe budget data/diverse-v2/train/mixed.txt data/diverse-v2/validation/mixed.txt experiments/substrate-cpu 64
./target/release/synthera-substrate.exe generate experiments/substrate-first/adaptive-73/language.synthera "The little bird"
```

The [world generators](../src/bin/substrate/worlds.rs) are part of the evaluation executable. Each domain has separate training and validation episodes of 32 observations. No evaluation labels enter model selection or training. The procedure checks for identical episodes and checks the prose for shared passages. Some shorter patterns and surface symbols are intentionally shared. Synthetic trajectories can repeat, so 4,096 targets do not imply 4,096 independent trials.

| Domain | Observations | Generalization check |
| --- | --- | --- |
| Motion | Two normalized coordinates of a moving point reflecting off walls | Unseen velocity combinations |
| Symbols | A rotation of four bits followed by a mask, rendered as letters | New masks combining bits |
| Mathematics | Two modular arithmetic progressions | New increments and combinations |
| Language | Raw bytes of mixed prose | Separate validation passages and greedy generation |

Each arm uses seeds 73, 101 and 199, one update per episode and learning rate 0.4. The existing electric SESF control has 17,442 parameters, width 16, two groups and one active per observation. It receives the same discrete symbols and each coordinate pair as one of 64 grid IDs. The new model receives numerical coordinates and predicts continuous outputs rounded to the nearest grid point for accuracy. This changes the inductive bias and output loss. The numerical comparisons measure complete systems. They cannot isolate the recurrent architecture. The symbol and language arms share byte inputs.

### Equal exposure

Each separate model saw 16,384 observations. The joint row uses one checkpoint with the same total exposure divided equally across all four domains. It receives one domain per episode in round robin order. All results are means across seeds. Higher exact accuracy is better. Lower language bits per byte is better.

| Configuration | Motion accuracy | Symbol accuracy | Math accuracy | Language BPB |
| --- | ---: | ---: | ---: | ---: |
| Electric SESF | 1.52% | 1.83% | 0.19% | 4.651 |
| Adaptive | 11.46% | 0.75% | 2.26% | 4.286 |
| Fixed two | 14.49% | 2.04% | 1.90% | 4.332 |
| All sixteen eligible | 10.25% | 0.42% | 2.54% | 4.232 |
| No forecast | 6.84% | 1.61% | 0.93% | 4.276 |
| No retention | 10.92% | 0.52% | 1.59% | 4.210 |
| No adaptive rate | 10.28% | 1.32% | 1.51% | 4.289 |
| Joint | 6.69% | 1.11% | 0.28% | 4.635 |

The 16 symbol task is particularly weak. Copying the preceding symbol scored **14.38%**. A frozen bigram achieved **27.95%** language accuracy versus **24.07%** for adaptive. Greedy generation from all three adaptive language checkpoints repeated the same phrase. The language gain over the neural control did not produce coherent text.

The motion direction check fits a direction in frozen representations using unit displacements on even rows. It tests opposite displacements of two cells on odd rows ending at identical positions. All three adaptive checkpoints scored 16 of 16 before and after training. The raw current position cannot distinguish the pair, but random recurrence already carries sufficient context. This probe provides no evidence of learned abstraction.

### Matched CPU time

A second comparison stops at the first completed episode reaching 125 ms of training CPU time. All 48 measurements reported 0.125 s. The timer has limited resolution and the number of observations varies. Validation, setup and saving are excluded. The first 64 KiB supply the training pool and the validation data are unchanged.

| Configuration | Motion accuracy | Symbol accuracy | Math accuracy | Language BPB |
| --- | ---: | ---: | ---: | ---: |
| Electric SESF | 2.60% | 2.48% | 0.94% | 4.722 |
| Adaptive | 16.43% | 1.04% | 1.86% | 4.404 |
| Fixed two | 22.21% | 0.32% | 3.13% | 4.364 |
| All sixteen eligible | 12.52% | 0.19% | 3.45% | 4.302 |

Adaptive language BPB was 4.224, 4.508 and 4.482, against 4.689, 4.743 and 4.734 for electric SESF. Fixed eligibility did better than adaptation on several endpoints. This is initial learning efficiency on one machine. The earlier larger SESF runs used different corpora and training budgets.

### Transfer and forgetting

The transfer arms train on 8,192 source observations then 8,192 target observations. The control permutes source observations within each episode and preserves the exact source histogram. Both arms then consume identical target bytes or frames. The experiment compares the whole learning procedure, including possible changes in growth timing.

* Motion to mathematics gave **2.09%** exact accuracy after ordered motion versus **0.87%** after scrambled motion. Ordered input increased coordinate RMSE to **0.674** from **0.658**. Source motion accuracy fell from **9.32% to 4.09%** during math training.
* Symbol transformations to prose gave **4.174 BPB** after ordered symbols versus **4.207** after scrambled symbols. Ordered input improved two of three seeds. The symbol alphabet overlaps text, so this cannot establish abstract transfer.

The conflicting outcomes do not justify claiming reliable knowledge transfer. Future tests should include harder probes that random recurrence fails, completely disjoint symbol mappings and longer retention intervals.

### Resource measurements

In the equal exposure study, adaptive training averaged 61.5 ms wall and 62.5 ms CPU on motion, 186.5 and 182.3 ms on symbols, 66.7 and 62.5 ms on arithmetic and 172.6 and 177.1 ms on prose. Electric SESF averaged 154 ms wall and 156 ms CPU on prose. Peak process RAM across adaptive workers was 4.92 MiB versus 5.00 MiB for the original control. Workers run domains sequentially, so peak memory includes previous domains, evaluation and saving. Differences this small are not evidence of a memory advantage. CPU training used no GPU. Reports include actual exposure, BPB, RMSE, accuracy, source retention, time, eligible populations and visited populations.

## Windows GPU batch inference

The optional [Direct3D shader](../src/native/substrate.hlsl) keeps weights resident and each episode's traces in shared device memory. It accepts mixed observations with one output interface per batch. It supports up to 64 eligible populations, 256 steps per episode and 16,384 total observations per call. Training for the continuous substrate remains on CPU. The separate [byte engine GPU path](DEVELOPMENT.md) also supports forward training windows on a restricted shape.

```bash
d=experiments/substrate-first
for seed in 73 101 199; do
  for task in motion math symbols language; do
    "$S" gpu-check "$d/adaptive-$seed/$task.synthera" "$d/$task.valid" "$task"
  done
done
```

Windows 11, Core i7 7700 and GTX 1070. Each measurement includes 128 independent episodes of 32 steps, with four timed calls after warmup and alternating order. GPU timing includes packing, upload of inputs and synchronous output readback. It excludes compilation and initial weight upload. The CPU baseline uses one thread. These results do not apply to serial generation.

| Output | CPU ms | GPU ms | Maximum absolute error | Sampled local device MiB |
| --- | ---: | ---: | ---: | ---: |
| Motion | 7.409 | 0.992 | 0.000000626 | 10.86 |
| Mathematics | 8.140 | 0.944 | 0.000001907 | 10.86 |
| Symbols | 18.466 | 2.885 | 0.000012740 | 17.86 |
| Language | 17.100 | 2.821 | 0.000000775 | 17.86 |

The largest output index agreed across all 12 checkpoints. For continuous channels that index has no task interpretation, so absolute error is the primary check. VRAM numbers are samples of local process usage, not true peaks. Separate mixed input tests exercise both output heads and resizing across calls.


## Configurable stream training

The original stream command remains valid. Optional flags make experiments available on custom streams without changing the model format:

```bash
"$S" train-stream train.txt validation.txt scaled.synthera --seed 73 --populations 256 --eligible 16 --growth-window 0 --credit-window 128 --lr 0.4
"$S" train-stream next-train.txt next-valid.txt next.synthera scaled.synthera --credit-window 128 --lr 0.4
```

New models accept 1 to 1,024 populations, an eligible count within the stored count, a seed and a growth window (zero fixes eligibility). Credit windows accept 1 to 256 observations. Resume inherits architecture from the checkpoint and rejects architecture overrides. Training policies remain external to version 8; use the same flags for exact continuation.

`--credit full|local|shared-local|selective`, `--horizon 1|2|4`, `--reset-shared N` (zero disables), `--forecast-decode W` (zero to one), and component multipliers `--encoder-rate`, `--decoder-rate`, `--forecast-rate`, `--recurrent-rate`, `--router-rate` (zero to one) are experimental. The joint gradient is clipped before component scaling. The reset policy clears shared context before a transition but retains local traces, and detaches shared gradients at the same boundary. Defaults reproduce the original objective. The CLI reports the selected training policy and local update/reset counts. See [HORIZONS.md](HORIZONS.md#next-research-phase-rule-learning-shared-credit-and-capacity) for matched research controls and limitations.


## Wider representations and relational architecture

The external observation port still accepts 16 normalized channels or a symbol. The experimental recurrent core now supports internal widths 16, 32, 64 and 128 through `Fabric<W>`, `FabricState<W>` and `Trainer<W>`. Existing `Network`, `State` and `Learner` names are width 16 aliases. Numerical frames are zero extended into the wider state; symbol embeddings and recurrent projections scale with internal width. The continuous output adapter uses only 16 rows. This separates input dimensionality from recurrent capacity, but it is not yet a learned perceptual encoder.

- `--relations on` adds causal difference and elementwise product features from the preceding encoded observation, feeding them into the existing learned input and context projections. It uses no domain IDs, additional matrix weights, or rule scripts. Credit flows through consecutive encodings inside a window and detaches at its boundary. A reset also clears the previous observation.
- `--routing hierarchical` uses groups of at most 32 populations. Above 32 eligible populations, a coarse competition among bank leaders selects one bank, then a fine competition selects one population within it. Both winning scores contribute to the differentiable gain; both keys receive credit. One recurrent population executes. At 1,024 eligible populations the upper bound is 64 key evaluations instead of 1,024. This is a key evaluation count, not a measured speedup. Coarse leaders can require an additional sparse gradient block.
- `--growth gradual` recruits one or one quarter of current eligibility, whichever is greater, after the existing forecast progress gate. The gate can still respond to distribution changes. It does not establish mastery or solve interference.
- `--smoothing 0.05` uses uniform symbol label smoothing during training only; evaluation remains unmasked. `--forecast-stride 2` samples approximately half the forecast decoder objectives using a deterministic lifetime index hash and rescales their weight. It does not skip the ordinary readout objective or recurrent step.

```bash
./target/release/synthera-substrate.exe train-stream train.txt validation.txt wide.synthera --width 32 --populations 64 --eligible 2 --growth-window 2048 --relations on --routing hierarchical --growth gradual --credit-window 128 --smoothing 0.05
```

Default width 16 with default architecture continues to write version 8. Wider or modified architectures write version 9 with internal width and architecture flags. The loader verifies the width, configuration, file length and checksum. The CLI selects the appropriate width for training continuation, prediction and generation. Training policies are still external to the checkpoint; repeat them for exact continuation. Existing Studio and GPU inference continue to use the original engine/layout; experimental wider and relation aware models are CPU only for now.

## Frozen resident GPU readout training

Windows Direct3D 11 now has an experimental training path for the original width 16 continuous substrate with fixed eligibility (at most 64 populations). The recurrent and forecast weights remain frozen. Each update dispatches independent recurrent episodes, writes the representations into device memory, then trains the shared symbol adapter with a clipped batch gradient and fixed learning rate on the device. No activation, gradient or probability readback is needed during training. The final readback is the 4,352 FP32 symbol adapter coefficients (17,408 bytes), regardless of the number of updates. This excludes uploads, buffer memory and final evaluation. The CPU reference implements the same frozen update. Full recurrent credit assignment and continuous output training on the GPU remain open.

```bash
./target/release/synthera-substrate.exe readout-study data/diverse-v2/train/mixed.txt data/diverse-v2/validation/mixed.txt experiments/readout-v1
cargo test --release --locked resident_readout_matches_cpu -- --ignored --nocapture
```

The optional fourth study argument is an existing width 16 default architecture checkpoint with fixed eligibility. The study trains 16 KiB in 512 observation batches and evaluates 4 KiB. It records initialization and synchronized training times separately, probability parity, upload and readback bytes and dispatch count. It is a frozen readout comparison, not a benchmark of full neural training. Physical GPU correctness and performance remain unverified for this revision.


## Experimental binding, factorization and population maturity

`--binding on` enables a transient distributed association matrix. It reads the current encoded observation before writing the previous-to-current association with a decayed normalized delta update. The retrieved activity enters the learned recurrent context projection. The associative state is not a token cache, is not saved as model weights, and resets with shared context. Its reads and writes are detached for weight gradient computation. This is an experimental mechanism, not demonstrated abstract reasoning.

`--factorized on` replaces each local and context dense matrix multiply with two rank-four linear projections. The backward pass differentiates both factors. The legacy matrix spans remain allocated in v9, with unused coefficients zero initialized and unused by inference; effective trainable parameter count and active projection count exclude this padding. It reduces arithmetic, not stored file size or gradient buffer span yet. Width 32 and 64 factorized candidates are compared against the validated width 16 baseline.

`--balanced on` adds a modest log visit penalty during fine routing competition, without changing the gain's derivative through the selected key. `--growth mature` requires four times the configured stage exposure and a 15% forecast-error decrease before recruiting one population. This more conservative gate is still a proxy for maturity, not a verified capability threshold.

The population limit is now 16,384. Width 128 at that limit can require over 2 GiB of FP32 storage. Allocation uses a fallible reservation; checkpoint loads check exact size before allocating and skip random initialization. See [500M scale checks](SCALING.md#500-million-parameter-pilots).

## Parallel resident readout

The optimized Windows readout trainer uses 16 observation gradient tiles (up to 32 independent groups per batch), followed by a reduction and globally clipped update. The serial shader is retained as a control. Pure symbol batches send one float per input instead of 17; mixed observations use the existing representation. Each update now uses three dispatches rather than two, with about 544 KiB of extra gradient scratch at the maximum batch. The final readback is unchanged at 17,408 bytes. The benchmark reports CPU, serial GPU and parallel GPU times, initialization, transfer counts and prediction parity. The parallel path is experimental, and full recurrent GPU credit remains an open milestone.

```bash
cargo test --release --locked parallel_readout_matches_serial_and_cpu_partial_batch -- --ignored --nocapture
./target/release/synthera-substrate.exe readout-study data/diverse-v2/train/mixed.txt data/diverse-v2/validation/mixed.txt experiments/readout-v2
```
