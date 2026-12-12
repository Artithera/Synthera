# Shared hierarchy research

See [Developmental populations](DEVELOPMENT.md) for the subsequent matched trials, slow boundary calibration and shared state interventions on the original checkpoints.

## Motivation

The owner's 250M, ten epoch run (1 MiB unique, 10 MiB exposure) improved validation from 2.636130 to 2.144862 BPB, but all epochs solved 0/8 semantic pairs. All five final samples were valid UTF-8 but incoherent. At epoch ten the intact remote context beat donor context by only 0.01543937 BPB at gap 32 and 0.00442682 at gap 96, winning 18/32 blocks at each distance. Reordering was slightly beneficial at gap 32. These measurements motivate a shared temporal representation, not a claim that bank routing alone caused the failure.

## Research basis

Hwang, Wang and Gu, [Dynamic Chunking for End-to-End Hierarchical Sequence Modeling](https://arxiv.org/abs/2507.07955), July 2025, section 2: encoder/decoder residual paths at each resolution, similarity between adjacent encoded positions for boundaries, selection of boundary positions for a shorter sequence, a smoothing/causal expansion path, and a ratio objective to control compression. Their experiments show benefits in their architectures and training regime; they do not establish that our SESF variant will benefit. H-Net's inner networks can use sequence models such as state space models. We retain the existing sparse recurrence and no attention cache.

## Implementation

The optional hierarchy pathway appends 24,674 shared FP32 weights (257*32 input rows, 2*33 gate coefficients, 256*64 output coefficients), independent of bank count. At each observed byte, a 32-wide encoder combines the observed byte embedding, local recurrent state and current mean group voltage. Two nonlinear recurrent stages aggregate that representation at different learned rates; scalar gates depend on differences between adjacent encoded vectors. Both states are available to the shared byte decoder and propagate gradients back through the group bus. The zero initialized decoder preserves original predictions exactly upon upgrade. The fixed-gate control uses the same architecture and initial parameters but constant 0.25 and 0.0625 gates. The learned variant adds a 0.03 penalty on squared deviations of window-mean gates from those targets. The gradient is exact for these soft updates, except existing detached hard population routing, surprise and BPTT limits. There is no future target input, external tokenizer, retrieval buffer or attention.

The soft pathway is **not** H-Net's discrete chunking: all shared candidates are calculated each byte, and the gate statistics are not actual compression ratios. It is a causal soft precursor and has bounded state but no demonstrated speedup. H-Net uses a distinct hard selector, confidence smoothing and compression loss. An additional hard variant is included as an experimental control, described below. Nonlinear mixing provides compositional capacity, not proof of concept formation. No online full adaptation with hierarchy. GPU offloads existing group heads only; shared hierarchy runs on CPU.

## Matched local study

```bash
./target/release/synthera-language.exe hierarchy-study data/train/tinystories-v2.txt data/validation/tinystories-v2.txt experiments/hierarchy-study 32
```

Six configurations across seeds 73, 101, 199. All use the 17M banked shape, one pass, CPU, sparse momentum, LR 0.8, 512 bytes per update. Base, fixed, hard and learned variants use four carried streams of 128 bytes credit. Base and learned also run with one 512 byte stream; this changes segmentation as well as credit, so compare within matching stream configurations and do not interpret the contrast as pure BPTT length. Outputs contain matched n-gram references (unique data), validation BPB, wall time, context donor and reorder interventions, 120 paired reasoning contrasts, and generated samples. No default is promoted. Parent stops launching children after 300 seconds; children have cooperative 45-second budgets. No cloud training jobs.

## Upgrade existing 250M

Use the diverse corpus builder with a new directory and initialize from the best completed prior run using --init-run. Add hierarchy to electric,banked. Exact resume on the same stage still checks corpus hashes. Existing model checkpoints remain unchanged. The hierarchy flag is stored in the v6 extension; old readers reject unknown flags. --references on calculates stronger n-gram comparisons on the current selected stage data only (not the entire pretraining ancestry); --reasoning on evaluates paired contrasts. hierarchy.csv reports mean gates and threshold counts in soft mode, or actual events in hard mode. Evaluate transfer, context retention, generation and learning per second before declaring an architectural gain. Diverse examples teach cross-domain analogies without using frozen challenge entities. No measured result for this new variant yet.

## Experimental discrete events

`hierarchy-hard` retains the same shared parameter shape but accumulates the learned gate probabilities as a causal phase signal. A medium event occurs when the accumulator reaches one. The slow stage may update only at medium events after its own phase reaches one. Both stages otherwise hold their state exactly. At inference, non-event candidates are skipped. Training computes counterfactual candidates to obtain a straight-through surrogate derivative with respect to the soft gate, while using the actual hard write in state gradients. Phase transitions are detached. This is not the paper's cosine threshold router, STE confidence dechunking or exact gradient. The soft variant remains the exact-gradient control. The approximate 4 and 16 byte event spacing is a target, not guaranteed; observe event counts and held-out quality. The shared encoder and output decoder still run each byte, so reduced candidate updates do not establish a measured overall speedup. The new flag also requires the current checkpoint reader. No hard-event speed or intelligence result is claimed.

To measure stronger references on the exact original 250M corpus without training another model:

```bash
./target/release/synthera-language.exe references experiments/language250m/train.txt experiments/language250m/validation.txt experiments/language250m-references
```

The output includes hashes and exact byte counts. N-gram fitting is one pass over unique data, not a comparison at equal compute or repeated exposure. The original 250M checkpoint is not modified.

## Chunk content experiment (second generation)

The initial hierarchy study completed 18 runs across three seeds. The first shared temporal states improved mean validation loss slightly at matched exposure but did not improve BPB gain per training second; all paired reasoning scores were zero. This motivates a distinct architecture rather than further capacity scaling.

The [H-Net paper, sections 2.2 and 3.3](https://arxiv.org/html/2507.07955v2) motivates cosine-based boundary detection, nested compression, confidence smoothing and a target ratio objective. This implementation is an original causal adaptation, not a reproduction: the trainable diagonal query/key projections compare adjacent shared vectors, and a sigmoid with a learned bias calibrates their cosine distance. Hard boundaries close the *previous* chunk; an averaged content vector is transformed with a learned dense recurrent matrix. A second stage pools completed lower-level representations. Minimum and maximum chunk lengths constrain collapse. Each completed state is interpolated into a persistent reconstruction using its boundary confidence. A shared byte encoder/decoder provides a local residual path across bank switches. The recurrent candidates and their backward matrix operations execute only on actual events. Accumulator and decoder work still occurs per byte. Task gradients flow through confidence smoothing on events, not through discrete selection itself. The mean-probability penalty targets 0.25 at each level on eligible inputs; it is not the paper's ratio loss and does not enforce an actual 4:1 event ratio. No counterfactual coarse matrices are evaluated at skipped positions. This approach intentionally trades the earlier surrogate for true conditional coarse computation.

Three optional controls share a stored 20,642-parameter shape: `chunk-local` uses only the shared byte encoder/decoder, `chunk-fixed` closes chunks every four inputs per stage, and `chunk` learns content-dependent boundaries. All have zero initialized residual heads and can be added to original electric/banked checkpoints without changing initial predictions. Existing hierarchy weights cannot be replaced by the new architecture. The bank selector itself remains unchanged. The local control leaves coarse parameters unused, so compare stored size and active compute separately. The chunk stages operate on pooled vectors, not explicit symbolic concepts.

```bash
./target/release/synthera-language.exe chunk-study data/train/tinystories-v2.txt data/validation/tinystories-v2.txt experiments/chunk-study 32
```

The same 18-run design compares base/local/fixed/learned at four streams and base/learned at one stream with longer credit. Retains original study command and results. Reports BPB gain per training second, paired context and reasoning, and the matched n-gram references. Each chunk run also writes `chunk-events.csv` with measured event counts per byte, conditional gate means and decision counts. These are event rates, not measured FLOP savings or semantic boundaries. The independent corpus builder now preserves whole delimited stories or contiguous source blocks instead of mixing individual sentences; use a new output directory. No expensive training is initiated automatically. Validate unit tests and matched studies before upgrading the 250M checkpoint.

## Integrated fabric experiment

The 18-run chunk study suggested that a shared byte encoder explained most of the matched-exposure improvement, but fixed and learned chunks were nearly tied and all but one reasoning run scored zero. New opt-in controls isolate order-sensitive pooling, shared recurrent drives, and learned bank selection:

- `chunk-ordered`: position-dependent lane permutations in both accumulators preserve sequence order without extra dense operations. This is a bounded compressed representation, not injective encoding of arbitrary strings.
- `chunk-integrated`: adds trainable zero-initialized per-lane scales connecting the same shared byte embedding and previous hierarchical state to every group's recurrent drive. Gradients reach the embedding and previous chunk state. The existing group-specific embedding remains as a residual.
- `chunk-semantic`: adds learned 32-dimensional bank prototypes scored against current shared byte embedding and preceding context. Selection uses the highest score with periodic deterministic exploration (one in 16 routing ticks at cadence one); the chosen score enters the differentiable group gain. Hard bank selection is detached; this is a learned context router, not evidence that its banks represent semantic concepts. Group choice within the selected bank remains unchanged.

Original flags and checkpoint prediction behavior remain unchanged. The ordered and integrated pathways can extend a plain electric/banked model with neutral initial predictions; semantic routing changes which groups execute, so cannot be attached to an existing model via a neutral upgrade. The new shared decoder backward pass reduces repeated state-adjoint accumulation; floating point rounding may differ in subsequent training.

Run after the existing 250M experiment, from the mixed corpus:

```bash
./target/release/synthera-language.exe fabric-study data/diverse-v2/train/mixed.txt data/diverse-v2/validation/mixed.txt experiments/fabric-study 256
```

Five configurations, three seeds, 256 KiB default (up to 1024 KiB), one pass on identical unique source bytes, 16 KiB development data. Per-child budget 180 seconds; cooperative parent stops launching after 1800 seconds. Baselines and reasoning/context/generation metrics remain. No new default or measured performance claim.

## Stability, routing utilization and width

The 256 KiB fabric study gave semantic routing the highest mean training throughput and 11/360 paired reasoning wins, versus 1/360 for the original control. Its predictive loss remained above ordinary chunk encoding. Integrated seed 199 had 4.488535 validation BPB despite ordinary gradients; a causal mechanism is not established. `chunk-stable` bounds each shared drive coefficient through 0.25*tanh, bounds the bank score with tanh, and subtracts a detached count-based utilization penalty during bank selection. The selected score still receives task gradients; hard choices remain detached. The boundary penalty uses observed hard event frequency per stage and a sigmoid straight-through derivative only where a boundary is optional. This is a surrogate, not an exact derivative through the discrete router. The slow target is conditional on medium events. `chunk-wide` adds a second independent 32-lane hierarchical encoder and decoder, for 64 combined shared readout lanes. The original 32-lane stream alone controls bank routing and group drive. This is a dual-stream width experiment, not a fully connected 64-lane recurrent hierarchy. Both new semantic variants require fresh initialization. Original flags remain unchanged. Validation telemetry includes routing.csv, per-bank usage, and second-stream event counts. `--adaptive-lr validation` uses a 0.005 BPB minimum improvement and two completed validation epochs of patience before halving the next epoch's rate, with the existing floor. Resume restores the plateau state from reports. No claim of improved quality before matched runs.

```bash
./target/release/synthera-language.exe stability-study data/diverse-v2/train/mixed.txt data/diverse-v2/validation/mixed.txt experiments/stability-study 256
```

Four configurations across three seeds. Same exposure, one epoch, CPU. No training jobs started automatically.

Stable shared input values are also tanh bounded; with bounded hierarchy state the additional drive is at most 0.75 in magnitude per lane. Group and bank usage reports are validation routing observations, not direct measurements of optimizer updates. The original controls remain unchanged. GPU packed mode remains a separate approximate numerical experiment.
