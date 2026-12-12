# Shared hierarchy research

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
