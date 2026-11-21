# Synthera research architecture

## Research basis

The attached research report *Beyond Transformers: Reinventing the Architecture of Intelligence* surveys RWKV, xLSTM, S4/Mamba, Hyena, RetNet, Titans, liquid networks, spiking systems, predictive coding and several speculative proposals. It specifically motivates linear time recurrence, adaptive compute, episodic traces, and explicit efficiency measurement. The paper's invented proposals are hypotheses, not empirical validations, and several examples retain Transformers or symbolic interpreters. Synthera deliberately takes the non symbolic, non attention recurrent direction.

## Contract

A model is a parameterized conditional distribution `p(next byte | previous bytes, recurrent state)`, trained from arbitrary streams by cross entropy, with no domain specific command grammar. The architecture is reusable across datasets. At present the tokenizer is a fixed 256 byte vocabulary with a separate start of document input row; it requires no external tokenizer asset. This enables a minimal self contained model, but is expensive in sequence steps per semantic token.

### Pulse update

For each active cell i, let h be electrical activity, z a slow adaptation trace, x the previous observed byte embedding, and u a smoothed surprise variable. Learned recurrent couplings a,b,c,d and learned gate g define:

```text
drive_i = embedding[x,i] + a_i*h_i + b_i*h_(i-1) + c_i*z_i + d_i*z_i*h_i
r_i     = sigmoid(g_i + 1.5*(u - 0.5) + 0.4*z_i)
h'_i    = h_i + r_i*(tanh(drive_i) - h_i)
q_i     = sigmoid(t_i)                          # learned slow retention
z'_i    = q_i*z_i + (1 - q_i)*h'_i
```

Inactive h decays by 0.96 while its z still changes according to the learned retention. Eight cell groups compete using the summed magnitude of learned input drive and trace feedback. The strongest configured groups activate; high surprise permits one extra group. The output distribution is a learned 256 way softmax over active cells. Hard top-k routing is nondifferentiable; gradients flow through *selected* state dynamics, embedding, output weights, gate and trace retention. A top-k surrogate or differentiable routing remains future research.

Surprise `u` is an exponentially smoothed normalized negative log likelihood of the observed next byte. It is computed causally from the label already observed, not from future inputs. Fixed surprise coefficients and decay are architectural hyperparameters, **not** themselves learned. The trainable gate and trace retention are neuromodulation/plasticity analogs; no discrete chemical species are simulated.

Training uses 32 byte truncated backpropagation through time, clipped gradients, and RMS style adaptive updates with persisted optimizer accumulators. The dense recurrent control performs a full width by width recurrent matrix update, with identical input and output byte projections. The `counts` control only uses optional hashed n-gram evidence and cannot be created without a bank. Optional memory bank blending changes likelihood and contributes a tempered neural gradient, so ablations should set slots to zero.

### Portable file

A `.synthera` file is a versioned SQLite database with exactly two tables: `core` (configuration, trained weights, optimizer accumulators, stream state, counters) and `bank` (optional hashed count memory). The core block uses magic `SYNTHRA2` and a trailing 64 bit noncryptographic integrity check; model blocks have a strict size and numerical range bound. The database carries a version and application identifier. The whole file can be copied and loaded on another machine with the native SQLite runtime, no independent database or weights folder. Save is staged and published without overwriting an existing checkpoint. Format v1 core files are read and upgraded to v2 on next save; new gates/traces are initialized in a migration.

The checksum detects accidental corruption, **not** malicious tampering. Unknown model schemas and versions fail closed. Only load files from trusted sources: SQLite is a general purpose parser, not a hardened model sandbox.

### Memory characteristics

Model parameters are loaded into RAM, with count bank rows cached on demand. The bank keeps a bounded cache and uses SQLite for overflow; checkpoint size can exceed the active bank cache. However, OS SQLite page cache, training optimizer buffers, temporary database backup, and dense output projections add overhead. No GPU backend, neural weight paging, on demand expert loading, automatic clustering, or compression is currently implemented. Report actual RSS, peak RSS, CPU time, throughput, disk bytes and evaluation likelihood before claiming resource savings.

## Evaluation protocol

1. Train on a fixed corpus; keep a separate held out dataset or stable train/validation split that excludes duplicate data.
2. Compare Pulse against the dense recurrent control and an external established Transformer/SSM benchmark at matched training tokens, compute budget, and where practical model parameter count. `synthera compare` only implements the first ablation.
3. Report bits per byte (lower is better), next byte accuracy, sample quality, elapsed time, bytes per second, peak memory, trainable parameter count, and checkpoint size.
4. Run multiple seeds and several widths; test long range dependencies, compositional generalization, continual training, forgetting, and training stability.
5. Ablate learned traces, gates, surprise recruitment, sparsity and optional count bank independently. Record baseline vs modification; retain failed experiments.

## Roadmap

- **Now:** a working train/eval/generate/resume/serialize pipeline and sparse adaptive recurrent substrate, small CPU baseline and regression tests.
- **Next:** efficient batching / scan approximations, proper train/validation manifests, scheduled checkpoints, higher throughput dataset streaming, parameter matched automated baselines, learned routing, and quantitative neurodynamic ablations.
- **Later:** learnable memory allocation, more flexible learned multiscale adaptation and homeostasis, quantized tensors, CPU and GPU kernels, selective parameter paging, multimodal input encoders sharing the same core substrate, long context probes and foundation scale training.
- **Unproven:** superior capability at lower parameters, biology faithful molecular processes, frontier reasoning quality and extreme energy efficiency.

The goal is a **research platform for general purpose intelligence architectures**, not a completed substitute for a frontier LLM.
