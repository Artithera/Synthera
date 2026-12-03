# Synthera research and training

The Sparse Electrochemical State Fabric (SESF) is a **nonTransformer** recurrent, sparsely routed language model with electrical, chemical and proteinlike state variables. Its neuromodulation and local recurrence are research hypotheses, not evidence of superior intelligence.

## Bounded reproducible experiments

The [research workflow](../.github/workflows/research.yml) trains three experimental conditions on identical 1024-byte chunks from a pinned Tiny Shakespeare corpus:

| Variant | Active groups | Training selection |
| --- | ---: | --- |
| sparse-uniform | 2 of 4 | Deterministic seeded random order |
| sparse-novelty | 2 of 4 | Descending count of distinct byte trigrams |
| all-uniform | 4 of 4 | Same seeded random order |

Each run has a default allowance of 256 additional steps, up to four corpus passes (1024 steps total), a 600-second model execution budget and a 20-minute workflow timeout. Checkpoints and metrics are uploaded as short-lived artifacts. A SHA-256 fingerprint binds resume checkpoints to the exact corpus, seed, architecture and hyperparameters. Resumption starts at a completed segment boundary and uses the exact preceding model state. The underlying optimizer is SGD without moment state.

The dataset is pinned to `karpathy/char-rnn` commit `6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e`. The first 262144 bytes are available only for training; the next 8192 bytes are validation; the subsequent 8192 bytes form a sealed, never tuned test split. This is a **small language prediction experiment**, not general language capability training.

Run locally on Rust stable using Git Bash after obtaining the corpus:

```bash
cargo run --release --bin synthera-research -- --source path/to/input.txt --out experiments/first --mode uniform --max-steps 20 --budget-seconds 600
```

Artifacts include `checkpoint.synthera` (latest model), `best.synthera` (lowest observed validation BPB), `metrics.csv`, `summary.txt` and `progress.txt`. The model format remains compatible with the existing inference and GUI.

Resume after downloading a previous artifact into a directory (keep all other hyperparameters identical):

```bash
cargo run --release --bin synthera-research -- --source path/to/input.txt --out experiments/next --mode uniform --max-steps 40 --resume-dir experiments/first
```

In GitHub Actions, `workflow_dispatch` accepts an optional `resume_run_id`, `max_steps` override and a restart flag. By default, subsequent workflow runs automatically retrieve the latest completed artifact and train 256 additional steps, stopping at four corpus passes. If the artifact has expired, a new experiment starts. Artifacts expire after fourteen days. The repository is **private**, so hosted runner usage draws from finite included GitHub Actions minutes; it is not unlimited free computing. No paid GPU or external AI service is used.

## Context-free validation references

Each fresh or resumed run writes two reference losses to `summary.txt`: a uniform
byte model (8 BPB) and an add-one-smoothed unigram model. The unigram fits byte
counts on the full training split once and scores the same validation bytes as
SESF. Neither reference reads the sealed test split. The unigram sees all
training bytes even in early SESF runs, so it is a simple context-free reference,
not a compute- or training-step-matched comparison.

## What these tests do and do not establish

- Compare heldout bits per byte, byte accuracy, throughput, process peak RSS and elapsed seconds. Higher speed without better validation is not necessarily better learning.
- Sparse and all-group conditions have equal total parameters but different active compute; they are **not** a FLOP matched benchmark.
- Novelty ranking by byte trigrams is a speculative data curation heuristic, not a proven improvement.
- No Transformer, Mamba or RWKV reference is implemented in this workflow; do not claim superiority from internal ablation results.
- Training resets recurrence on each segment, giving exact checkpoint continuation but not measuring long document retention.
- No currently implemented GPU training, learned associative memory, eligibility trace optimizer, ternary weight training, or distillation exists in this milestone.

## Next controlled research stages

1. Profile recurrent state updates, learned routing, output projections and manual gradient computation; optimize critical CPU kernels.
2. Add no-surprise, no-chemical, no-protein, no-relay and routing ablations.
3. Add matched parameter and compute external baselines with Transformer and modern recurrent sequence models.
4. Test compressed, learned associative storage and delayed recall with separate validation datasets.
5. Compare local eligibility traces and truncated backpropagation for both memory and training convergence.
6. Investigate quantization aware learning, packed low precision group weights and mixed precision operations.
7. Evaluate adaptive capacity growth, shared weights, improved curricula and optional Pascal compatible GPU acceleration.
8. Run multiple seeds and multiple datasets before any claims of superior sample efficiency or general language competence.

Never check downloaded corpora, checkpoints or generated training artifacts into Git history.

Note: the deterministic segment order repeats for up to four passes; this is small scale language modeling research, not broad foundation model training.
