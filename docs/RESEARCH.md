# Synthera research and training

The main question for the Sparse Electrochemical State Fabric is how much useful language capability it can learn and serve within a fixed compute and memory budget. The current engine runs on CPU. Checkpoint size matters only when it affects runtime costs such as loading, memory residency or latency.

## How to compare changes

1. Fix the hardware, input order, data split, seeds, initialization, optimizer settings and evaluation prompts. Record any intentional differences. Compare both equal training exposure and equal CPU time. Report how long each arm takes to reach the same validation target, including failures to reach it.
2. Track validation BPB, accuracy, context reversals and the quality of unseen continuations. Include a frozen count baseline. Keep a separate test set for the final decision. Measure repeated text, valid UTF8, relevance, consistency and originality.
3. Report training and inference wall time, CPU seconds, throughput and peak resident memory. Measure cold startup separately from sustained evaluation and generation. Use a fresh process per arm for RAM comparisons. Include GPU time, utilization and peak VRAM when a GPU backend exists.
4. For equivalent outputs prefer the cheaper implementation. For a change in predictions, compare quality at the same budgets and disclose any tradeoff. Repeat across seeds and inputs before changing defaults. The [language milestone](LANGUAGE_MILESTONE.md) defines the capability checks.

The language harness appends train and validation wall seconds, process CPU seconds and peak resident bytes to `metrics.csv`. Windows records kernel plus user time around each phase and peak working set through validation. Linux reports peak RSS via VmHWM. Unsupported counters are blank. CPU intervals include callbacks. The peak covers the process since startup, including previous phases and epochs. The two arms of `synthera benchmark` share a process, so the second peak includes the first arm. Never subtract peaks to estimate model memory.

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
* [Associative memory](LANGUAGE_MILESTONE.md#contextual-memory) is experimental. GPU training, an eligibility trace optimizer, ternary weight training and distillation remain outside this milestone.

## Next controlled research stages

1. Profile recurrent state updates, routing, projection and gradients. Measure the cost of retrieval separately. Test whether less retrieval can preserve context gains while reducing repetition and latency.
2. Add no-surprise, no-chemical, no-protein, no-relay and routing ablations.
3. Add matched parameter and compute external baselines with Transformer and modern recurrent sequence models.
4. Test compressed, learned associative storage and delayed recall with separate validation datasets.
5. Compare local eligibility traces and truncated backpropagation for both memory and training convergence.
6. Investigate quantization aware learning, packed low precision group weights and mixed precision operations.
7. Evaluate adaptive capacity growth, shared weights, improved curricula and optional Pascal compatible GPU acceleration.
8. Run multiple seeds and multiple datasets before any claims of superior sample efficiency or general language competence.

Never check downloaded corpora, checkpoints or generated training artifacts into Git history.

Note: the deterministic segment order repeats for up to four passes; this is small scale language modeling research, not broad foundation model training.
