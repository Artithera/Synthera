# First usable language milestone

The primary objective is a trainable, useful general purpose SESF model. First demonstrate coherent, original continuations on unseen prompts. Statistical probes are supporting evidence, not substitutes for end to end neural training.

## Windows quick start

From Git Bash in the repository:

```bash
cargo build --release --locked --bins
./target/release/synthera.exe corpus --dataset tinystories --data data --max-train-mib 1
./target/release/synthera-language.exe --train data/train/tinystories-v2.txt --valid data/validation/tinystories-v2.txt --out experiments/language-smoke --preset smoke
```

Create the parent directory first with `mkdir -p experiments`. Use a fresh output directory for each run. The native downloader is Windows only; the experiment itself runs on Linux with separately acquired corpus files. The default experiment selects 64 KiB train and 16 KiB validation prefixes, three epochs and a cooperative 600 second compute budget. Prefixes can end in partial stories. The full corpus is not loaded. The original trainer and portable checkpoint format are unchanged.

| Preset | Groups | Active groups | Width | Approximate parameters |
| --- | ---: | ---: | ---: | ---: |
| smoke | 8 | 2 | 32 | 136K |
| 1m | 16 | 4 | 128 | 1.07M |
| 5m | 32 | 4 | 320 | 5.34M |
| 10m | 64 | 4 | 320 | 10.69M |

Start with smoke; do not assume that larger models improve quality or fit the time budget. Change one setting at a time. Compare routing intervals 1 and 32, gradient windows 32 and 64, and learning rates using identical inputs and seed. Repeat promising settings with seeds 73, 101 and 199. Increase data volume only after measuring throughput and validation improvement.

The harness saves exact selected corpus hashes, a frozen add-one bigram comparison, untrained validation loss, per-epoch heldout metrics, immutable improving checkpoints and five fixed prompt continuations per improvement. It reports invalid UTF8 and exact 32-byte training overlap, without hiding malformed outputs. The checkpoint selection uses validation only; these numbers are not an independent test. Prompts that appear verbatim in either selected corpus are skipped. The exact passage audit does not exclude all shorter or approximate overlaps. Never publish selected corpus snapshots as model artifacts.

## Resume training

The manual Language Milestone workflow restores the newest retained artifact from a completed main branch language run by default. Set `resume_run_id` to choose a specific run (including the original 12 epoch run, 48763626443), or set `restart` to deliberately initialize new weights. Keep the same preset and training prefix size. The trainer verifies the selected corpus SHA256 hashes, learning rate, model dimensions, seed, routing interval and cumulative trained bytes; incompatible or unavailable checkpoints fail rather than silently restarting. The previous best validation loss is checked again with the current engine. Older artifacts without a latest epoch entry resume from their last saved best checkpoint.

Epochs now mean additional epochs, and metrics use cumulative epoch numbers. Every fully evaluated epoch is checkpointed, including epochs that did not improve validation; only the latest and best model files are retained in the new run. If training is cancelled before finishing an epoch, that partial epoch is not saved. Artifacts are retained for fourteen days for new runs; download them for durable local storage. Failed runs can be resumed if a valid completed checkpoint was uploaded. The workflow defaults to 1024 KiB and eight additional epochs, while the CLI defaults are unchanged.

To resume a downloaded artifact locally (use an unused output directory):

```bash
./target/release/synthera-language.exe --train data/train/tinystories-v2.txt --valid data/validation/tinystories-v2.txt --out experiments/language-next --preset smoke --train-kib 1024 --epochs 8 --resume-dir experiments/language-prior
```

The existing SGD trainer has no optimizer moments to restore. Sessions reset at epoch boundaries, so continuing from a completed checkpoint preserves the model weights and cumulative exposure without a mid epoch state requirement. The budget still applies to each invocation. No corpus snapshots are uploaded.

## Advancement gates

1. Demonstrate repeatable loss reduction and beat the frozen bigram on validation across seeds; add matched recurrent and Transformer controls before claiming architecture superiority.
2. Manually review unseen continuations for grammaticality, coherent narrative, prompt relevance and originality. Reserve independently sourced test stories and new prompts for a final frozen evaluation.
3. Profile training, then implement a controlled improved optimizer, efficient parallel CPU/SIMD kernels and optional Pascal compatible CUDA acceleration. Validate numerical equivalence and measure quality per unit compute. Avoid adding a GPU dependency to the default Rust build.
4. Develop and test longer credit assignment and learned multiscale memory; integrate into production only if heldout language quality improves. Evaluate scaled variants at equal compute and data budgets.
5. Once coherent generation is reproducible, add instruction data, conversation formatting, task evaluation and instruction tuning.

No gate is considered passed merely because the program compiles or a synthetic test improves. No trained model or GPU acceleration is claimed by this milestone infrastructure.
