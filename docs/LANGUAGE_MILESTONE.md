# First usable language milestone

Language is one evaluation domain for the [continuous substrate](SUBSTRATE.md). These generation and retention requirements still apply to language improvements.

The objective is coherent, original continuations on unseen prompts with less training and inference work. Compare time to a given quality level and quality at a fixed CPU and RAM budget. Follow the [efficiency protocol](RESEARCH.md#how-to-compare-changes) alongside the capability checks below. Statistical probes provide supporting evidence.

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

## Intrinsic learning and matched budgets

The [SESF 2.0 study](SESF2.md) compares internal state updates with
retrieval disabled, fixed population controls, and associative baselines.
Run `synthera-language compare TRAIN VALID NEW_DIRECTORY 32 300` for
the pilot or append `intrinsic` after `256 3500` for the larger study.
These commands evaluate the eight historical pairs and 120 additional
pairs. Selection still requires generation quality, generalization and
repeatable improvements at comparable cost.

## Contextual memory

The optional memory learns to match a sequence of relay states to earlier states in the same session. It contributes to the actual next byte distribution during training, validation, sampling and generation. It can exploit repetition, including names and spelling. That alone cannot establish that the model understands who did what.

Run a matched comparison in Git Bash after the build and corpus commands above. Each arm gets the same data, initial SESF weights, credit window, training exposure and time limit. Each output path must be unused.

```bash
mkdir -p experiments
for seed in 73 101 199; do
  for mode in off on; do
    ./target/release/synthera-language.exe \
      --train data/train/tinystories-v2.txt --valid data/validation/tinystories-v2.txt \
      --out "experiments/context-$seed-$mode" --preset smoke --seed "$seed" \
      --train-kib 64 --valid-kib 16 --epochs 1 --budget-seconds 120 \
      --credit-window 128 --future-word-weight 0 --memory "$mode" || exit 1
  done
done
```

**Mechanism.** Normalize the shared relay by the square root of its squared norm plus 0.000001. For each of the previous 256 positions, compute the dot product between the current key and that earlier key. Combine the current similarity with the previous three similarities at the same distance using learned coefficients initialized to 4, 2, 1 and 0.5. Missing comparisons contribute zero. Softmax over positions assigns mass to the bytes observed immediately after those keys. A byte enters memory only as the next input. A learned sigmoid gate initialized at logit −2 mixes this distribution with the vocabulary head. It is capped at 0.9999 and disabled for empty history.

Training minimizes the sum of two byte losses. The mixture loss trains the gate, all four coefficients and the recurrent features on both sides of each comparison within the credit window. The vocabulary loss trains the underlying generator even when retrieval already predicts the byte. Reported BPB uses only the actual mixture predictions. Earlier keys remain readable across updates with their gradients detached. Streaming adaptation keeps the coefficients fixed and weights the local vocabulary update by its share of the target probability. Each fresh session starts empty. History resets between files and can span stories within a file. State storage scales with 260 relay vectors per session. Each prediction adds at most 256 vector comparisons.

**Checkpoints.** The CLI defaults to memory off for new models and inherits the saved architecture when resuming. Use `--memory on` to upgrade a previous baseline into a fresh output directory. The harness verifies the original best score first, then evaluates the upgraded best again. The previous artifact stays intact. Explicitly disabling memory when resuming a memory model fails. For the manual workflow select `standard` and `memory` with the same baseline run ID or restart both. Both profiles use zero future word weight. The existing `semantic` profile remains available. For the ordinary trainer use `synthera init --memory --out seed.synthera`. All readers recognize v5 automatically.

**Interpretation.** Use `metrics.csv` for the whole validation prefix and throughput. Use `context.csv` for a bounded intervention at initialization and after each epoch. From up to 32 complete 288 byte blocks after the first block, score only the final 32 bytes. Keep 32 or 96 immediately preceding bytes identical and vary the 160 bytes before those. The donor comes from the corresponding region of the preceding block. The reordered control reverses the order of ten 16 byte chunks without changing their contents. Fewer than 576 validation bytes yields a header only.

Positive differences in BPB favor intact history. The base and uniform controls rescore the same intact states using only the vocabulary head or the same gate with equal weight on each past position. These isolate readout effects while keeping the original surprise trajectory. They coincide with intact scores when memory is disabled. Compare with initialization to separate the prior from learned behavior. Donor blocks can share a story and reordering can disrupt words. These scores measure prediction sensitivity. Check the paired reversals in `semantic.csv`, generated samples, copying and independent test material before claiming contextual reasoning.

### Local Windows pilot

The commands above and a second comparison with `--train-kib 256` used seeds 73, 101 and 199, one pass per arm, and the same 16 KiB validation prefix. Values are arithmetic means. Training exposure was matched within each size. Memory required more compute per byte.

| Train KiB | Readout | Validation BPB | Accuracy | Train bytes/s | Validation bytes/s | Bigram BPB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 64 | Standard | 6.374 | 18.97% | 28,224 | 132,090 | 3.511 |
| 64 | Memory, mixture loss only at `508cb2e` | 3.661 | 38.53% | 18,431 | 59,969 | 3.511 |
| 64 | Memory, both losses at `022a897` | 3.647 | 38.57% | 18,650 | 63,588 | 3.511 |
| 256 | Standard | 5.138 | 18.97% | 30,864 | 133,381 | 3.375 |
| 256 | Memory, both losses | 3.539 | 39.39% | 19,873 | 61,850 | 3.375 |

On the 96 byte gap sample, adding the direct vocabulary loss at 64 KiB improved the vocabulary head alone from 7.931 to 6.405 BPB. At 256 KiB, using the donor cost 0.159 BPB, reordering cost 0.158 BPB and uniform retrieval cost 1.133 BPB. Some sensitivity existed before training. Donor and reordering costs at initialization were 0.094 and 0.086 BPB.

The three 256 KiB memory models scored 3.554, 3.540 and 3.522 BPB in seed order. They solved 2, 4 and 3 of eight paired reversals, compared with 2, 3 and 3 at initialization. The learned gate assigned about 92% of probability mass to retrieval. The 15 continuations repeated fragments and only six were valid UTF8. None contained an exact 32 byte training window. These results support context sensitive retrieval. Coherent generation, reliable fact binding and the bigram gate remain open. This is a development comparison on shared validation data.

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

## Semantic learning experiment

The semantic learning profile introduces a training-only independent 64-class head that predicts a hash of the next complete ASCII word of at least four letters, up to 96 bytes ahead, at word starts. The auxiliary gradient is added to the voltage state gradients before backpropagation through the existing electrical, chemical, protein and relay dynamics. The auxiliary routing gains are fixed, and the head is initialized deterministically at each epoch. It is discarded at inference. The normal next-byte loss and inference weights retain their existing meaning. Word hashes are a noisy proxy for lexical identity, not semantic labels; collisions, ASCII bias and common long function words limit the signal. It never reads validation or test data.

The trainer also decouples the backpropagation window from the checkpoint's routing configuration. The workflow defaults to 128 bytes (previously 64), and 0.3 auxiliary loss weight. The command line defaults to the original configuration and zero auxiliary weight, preserving baseline behavior. The existing checkpoint can resume with either profile; this is a deliberate training objective change, not an exact continuation of the previous objective. The per-run report records both settings. Longer windows change optimizer update frequency as well as credit horizon.

Research motivation: [TinyStories (Eldan and Li, 2023)](https://arxiv.org/abs/2305.07759) demonstrates the importance of diverse, focused training data and evaluates story coherence separately from prediction loss. [Learning Longer-term Dependencies in RNNs with Auxiliary Losses](https://research.google/pubs/learning-longer-term-dependencies-in-rnns-with-auxiliary-losses/) motivates auxiliary future prediction for recurrent temporal learning. [Better & Faster Large Language Models via Multi-token Prediction (Gloeckle et al., 2024)](https://proceedings.mlr.press/v235/gloeckle24a.html) reports improvements from multiple future token prediction in other architectures. These studies motivate the experiment, but do not establish that SESF benefits from this specific objective.

The new semantic.csv records eight fixed paired probes (16 questions) at the starting checkpoint and after each epoch. Each pair reverses the relevant context and asks the model to rank the same two candidate words; both must be correct for a paired win. The mean length-normalized log probability margin measures preference strength. The probes are frozen, handcrafted, small and not independent final tests; they are not training labels. A constant candidate preference cannot win both sides of a pair. Monitor ordinary BPB and generation alongside these probes, and use fresh independent probes before claiming generalization.

For a controlled comparison, explicitly select the same prior run ID for both arms, the same data and epochs, and a 128-byte window. Run standard (weight zero) and semantic (weight 0.3). Compare heldout BPB, paired accuracy, margins, generated stories and elapsed time. Compare standard 64 versus 128 separately to isolate longer credit. Keep a durable copy of the starting checkpoint. Default semantic settings are experimental; do not claim improvement until the results are measured.
