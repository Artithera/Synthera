# Synthera

**Synthera is a research-grade, trainable, general purpose recurrent model substrate with a fully handwritten Rust + Win32 desktop GUI.** The entire repository uses **zero third-party Cargo crates**, no Python, no .NET, no external executable downloader, and no JavaScript.

The **Sparse Electrochemical State Fabric** (SESF) learns causal next-byte prediction with sparse group dispatch, recurrent electrical/chemical/proteinlike state, a shared relay, and short-horizon backpropagation. It is a CPU research prototype, not a frontier LLM or a proven architecture advantage over Transformers.

## Run the native Windows GUI

Install the stable Rust toolchain, open Git Bash in Synthera, then:

```bash
cargo build --release --locked
./target/release/synthera-gui.exe
```

Or `cargo run --release`, which defaults to Studio. The UI uses the original native Win32/GDI strategy through handwritten FFI declarations, with custom dark rendering, native text fields and buttons. There is **no egui, eframe, winit, OpenGL, webview or third-party GUI layer**.

Studio pages: **Datasets**, **Models**, **Training**, **Evaluation**, **Benchmarks**, **Generation**. All work uses background Rust worker threads, with progress and cancellation for lengthy operations. The model engine is independent of the GUI.

## Download real corpora from Studio (Rust only)

Under **Datasets**, choose `wikitext103`, `tinystories`, `wikitext2` or `all`. Select a training cap of **16 MiB** for a quick first run, or **0** for full training data. Press **Download dataset**.

HTTPS downloads use Windows **WinHTTP** directly; downloaded text is stored in `data/train`, `data/validation`, and `data/test`. Sources are direct text downloads, so no ZIP/decompression library is necessary. The downloader maintains a local SHA-256 manifest using a handwritten standard-library SHA-256 implementation; partial downloads can resume. No Python or network crates are needed.

The headless CLI is also available:

```bash
cargo run --release --bin synthera -- corpus --dataset all --data data --max-train-mib 16
```

**Windows is required for the native GUI and built-in HTTPS corpus downloader.** The model core and CLI inference, training and evaluation still compile on Linux (the Linux GUI binary reports this constraint). See [data/README.md](data/README.md) for source mirrors and licenses.

## First usable language milestone

The [language milestone](docs/LANGUAGE_MILESTONE.md) provides a bounded TinyStories training harness, heldout validation, a frozen bigram baseline, best checkpoints and unseen prompt samples. Run it locally or manually through the Language Milestone workflow. This is the primary path toward useful generated language, not a claim that coherent generation has been achieved.

## Train and benchmark

```bash
cargo run --release --bin synthera -- init --out seed.synthera
cargo run --release --bin synthera -- train --model seed.synthera --data data/train --out trained.synthera --epochs 1
cargo run --release --bin synthera -- eval --model trained.synthera --data data/validation
cargo run --release --bin synthera -- generate --model trained.synthera --prompt "Once upon a time" --bytes 128
cargo run --release --bin synthera -- audit-split --train data/train --eval data/validation --check-passages
cargo run --release --bin synthera -- benchmark --train data/train --eval data/validation --epochs 1 --out benchmark.csv
```

Use `audit-split` to run the same checks on a pair of inputs without
starting training, creating a checkpoint, or writing a benchmark CSV.
A clean result describes only the selected exact checks.
Before training, `benchmark` rejects exact nonempty file duplicates across the
training and held-out inputs, even under different names or in nested folders.
Add `--check-passages` to also reject exact shared passages before training.
It indexes non-overlapping 512-byte held-out blocks and scans all training
offsets. This detects any exact contiguous copy of at least 1,023 bytes
within a pair of files, plus some shorter aligned copies. It does not detect
near-duplicates, copies split across files, or all copies below 1,023 bytes.
The optional check streams training bytes and rejects inputs above 65,536
complete held-out blocks (32 MiB of indexed bytes), rather than silently
sampling beyond that limit. Use independently sourced held-out data and
keep both inputs unchanged during a run.

### Session-local plasticity comparison

Run both modes on the same checkpoint and validation files:

```bash
cargo run --release --bin synthera -- eval --model experiments/first/checkpoint.synthera --data experiments/first/validation.txt
cargo run --release --bin synthera -- eval --model experiments/first/checkpoint.synthera --data experiments/first/validation.txt --adaptive
```

The only switch is session-local plasticity. The evaluator scores each byte
before revealing it to the session, resets all session state at each file
boundary, and never updates persistent weights. Use identical file boundaries
in both runs. Compare bits per byte, accuracy, and evaluation throughput.
This tests transient plasticity, not the persistent weight updates from
`synthera adapt`.

To test whether neuron-weight updates help beyond a simpler control, run
`synthera adapt` twice from the same checkpoint with the same `--data` and
`--lr`, using a different `--out` for each. Add `--bias-only` to the control
run. It keeps the session-local plasticity and prediction path identical but
learns only the 256 output biases. Use `--readout-only` in a separate run to
update both the output projection and biases while leaving the recurrent
weights fixed. All modes report scores before observing
each target byte; don't evaluate the written checkpoints on that same stream
and call it held out.
See [the Shakespeare-to-Austen pilot](docs/CROSS_DOMAIN_ADAPTATION.md) for a
reproducible held-out comparison with a same-source continuation control.

The synthetic transition-shift benchmark changes what byte tends to follow the
previous one while keeping overall byte counts exactly balanced. It compares
the four Synthera update modes from the same warmed state, plus a simple
two-probability Markov control. All score each prediction before observing the
target, and none is told when the shift happens.

```bash
cargo run --locked --release --example transition_shift
```

The CSV covers both shift directions and shows bits per byte in the last 1,024
bytes before the shift and the first and last 1,024 bytes after it. A predictor
that assigns 50% to each of the two known bytes scores exactly 1 bit per byte.
This is a short-range synthetic check, not a language modeling result.

The delayed-cue probe tests whether the model retains a binary cue across
repeated filler bytes and then adapts when the answer mapping reverses. It also
runs an immediate-reply control with no intervening byte. Trials start fresh
for session state; the online modes retain their learned weights.
The CSV reports conditional loss and accuracy over the two possible reply
bytes only, before each answer is given to the model. Guessing uniformly
scores 1 bit per reply and 50% accuracy. This is a memory diagnostic, not a
measure of language modeling ability.

```bash
cargo run --locked --release --example delayed_cue
```

To check whether temporal credit affects delayed-cue learning, run the matched
gradient ablation below. Both arms run the same forward model, use the same
balanced trials, and take one normalized optimizer step per entire trial.
The control detaches incoming recurrent-state and relay gradients between
bytes without clearing the forward state. Evaluation is frozen and scores
both possible cues under the original rule, not after a rule reversal.

```bash
cargo test --locked --release --lib delayed_credit_report -- --ignored --nocapture
```

The report is opt-in, uses no files or downloaded data, and produces conditional
reply bits and accuracy at three fixed training counts. The data are synthetic
and there are only two possible input trials per lag.

The short-first curriculum report compares training at the target delay from
scratch with training on a one-byte gap first, then switching to the target
delay (five or seventeen byte steps). Both runs take the same number of
optimizer updates, not the same number of processed bytes. It also reports
target-delay recall before the switch and whether short-delay recall persists.

```bash
cargo test --locked --release --lib delayed_curriculum_report -- --ignored --nocapture
```

The frozen distractor report checks whether short-gap training transfers
when the filler changes. It compares repeated dots, other repeated punctuation,
mixed punctuation, and distractors that can contain the cue symbols themselves.
Each filler sequence is scored for both cues, with the original cue (the first
byte) defining the answer and no evaluation-time training.

```bash
cargo test --locked --release --lib delayed_distractor_report -- --ignored --nocapture
```

### Live training diagnostics

CLI training and benchmarking now print a start summary, periodic progress reports, a summary after **every epoch**, and a completion summary. Studio displays the same information in its Activity console while keeping its progress bar and cancellation behavior.

Reports include training corpus file count and byte totals; model parameters, active groups, learning rate and chunk size; per-file, per-epoch and overall completion; training bits per byte (BPB), byte perplexity and next-byte accuracy; overall throughput, elapsed time and estimated remaining time; optimizer update count, mean/maximum gradient norm and the proportion of updates clipped at norm 1.0. BPB, perplexity and accuracy in these reports are **training metrics**, not held-out evaluation metrics.

The default CLI log interval is five seconds, measured when each 1 KiB progress event arrives. Override it with `--log-seconds N`; use `--log-seconds 0` to report every 1 KiB. Epoch summaries always print, even on very small corpora. Studio reports progress about every five seconds and always logs each epoch.

```bash
cargo run --release --bin synthera -- train --model seed.synthera --data data/train --out trained.synthera --epochs 3 --lr 0.04 --log-seconds 5
```

Checkpoints save the complete weights, router, configuration and training-byte count in a single `.synthera` file. Lazy inference loads bounded groups into memory on demand; training still loads the full weights. Checkpoints are never overwritten. Byte-level CPU training on gigabytes of text can be very slow. The benchmarking mode compares sparse and all-group execution at equal parameter count and measures held-out bits per byte, accuracy and throughput; it is not an external Transformer baseline.

The [application documentation probe](docs/APPLICATION_DOC_TRANSFER.md) tests bounded online byte adaptation on four external projects.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for mechanisms and limitations, and [AGENTS.md](AGENTS.md) for zero-dependency repository rules.

## Bounded GitHub research

The dependency-free `synthera-research` Rust CLI and a dedicated [GitHub Actions research workflow](.github/workflows/research.yml) run resource bounded, deterministic experiments comparing sparse routing, all-group execution and a data diversity sampling heuristic. Each experiment saves best and latest portable `.synthera` checkpoints plus heldout metrics and validated resume metadata. See [docs/RESEARCH.md](docs/RESEARCH.md) for methodology, restrictions and future work. **This is research infrastructure, not a trained foundation model or demonstrated Transformer replacement.**

## Intrinsic plasticity and continual learning

Synthera now has two opt-in adaptive paths, without external crates or a new checkpoint format:

```bash
cargo run --release --bin synthera -- adapt --model trained.synthera --data data/train --out adapted.synthera --lr 0.01
cargo run --release --bin synthera -- generate --model adapted.synthera --prompt "Once upon a time" --adaptive
```

- **Fast plasticity:** each neuron tracks its recent activity, adjusts its excitability to counter sustained inactivity or saturation, and maintains a decaying, bounded local lateral synapse trace. Surprise modulates its learning rate. Only routed neurons update. The additional session memory is 12 bytes per neuron, with no additional checkpoint parameters. The traces reset with a new session.
- **Persistent online learning:** `Model::adapt_step` predicts an observed byte before updating the active neurons' input, output, recurrent, relay and gate weights with a bounded local error/eligibility rule. It needs no backward time window or external optimizer. A streaming `adapt` command saves the resulting weights in a new portable checkpoint. Router and decay weights remain fixed in this mode.
- **Adaptive inference:** `Session::enable_plasticity` works with both eager and lazy prediction; `generate --adaptive` exposes it without modifying stored weights. Sampled tokens are not supervised labels. The ordinary trainer, generation and held-out evaluator remain unchanged by default to preserve comparison with the existing baseline.

Online learning metrics are prequential training metrics, not evidence of generalization. The rule approximates immediate credit assignment; it is not exact recurrent backpropagation, structural rewiring, memory replay, or a demonstrated improvement. Evaluate a separate held-out corpus before and after adaptation and retain the original checkpoint to detect forgetting.
