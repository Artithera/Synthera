# Synthera

**Synthera is an experimental, trainable, general purpose recurrent foundation model substrate, written entirely in Rust.** The Sparse Electrochemical State Fabric (SESF) learns continuous electrical, chemical and proteinlike state dynamics using causal next-byte prediction, hard sparse group activation, and truncated backpropagation. Inactive groups skip their expensive computations. Models save as a single portable `.synthera` file.

Synthera is currently an **experimental CPU research system**, not a frontier LLM. Neither general assistant quality nor superiority over Transformers has been established.

## Synthera Studio: native desktop GUI

Build using stable Rust and launch the desktop interface:

```bash
cargo build --release
./target/release/synthera-gui
```

Windows Git Bash also supports `./target/release/synthera-gui.exe`. Alternatively, `cargo run --release` opens the GUI directly. The CLI remains available with `--bin synthera`. The GUI is a native dark-themed **Rust-only** desktop application built with egui/eframe. It runs work on background Rust threads, not Python or spawned command-line programs.

<details>
<summary>GUI workflows</summary>

- **Datasets:** choose WikiText-103 Raw, TinyStories V2 GPT-4, both, or compact WikiText-2; optionally cap training bytes per source.
- **Models:** initialize and inspect self-contained SESF checkpoints; set groups, active groups, width, chunk length and seed.
- **Training:** train or continue a checkpoint using input/output paths; shows byte-level progress and supports cooperative cancellation.
- **Evaluation:** calculate held-out bits per byte, next-byte accuracy and throughput using bounded lazy loading.
- **Benchmarks:** compare sparse vs all-groups execution, report metrics and save CSV.
- **Generation:** enter a prompt, sample from a loaded model and inspect generated text.
</details>

The GUI has editable file/folder paths. Files and datasets are stored **locally** and never uploaded to a service.

## Corpus downloads without Python

Open the **Datasets** tab and press *Download selected corpus*, or use the Rust CLI:

```bash
cargo run --release --bin synthera -- corpus --dataset all --data data
```

Default corpus sizes are large (~541 MB WikiText-103 training and ~2.23 GB TinyStories training). For an initial quick experiment on CPU, download only 16 MiB **per training source**:

```bash
cargo run --release --bin synthera -- corpus --dataset all --data data --max-train-mib 16
```

This preserves the full provider validation/test data. Downloads are streamed, resumable, SHA256 checked for published WikiText archives, and saved under `data/train`, `data/validation`, and `data/test` with a JSON manifest. Downloads are ignored by Git. See [data/README.md](data/README.md) for licenses and source provenance.

## CLI for automated experiments

The existing CLI remains available and requires no GUI session:

```bash
cargo run --release --bin synthera -- init --out seed.synthera
cargo run --release --bin synthera -- train --model seed.synthera --data data/train --out trained.synthera --epochs 1
cargo run --release --bin synthera -- eval --model trained.synthera --data data/validation
cargo run --release --bin synthera -- generate --model trained.synthera --prompt "Once upon a time" --bytes 128 --temperature 0.8
cargo run --release --bin synthera -- inspect --model trained.synthera
cargo run --release --bin synthera -- benchmark --train data/train --eval data/validation --epochs 1 --out benchmark.csv
```

To compile just the small core/CLI without desktop dependencies:

```bash
cargo build --release --no-default-features --bin synthera
cargo test --no-default-features
```

The Rust downloader remains available in this headless configuration.

## Architecture and experimental constraints

The default `groups=8, active=2, width=32, chunk=32` selects two groups per 32-byte interval. Learned recurrent state spans fast electrical activity, slower chemical adaptation, proteinlike retention and a shared low-bandwidth relay. Surprise derived from *already observed* targets modulates update gates. Hard top-k routing is only partially differentiable. Training uses FP32, simple clipped SGD and manually differentiated truncated backpropagation through time.

Inference via `LazyModel` keeps only a bounded number of group parameter blocks in RAM, reading others from independently seekable checkpoint blocks on demand. The model's recurrent state remains bounded; training still loads all model weights. No production-grade GPU kernel, quantization, tokenizer beyond bytes, or proven advantage at matched model quality exists yet.

The `.synthera` v3 format is **not** compatible with earlier Pulse/SQLite checkpoints. It stores trainable parameters, router, configuration and total trained byte count. Train and held-out data must be nonoverlapping; never train on the whole `data/` directory. Training continuation restarts at document boundaries, not exact interrupted input offsets. Saving never overwrites an existing checkpoint.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for mathematical details, [AGENTS.md](AGENTS.md) for contributor rules, and [data/README.md](data/README.md) for reproducible corpora.
