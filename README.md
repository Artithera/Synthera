# Synthera

**Synthera is an experimental, general purpose, trainable foundation model architecture written in Rust.** It learns to predict the next byte in arbitrary input streams, without pretrained models, a Transformer backbone, symbolic rules, or task specific cognitive modules. The trained model is stored in a single portable `.synthera` file, which another process can load for inference, evaluation, or further training.

**Research status:** Functional CPU research prototype, **not** a frontier LLM, not yet capable of general assistant quality, and not proven to be more efficient than Transformers at comparable accuracy. Its biological analogies are computational hypotheses, not simulations of molecular biology.

## Quick start

Build from source with a recent stable Rust toolchain and SQLite development library. Windows 11 uses the built in `winsqlite3` library.

```bash
cargo build --release --locked --bin synthera
cargo test --locked --all-targets
```

Create training and validation text files. Then:

```bash
cargo run --release -- init --out seed.synthera --width 48 --groups 3 --slots 0
cargo run --release -- train --model seed.synthera --data ./corpus/train --out trained.synthera --epochs 3
cargo run --release -- eval --model trained.synthera --data ./corpus/validation
cargo run --release -- generate --model trained.synthera --prompt "Once upon a time" --bytes 256 --temperature 0.7
cargo run --release -- inspect --model trained.synthera
```

For the built binary, replace `cargo run --release --` with `synthera` (or `./target/release/synthera`). **The `init` and `train` commands never overwrite an existing checkpoint.** Resume from `trained.synthera` and output `trained-v2.synthera` to continue learning. A model file is self contained: no external SQLite database, tokenizer, prompt template, Python runtime, or companion state file is needed.

Training recursively streams files with extensions `txt`, `md`, `jsonl`, `json`, `rs`, `csv`, `tsv`, `py`, `html`, `xml`, `c`, `h`, `cpp`, `js`, `toml`, and `log`. When given a file directly, it trains on its bytes. JSONL is treated as *raw text*, not as a parsed chat dataset. Documents reset recurrent state by default, preventing context leakage between files; `--carry` continues the saved training stream for the very first document. Use separate held out files to avoid evaluating on the training corpus.

### Benchmarks

```bash
cargo run --release -- compare --train ./corpus/train --eval ./corpus/validation --width 48 --groups 3 --epochs 2
cargo run --release -- probe --model trained.synthera --data ./choices.tsv
```

`compare` uses identically seeded Pulse and dense recurrent controls, and prints byte level cross entropy and measured CPU times. It is an **architecture ablation**, not a parameter matched Transformer comparison. `probe` expects tab separated `prompt<TAB>correct<TAB>foil` lines with equal byte length completions. The reported metric is forced choice likelihood, not general reasoning ability.

## Architecture

The default **Pulse** substrate learns reusable distributed state updates across text with:

- **Electrochemical analog:** sparse, competitive populations of recurrent continuous activity; the learned input embedding and neighboring / self recurrent couplings determine excitation.
- **Protein mediated adaptation analog:** learned decay constants of per-cell slow traces that accumulate activity and feed back into the recurrent dynamics. These traces are continuous numerical state, not hardcoded concepts or protein chemistry.
- **Neuromodulation analog:** smoothed surprise from next byte prediction modulates recurrent update rates and recruits additional compute. A differentiable gate learns how fast an active cell updates.
- **Self organization and plasticity:** population selection changes as embeddings train; selected recurrent parameters, slow time constants and gates learn with truncated backpropagation through time.
- **Optional associative memory:** `--slots 16384` enables a disk backed n-gram evidence bank. This is a separately measurable statistical baseline/augmentation, not a symbolic cognitive module or an external dependency.

State advances once per byte; computation is **linear in sequence length for fixed model width and memory budget**, but training is sequential on the CPU and does *not* currently have optimized GPU kernels, parallel scans, mixed precision, or sparse parameter paging. A larger checkpoint file does not automatically imply smaller peak VRAM/RAM usage. The optional associative bank is cached within bounded memory, but **neural weights remain resident in RAM**.

See [architecture and experiments](docs/ARCHITECTURE.md) for the mathematical mechanism, limitations, format, evaluation methodology, and a realistic research roadmap.

## Rust library

```rust
use std::path::Path;
use synthera::model::Model;

fn main() -> synthera::Result<()> {
    let mut model = Model::load(Path::new("trained.synthera"))?;
    let mut session = model.session();
    let output = model.generate(&mut session, b"Hello", 120, 0.7, 42)?;
    println!("{}", String::from_utf8_lossy(&output));
    Ok(())
}
```

For more granular inference, use `Model::feed` and `Model::probabilities`. `Model::resume` opens a training capable copy and `Model::save` publishes a new artifact. Inference sessions are separate from model weights; the saved training stream is part of the checkpoint for precise continuation.

## Legacy experiments

The previous command grammar, program induction experiments, world graph and Synthera Studio remain in the repository **only for reproducibility and migration**. They are not the foundation model and are not involved in its inference or learning pipeline. The checked in prototype `.exe` files were removed because they represented that obsolete application rather than the current architecture. Historic benchmarks are in [research/REPORT.md](research/REPORT.md).

## Status and contribution

This is an exploratory research project. Reaching contemporary LLM quality requires substantially larger datasets, more compute, stronger training infrastructure, and controlled comparison against RetNet/RWKV/Mamba and Transformer baselines. Avoid claims of emergent intelligence, biologically faithful chemistry, or superior efficiency without reproducible data. See [AGENTS.md](AGENTS.md) for repository work guidance.
