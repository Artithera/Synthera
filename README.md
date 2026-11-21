# Synthera

**Synthera is an experimental, general purpose foundation model substrate written in Rust.** It trains a causal next-byte distribution from arbitrary data using the **Sparse Electrochemical State Fabric (SESF)**, with learned recurrent electrical activity, slower chemical and proteinlike adaptation traces, neuromodulated update gates, and genuinely skipped computation for inactive groups.

It is a **research implementation**, not an LLM-quality model, and efficiency or intelligence advantages over state-of-the-art architectures remain unproven. There are no pretrained weights, task specific symbolic modules, mandatory Python dependencies in the Rust core, or Transformer layers.

## Download real training datasets

The optional standard-library Python tool downloads raw training text into `data/train/`, and preserves held-out splits in `data/validation/` and `data/test/`. Large corpora are excluded from Git.

```bash
python tools/download_corpus.py --datasets all
```

This acquires WikiText-103 Raw (~549 MB of extracted text) and TinyStories V2 GPT-4 (~2.23 GB training text). For a much quicker first CPU test, use `python tools/download_corpus.py --datasets wikitext2 --max-train-mib 8`. Read [data/README.md](data/README.md) for sources, licenses, download verification and usage. Never train on the entire `data/` folder: use `data/train/` only.

## Quick start

Install stable Rust, then:

```bash
cargo test --all-targets
cargo build --release
cargo run --release -- init --out seed.synthera
cargo run --release -- train --model seed.synthera --data examples/train.txt --out trained.synthera --epochs 10
cargo run --release -- eval --model trained.synthera --data examples/validation.txt
cargo run --release -- generate --model trained.synthera --prompt "The" --bytes 128 --temperature 0.8
cargo run --release -- inspect --model trained.synthera
```

Replace the example files with a large, nonoverlapping training and held-out corpus. The example exists only to demonstrate that the pipeline runs. An initial small model cannot produce fluent text; realistic quality requires substantially more training data, compute, experiments and improved optimization.

Train on a directory to recursively stream all files in lexicographic order. File boundaries reset recurrent state. Input is raw bytes, so no external tokenizer is required. The output `.synthera` file stores **all trainable parameters, router, config, training byte count and format integrity checksum**. It supports independent loading for inference, evaluation and continued training. It does not save an in-progress document's hidden state, so training resumes at document boundaries rather than at a byte-exact interrupted position. Output files never overwrite existing checkpoints.

## Training controls

```bash
cargo run --release -- init --out initial.synthera --groups 8 --active 2 --width 32 --chunk 32 --seed 73
cargo run --release -- train --model initial.synthera --data ./corpus/train --out epoch1.synthera --epochs 3 --lr 0.04
cargo run --release -- train --model epoch1.synthera --data ./corpus/train --out epoch2.synthera --epochs 3 --lr 0.02
```

* `--groups`: number of stored recurrent groups. Default **8**.
* `--active`: groups actually executed per chunk. Default **2**.
* `--width`: state channels per group. Default **32**.
* `--chunk`: routing interval and truncated backpropagation horizon, in bytes. Default **32**.
* `--seed`: deterministic initial weights. Default **73**.
* `--lr`: clipped minibatch SGD learning rate, default **0.04**.

Training uses **FP32**, teacher-forced causal next-byte cross entropy and exact truncated backpropagation through the three recurrent traces and the shared relay. Hard top-k assignment is nondifferentiable, but the selected groups' router gain is learned. Neuromodulation is based on causally observed prediction surprise, not future tokens. No autograd framework is required.

## Benchmark

```bash
cargo run --release -- benchmark --train ./corpus/train --eval ./corpus/heldout --groups 8 --active 2 --width 32 --chunk 32 --epochs 2 --out benchmark.csv
```

This automatically trains two models from the same seed and trainable parameter count:

1. `sesf_sparse`: 2 of 8 group blocks active per chunk, with cold groups skipped.
2. `sesf_all_groups`: all 8 groups active, dense-execution control for the same computation graph family.

It measures training/evaluation wall time, bytes per second, held-out bits per byte (BPB), next-byte accuracy, number of parameters, active fraction, and Linux process peak RSS when available. Both variants train on the same files and epochs, not matched FLOPs. These are **internal ablations**, not evidence of superiority over Transformers, Mamba, RWKV, or other external baselines. Measure energy and matched-quality performance separately before making broader claims.

## Portable model and memory budget

```bash
cargo run --release -- eval --model trained.synthera --data ./corpus/heldout --cache-groups 2
```

The v3 binary `.synthera` file includes independently seekable per-group FP32 weights and a checksum. **Lazy inference** holds the small router, 256-byte output bias, fixed-size recurrent state and only the requested number of active group blocks in RAM. Inactive blocks are read on demand with an LRU cache. Thus stored model size may exceed resident parameter memory. Training still loads all trainable groups plus gradients into RAM. Disk I/O on group switches can reduce throughput. No memory mapping, quantization, GPU kernel, large-scale batching, or long-term associative memory bank is implemented yet.

A model is a reusable conditional next-byte predictor, not a hardcoded question answering application. The architecture intentionally avoids growing attention KV caches; recurrent state is bounded for a fixed model. Model file format v3 is incompatible with the retired v2 Pulse/SQLite checkpoints by design. Git history preserves the previous implementation.

## Rust API

```rust
use std::path::Path;
use synthera::model::{LazyModel, START};

fn main() -> synthera::Result<()> {
    let mut model = LazyModel::load(Path::new("trained.synthera"), 2)?;
    let mut state = model.session();
    let probabilities = model.predict(&mut state, START)?;
    println!("P('A') = {}", probabilities[b'A' as usize]);
    Ok(())
}
```

See [Architecture](docs/ARCHITECTURE.md) for equations, routing semantics, backward graph, storage format, measurement protocol and current limitations. See [AGENTS.md](AGENTS.md) for contribution rules.
