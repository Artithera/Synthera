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

## Train and benchmark

```bash
cargo run --release --bin synthera -- init --out seed.synthera
cargo run --release --bin synthera -- train --model seed.synthera --data data/train --out trained.synthera --epochs 1
cargo run --release --bin synthera -- eval --model trained.synthera --data data/validation
cargo run --release --bin synthera -- generate --model trained.synthera --prompt "Once upon a time" --bytes 128
cargo run --release --bin synthera -- benchmark --train data/train --eval data/validation --epochs 1 --out benchmark.csv
```

Checkpoints save the complete weights, router, configuration and training-byte count in a single `.synthera` file. Lazy inference loads bounded groups into memory on demand; training still loads the full weights. Checkpoints are never overwritten. Byte-level CPU training on gigabytes of text can be very slow. The benchmarking mode compares sparse and all-group execution at equal parameter count and measures held-out bits per byte, accuracy and throughput; it is not an external Transformer baseline.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for mechanisms and limitations, and [AGENTS.md](AGENTS.md) for zero-dependency repository rules.
