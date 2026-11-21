# Synthera development contract

Synthera is a general purpose **trainable Rust foundation model research architecture** with an optional native Rust desktop GUI (Synthera Studio) and a Rust CLI. The GUI is presentation and orchestration only: never put domain-specific AI rules, symbolic modules, or hardcoded planning/assistant routines inside the core backbone.

Engineering invariants:
- Maintain a single SESF sequence backbone with causal next-byte training, multiple learned adaptation timescales, and actual skipped computation for inactive groups.
- Keep training, evaluation, benchmark and generation accessible both headlessly and through the desktop UI.
- Prefer asynchronous background tasks in the GUI; never block rendering with data loading or training. Expose progress, errors, and safe cancellation for long model operations.
- All implementation and dataset downloader logic is Rust. Do not introduce Python scripts or Python dependencies.
- Download large datasets to ignored local `data/train`, `data/validation`, and `data/test` partitions. Keep SHA256, sources, version pins and licenses documented.
- Training must never read validation/test data by accident. Ensure CLI and GUI default to `data/train` and `data/validation`.
- Store trained models in a single portable `.synthera` file, never overwrite existing checkpoints, validate all dimensions/checksums.
- Report factual held-out accuracy, BPB, speed, parameter count and measured memory. Do not claim transformer-level quality without controlled tests.

Before proposing a PR, commit all planned changes. Test both Linux and Windows Rust builds and dataset archive extraction in CI. Run complete regression tests, cross-platform GUI/CLI checks, and release build. Avoid needless retriggering of CI before implementation is complete. Do not commit generated datasets, trained models, caches or local machine files.
