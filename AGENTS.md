# Synthera engineering contract

**Dependency policy.** Keep the portable CPU engine and Windows-native Studio dependency free. A Rust dependency may be introduced for optional GPU acceleration when justified by performance and compatibility; the project owner explicitly approved that exception. The current Direct3D 11 backend uses Windows operating system APIs instead.

- Synthera is a general purpose trainable recurrent research substrate, not a symbolic assistant or narrow cognitive application.
- The model core remains portable Rust without dependencies on GUI code.
- The native desktop GUI uses handwritten Win32 + GDI and no UI framework. Limit unsafe code to the audited Windows/HTTP and GPU FFI modules.
- HTTPS corpus retrieval uses the operating system's WinHTTP, not Python, wget, cargo HTTP crates or external executables. Check data provenance and stored SHA256 on repeat downloads.
- Train/validation/test directories must remain separate. Never train on the entire data directory.
- Use worker threads for train, eval, benchmark, sampling and downloads. Keep rendering responsive and cancellation cooperative.
- The complete model is stored in one portable versioned .synthera file. Never overwrite checkpoints.
- Verify benchmarks with held-out datasets, measure BPB/accuracy/throughput rather than claiming superior architecture based on intuition.
- Test SHA256 vectors, manifest read/write, and end-to-end train/save/load/eval/resume.
- Finish grouped code changes and commits **before** opening a PR or rerunning CI; keep Windows and Linux Rust validation and no generated model/corpus binaries in Git.
- Research runs use strict compute and spending limits, fixed seeds, heldout evaluation and short artifact retention. This is a private repository with limited included Actions minutes.
- Complete and commit grouped changes before opening PRs, triggering or rerunning checks, or initiating research training.
- Never claim a research hypothesis (sparse recurrence, byte diversity, biological analogy) is a validated advantage without matched benchmarks.

- Prioritize end to end language generation and measurable intelligence. Use `docs/LANGUAGE_MILESTONE.md` as the advancement criteria. Integrate validated mechanisms into the production engine when supported by controlled comparisons; do not substitute isolated probes for language capability.

- Optimize intelligence per unit of computation, not model file size or total parameter count. Do not impose an arbitrary one million parameter research limit. Vary stored capacity independently of active computation; report actual training time, active parameters, peak RAM/VRAM and quality. Existing implementation safety bounds remain until justified changes. Prefer short local opt-in studies; do not start expensive training or repeated Actions runs without explicit approval. Early results establish initial learning efficiency, not ultimate capability.
