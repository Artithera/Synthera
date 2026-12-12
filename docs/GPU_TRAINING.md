# Optional GPU training

The project owner authorized optional Rust GPU dependencies. The initial backend instead reuses the Windows Direct3D 11 compute approach already present in the projection example. It requires a physical feature level 11.0 GPU (the GTX 1070 supports this), and does not require a CUDA toolkit or crate.

## Scope

At each completed temporal credit window, the CPU packs the active groups' vocabulary heads, readout activations and prediction errors. A compute shader calculates head gradients and per-observation output-state adjoints together. The CPU uses the resulting gradients for the recurrent reverse pass and optimizer. The routing gain gradient is computed from the unscaled state adjoint by a mathematically equivalent reduction. Floating point operation ordering differs from CPU execution; bitwise identity is not promised.

The forward recurrence, byte predictions, sparse routing, recurrent backpropagation, optimizer, validation and generation remain on CPU. This is hybrid training, not a fully GPU resident network. The shader and staging allocations persist across windows within a training call. Each window transfers input and reads back output once, rather than dispatching a shader per byte. Buffers grow to fit with a 32 MiB logical batch limit (two buffers on the device side; actual VRAM use is driver dependent). Training still holds all group weights in host RAM. GPU execution may be slower for tiny models or very sparse groups because of transfers and synchronization. No measured speedup or VRAM claim is made.

Credit <= 512, width <= 512 and active <= 4 are first-backend safety constraints. Associative retrieval is not yet supported on the GPU path. Intrinsic electrical, trace, mesh and standard paths are supported by the shared output gradient interface. Device/compile/dispatch errors abort explicitly; there is no silent CPU fallback. Existing checkpoints stay portable. CPU is the default.

## Test on Windows

```bash
cargo test --locked --all-targets
cargo test --release --locked gpu_and_cpu_updates_agree -- --ignored --nocapture
```

The ignored hardware test compares several optimizer updates against CPU with a small absolute tolerance. It must be run on a machine with a real GPU; ordinary CI does not require one.

## Short CPU versus GPU trial

```bash
cargo build --release --locked --bins
for backend in cpu gpu; do
  ./target/release/synthera-language.exe --train data/train/tinystories-v2.txt --valid data/validation/tinystories-v2.txt --out "experiments/gpu-pilot-$backend" --preset sparse4m --train-kib 32 --valid-kib 4 --epochs 1 --credit-window 128 --pathways electric --optimizer sparse-momentum --memory off --backend "$backend" --budget-seconds 90 || break
done
```

Use new output directories. Compare wall time, CPU time, throughput, validation BPB and process RAM in metrics.csv. GPU utilization and VRAM can be observed in Windows Task Manager; peak VRAM reporting is not yet integrated. Wall time, not CPU time alone, determines whether GPU acceleration helps. The sparse17m preset can be tested later, with the same short data and time budget. No cloud training workflow was added.

## Tiled backend and independent sequence batching

The original 32 KiB sparse4m pilot reported CPU 48,326 bytes/s and GPU 32,590 bytes/s, with identical displayed validation BPB 4.437415. The new kernel tiles both adjoint matrices into 8 by 8 workgroups, reuses shared memory, uploads input ranges only and reads back output ranges only. Buffers are reused within a training call. This removes redundant bytes but does not eliminate synchronization or make weights and optimizer state GPU resident.

`--backend auto` alternates CPU and GPU for the first eight optimizer windows (one warmup each, then three timed updates each), selects GPU only if its mean wall time is at least 10 percent better, and falls back to CPU if GPU setup or an adjoint batch fails before weight mutation. Explicit GPU mode still fails on errors. Auto reports selection and update counts to stderr; comparisons include setup and forward work in total training time, but the selection samples only optimizer windows. Selection is noisy and workload dependent; the language runner recalibrates each epoch.

`--sequences 1` is unchanged continuous recurrence. `--sequences 2..8` uses independent contiguous blocks of credit-window length, with a new session at each block, CPU scoped workers for parallel forward traces and a single shared optimizer update over the merged traces. Reverse credit is detached across block boundaries. This changes update frequency and context, so compare CPU/GPU with the same sequence count and do not attribute quality differences to the GPU. Thread creation overhead can hurt small workloads. No retrieval or future-word auxiliary loss in this mode. The GPU total credit limit is 512 across all sequences.

### Short matched trial

```bash
cargo build --release --locked --bins
for seq in 1 4; do
  for backend in cpu gpu auto; do
    ./target/release/synthera-language.exe --train data/train/tinystories-v2.txt --valid data/validation/tinystories-v2.txt --out "experiments/gpu-tiled-$seq-$backend" --preset sparse17m --train-kib 32 --valid-kib 4 --epochs 1 --credit-window 128 --sequences "$seq" --pathways electric --optimizer sparse-momentum --memory off --backend "$backend" --budget-seconds 90 || exit 1
  done
done
```

Use a fresh output directory. Compare identical sequence counts; the larger batch changes learning, not only throughput. Full GPU resident forward, optimizer, recurrent BPTT, asynchronous execution across independent optimizer windows and peak VRAM reporting remain future work. No GPU speedup is claimed without hardware measurements.

Dispatch and output copy are queued before CPU bias reduction and active gradient pool preparation; mapping then waits only when the GPU results are needed. This is limited asynchronous overlap within a single window, not overlapping optimizer windows or fully asynchronous training. The backend prints the maximum of local process memory samples obtained at allocation growth and shutdown (DXGI Adapter3 if available); this is not true peak VRAM. Resident model weights and optimizer state, GPU forward prediction and recurrent backpropagation still require a different end to end device architecture.

### Shader synchronization compatibility

The physical Windows test exposed FXC X3663 because the tiled shader used per-group UAV metadata to determine barrier loop counts and early returns. The head and state kernels now have separate entry points. The head loop uses a dispatch-wide constant buffer bound; the state loop uses the fixed vocabulary size. Per-group record counts only mask loads, arithmetic and output writes. This preserves tiled math and compact transfers while ensuring padded threads reach every barrier. A normal Windows unit test compiles both shader entry points without creating a hardware device, so the standard Windows test suite can catch shader compilation regressions. The ignored GPU parity test remains necessary for actual execution.

## Learning frequency and persistent sequence contexts

The owner’s matched sparse17m pilot (32 KiB, one epoch, seed 73) reported 9,542 CPU / 9,074 GPU bytes/s at one stream and 15,227 CPU / 21,530 GPU bytes/s at four reset streams. Validation BPB was 4.549121 and 6.146692 respectively. Each matched CPU/GPU pair agreed at displayed precision. Four reset streams used 64 optimizer updates instead of 256. Throughput alone is not learning efficiency.

- `--sequence-context carry` partitions each file into contiguous nonoverlapping ranges, keeps one session and last input per stream across optimizer updates, and recycles traces. The streams process their ranges concurrently, merge in deterministic stream order, and detach reverse credit at every stream segment boundary, even when its first input is not START. Each byte is processed exactly once per epoch. Context resets at file/epoch boundaries, not every credit window. This is not the same order or initial context as serial training.
- `--update-bytes 128` with four streams limits the effective credit to 32 bytes per stream and restores 256 optimizer steps for 32 KiB. `--credit-window` is the upper bound per stream. The shorter truncation horizon is a separate experimental variable, not free parallelism.
- `--lr-scale none|sqrt|linear` scales the base rate against `--lr-reference-bytes` (128 by default). With four 128-byte streams, the rates are 0.04, 0.08 and 0.16 for a base of 0.04. Scaling is opt-in and is a hypothesis, not a guaranteed improvement. Final partial batches use the configured rate. Learning still normalizes by actual batch length.
- `learning-efficiency.csv` records initial/epoch validation BPB, cumulative optimizer steps, measured training wall time including backend setup, and validation BPB improvement per training second. Use the same seed, corpus, validation set and exposure; the metric is not proof of general intelligence. Keep a separate final test set if using development validation to select a batch size.

Existing defaults and old APIs preserve the previous continuous/reset modes. Full device-resident recurrence and optimizer are not implemented by this change. No extra Actions training or dependencies are required.

### Automatic batch configuration pilot

```bash
cargo build --release --locked --bins
./target/release/synthera-language.exe batch-study data/train/tinystories-v2.txt data/validation/tinystories-v2.txt experiments/batch-study 32 73
```

Seven short local runs, all sparse17m, 32 KiB by default, one epoch, same seed and development validation. Compare serial, reset four, carry four, carry four with frequent updates, sqrt and linear rate scaling, and carry two with frequent updates. Each uses the measured backend selector. Each child has a 35 second cooperative budget; the parent has a 300 second between-run limit. No automatic training workflow or promotion is triggered. Inspect `batch-study.csv` and `selection.txt`. Selection maximizes validation BPB improvement per measured training wall second among candidates within 0.05 BPB of the serial control at identical exposure and initial loss, with a positive gain. This is a practical tolerance, not a confidence interval. Failed arms remain visible and are excluded. The result is a suggested batch configuration for this development workload, not online dynamic batch sizing or evidence of mature capability. Validate with independent seeds and an untouched test corpus before adopting it.

## Optimizer study

The owner's seven-arm 32 KiB pilot (seed 73) recovered most of serial learning with four carried streams, 512 bytes per update, linear rate scaling (effective LR 0.16): validation 4.631205 BPB at 22,144 bytes/s versus serial 4.549121 at 8,854 bytes/s. This exceeded the pilot's 0.05 BPB quality tolerance. Four frequent updates reached 4.572513 at 10,792 bytes/s and two frequent updates reached 4.592905 at 10,763 bytes/s. All had zero correct contextual pairs. The evidence is a single short development run, not a mature scaling result.

`--momentum-beta 0.9` is the unchanged reference. `--momentum-scale fixed|bytes` optionally changes the per-update coefficient to beta^(configured update bytes / reference bytes). At 512 vs 128 bytes, 0.9 becomes 0.6561. This matches nominal decay over equal byte exposure, not identical trajectories; sparse momentum still advances only when the group is touched. The rate and decay are independent, and partial batches use the configured coefficients. Lowering beta can reduce effective update magnitude, so test rather than assume a benefit.

```bash
./target/release/synthera-language.exe optimizer-study data/train/tinystories-v2.txt data/validation/tinystories-v2.txt experiments/optimizer-study 32 73
```

Ten short arms: serial and four-stream frequent controls, plus rates 0.16, 0.20, 0.24, 0.32 crossed with fixed and byte-adjusted momentum at 512 bytes/update. Same corpus, seed, architecture, backend auto, held-out development prefix, and quality guard as batch-study. No default changed. See optimizer-study.csv and selection.txt. Confirm selection on fresh seeds and separate test data. The parent budget is cooperative between children; each child has a 35-second cooperative limit. No cloud training.

## Current hardware studies

See [Developmental populations](DEVELOPMENT.md) for resident forward training windows and fused gradient packing, and [Continuous substrate](SUBSTRATE.md) for batched inference. Earlier limitations below refer to those experiments at the time of measurement.

## Sparse GPU dispatch and compact routing adjoints

GPU batches now sort touched groups by observation count and dispatch up to four record-count buckets (1–8, 9–32, 33–128, 129–512). The smallest head reductions use a barrier-free shader; larger ones retain tiled reductions. State adjoints use the exact bucket maximum instead of the largest group count for the entire batch. This trades additional dispatches for less padded work; measure whether the trade helps. Routing gain products and eight-lane partial reductions now execute on the GPU. For width 128, the readback per observation drops from 256 floats to 144 (43.75% less for the state/gain portion, not for the whole batch). The CPU sums the partials and runs the recurrent reverse pass. Accumulation order differs slightly; hardware parity test remains required. GPU telemetry reports logical uploaded/readback bytes and dispatch count, not driver bus traffic. Resident model weights, full GPU recurrence and GPU optimizer remain unimplemented; the CPU needs current weights for the sequential forward pass, so naive optimizer offload would add another synchronization and transfer. No speedup claimed until tested.

## Learning rate controller, optimizer grid and resident heads

See [Scaling research](SCALING.md) for the opt-in 1B parameter path, bounded scale check, learning schedules, matched three-seed grid, GPU head cache and hardware verification commands.
