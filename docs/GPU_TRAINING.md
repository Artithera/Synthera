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
