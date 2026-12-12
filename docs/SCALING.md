# Scaling research: capacity, learning and GPU residency

## Evidence and goals

The owner's matched optimizer study (seed 73, 32 KiB, sparse17m) reported fixed beta 0.90 and LR 0.32 at 4.126328 validation BPB, 1.879086 seconds including setup, and 2.060618 BPB improvement per second. Serial LR 0.04 reached 4.549121 BPB in 3.908791 seconds. Byte-adjusted beta 0.6561 was worse at every tested rate. All models still lagged the 3.571400 bigram reference. The goal is faster learning and higher capacity per active computation, not raw stored size.

## Billion parameter shape

| Preset | Groups | Width | Active groups | FP32 parameters |
|---|---:|---:|---:|---:|
| sparse17m | 256 | 128 | 1 | 17,138,176 |
| banked67m | 1,024 | 128 | 1 | 68,551,936 |
| banked250m | 3,734 | 128 | 1 | 249,972,886 |
| banked1b | 15,000 | 128 | 1 | 1,004,175,256 |

The banked pathway uses a fixed two-byte contextual hash to choose one balanced bank of at most 64 populations, then learned router scores plus recurrent energy within that bank. This is a fixed first level, not a learned hierarchical router. It changes the routing hypothesis and may fragment training. Each group has 66,688 stored weights; the active group count is one. Training allocates adjoints for touched groups, updates only observed router entries using sparse event momentum, and allocates group momentum lazily. Full FP32 weights still reside in RAM: approximately 3.74 GiB for the billion parameter shape, plus up to another 3.73 GiB for group momentum as populations are visited, trace/gradient buffers, routing and recurrent state. No actual peak measurement yet. No reduced precision or training-time disk paging implemented. Existing lazy inference supports bounded group caches. Larger training requires banked standard/electric without retrieval/auxiliary, SGD or sparse momentum; new checkpoint flag is backward-readable by the new engine, not old readers. Large presets use the existing single-file format and bounded sequential resume (one full model at a time); sample generation defaults off to avoid a large checksum scan on every improvement.

### Explicit local scale check (no checkpoint)

```bash
./target/release/synthera-language.exe scale-check data/train/tinystories-v2.txt data/validation/tinystories-v2.txt experiments/scale67m banked67m cpu 1
./target/release/synthera-language.exe scale-check data/train/tinystories-v2.txt data/validation/tinystories-v2.txt experiments/scale1b banked1b cpu 1
```

The first command is a smaller engineering control. The second explicitly allocates ~4 GB of FP32 weights; close other high-memory apps and ensure available RAM. Each uses 1 KiB train and 1 KiB development validation, reports initialization, actual training time, peak process memory, BPB and data hashes. No checkpoint written, no cloud job. Cooperative 120-second budget, not a hard OS limit on allocation. This tests feasibility only. For a real checkpoint use the normal language runner with preset banked1b, optimizer sparse-momentum, memory off and small update windows; reserve several GiB of disk per checkpoint (best and latest can coexist). Resume retains the previous checkpoints and loads best and latest sequentially, rechecking the previous validation score and corpus hashes. Momentum still resets at epoch boundaries. No 1B hardware run has been performed here.

## Learning rate schedule

Optional flags: --warmup-bytes N, --decay-bytes N, --lr-floor 0.1, --adaptive-lr on. Linear warmup from 0.1 of the nominal rate to the nominal rate, then cosine decay over the configured decay bytes to the floor. Absolute observed byte position includes previous checkpoint exposure. The adaptive controller uses training loss only (fast and slow exponential averages, four consecutive increases over a 0.25 BPB margin) and three consecutive severe gradient norms above 2.0, with an eight-update cooldown. Each reduction halves its multiplier to the floor. Nonfinite gradients abort before optimizer mutation. Scheduled and adaptive factors multiply; the floor applies separately to each. The reduced multiplier survives language-runner epoch boundaries and resume via the report; EMA/cooldown reset with each runner epoch. schedule.csv records last actual LR and reductions. learning-efficiency.csv retains nominal configured rate for study compatibility. Default schedule is disabled.

## Matched multi-seed optimizer grid

```bash
./target/release/synthera-language.exe optimizer-grid data/train/tinystories-v2.txt data/validation/tinystories-v2.txt experiments/optimizer-grid 32
```

36 short arms (12 configurations across seeds 73, 101, 199). Fractional grid: serial control, LR 0.32/0.40/0.48/0.64/0.80/1.00 at beta 0.90, beta 0.85/0.95/0.98 at LR 0.32, LR 0.64 beta 0.95, and LR 1.00 with adaptive reduction. Not the full Cartesian product. Every run uses the same unique bytes, architecture and development split. The parent rotates order and stops starting new children at 300 seconds; each child has a cooperative 25-second budget. Completed rows are flushed. Aggregate selection requires all three seeds, matching exposure/initial BPB and each within 0.05 BPB of the serial control, then maximizes mean improvement per training second. This is a development pilot, not statistical proof. The command retains ordinary experiment outputs (roughly 68 MB checkpoint per completed arm); remove only generated experiment directories you no longer need. No training is started by CI.

## Resident GPU output heads

`--gpu-resident-heads on` with `--optimizer sparse-momentum --backend gpu|auto` enables a bounded 64 MiB LRU cache of head weights and momentum (up to 256 groups, fewer at larger width). Misses upload the CPU mirror and velocity; hits upload neither. GPU adjoint kernels consume cached weights and a separate shader replays the clipped optimizer step using already-resident head gradients. The CPU still performs the same authoritative update and forward recurrence; the GPU copy is invalidated after CPU updates, epoch boundaries and every 32 GPU steps to bound numerical drift. Cache requires all touched groups to fit a batch; auto can fall back to CPU, explicit GPU mode errors. Head gradients still return to CPU. The design removes redundant head uploads on hits, not all transfers, and may cost extra dispatches. Nonresident mode remains default. Resident auto calibration uses contiguous CPU/GPU warmup and three timed updates each rather than alternating, which would invalidate every cache entry.

```bash
cargo test --release --locked --lib gpu_and_cpu_updates_agree -- --ignored --nocapture
cargo test --release --locked --lib mixed_gpu_buckets_match_reference_adjoints -- --ignored --nocapture
cargo test --release --locked --lib resident_gpu_heads_match_uncached_updates -- --ignored --nocapture
```

A matched comparison on physical hardware:

```bash
for cache in off on; do
  ./target/release/synthera-language.exe --train data/train/tinystories-v2.txt --valid data/validation/tinystories-v2.txt --out "experiments/resident-pilot-$cache" --preset sparse17m --train-kib 32 --valid-kib 4 --epochs 1 --credit-window 128 --sequences 4 --sequence-context carry --update-bytes 512 --pathways electric --optimizer sparse-momentum --lr 0.32 --memory off --backend gpu --gpu-resident-heads "$cache" --budget-seconds 35
done
```

Compare displayed GPU upload/readback bytes, cache hits/misses, wall time, validation BPB and parity. No measured speedup yet. Full device-resident recurrence, embeddings, router and optimizer, training-time paging and reduced precision remain separate work.

### Intermediate 250M language model

The banked250m preset uses 3,734 groups of width 128 with one active group. It stores 249,972,886 FP32 parameters (~0.93 GiB). The same preset is available in scale-check. The 17M optimizer results are a starting hypothesis, not validated hyperparameters for this routing shape. Begin with a short local language run and inspect validation BPB, memory and throughput before scaling exposure. No default changes.

## Selective GPU head offload

Large banked models (>256 groups) use CPU adjoints for groups with fewer than four records in the window and GPU adjoints for higher reuse groups, prioritizing the most frequently reused within the 32 MiB staging and resident cache limits. CPU-only groups do not transfer a full gradient matrix. The optimizer still normalizes the complete window together and clips a single global norm. Resident mirrors for CPU-updated groups are invalidated selectively. GPU and CPU calibration still chooses based on elapsed update time; all-CPU windows are legal even with GPU requested. CPU remains authoritative and the recurrent forward/backward operations remain on CPU. No hardware speedup is claimed until measured on the owner's GTX 1070. Small-model batches retain the existing selection policy unless staging bounds require a subset.

A short opt-in hardware comparison uses fresh 250M chunk models, identical seed and corpus prefix, and CPU vs selective GPU vs resident selective GPU. It removes each successful child checkpoint after measuring it (reports remain), so it does not keep three large weights files. All children have 180-second cooperative budgets. Run after other training has finished:

```bash
./target/release/synthera-language.exe gpu-study data/diverse-v2/train/mixed.txt data/diverse-v2/validation/mixed.txt experiments/gpu-study 32
```

## Compact resident gradient transfers

`--gpu-resident-heads packed` is an opt-in approximation of the existing resident FP32 path. The device accumulates FP32 gradients, packs pairs of scaled binary16 head gradients into a separate buffer, and writes back the same rounded FP32 values for the device optimizer replay. State adjoints remain FP32. The host expands the packed data before its global norm and authoritative optimizer step; nonfinite gradients reject the update, and automatic mode can fall back to CPU. Staging selection includes the extra compact region. Head-gradient readback bytes are halved, but total transfer savings and speed require measurement. Binary16 rounding can affect convergence; this is not exact FP32 parity. The host still needs current FP32 output heads for per-byte recurrence, so completely eliminating gradient readback requires a new device-side forward path, not just a different optimizer. The four-arm GPU study now includes this packed candidate with existing FP32 resident control. No full-device training or measured speedup claimed.


## 500 million parameter pilots

The original banked byte engine now accepts the `banked500m` preset, with 7,469 groups of width 128 and one active group. This is approximately 500 million stored FP32 parameters (about 1.86 GiB of weights, excluding runtime buffers). It uses the existing banked trainer and checkpoint format. Test allocation, short training and validation before saving a large model:

```bash
T=data/diverse-v2/train/mixed.txt
V=data/diverse-v2/validation/mixed.txt
./target/release/synthera-language.exe scale-check "$T" "$V" experiments/byte500m-check banked500m auto 1
```

The general continuous substrate has a separate scale check, with width 128, 14,850 stored populations (499,994,752 FP32 coefficients) and initially only two eligible. It uses the hierarchical architecture and fixed eligibility for the smoke check. CPU training only, no large checkpoint written. This tests allocation and sparse update overhead, not successful use of every stored population or model intelligence. Wider dense computation was inefficient in the prior width study; do not assume this shape is the preferred production architecture.

```bash
S=./target/release/synthera-substrate.exe
"$S" scale-check "$T" "$V" experiments/fabric50m-check 50m 1
"$S" scale-check "$T" "$V" experiments/fabric500m-check 500m 1
```

Run each command explicitly on a machine with enough available RAM, and use new directories. The checks are bounded to 1–8 KiB and cooperative 120 second limits; allocation itself is not interruptible. No full-size model has been trained by this revision. Large stream checkpoints can be created explicitly with `--width 128 --populations 14850 --eligible 2 --routing hierarchical`; do not confuse initialized or dormant coefficients with learned capacity. Use small pilot results to decide whether to recruit more populations or change the representation. The original byte engine and continuous engine are distinct checkpoint families.
