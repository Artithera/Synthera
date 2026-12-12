# Resource limited capacity study

The project objective is intelligence per unit of computation. The owner rejects arbitrary small parameter ceilings and prolonged local training or heavy GitHub Actions usage. Model file size is secondary. The existing dimension bounds are implementation safety limits, not a research target.

Previous trace and mesh studies trained small models for one pass over 256 KiB. Their negative results constrain early learning efficiency, not the mature ability of the architectures. Tiny Goby LLM's documented 20M scale configuration motivates testing a wider stored capacity range without requiring long training.

## Main bottleneck

Reference momentum advances all group weights at every optimizer boundary, even if a group has no gradient. This makes training cost and optimizer memory scale with stored parameters despite sparse forward execution.

The experimental event based optimizer keeps ordinary momentum for shared weights, but allocates group velocity on first use and advances it only on optimizer windows that touch that group. Idle groups keep their weights and velocity. This is deliberately different from dense momentum, not an exact lazy implementation. Training still holds all model weights and may eventually allocate velocity for every group. Router scanning, gradient storage, checkpoint I/O and state allocation also scale with capacity. Inference uses the existing lazy group loader; the comparison retains an all-group cache limit for comparability.

## Short study

```bash
cargo build --release --locked --bins
./target/release/synthera-language.exe compare data/train/tinystories-v2.txt data/validation/tinystories-v2.txt experiments/capacity-study 256 2000 capacity
```

Five arms across seeds 73, 101 and 199, one active group and electric readout throughout.

| Groups | Width | Stored parameters | Active group parameters | Optimizer |
|---:|---:|---:|---:|---|
| 8 | 32 | 135688 | 16672 | Dense momentum |
| 8 | 32 | 135688 | 16672 | Sparse momentum |
| 256 | 32 | 4334080 | 16672 | Sparse momentum |
| 8 | 128 | 535816 | 66688 | Sparse momentum |
| 256 | 128 | 17138176 | 66688 | Sparse momentum |

Exact counts are emitted by the engine, including router and shared bias. Active group parameters count the entire selected group, not actual FLOPs or every parameter accessed; shared router costs are separate. Training stops on the first complete 1 KiB progress boundary at or beyond the CPU time target (wall fallback if CPU timing is unavailable), or corpus end. No model snapshot copies during training. The target is soft: actual time can overshoot by a progress interval, and initialization, evaluation, disk I/O and statistical baselines cost additional time. Existing worker and parent safety checks remain cooperative, not OS enforced. No long training is started automatically.

Inspect capacity.csv for dimensions, active group size, measured time, stop reason and peak process memory through training; results.csv for prediction, generation and contextual scores and process peak through evaluation. Compare within width to isolate stored capacity, and within the small model to isolate optimizer choice. Check actual exposure and time before making a matched compute claim. Do not interpret an early failure to improve as proof that an architecture cannot learn. The study is a pilot, not a claim of quality or efficiency gains. No default model or checkpoint format changes.

The optional GPU backend is described in [GPU_TRAINING.md](GPU_TRAINING.md). The language runner now also accepts sparse momentum and the sparse4m / sparse17m presets for longer explicitly authorized experiments.
