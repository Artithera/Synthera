> **Historical legacy experiments.** These benchmarks measure symbolic program synthesis, database memory, and the original specialized Studio. They are NOT foundation model performance results. Current foundation model documentation: [Architecture](../docs/ARCHITECTURE.md).\n\n# Synthera 0.1 research results

On the i7-7700, adding backward search improved exact program induction from **482/768 to 641/768** at the same candidate budget. Adding a learned ranking policy to two-way search yielded **640/768**. The evidence favored two-way search as the default. The learned policy remains available for experiments and can continue updating from the user's demonstrations.

## Architecture and evidence behind it

- **Working memory and halting.** Each candidate carries intermediate outputs for all demonstrations. A matching state supplies an executable answer and ends the search. External addressable memory and variable computational depth have experimental precedents in algorithm-learning tasks. Here the state and stopping condition are explicit. [Neural Turing Machines](https://arxiv.org/abs/1410.5401) · [Adaptive Computation Time](https://arxiv.org/abs/1603.08983)
- **Program acquisition.** Each learned procedure is a short sequence of typed operations that can run on new lists or be translated into Rust. DreamCoder demonstrated learning reusable symbolic abstractions and search guidance. Synthera searches a fixed set of 12 human-defined primitives and stores successful compositions. [DreamCoder](https://arxiv.org/abs/2006.08381)
- **Forward and backward signals.** Forward search applies primitives to the inputs. Five operations also have checked inverses that can propagate constraints from the demonstration outputs. An exact join supplies a suffix to the forward program. Inverse attempts count against the same budget. Integer overflow invalidates a candidate.
- **Local plasticity.** Twenty residual features describe the difference between an intermediate state and the target. On a validated trajectory, a wrong operation prediction updates the corresponding local connections. The 240 signed 16-bit weights persist across lessons. The analogy to neuromodulation is an update gate driven by an error signal. This implementation does not reproduce the biological process or the training algorithm in the cited work. [Backpropamine](https://arxiv.org/abs/2002.10585)
- **World memory.** Observing an action creates or updates a local state–action record. Fast and slow decaying evidence tracks outcomes separately. A bounded breadth-first planner loads predicted outgoing transitions on demand. The transition experiment tests whether a surprise signal improves how those traces are read. Learned transitions describe observations and can be wrong.

## Program induction

Each seed generates 48 supervised training recipes comprising single operations and a subset of pairs. The proposal controllers see the same generated demonstrations and annotated primitive steps. Evaluation uses unseen depth-three and depth-four recipes. Some compositions simplify to a shorter equivalent program. The generator excludes unchanged demonstrations and cases with fewer than two nontrivial outputs.

Each task supplies four demonstrations of length 4–8. A solver receives up to 480 candidate evaluations, a beam width of 32 and a maximum forward program depth of five. A task scores as exact only when the proposed program passes **all eight unseen lists**, including four of length 32–36. The report distinguishes fitting the demonstrations from passing these tests. Exact on eight inputs does not prove equivalence for every input.

| Method | Fit demonstrations | Exact on unseen inputs | Primitive calls across examples |
| --- | ---: | ---: | ---: |
| Replay trained recipes | 88 | 75 | 241,760 |
| Blind search | 325 | 290 | 1,100,960 |
| Residual search | 533 | 482 | 737,708 |
| Plastic search | 533 | 481 | 726,608 |
| Two-way residual | 708 | **641** | 370,973 |
| Two-way MLP | 709 | 637 | 360,993 |
| Counterflow, the two-way plastic variant | 708 | 640 | 361,353 |

These totals cover seeds 73, 211 and 1087, with 256 tasks per seed. Replay tests its stored training programs. Blind search uses the same bounded frontier with fixed ordering. Residual search ranks states by output discrepancy. The two-way MLP uses a trained 20-input, seven-hidden-unit network with 12 outputs and quantized 16-bit inference weights. Its 236 weights occupy 472 bytes, versus 480 bytes for the local-update policy. Search and scoring overhead vary by solver. The experiment matches the primitive budget and frontier limits, with actual runtime and process memory recorded separately.

In isolated processes on seed 73, default two-way residual search took **50 µs median and 368 µs p95 per task**, with a **5.73 MiB peak process working set**. Its 217 successes compare with 156 for forward residual search. Those timings cover the solver call and exclude data generation, training, verification and desktop rendering. The process peak includes runtime and benchmark data. At budgets of 120, 480 and 960, two-way residual solved 128, 217 and 222 of that seed's 256 tasks.

The first pilot on seed 17 produced 40/64 for both forward residual and plastic search. Adding the backward pass raised the plastic variant to 51/64. On the three larger evaluation seeds, the simpler two-way residual variant finished one task ahead overall. After selecting it as the application default, a fresh confirmation seed, 19031, produced **213/256** for that default and **163/256** for forward residual. The learned ranking variants showed no consistent accuracy advantage in this task family.

[First pilot](pilot/seed-17-n64-b480-summary.csv) · [Backward-pass iteration](iteration/seed-17-n64-b480-summary.csv) · [Seed 73](results/seed-73-n256-b480-summary.csv) · [Seed 211](results/seed-211-n256-b480-summary.csv) · [Seed 1087](results/seed-1087-n256-b480-summary.csv) · [Confirmation](confirmation/seed-19031-n256-b480-summary.csv) · [Isolated runs](isolated/) · [Budget sweep](budgets/)

## Continual prediction

Across three seeds, the predictor received 96,000 observations from 16 interleaved state–action contexts with four possible outcomes. Each context's dominant outcome changes after 20–80 observations. One fifth of observations are noisy in expectation. All four readouts predict before updating from the same event. The simulator's hidden state is available only to the scorer.

The fast trace predicted the dominant outcome correctly on **92.34%** of events. The surprise-gated combination reached **91.43%**. In the first eight observations after a change, the fast trace reached **59.49%**. The application uses the fast readout. These results concern a synthetic, piecewise-stationary process. Planning is separately covered by integration tests that revise learned transitions and reopen the database. [Stream 73](results/drift-73.csv) · [Stream 211](results/drift-211.csv) · [Stream 1087](results/drift-1087.csv)

## Storage and resource measurements

The scale run inserted 131,072 records containing 4,096 bytes each. The indexed database reached **673.95 MiB** in 38.27 seconds. After closing and reopening it, 1,024 seeded exact-key lookups returned the correct payload lengths and identifying prefixes. Lookup latency was **25 µs median and 42 µs p95**. Peak process working set was **11.81 MiB**. Windows retained control of its filesystem cache, so these are reopened-database timings with potentially warm OS pages. The payloads are synthetic and repetitive. [Storage measurements](results/storage.csv)

SQLite uses indexed B-trees, 64-bit record IDs, a 4 MiB page-cache target, disabled database memory mapping and paged reads. A prepared-statement cache reduced ingest time from 1,154 to 891 ms on the same 4,096-record pilot. The installed runtime reported an address limit of 17,592,186,036,224 bytes. The 50–100 GB design envelope fits that address space. A physically populated corpus of that size remains unvalidated. Logical database size excludes transient journal files. [SQLite limits](https://www.sqlite.org/limits.html) · [Cache configuration](https://www.sqlite.org/pragma.html#pragma_cache_size)

## Reproducing and interpreting the results

Recorded environment: Windows x64 build 26300, Intel Core i7-7700 at 3.60 GHz, Windows SQLite 3.53.4, Rust 1.100.0, optimized release profile, one CPU solver thread. The implementation has no third-party Cargo dependencies. GPU kernels, model downloads and remote inference are unnecessary. No physical energy or system-wide GPU-memory measurement was taken.

Run the commands in the project guide. Each program benchmark can export the generated oracle recipe, chosen proposal, fit, short and long holdout outcomes, work counters and latency per task. The seed reconstructs the inputs. Method ordering rotates across cases. Use `bench-one` to measure one method in a fresh process. Timing and working-set readings vary between runs. The storage command below requires a new path and leaves its generated database there for inspection.

```powershell
.\synthera.exe storage-bench .\scale-check.sqlite 131072 4096
```

The twelve integration tests cover persistence, corrections, grounding learned phrases, bounded search, checked arithmetic, concurrent writers, import rollback, changing routes, runtime capacity, repeatable scores and compilation and execution of emitted Rust. The desktop learning, memory, experiment and performance views were also exercised on Windows.

Open-domain language quality, arbitrary program synthesis, outcomes outside the primitive vocabulary, full-scale SSD latency, energy per solved task and frontier-model comparisons remain unmeasured. The 100–1000× resource hypothesis remains open.

