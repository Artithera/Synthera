# Synthera

**Synthera is a general purpose recurrent learning project. Its goal is to learn reusable behavior with less training time, computation and memory.**

The **Sparse Electrochemical State Fabric (SESF)** uses sparse populations and persistent neural state. The experimental [continuous substrate](docs/SUBSTRATE.md) accepts numerical observations and discrete symbols through shared interfaces. Each population receives continuous activity and prior context. No neuron is assigned a subject or modality. The original byte engine remains the language baseline and powers Synthera Studio.

**Current evidence.** Sparse gradient storage and revised projection loops reduced mean training wall time by **20% to 26%** across four short tasks. All 12 default checkpoints matched the previous build byte for byte. In a [comparison with small Transformers](docs/HORIZONS.md), the substrate performed better on motion and worse on modular arithmetic. Language results depended on the budget. All models struggled with unfamiliar symbolic rules. Greedy text still repeats phrases.

The substrate can now predict encoded observations one, two and four steps ahead using the same learned map. Longer supervision improved future motion forecasts but increased training cost and hurt immediate motion accuracy. It remains optional.

[Continuous substrate](docs/SUBSTRATE.md) · [Development and GPU results](docs/DEVELOPMENT.md) · [Language results](#research-results) · [Run Synthera](#run-synthera) · [Research library](#research-library)

## Work with a shared neural state

Use the Rust library or the experimental command line interface. Streams can alternate symbols with normalized vectors. Blank lines separate episodes. A checkpoint contains the adapters, recurrent weights and development state.

```bash
cargo build --release --locked --bin synthera-substrate
./target/release/synthera-substrate.exe train-stream train.txt validation.txt experiment.synthera
./target/release/synthera-substrate.exe predict-stream experiment.synthera observations.txt
```

The [stream specification and study commands](docs/SUBSTRATE.md) cover training, resume, mixed observations, frozen evaluation and optional Windows GPU batches. The [development study](docs/DEVELOPMENT.md) also covers bank recruitment, component learning rates, slow boundary calibration and the seed 199 failure.

## What counts as progress

| Objective | How to measure it |
| --- | --- |
| Train faster | Wall time and CPU seconds to reach a fixed validation target |
| Learn more from training | Validation loss and accuracy at equal training bytes and again at equal compute |
| Train with fewer resources | CPU time, peak RAM, GPU time, transfer volume and measured device memory |
| Respond faster | Cold startup, time to first output and sustained generation throughput |
| Produce better answers | Relevance, coherence, originality, valid text and factual consistency on unseen prompts |
| Show more intelligence per resource | Correctly use changed facts, retain context and transfer to new tasks under the same latency and memory limits |

**Checkpoint size is secondary.** A larger model on disk is acceptable if it learns or answers better within the runtime budget. What matters is how many weights must stay resident, how often the machine reloads them and how much computation each prediction needs.

For an optimization that preserves predictions, verify the outputs and measure the savings. When a change affects predictions, report both the quality gain and its cost. Faster training is useful when it reaches the same quality sooner. A slower method can earn its cost if it reaches a higher level of capability within the same budget.

## Research results

Bits per byte (BPB) measures how much probability the model assigns to the actual next byte. Lower is better. Accuracy counts how often the most likely byte is correct. Neither score establishes that a continuation makes sense.

### Can the model reuse familiar patterns without retrieval?

The [SESF 2.0 study](docs/SESF2.md) keeps every input and prediction at byte resolution. The [direct trace readout experiment](docs/SESF_TRACE.md) tests whether cheaper access to existing recurrent states can improve learning without retrieval. Its completed results and the next [sparse connectivity study](docs/SESF_MESH.md) shift the research focus to neural communication. A learned cascade combines electrical, chemical and protein traces. A separate option adjusts the number of active groups using the surprise of the last observed byte. Neither needs a history search or a tokenizer.

On the 256 KiB TinyStories study, adaptive consolidation used **1.48 groups per byte** for familiar contexts and **1.62** for unfamiliar ones. It spent less work on familiar patterns, but the extra trace updates cost more than they saved. On new combinations of familiar parts the simpler voltage control scored **3.959 BPB**, ahead of consolidation at **4.006**.

| Configuration | BPB at 3.5 CPU seconds | BPB at 256 KiB | Training bytes/s | Generation bytes/s |
| --- | ---: | ---: | ---: | ---: |
| Standard SESF | 5.6963 | 5.1333 | 36,286 | 85,623 |
| Standard with momentum | 4.3367 | 3.9418 | 37,416 | 65,216 |
| Voltage with momentum, one group | 3.7209 | 3.6579 | 60,952 | 111,725 |
| Adaptive voltage with momentum | 3.8271 | 3.6409 | 41,149 | 82,930 |
| Adaptive consolidation with momentum | 3.9704 | 3.7172 | 31,084 | 61,795 |
| Associative memory with SGD | 3.6617 | 3.5541 | 21,652 | 55,969 |

Means use seeds 73, 101 and 199 with a separate 4 KiB validation prefix. Throughput uses full exposure. The frozen bigram scored **3.3063 BPB**. The fastest configuration solved **0 of 120** new paired questions at full exposure. Retrieval averaged **42.3 of 120**, but 58.6% of generated eight byte windows repeated. Samples remained malformed. **The default stays unchanged.** These exploratory runs have different data budgets from the historical results below.

### How far did the recurrent model learn?

The Windows Language Milestone runs below used the smoke model and the same 1 MiB TinyStories training prefix. Epoch numbers count cumulative passes. The frozen bigram scored **3.329602 BPB**. These are validation results from one training history with a branch at epoch 36. The associative memory experiment came later.

| Epoch | Validation BPB | What happened | Run |
| ---: | ---: | --- | --- |
| 1 | 4.091020 | First complete pass | [Initial training](https://github.com/Artithera/Synthera/actions/runs/48763626443) |
| 12 | 3.376013 | Still behind the bigram | [Initial training](https://github.com/Artithera/Synthera/actions/runs/48763626443) |
| 14 | 3.323858 | First recorded pass below the bigram | [Continuation](https://github.com/Artithera/Synthera/actions/runs/48766810071) |
| 36 | 2.752044 | Shared checkpoint for the next two runs | [Shared starting point](https://github.com/Artithera/Synthera/actions/runs/48768860551) |
| 44 | 2.724969 | Standard byte prediction | [Standard](https://github.com/Artithera/Synthera/actions/runs/48775457292) |
| 44 | 2.694998 | Byte prediction plus a future word objective | [Auxiliary objective](https://github.com/Artithera/Synthera/actions/runs/48772445758) |
| **53** | **2.671506** | Best validation score in this series | [Extended run](https://github.com/Artithera/Synthera/actions/runs/48944611864) |
| 60 | 2.714257 | Loss rose after the best checkpoint | [Extended run](https://github.com/Artithera/Synthera/actions/runs/48944611864) |

**What did the extra objective buy?** Both branches used a 128 byte credit window. Comparing the best checkpoints from epochs 37 through 44, the auxiliary run led by just **0.00618 BPB** over the standard run’s 2.701178. Both solved zero paired reversals throughout the comparison. The auxiliary task predicts a bucket for a future word. A better score on this proxy offers limited evidence about meaning.

**Why stop judging by epochs?** The best score was 19.8% below the bigram loss, yet seven more passes ended with worse validation loss. The best checkpoint also answered only 7 of 16 individual questions correctly. This series used validation for selection and needs replication across seeds and independent test material.

### Does earlier context help?

The earlier associative memory pilot tested a different question. Each arm trained for **one pass** over 256 KiB of TinyStories and used the same 16 KiB validation prefix. Values are means across seeds 73, 101 and 199 on Windows. The much smaller training budget makes these numbers unsuitable for direct ranking against the long run above.

| Model | Validation BPB ↓ | Accuracy ↑ | Training bytes/s ↑ | Validation bytes/s ↑ |
| --- | ---: | ---: | ---: | ---: |
| Standard SESF | 5.138 | 18.97% | 30,864 | 133,381 |
| SESF with associative memory | 3.539 | 39.39% | 19,873 | 61,850 |
| Frozen bigram | **3.375** | Unreported | Unreported | Unreported |

Memory improved prediction at equal exposure. It also reduced training throughput by **36%** and validation throughput by **54%**. The bigram still won this short comparison. Validation speed measures scoring observed text, which differs from generating new text.

* **Context sensitivity.** With the most recent 96 bytes unchanged, replacing the preceding passage cost 0.159 BPB and reordering it cost 0.158 BPB. Before training those costs were already 0.094 and 0.086 BPB.
* **Fact tracking.** Across the three seeds the models solved 2, 4 and 3 of eight paired reversals. Before training they solved 2, 3 and 3. Each pair requires the preferred answer to change when an earlier fact changes.
* **Generation.** The gate assigned about 92% of probability mass to retrieval. The 15 samples repeated fragments and only six were valid UTF8. None contained an exact 32 byte training passage. A low copying score alone cannot establish originality.

**Decision.** Associative memory remains optional. The next useful comparison is whether less retrieval can preserve the context benefit, reduce repetition and return more of the CPU budget to the generator.

### Where has efficiency paid off?

These studies used different corpora and hardware. Read each comparison within its own experiment.

| Experiment | Measured result | Design implication |
| --- | --- | --- |
| [Training gradient layout](docs/ARCHITECTURE.md#does-the-output-gradient-speedup-improve-held-out-loss-at-equal-cpu-budgets) | With a 4 second CPU cap, contiguous rows completed 4 to 5 epochs versus 2. Mean validation loss improved by 0.351 BPB. Checkpoint hashes matched at shared epochs. | Faster arithmetic can improve quality at fixed cost without changing the learning rule. |
| [Two versus four active groups](docs/ARCHITECTURE.md#default-width-two-versus-four-active-groups-at-equal-cpu-budgets) | On literary text, two active groups led by 0.1733 BPB at 6 CPU seconds and 0.0726 at 12 seconds. At eight equal passes, four led by just 0.0003. | Compare CPU budgets as well as data exposure. |
| [Routing on Perl documentation](docs/PERL_POD_ROUTING_PILOT.md#match-the-training-cpu-budget-instead-of-the-pass-count) | One active group beat four in all 18 paired comparisons at each of the 10 and 20 second CPU caps. The first order reference still won on both new files. | Test sparse routing on new domains and keep simple controls. |
| [CPU readout](docs/CPU_INFERENCE.md#fixed-width-cpu-readout) | With eight groups resident, specializing width 32 improved evaluation throughput by 58% to 70% on an AMD EPYC 9V74. Reported loss and accuracy matched. | Optimize the operations repeated for every byte. |
| [Online adaptation](docs/ONLINE_ADAPTATION.md#which-weights-still-need-online-updates-after-replay) | Updating the readout recovered about 87% of the average gain from full updates on four book excerpts. One timing check measured 312,388 versus 223,380 bytes/s. | Test cheaper update rules before changing every recurrent weight. |

### How much RAM should inference use?

A model can activate two groups per byte yet benefit from keeping more than two resident. When the selection changes frequently, a small cache spends time reloading weights. In the [cache experiment](docs/CPU_INFERENCE.md#where-a-larger-cache-recovers-the-sparse-speed-advantage), both models stored eight groups of width eight. The sparse model activated two. The control activated all eight and kept them resident.

| Sparse cache slots | Resident group weights | Throughput relative to control on Rust | On Shakespeare |
| ---: | ---: | ---: | ---: |
| 2 | 32.6 KiB | 0.77 to 0.83× | 0.62 to 0.65× |
| 4 | 65.1 KiB | 0.99 to 1.05× | 0.79 to 0.87× |
| 6 | 97.7 KiB | 1.40 to 1.45× | 1.13 to 1.37× |
| 8 | 130.3 KiB | 2.07 to 2.18× | 2.10 to 2.15× |

Six slots were the smallest tested cache that consistently beat the control on both inputs. Loss and accuracy stayed the same across cache sizes. The weight figures exclude the router, session, allocator and other process memory. They cannot establish peak RAM usage. Training currently loads all weights. GPU results are specific to the [training configuration](docs/DEVELOPMENT.md) and [inference workload](docs/SUBSTRATE.md).

## How SESF works

1. **Route.** A learned router selects a subset of groups using the input byte and recent activity. The ordinary default uses two of eight groups, width 32, with routing every 32 bytes. The language harness routes every byte by default.
2. **Update state.** Active neurons update fast voltage and slower chemical and protein traces. These names describe numerical state at different time scales. A shared relay passes information between groups. Inactive groups retain their state.
3. **Predict.** Active groups contribute to a distribution over 256 possible bytes. Optional associative memory compares relay states against up to 256 earlier positions in the session and blends their observed continuations into the prediction.
4. **Learn.** The trainer propagates errors through a bounded window. The memory variant also trains the vocabulary head directly so it keeps learning when retrieval supplies the correct byte.

The core uses portable Rust with **zero external crates**. The desktop interface uses handwritten Win32 and GDI bindings. Checkpoints store the model in one versioned `.synthera` file. Existing checkpoints are never overwritten. The byte engine reads versions 3 through 7. Development schedules use version 7. The continuous substrate has its own version 8 reader and writer. Studio continues to use the byte engine.

## Run Synthera

Use Rust 1.85 or newer. From Git Bash on Windows, build the binaries and launch Studio.

```bash
cargo build --release --locked --bins
./target/release/synthera-gui.exe
```

Studio provides datasets, models, training, evaluation, benchmarks and generation. Long operations run on workers with progress and cancellation. Windows supplies the GUI and WinHTTP downloader. On Linux, build the CLI with `cargo build --release --locked --bin synthera --bin synthera-language`, omit `.exe` and supply local corpus files.

### First local run

The included examples check the full workflow without a download. Their scores are useful for checking the setup only. Use fresh output paths for subsequent runs.

```bash
mkdir -p experiments
S=./target/release/synthera.exe
"$S" init --out experiments/seed.synthera
"$S" train --model experiments/seed.synthera --data examples/train.txt --epochs 1 --out experiments/trained.synthera
"$S" eval --model experiments/trained.synthera --data examples/validation.txt
"$S" generate --model experiments/trained.synthera --prompt "Once upon a time" --bytes 128
```

### Run the TinyStories baseline

The [corpus guide](data/README.md) covers sources, licenses, other datasets and SHA256 verification. The cap applies only to training downloads. Keep training, validation and final test data separate. Never pass the entire `data` directory to training.

```bash
mkdir -p experiments
./target/release/synthera.exe corpus --dataset tinystories --data data --max-train-mib 1
for seed in 73 101 199; do
  ./target/release/synthera-language.exe \
    --train data/train/tinystories-v2.txt \
    --valid data/validation/tinystories-v2.txt \
    --out "experiments/pilot-$seed-off" --preset smoke --seed "$seed" \
    --train-kib 256 --valid-kib 16 --epochs 1 --budget-seconds 120 \
    --credit-window 128 --future-word-weight 0 || exit 1
done
```

Read `report.txt` for the selected data hashes, baseline and best checkpoint. Compare `metrics.csv` for loss, accuracy and throughput and `semantic.csv` for fact reversals. Read the generated `samples-*.txt` before drawing conclusions. The [language guide](docs/LANGUAGE_MILESTONE.md) explains resume checks, credit windows, sampling and the manual workflow.

Use `--pathways consolidate,recruit --optimizer momentum --memory off` to train the intrinsic experiment. Try `--pathways electric` for the voltage control, `--curriculum mixed` to vary the training data, or `--memory on` for the associative baseline. The language harness writes `context.csv` for passage changes. Use fresh output directories. The [comparison guide](docs/SESF2.md) gives the exact commands, controls and resource measurements.

## Compare models

Optional [Windows GPU training](docs/GPU_TRAINING.md) uses batched vocabulary head gradients and state adjoints. Select `--backend gpu` explicitly or `--backend auto` to calibrate at runtime; CPU remains the default. The experimental `--sequences` option batches independent blocks with parallel CPU forward processing. The `sparse4m` and `sparse17m` presets pair larger stored capacity with one active group.

The [capacity study](docs/SESF_CAPACITY.md) tests larger stored models at a short training time target rather than restricting total parameter count. It also compares ordinary momentum with event based sparse group momentum.

Use the same data, seed, hardware, prompts and input order. Change one variable. Record CPU time and wall time separately. Measure peak RAM in separate processes, warm the binaries before timing and alternate execution order. Reserve fresh test data for the final decision.

```bash
S=./target/release/synthera.exe
"$S" audit-split --train examples/train.txt --eval examples/validation.txt --check-passages
"$S" benchmark --train examples/train.txt --eval examples/validation.txt --epochs 1 --out experiments/benchmark.csv
"$S" inspect --model experiments/trained.synthera
"$S" eval --model experiments/trained.synthera --data examples/validation.txt --cache-groups 8
```

`benchmark` compares sparse and full execution with the same stored parameter count. The two arms share a process. Linux peak RSS includes earlier work in that process. The optional passage audit checks aligned 512 byte validation blocks against every training offset. It detects exact copies of at least 1,023 contiguous bytes within a file pair, misses some shorter overlaps and rejects more than 32 MiB of indexed blocks. It cannot detect paraphrases.

<details>
<summary>Training diagnostics, adaptation and memory probes</summary>

Training logs report exposure, BPB, perplexity, accuracy, elapsed time, throughput, estimated time remaining, gradient norms and clipping. The default reporting interval is five seconds. Use `--log-seconds 0` for every 1 KiB event. Evaluate a separate split to measure generalization.

* `eval --adaptive` and `generate --adaptive` enable temporary session plasticity with three extra floats per neuron. Stored weights stay fixed.
* `adapt` scores each byte before updating active weights. Compare `--bias-only`, `--readout-only` and full updates from the same checkpoint. Save each result separately, then test transfer and retention on untouched text.
* The synthetic diagnostics below test changes in transition probabilities, delayed cues, gradient horizon, curriculum and distractors. Use them to diagnose mechanisms alongside real continuations.

```bash
./target/release/synthera.exe adapt --model experiments/trained.synthera --data examples/train.txt --out experiments/adapted.synthera --lr 0.01
cargo run --locked --release --example transition_shift
cargo run --locked --release --example delayed_cue
cargo test --locked --release --lib delayed_credit_report -- --ignored --nocapture
cargo test --locked --release --lib delayed_curriculum_report -- --ignored --nocapture
cargo test --locked --release --lib delayed_distractor_report -- --ignored --nocapture
```

</details>

## Research library

| Question | Evidence and reproduction steps |
| --- | --- |
| How does the model work and what failed? | [Architecture and experiment notebook](docs/ARCHITECTURE.md) |
| Can it generate coherent language? | [Language milestone](docs/LANGUAGE_MILESTONE.md) · [Language workflow](.github/workflows/language.yml) |
| Where do CPU time and RAM go? | [CPU inference](docs/CPU_INFERENCE.md) · [Routing on documentation](docs/PERL_POD_ROUTING_PILOT.md) |
| Does learning transfer? | [Across authors](docs/CROSS_DOMAIN_ADAPTATION.md) · [Online predictors](docs/ONLINE_ADAPTATION.md) · [Application documentation](docs/APPLICATION_DOC_TRANSFER.md) |
| How are research runs bounded? | [Research methods](docs/RESEARCH.md) · [Research workflow](.github/workflows/research.yml) |
| How do I verify the project? | [Engineering contract](AGENTS.md) · [Security](SECURITY.md) · [Windows and Linux CI](.github/workflows/ci.yml) |

Run `cargo test --locked --all-targets` for routine verification. Keep downloaded corpora, private data and generated checkpoints out of Git.

For resource limited training, `synthera-language` supports persistent parallel stream contexts (`--sequence-context carry`), explicit bytes per optimizer update (`--update-bytes`), and opt-in learning rate scaling. See [GPU training and learning efficiency](docs/GPU_TRAINING.md).

Use `synthera-language batch-study TRAIN VALID NEW_DIRECTORY` for a short local quality-constrained batch configuration pilot.

See [Scaling research](docs/SCALING.md) for the experimental `banked1b` preset, `scale-check`, `optimizer-grid`, learning schedules and optional GPU resident head cache. The billion parameter shape keeps FP32 weights in host RAM and is not a validated quality or throughput claim.

Experimental shared context and dynamic hierarchy: [research notes, controls and local study](docs/HIERARCHY.md). Existing checkpoints and default pathways remain unchanged.
