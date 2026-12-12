# Developmental populations

## What to take from the first experiment

For early learning on this corpus, concentrate updates in fewer populations. Increasing eligibility from one bank to four beat immediate use of all banks on validation loss in all three trials. Keeping one bank eligible beat both on every seed. Nothing in this short study establishes when the extra capacity pays off.

The research question is whether a shared representation and dense early practice can support later specialization. The learner consumes raw bytes with no extra retrieval. The experiment varies access to already allocated weights independently of the number of populations updated per byte.

## Controls and checkpoint behavior

* `--initial-banks 1` limits competition to the first bank. Keep `--grow-bytes 0` for a fixed control. Otherwise the eligible bank count doubles after each specified amount of training exposure, up to the number physically available. Each update window uses a single stage. The change takes effect at the next window boundary. Inference never unlocks additional banks.
* `--shared-bytes N` trains only the shared chunk pathway and output bias for the first N bytes. Routing and local group work are skipped. Growth starts after that interval. With no initial count specified all banks are available after pretraining. The entire model is still allocated in host memory.
* Persistent population IDs and bank ranges do not move. Ineligible banks cannot win routing or exploration. Newly eligible banks start with their original seeded parameters and use the trained shared representation. The growth schedule is based on exposure. It does not infer mastery from loss.
* The optional `SYNTHR07` layout adds a u32 initial count and u64 growth and pretraining intervals after the pathway flags. The reader reconstructs eligibility from trained bytes. Normal checkpoints retain their previous formats. Use the original training options when resuming. Sparse momentum resets at epoch boundaries as before.
* `--shared-rate`, `--recurrent-rate`, `--head-rate` and `--router-rate` multiply the scheduled, clipped step. Defaults are 1. The recurrent multiplier covers local embeddings, state coefficients and the two shared drive vectors. The head multiplier includes output bias and local heads. The router multiplier includes semantic prototypes. The shared rate covers the shared encoder, shared decoder and coarse transforms. Zero disables the component update for the run. Clipping still measures the joint gradient.
* `--balance-slow on` normalizes the slow rate penalty by slow input count and floors the surrogate slope at 0.1. Only optional decisions receive that penalty. The task gradient through confidence is unchanged. `--balance-slow calibrate` also moves the bias toward the observed optional logit quantile that would supply the missing events. It deducts mandatory events from the target and limits each correction to 0.25 times the shared rate after scheduling, capped at 0.25. It never uses a validation label. This is a controller, not an exact derivative of hard decisions.

## Reproduction

Use the existing diverse corpus split. Each command needs a fresh output location. The study runs six controls in rotated order for seeds 73, 101 and 199. The measured calibration comparison was a separate follow up. The same development data was reused.

```bash
cargo build --release --locked --bin synthera-language
./target/release/synthera-language.exe development-study data/diverse-v2/train/mixed.txt data/diverse-v2/validation/mixed.txt experiments/development-pilot 16
for seed in 73 101 199; do
  ./target/release/synthera-language.exe --train data/diverse-v2/train/mixed.txt --valid data/diverse-v2/validation/mixed.txt --preset sparse17m --train-kib 16 --valid-kib 4 --epochs 1 --credit-window 128 --sequences 4 --sequence-context carry --update-bytes 512 --optimizer sparse-momentum --lr 0.80 --memory off --budget-seconds 45 \
    --reasoning on --samples on --seed "$seed" --backend cpu \
    --pathways electric,banked,chunk-stable --balance-slow calibrate \
    --out "experiments/development-pilot/calibrate-$seed" || exit 1
done
```

All configurations use 17,159,202 FP32 parameters, 256 groups of width 128, four banks, four carried streams, credit 128, 512 bytes per update, sparse momentum 0.9 and learning rate 0.8. One pass supplies just 32 updates. The first 16 KiB of training and 4 KiB of validation have SHA256 prefixes `967fce3a04a9` and `914bf39184f1`. The frozen bigram scored 4.274650 BPB and the order four reference scored 3.608097 BPB.

One active population reads 33,920 local parameters per byte including 32,768 head coefficients, 128 embedding coefficients and 1,024 recurrent coefficients. Shared pretraining removes local reads during the first quarter, averaging 25,440 local parameters over the full run. All configurations also use the shared decoder, bias and variable amounts of routing and coarse state work. `population-cost.csv` reports validation local reads separately from total stored parameters. This count is not a FLOP estimate.

### Validation results

Training seconds and BPB are means across seeds. Memory is maximum process peak across seeds in MiB. Slow rate is the average number of slow events per medium event. Pairs count wins on both sides of a reversal, summed across three sets of 120.

| Condition | BPB | Wall s | CPU s | Peak MiB | Slow % | Pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 4.4240 | 1.513 | 2.219 | 139.8 | 12.37 | 1 |
| Fixed one bank | 4.2449 | 1.336 | 2.161 | 100.8 | 12.37 | 0 |
| Grow every 4096 bytes | 4.3502 | 1.478 | 2.203 | 134.5 | 12.31 | 0 |
| Shared first 4096 bytes | 4.5294 | 1.331 | 1.807 | 138.7 | 12.45 | 1 |
| Balanced slow penalty | 4.4323 | 1.574 | 2.214 | 139.1 | 12.44 | 3 |
| Half shared rate | 4.5327 | 1.598 | 2.255 | 138.7 | 12.42 | 1 |
| Calibrated slow bias | 4.4137 | 1.539 | 2.229 | 139.4 | 14.28 | 1 |

The growing configuration reached four eligible banks but used only 1.30 effective banks by entropy on average. Calibration moved the slow rate away from the forced floor of one in eight. It remains well below the desired one in four. None of 105 continuations was valid UTF8. Early practice concentration is worth testing further. No configuration earned promotion.

## Seed 199 diagnosis

The existing integrated and stable checkpoints trained on 256 KiB were rescored on their original 16 KiB validation prefixes. Each counterfactual starts a fresh session. The selective resets below occur every 128 bytes without removing the preceding input or resetting the rest of the model. Lower BPB is better.

| Model and seed | Intact | Clear shared | Clear slow | Clear groups |
| --- | ---: | ---: | ---: | ---: |
| Integrated 73 | 3.5631 | 3.8818 | 3.8653 | 3.6100 |
| Integrated 101 | 3.5480 | 3.9912 | 3.8723 | 3.6157 |
| Integrated 199 | 4.4885 | 3.6933 | 4.0762 | 4.5203 |
| Stable 73 | 3.6113 | 3.7893 | 3.6703 | 3.7001 |
| Stable 101 | 3.6627 | 3.8119 | 3.7124 | 3.7572 |
| Stable 199 | 4.6962 | 3.8369 | 4.1151 | 4.7138 |

Clearing shared state reduced seed 199 loss on both architectures, while hurting the other seeds. In the integrated model, targets costing over ten bits contributed 0.5091 BPB before the intervention and 0.0874 after. Removing both shared drive coefficients instead raised overall loss to 4.5962. The strongest evidence points to harmful persistence of shared state in this seed. It does not identify the original training event or justify general resets.

```bash
for run in fabric-study/integrated128 stability-study/stable128; do
  for seed in 73 101 199; do
    d="experiments/$run-$seed"
    ./target/release/synthera-language.exe diagnose "$d/epoch-1.synthera" "$d/validation.txt"
  done
done
```

## Direct3D 11 training

`--gpu-forward on` executes bank hashing, population selection, electrical and chemical recurrence, slow retention, relay, voltage readout, softmax and surprise on the GPU. Parameters and recurrent state remain on the device through the entire window. One dispatch handles all independent streams. Reverse recurrence and optimizer authority stay on the CPU. Training transfers traces once per window. Device replay supplies valid cached heads and visited embedding rows are refreshed from the host. Sparse momentum requires refreshing older visited rows as well. The forward device buffer is limited to 128 MiB. This path supports `electric,banked` with one active group, routing every byte, width up to 256, two to eight carried sequences, at most 512 total credit, SGD or sparse momentum. It excludes the chunk hierarchy and developmental schedules.

Resident cache capacity now reaches 1024 heads or 128 MiB including velocities, whichever comes first. A dispatch still uses at most 256 groups. Even widths fuse packed gradient output with the head and state shaders. Odd widths retain the separate packing pass. Hardware parity tests covered widths 13, 32 and 128 for forward computation and 13, 14 and 128 for packed training. Maximum observed absolute probability error against CPU was below 1.4e-9 on the short carried fixtures.

The following single timing sample used the same data and settings as the study with seed 73, replacing the pathways with `electric,banked`. The GPU rows use `--backend gpu --gpu-resident-heads packed`. The last two add `--gpu-forward on`. CPU uses `--backend cpu`. The initial forward revision was `cc8aa3a` and reuse was introduced by `81e257c`.

| Forward and backward | BPB | Wall s | CPU s | Peak RAM MiB | Sampled VRAM MiB | Upload MiB | Readback MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 4.559655 | 1.378 | 2.047 | 130.8 | n/a | 0 | 0 |
| CPU with packed GPU adjoints | 4.559712 | 1.237 | 2.375 | 246.0 | 121.93 | 54.42 | 156.31 |
| Resident forward | 4.559712 | 1.431 | 2.047 | 320.6 | 192.11 | 710.72 | 260.44 |
| Resident forward with reuse | 4.559712 | 1.456 | 2.141 | 318.7 | 192.11 | 140.78 | 260.44 |

Reuse reduced logical upload volume by 80%. Timing did not improve in this sample. Device memory readings are samples, not exact peaks. The GPU path remains opt in. No timing conclusion extends to other shapes or the continuous core.
