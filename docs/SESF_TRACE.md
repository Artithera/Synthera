# Direct recurrent trace readout

## Motivation

The 256 KiB SESF 2.0 pilot found that the nonlinear cascade was more expensive and worse on held out text than the electrical control at matched population policy. The fastest electrical arm still solved zero of 120 contextual pairs. More state variables are not necessarily the answer: the standard loss only reads voltage, so chemical and protein states receive credit indirectly through future voltage. This experiment gives the existing states a direct learning signal instead of adding another store or a more expensive cascade.

For each active lane, retain the existing recurrence and compute

```text
c' = rc*c + (1-rc)*v'
p' = rp*p + (1-rp)*c'
feature = tanh(16*(v' + a*c' + b*p'))
```

The two coefficients a and b are learned per lane and shared across groups. They start at zero, exactly matching the electric control. Backpropagation includes the direct contributions to both trace adjoints and the coefficient gradients. No lookup, extra recurrent state, tokenizer or additional history window is required. The additional parameter budget is 2*width FP32 values; width 32 costs 256 bytes. The added arithmetic is constant per active lane. This is a candidate, not a measured speed or quality claim.

An independent initialization factor sets chemical retention horizons to 2, 8, 16 and 32 active updates, and protein horizons to 16, 64, 128 and 256 active updates in alternating lanes. These are nominal EMA horizons, not guaranteed context lengths in bytes; inactive lanes are frozen. Existing weights, state equations and total parameters otherwise stay unchanged. The idea is motivated by research on temporal gates ([Gu et al., 2020](https://proceedings.mlr.press/v119/gu20a.html)) and hierarchical abstraction ([H-Net](https://arxiv.org/abs/2507.07955)), but this does not implement learned chunking or establish semantic abstraction.

## Experiment

```bash
cargo build --release --locked --bins
./target/release/synthera-language.exe compare data/train/tinystories-v2.txt data/validation/tinystories-v2.txt experiments/trace-study 256 3500 trace
```

Use a fresh directory. The six arms cross direct trace access and temporal initialization against electrical controls, plus the previous nonlinear cascade and standard SESF. Three fixed seeds, matched corpus, equal exposure and CPU capped snapshots (wall fallback when no CPU timer is available). Inspect paired accuracy, reuse bins, generated samples, loss, CPU time and resident memory. The benchmark still uses the existing 4 KiB validation prefix; independent larger held out tests are needed before promotion. The comparison requires a distinct CPU capped snapshot; reduce the cap on faster hardware.

A direct language milestone can be run using `--pathways trace --optimizer momentum --memory off`. Temporal bands are currently exposed in the comparison study only. Full streaming weight adaptation is explicitly rejected for the trace arm because the local update does not implement the new trace adjoints; bias and readout only adaptation remain available. Existing checkpoints remain readable, and new trace checkpoints use an additional flag in the existing version 6 format; older readers reject the new flag. No default change or measured benchmark result is asserted.

## Next falsifiable question

If direct trace access cannot improve contextual reversals or novel recombinations at equal resource cost, investigate the limited recurrent connectivity and the ability of active groups to communicate, rather than adding additional retention variables. Test learned hierarchical computation only with causal byte prediction, a fixed compute budget, and a strong matched recurrent baseline. Keep representation quality, effective text throughput and peak memory separate; do not equate a low byte loss with intelligence.
