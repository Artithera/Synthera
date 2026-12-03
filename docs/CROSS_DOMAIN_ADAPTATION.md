# Pilot: continual adaptation from Shakespeare to Austen

Does updating recurrent weights improve held-out prediction beyond updating
output biases when the model switches to a different author and genre?

## Results

The three seeds (73, 101, 199) share the same byte ranges. Lower held-out
bits per byte (BPB) is better. Evaluation starts a fresh session for each
file, with weights frozen and transient plasticity off.

| Checkpoint | Shakespeare BPB, mean | Austen BPB, mean |
| --- | ---: | ---: |
| Before continuation | 5.12603 | 5.01346 |
| Continue on Shakespeare, full update | 4.80706 | 4.79563 |
| Switch to Austen, biases only | 5.05335 | 4.63974 |
| Switch to Austen, readout only | 5.04621 | 4.63468 |
| Switch to Austen, full update | 5.03333 | 4.60206 |

On held-out Austen, the bias-only arm captured about 91% of the full
update's BPB improvement versus the original checkpoint. The full update
beat bias-only in all three seeds by 0.017 to 0.075 BPB and beat readout-only
by 0.016 to 0.062 BPB. Continuing on Shakespeare for the same number of bytes
helped on both extracts, but less on Austen than switching the stream.
Switching also improved the Shakespeare extract over the original checkpoint,
though less than continuing on Shakespeare. Top-1 accuracy did not change
across checkpoints at the reported precision (15.74% Shakespeare, 15.59% Austen).

This is a two-book pilot, not independent replication across corpora. The
source is a curated collection and includes stage dialogue; the novel's
edition also differs in formatting and whitespace. The results do not isolate
topic from formatting, rule out forgetting elsewhere, or establish what
larger or better-trained models would do. There was no learning-rate sweep.
The equal-byte continuation is a data-exposure control, not an equal CPU
time control. The three Austen update modes all use the same transient
plasticity during adaptation; held-out evaluation disables it in every arm
to assess persistent changes only.

## Reproduce

Use these pinned raw byte sources, without newline normalization:

- [Tiny Shakespeare from char-rnn](https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt), saved as `shakespeare`. SHA-256: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.
- [Pride and Prejudice, Project Gutenberg text from GITenberg](https://raw.githubusercontent.com/GITenberg/Pride-and-Prejudice_1342/127ef90fd76284155dbcf94e2753a774e7e467d3/1342-0.txt), saved as `austen`. SHA-256: `48e0522844402a86a3ea98f0947ba85ea54838db3c59022299298ed968a5a163`.

Use a fresh directory for the inputs and output checkpoints. Build the CLI
from this repository with `cargo build --locked --release --bin synthera`.
In your experiment directory, point `S` to that binary and run:

```bash
set -e
dd if=shakespeare of=source-train.txt bs=16384 count=8
dd if=shakespeare of=source-adapt.txt bs=16384 skip=8 count=4
dd if=shakespeare of=source-holdout.txt bs=16384 skip=60 count=1
dd if=austen of=target-adapt.txt bs=16384 skip=4 count=4
dd if=austen of=target-holdout.txt bs=16384 skip=12 count=1

for seed in 73 101 199; do
  mkdir "$seed"
  "$S" init --groups 2 --active 1 --width 8 --chunk 32 --seed "$seed" \
    --out "$seed/init.synthera"
  "$S" train --model "$seed/init.synthera" --data source-train.txt \
    --out "$seed/base.synthera" --epochs 1 --lr 0.04
  for mode in source-full bias readout full; do
    data=target-adapt.txt
    args=()
    case "$mode" in
      source-full) data=source-adapt.txt ;;
      bias) args=(--bias-only) ;;
      readout) args=(--readout-only) ;;
    esac
    "$S" adapt --model "$seed/base.synthera" --data "$data" --lr 0.01 \
      --out "$seed/$mode.synthera" "${args[@]}"
  done
  for mode in base source-full bias readout full; do
    for corpus in source target; do
      "$S" eval --model "$seed/$mode.synthera" \
        --data "$corpus-holdout.txt" > "$seed/$mode.$corpus"
    done
  done
done
```

Summarize the `heldout:` rows, not the prequential adaptation scores.
Do not use the held-out ranges for training, adaptation, or selecting
hyperparameters.
