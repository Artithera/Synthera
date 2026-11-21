# Synthera datasets

Large corpora are downloaded **locally** into this folder, not committed to Git. Python 3.9+ with standard library is sufficient. From the repository root:

```bash
python tools/download_corpus.py --datasets wikitext103
python tools/download_corpus.py --datasets all
```

`all` installs WikiText-103 Raw (~549 MB of extracted text, ~541 MB training data) and TinyStories V2 GPT-4 (~2.23 GB training text). WikiText-103 requires a ~192 MB compressed archive. TinyStories validation is ~22.5 MB. Source descriptions and sizes are documented in the respective dataset cards.

To validate a small model on your CPU without running through gigabytes of bytes, start with a limited training sample:

```bash
python tools/download_corpus.py --datasets wikitext2 --max-train-mib 8
```

For both larger datasets capped to 16 MiB of training text **each**, while keeping the provider's untouched held-out validation splits:

```bash
python tools/download_corpus.py --datasets all --max-train-mib 16
```

Run again with a different cap or without `--max-train-mib` to obtain the full training sets. The downloader supports retrying/resuming HTTP transfers with partial files, uses HTTPS, validates the published WikiText archive SHA256, writes provenance and SHA256 into `manifest.json`, and refuses to mix training/validation/test splits. No external Python packages or paid services are needed.

## Directory layout

```text
data/
  README.md               Git-tracked instructions
  manifest.json           local download metadata (ignored)
  train/
    wikitext103.txt
    tinystories-v2.txt
  validation/
    wikitext103.txt
    tinystories-v2.txt
  test/
    wikitext103.txt
```

For the smaller dataset, `wikitext2.txt` appears in the same split directories. The files are UTF-8 text, consumed as raw bytes by Synthera. The model needs no tokenizer assets.

## Sources, licensing, provenance

| Dataset | Source | License |
|---|---|---|
| **WikiText-103 Raw v1** | [Salesforce dataset card](https://huggingface.co/datasets/Salesforce/wikitext), [original archive](https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-103-raw-v1.zip) | CC BY-SA 4.0 |
| **TinyStories V2 GPT-4** | [Original dataset from roneneldan](https://huggingface.co/datasets/roneneldan/TinyStories), pinned to revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` | CDLA Sharing 1.0 |
| **WikiText-2 Raw v1** | [Salesforce dataset card](https://huggingface.co/datasets/Salesforce/wikitext), [original archive](https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-2-raw-v1.zip) | CC BY-SA 4.0 |

TinyStories is a synthetic narrative corpus, not a substitute for diverse natural text. WikiText-2 substantially overlaps with WikiText-103; avoid mixing WikiText-2 splits into WikiText-103 experiments and claiming independent benchmarks. Follow the providers' attribution and sharealike terms when redistributing data or derivatives. A training checkpoint does not automatically inherit every data license obligation in the same way as redistribution of the raw text; review the relevant terms.

## Train and benchmark

```bash
cargo run --release -- init --out seed.synthera
cargo run --release -- train --model seed.synthera --data data/train --out trained.synthera --epochs 1
cargo run --release -- eval --model trained.synthera --data data/validation
cargo run --release -- benchmark --train data/train --eval data/validation --epochs 1 --out benchmark.csv
```

**Never** use `--data data` as your training path: it contains validation/test files and would contaminate evaluation. CPU training on the full multi-gigabyte byte-level corpus will be extremely slow. Start with a limited first experiment.
