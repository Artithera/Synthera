# Synthera corpus data (zero external crates)

All acquisition code is **Rust only**, using standard-library files and manually bound Windows WinHTTP for TLS. No Python, external ZIP or HTTP libraries, browser automation, or downloaded executables.

Use the **Datasets** screen in `synthera-gui.exe`, or on Windows from Git Bash:

```bash
cargo run --release --bin synthera -- corpus --dataset wikitext103 --data data
cargo run --release --bin synthera -- corpus --dataset all --data data --max-train-mib 16
```

`--dataset` accepts `wikitext2`, `wikitext103`, `tinystories`, or `all`. `--max-train-mib` caps each training file while keeping validation/test files intact. Omit the cap for full training. Large datasets are ignored by Git.

For an evaluation-only checkout, request the held-out split explicitly.
This uses the same WinHTTP acquisition and cached-file SHA-256 verification
without fetching or rewriting training files:

```bash
cargo run --release --bin synthera -- corpus --dataset wikitext2 --split test --data data
```

Use `--split validation` for validation (e.g. TinyStories has validation,
not test). An unsupported split fails before any download. Do not combine
`--split` with `--max-train-mib`; omit `--split` to retain the original
all-splits behavior. The same manifest records the selected files.

For offline verification on Windows or Linux, copy the selected split and its
original `manifest.tsv`, preserving their paths relative to the data directory:

```bash
cargo run --release --bin synthera -- corpus --dataset wikitext2 --split test --data data --verify-only
```

This checks the expected files against the manifest's source URL, download
limit, byte count and SHA-256. It does not download, repair, or write files.
A mismatch exits with an error. This verifies consistency with the transferred
manifest, not authenticity, unrelated files, or the independence of a benchmark.

| Dataset | Direct text source | Approximate training bytes | License |
|---|---|---:|---|
| WikiText-103 Raw | [Raw text mirror](https://huggingface.co/datasets/segyges/wikitext-103/tree/main), from Salesforce WikiText | 541 MB | CC BY-SA 4.0 |
| TinyStories V2 GPT-4 | [Original publisher](https://huggingface.co/datasets/roneneldan/TinyStories/tree/main) | 2.23 GB | CDLA Sharing 1.0 |
| WikiText-2 | [PyTorch example](https://github.com/pytorch/examples/tree/main/word_language_model/data/wikitext-2), from Salesforce WikiText | 10.8 MB | CC BY-SA 4.0 |

WikiText-103 files are accessed as directly hosted `wiki.train.raw`, `wiki.valid.raw`, and `wiki.test.raw` from the cited mirror. TinyStories is pinned to revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`. WikiText-2 is sourced from the PyTorch example. These are hosted text files, not ZIPs. WikiText-2 and WikiText-103 overlap, so avoid using one as an independent benchmark against the other.

```text
data/
  README.md         committed documentation
  manifest.tsv      local URLs, byte size, SHA-256 digest and training cap
  train/
    wikitext103.txt
    tinystories-v2.txt
  validation/
    wikitext103.txt
    tinystories-v2.txt
  test/
    wikitext103.txt
```

Files are downloaded to temporary `.part` paths and renamed on completion; transfers resume using HTTP byte ranges when the server supports them. Completed files are verified against the locally recorded SHA-256 manifest. Source-published checksums are **not** provided for every mirrored text file; the locally recorded SHA-256 detects later corruption, but does not prove authenticity. HTTPS authenticates the network connection.

Use `data/train` for training and `data/validation` for evaluation. **Never train on the entire `data/` directory**, since it contains validation and test data. Full byte-level training on the current CPU reference implementation will take substantial time.

## Diverse language and owner style curriculum

Prepare a separate local dataset with fresh TinyStories data beyond the first MiB, a small replay prefix, WikiText-103 raw prose, and original technical conversation examples in the owner's requested style. The source style file contains newly authored examples, not exported chat history. Optional fourth argument imports a private UTF-8 text file locally; do not commit it. No personal identifiers or private records are required.

```bash
./target/release/synthera.exe corpus --dataset wikitext103 --data data --max-train-mib 4
./target/release/synthera-language.exe prepare-corpus data data/diverse-v1 4096
```

The size argument is a source selection budget, not an exact output size. Complete lines are interleaved and exact duplicates removed; the output may be smaller or larger than the nominal budget. It requires TinyStories training data beyond its first MiB and existing validation files. Use a sufficiently large TinyStories download in a separate directory if the existing one is capped, rather than replace data while training. The resulting train and validation files are separate, with hashes and an exact passage audit. WikiText test remains outside the mixture. A small authored style corpus is not a guarantee of style imitation, and repeated template padding is deliberately avoided.

`--init-run experiments/language250m` selects the best completed checkpoint from the prior run and initializes a new stage, retaining weights and cumulative observed bytes. It verifies source corpus hashes, checks the previous training data against the new development split and requires matching dimensions, seed, routing interval and enabled pathways. It intentionally resets optimizer state, stage epoch numbering, and adaptive multiplier. Warmup and decay still use cumulative observed bytes, so omit them for a constant new-stage rate. Exact `--resume-dir` remains available for the same stage and data. This is not a full ancestry audit for multi-stage training; reserve independent test data and preserve prior reports. No existing checkpoint is overwritten.

For a 250M continuation, use `--train-kib 8192 --valid-kib 64` to include the entire default mixture, `--init-run experiments/language250m`, a new output directory, and initially one epoch. The previous development corpus is also audited against the new training corpus. Do not run continuation concurrently with the previous training process. The curated voice examples are small relative to general prose; use a locally supplied private style file for stronger personalization, after removing sensitive information. This is raw byte training, not instruction tuning or a guarantee that the model will adopt the voice.

Language training now prints a setup summary, five-second progress lines, outer epoch numbering, separate training/validation metrics, GPU diagnostics, and checkpoint phases. Logs are plain ASCII and safe to redirect; CSV/report schemas are unchanged. Progress ETA estimates training within the current epoch only, not validation or checkpoint overhead.

The diverse mixture also includes original concept transfer examples across software, physical systems, and biology. These are training prose, not copied evaluation questions. `--references on` fits and scores 2 through 5-gram references against the selected development corpus (8 MiB training cap). `--reasoning on` adds the frozen paired reasoning evaluation. See [Hierarchy research](../docs/HIERARCHY.md).

The updated mixed corpus builder interleaves whole delimited stories and contiguous source blocks (roughly 8 KiB for undelimited sources) rather than individual lines. Duplicate complete records are removed while repeated sentences inside records are retained. Use a new output directory such as data/diverse-v2. Existing datasets are not overwritten. The earlier source size remains a selection budget; final bytes vary with complete records and deduplication. See docs/HIERARCHY.md for the optional chunk-study.
