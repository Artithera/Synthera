# Public training corpora

The **Synthera Studio** GUI has a Datasets screen for downloading these corpora. All dataset acquisition is implemented in Rust, using the `synthera corpus` command and the Rust standard/HTTP/ZIP libraries. **No Python, shell downloader, paid plan or external data service is needed.**

From the repository root, after installing a recent stable Rust toolchain:

```bash
cargo run --release --bin synthera -- corpus --dataset wikitext103 --data data
cargo run --release --bin synthera -- corpus --dataset all --data data
```

The `--dataset` value is one of `wikitext2`, `wikitext103`, `tinystories` or `all`. `all` acquires WikiText-103 and TinyStories.

For a quick small training subset, with the source provider's complete validation/test split:

```bash
cargo run --release --bin synthera -- corpus --dataset all --data data --max-train-mib 16
```

Remove `--max-train-mib` to get the full training data. Roughly **2.8 GB of extracted training text** is available (WikiText-103 ~541 MB; TinyStories ~2.23 GB). ZIP archives have additional temporary space requirements. The downloadable WikiText-103 ZIP is ~192 MB compressed. Because each byte is an autoregressive step on the current CPU backbone, large-corpus training can be very slow.

## On-disk layout

```text
data/
  README.md             versioned documentation only
  manifest.json         local source URLs, license, split, byte count and SHA256
  train/
    wikitext103.txt
    tinystories-v2.txt
  validation/
    wikitext103.txt
    tinystories-v2.txt
  test/
    wikitext103.txt
```

WikiText-2, if selected, has its own `wikitext2.txt` files in the same three split directories. Files are raw text consumed as bytes; there is no tokenizer dependency.

Partial downloads are retained as `.part` files for resumption; downloaded WikiText ZIPs are checked against their published SHA256 digests. Completed text files are checked against the local manifest on repeated runs. TinyStories' SHA256 is recorded upon download but is **not checked against a provider-published checksum**. Downloads are streamed rather than held in memory. Archives are removed after successful extraction.

Never train with `--data data` because it contains validation and test files. Instead train with `--data data/train` and evaluate with `--data data/validation`.

## Data provenance / licenses

| Corpus | Canonical source | Reported dataset terms |
|---|---|---|
| WikiText-103 Raw v1 | [Salesforce WikiText](https://huggingface.co/datasets/Salesforce/wikitext) / [archive](https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-103-raw-v1.zip) | CC BY-SA 4.0 |
| WikiText-2 Raw v1 | [Salesforce WikiText](https://huggingface.co/datasets/Salesforce/wikitext) / [archive](https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-2-raw-v1.zip) | CC BY-SA 4.0 |
| TinyStories V2 GPT-4 | [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), pinned at revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` | CDLA Sharing 1.0 |

WikiText-2 and WikiText-103 overlap. Do not merge both into a supposedly independent benchmark. TinyStories is a synthetic text dataset, not general web language coverage. Respect original licensing and attribution requirements if redistributing corpus data.
