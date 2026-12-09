# Does bounded online adaptation transfer to application documentation?

The [longer package-description probe](ARCHITECTURE.md#longer-package-descriptions-sustained-online-gain-with-periodic-resets)
used one packaging ecosystem. This follow-up keeps its fits, scoring and
byte budgets fixed, and moves evaluation to four new 32,768-byte streams
from installed project documentation: QGIS installation instructions, Vim
9.1 runtime release notes, Inkscape extension authoring docs and PRRTE CLI
reference. No bytes from these sources were fitted and no evaluation file
shares an exact contiguous 64-byte window with either fit. One shared 64-byte
window between QGIS and Inkscape does not cross from fit to evaluation.
The audit does not exclude shorter overlap or paraphrases.

## Results

A common frozen two-byte-context prior is paired with either 4,046 bytes
of additional frozen rows or a 4,096-byte online cache. Each stream starts
cold. The third arm clears only cache slots every 4,096 bytes, keeping the
two-byte context unchanged; the online arms use the same k=16 update after
prediction. All arms predict the identical ordered bytes. The scored bytes
include any newlines inserted between files, and the boundaries for the
periodic reset are not aligned to the source files.

| Stream | Fixed expansion BPB | Online carry BPB | Periodic reset BPB |
| --- | ---: | ---: | ---: |
| QGIS installation | 5.187878 | 4.560153 | 4.606919 |
| Vim release notes | 4.738113 | 4.378285 | 4.400270 |
| Inkscape authoring | 4.240690 | 3.790341 | 3.823945 |
| PRRTE CLI reference | 4.294256 | 3.955005 | 3.993297 |

Online carry cut whole-stream bits per byte by 0.339–0.628 in all four
streams. Both online arms beat fixed expansion in every one of the 16
disjoint stream-by-position bins. Clearing the cache seven times cost
0.022–0.047 BPB averaged over a whole stream, leaving 89–94% of the
carry result's lead. Most of the gain therefore survived short cache
lifetimes on these streams, while retaining learned counts still helped.
The first 4 KiB scores are identical between the two online arms by design.

This is a four-stream convenience sample of technical documentation
that includes code examples and markup. It tests a byte prediction prior,
not end-to-end recurrent modeling, general-domain transfer, throughput,
or peak memory. The payload match does not imply an RSS match.

## Reproduce

Use the existing pinned 32 KiB prose and Rust fit files, `fit` and
`fit_rust`, in `$d`. The two `git show` commands below require the
pinned revisions from the repository history.
The new probe rejects mismatched SHA-256 digests. The measured system had
QGIS 3.40.6, Inkscape 1.4, PRRTE 3.0.8 and a `vim91` doc directory; the
content hashes, not package version strings, identify the exact bytes.
The setup script reads already installed files; it makes no network requests.

```sh
d=$(mktemp -d)
git show 67fc790c4c22d65f6a3f1a0c170dfcd79c78215e:docs/ARCHITECTURE.md | head -c 32768 > "$d/fit"
git show fb7056f82229cc822afef9aa454b04752995ee44:src/frozen_probe.rs | head -c 32768 > "$d/fit_rust"
python3 - "$d" <<'PYFIX'
from pathlib import Path
import sys

share = Path("/usr/share")
root = Path(sys.argv[1])
sources = {
    "qgis-install": [share / "qgis/doc/INSTALL.md"],
    "vim-version9": [share / "vim/vim91/doc/version9.txt"],
    "inkscape-authors": sorted(
        (share / "inkscape/extensions/docs/authors").glob("*.rst")),
    "prrte-cli": sorted(
        (share / "prte/rst/prrte-rst-content").glob("cli-*.rst")),
}
for label, paths in sources.items():
    data = b"\n".join(p.read_bytes() for p in paths)[:32768]
    assert len(data) == 32768, label
    (root / ("native-" + label)).write_bytes(data)
PYFIX
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_native_prior_transfer -- --ignored --nocapture --test-threads=1
```

The 20 `NATIVE_TRANSFER` score rows reproduced exactly on a second run.
The 320 previous deterministic external rows and 1,286 earlier prior probe
rows were unchanged. The probe is opt-in and does not change production code.

## Matched control: one-byte versus two-byte cache keys

Does the previous gain require a two-byte key for the online updates,
or can a shorter key recover it by pooling more observations? Keep the
frozen two-byte prior, 128 direct-mapped slots, smoothing weight 16 and
last 28 observations per slot. Compare indexing the cache by the
preceding one or two bytes. Both arms predict before updating, start
cold on each stream, and learn only on the same positions where the
frozen two-byte prior has an eligible row. A hit means the slot already
has observations for the exact key, not that its prediction was correct.
The frozen expanded control is unchanged.

| Held-out stream | Fixed expansion BPB | One-byte key BPB | Two-byte key BPB |
| --- | ---: | ---: | ---: |
| QGIS installation | 5.187878 | 4.641281 | 4.560153 |
| Vim release notes | 4.738113 | 4.471140 | 4.378285 |
| Inkscape authoring | 4.240690 | 3.896477 | 3.790341 |
| PRRTE CLI reference | 4.294256 | 4.113916 | 3.955005 |
| charset-normalizer | 4.432978 | 4.278807 | 4.209299 |
| fonttools | 4.964676 | 4.608488 | 4.583085 |
| more-itertools | 2.967419 | 2.210497 | 2.221985 |
| pdfplumber | 4.474622 | 4.218658 | 4.156397 |
| pydantic | 5.278311 | 4.597638 | 4.513319 |
| pypdfium2 | 4.575467 | 4.463288 | 4.407679 |
| svgelements | 4.835164 | 4.503206 | 4.471017 |
| yarl | 5.024517 | 4.492555 | 4.581481 |

The one-byte key hit more often on all 12 streams and beat fixed
expansion on each. The two-byte key still predicted better on ten,
including all four application streams by 0.081–0.159 BPB. The one-byte
key won on more-itertools by 0.011 BPB and yarl by 0.089 BPB.
This separates hit frequency from prediction quality: more pooled
observations can help or blur a useful distinction. Shortening the key
also changes collision patterns and observation age, so the comparison
does not isolate why either key wins on an individual stream. The
one-byte arm is a control for the correction only, not a standalone
one-byte model. These are reused, hash-pinned streams and no new
generalization, speed, or production-model result is claimed.

Use the same local directory with the application files prepared above
and the eight [pinned package descriptions](ARCHITECTURE.md#longer-package-descriptions-sustained-online-gain-with-periodic-resets).
The 36 deterministic rows include the whole stream, first 4 KiB, and
last 28 KiB, with both exact-key hit counts. The 340 previous external
score/audit rows and 1,286 earlier rows reproduced unchanged.

```sh
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_online_context_order -- --ignored --nocapture --test-threads=1
```
