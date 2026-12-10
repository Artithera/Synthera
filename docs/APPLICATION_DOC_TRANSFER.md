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

## Did collisions account for the short-key wins?

Replay the same 12 streams with a direct slot for every possible
one-byte key and every admitted two-byte key. The short key indexes
its slot by the prior byte; the long key uses its existing row index.
Both direct arrays hold 256 slots (8,192 bytes), versus 128 slots
(4,096 bytes) in each hashed control. The smoothing rule, frozen
prior, chronological limit of 28 observations per key, eligibility
and predict-before-update order are unchanged. This is a collision
diagnostic, not a proposal at the original memory budget.

| Stream | One-byte: BPB saved by removing evictions | Two-byte: BPB saved by removing evictions | Direct two-byte lead over direct one-byte |
| --- | ---: | ---: | ---: |
| QGIS installation | 0.0059 | 0.3248 | 0.4000 |
| Vim release notes | 0.0584 | 0.3367 | 0.3711 |
| Inkscape authoring | 0.0100 | 0.2102 | 0.3064 |
| PRRTE CLI reference | 0.0289 | 0.3824 | 0.5123 |
| charset-normalizer | 0.0345 | 0.3141 | 0.3491 |
| fonttools | 0.0536 | 0.3148 | 0.2867 |
| more-itertools | 0.0001 | 0.4112 | 0.3997 |
| pdfplumber | 0.0015 | 0.3285 | 0.3892 |
| pydantic | 0.0927 | 0.3926 | 0.3842 |
| pypdfium2 | 0.0102 | 0.2955 | 0.3409 |
| svgelements | 0.0000 | 0.3087 | 0.3409 |
| yarl | 0.0300 | 0.5939 | 0.4750 |

Removing evictions improved the two-byte arm by 0.210–0.594 BPB
versus 0–0.093 for the one-byte arm. Direct two-byte keys won on all
12 streams, including both earlier exceptions. In yarl, direct
two-byte indexing cut loss from 4.5815 to 3.9876 BPB and restored
7,348 exact-key hits. Collision effects were not limited to
outright misses: across the streams, the bounded two-byte arm had
7,366–18,445 positions with fewer prior observations than its direct
counterpart. At positions with equal observation counts the test
requires exact agreement, and it checks that the differences on
the other positions account for the entire signed loss difference.

Within these streams the short-key exceptions did not survive
collision-free indexing. That does not make 8 KiB deployable at a 4 KiB
cap, or show that more memory would beat every alternative use of it.
A next matched-budget question is whether assigning 128 exact slots
only to the most frequent eligible rows in the frozen fits retains
enough of the benefit. That would trade away coverage rather than
letting unrelated keys evict one another. No new data, production
behavior, end-to-end loss or speed was measured.

Reuse the pinned input directory from the matched control. The 12
`COLLISION_REPLAY` rows repeat exactly; the 376 prior external and
1,286 older deterministic rows are unchanged.

```sh
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_online_collision_replay -- --ignored --nocapture --test-threads=1
```

## Dedicated slots under the same 4 KiB cap

The collision-free reference used twice the budget. This test reserves
128 collision-free slots for the frozen rows most frequent in the original
fit (ties use ascending context key). Selection is independent of all
held-out bytes. Each cache slot keeps 28 values, a length and a cursor.
The 256-byte row-to-slot table is included: 128 × 30 + 256 = 4,096
bytes, equal to 128 × 32 in the hashed control. The frozen prior is
shared. Build-time scratch and process memory are not part of those
sizes. For an eligible but unselected row the candidate predicts with
the frozen prior alone. For selected rows its probabilities and hit
flags match the 8 KiB collision-free reference exactly.

| Stream | Hashed 4 KiB BPB | Dedicated 4 KiB BPB | Direct 8 KiB BPB |
| --- | ---: | ---: | ---: |
| QGIS installation | 4.560153 | 4.480399 | 4.235335 |
| Vim release notes | 4.378285 | 4.228690 | 4.041610 |
| Inkscape authoring | 3.790341 | 3.736258 | 3.580102 |
| PRRTE CLI reference | 3.955005 | 3.784059 | 3.572654 |
| charset-normalizer | 4.209299 | 4.091588 | 3.895206 |
| fonttools | 4.583085 | 4.516978 | 4.268260 |
| more-itertools | 2.221985 | 2.183276 | 1.810751 |
| pdfplumber | 4.156397 | 4.080595 | 3.827928 |
| pydantic | 4.513319 | 4.775031 | 4.120705 |
| pypdfium2 | 4.407679 | 4.276747 | 4.112198 |
| svgelements | 4.471017 | 4.429690 | 4.162356 |
| yarl | 4.581481 | 4.387965 | 3.987553 |

Dedicated slots improved 11 of 12 streams by 0.039–0.194 BPB.
Pydantic worsened by 0.262 BPB. Its selected rows occurred at 65.7%
of eligible positions, compared with 73.8–85.9% on the other streams.
That lower coverage is consistent with a mismatch between the frozen
fit and the held-out document; this result does not establish a
coverage threshold for selecting a cache. The selected policy recovered
20.3% of the summed 8 KiB improvement across the 12 equally long
streams (counting the Pydantic loss), or 9.4–44.7% per winning stream.
This recovers some of the loss from collisions, not most of it.

The result does not justify replacing the hashed slots by default.
A useful next comparison is a budget-matched split between dedicated
slots and a small shared region for other eligible rows, with the split
fixed before scoring and tested on new documents. This test reuses the
pinned streams and does not measure speed, end-to-end loss or peak memory.

Reuse the same input directory. Twelve `STATIC_SLOT_TRANSFER` rows
reproduce exactly. The probe prints the three losses and counts of
eligible bytes, hash hits, selected bytes, dedicated hits and full
direct hits. The 388 previous external score/audit rows and 1,286 older
rows were unchanged.

```sh
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_online_static_slots -- --ignored --nocapture --test-threads=1
```

## One mixed allocation on fresh structured text

Compare a single predeclared split: reserve 64 collision-free slots for
the most frequent two-byte rows in the original fits and let all other
eligible rows share a 64-slot hashed cache. A 256-bit row mask and
population counts map dedicated rows to slots. The payload is
64 × 30 + 64 × 32 + 32 = 4,000 bytes, 96 bytes under the 4 KiB cap.
The two 4,096-byte controls and the 8,192-byte reference above are
unchanged. All use the same frozen prior, smoothing and 28-byte
per-key history limit. The probe requires bit-identical predictions
on the dedicated rows versus the full direct reference.

Test on the first 32,768 bytes of four newly selected installed sources:
a GDAL datum table, Unicode 15.1 NamesList, a GCC 14 libstdc++ header
and PGFPlots TeX macros. None shares an exact 64-byte window with
either fit or with the 12 documents in the preceding cohort. Hashes
pin the bytes used; no claims are made about shorter or near matches.

| Held-out source | Hashed 4 KiB BPB | Dedicated 4 KiB BPB | Mixed 4,000 B BPB | Direct 8 KiB BPB |
| --- | ---: | ---: | ---: | ---: |
| GDAL PCI datum | 6.465304 | 6.566265 | 6.435822 | 6.359814 |
| Unicode NamesList | 5.668270 | 5.885352 | 5.617315 | 5.418949 |
| libstdc++ vector | 4.511479 | 4.374280 | 4.364302 | 4.116843 |
| PGFPlots macros | 5.254336 | 5.401047 | 5.202974 | 4.927958 |

The mixed cache beat hashing by 0.029–0.147 BPB and dedicated slots
by 0.010–0.268 BPB on all four. Keeping shared slots avoided the losses
of the dedicated-only arm on both tables and the TeX macro file.
The mixed policy recovered 16–37% of the gap from hashing to the
8 KiB reference, not most of it. The 64/64 split was chosen before
scoring and is not claimed optimal. This is four structured sources,
not a broad text benchmark, and measures neither scoring cost nor
end-to-end model gains. Measure CPU cost on independent inputs before
considering a default change.

With the same two pinned fit files in `$d`, prepare the new inputs
from installed source files without downloading or repackaging them:

```sh
head -c 32768 /usr/share/gdal/pci_datum.txt > "$d/fresh-gdal-datum"
head -c 32768 /usr/share/unicode/NamesList.txt > "$d/fresh-unicode-names"
head -c 32768 /usr/include/c++/14/bits/stl_vector.h > "$d/fresh-libstdcpp-vector"
head -c 32768 /usr/share/texlive/texmf-dist/tex/generic/pgfplots/pgfplots.code.tex > "$d/fresh-pgfplots-macros"
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_online_mixed_slots -- --ignored --nocapture --test-threads=1
```

The four `MIXED_SLOT_TRANSFER` rows reproduced exactly. The preceding
400 external and 1,286 earlier deterministic rows were unchanged.

## CPU cost of the mixed cache

Score the hashed and mixed arms separately, using the same frozen
lookup, exact byte order and log-loss calculation. Each timed pass
starts with a cold cache. Inputs, the frozen fit and the mixed
membership mask are prepared outside the timer; cache initialization,
prediction, updating and loss accumulation are included. No direct
reference or instrumentation runs inside the timed loop, apart from
checking each pass against its own deterministic loss. The hashed
score also matches the existing audited scoring loop bit-for-bit.

Two runs pinned to logical CPU 0 of one AMD EPYC 9V74 cloud machine,
using release Rust 1.85.0. Each run used nine paired batches of 48
passes per arm per document; which arm ran first alternated each round.
The table reports the median of the nine paired mixed/hashed time
ratios separately for each run. Timings are not a portable test
assertion or end-to-end model speed measurement.

| Source | Mixed BPB reduction | Mixed time increase, run 1 | Run 2 |
| --- | ---: | ---: | ---: |
| GDAL PCI datum | 0.0295 | 4.4% | 8.7% |
| Unicode NamesList | 0.0510 | 9.9% | 8.4% |
| libstdc++ vector | 0.1472 | 12.8% | 13.1% |
| PGFPlots macros | 0.0514 | 6.8% | 5.7% |
| QGIS installation | 0.0828 | 11.0% | 12.1% |
| Vim release notes | 0.0999 | 18.5% | 10.2% |
| Inkscape authoring | 0.0566 | 8.8% | 11.5% |
| PRRTE CLI reference | 0.1469 | 16.6% | 15.5% |

The mixed arm improved loss on all eight pinned inputs but took
4.4–18.5% longer by the paired medians. Both runs showed the same
direction on every input; the magnitude varied, particularly on Vim.
These are byte-prior scoring costs on a single CPU, not inference
throughput, actual process memory, or a reason to switch defaults.
The four structured scores match the preceding untimed probe.

With both sets of pinned inputs in the same directory:

```sh
taskset -c 0 env SYNTHERA_HORIZON_DIR="$d" \
  cargo test --release --locked --lib heldout_external_online_mixed_timing \
  -- --ignored --nocapture --test-threads=1
```

Adjust the pinned logical CPU for the environment. Eight score rows
reproduced exactly; 404 earlier external and 1,286 earlier deterministic
probe rows were unchanged. No production code was changed.

## An ASCII-heavy fit limits transfer to localized messages

Does the same mixed allocation help when the input script changes?
We kept the two frozen fits, 256 candidate rows, row eligibility,
16-count smoothing, 28 observations per slot and allocation fixed.
Four new cold 32 KiB streams were extracted from installed Inkscape 1.4
message catalogs. All four catalogs use a common sorted list of source
message IDs and contain translated values only; the byte cutoff means
they need not contain the same number of messages. No evaluation file
shares a 64-byte window with either fit or with any of the previous
external inputs checked. The translation streams are not independent:
they share upstream messages, and some share exact 64-byte windows.

| Locale | Non-ASCII bytes | Eligible predictions | 4 KiB hashed BPB | 4000 B mixed BPB | 8 KiB direct BPB |
| --- | ---: | ---: | ---: | ---: | ---: |
| German | 3.4% | 51.8% | 5.539336 | 5.293645 | 5.061471 |
| Spanish | 3.3% | 63.3% | 4.948891 | 4.774012 | 4.548281 |
| Russian | 79.1% | 2.3% | 13.703576 | 13.694168 | 13.692974 |
| Japanese | 80.8% | 2.7% | 14.124555 | 14.130154 | 14.114717 |

Mixed lowered loss by 0.246 and 0.175 BPB on German and Spanish,
by just 0.009 on Russian, and raised it by 0.006 on Japanese.
Even eliminating collisions with fully dedicated 8 KiB storage only
lowered hashed loss by about 0.011 and 0.010 BPB on Russian and Japanese.
Every arm uses the same frozen prediction outside the eligible set.
Changing the storage allocation alone cannot adapt those excluded
predictions. This is a boundary of this fitted row set on these byte
streams, not a proof that script alone causes the result or that the
online estimator cannot adapt to those languages. Next, separate
row eligibility from cache collisions under fixed predict-then-update
rules, without fitting on evaluation. No production default changed;
this comparison did not measure speed or process memory.

### Reproduce the localized-message transfer probe

Use the same SHA-pinned `fit` and `fit_rust` files in `$d` as above.
This recipe only reads previously installed catalogs. Their SHA-256
digests are listed so catalog revisions are not conflated:

| Locale | SHA-256 of `/usr/share/locale/<locale>/LC_MESSAGES/inkscape.mo` |
| --- | --- |
| de | `84beed8589880fcff8d1b9188915f9c3a4385e9ac78a5adb2d2134bad2ee38db` |
| es | `789db08b7ba3d51bbf35dd9fd31dce376b83c5e54908ffebdc5c8906778ae9e6` |
| ru | `2e357c4429e62d4ab4ad94348e73d739608ab7b515e821b58e5ebce305a1e181` |
| ja | `79c3e976e147b5c9c34bdacf2e01a7adf3e4047341f920a237d90d6c6908923c` |

```sh
python3 - "$d" <<'PYFIX'
from gettext import GNUTranslations
from pathlib import Path
import sys

out = Path(sys.argv[1])
catalogs = {}
for locale in ("de", "es", "ru", "ja"):
    with Path(f"/usr/share/locale/{locale}/LC_MESSAGES/inkscape.mo").open("rb") as f:
        catalogs[locale] = GNUTranslations(f)._catalog
common = set.intersection(*(set(c) for c in catalogs.values()))
keys = sorted(k for k in common
              if isinstance(k, str) and k and "\x04" not in k and "\n" not in k
              and not k.startswith("translator-")
              and all(c[k] and "\n" not in c[k] and c[k] != k
                      for c in catalogs.values()))
assert len(keys) == 8270
for locale, c in catalogs.items():
    data = "\n".join(c[k] for k in keys).encode("utf-8")[:32768]
    (out / f"locale-{locale}").write_bytes(data)
PYFIX
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_online_locale_transfer -- --ignored --nocapture --test-threads=1
```

The probe hashes the exact scored bytes. It is a byte test, so a cutoff
may split an encoded character. Four output rows reproduced exactly in
two runs of Rust 1.85.0.

## Open the online gate without adding cache memory

The previous comparison left the frozen eligibility rule in place. Here
both online arms are 128 one-way hashed slots (4096 bytes each), with the
same frozen probabilities, hash, exact keys, 28-byte histories and
16-count smoothing. The gated arm predicts and updates only on eligible
frozen rows; the open arm predicts then updates for every available
two-byte history, including those not in the fit. Misses still use the
identical frozen prediction. No evaluation text is used to fit rows or
select this rule. Each arm starts cold for each file.

The Inkscape streams above are a follow-up, not fresh confirmation.
The four GTK message streams are new. The test checks the gated arm
against the previous scorer bit-for-bit and partitions the open arm's
loss change according to the old gate.

| Catalog / locale | Frozen BPB | Gated 4 KiB | Open 4 KiB | Gain on newly eligible positions | Gain on previously eligible positions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inkscape de | 6.2573 | 5.5393 | 5.1144 | +0.6646 | −0.2396 |
| Inkscape es | 5.6786 | 4.9489 | 4.5161 | +0.6648 | −0.2320 |
| Inkscape ru | 13.9145 | 13.7036 | 7.7286 | +6.0909 | −0.1159 |
| Inkscape ja | 14.2585 | 14.1246 | 9.7110 | +4.4907 | −0.0771 |
| GTK de | 5.9404 | 5.3189 | 5.0616 | +0.4084 | −0.1511 |
| GTK es | 5.5569 | 4.8350 | 4.6483 | +0.3859 | −0.1993 |
| GTK ru | 14.6391 | 14.5894 | 8.0035 | +6.6120 | −0.0261 |
| GTK ja | 14.9137 | 14.8372 | 10.5278 | +4.3596 | −0.0502 |

The gain columns use the **whole stream** byte count as denominator and
sum to gated minus open BPB (up to rounding). Opening eligibility helped
all eight, by 0.187–0.433 BPB on German/Spanish and 4.309–6.586 on
Russian/Japanese. GTK's old gate admitted 0.9% and 1.5% of positions in
Russian and Japanese; the open cache found previous observations for
11,469 and 8,900 formerly excluded predictions, respectively. Performance
on originally eligible bytes fell in all eight: new keys share buckets
with the old keys. The result establishes a cost of the gate in these
streams, not a script effect, a general multilingual performance claim,
or a finding about the mixed topology. Throughput was not measured.
The next control is to protect originally eligible keys at the same
total memory and quantify the lost capacity for new keys. Production
defaults were not changed.

### Reproduce with GTK messages

Keep the Inkscape inputs and both pinned fits in `$d`. Apply the same
local catalog extraction as above to `gtk30.mo` instead of `inkscape.mo`:
the common key count must be 723; take 16,384 bytes and name the files
`gtk-de`, `gtk-es`, `gtk-ru` and `gtk-ja`. No new input shares a 64-byte
window with either fit or the previously scored external files, or with
another new file. This is an exact-passage check, not a check for
semantic overlap across translations or projects.

| Locale | SHA-256 of `/usr/share/locale/<locale>/LC_MESSAGES/gtk30.mo` |
| --- | --- |
| de | `f350a66e4faa873899da1a8f0ba62b754bf41c1ccfd4c05123d4127514a351df` |
| es | `28f6f78f379d0fa3303dcb8479327e634d3c7cfd59acebfe41e12783485857dd` |
| ru | `b3e9ef1ca040de6640b6cfdee6f02cec56a9cf9b39e0c6701787c816bffc76ac` |
| ja | `4749ddb1cd44b556f12bbf296de251b80122a06d58f4a0dd712da17406b25eab` |

```sh
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_online_locale_open_gate -- --ignored --nocapture --test-threads=1
```

All eight output rows agreed in two Rust 1.85.0 runs.

## Strict protection preserves old scores but gives up part of the gain

A third 4096-byte arm allows every two-byte key until an originally
eligible key occupies its slot. Eligible keys can replace any resident
as before. A formerly excluded key cannot replace an eligible resident;
on a rejected miss it uses the unchanged frozen probability and skips
the update. The same slot key and frozen eligibility lookup do the work:
no extra cache metadata, reserved slots or fit changes. The test asserts
bit-identical predictions with the gated arm at every eligible position.
No timing or process memory claim is made about the extra lookup.

The four Blender message excerpts are a fresh check, alongside the
eight previously used streams. Each arm starts cold; the probe reports
BPB, rejected admissions and occupied eligible slots at stream end.

| Catalog / locale | Gated BPB | Open BPB | Protected BPB | Rejected admissions | End slots held by eligible keys (of 128) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blender de | 5.2076 | 4.8057 | 5.0842 | 5289 | 103 |
| Blender es | 4.3556 | 4.1655 | 4.2556 | 3775 | 104 |
| Blender ja | 15.2674 | 8.5370 | 9.4768 | 2304 | 29 |
| Blender ru | 14.6205 | 7.4612 | 8.7184 | 2618 | 29 |
| GTK de | 5.3189 | 5.0616 | 5.1848 | 4773 | 100 |
| GTK es | 4.8350 | 4.6483 | 4.7267 | 3992 | 101 |
| GTK ja | 14.8372 | 10.5278 | 11.9120 | 5671 | 66 |
| GTK ru | 14.5894 | 8.0035 | 9.1832 | 3436 | 50 |
| Inkscape de | 5.5393 | 5.1144 | 5.3224 | 12179 | 106 |
| Inkscape es | 4.9489 | 4.5161 | 4.7179 | 9780 | 105 |
| Inkscape ja | 14.1246 | 9.7110 | 11.6304 | 14804 | 75 |
| Inkscape ru | 13.7036 | 7.7286 | 9.8652 | 11692 | 55 |

Strict protection improved over gating on all 12 streams, but open
admission beat strict protection on all 12. On fresh Blender inputs,
strict protection kept about 31% and 53% of the open gain in German
and Spanish, versus 86% and 82% in Japanese and Russian. German and
Spanish ended with 103–104 slots occupied by eligible keys; both
other samples ended with 29. The missed opportunities depend on which
keys the stream visits and how they collide, not on locale alone.
A permanent preference removes interference with fitted keys but
lets those keys hold slots even when their observations age, so it
is not a free improvement over open admission. Next: a predeclared,
bounded recency control that can let protected slots expire. No
production code was changed.

### Reproduce with Blender messages

Keep all inputs from the two preceding probes. Repeat the same offline
catalog extraction with `blender.mo`, 10,495 common single-line keys,
a 16,384-byte cutoff and `blender-{de,es,ja,ru}` filenames. The new
inputs share no exact 64-byte window with either fit, earlier external
files, or one another. Translations of the same source are related
and are not independent language samples.

| Locale | SHA-256 of `/usr/share/locale/<locale>/LC_MESSAGES/blender.mo` |
| --- | --- |
| de | `ee35eb1ebac9a02ebc14ef8bf6e19aa50e240fa7590c2fb2be651b2ed452bdf9` |
| es | `a249ca9ffd93c45ed6da8f090e4e22d9a56e8a3a22db4da1bd32e6d1ddafe35a` |
| ja | `c4abcac0b5cc4c91fb33cd6e29cd50c836e89ed626ac1e1c2165c93b8953c68d` |
| ru | `f3a52f53141564d7723a04e686c6acd3a1b79f3f7cb4ef855d7bba550cceae03` |

```sh
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_online_locale_protected_gate -- --ignored --nocapture --test-threads=1
```

Twelve output rows reproduced exactly in two Rust 1.85.0 runs.

## Expiring protection recovers most of the lost gain, not a new default

This test protects eligible residents only until the next fixed
512-byte boundary. An eligible observation grants protection again;
a boundary clears just a high bit in each slot's observation count,
not the key, count, ring position or contents. An eligible key can
always replace a resident. A formerly excluded key can replace any
unprotected resident, using the unchanged frozen fallback on misses.
The rule was fixed before scoring. All arms keep 128 one-way slots,
a 4096-byte payload, a 28-byte history and the same hash and smoothing.
The sweep adds work, so this is not a speed measurement.

The four new GIMP message excerpts are a fresh check alongside the
12 preceding samples. Gains below are relative to open admission,
use the whole-stream byte count as denominator, and are partitioned
by whether a prediction passed the original frozen gate.

| Catalog / locale | Open BPB | Strict BPB | Expiring BPB | Gain on originally eligible | Gain on originally excluded |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blender de | 4.8057 | 5.0842 | 4.8322 | +0.1027 | -0.1292 |
| Blender es | 4.1655 | 4.2556 | 4.1523 | +0.1236 | -0.1105 |
| Blender ja | 8.5370 | 9.4768 | 8.5364 | +0.0042 | -0.0036 |
| Blender ru | 7.4612 | 8.7184 | 7.5000 | +0.0150 | -0.0538 |
| GIMP de | 4.6900 | 4.8723 | 4.6700 | +0.1022 | -0.0821 |
| GIMP es | 4.2695 | 4.3350 | 4.2626 | +0.1098 | -0.1029 |
| GIMP ja | 9.7529 | 11.1419 | 9.7556 | +0.0612 | -0.0639 |
| GIMP ru | 7.5918 | 8.5718 | 7.6050 | +0.0170 | -0.0302 |
| GTK de | 5.0616 | 5.1848 | 5.0782 | +0.0869 | -0.1035 |
| GTK es | 4.6483 | 4.7267 | 4.6639 | +0.1115 | -0.1272 |
| GTK ja | 10.5278 | 11.9120 | 10.5847 | +0.0167 | -0.0736 |
| GTK ru | 8.0035 | 9.1832 | 8.0681 | +0.0073 | -0.0719 |
| Inkscape de | 5.1144 | 5.3224 | 5.1178 | +0.1416 | -0.1449 |
| Inkscape es | 4.5161 | 4.7179 | 4.5709 | +0.1371 | -0.1920 |
| Inkscape ja | 9.7110 | 11.6304 | 9.7619 | +0.0392 | -0.0902 |
| Inkscape ru | 7.7286 | 9.8652 | 7.7377 | +0.0473 | -0.0564 |

Expiring protection improved prediction loss over strict protection
on all 16 streams and brought every result within 0.065 BPB of open
admission. It helped originally eligible positions on all 16, but
hurt originally excluded positions on all 16. Overall it beat open
admission on only four, by at most 0.0201 BPB. That includes German
and Spanish in the fresh GIMP catalog but not Russian or Japanese.
This bounded time preference reduces, but does not eliminate, the
tradeoff. It does not justify a new default or tuning the epoch on
these samples; next compare unrestricted learning on independently
sourced non-catalog text or under a controlled, chronological domain
shift. Nothing in production changed.

### Reproduce with GIMP messages

Keep all previous pinned inputs. Use the same offline extraction
for `gimp30.mo`, 2,340 common single-line keys, and 16,384-byte
excerpts named `gimp-{de,es,ja,ru}`. No new input shares a 64-byte
window with either fit, prior external inputs or another new input.
This does not exclude shorter or semantic overlap.

| Locale | SHA-256 of `/usr/share/locale/<locale>/LC_MESSAGES/gimp30.mo` |
| --- | --- |
| de | `7c1e77e015a2c12f39b42f41e926cd027e1e0e6cf65fa6cec6f541540ba328b1` |
| es | `a0884812dedf7857e911e29f9f498efddbf47336d86fe155720b825664a1c5d0` |
| ja | `86b39c014aec2512531be62a52bc0249afedda119b7b040c672b3c0f3b5f1e99` |
| ru | `472d1160727b4b0ec25126698457a805509919b4cd0188e7fadeef802e47d9e6` |

```sh
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_online_locale_expiring_gate -- --ignored --nocapture --test-threads=1
```

All 16 score rows reproduced in two Rust 1.85.0 runs.

## Open admission also helps on four non-catalog streams

This checks whether the effect survives outside translated message
catalogs. Four fresh, mostly ASCII inputs cover prose with POD
markup, HTML API documentation, Tcl source and geographic time-zone
tabular data. They use the same frozen probabilities and two-byte
history, one-way hash, 128 slots of 32 bytes, 28 observations and
16-count smoothing. The only difference between the online arms is
whether an observation must pass the frozen row gate. Both caches
start empty and predict before updating. No speed comparison was run.

| Stream | Frozen BPB | Gated BPB | Open BPB | Old gate coverage | Gain on originally excluded | Gain on originally eligible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Perl POD | 4.5253 | 4.1317 | 4.0449 | 70.3% | +0.2051 | −0.1183 |
| libpsl HTML | 6.0260 | 5.1536 | 4.5866 | 43.1% | +0.9397 | −0.3728 |
| Tcl clock source | 5.7152 | 4.5007 | 3.9617 | 59.4% | +0.6787 | −0.1398 |
| tz database | 7.0895 | 6.5760 | 6.3326 | 36.8% | +0.4818 | −0.2384 |

Gains are divided by all stream bytes, not the number of bytes in
each class. The open cache won on all four, by 0.087–0.567 BPB, even
though previously eligible predictions lost ground on every stream.
The ordering of gains does not match the ordering of old gate
coverage: the time-zone table has the lowest coverage, but not the
largest gain. These are four offline technical excerpts, not
general prose, independent evidence for multilingual behavior or
end-to-end model results. A next step is a matched chronological
test that measures how much a preceding domain helps or hurts the
same target bytes. Production is unchanged.

### Reproduce the non-catalog check

Keep the two SHA-pinned fit files described above. Copy the first
16,384 raw bytes, without rendering or normalization, from each
already installed file to its named input in `$d`:

| Input | Installed source |
| --- | --- |
| `plain-perl-pod` | `/usr/share/perl/5.40.1/Pod/Simple/Subclassing.pod` |
| `plain-libpsl-html` | `/usr/share/gtk-doc/html/libpsl/libpsl-Public-Suffix-List-functions.html` |
| `plain-tcl-clock` | `/usr/share/tcltk/tcl8.6/clock.tcl` |
| `plain-tz-table` | `/usr/share/zoneinfo/zone1970.tab` |

The probe verifies each exact input digest and no new stream shares
any exact contiguous 64-byte window with either fit. The four new
inputs do not share such windows with one another. The Tcl input
has four matching 64-byte windows counted across three earlier
evaluation files; these are not fit-to-evaluation overlaps.

```sh
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_online_noncatalog_open_gate -- --ignored --nocapture --test-threads=1
```

All four score rows reproduced in two Rust 1.85.0 runs.

## Keep cache state for a continuation, not necessarily a new source

The open 4 KiB cache learns on every available two-byte history.
Does a warm cache still help when the preceding source changes?
This is a matched comparison on eight **previously used** 16 KiB
excerpts: the four GIMP catalogs and the four non-catalog files.
For each target, score its second 8 KiB after warming the cache on
the first 8 KiB of each of the eight sources, or after starting from
an empty cache. All nine arms seed the two-byte history with the
target's own first two bytes, which are unscored and do not update
the cache. This isolates carried counts from any change in the
incoming context. Fits, hash, 28-item histories, smoothing and
prediction-before-update remain fixed.

| Same-source target | First 256 scored bytes | Remaining 7,934 bytes | All 8,190 bytes |
| --- | ---: | ---: | ---: |
| gimp-de | -0.23992 | -0.01364 | -0.02072 |
| gimp-es | -0.13880 | -0.01520 | -0.01907 |
| gimp-ja | -2.65338 | -0.03706 | -0.11884 |
| gimp-ru | -3.69463 | -0.09589 | -0.20838 |
| plain-libpsl-html | -1.17274 | -0.03134 | -0.06702 |
| plain-perl-pod | -0.20420 | -0.00730 | -0.01346 |
| plain-tcl-clock | +0.02914 | -0.00033 | +0.00059 |
| plain-tz-table | -0.27354 | -0.00439 | -0.01280 |

Values are warm minus cold BPB, so negative is better. Same-source
carry helped seven of eight whole targets (median 0.020 BPB gain),
and most of the benefit per byte was near the start. Carrying from a
different source raised whole-target loss in 45 of 56 ordered pairs,
lowered it in two and tied to nine decimal places in nine. The median
penalty was 0.00015 BPB and the largest 0.00831 BPB. For the first
256 scored bytes, mismatched carry ranged from a gain of 0.0367 BPB
to a penalty of 0.0709 BPB. In the 32 pairs crossing between the two
source groups (GIMP catalogs and non-catalog), carry raised loss in
24 and tied in eight. The pairs reuse targets and prefixes: counts
describe the test grid, not independent evidence or a population
effect.

This supports preserving learned counts for a known continuation
on these samples. When a source boundary is known, resetting avoids
the measured small carry penalty on most mismatched pairs, but the
benchmark does not validate an automatic boundary detector, a reset
default, a reward from full-model training or an optimal memory size.
A useful next test is an independently held-out recurring-source
sequence in which resets can also discard still-useful observations.
No production code changed.

### Reproduce the matched carry probe

Use the same pinned GIMP and non-catalog inputs and both fits
described above. All 64 ordered warm/cold comparison rows matched
in two Rust 1.85.0 runs.

```sh
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_online_open_carry -- --ignored --nocapture --test-threads=1
```

## Fixed source partitions trade early recovery for capacity

Does keeping a small cache for each known source help when two
sources take turns? For each unordered pair in a four-source cohort,
test both starting orders. Alternate successive 4 KiB chunks,
using four chronological chunks per source. Score every arm on
the same 4,094 bytes of each chunk, with the leading two bytes
used only to seed history, not to update the cache.

* **Shared:** one 128-slot open cache carries across all chunks.
* **Partitioned:** two 64-slot caches carry only within their known
  source. Together they occupy the same 4,096 bytes as shared.
* **Cold 128:** clear 128 slots before each chunk.
* **Cold 64:** clear 64 slots before each chunk. This smaller
  diagnostic control separates same-source carry from the cost of
  reducing capacity. It is not an equal-budget competitor.

All arms use the same frozen predictors, table index hash (top
seven or six bits according to capacity), smoothing strength and
prediction-before-update. The four prior non-catalog sources are
a reuse set; four newly pinned inputs are a held-out check. No
parameters were chosen from their scores. The first encounter
with each source is excluded from the return-only summary. Each
cohort has 72 return rows; pairs, chunk orders and sources are
reused so the rows are not independent observations.

| Return-only contrast (first minus second) | Reused: median Δ BPB (wins / 72) | New: median Δ BPB (wins / 72) |
| --- | ---: | ---: |
| Partitioned vs. shared, entire chunk | +0.40083 (0) | +0.27730 (0) |
| Partitioned vs. cold 128, entire chunk | +0.39584 (0) | +0.27525 (0) |
| Partitioned vs. cold 64, entire chunk | −0.01051 (66) | −0.01512 (72) |
| Partitioned vs. shared, first 256 scored bytes | −0.04941 (49) | −0.09599 (58) |
| Partitioned vs. cold 128, first 256 scored bytes | −0.05174 (48) | −0.10005 (54) |
| Shared vs. cold 128, entire chunk | +0.00128 (18) | +0.00155 (23) |

A win is a lower BPB. Same-source carry still helps at 64 slots,
especially near the switch, but does not offset the capacity
penalty. Splitting increased full-chunk loss on all 144 returns
versus either 128-slot arm; against shared the penalty ranged from
0.097 to 0.984 BPB. Shared and cold 128 were much closer. This
supports a tradeoff between the first bytes and the whole chunk
for these technical excerpts, not a general boundary rule.
The test does not infer source identity, measure throughput, or
change production. A controlled follow-up could reserve a small
portion of slots for returning sources rather than splitting the
budget evenly, with independent inputs to avoid tuning to this grid.

### Reproduce the recurring-source check

Use the pinned fit and non-catalog inputs above. Add the first
16,384 raw bytes of each installed file, without normalization:

| Input | Installed source |
| --- | --- |
| `recurring-gpl` | `/usr/share/common-licenses/GPL-3` |
| `recurring-openssl` | `/usr/include/openssl/ssl.h` |
| `recurring-tk-text` | `/usr/share/tcltk/tk8.6/text.tcl` |
| `recurring-xkb` | `/usr/share/X11/xkb/symbols/us` |

The new inputs share no exact 64-byte windows with one another
or with either fit. The probe checks the pinned digests. Two
Rust 1.85.0 runs matched all 192 rows, including first encounters.
The 512 prior deterministic external score rows were unchanged.

```sh
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_online_source_partition -- --ignored --nocapture --test-threads=1
```

## A tiny source reserve rarely changes a prediction

Does a small reserve recover some useful history without giving up
half the shared cache? Repeat the alternating 4 KiB-chunk test on
four newly pinned technical samples. Use both starting orders for
each pair, four chunks per source, and the first two bytes of each
chunk only as initial context. The shared and cold reference arms
still use 128 slots. The reserve arm uses 112 shared slots plus
eight slots for each of two known sources, 4,096 bytes total,
exclusive of the externally supplied source identity.

On every byte, both the active reserve and the shared cache update
after prediction. A reserve prediction is used only when the shared
cache misses and that reserve holds the exact key. Shared-only
scores for the same 112 slots are tracked in the same replay,
isolating the contribution of reserve predictions without a
separate run. A multiply-high range reduction uses the same
multiplicative hash for the resized tables and reduces to the
original high-bit mapping for powers of two. The starts of
each source are excluded, leaving 72 paired return rows. They
reuse source chunks and are not independent observations.

| Return-only comparison | First 256 bytes: wins / 72 | Full chunk: wins / 72 |
| --- | ---: | ---: |
| Reserve vs. shared 128 | 26 | 36 |
| Reserve vs. cold 128 | 32 | 36 |
| Reserve vs. shared 112 (same mapping) | 6 | 6 |

Compared with shared 112, the reserve changed only 27 predictions
across the 18,432 scored bytes at the starts of returning chunks
(0.15%), and none after the first 256 bytes. It improved six
returns, worsened nine and left 57 unchanged. The largest whole
return gain attributable to the reserve was 0.000614 BPB.
The 112-slot shared cache by itself won 36 full chunks against
shared 128, as did the reserve arm. The apparent successes were
not a reserve effect: for instance, shared 112 alone improved
the ISO table on all 18 returns. Its smaller table also remaps
keys to different buckets, so this is not evidence that fewer
slots generally help. An informative follow-up would hold capacity
fixed and replay multiple prespecified hash mappings on fresh data.
No production changes, throughput claim or automatic source
detection are implied.

### Reproduce the tiny reserve probe

Use the two pinned fits described above, and add the first 16,384
bytes of each installed input unchanged:

| Input | Installed source |
| --- | --- |
| `reserve-bigint` | `/usr/share/perl/5.40.1/Math/BigInt.pm` |
| `reserve-dis` | `/usr/lib/python3.13/dis.py` |
| `reserve-iso` | `/usr/share/iso-codes/json/iso_3166-1.json` |
| `reserve-jquery` | `/usr/share/javascript/jquery/jquery.js` |

These four files share no exact 64-byte windows with each other,
either fit, or the cached prior external inputs. The probe verifies
their digests. Two Rust 1.85.0 runs matched all 96 rows, and all
704 prior deterministic external comparison rows remained unchanged.

```sh
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_online_source_reserve -- --ignored --nocapture --test-threads=1
```

## Cache capacity cannot be read independently of bucket layout

In the source-reserve replay, the 112-slot shared component
occasionally beat 128 slots even without a reserve. Does that hold
when the bucket map changes? Start cold on each of four newly
pinned 16 KiB streams and cross 112 or 128 active direct-mapped
slots with four fixed odd multipliers: `0x9e3779b1`,
`0x85ebca6b`, `0xc2b2ae35` and `0x27d4eb2f`. For each key,
multiply with 32-bit wrapping, then reduce to the slot count by
multiplying in 64 bits and taking the upper 32 bits. The first
multiplier at 128 slots reproduces the existing open-cache scores
bit for bit. The other maps are controls, not fitted choices.

The arms share exact two-byte keys, frozen priors, 28 observations
per slot, K=16 smoothing and prediction before update. The first
two bytes seed context and are not scored. This continuous-stream
test removes switching and the reserve; it does not independently
change the number of buckets while holding their assignments fixed.
The 112-slot condition uses 3,584 bytes of active slot payload
versus 4,096 bytes for 128 slots; this is not a peak-RAM measurement.

| Held-out stream | 112 minus 128 BPB (maps 0, 1, 2, 3) | Span across maps at 128 slots |
| --- | --- | ---: |
| CPAN Perl source | +0.0125, +0.0420, +0.0159, +0.0245 | 0.0626 |
| Python inspect source | +0.0314, +0.0335, +0.0305, +0.0019 | 0.0777 |
| ISO 639-3 JSON | −0.2669, +0.1130, −0.0405, +0.0641 | 0.6321 |
| Linux input-event header | −0.0351, +0.2684, +0.0971, +0.1725 | 0.4888 |

Positive deltas favor 128 slots. The larger cache won 13 of 16
paired comparisons. Both cases where the reference map favored
112 slots flipped on other maps. The span at 128 alone exceeded
the largest same-multiplier size effect for every stream. Hit
count favored the same capacity as BPB in all 16 comparisons;
this is descriptive, not proof that hit count determines log loss.
Across these inputs, apparent advantages from shrinking one
particular bucket table are not generally robust. No map is
selected from held-out scores; the best map differed by stream.
There is no default change, throughput measurement or claim about
other text domains. Further tests of replacement or mapping should
use multiple prespecified layouts rather than one favorable map.

### Reproduce the capacity and map comparison

Use the two pinned fits above and copy the first 16,384 raw bytes
of each installed file without normalization:

| Input | Installed source |
| --- | --- |
| `hash-cpan` | `/usr/share/perl/5.40.1/CPAN.pm` |
| `hash-inspect` | `/usr/lib/python3.13/inspect.py` |
| `hash-iso639` | `/usr/share/iso-codes/json/iso_639-3.json` |
| `hash-linux-input` | `/usr/include/linux/input-event-codes.h` |

The four exact digests are pinned; there are no exact 64-byte
windows shared with each other or the cached prior fit and
evaluation inputs. Two Rust 1.85.0 runs matched all 32 rows.
The 800 prior deterministic external rows were unchanged.

```sh
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_online_hash_capacity -- --ignored --nocapture --test-threads=1
```

## Two-way buckets at the same 4 KiB budget

Changing the bucket map previously moved loss more than changing
slot count. Can two-way buckets reduce that sensitivity without
adding memory? Test the same four prespecified multipliers on four
newly pinned technical streams. Compare 128 buckets of one slot
with 64 buckets of two slots, both holding 128 active slots
(4,096 bytes). The upper six bits of the hash pick the two-way
bucket, pairing adjacent single-slot buckets from the upper seven
bits. Exact hits move to the front, so the second slot is the
least recently used one and is replaced on misses. Both arms use
the same frozen priors, 28 retained observations, K=16 smoothing,
two unscored seed bytes and prediction before update.

| Held-out stream | Two-way minus one-way BPB, four maps | One-way map span | Two-way map span |
| --- | --- | ---: | ---: |
| Python argparse | −0.1047, −0.0754, −0.0790, −0.0880 | 0.0230 | 0.0259 |
| MIME XML | −0.4329, −0.4335, −0.4185, −0.7322 | 0.3835 | 0.2339 |
| Perl Test::More | −0.0737, −0.0821, −0.0587, −0.1028 | 0.0376 | 0.0366 |
| Time-zone rules | −0.3233, −0.8600, −0.8271, −0.1270 | 0.5325 | 0.3149 |

Two-way buckets reduced full-stream loss on all 16 pairings by
0.059–0.860 BPB. They narrowed the spread across maps substantially
on MIME XML and time-zone rules, barely changed it on Perl and
widened it slightly on Python. They made 500–2,767 fewer replacements
of keys from full buckets and scored more exact hits in every
pairing. In the first 256 scored bytes, the loss increased in
two pairings, so the full-stream benefit does not imply an early
benefit every time. The four maps reuse each stream and are not
independent samples.

This is a matched slot-payload result on offline technical
excerpts, not evidence of faster scoring, better general language
modeling or a universal reduction in map sensitivity. A useful
follow-up is CPU scoring time with identical loss outputs, because
a second key check and recency swap can cost more even at the
same payload. No production default changed.

### Reproduce the two-way map check

Use the pinned fits above and copy the first 16,384 raw bytes
from each installed file without normalization:

| Input | Installed source |
| --- | --- |
| `ways-argparse` | `/usr/lib/python3.13/argparse.py` |
| `ways-mime` | `/usr/share/mime/packages/freedesktop.org.xml` |
| `ways-perltest` | `/usr/share/perl/5.40.1/Test/More.pm` |
| `ways-tzrules` | `/usr/share/zoneinfo/tzdata.zi` |

The probe verifies the exact digests. No exact 64-byte windows
were shared among the new inputs or with cached fit or earlier
evaluation inputs. Two Rust 1.85.0 replays matched all 16 score
rows. The 832 earlier deterministic external rows were unchanged.

```sh
SYNTHERA_HORIZON_DIR="$d" cargo test --release --locked --lib \
  heldout_external_online_hash_ways -- --ignored --nocapture --test-threads=1
```

## CPU cost of the second slot

Time the one-way and two-way open scorers on the same four pinned
excerpts from the comparison above. Use the original map (0)
and the third prespecified map (2), 128 slots of 32 bytes each,
and the same frozen prior, hash, exact matching, smoothing, and
recency rule. The timing kernel omits counts of hits and evictions;
its two loss sums must exactly match the instrumented scorer before
timing. Each pass begins with an empty cache, and every timed
pass checks the score. Time includes cache reset, scoring and
updates; it excludes reading the input and fitting. The denominator
is 16,382 scored bytes per pass.

Use release Rust 1.85.0 on one pinned logical CPU (CPU 0 of an
AMD EPYC 9V74, Linux cloud). Run two sequential trials; each uses
eight alternating-order paired batches of 32 passes per arm for
every excerpt and map. The median of pairwise two-way / one-way
times is the reported ratio. This measures host-specific
sequential scoring time, not whole-model throughput.

| Held-out excerpt / map | BPB improvement | Trial 1 time ratio | Trial 2 time ratio |
| --- | ---: | ---: | ---: |
| MIME XML / 0 | 0.4329 | 1.116 | 1.140 |
| MIME XML / 2 | 0.4185 | 1.121 | 1.175 |
| Time-zone rules / 0 | 0.3233 | 1.093 | 1.100 |
| Time-zone rules / 2 | 0.8271 | 1.139 | 1.142 |
| Python argparse / 0 | 0.1047 | 1.126 | 1.088 |
| Python argparse / 2 | 0.0790 | 1.081 | 1.067 |
| Perl Test::More / 0 | 0.0737 | 1.093 | 1.144 |
| Perl Test::More / 2 | 0.0587 | 1.092 | 1.096 |

Two-way scoring was 6.7–17.5% slower by these medians and took
longer in 123 of 128 individual pairs. Individual batches were
noisier (ratios 0.79–2.25), so do not read small differences
between cases as settled. Saving about 0.83 BPB on time-zone
map 2 cost about 14% here; saving about 0.06 BPB on Perl map 2
cost about 9–10%. The extra cost is for the complete scoring
path, not a measured attribution to the lookup, the recency
swap, or the additional hits. No default changed. An informative
follow-up would isolate recency bookkeeping without altering
the two-way predictions.

### Reproduce the paired timing

Reuse the four pinned files and fits from the two-way check.
Scores repeated across both measurements and match the earlier
instrumented comparison; all 848 older deterministic external
score rows match. Timings themselves are not deterministic.

```sh
SYNTHERA_HORIZON_DIR="$d" taskset -c 0 cargo test --release --locked --lib \
  heldout_external_online_hash_ways_timing -- --ignored --nocapture --test-threads=1
```

## Avoiding slot movement did not make two-way scoring faster

Can an exact two-way implementation avoid moving the 32-byte
slots? Keep both slots stationary and mark the most recent one
with the high bit of the first slot's cursor. The normal cursor
uses only values 0–27, and the recency bit is cleared before using
that cursor for a history update. No extra slot or metadata bytes
are needed: both arms retain the same 4,096-byte cache. A separate
parity pass compares probability bits and hit counts before
scoring each byte and checks both slots' keys, histories, lengths
and cursors in logical most-recent order after the update.

Reused the four excerpts and both maps from the preceding timing
probe. Compiled with release Rust 1.85.0 and pinned to the same
Linux host CPU model (EPYC 9V74, CPU 0). Three sequential trials
used eight alternating-order paired batches of 48 cold passes
per arm per case. Timed work excludes verification of slot
contents, file reads and fitting, but includes reset, scoring,
updates and a check of the final score.

| Excerpt / map | Stationary / rotation time, trial 1 | Trial 2 | Trial 3 |
| --- | ---: | ---: | ---: |
| MIME / 0 | 1.047 | 1.064 | 1.035 |
| MIME / 2 | 1.076 | 1.068 | 1.061 |
| Time-zone rules / 0 | 1.080 | 1.035 | 1.041 |
| Time-zone rules / 2 | 1.047 | 1.028 | 1.027 |
| Python argparse / 0 | 1.055 | 1.048 | 1.052 |
| Python argparse / 2 | 1.058 | 1.047 | 1.035 |
| Perl Test::More / 0 | 1.084 | 1.097 | 1.090 |
| Perl Test::More / 2 | 1.064 | 1.065 | 1.093 |

Each entry is a median of paired ratios. The stationary
implementation took 2.7–9.7% longer across all 24 case medians,
and was slower in 174 of the 192 individual pairs. Predictions
and recency histories matched, so the difference comes from
the implementation on this host, not prediction quality.
This does not isolate which operation costs more or rule out
other stationary implementations. Keep physical rotation in
the reference scorer; no production change or throughput claim.

### Reproduce the packed-recency check

Use the pinned two-way inputs and fits above. All three trials
matched the eight earlier two-way scores. The 848 existing
non-timing external rows were unchanged.

```sh
SYNTHERA_HORIZON_DIR="$d" taskset -c 0 cargo test --release --locked --lib \
  heldout_external_online_two_way_stationary_timing -- --ignored --nocapture --test-threads=1
```
