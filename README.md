# Synthera Studio

Double-click **Synthera Studio.exe** in this folder. The Windows 11 x64 release runs locally on the CPU. Both executables use the SQLite library shipped with Windows. You can use the release without installing Rust, downloading model weights, signing in, or configuring the GTX 1070.

## Try it in one minute

1. Open **Conversation**, select **Learn a program**, then **Send**. The example teaches a transformation called *ordered doubles* from three pairs of integer lists.
2. Send `Run it on [5, -3, 2]`. The result should be `[-6, 4, 10]`.
3. Send `Show Rust for ordered doubles` to see a standalone function you can copy.
4. Open **Memory** to inspect the procedure and its demonstrations. Close and reopen Studio to use them again.

## What you can teach

Send one message at a time. Type `help` for examples or `operations` for the program vocabulary.

| Task | Messages to try, in order |
| --- | --- |
| Learn and correct a fact | `Remember launch day = Friday` → `What is launch day?` → `Remember launch day = Monday` |
| Trace physical containment | `The notebook is in the drawer.` → `The drawer is in the desk.` → `Is the notebook inside the desk?` |
| Teach phrasing | After learning *ordered doubles*, send `Phrase arrange these values = ordered doubles` → `Please arrange these values [4, 1, 3]` |
| Learn and plan a route | `Observe foyer \| east \| gallery` → `Observe gallery \| north \| studio` → `Plan from foyer to studio` |
| Predict an action | `Predict east from foyer`. Repeated new observations can change the prediction. |
| Calculate | `Calculate (14 + 6) * 3` |
| Inspect a response | `Why?` displays the last answer, its route and recorded work count. |

To teach your own procedure, use a name and two to eight distinct demonstrations. A fitting program is a hypothesis. A new input that distinguishes two plausible rules is a good additional demonstration. Reissue the lesson with the original examples and the new one to revise the procedure.

```text
Learn tidy: [3, 1, 3] -> [1, 3]; [4, 2, 2] -> [2, 4]; [7, -1, 7] -> [-1, 7]
Run tidy on [8, 3, 8, 1]
```

## Experiments and performance

**Experiments → Programs** compares seven solvers. Enter a seed, task count and candidate budget, then select **Run suite**. **Transitions** runs a separate noisy prediction experiment with hidden changes. Both suites use generated research data independent of your personal memories.

**Performance** shows current and peak process working set, database size, process I/O and recent turn timing. Windows file caching can affect disk timings. The program search default uses two-way residual search. Send `Search mode adaptive` to enable the learned proposal weights, or `Search mode residual` to restore the default. Both modes save demonstrated programs. F1–F4 switch among the four views.

## Keep or move your knowledge

The default database is `%LOCALAPPDATA%\Synthera\memory.sqlite`. Studio and the CLI use the same file. To back it up, close Studio and any Synthera CLI sessions, then copy the **entire Synthera data folder**. To put knowledge on another SSD, launch with an explicit database path. Existing knowledge moves with the copied database files.

```powershell
& '.\Synthera Studio.exe' --db 'D:\Synthera\memory.sqlite'
.\synthera.exe --db 'D:\Synthera\memory.sqlite' stats
```

The CLI can stream a UTF-8 file into memory. A line with a tab becomes a fact with a key and value. A plain line becomes a searchable note identified by its source path and line number. Values can occupy up to 8,192 UTF-8 bytes. Imports commit in batches of 128 lines and can be rerun after correcting an error. Exact fact lookup and ranked word search serve different purposes. Word search considers a bounded set of recent postings per term.

```powershell
.\synthera.exe import .\notes.txt
.\synthera.exe memory launch
.\synthera.exe chat
```

## Build and reproduce

From this folder, with the Windows x64 MSVC Rust toolchain and Windows SDK installed:

```powershell
cargo build --release --locked --offline
cargo test --release --locked --offline
cargo clippy --all-targets --offline -- -D warnings
.\synthera.exe bench 73 256 480 research\rerun
.\synthera.exe bench-one "Two-way residual" 73 256 480 research\rerun
.\synthera.exe drift 73 32000
```

The build produces both executables in `target\release`. All application, learning and benchmark source is Rust. The current language interface covers typed operations, learned phrases and local retrieval. Program synthesis is limited to compositions of integer-list primitives. Open-domain conversation, unrestricted software engineering, and frontier-level efficiency remain research goals.

[Read the research results, protocol and limitations](research/REPORT.md).

