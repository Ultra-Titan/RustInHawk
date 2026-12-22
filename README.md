# RustInHawk 1.0.0

RustInHawk is a Rust chess engine with a headless UCI executable and an optional desktop board. Both use CPU search and the same embedded neural network. The desktop app uses egui and wgpu for rendering.

## Run

Point a UCI client at `rustinhawk` with no arguments. The engine waits for commands on standard input. For a quick manual check, enter these lines and wait for `bestmove` before sending `quit`.

```text
uci
isready
ucinewgame
position startpos moves e2e4
go depth 12
```

| Command | Behavior |
| --- | --- |
| `rustinhawk` or `rustinhawk --uci` | Start a UCI session |
| `rustinhawk --perft` | Count legal move sequences from two positions |
| `rustinhawk --bench` | Run the fixed single-thread search benchmark |
| `rustinhawk --help` | Print usage |
| `rustinhawk-gui` | Open the desktop app built with `--features gui` |

`--help`, `--perft`, and `--bench` print to the terminal only in the headless `rustinhawk` binary (`rustinhawk-gui` uses `windows_subsystem = "windows"`).

While reviewing a game, **H** requests a hint for the displayed position. Analysis also uses that position. Live clocks continue during review and promotion selection. Play Best is available only at the live position. Undo restores the saved clocks. Imported PGNs start with fresh clocks. Timeout adjudication uses directional mating material and cannot prove every dead position.

## Release Builds

Two Windows x86-64 release tiers are provided:

- `windows-x86_64-moderncpu` (`-C target-cpu=x86-64-v3`): faster on modern x86-64 CPUs supporting AVX, AVX2, BMI1, BMI2, F16C, FMA, LZCNT, MOVBE, and XSAVE (roughly Intel Haswell 2013+ / modern AMD). Will crash with an illegal instruction error on older CPUs lacking these features.
- `windows-x86_64-baseline` (`-C target-cpu=x86-64`): safe compatibility build for older/general x86-64 CPUs; NNUE still detects and uses AVX2 automatically at runtime when available.

**Windows Runtime:** Release binaries link Microsoft's dynamic C++ runtime. If Windows reports a missing `VCRUNTIME140.dll`, install the latest Microsoft Visual C++ v14 Redistributable (x64): https://aka.ms/vc14/vc_redist.x64.exe

## Build

The oldest toolchain tested for this release is Rust 1.100.1 on Windows x86-64. Earlier versions are unverified. Install the Rust toolchain and a compatible linker. Build from the repository root with the checked-in lockfile.

```sh
cargo build --release --locked
```

A clean checkout uses the target's baseline CPU features. On x86-64, NNUE selects AVX2 at runtime when available and otherwise uses scalar code. Check local Cargo configuration and environment overrides before distributing binaries. A native build with `RUSTFLAGS="-C target-cpu=native"` is for the build machine only.

Both builds write the same executable name. To keep both on Windows, set `RUSTFLAGS` explicitly to `-C target-cpu=x86-64` (or `-C target-cpu=x86-64-v3` for `moderncpu`) instead of empty `""` (which PowerShell 5.1 and versions before 7.5 delete), overriding any local native Cargo configuration.

```powershell
$env:RUSTFLAGS = "-C target-cpu=x86-64"
cargo build --release --locked --features gui
Copy-Item target/release/rustinhawk.exe target/release/rustinhawk-gui.exe
cargo build --release --locked
```

## UCI settings

Use `setoption name Threads value 4`, for example. Set options between searches.

| Option | Default | Meaning |
| --- | --- | --- |
| Hash | 64 | 1–2048 MiB requested. Capacity rounds down to a power of two. |
| Threads | 1 | 1–64 search threads, including the main worker |
| Move Overhead | 20 | Clock reserve in milliseconds, 0–5000 |
| Ponder | false | Compatibility option. The client controls pondering with `go ponder`, `ponderhit` and `stop`. |
| Clear Hash | button | Clear the table and search histories |
| Strength | 100 | 0–100. Lower values allow weaker move choices. The scale is uncalibrated. |
| OwnBook | false | Enable opening-book play on eligible timed searches |
| BookFile | `<auto>` | Polyglot file path, automatic discovery or `<embedded>` |
| EvalFile | `<embedded>` | TTNN v2 file path or the bundled network |

For an optional external book, place a sorted Polyglot `book.bin` beside the executable or in the working directory. Alternatively specify its path with BookFile. Enable OwnBook in UCI. The external book is not distributed with RustInHawk.

## Search and evaluation

Lazy SMP workers run iterative deepening with principal variation search, aspiration windows and a shared lockless four-way transposition table. Move ordering uses history tables. Six correction-history tables adjust static evaluation. The incremental TTNN v2 evaluator uses two perspectives, 512-wide accumulators and squared clipped ReLU (SCReLU).

- Quiescence checks non-check stalemates selectively when the moving side has only its king and possibly pawns. Other horizon stalemates can be missed.
- Tactical quiescence and ProbCut generate queen and knight promotions. Main search and check evasions retain all four promotion choices.
- TT score storage and reuse stop at halfmove clock 89. Earlier searches can still reach the fifty-move boundary.
- `go mate N` accepts positive move counts (clamping values above 32 to 32) and limits iterative depth to at most `2*N - 1` plies. Failure to find a mate is inconclusive.

## Verification

Run `cargo test --locked` and `cargo test --locked --features gui`. Use a release build for the following checks.

| Check | v1.0.0 reference |
| --- | ---: |
| Start position perft(5) | 4,865,609 |
| Kiwipete perft(4) | 4,085,603 |
| Bench, 44 positions, depth 12, 1 thread, 16 MiB | 3,144,397 nodes |
| Fastchess `--compliance` with bare headless executable | 40/40 |

**Playing sample.** The Pass 1 headless build scored 3/16 against full-strength Stockfish 19 (0 wins, 6 draws, 10 losses). Fastchess ran one game at a time at 4 seconds + 0.04 seconds per move, one thread and 64 MiB hash per engine, with RustInHawk Strength 100 and OwnBook off. The first eight positions from `UHO_4060_v4.epd` were played with colors reversed for the second game of each pair. This small sample does not establish an Elo rating.

## Provenance and license

Copyright © 2026 Ultra-Titan. RustInHawk is distributed under the [GNU General Public License version 3 only](LICENSE) (`GPL-3.0-only`). Development included AI assistance for implementation, review, tests and documentation.

The repository includes `titan_trained_v3.nnue`, embedded at compile time. Its SHA-256 is `0dff2083e20d01090a509bddd1d3760d7c57c4ba4e51c4f7ea7d51a1b9374980`. This repository does not include the training data or a reproducible training pipeline. External networks must use the engine's TTNN v2 layout and keep active feature sums plus bias within signed 16-bit range.
