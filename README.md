# RustInHawk 2.0.0

The engine embeds the trained SB200 network in RustInHawk's custom binary NNUE format (`TTNN v3`, Layout 4: 16-bucket PSQ + pawn-pair + directed-threat inputs, 512 lanes per perspective, pairwise activation, `512 → 16 → 32 → 1` across 8 material heads). See [v2.0.0 Verification & Release](#v200-verification--release) for measured test and match results.

RustInHawk is a Rust chess engine with a headless UCI executable and an optional desktop board. HawkBench is an independent Tauri 2 desktop app. It speaks UCI to the bundled CPU engine or an external executable.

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
| `hawkbench` | Open the desktop workbench |

### HawkBench on Windows

Use stable Rust, MSVC build tools and WebView2. The interface is plain HTML, CSS and ES modules. No Node build is required. From the checkout root, build the engine first and start the development app.

```powershell
cargo build --release --locked
cargo run --manifest-path HawkBench/Cargo.toml --locked
```

The debug app also searches the root release directory. For distribution, place the two release executables together. The web assets are embedded. Only register trusted UCI executables. They run with your user permissions.

```powershell
cargo build --release --locked
cargo build --release --locked --manifest-path HawkBench/Cargo.toml
Copy-Item HawkBench/target/release/hawkbench.exe target/release/hawkbench.exe
.\target\release\hawkbench.exe
```

The root build is strictly headless UCI. For the desktop UI, launch `hawkbench` directly alongside `rustinhawk`.

In either mode use F to flip, the arrow keys to navigate and Ctrl+C to copy FEN. Space toggles analysis. Right-drag annotates and Shift, Alt or Ctrl change the color. Editor imports main lines and nested PGN variations. Playing from an earlier move retains the previous continuation in Other lines. PGN export includes retained variations. Review uses depth 9 and requests MultiPV 2 when supported. Accuracy is the mean retained win probability (100 times one minus the mean nonnegative drop). Motifs and strength labels are heuristics. Local ratings are estimates against the selected target, not calibrated online ratings.

Settings and match PGNs live under the app data directory. Tournament rounds run each pairing once, or twice with repeat. The first profile is the SPRT candidate. The score likelihood uses constrained multinomial frequencies and logistic Elo. Error bands and LOS use normal approximations. A tablebase download is opt-in and verifies files against the Lichess standard MD5 list. Only engines advertising SyzygyPath can use them.

Opening names come from [Lichess chess-openings](https://github.com/lichess-org/chess-openings) (CC0). See [piece credits](HawkBench/ui/assets/pieces/LICENSE.txt) and the [Chessnut license](HawkBench/ui/assets/pieces/chessnut/LICENSE.txt).

## Release Builds

For a portable Windows x86-64 build, use the default Cargo configuration.

```powershell
cargo build --release --locked
```

The output is `target/release/rustinhawk.exe`. The executable contains the network. Syzygy files and opening books are optional.

**Windows Runtime:** Release binaries link Microsoft's dynamic C++ runtime. If Windows reports a missing `VCRUNTIME140.dll`, install the latest Microsoft Visual C++ v14 Redistributable (x64): https://aka.ms/vc14/vc_redist.x64.exe

## Build

The oldest toolchain tested for this release is Rust 1.100.1 on Windows x86-64. Earlier versions are unverified. Install the Rust toolchain and a compatible linker. Build from the repository root with the checked-in lockfile.

```sh
cargo build --release --locked
```

A clean checkout uses the target's baseline CPU features. On x86-64, NNUE detects AVX2 at runtime, checks BMI1/BMI2 and POPCNT for the optimized accumulator path, and skips zero L2 input blocks in the sparse AVX2 head. Builds explicitly targeting AVX-VNNI use its dot product for the same sparse head. Baseline CPUs use scalar inference. Check local Cargo configuration and environment overrides before distributing binaries. A native build with `RUSTFLAGS="-C target-cpu=native"` is for the build machine only.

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
| SyzygyPath | `<empty>` | Local Syzygy directories, separated by `;` on Windows or `:` on Unix. Set `<empty>` to unload. |
| SyzygyProbeDepth | 1 | Minimum remaining search depth for WDL probes (1–100 plies) |
| SyzygyProbeLimit | 5 | Maximum piece count (0–7). Zero disables all probes. |
| Syzygy50MoveRule | true | Count cursed wins and blessed losses as draws. False uses theoretical WDL for probes. |
| EvalFile | `<embedded>` | Path to a custom binary NNUE weight file (`TTNN v3`, Layout 4) or `<embedded>` SB200 network |

The engine reads local `.rtbw` and `.rtbz` files on demand. It ranks allowed root moves by outcome and distance to zeroing (DTZ), keeping the original candidates if any probe fails. Interior win/draw/loss (WDL) probes require a fresh halfmove clock when the rule is enabled. Castling rights prevent probing. UCI `tbhits` counts successful root and worker probes for the current search.

At the 50-move boundary, a rounded DTZ can leave the result uncertain. When the best candidate is only a possible win, the root filter retains guaranteed draws too. With less than 100 ms left in the hard search budget, the engine skips new tablebase probes. An operating system read already in progress can still block.

For an optional external book, place a sorted Polyglot `book.bin` beside the executable or in the working directory. Alternatively specify its path with BookFile. Enable OwnBook in UCI. The external book is not distributed with RustInHawk.

## Search and evaluation

Lazy SMP workers run iterative deepening with principal variation search, aspiration windows and a shared lockless four-way transposition table. Move ordering uses history tables. Six correction-history tables adjust static evaluation. The custom binary NNUE evaluator (`TTNN v3`, Layout 4) uses a lazy per-worker accumulator stack, 64 cached king orientations, clipped pairwise activations and eight material-dependent heads.

- Quiescence verifies mobility before standing pat, including positions with immobilized non-pawn material.
- Tactical quiescence and ProbCut generate queen and knight promotions. Main search and check evasions retain all four promotion choices.
- TT score storage and reuse stop at halfmove clock 89. Earlier searches can still reach the fifty-move boundary.
- `go mate N` accepts positive move counts (clamping values above 32 to 32) and limits iterative depth to at most `2*N - 1` plies. Failure to find a mate is inconclusive.

### Custom binary NNUE format (`TTNN v3`, Layout 4) trainer contract

`TTNN v3` is RustInHawk's custom binary NNUE weight format (magic bytes `TTNN`, version `3`, Layout `4`), storing 16 king-bucketed piece-square tables (`12,288` rows, `i16`), `1,488` unordered pawn-pair rows (`i16`), `63,688` directed threat rows (`i8`), a `512`-lane accumulator bias (`i16`), and `8` material-bucketed dense heads (`512 → 16 → 32 → 1`).

Use [features.rs](src/eval/features.rs) directly for the perspective transform, king map and block-local IDs. `dump_active_features(board, net)` returns sorted IDs for White and Black. Pawn pairs are unordered and include both colors. Threats are directed, include defenses and stop at the first occupied square. Kings block rays but never form threat endpoints.

The canonical file has 46,787,776 bytes. The 160-byte header starts with ASCII `TTNN`. Bytes 4–95 are 23 little-endian u32 fields in the following order. Bytes 96–159 are the exact 64 king bucket IDs in a1–h8 order.

| Byte offset | Fields in order | Values |
| --- | --- | --- |
| 4 | Version, header bytes, flags, layout ID | 3, 160, 1 or 3, 4 |
| 20 | King buckets, PSQ stride, PSQ rows, PP rows, threat rows | 16, 768, 12288, 1488, 63688 |
| 40 | Hidden per POV, paired per POV, concatenated, L2, L3, heads | 512, 256, 512, 16, 32, 8 |
| 64 | QA, pair shift, activation ceiling, L2 shift, L3 shift, output divisor, cp scale, cp limit | 255, 9, 127, 6, 6, 16256, 400, 25000 |

Layout 4 supersedes layout 3. The flags field at offset 12 requires horizontal mirroring (bit 0). Set bit 1 only if the exporter guarantees all final active sums fit signed i16, including bias. SB200 has flags 1. The loader checks widened per-lane bounds including bias for both flag values. If a global proof fails, the stack checks active rows and recomputes in i32 whenever their bound exceeds 32,767.

All payload tensors are contiguous, little-endian and row-major. Write PSQ and PP rows as i16, then one i16 bias row, then threat rows as i8. Each row contains 512 values. At offset 46,716,064 write eight 8,964-byte heads in ascending bucket order. Each contains `i8[512][16]`, `i32[16]`, `i8[16][32]`, `i32[32]`, `i16[32]`, `i32`. The 32 signed output weights begin at byte 8,896 relative to each head and the output bias starts at 8,960. The loader packs the dense layers for SIMD.

Sum active rows plus bias for each POV. Clamp the two halves to 0–255 and round the pairwise product with `(a * b + 256) >> 9` (0–127). Concatenate side to move first. Select `min(7, (piece_count - 2) / 4)` using integer division. Both hidden layers add bias before shifting right by 6 and clipping to 0–127. Compute `(dot + bias) * 400 / 16256` in signed 64-bit arithmetic with division toward zero and clamp to ±25,000 cp. Apply `cp * 65 / 100` with truncation toward zero to obtain the calibrated engine score.

## v2.0.0 Verification & Release

| Windows headless check | Verified result |
| --- | --- |
| Release build (`x86-64` & `x86-64-v3`) | `cargo check --locked --all-targets` and `cargo build --release --locked`, 0 warnings |
| Automated tests (`cargo test --release --locked` + local Syzygy) | `142/142` passing (`127` unit, `8` UCI, `7` Syzygy) |
| Start position / Kiwipete | `4,865,609` nodes at depth 5 / `4,085,603` at depth 4 |
| Embedded SB200 bench (44 positions, depth 12, 1T, 16 MiB) | `4,537,735` nodes |
| Fastchess UCI `--compliance` | `40/40` passed |
| Multi-suite stability soak | `514` games, `0` abnormal terminations |
| Anchor match vs. Koivisto 9.0 (`60+0.6`, 1T, 128 MB, `UHO_4060_v4.epd`) | `60.0/100` (`39W / 19L / 42D`, `+70.4 ± 39.0 Elo`, `LOS 99.99%`; 4 symmetric OS-sleep time forfeits, `37W / 17L / 42D` clean) |

Conservative estimated strength from the Koivisto 9.0 anchor match (100 games, single-thread): **~3500–3550** CCRL 40/15 (1 CPU) / **~3600–3650** CCRL Blitz (1 CPU). These are indicative estimates only, not official rating-list results.

Run `cargo test --release --locked`, `cargo build --release --locked`, then run the engine with `--perft` and `--bench`.

Leave Ponder off for tournament testing. During a ponder search, the engine suspends the time cutoff. On a hit it counts time since the original go command, so it may immediately return a completed iteration.

Local Syzygy checks cover selected three-, four- and five-piece positions (KQvK, KBBvK and KBBNvK). Complete material inventories require separate verification. Six and seven pieces are supported with the necessary local files. SyzygyProbeLimit accepts 0-7 and defaults to 5. Registration counts WDL and DTZ files, which open lazily. Use fast local storage and include lower material classes.

Each version tag builds portable headless archives for Windows x86-64, Linux x86-64 and macOS arm64. Verify downloads against SHA256SUMS.txt. Distribute the GPL-3.0-only license and provide corresponding source from the matching tag, including the embedded weights, build instructions and lockfile. Supply external books and tablebases separately.

## Provenance and license

Copyright © 2026 Ultra-Titan. RustInHawk is distributed under the [GNU General Public License version 3 only](LICENSE) (`GPL-3.0-only`).

## SB200 Network Model Card & Provenance

Commit 7389f1c embedded the SB200 chess position evaluator in RustInHawk's custom binary NNUE format (`TTNN v3`, Layout 4: 16-bucket piece-square, pawn-pair and directed-threat features in 512 lanes per perspective, feeding eight material-dependent `512 → 16 → 32 → 1` heads with the 65% engine calibration described above).

The trainer pins Bullet e37db79ee3ee54be2a2f310004b1b82f3b60c0ca. Its [Kaggle example](trainer/README.md) uses May and June 2024 test80 binpacks. The checkout lacks a run manifest confirming the actual dataset mix, record counts, training parameters and dataset permissions for SB200.

The embedded `ttnn3_sb0200.nnue` is 46,787,776 bytes. Its SHA-256 is `23a28374f0dfbc7a4b9c96fea0cd6437236b786cb1aa7d1e422c4b051f55b8f5`. Training code lives in [trainer](trainer/).

The repository excludes the training datasets.
