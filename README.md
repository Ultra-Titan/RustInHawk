<div align="center">

# RustInHawk 2.0.0

**A Rust chess engine for your favorite chess interface, with HawkBench for Windows.**

[![Release](https://img.shields.io/github/v/release/Ultra-Titan/RustInHawk)](https://github.com/Ultra-Titan/RustInHawk/releases/latest)
[![Engine](https://img.shields.io/badge/UCI-2.0-165976)](#uci-setup)
[![CI](https://github.com/Ultra-Titan/RustInHawk/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Ultra-Titan/RustInHawk/actions/workflows/ci.yml)
[![Network](https://img.shields.io/badge/NNUE-SB200-c2501b)](#embedded-network)
[![License](https://img.shields.io/badge/license-GPL--3.0--only-38664c)](LICENSE)

[**Downloads**](#downloads) · [Quick start](#quick-start) · [UCI setup](#uci-setup) · [Playing strength](#playing-strength) · [Verification](#verification) · [Architecture](#architecture-and-training) · [FAQ](#faq)

</div>

**Want to play?** Download HawkBench, open **New Game** and choose your side and clock. The Windows bundle includes the engine and its trained neural network. You can play offline without an account or a separate download for the weights.

**Already use a chess interface?** RustInHawk runs as a standalone UCI engine. Add it to your preferred interface, or use it with Fastchess for automated matches.

[![HawkBench analyzing a position with mate in six, engine statistics and a move-by-move evaluation graph](HawkBench/docs/analysis.png)](HawkBench/README.md)

*HawkBench in UCI Mode. The graph follows the selected move. Switch to User Mode to play, explore variations or review a game.*

## Downloads

Find **v2.0.0** on the [releases page](https://github.com/Ultra-Titan/RustInHawk/releases). Choose a binary archive for your system. GitHub’s **Source code** archives require a compiler.

| What you want | Archive to look for |
| --- | --- |
| Windows desktop app with a board and engine | **`HawkBench-v2.0.0-windows-x86_64-baseline.zip`** |
| Windows engine for an existing GUI | `RustInHawk-v2.0.0-windows-x86_64-baseline.zip` |
| Windows with confirmed x86-64-v3 support | The corresponding `moderncpu.zip` for HawkBench or RustInHawk |
| Linux x86-64 engine | `rustinhawk-x86_64-unknown-linux-gnu.tar.gz` |
| macOS on Apple Silicon | `rustinhawk-aarch64-apple-darwin.tar.gz` |

**Unsure about your CPU? Choose baseline.** It detects supported acceleration at runtime. The modern build requires the full x86-64-v3 instruction set. Neither Windows build requires AVX-VNNI.

Windows needs the [Microsoft Visual C++ x64 runtime](https://aka.ms/vc14/vc_redist.x64.exe). HawkBench also needs WebView2. Verify your archive against the matching release’s `SHA256SUMS.txt` with PowerShell’s `Get-FileHash <archive> -Algorithm SHA256`, Linux’s `sha256sum` or macOS’s `shasum -a 256`.

## Quick start

1. Extract the **whole HawkBench ZIP**. Keep `hawkbench.exe` and `rustinhawk.exe` together.
2. Launch **`hawkbench.exe`**. In **User Mode**, press **Ctrl+N**, choose an opponent or **Pass & Play**, then pick your side and clock.
3. Click a piece and its destination, or drag it. To make the engine easier to play, reduce **Strength** below 100. This control has no fixed Elo equivalent.

| In HawkBench | Try this |
| --- | --- |
| **Free Analysis** | Move either side. Go back and play a different move to keep both continuations. |
| **Board Editor** | Set up a position or paste a FEN. Import a PGN to replay a game. |
| **Review** | Run a local review, select a move and compare it with the engine’s suggestion. |
| **UCI Mode** | Press **Space** to analyze. Compare two engines or run a match, gauntlet, round-robin or sequential test (SPRT). |

**F** flips the board. The **arrow keys** navigate the game. See the [HawkBench guide](HawkBench/README.md) for time controls, engine profiles and tournaments.

## UCI setup

In **Cute Chess**, open **Tools → Settings → Engines → Add**, select **UCI** and choose the extracted **engine** executable as the command. Leave arguments empty. Set **Threads** to 1 and **Hash** to 128 MiB for a single-thread test. Save the profile and select it as a player.

For a terminal check, launch `./rustinhawk` (PowerShell on Windows uses `.\rustinhawk.exe`). A blank console is normal. Enter the following commands one line at a time, waiting for `uciok` after `uci` and `readyok` after `isready`.

```text
uci
setoption name Threads value 1
setoption name Hash value 128
ucinewgame
isready
position startpos moves e2e4
go depth 12
```

The handshake identifies `id name RustInHawk 2.0` and `id author Ultra-Titan`. Black searches for a reply to 1.e4. Wait for `bestmove`, then enter `quit`. For continuous analysis use `go infinite` followed by `stop`.

### Tournament settings

Use **Strength 100**, **Ponder off** and **OwnBook off**. Let the match runner supply the openings and clocks. Allocate threads and hash **per engine process**. For a repeating 40/15 control, the GUI supplies the remaining moves in each 15-minute period via `movestogo`. For 120+1 it sends the remaining time and a one-second increment.

During pondering, clock cutoffs are suspended. After `ponderhit` the timer includes time since the original `go`, so a completed iteration may return immediately.

<details>
<summary><strong>All 13 UCI options, defaults and ranges</strong></summary>

Set options between searches. Numeric options are UCI spins, booleans are checks, paths are strings and Clear Hash is a button.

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

</details>

## Playing strength

**RustInHawk scored 60.0/100 against Koivisto 9.0** in a local Fastchess match. Each engine used one thread and 128 MiB of hash. The clock was 60 seconds plus 0.6 seconds per move, with openings from `UHO_4060_v4.epd`.

| RustInHawk results | Wins | Draws | Losses | Points |
| --- | ---: | ---: | ---: | ---: |
| All games | 39 | 42 | 19 | **60/100** |
| Excluding four time forfeits | 37 | 42 | 17 | **58/96** |

Fastchess reported **+70.44 ± 39.03 Elo** relative to Koivisto and **99.99% LOS** (estimated likelihood of superiority) for the full match. The PGN records 77 adjudications, 19 normal endings and two time forfeits per engine. The four forfeits were attributed to system sleep. The PGN alone cannot establish the cause.

**Rating context.** Provisional single-CPU estimates are **3500–3550 for CCRL 40/15** and **3600–3650 for CCRL Blitz**. These are projections, not official CCRL or CEGT ratings. A single opponent at a different clock cannot establish either range. The match score above is the direct measurement.

## Verification

### Stability across six time controls

The six completed Fastchess self-play suites recorded **514 normal game endings**, with no crashes, illegal-move losses or time forfeits. The separate Koivisto match is excluded. Clocks below use seconds.

| Clock | Threads per side | Games |
| --- | ---: | ---: |
| 2 + 0.02 | 1 | 200 |
| 5 + 0.05 | 4 | 100 |
| 10 + 0.1 | 4 | 100 |
| 30, sudden death | 1 | 50 |
| 40 moves per 60 seconds | 4 | 50 |
| 120 + 1 | 4 | 14 |

Fastchess logged some incomplete mating lines during analysis. Those warnings did not terminate games. Over 10,000 internal tests have also been reported without engine-caused forfeits, clock losses or illegal moves. The complete historical logs are unavailable for independent verification.

### Release checks

| Check | Recorded result |
| --- | --- |
| Engine on a fresh checkout without `book.bin` | 127 unit + 8 UCI integration tests passed |
| Local Syzygy fixtures | 7 passed, bringing the engine total to **142/142** |
| Fastchess UCI compliance | **40/40** |
| HawkBench | 47 Rust and 4 User Mode tests passed |
| Start position, perft depth 5 | **4,865,609** legal move sequences |
| Kiwipete, perft depth 4 | **4,085,603** legal move sequences |
| Embedded SB200, 44 positions, depth 12, one thread, 16 MiB | **4,537,735** search nodes |

The Windows binary audit reproduced the same nodes, scores and best moves on **44/44 positions** across 27 timed runs. The shipped baseline and moderncpu builds reached median speeds of **655,931** and **662,153 nodes/s** respectively over three consecutive runs each on the test machine. The small difference falls within observed timing variation. Compare **nodes** for correctness and **NPS** for speed on the same hardware.

### Reproduce the checks

With a downloaded engine, run the last two commands from its folder, adjusting the executable path. From source, use stable Rust and a platform linker. The Windows build was tested with Rust 1.100.1 and MSVC.

```sh
cargo check --locked --all-targets
cargo test --release --locked
cargo build --release --locked
./target/release/rustinhawk --perft
./target/release/rustinhawk --bench
```

The default build embeds SB200 and has no desktop dependency. The release profile uses optimization level 3, fat LTO and one codegen unit. For a machine supporting x86-64-v3, the optional build command in a POSIX shell is `RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --locked`.

For local tablebase tests, set `SYZYGY_PATH` and `SYZYGY_DTZ_PATH` to directories containing the required WDL and DTZ files, then run `cargo test --release --locked local_ -- --ignored`. The fixtures cover selected three-, four- and five-piece endings. Six and seven pieces require the corresponding files, lower material classes and a raised probe limit.

## Architecture and training

| Component | What it does |
| --- | --- |
| [Engine](src/README.md) | Rust 2021. Bitboards track pieces and multiplication-based magic tables generate sliding attacks without hardware PEXT. |
| [Search](src/search/engine/) | Iterative deepening and principal variation search explore promising moves first. Static exchange evaluation estimates trades. Quiescence extends tactical sequences before evaluation. |
| [Workers](src/search/engine/smp.rs) | Lazy SMP workers share a lockless four-way transposition table. Six correction histories adjust the network’s estimate during search. |
| [Endgames](src/search/engine/syzygy.rs) | `shakmaty-syzygy` ranks root moves by distance to a zeroing move and probes win/draw/loss outcomes during search. |
| [Desktop](HawkBench/README.md) | A separate Tauri 2 process with HTML, CSS and JavaScript. It communicates with engines over UCI. |

### Embedded network

`ttnn3_sb0200.nnue` is the trained SB200 evaluator. Its **46,787,776 bytes** (44.6 MiB) are included in the engine. RustInHawk’s custom binary NNUE format is **TTNN v3**, with magic `TTNN`, version 3, Layout 4 and a 160-byte header.

For each side, the network combines piece locations, pawn relationships, attacks and defenses. After a move, the engine updates affected rows lazily. It checks active-row bounds before using 16-bit accumulation and falls back to exact 32-bit sums when necessary.

The x86-64 runtime selects AVX2 with POPCNT/BMI1/BMI2, AVX2 alone or scalar inference. The sparse AVX2 head skips zero input blocks. AVX-VNNI requires an explicit compile-time target. Other architectures use scalar inference.

<details>
<summary><strong>Feature dimensions, binary layout and integer evaluation</strong></summary>

The inputs comprise 16 king buckets × 768 piece-square rows, 1,488 unordered pawn-pair rows and 63,688 directed threat rows, with 512 lanes per perspective. Eight material heads each map 512 → 16 → 32 → 1.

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

</details>

### Training and provenance

The standalone [ttnn-trainer](trainer/README.md) pins [Bullet](https://github.com/jw1912/bullet/tree/e37db79ee3ee54be2a2f310004b1b82f3b60c0ca). It uses AdamW and a shared piece-square factorizer folded into all 16 buckets at export. CPU is the default and CUDA is optional. The exporter checks accumulator bounds. Run `cargo run --release --manifest-path trainer/Cargo.toml -- --verify-parity` to check feature IDs and integer evaluation.

Leela Chess Zero is credited as a training data source. The Kaggle example uses May and June 2024 test80 binpacks. The repository contains neither the datasets nor an SB200 run manifest confirming the exact mix, record counts, training parameters or dataset permissions.

**SB200 SHA-256**
`23a28374f0dfbc7a4b9c96fea0cd6437236b786cb1aa7d1e422c4b051f55b8f5`

## FAQ

### Known limitations

- RustInHawk supports standard chess and one principal variation. HawkBench can use Chess960 and MultiPV with engines that advertise those options.
- No opening book or tablebase files ship with the engine. Tablebase probes use local storage and an outstanding disk read can still block.
- Desktop CI covers Windows only. Apple Silicon runs the engine’s scalar evaluation path.
- A bounded `go mate N` search can miss a mate. An unsuccessful search does not rule one out.

### Troubleshooting

| Symptom | What to do |
| --- | --- |
| A blank terminal opens | Launch `hawkbench.exe` for a board, or enter `uci` in the engine console. |
| Windows reports missing `VCRUNTIME140.dll` | Install the [Microsoft x64 redistributable](https://aka.ms/vc14/vc_redist.x64.exe). |
| Illegal instruction at startup | Switch to the baseline archive and check the CPU requirements. |
| An external network fails to load | Check the full path and TTNN v3 Layout 4 format. Restore `EvalFile` to `<embedded>` for SB200. |
| No tablebase hits | Point `SyzygyPath` at the directory holding `.rtbw` and `.rtbz` files. Check the registration message, piece limit and castling rights. |

### What do the terms mean?

- **UCI** is the text protocol that connects the board to the engine.
- **NNUE** is a neural network that can update a position’s score efficiently after a move.
- **Perft** counts legal move sequences to check the chess rules.
- **Bench** runs a fixed search workload. **NPS** measures nodes searched per second.
- **Syzygy** tables store exact outcomes for covered endgames.

### How was AI used?

> I’m not a traditional programmer. My strengths are creative direction, breaking a problem into smaller parts and coordinating tools. I used AI extensively to help write and review code, diagnose problems and plan tests. I set the goals, chose which changes to keep and take responsibility for what I publish.
> — Ultra-Titan

## License and acknowledgements

Copyright © 2026 Ultra-Titan. Licensed under [GPL-3.0-only](LICENSE). When redistributing binaries, include the license and provide the corresponding source, including the embedded weights, lockfile and build instructions.

Thanks to **Koivisto 9.0** for the published match comparison, **Stockfish** for reference testing, **Fastchess** and **Cute Chess** for match and interface testing, **Bullet** for the training framework, **Leela Chess Zero** for training data and **shakmaty-syzygy** for endgame probing.

HawkBench uses [Lichess opening data](https://github.com/lichess-org/chess-openings) (CC0). See the [piece-set credits](HawkBench/ui/assets/pieces/LICENSE.txt) and [Chessnut license](HawkBench/ui/assets/pieces/chessnut/LICENSE.txt).
