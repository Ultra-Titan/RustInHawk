<div align="center">

<sub><strong>OPEN-SOURCE CHESS ENGINE &nbsp;·&nbsp; RELEASE v1.0.0</strong></sub>

# RustInHawk

*A deterministic chess engine and standalone desktop studio, crafted in Rust.*

<br/>

[![Release](https://img.shields.io/github/v/release/ULTRA-TITAN/RustInHawk?style=for-the-badge&color=EA641D&labelColor=18181B)](https://github.com/ULTRA-TITAN/RustInHawk/releases)
[![CI](https://img.shields.io/github/actions/workflow/status/ULTRA-TITAN/RustInHawk/ci.yml?branch=main&style=for-the-badge&label=CI&labelColor=18181B)](https://github.com/ULTRA-TITAN/RustInHawk/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-GPL--3.0--only-EA641D?style=for-the-badge&labelColor=18181B)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-Edition%202021-F4F4F5?style=for-the-badge&logo=rust&logoColor=F4F4F5&labelColor=18181B)](Cargo.toml)
[![Protocol](https://img.shields.io/badge/Protocol-UCI-F4F4F5?style=for-the-badge&labelColor=18181B)](#uci-options--protocol)

<br/>

<sub>
  <a href="#philosophy">Philosophy</a> &nbsp;·&nbsp;
  <a href="#downloads--quick-start">Downloads</a> &nbsp;·&nbsp;
  <a href="#building-from-source">Build</a> &nbsp;·&nbsp;
  <a href="#uci-options--protocol">UCI Protocol</a> &nbsp;·&nbsp;
  <a href="#architectural-insights">Architecture</a> &nbsp;·&nbsp;
  <a href="#benchmarks--verification">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#faq">FAQ</a> &nbsp;·&nbsp;
  <a href="#acknowledgments">Acknowledgments</a>
</sub>

</div>

---

## Philosophy

**RustInHawk** is built around a straightforward principle: **serious software earns trust through reliability, restraint, and verifiable results.**

Rather than chasing gimmicks or shipping fragile builds, every milestone is grounded in deterministic behavior, strict safety guarantees, and repeatable testing. Complexity is kept where it belongs—and stripped away where it gets in the user's way.

To honor that boundary, RustInHawk ships as **two independent, self-contained executables**:

- **`rustinhawk`** — A lean, console-only UCI engine with minimal dependencies, designed to drop cleanly into chess interfaces, analysis tools, and automated tournament runners.
- **`rustinhawk-gui`** — A standalone desktop studio for playing, reviewing games, analyzing positions, and managing PGN/FEN workflows with no external setup required.

---

## Downloads & Quick Start

Prebuilt Windows x86-64 binaries are available on the [**Releases**](https://github.com/ULTRA-TITAN/RustInHawk/releases) page. Both executables embed the default neural network weights (`titan_trained_v3.nnue`) directly and run out of the box with no extra downloads.

### Choosing the Right Release Tier

| Release Tier | Compiler Target | Recommended For |
| :--- | :--- | :--- |
| **`windows-x86_64-moderncpu`** | `-C target-cpu=x86-64-v3` | **Modern x86-64 PCs** supporting AVX, AVX2, BMI1, BMI2, F16C, FMA, LZCNT, MOVBE, and XSAVE (roughly Intel Haswell 2013+ / modern AMD). |
| **`windows-x86_64-baseline`** | `-C target-cpu=x86-64` | **Older or general x86-64 PCs** where `moderncpu` cannot execute. Still detects and uses AVX2 automatically at runtime when supported. |

Each release includes:

- **2 combined `.zip` bundles** (one per tier), containing both `rustinhawk` and `rustinhawk-gui` alongside `README.md` and `LICENSE`.
- **4 standalone `.exe` binaries**, if you only need the headless UCI engine or the desktop GUI.
- **`SHA256SUMS.txt`** for checksum verification.

### Running RustInHawk

- **Desktop Studio:** Launch `rustinhawk-gui-*.exe` directly to play against the engine (adjustable strength `0–100%`), run interactive analysis, edit positions, and import/export PGN or FEN.
- **UCI Interfaces** *(Arena, CuteChess, Banksia, En Croissant, Fastchess)*: Point your interface directly to the headless `rustinhawk-*.exe`. Invoking it with **no arguments** starts the UCI loop automatically.
- **Command-Line Utilities** *(headless binary only)*:

  ```powershell
  .\rustinhawk.exe           # Start UCI protocol loop (default)
  .\rustinhawk.exe --uci     # Explicit UCI mode
  .\rustinhawk.exe --perft   # Run Startpos perft(5) & Kiwipete perft(4)
  .\rustinhawk.exe --bench   # Run deterministic 44-position depth-12 benchmark
  .\rustinhawk.exe --help    # Display CLI usage
  ```

> [!NOTE]
> `rustinhawk-gui` targets `windows_subsystem = "windows"` so launching it never flashes an empty console window. Consequently, `--help`, `--perft`, and `--bench` produce terminal output only in the headless `rustinhawk` binary.

### Runtime Requirements & Optional Assets

- **Windows C++ Runtime:** Release builds link Microsoft's standard dynamic C++ runtime. Most Windows 10/11 systems already include it; if Windows reports a missing `VCRUNTIME140.dll`, install Microsoft's official Visual C++ v14 Redistributable (x64): [`vc_redist.x64.exe`](https://aka.ms/vc14/vc_redist.x64.exe).
- **Neural Network Weights:** Default weights (`titan_trained_v3.nnue`, ~6.3 MB) are embedded inside both executables. Compatible external `TTNN v2` networks can optionally be loaded via `EvalFile` or the GUI Engine tab.
- **Opening Book *(Optional)*:** Built-in opening lines and opening classification are included. Placing a standard Polyglot `book.bin` beside the executable (or in the working directory) enables automatic detection; custom books can be selected via `BookFile`.

---

## Building from Source

Requires the [Rust toolchain](https://rustup.rs/) (Edition 2021). `Cargo.lock` is tracked in the repository for `--locked` builds.

### Headless UCI Engine

The default target builds strictly the headless engine (sole direct runtime dependency: `chrono`, used for PGN export timestamps; zero GUI or file-dialog crates).

```powershell
# Portable baseline build (broad x86-64 compatibility; runtime AVX2 dispatch)
$env:RUSTFLAGS = "-C target-cpu=x86-64"
cargo build --release --locked

# Modern CPU build (AVX2 / BMI2 / FMA)
$env:RUSTFLAGS = "-C target-cpu=x86-64-v3"
cargo build --release --locked

# Local-only native build (tuned strictly to the host CPU — do not redistribute)
$env:RUSTFLAGS = "-C target-cpu=native"
cargo build --release --locked
```

### Desktop GUI

```powershell
$env:RUSTFLAGS = "-C target-cpu=x86-64"
cargo build --release --locked --features gui
```

> [!TIP]
> On Windows PowerShell 5.1 (and PowerShell versions prior to 7.5), setting `$env:RUSTFLAGS = ""` **deletes** the variable rather than assigning an empty value, causing Cargo to fall back to any local `.cargo/config.toml`. Always pass an explicit flag such as `-C target-cpu=x86-64` for distributable builds.

### Verification Suite

```powershell
cargo test --locked --release                 # Headless unit tests + live UCI transcript tests
cargo test --locked --release --features gui  # Full suite including GUI state, geometry & audio tests
```

---

## UCI Options & Protocol

RustInHawk implements the Universal Chess Interface (UCI), supporting `go searchmoves`, `go mate N` (clamped to `1..=32` moves), `go nodes`, `go depth`, `go movetime`, `go infinite`, and full `go ponder` / `ponderhit` publication lifecycles.

| Option | Type | Default | Range / Values | Description |
| :--- | :--- | :--- | :--- | :--- |
| `Hash` | `spin` | `64` | `1` – `2048` | Transposition table size in MiB (floored to the largest fitting power of two). |
| `Threads` | `spin` | `1` | `1` – `64` | Number of persistent Lazy SMP search threads. |
| `Move Overhead` | `spin` | `20` | `0` – `5000` | Safety margin in milliseconds subtracted from timed moves to prevent flagging. |
| `Ponder` | `check` | `false` | `true` / `false` | Advertises pondering support to UCI-compatible GUIs. |
| `Clear Hash` | `button` | — | — | Clears the transposition table along with all move-ordering and correction histories. |
| `Strength` | `spin` | `100` | `0` – `100` | Playing strength (`100` = full strength; `< 100` applies depth scaling and softmax selection). |
| `OwnBook` | `check` | `false` | `true` / `false` | Enables opening book probing on timed searches (bypassed for `searchmoves`, `depth`, `nodes`, `infinite`, and `ponder`). |
| `BookFile` | `string` | `<auto>` | path / `<auto>` / `<embedded>` | Path to an external Polyglot `.bin` book, auto-detection, or built-in opening lines only. |
| `EvalFile` | `string` | `<embedded>` | path / `<embedded>` | Path to an external `TTNN v2` (`.nnue`) file, or restores the embedded weights. |

<details>
<summary><strong>Sample UCI Session</strong></summary>

<br/>

```text
> uci
< id name RustInHawk 1.0
< id author Ultra-Titan
< ...
< uciok
> setoption name Threads value 4
> setoption name Hash value 128
> isready
< readyok
> position startpos moves e2e4 c7c5
> go depth 12
< info depth 12 seldepth 19 score cp 34 nodes ... pv g1f3 d7d6 ...
< bestmove g1f3 ponder d7d6
> quit
```

</details>

---

## Architectural Insights

```text
┌──────────────────────────────────────────────────────────────────────┐
│                           RustInHawk Core                            │
├───────────────────┬──────────────────────┬───────────────────────────┤
│    Chess Core     │   TTNN v2 NNUE Eval  │     Lazy SMP PVS Search   │
│ • Bitboards +     │ • (8×768 → 512)×2→8  │ • Persistent SmpPool +    │
│   Magic Sliders   │ • SCReLU Activation  │   Mate-Safe Voting        │
│ • Incremental     │ • Lazy Dual-Persp    │ • Fractional LMR (1024)   │
│   Zobrist + 5     │   Accumulator Stack  │ • 6-Table Residual-Gravity│
│   Sub-Hashes      │ • SoA Finny Table    │   Correction History      │
│ • Legal EP Hash   │ • Overflow-Safe      │ • Threat / Pawn / Capture │
│ • Cuckoo Cycle    │   AVX2 + Scalar      │   & 1/2/4-Ply ContHist    │
│   Detection       │ • OCB / Fortress     │ • Lockless 4-Way XOR TT   │
│ • Staged Picker   │   Endgame Scaling    │ • Pin & Promo-Aware SEE   │
└───────────────────┴──────────────────────┴───────────────────────────┘
```

### Core Subsystems

- **Board Representation & Move Generation** (`src/chess/`)  
  Magic bitboard sliding-piece lookups, incremental Zobrist hashing paired with five structural sub-hashes (`pawn`, `non_pawn[2]`, `minor`, `major`), legal-capture-gated en passant hashing for accurate repetition identity, Marcel van Kervinck's 8192-slot cuckoo hash table for upcoming repetition detection, and O(1) pseudo-legal move validation.

- **NNUE Evaluation** (`src/eval/nnue.rs`)  
  Custom `TTNN v2` binary format (`6,309,000` bytes) implementing a king-bucketed, horizontally mirrored `(8×768 → 512)×2 → 8` SCReLU architecture. Weights are 64-byte aligned, fed through a lazy dual-perspective accumulator stack and per-worker SoA Finny Table cache on king-bucket/mirror crossings, and evaluated via overflow-safe AVX2 kernels with runtime CPU dispatch and portable scalar fallback. External loading uses a single bounded file handle with strict format and output-weight validation.

- **Search, Pruning & Move Ordering** (`src/search/`)
  - Iterative-deepening Principal Variation Search with aspiration windows and compile-time `PvNode` / `NonPvNode` specialization.
  - Pruning and extensions: threat-aware correction-scaled Reverse Futility Pruning, Razoring, verified Null Move Pruning, ProbCut, Internal Iterative Reduction, Late Move / Futility / History / SEE pruning, Singular / Double / Negative extensions, Multi-Cut, and hindsight depth adjustments.
  - Fixed-point fractional Late Move Reductions (`LMR_SCALE = 1024`) with deeper/shallower re-search modulation.
  - Zero-allocation lazy `MovePicker` using in-place `bad_noisy` compaction, pin- and promotion-aware Static Exchange Evaluation, threat/pawn/capture/1-2-4-ply continuation histories, and a 6-table residual-gravity `CorrectionHistory`.
  - Lockless 4-way 64-byte-aligned atomic `TranspositionTable` with `Release`/`Acquire` XOR key verification.
  - Persistent `SmpPool` with detached session resources—shrinking `Hash` or swapping `EvalFile` releases stale allocations immediately—paired with convergence-gated, mate-safe thread voting and exclusive search lifecycle locking.
  - Phase-aware `TimeManager` handling cyclic, Fischer increment, and sudden-death controls alongside `nodesTm` concentration scaling, `falling_eval` extensions, and opponent time-trouble exploitation.

- **Desktop Studio** (`src/gui/`)  
  Built on `egui` / `eframe` with a `wgpu` renderer. Features turn-anchored monotonic clocks, Fischer increment from move 1, per-ply undo clock restoration, directional material-based timeout adjudication, live history review that stays anchored during active engine moves, a position editor, PGN/FEN import/export preserving metadata and declared results, five convex procedural vector piece sets, and zero-copy synthesized WAV audio.

---

## Benchmarks & Verification

All checks below were executed on `v1.0.0` *(Intel Core i5-12450HX, Windows 11 x64)*.

### Determinism, Move Generation & Compliance

| Check | Specification | Result |
| :--- | :--- | :--- |
| **Perft (Startpos)** | Depth 5 | `4,865,609` nodes *(exact)* |
| **Perft (Kiwipete)** | Depth 4 | `4,085,603` nodes *(exact)* |
| **Frozen `--bench`** | 44 FENs, Depth 12, Hash 16 MiB, 1T | **`3,144,397` nodes** *(bit-exact across both tiers)* |
| **UCI Compliance** | `fastchess --compliance` *(bare launch)* | **40 / 40 passed** *(both tiers)* |
| **Test Suite (Headless)** | `cargo test --locked --release` | **99 / 99 passed** *(96 unit + 3 live UCI transcript)* |
| **Test Suite (GUI)** | `--features gui` *(default parallel runner)* | **108 / 108 passed** *(105 unit + 3 live UCI transcript)* |

### Release Tier Throughput (`--bench`, 1 Thread)

Measured across 3 alternating runs over the identical `3,144,397`-node benchmark:

| Build Tier | Median Time | Median Speed | Relative |
| :--- | ---: | ---: | ---: |
| `windows-x86_64-baseline` *(`x86-64` + runtime AVX2 NNUE)* | 1,916 ms | 1.64 Mnps | 1.00× |
| `windows-x86_64-moderncpu` *(`x86-64-v3`)* | 1,852 ms | 1.70 Mnps | **+3.5%** |

### Playing Strength Reference

Standardized paired match results against full-strength **Stockfish 19** will be published here once finalized.

> **Status:** *To be posted.*

---

## FAQ

<details>
<summary><strong>Did you use AI to build RustInHawk?</strong></summary>

<br/>

**Yes — transparently and deliberately.** I am not a traditional programmer; my strengths lie in creative direction, ideation, and understanding how to work effectively with AI. My aim is to use AI tools to produce stable, reliable, thoroughly tested software rather than low-effort slop. While AI handled much of the code generation, the overall direction, design decisions, quality standards, and final control remained firmly in my hands throughout.

</details>

<details>
<summary><strong>Why does the engine report less Hash memory than requested (e.g., 48 MiB → 32 MiB)?</strong></summary>

<br/>

The transposition table uses power-of-two bitmask indexing (`key & mask`) for fast bucket lookups, so non-power-of-two requests are floored to the nearest power of two (`16`, `32`, `64`, `128`, `256`, `512`, `1024`, `2048` MiB). The GUI displays both the requested and actual allocated capacity.

</details>

<details>
<summary><strong>Do I need to download the NNUE file or an opening book separately?</strong></summary>

<br/>

No. `titan_trained_v3.nnue` is compiled directly into both `rustinhawk` and `rustinhawk-gui`, and built-in opening lines are included. External `TTNN v2` networks and Polyglot `.bin` books are entirely optional.

</details>

<details>
<summary><strong>What are the known intentional trade-offs in v1.0.0?</strong></summary>

<br/>

- **Quiescence stalemate:** Checked selectively when the side to move has only king and pawns, rather than generating all quiet moves at every qsearch node.
- **Quiescence / ProbCut promotions:** Restricted to Queen and Knight promotions for speed; main search and check evasions generate all four promotion types.
- **Rule-50 TT policy:** Score reuse and storage are suppressed starting at halfmove clock `89` to mitigate clock-dependent contamination while preserving TT hit rates.
- **SEE pin model:** Uses a fast static initial pin model (omits rare newly exposed three-piece battery pins mid-exchange).
- **`go mate N`:** Runs a bounded selective search (clamped to `1..=32` moves) and cannot mathematically prove the non-existence of a mate.
- **GUI timeout adjudication:** Uses directional material-based checks rather than full FIDE dead-position helpmate reachability proofs.

</details>

<details>
<summary><strong>Why doesn't <code>rustinhawk-gui.exe --bench</code> print anything in PowerShell or CMD?</strong></summary>

<br/>

Release GUI builds enable `#![windows_subsystem = "windows"]` so double-clicking the application does not open a stray console window. Use the headless `rustinhawk.exe` binary for UCI sessions, `--perft`, `--bench`, and `--help`.

</details>

---

## Acknowledgments

- **[Chess Programming Wiki](https://www.chessprogramming.org/)** — Reference documentation for bitboards, magic sliders, PVS, LMR, SEE, and modern search techniques.
- **[Stockfish](https://stockfishchess.org/)** — Used as the reference engine for testing, and via the Stockfish-evaluated Lichess position database on Hugging Face used to train `titan_trained_v3.nnue`.
- **[Bullet](https://github.com/jw1912/bullet)** — Feature layout conventions for the king-bucketed, mirrored SCReLU architecture.
- **Marcel van Kervinck** — The cuckoo hash table algorithm used for upcoming repetition detection.
- **Polyglot** — Standard `.bin` opening book format and Zobrist key specification.
- **[fastchess](https://github.com/Disservin/fastchess)** — UCI compliance verification and automated match execution.
- **Rust Ecosystem** — [`egui` / `eframe`](https://github.com/emilk/egui), [`wgpu`](https://github.com/gfx-rs/wgpu), [`rodio`](https://github.com/RustAudio/rodio), [`rfd`](https://github.com/PolyMeilex/rfd), [`arboard`](https://github.com/1Password/arboard), and [`chrono`](https://github.com/chronotope/chrono).
- **AI-Assisted Development** — AI tooling assisted throughout implementation, auditing, and iterative verification under human direction.

---

<div align="center">

<sub>Licensed under the <strong>GNU General Public License v3.0 only</strong> (<a href="LICENSE">LICENSE</a>) &nbsp;·&nbsp; Created by <strong>Ultra-Titan</strong></sub>

</div>
