# HawkBench desktop guide

HawkBench is a standalone Tauri 2 application. It launches RustInHawk or another engine as a separate UCI process. The headless engine builds without Tauri. The desktop package has its own version (0.1.0) and lockfile. The v2.0.0 archive name identifies the bundled engine release.

![HawkBench UCI Mode showing a mate score, move list and evaluation history](docs/analysis.png)

## Platform and build

The desktop CI job tests Windows on `windows-latest`. Windows process supervision uses Job Objects behind `#[cfg(windows)]` in `src/main.rs` and `src/uci_pool.rs`. Linux and macOS desktop builds are unverified in CI. The engine's cross-platform jobs cover the headless binary only.

Build and launch from the repository root on Windows with WebView2 and the Rust MSVC toolchain. Tauri embeds `ui/` directly. No frontend compilation or npm install is required.

```powershell
cargo build --release --locked
cargo run --locked --manifest-path HawkBench/Cargo.toml
```

The development build finds the engine in the root release directory. For distribution build both binaries and put them together. The application embeds the HTML, CSS, JavaScript and piece sets.

```powershell
cargo build --release --locked --manifest-path HawkBench/Cargo.toml
Copy-Item HawkBench/target/release/hawkbench.exe target/release/hawkbench.exe
.\target\release\hawkbench.exe
```

For a packaged installation, extract the whole HawkBench ZIP and keep `hawkbench.exe` beside `rustinhawk.exe`. Choose baseline for general x86-64 compatibility. The moderncpu pair requires x86-64-v3 support. The release app looks beside its executable. Only debug builds also try the repository's engine release directory.

## How the application connects

| Area | Responsibility |
| --- | --- |
| `ui/js/app.js`, `user_mode.js`, `uci_mode.js` | Coordinate the board, play and review views, and engine workspace. The UI uses HTML, CSS and JavaScript modules. |
| `src/main.rs`, `uci_pool.rs`, `job.rs` | Register Tauri commands, manage app data and run async engine jobs with Windows process cleanup. |
| `src/chess_core.rs`, `rules.rs`, `book_eco.rs` | Connect game lines and variants to shared chess, PGN and book code imported from the engine source tree. |
| `src/clock.rs`, `tournament.rs`, `sprt.rs` | Turn clock settings into engine limits, schedule games and calculate match statistics. |
| `src/review_coach.rs`, `coach.txt`, `syzygy_dl.rs` | Generate offline review notes from engine analysis and provide a separate optional tablebase downloader. |

## Playing and reviewing

- **New Game** (Ctrl+N) is available throughout User Mode. Choose an engine or Pass & Play, set a clock, then use the standard position, current board or a custom six-field FEN. Pass & Play alternates sides and takes back one ply at a time.
- **Free Analysis** pauses a running game. Move either side, click an earlier move to branch and use Other lines to revisit variations. Copy PGN includes the variations. Live engine follows the selected ply and shows the score from White's perspective, depth, NPS and the current line.
- **Board Editor** works on a draft. Cancel returns to the previous view. Play from here opens setup for a fresh game, while Analyze position takes the draft to Free Analysis. Return to play restores the suspended game and its clocks within the current session.
- Click the time control to edit it. The preset chips fill the form. Choose **Moves in time** for an editable move count and period. **40/15** adds 15 minutes every 40 moves per side, carrying unused time. **120+1** starts with 120 seconds and adds one second per move. Use testing presets for more clocks, depths or node budgets. Enable separate controls to set time odds for each side. Tournament clocks add another stage at the configured move count. Disable repeat to switch to a final allotment.
- For an untimed engine turn, use **Move now** to request a move. In tournaments this command applies to all untimed boards. Tournament pause takes effect between moves.
- Open **Editor** to paint with a selected piece, drag a piece from the tray, move one on the board, or drop it off the board to remove it. Right-click to erase. Check side, rights and counters before applying the position.
- In **Review**, run a local engine pass and click a move to hear its note or preview the preferred line. Choose a coach and installed voice under **Settings → Sound & Coach**. Voice availability depends on the system.
- The palette button previews board and piece changes alongside the current position. The interface theme applies in both modes.

## Engine workspace

**View** controls panel visibility. Drag the handles or focus them and press the arrow keys. **Reset default layout** restores the original workspace. The console opens under the board. Use **Tournament → View standings** to return to a running match.

**Engines → Manage engines** opens the profile editor. Register only executables you trust. Enter one argument per line. Probe after changing arguments or the working directory, then save and restart. A profile can only use UCI options advertised by that engine. HawkBench manages the opening book.

### Analysis and history

Select a second profile under **Compare** to analyze the same position with two engines. Press Space to start or stop, F to flip and the arrow keys to step or jump. **Engines** offers restart and forced shutdown for analysis. Opening explorer counts refer to named ECO continuations.

Use **View → Evaluation history** or Ctrl+G to detach the graph. The console can also run in its own window. Closing an inspector returns it to the workspace. Click or drag on the graph to move the board. Turn the wheel to zoom, Shift-drag to pan and use **Fit** to show the entire game. **50** shows the halfmove clock and configured thresholds. Positive evaluations favor White. Hover for the exact value and search details. WDL depends on engine support.

### Games and experiments

**Game → New game** creates a single game. Both sides can use the same engine with different temporary options. Chess960 and double Fischer random use indices from 0 to 959. Engines must advertise UCI_Chess960. To castle, move the king onto the participating rook.

**Tournament** runs a match, gauntlet or round-robin. For paired SPRT, use two participants and repeat the opening with colors reversed. Select a game to follow it. Step back to inspect an earlier move or branch to analyze independently. Return to the standings to resume following the live game. Exported annotated PGN includes evaluation, depth and search time where reported.

## Verification

```powershell
cargo build --release --locked
cargo test --locked --manifest-path HawkBench/Cargo.toml
```

Building RustInHawk first lets the desktop handshake test discover the engine. To exercise the User Mode state transitions separately, run `node --test HawkBench/tests/user_mode.mjs` with Node 22.7 or newer.

For a desktop smoke test import the following game into the editor. Review the final mate, scrub back to the queen capture, and switch between modes. The graph and board should track the same ply.

```pgn
1. e4 e5 2. Nf3 Nc6 3. Bc4 d6 4. Nc3 Bg4 5. Nxe5 Bxd1 6. Bxf7+ Ke7 7. Nd5# 1-0
```
