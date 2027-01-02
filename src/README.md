# RustInHawk 2.0.0 core engine

RustInHawk is a CPU chess engine. A chess interface sends it a position and a search budget over standard input. The engine reports what it is thinking on standard output, then replies with a move. This text protocol is called UCI.

## Follow one move

Run the default engine binary with no arguments or with `--uci`. Send each line separately, waiting for `uciok` after `uci` and `readyok` after `isready`.

```text
uci
isready
ucinewgame
position startpos moves e2e4 e7e5
go depth 8
```

1. **Rebuild the board.** The engine starts from the initial position and plays the two moves, checking legality. Replaying the moves preserves earlier positions that can matter for a draw. A FEN alone describes a position without that earlier sequence.
2. **Choose candidates.** White is now to move. The engine generates legal moves and keeps one available in case the search stops early. A `searchmoves` list restricts this choice. An enabled opening book can answer eligible timed requests directly.
3. **Look ahead.** Search starts shallow and repeats at increasing depth. Each worker makes a move, considers the opponent's best response, then undoes the move. The transposition table lets workers reuse information when different sequences reach the same position.
4. **Score positions.** At the horizon, the engine follows selected tactical moves to avoid judging an exchange halfway through. Its embedded NNUE network (stored in RustInHawk's custom binary `TTNN v3` format, Layout 4) estimates the position from the side to move. Workers reuse the parts of the calculation that stayed the same.
5. **Return a decision.** Here the depth limit is eight half-moves. In a clock game, the time manager also weighs remaining time, increment, moves to the next time control and how stable the best move has been. The engine combines completed results, checks the final line and prints `bestmove`.

In an `info` line, `score cp` is in hundredths of a pawn, `score mate` reports a mate distance in moves, and `pv` is the principal variation, the continuation currently expected. A reply such as `bestmove g1f3 ponder b8c6` suggests a move and a possible response. The interface supplies the next position. Send `stop` to end analysis or `quit` to exit.

**Which network plays?** The engine loads the embedded SB200 network at startup. Use `setoption name EvalFile value <embedded>` to restore it. To override it, send `setoption name EvalFile value model.nnue` with the actual file path before `isready`. Check the load diagnostic. A failed load leaves the previous network active.

## From a search request to a score

`uci.rs` owns the last accepted position. A new `go` snapshots it for search and leaves the command reader available for `isready`, `ponderhit` and `stop`. Set options between searches. The tournament defaults are one thread, 64 MiB of hash, 20 ms Move Overhead, full strength, pondering off and opening books off.

1. **Root.** The engine intersects legal moves with any `searchmoves` restriction before applying local tablebases. A restricted root cannot publish a score for the unrestricted position in the transposition table.
2. **Iterations.** A narrow aspiration window around the previous score saves work when the score is stable. A result outside that window triggers another search with wider bounds. Lazy SMP helpers search independently using the same transposition table. Only completed iterations can contribute a vote.
3. **Inside the tree.** Principal variation search examines the first candidate with a full window. Later moves can be tested with a narrow window and searched again when they improve the score. The move picker combines a cached move, tactical moves, quiet histories and exchange estimates. Quiescence extends tactical sequences at the horizon and searches legal evasions in check.
4. **Stopping.** Between iterations the time manager adjusts a soft target using score movement, best-move stability and the fraction of nodes spent on the leading move. Workers also poll a hard deadline inside the tree. The coordinator joins the search results, checks the chosen line against legal moves and reports final statistics.

For a repeating control, send the number of moves remaining **for the side to move**, updating it each turn. The following examples are independent requests with times in milliseconds.

```text
go wtime 900000 btime 900000 movestogo 40
go wtime 120000 btime 120000 winc 1000 binc 1000
go depth 12 searchmoves e2e4 d2d4
```

The last example assumes the initial position. A fixed node or depth limit is useful for repeatability. Wall-clock searches also depend on scheduling and I/O.

## Tournament behavior

- **Limits.** Negative clock times and increments are clamped to zero. `movestogo 0` means sudden death. Depth, mate distance and node count must be positive. Malformed or out-of-range limits produce an `info string` diagnostic and a depth-one fallback that still honors `searchmoves`. Only an empty legal root returns `bestmove 0000`. Explicit infinite and ponder requests retain their publication rules.
- **Pondering.** Node, depth and mate limits still bound computation. A completed ponder result waits for `ponderhit` or `stop`. During live pondering the time cutoff is suspended. On a hit the clock includes elapsed ponder time. Explicit `go infinite` still requires `stop`.
- **Time.** The clock starts when the input loop receives the command, before parsing, dispatch and worker preparation. Clock allocation reserves Move Overhead plus a jitter margin for polling, worker synchronization and output. Fixed movetime caps these deductions for short requests. Workers normally publish every 2,048 nodes, dropping to 256, 64 and 16 near the deadline and one near a node limit. If the remaining game clock cannot cover the reserve, elapsed preparation and recent worker startup delay, UCI immediately returns a legal table move or the first permitted move without inventing an evaluation. The startup estimate halves on each skipped dispatch and resets on a new game. Scheduling delays and blocked output can still cause overruns.
- **Recovery.** A failed search-thread launch reports the error and selects the first permitted legal move (0000 for an empty root). Ponder and infinite searches still wait for publication. The engine reports and skips invalid UTF-8 lines. A malformed position leaves the last valid board intact. Supply four to six fields after `position fen` and introduce any move list with `moves`.
- **Local tables.** SyzygyPath reports accepted WDL and DTZ files and maximum material size. Registration checks metadata. Actual reads happen during probing, so these counts cannot establish complete coverage.
- **Resources.** A rounded-down Hash request reports requested and allocated MiB. Threads reports the provisioned total including the main worker and any creation failure. Small budgets and forced moves can use fewer workers. With OwnBook off, startup does not look for a book. Enabling it or setting BookFile initializes the book.
- **Network safety.** Both accepted header flags (1 and 3) require an independent per-lane check. The loader bounds bias, up to 32 piece-square contributions from one bucket, 120 pawn pairs and 256 directed attacks. It tightens inconclusive bounds using the largest distinct weights. If a global proof fails, the stack tracks a conservative sum of absolute row maxima for the active features and bias in each perspective. If either exceeds 32,767, it recomputes in 32 bits and excludes the clipped result from future incremental updates. Static evaluation uses widened sums for these networks. Oversized positions use a widened refresh.

## Local Syzygy tables

Set `SyzygyPath` to local directories separated by `;` on Windows or `:` on Unix. Use `<empty>` to unload. A failed registration leaves the preceding configuration in place. The engine does not download tables. Include the lower material classes reachable by captures or promotions.

- **Eligibility.** Positions with castling rights are excluded. The effective limit is the smaller of `SyzygyProbeLimit` (0–7, default 5) and the largest registered material class. Zero disables probing. The engine skips new probes with less than 100 ms left on the hard deadline. An operating system read already in progress can still block.
- **Root.** Distance to zeroing (DTZ) measures progress toward a capture or pawn move. The filter ranks all allowed moves before removing any. Mate takes precedence. An opponent's legal reply that would create a third occurrence caps an otherwise winning rank at a draw. A second occurrence alone does not. A rounded, uncertain win retains drawing alternatives. A missing child result cancels the entire filter.
- **Interior.** At or above `SyzygyProbeDepth` (1–100, default 1), win/draw/loss (WDL) scores sit outside ordinary evaluations and below mate scores. With `Syzygy50MoveRule=true` the interior probe requires a zero halfmove clock and treats cursed wins and blessed losses as draws. Disabling it uses theoretical outcomes. UCI `tbhits` aggregates successful probes across workers and root moves.

## TTNN v3, Layout 4

TTNN v3 is RustInHawk's custom binary NNUE weight format. The engine embeds `ttnn3_sb0200.nnue` and applies the same validation to external files. The file is **46,787,776 bytes**. Its 160-byte header contains the ASCII magic `TTNN`, 23 little-endian 32-bit fields including version 3, flags and layout ID 4, then a 64-byte king-bucket map. [The header writer](eval/nnue.rs) defines the exact field order.

| Offset in bytes | Payload in file order | What contributes to a position |
| ---: | --- | --- |
| 160 | 12,288 × 512 `i16` | One of 16 king buckets, each with 768 piece-square (PSQ) rows |
| 12,583,072 | 1,488 × 512 `i16` | Unordered pawn pairs on the same or adjacent files, including mixed colors |
| 14,106,784 | 512 `i16` | Bias added once to each perspective |
| 14,107,808 | 63,688 × 512 `i8` | Directed attacks on occupied squares, including defenses. Kings block rays but cannot be endpoints |
| 46,716,064 | 8 × 8,964 bytes | One dense head per material bucket, each mapping 512 → 16 → 32 → 1 |

**Accumulators.** Orient Black by flipping ranks and swapping colors, then mirror files if the friendly king is on files e–h. Each perspective sums the active rows and bias. A worker updates changed rows from a computed ancestor, reusing cached sums when the king changes bucket or flank. Header bit 0 requires mirroring. Bit 1 is an exporter certificate, independently checked by the engine. SB200 has flags 1. If the global bound is inconclusive, active-row bounds decide whether the result fits `i16`. An unproven position gets an exact `i32` refresh.

**Forward pass.** Split each perspective into two halves, clamp each lane to `0..255` (`QA=255`) and combine corresponding lanes with `(a * b + 256) >> 9` (`ACTIVATION_MAX=127`). Concatenate the mover's 256 outputs first. Select `min(7, (piece_count - 2) / 4)` using integer division. Each hidden layer uses signed byte weights and a 32-bit bias, shifts right by six and clips to 0–127. The final dot product uses signed 16-bit weights. Compute `(dot + bias) * 400 / 16256` in signed 64-bit arithmetic, clamp to ±25,000 cp, then apply **0.65×** as `cp * 65 / 100`. Both divisions truncate toward zero. Search corrections are separate from this network score.

**CPU selection.** On x86-64, the stack selects AVX2 with POPCNT, BMI1 and BMI2 when available, then AVX2 alone, otherwise scalar. Other architectures use scalar inference. The sparse AVX2 head skips zero L2 input blocks. AVX-VNNI requires a build explicitly targeting `avxvnni`. Keep CPU-specific builds on compatible machines.

## Data flow and ownership

```text
main
 ├── bench ── perft → chess::movegen
 │         └── fixed-depth suite → search::Engine
 └── uci ─── current Board, options, opening book, search thread
             └── Engine ── shared network, transposition table, time control
                 ├── main worker
                 └── helper pool
                     each worker → private Board, histories, PV, NnueStack
                          root → negamax → quiescence
                              ↘ move picker + exchange estimates
                              ↘ evaluation → features + integer kernels
```

The input loop keeps reading commands during search. A search uses a snapshot of the interface position. Workers share immutable weights and a writable table of search results, but each follows its own line on its own board. A worker's **accumulator** holds partial neural sums for both colors. Undoing a move restores board state and steps back through the accumulator stack.

Three kinds of history serve different purposes. Board hashes record actual positions for repetition. Search histories learn which moves to try early and how to correct an evaluation. The transposition table stores a move, a raw evaluation and a score or bound for a position. `ucinewgame` resets the board, table, heuristics and time-management state.

## Source guide

### Entry points and formats

| File | Responsibility and mechanics | Connections |
| --- | --- | --- |
| [main.rs](main.rs) | Dispatches headless UCI, help, perft and bench. | Calls the protocol loop or diagnostics with no desktop dependencies. |
| [uci.rs](uci.rs) | Parses commands, replays legal moves, manages engine options and runs search on a separate thread. Coordinates result publication for infinite and ponder searches. | Connects the current board, book, network loader, limits and search callbacks to stdin/stdout. |
| [bench.rs](bench.rs) | Counts legal move paths and runs a fixed 44-position search suite, resetting game state between positions. | Calls move generation directly for perft and the engine with embedded weights for bench. |
| [book.rs](book.rs) | Builds weighted opening lines and reads sorted 16-byte Polyglot entries by key. Decodes external moves against legal candidates. | UCI controls book selection and use. Polyglot keys are separate from internal repetition keys. |
| [pgn.rs](pgn.rs) | Converts legal moves to and from algebraic notation, parses game tags and main-line moves, and exports PGN. | Uses the board and legal generator for disambiguation. UCI uses coordinate moves instead. |

### Position and rules

| File | Responsibility and mechanics | Connections |
| --- | --- | --- |
| [chess/mod.rs](chess/mod.rs) | Groups the four chess modules and re-exports common types and move functions. | Shared interface for protocol, evaluation and search. |
| [chess/bitboard.rs](chess/bitboard.rs) | Represents square sets as 64-bit words. Defines pieces, packed moves, Zobrist keys and once-initialized attack tables, including magic lookups for sliding pieces. | Supplies board updates, move generation, exchange evaluation and neural features. |
| [chess/board.rs](chess/board.rs) | Maintains piece bitboards, a square-by-square mailbox, clocks, rights, hashes and undo records. Parses FEN and checks draw conditions. | Search makes and unmakes moves here. Legal en passant availability affects the internal position key. |
| [chess/movegen.rs](chess/movegen.rs) | Fills fixed-capacity move lists sized for up to 586 pseudo-legal entries including custom positions, generates captures, quiets and check evasions, and checks legality. Also implements coordinate lookup and recursive perft. | Feeds root search, the staged picker, UCI and notation helpers. |
| [chess/cuckoo.rs](chess/cuckoo.rs) | Looks up reversible moves by differences between position hashes and checks occupancy and king safety. | Lets negamax recognize a possible upcoming cycle using board history and distance from the root. |

### Search infrastructure

| File | Responsibility and mechanics | Connections |
| --- | --- | --- |
| [search/mod.rs](search/mod.rs) | Exposes the engine, static exchange routines and table types. | Entry point for bench and UCI. |
| [search/timemgr.rs](search/timemgr.rs) | Parses `go` limits, budgets clock time and adapts the soft target to score changes, move stability and root node shares. | The main search checks iterations. Workers poll shared stop, node and hard time limits. |
| [search/transposition.rs](search/transposition.rs) | Packs four entries per bucket. Uses atomic data and key-XOR-data words, generation and depth for replacement, and ply-adjusted mate scores. | Shared by workers. The score policy permits reuse and storage below halfmove clock 89. |
| [search/picker.rs](search/picker.rs) | Stages the table move, favorable tactical moves, killers, countermove, quiets and deferred captures. Has separate evasion, quiescence and ProbCut paths. | Combines generated moves, history scores and exchange tests for recursive search. |
| [search/see.rs](search/see.rs) | Estimates a sequence of exchanges on one square, accounting for revealed attacks, pins, promotions and en passant. | The picker and pruning code use threshold tests. The full exchange score is also available. |
| [search/heuristics.rs](search/heuristics.rs) | Defines ordering histories, bounded updates and correction tables indexed by position features and move context. | Workers use these to rank moves and adjust raw evaluations. |

### Search execution

| File | Responsibility and mechanics | Connections |
| --- | --- | --- |
| [search/engine/mod.rs](search/engine/mod.rs) | Owns engine state, session coordination, legal root filtering, iterative deepening and aspiration retries around the previous score. | Starts workers, consumes time feedback, combines results and returns a move and line. |
| [search/engine/root.rs](search/engine/root.rs) | Searches one root depth, promotes the best candidate for the next iteration and reconstructs lines. Also contains reduced-strength selection and opposite-colored bishop scaling. | Called by main and helper searches. Calls negamax for each candidate. |
| [search/engine/alphabeta.rs](search/engine/alphabeta.rs) | Implements principal variation search, draw and mate bounds, null-move pruning, ProbCut, singular verification, extensions and late-move reductions. | Shares the quiescence mobility check before reverse futility cutoffs and null moves. An available repetition sets a draw floor across early exits. Workers suppress draw-band table writes when the subtree encountered a repetition or cycle. |
| [search/engine/qsearch.rs](search/engine/qsearch.rs) | Compares the current evaluation with selected tactical continuations. Searches evasions in check. Outside check, a safe pawn push can prove mobility immediately. Otherwise it checks for a legal move before accepting a static score, including when pieces are pinned. | Uses worker evaluation, exchange pruning and table bounds. Tactical promotions outside check are queen and knight. |
| [search/engine/worker.rs](search/engine/worker.rs) | Prepares reusable worker state, batches node counts, pairs board moves with neural stack updates and maintains local history and PV data. | Provides shared operations for root, negamax and quiescence. |
| [search/engine/syzygy.rs](search/engine/syzygy.rs) | Ranks root moves by DTZ and caps a win at a draw if the opponent can claim threefold repetition on the next reply. Preserves drawing alternatives to uncertain wins and provides WDL bounds below mate scores. Incomplete root probes leave the move list intact. | Workers share tables, a hit counter and a deadline. Root and interior probes require at least 100 ms of remaining hard budget or an untimed search. |
| [search/engine/smp.rs](search/engine/smp.rs) | Runs persistent Lazy SMP helpers with staggered depths, collects completed votes, prioritizes mating scores and checks the chosen line by replay. | Coordinates with the main search through jobs, condition variables and shared cancellation. |
| [search/engine/tests.rs](search/engine/tests.rs) | Exercises mate finding, stopping, worker reuse, restricted searches, evaluation and search regressions. | Tests both engine entry points and internal worker behavior. |

### Neural evaluation

| File | Responsibility and mechanics | Connections |
| --- | --- | --- |
| [eval/mod.rs](eval/mod.rs) | Exposes the features and network modules, static evaluation, network and stack types. | Interface used by search and configuration. |
| [eval/features.rs](eval/features.rs) | Orients squares by color and king flank, then indexes 12,288 king-bucketed piece-square features, 1,488 pawn pairs and 63,688 directed threats. | Supplies feature IDs and the material bucket to the evaluator. |
| [eval/nnue.rs](eval/nnue.rs) | Defines RustInHawk's custom binary NNUE format (`TTNN v3`, Layout 4: 16-bucket PSQ + pawn-pair + directed-threat inputs, 512 lanes/POV, 8 material heads), embeds SB200, validates header and byte length, and reads or serializes weights. | UCI loads networks here. Workers share the resulting immutable tensors. |
| [eval/nnue/stack.rs](eval/nnue/stack.rs) | Lazily updates two 512-lane accumulators from changed pieces and attack relations. Collects active-row bounds alongside feature IDs and shares pawn-pair and threat enumeration when both king views are unchanged. Caches piece-square sums by king orientation and separate pawn-pair and threat sums by color and flank. | Converts board changes to kernel updates. Also supports full refresh and feature dumps. |
| [eval/nnue/kernels.rs](eval/nnue/kernels.rs) | Implements scalar and AVX2 updates, rounded pairwise products and a 512 → 16 → 32 → 1 integer head selected from eight material buckets. | The stack selects scalar or AVX2 at runtime and passes the side to move first. AVX2 skips zero L2 blocks. Explicit AVX-VNNI targets use the same sparse indices. Both net sources use the header scales (400 and 16,256), clamp to +/-25,000 cp, then apply `cp * 65 / 100` with truncation toward zero. |
| [eval/nnue/tests.rs](eval/nnue/tests.rs) | Checks indexing, byte round trips, color symmetry, network switching and incremental parity through random moves and special cases. | Compares stack results with full recomputation. Kernel-specific parity tests live beside the kernels. |

## Reproduce the reference checks

From the checkout root with stable Rust and the tracked lockfile, run the following in PowerShell. On Unix use `./target/release/rustinhawk` for the executable. No external book or table directory is required.

```powershell
cargo check --locked --all-targets
cargo test --release --locked
cargo build --release --locked
./target/release/rustinhawk.exe --perft
./target/release/rustinhawk.exe --bench
```

For the seven optional local probes, set `SYZYGY_PATH` to a directory with KBBvK WDL and `SYZYGY_DTZ_PATH` to one with KQvK WDL and DTZ. With a combined directory already assigned to `SYZYGY_PATH`, use the following commands.

```powershell
$env:SYZYGY_DTZ_PATH = $env:SYZYGY_PATH
cargo test --release --locked local_ -- --ignored
```

The local tests exercise selected positions and repetition histories. They cannot establish full table coverage.

| Command | What it measures | Current reference |
| --- | --- | --- |
| `rustinhawk --perft` | Legal move paths without neural evaluation or search pruning | Initial position at depth 5 gives 4,865,609. Kiwipete at depth 4 gives 4,085,603. |
| `rustinhawk --bench` | Search with one thread, 16 MiB hash, depth 12 and embedded SB200 | 4,537,735 total nodes. Elapsed time and nodes per second vary by machine and load. |

The benchmark starts its own engine. Loading an external `EvalFile` in another UCI session does not change it. For protocol-level checks, see the [executable tests](../tests/uci.rs).
