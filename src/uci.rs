//! Own the UCI position, options and active search handle on the input thread.
//! Each search receives a board snapshot. Separate publication and cancellation
//! signals let ponder and infinite requests hold a completed result until release.

use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::chess::bitboard::{Move, SplitMix64};
use crate::chess::board::Board;
use crate::book::OpeningBook;
use crate::eval::nnue::NnueNet;
use crate::chess::movegen::{find_legal_move_uci, generate_legal, MoveList};
use crate::search::{Engine, SearchConfig, MATE_SCORE, MATE_THRESHOLD};
use crate::search::timemgr::{SearchLimits, DEFAULT_MOVE_OVERHEAD_MS};

const DEFAULT_EVAL_FILE: &str = "<embedded>";
const DEFAULT_HASH_MB: usize = 64;
pub(crate) const DEFAULT_OWN_BOOK: bool = false;

/// Resolves an NNUE file path from CWD, then the executable directory and its grandparent.
fn resolve_eval_path(raw: &str) -> PathBuf {
    let direct = PathBuf::from(raw);
    if direct.is_file() || direct.is_absolute() {
        return direct;
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let sibling = exe_dir.join(raw);
            if sibling.is_file() {
                return sibling;
            }
            if let Some(root) = exe_dir.parent().and_then(|p| p.parent()) {
                let root_cand = root.join(raw);
                if root_cand.is_file() {
                    return root_cand;
                }
            }
        }
    }
    direct
}

fn write_uci_line(line: &str) {
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

fn build_uci_engine(
    hash_mb: usize,
    net: Arc<NnueNet>,
    move_overhead_ms: u64,
    threads: usize,
) -> Arc<Engine> {
    let eng = Engine::with_net(hash_mb, net);
    eng.set_move_overhead_ms(move_overhead_ms);
    if threads > 1 {
        provision_threads(&eng, threads);
    }
    Arc::new(eng)
}

enum Publication {
    Worker(JoinHandle<()>, mpsc::Sender<()>),
    Deferred(Move),
}

impl Publication {
    fn release(&mut self) {
        match self {
            Self::Worker(_, tx) => { let _ = tx.send(()); }
            Self::Deferred(mv) => write_uci_line(&format!("bestmove {}", mv.to_uci())),
        }
    }
}

struct ActiveSearch {
    publication: Publication,
    release_on_hit: bool,
    stop_on_hit: bool,
}

fn stop_active(engine: &Engine, active: &mut Option<ActiveSearch>) {
    if let Some(mut search) = active.take() {
        engine.request_stop();
        if let Publication::Worker(thread, tx) = search.publication {
            let _ = tx.send(());
            let _ = thread.join();
        } else {
            search.publication.release();
        }
    }
}

fn emergency_move(board: &mut Board, allowed: Option<&[Move]>, preferred: Option<Move>) -> Move {
    let mut legal = MoveList::new();
    let candidates = allowed.unwrap_or_else(|| {
        generate_legal(board, &mut legal);
        legal.as_slice()
    });
    preferred.filter(|mv| candidates.contains(mv))
        .or_else(|| candidates.first().copied()).unwrap_or(Move::NONE)
}

fn restricted_moves(tokens: &[&str], board: &mut Board) -> Option<Vec<Move>> {
    let mut allowed = None;
    let mut reading = false;
    for &token in tokens {
        match token {
            "searchmoves" => {
                allowed.get_or_insert_with(Vec::new);
                reading = true;
            }
            "ponder" | "wtime" | "btime" | "winc" | "binc" | "movestogo" | "depth" | "nodes"
            | "mate" | "movetime" | "infinite" => reading = false,
            _ if reading => {
                if let Some(mv) = find_legal_move_uci(board, token) {
                    let moves = allowed.as_mut().unwrap();
                    if !moves.contains(&mv) {
                        moves.push(mv);
                    }
                } else {
                    write_uci_line(&format!("info string Invalid searchmove {token}"));
                }
            }
            _ => {}
        }
    }
    allowed
}

fn provision_threads(engine: &Engine, requested: usize) -> usize {
    let (actual, error) = engine.set_threads(requested);
    write_uci_line(&thread_report(requested, actual, error));
    actual
}

fn thread_report(requested: usize, actual: usize, error: Option<io::Error>) -> String {
    let mut line = format!("info string Threads requested {requested}, effective {actual}");
    if let Some(err) = error {
        line.push_str(&format!(", helper creation failed: {err}"));
    }
    line
}

#[derive(Default)]
struct LazyBook(Option<OpeningBook>);

impl LazyBook {
    fn get(&mut self) -> &OpeningBook {
        self.0.get_or_insert_with(OpeningBook::new)
    }
}

pub fn run_uci_loop() {
    let stdin = io::stdin();

    let mut hash_mb: usize = DEFAULT_HASH_MB;
    let mut threads: usize = 1;
    let mut strength: u8 = 100;
    let mut move_overhead_ms: u64 = DEFAULT_MOVE_OVERHEAD_MS;
    let mut use_book: bool = DEFAULT_OWN_BOOK;

    let startup_net = NnueNet::embedded();
    let seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let mut book_rng = SplitMix64::new(seed ^ u64::from(std::process::id()));
    let mut book_seed = book_rng.next_u64();
    let mut engine = build_uci_engine(hash_mb, startup_net, move_overhead_ms, threads);
    let mut book = LazyBook::default();
    let mut board = Board::startpos();
    let mut active_search: Option<ActiveSearch> = None;

    let mut input = stdin.lock();
    let mut buf = Vec::new();
    loop {
        buf.clear();
        match input.read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let received = std::time::Instant::now();
        let Ok(line) = std::str::from_utf8(&buf) else {
            write_uci_line("info string Skipping invalid UTF-8 command");
            continue;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        match tokens[0] {
            "uci" => {
                let mut out = io::stdout().lock();
                let _ = writeln!(out, "id name RustInHawk 2.0");
                let _ = writeln!(out, "id author Ultra-Titan");
                let _ = writeln!(
                    out,
                    "option name Hash type spin default {} min 1 max 2048",
                    DEFAULT_HASH_MB
                );
                let _ = writeln!(out, "option name Threads type spin default 1 min 1 max 64");
                let _ = writeln!(
                    out,
                    "option name Move Overhead type spin default {} min 0 max 5000",
                    DEFAULT_MOVE_OVERHEAD_MS
                );
                let _ = writeln!(out, "option name Ponder type check default false");
                let _ = writeln!(out, "option name Clear Hash type button");
                let _ = writeln!(
                    out,
                    "option name Strength type spin default 100 min 0 max 100"
                );
                let _ = writeln!(
                    out,
                    "option name OwnBook type check default {}",
                    DEFAULT_OWN_BOOK
                );
                let _ = writeln!(out, "option name BookFile type string default <auto>");
                let _ = writeln!(
                    out,
                    "option name EvalFile type string default {}",
                    DEFAULT_EVAL_FILE
                );
                let _ = writeln!(out, "option name SyzygyPath type string default <empty>");
                let _ = writeln!(out, "option name SyzygyProbeDepth type spin default 1 min 1 max 100");
                let _ = writeln!(out, "option name SyzygyProbeLimit type spin default 5 min 0 max 7");
                let _ = writeln!(out, "option name Syzygy50MoveRule type check default true");
                let _ = writeln!(out, "uciok");
                let _ = out.flush();
            }
            "isready" => {
                write_uci_line("readyok");
            }
            "ucinewgame" => {
                stop_active(&engine, &mut active_search);
                engine.reset_game_state();
                book_seed = book_rng.next_u64();
                board = Board::startpos();
            }
            "ponderhit" => {
                if let Some(search) = active_search.as_mut() {
                    if search.release_on_hit {
                        search.release_on_hit = false;
                        engine.on_ponderhit();
                        if search.stop_on_hit {
                            engine.request_stop();
                        }
                        // The original go timestamp still counts after ponderhit.
                        search.publication.release();
                        if matches!(search.publication, Publication::Deferred(_)) {
                            active_search = None;
                        }
                    }
                }
            }
            "setoption" => {
                stop_active(&engine, &mut active_search);
                if let Some((name, value)) = parse_setoption(trimmed) {
                    match name.to_ascii_lowercase().as_str() {
                        key @ ("syzygypath" | "syzygyprobedepth" | "syzygyprobelimit" | "syzygy50moverule") => {
                            let eng = Arc::get_mut(&mut engine).expect("previous search joined");
                            match eng.configure_syzygy(key, &value) {
                                Ok(msg) if !msg.is_empty() => write_uci_line(&format!("info string {msg}")),
                                Err(err) => write_uci_line(&format!("info string Syzygy configuration unchanged: {err}")),
                                _ => {}
                            }
                        }
                        "hash" => {
                            if let Ok(mb) = value.parse::<usize>() {
                                hash_mb = mb.clamp(1, 2048);
                                if let Some(eng) = Arc::get_mut(&mut engine) {
                                    eng.resize_tt(hash_mb);
                                } else {
                                    engine = build_uci_engine(
                                        hash_mb,
                                        Arc::clone(&engine.net),
                                        move_overhead_ms,
                                        threads,
                                    );
                                }
                                let actual = engine.tt.allocated_bytes() / (1024 * 1024);
                                if actual != hash_mb {
                                    write_uci_line(&format!("info string Hash requested {hash_mb} MiB, allocated {actual} MiB"));
                                }
                            }
                        }
                        "threads" => {
                            if let Ok(t) = value.parse::<usize>() {
                                threads = t.clamp(1, 64);
                                threads = provision_threads(&engine, threads);
                            }
                        }
                        "move overhead" => {
                            if let Ok(ms) = value.parse::<u64>() {
                                move_overhead_ms = ms.min(5_000);
                                engine.set_move_overhead_ms(move_overhead_ms);
                            }
                        }
                        "ponder" => {}
                        "clear hash" => {
                            engine.clear_tt();
                            engine.clear_heuristics();
                        }
                        "strength" => {
                            if let Ok(s) = value.parse::<u8>() {
                                strength = s.clamp(0, 100);
                            }
                        }
                        "ownbook" => {
                            use_book = value.eq_ignore_ascii_case("true");
                            if use_book {
                                book.get();
                            }
                        }
                        "bookfile" => {
                            let val = value.trim().trim_matches('"');
                            if val.is_empty() || val.eq_ignore_ascii_case("<auto>") {
                                book.0 = Some(OpeningBook::new());
                                write_uci_line(&format!(
                                    "info string Opening book: {}",
                                    book.get().source_label()
                                ));
                            } else if val.eq_ignore_ascii_case("<embedded>")
                                || val.eq_ignore_ascii_case("none")
                            {
                                book.0 = Some(OpeningBook::embedded_only());
                                write_uci_line(&format!(
                                    "info string Opening book: {}",
                                    book.get().source_label()
                                ));
                            } else {
                                match OpeningBook::with_polyglot_file(Path::new(val)) {
                                    Ok(new_book) => {
                                        book.0 = Some(new_book);
                                        write_uci_line(&format!(
                                            "info string Loaded Polyglot opening book: {} ({})",
                                            val,
                                            book.get().source_label()
                                        ));
                                    }
                                    Err(err) => {
                                        write_uci_line(&format!(
                                            "info string Failed to load BookFile '{}': {}",
                                            val, err
                                        ));
                                    }
                                }
                            }
                        }
                        "evalfile" => {
                            let val = value.trim().trim_matches('"');
                            if val.is_empty()
                                || val.eq_ignore_ascii_case("<embedded>")
                                || val.eq_ignore_ascii_case("<internal>")
                                || val.eq_ignore_ascii_case("none")
                            {
                                let net = NnueNet::embedded();
                                let label = net.source_label.clone();
                                if let Some(eng) = Arc::get_mut(&mut engine) {
                                    eng.set_nnue_net(net);
                                } else {
                                    engine = build_uci_engine(
                                        hash_mb,
                                        net,
                                        move_overhead_ms,
                                        threads,
                                    );
                                }
                                write_uci_line(&format!("info string Loaded NNUE: <embedded> ({})", label));
                            } else {
                                let resolved = resolve_eval_path(val);
                                match NnueNet::load_from_file(&resolved) {
                                    Ok(net) => {
                                        if net.uses_wide_accumulators() {
                                            write_uci_line("info string NNUE global i16 bounds not proven, using active-row checks with i32 fallback");
                                        }
                                        let arc_net = Arc::new(net);
                                        if let Some(eng) = Arc::get_mut(&mut engine) {
                                            eng.set_nnue_net(arc_net);
                                        } else {
                                            engine = build_uci_engine(
                                                hash_mb,
                                                arc_net,
                                                move_overhead_ms,
                                                threads,
                                            );
                                        }
                                        write_uci_line(&format!(
                                            "info string Loaded NNUE: {}",
                                            resolved.display()
                                        ));
                                    }
                                    Err(err) => {
                                        write_uci_line(&format!(
                                            "info string Warning: failed to load EvalFile '{}': {}",
                                            val, err
                                        ));
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            "position" => {
                stop_active(&engine, &mut active_search);
                match parse_position_cmd(&tokens) {
                    Ok(new_board) => board = new_board,
                    Err(err) => write_uci_line(&format!("info string {}", err)),
                }
            }
            "go" => {
                stop_active(&engine, &mut active_search);
                let limits = match SearchLimits::parse_uci_go(&tokens) {
                    Ok(limits) => limits,
                    Err(err) => {
                        write_uci_line(&format!("info string {err}"));
                        // Even a rejected search must honor ponder/infinite publication.
                        let mut limits = SearchLimits::fixed_depth(1);
                        limits.ponder = tokens.contains(&"ponder");
                        limits
                    }
                };
                // Bad limits still permit a depth-one search. Only an explicit
                // searchmoves list can restrict the root to zero legal moves.
                let allowed = restricted_moves(&tokens, &mut board);
                if tokens.contains(&"searchmoves") && allowed.as_ref().is_some_and(Vec::is_empty) {
                    write_uci_line("info string No valid searchmoves");
                }

                // With no dispatch budget left, avoid thread creation, book I/O
                // and worker setup. Never expand a restricted root or invent a score.
                if engine.timeman.dispatch_too_late(
                    &limits, board.side, received.elapsed().as_millis() as u64,
                ) {
                    let preferred = engine.tt.probe(board.hash, 0).map(|hit| hit.mv);
                    let mv = emergency_move(&mut board, allowed.as_deref(), preferred);
                    if !mv.is_none() {
                        let elapsed = received.elapsed().as_millis();
                        let text = mv.to_uci();
                        write_uci_line(&format!("info nodes 0 time {elapsed} nps 0 pv {text}"));
                        write_uci_line(&format!("bestmove {text}"));
                    } else {
                        write_uci_line("bestmove 0000");
                    }
                    continue;
                }

                if allowed.is_none() && use_book && limits.allow_opening_book() && !engine.tablebase_root(&board) {
                    if let Some(book_mv) = book.get().probe(&board, book_seed) {
                        let mut out = io::stdout().lock();
                        let _ = writeln!(out, "info string book move {}", book_mv.to_uci());
                        let _ = writeln!(out, "bestmove {}", book_mv.to_uci());
                        let _ = out.flush();
                        continue;
                    }
                }

                let cfg = SearchConfig {
                    limits,
                    strength,
                    threads,
                    seed: board.hash ^ 0xA5A5_5A5A,
                };
                Arc::get_mut(&mut engine)
                    .expect("previous search joined")
                    .arm_search();
                let eng_clone = Arc::clone(&engine);
                let b_clone = board.clone();
                // Publication is independent of internal SMP cancellation, even at terminal roots.
                let explicit_infinite = tokens.contains(&"infinite");
                let wait = explicit_infinite
                    || limits.ponder
                    || (limits.infinite && !allowed.as_ref().is_some_and(Vec::is_empty));
                let (publish, permission) = mpsc::channel();
                let search_moves = allowed.clone();
                let thread = thread::Builder::new().spawn(move || {
                    let result = eng_clone.search_uci(&b_clone, &cfg, search_moves.as_deref(), received, |info| {
                        let score_str = if info.score_cp.abs() >= MATE_THRESHOLD {
                            let plies = (MATE_SCORE - info.score_cp.abs()).max(1);
                            let mate_moves = (plies + 1) / 2;
                            if info.score_cp > 0 {
                                format!("mate {}", mate_moves)
                            } else {
                                format!("mate -{}", mate_moves)
                            }
                        } else {
                            format!("cp {}", info.score_cp)
                        };
                        let pv_str: Vec<String> = info.pv.iter().map(|m| m.to_uci()).collect();
                        write_uci_line(&format!(
                            "info depth {} seldepth {} score {} nodes {} nps {} hashfull {} tbhits {} time {} pv {}",
                            info.depth,
                            info.seldepth,
                            score_str,
                            info.nodes,
                            info.nps,
                            info.hashfull,
                            info.tbhits,
                            info.elapsed_ms,
                            pv_str.join(" ")
                        ));
                    });
                    if result.depth == 0 && !result.best_move.is_none() {
                        write_uci_line(&format!(
                            "info nodes {} time {} nps {} pv {}",
                            result.nodes,
                            result.elapsed_ms,
                            result.nps,
                            result.best_move.to_uci()
                        ));
                    }
                    if wait {
                        let _ = permission.recv();
                    }
                    if let Some(ponder) = result.ponder_move.filter(|m| !m.is_none()) {
                        write_uci_line(&format!(
                            "bestmove {} ponder {}",
                            result.best_move.to_uci(),
                            ponder.to_uci()
                        ));
                    } else {
                        write_uci_line(&format!("bestmove {}", result.best_move.to_uci()));
                    }
                });
                let publication = match thread {
                    Ok(handle) => Publication::Worker(handle, publish),
                    Err(err) => {
                        write_uci_line(&format!("info string Search thread unavailable: {err}"));
                        let mv = emergency_move(&mut board, allowed.as_deref(), None);
                        let mut pending = Publication::Deferred(mv);
                        if !wait {
                            pending.release();
                            continue;
                        }
                        pending
                    }
                };
                active_search = Some(ActiveSearch {
                    publication,
                    release_on_hit: limits.ponder && !explicit_infinite,
                    stop_on_hit: limits.ponder && limits.infinite && !explicit_infinite,
                });
            }
            "stop" => {
                stop_active(&engine, &mut active_search);
            }
            "d" => {
                let mut out = io::stdout().lock();
                let _ = write!(out, "{}", board.to_ascii());
                let _ = out.flush();
            }
            "quit" => {
                stop_active(&engine, &mut active_search);
                break;
            }
            _ => {}
        }
    }
    stop_active(&engine, &mut active_search);
}
fn parse_setoption(line: &str) -> Option<(String, String)> {
    let mut words = line.split_whitespace();
    if !words.next()?.eq_ignore_ascii_case("setoption")
        || !words.next()?.eq_ignore_ascii_case("name")
    {
        return None;
    }
    let mut name = Vec::new();
    let mut value = "";
    for word in words {
        if word.eq_ignore_ascii_case("value") {
            let offset = word.as_ptr() as usize - line.as_ptr() as usize + word.len();
            value = line[offset..].trim();
            break;
        }
        name.push(word);
    }
    (!name.is_empty()).then(|| (name.join(" "), value.to_owned()))
}

fn parse_position_cmd(tokens: &[&str]) -> Result<Board, String> {
    if tokens.len() < 2 {
        return Err("position command missing position specifier".to_string());
    }
    let mut idx = 1usize;
    let mut board = if tokens[idx] == "startpos" {
        idx += 1;
        if idx < tokens.len() && tokens[idx] != "moves" {
            return Err("Expected moves after startpos".into());
        }
        Board::startpos()
    } else if tokens[idx] == "fen" {
        idx += 1;
        let start = idx;
        while idx < tokens.len() && tokens[idx] != "moves" {
            idx += 1;
        }
        if !(4..=6).contains(&(idx - start)) {
            return Err("Expected 4 to 6 FEN fields before moves".into());
        }
        let fen = tokens[start..idx].join(" ");
        Board::from_fen(&fen).map_err(|e| format!("Invalid FEN '{}': {}", fen, e))?
    } else {
        return Err(format!("Unknown position specifier '{}'", tokens[idx]));
    };
    if idx < tokens.len() && tokens[idx] == "moves" {
        idx += 1;
        while idx < tokens.len() {
            if let Some(mv) = find_legal_move_uci(&mut board, tokens[idx]) {
                board.make_move(mv);
            } else {
                return Err(format!(
                    "Illegal or unrecognized move '{}' in position command",
                    tokens[idx]
                ));
            }
            idx += 1;
        }
    }
    Ok(board)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_dispatch_respects_legal_restrictions() {
        let mut board = Board::startpos();
        let only = find_legal_move_uci(&mut board, "e2e4").unwrap();
        let other = find_legal_move_uci(&mut board, "d2d4").unwrap();
        assert_eq!(emergency_move(&mut board, Some(&[only]), Some(other)), only);
        assert!(emergency_move(&mut board, Some(&[]), None).is_none());
        assert!(!emergency_move(&mut board, None, None).is_none());
        let mut mate = Board::from_fen("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1").unwrap();
        assert!(emergency_move(&mut mate, None, None).is_none());
    }

    #[test]
    fn malformed_startpos_does_not_replace_live_position() {
        let mut board = parse_position_cmd(&["position", "startpos", "moves", "d2d4"]).unwrap();
        let before = board.hash;
        let result = parse_position_cmd(&["position", "startpos", "e2e4"]);
        assert!(result.is_err());
        if let Ok(next) = result { board = next; }
        assert_eq!(board.hash, before);
    }

    #[test]
    fn fen_field_count_before_moves() {
        for suffix in ["", " 0", " 0 1"] {
            let cmd = format!("position fen 7k/8/8/8/8/8/8/KQ6 w - -{suffix} moves b1b2");
            let board = parse_position_cmd(&cmd.split_whitespace().collect::<Vec<_>>()).unwrap();
            assert_eq!(board.side, crate::chess::bitboard::Color::Black);
        }
        let bad = "position fen 7k/8/8/8/8/8/8/KQ6 w - - 0 1 b1b2";
        assert!(parse_position_cmd(&bad.split_whitespace().collect::<Vec<_>>()).is_err());
    }

    #[test]
    fn test_ownbook_defaults_false() {
        assert!(!DEFAULT_OWN_BOOK);
    }

    #[test]
    fn whitespace_and_book_variation() {
        assert_eq!(
            parse_setoption("setoption\tname  Move\t Overhead  value\t10"),
            Some(("Move Overhead".into(), "10".into()))
        );
        assert_eq!(
            parse_setoption("setoption name BookFile value a  b.bin")
                .unwrap()
                .1,
            "a  b.bin"
        );
        let book = OpeningBook::embedded_only();
        let board = Board::startpos();
        let sample = || {
            let mut rng = SplitMix64::new(42);
            (0..64)
                .map(|_| book.probe(&board, rng.next_u64()).unwrap())
                .collect::<Vec<_>>()
        };
        let moves = sample();
        assert_eq!(moves, sample());
        assert!(moves.iter().any(|m| *m != moves[0]));
    }

    #[test]
    fn go_restrictions_and_mate_limit() {
        let mut board = Board::startpos();
        let tokens = [
            "go",
            "searchmoves",
            "a2a3",
            "a2a3",
            "mate",
            "2",
            "depth",
            "7",
        ];
        assert_eq!(restricted_moves(&tokens, &mut board).unwrap().len(), 1);
        assert_eq!(
            SearchLimits::parse_uci_go(&tokens)
                .unwrap()
                .effective_max_depth(100),
            3
        );
        for n in ["0", "-1", "18446744073709551616"] {
            assert!(SearchLimits::parse_uci_go(&["go", "mate", n]).is_err());
        }
    }
}


#[cfg(test)]
mod provisioning_tests {
    use super::*;

    #[test]
    fn startup_defers_book_and_reports_reduced_pool() {
        let mut book = LazyBook::default();
        assert!(!DEFAULT_OWN_BOOK && book.0.is_none());
        book.get();
        assert!(book.0.is_some());
        let failure = io::Error::other("thread quota");
        let line = thread_report(8, 3, Some(failure));
        assert!(line.contains("requested 8, effective 3"));
        assert!(line.contains("helper creation failed: thread quota"));
    }
}
