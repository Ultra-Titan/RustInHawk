//! Coordinate one search from legal root moves through iterative deepening.
//! Apply root restrictions before tablebase filtering, retry aspiration failures,
//! then join helpers and validate the selected line before publishing it.

use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
#[cfg(test)]
use std::time::Duration;
use std::time::Instant;

use crate::chess::bitboard::*;
use crate::chess::board::{Board, ThreatMasks};
use crate::chess::movegen::{generate_legal, has_legal_move, MoveList, MOVE_CAPACITY};
use crate::eval::nnue::{NnueNet, NnueStack};
use crate::search::heuristics::{
    pawn_hist_index, threat_hist_index, update_cont_entry_with_base, update_history_entry,
    CorrectionHistory, PersistentHeuristics, CONT_STRIDE,
};
use crate::search::picker::{MovePicker, PickStage};
pub use crate::search::see::{see, see_ge};
use crate::search::see::{captured_piece_kind, captured_value, SEE_PAWN, SEE_PIECE_VALUES};
use crate::search::timemgr::{
    DepthFeedback, GameContext, HardLimitHandle, SearchLimits, TimeController, NODE_CHECK_MASK,
};
use crate::search::transposition::{
    score_eligible, EVAL_NONE, TT_FLAG_EXACT, TT_FLAG_LOWER, TT_FLAG_UPPER,
};
pub use crate::search::transposition::{TranspositionTable, TtHit};

pub const MAX_PLY: usize = 128;
pub const INF_SCORE: i32 = 32_000;
pub const MATE_SCORE: i32 = 30_000;
pub const MATE_THRESHOLD: i32 = 29_000;
const LMR_SCALE: i32 = 1024;
const ASPIRATION_STEP: i32 = 9;

#[inline(always)]
fn round_lmr(r: i32, new_depth: i32) -> i32 {
    ((r + LMR_SCALE / 2) >> 10).clamp(0, (new_depth - 1).max(0))
}

#[inline(always)]
fn quiet_hist_lmr_delta(quiet_hist: i32) -> i32 {
    ((quiet_hist * LMR_SCALE) / 8192).clamp(-2560, 2560)
}

// Public search configuration, progress telemetry, and result types.

#[derive(Clone, Debug)]
pub struct SearchConfig {
    /// Search limits interpreted by `crate::search::timemgr`.
    pub limits: SearchLimits,
    /// Strength percentage 0..=100 (100 = uncapped search strength).
    pub strength: u8,
    /// Number of Lazy SMP threads (1..=64).
    pub threads: usize,
    /// Optional fixed seed for human move selection randomness.
    pub seed: u64,
}

impl Default for SearchConfig {
    fn default() -> Self {
        let cores = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 16);
        Self {
            limits: SearchLimits::infinite(),
            strength: 100,
            threads: cores,
            seed: 0x1234_5678_9ABC_DEF0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SearchInfo {
    pub depth: u8,
    pub seldepth: u8,
    /// Score in centipawns from the root side-to-move's perspective (or mate score > 29000).
    pub score_cp: i32,
    pub nodes: u64,
    pub nps: u64,
    pub hashfull: u32,
    pub tbhits: u64,
    pub elapsed_ms: u64,
    pub best_move: Move,
    pub pv: Vec<Move>,
    pub backend_label: &'static str,
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    pub best_move: Move,
    pub ponder_move: Option<Move>,
    pub score_cp: i32,
    pub depth: u8,
    pub nodes: u64,
    pub nps: u64,
    pub elapsed_ms: u64,
    pub pv: Vec<Move>,
}

pub fn strength_to_elo_label(strength: u8) -> String {
    if strength >= 100 {
        "Full Strength".to_string()
    } else {
        format!("Level {}%", strength)
    }
}

pub fn format_eval_score(score_cp: i32) -> String {
    if score_cp.abs() >= MATE_THRESHOLD {
        let plies = (MATE_SCORE - score_cp.abs()).max(0);
        let moves = (plies + 1) / 2;
        if score_cp > 0 {
            format!("+M{}", moves)
        } else {
            format!("-M{}", moves)
        }
    } else {
        let pawns = score_cp as f32 / 100.0;
        if pawns >= 0.0 {
            format!("+{:.2}", pawns)
        } else {
            format!("{:.2}", pawns)
        }
    }
}

// Static Exchange Evaluation (`see`, `see_ge`, `captured_piece_kind`, `captured_value`,
// `SEE_PIECE_VALUES`) is provided exclusively by `crate::search::see`.

/// Fast bitboard check test before `make_move` (covers direct, EP, castling & discovered checks).
#[inline]
fn move_gives_check(board: &Board, mv: Move) -> bool {
    let us = board.side;
    let them = us.flip();
    let ek_bb = board.piece_bb(them, PieceKind::King);
    if ek_bb == 0 {
        return false;
    }
    let ek_sq = ek_bb.trailing_zeros() as u8;
    let from = mv.from_sq();
    let to = mv.to_sq();
    let moved_kind = match mv.promotion_piece() {
        Some(pk) => pk,
        None => match board.mailbox[from as usize] {
            Some(p) => p.kind,
            None => return false,
        },
    };

    let atk = attacks();
    let mut occ = (board.occ_all ^ sq_bb(from)) | sq_bb(to);
    let mut exclude = sq_bb(from);

    let direct = match moved_kind {
        PieceKind::Pawn => (atk.pawn_attacks(us, to) & ek_bb) != 0,
        PieceKind::Knight => (atk.knight_attacks(to) & ek_bb) != 0,
        PieceKind::Bishop => (atk.bishop_attacks(to, occ) & ek_bb) != 0,
        PieceKind::Rook => (atk.rook_attacks(to, occ) & ek_bb) != 0,
        PieceKind::Queen => ((atk.bishop_attacks(to, occ) | atk.rook_attacks(to, occ)) & ek_bb) != 0,
        PieceKind::King => false,
    };
    if direct {
        return true;
    }

    let flags = mv.flags();
    if flags == FLAG_EP_CAPTURE {
        let cap_sq = if us == Color::White { to - 8 } else { to + 8 };
        occ ^= sq_bb(cap_sq);
    } else if flags == FLAG_KING_CASTLE || flags == FLAG_QUEEN_CASTLE {
        let (r_from, r_to) = match (us, flags == FLAG_KING_CASTLE) {
            (Color::White, true) => (7u8, 5u8),
            (Color::White, false) => (0u8, 3u8),
            (Color::Black, true) => (63u8, 61u8),
            (Color::Black, false) => (56u8, 59u8),
        };
        occ = (occ ^ sq_bb(r_from)) | sq_bb(r_to);
        exclude |= sq_bb(r_from);
        if (atk.rook_attacks(r_to, occ) & ek_bb) != 0 {
            return true;
        }
    }

    let our_diag = board.piece_bb(us, PieceKind::Bishop) | board.piece_bb(us, PieceKind::Queen);
    if ((our_diag & !sq_bb(from)) & atk.bishop_attacks(ek_sq, occ)) != 0 {
        return true;
    }
    let our_ortho = board.piece_bb(us, PieceKind::Rook) | board.piece_bb(us, PieceKind::Queen);
    ((our_ortho & !exclude) & atk.rook_attacks(ek_sq, occ)) != 0
}

// Compile-time node role markers and per-ply search stack.

trait NodeType {
    const IS_PV: bool;
}

struct PvNode;
impl NodeType for PvNode {
    const IS_PV: bool = true;
}

struct NonPvNode;
impl NodeType for NonPvNode {
    const IS_PV: bool = false;
}

#[inline(always)]
fn lesser_threat_order_bonus(kind: PieceKind, from: u8, to: u8, threats: &ThreatMasks) -> i32 {
    let (mask, weight) = match kind {
        PieceKind::Knight | PieceKind::Bishop => (threats.by_pawn, 1_800),
        PieceKind::Rook => (threats.by_minor, 2_800),
        PieceKind::Queen => (threats.by_rook, 3_800),
        _ => return 0,
    };
    let from_hit = (mask & sq_bb(from)) != 0;
    let to_hit = (mask & sq_bb(to)) != 0;
    match (from_hit, to_hit) {
        (true, false) => weight,  // escaping lesser-piece attack
        (false, true) => -weight, // walking into lesser-piece attack
        _ => 0,
    }
}

#[inline(always)]
fn lesser_threats_bb(board: &Board, us: Color, enemy_threats: &ThreatMasks) -> u64 {
    ((board.piece_bb(us, PieceKind::Knight) | board.piece_bb(us, PieceKind::Bishop))
        & enemy_threats.by_pawn)
        | (board.piece_bb(us, PieceKind::Rook) & enemy_threats.by_minor)
        | (board.piece_bb(us, PieceKind::Queen) & enemy_threats.by_rook)
}

#[derive(Copy, Clone)]
struct StackEntry {
    static_eval: i32,
    reduction: i32,
    current_move: Move,
    moved_piece: Option<Piece>,
    excluded_move: Move,
    in_check: bool,
    tt_pv: bool,
    cutoff_count: u8,
    double_extensions: u8,
}

impl Default for StackEntry {
    fn default() -> Self {
        Self {
            static_eval: EVAL_NONE,
            reduction: 0,
            current_move: Move::NONE,
            moved_piece: None,
            excluded_move: Move::NONE,
            in_check: false,
            tt_pv: false,
            cutoff_count: 0,
            double_extensions: 0,
        }
    }
}


// Per-thread search worker (heap-boxed to keep thread stacks small).

struct WorkerSession {
    tb: Option<Arc<syzygy::Probes>>,
    net: Arc<NnueNet>,
    tt: Arc<TranspositionTable>,
    hard_limit: HardLimitHandle,
    global_nodes: Arc<AtomicU64>,
}

struct Worker {
    thread_id: usize,
    board: Board,
    nnue: NnueStack,
    session: Option<WorkerSession>,
    restricted_root: bool,
    unpublished: u64,
    poll_stride: u64,
    local_nodes: u64,
    seldepth: u8,
    aborted: bool,
    nmp_min_ply: usize,

    // Per-ply Search Stack & Threat Cache
    stack: [StackEntry; MAX_PLY + 4],
    threats: Box<[ThreatMasks; MAX_PLY + 4]>,
    threats_valid: [bool; MAX_PLY + 4],

    // Move ordering heuristics (killers reset per search; ordering histories decay; corr persists).
    killers: [[Move; 2]; MAX_PLY],
    countermoves: [[Move; 64]; 12],
    threat_history: Vec<i16>,
    pawn_history: Vec<i16>,
    capture_history: [[[i16; 6]; 64]; 12],
    /// Flat continuation history `[prev_piece12 * 64 + prev_to][cur_piece12 * 64 + cur_to]`
    /// serving 1-ply (countermove), 2-ply (follow-up), and 4-ply continuation histories.
    cont_history: Vec<i16>,
    /// 6-table residual-gravity correction history (persists across moves, cleared on new game).
    corr: CorrectionHistory,

    // Precomputed Logarithmic LMR Table
    lmr_table: [[i32; 64]; 64],

    // Cold root-only accounting & triangular PV buffers (kept out of hot stack cache lines).
    root_move_nodes: [(Move, u64); MOVE_CAPACITY],
    root_move_count: usize,
    history_epoch: u64,
    total_root_nodes: u64,
    pv_table: Box<[[Move; MAX_PLY]; MAX_PLY]>,
    pv_len: [usize; MAX_PLY + 1],
    last_clear_epoch: u64,
    has_searched: bool,
}

mod alphabeta;
mod qsearch;
mod root;
mod smp;
mod syzygy;
mod worker;
#[cfg(test)]
mod tests;

use root::*;
pub use root::scale_endgame_fortress;
use smp::*;

// Engine coordinator (Lazy SMP threads and root move ordering).

pub struct Engine {
    syzygy: syzygy::Config,
    pub tt: Arc<TranspositionTable>,
    pub net: Arc<NnueNet>,
    pub stop_flag: Arc<AtomicBool>,
    lifecycle: Mutex<()>,
    pending_ponderhit: AtomicBool,
    pub timeman: TimeController,
    clear_epoch: AtomicU64,
    main_worker: Mutex<Option<Box<Worker>>>,
    smp_pool: Mutex<SmpPool>,
}

impl Engine {
    pub fn with_net(tt_mb: usize, net: Arc<NnueNet>) -> Self {
        Self {
            syzygy: syzygy::Config::default(),
            tt: Arc::new(TranspositionTable::new_mb(tt_mb)),
            net,
            stop_flag: Arc::new(AtomicBool::new(false)),
            lifecycle: Mutex::new(()),
            pending_ponderhit: AtomicBool::new(false),
            timeman: TimeController::default(),
            clear_epoch: AtomicU64::new(0),
            main_worker: Mutex::new(None),
            smp_pool: Mutex::new(SmpPool::new()),
        }
    }

    /// Pre-spawns or shrinks persistent Lazy SMP helper threads (`threads` clamped `1..=64`).
    pub fn set_threads(&self, threads: usize) -> (usize, Option<std::io::Error>) {
        let _session = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        let want_helpers = threads.clamp(1, 64).saturating_sub(1);
        let epoch = self.clear_epoch.load(Ordering::Acquire);
        let mut pool = self.smp_pool.lock().unwrap_or_else(|e| e.into_inner());
        let error = pool.resize(want_helpers, epoch);
        (pool.handles.len() + 1, error)
    }

    /// Arms `stop_flag` and `pending_ponderhit` strictly BEFORE spawning a search thread
    /// so an immediate `stop` or `ponderhit` can never be overwritten or lost.
    pub(crate) fn arm_search(&mut self) {
        self.reset_signals();
    }

    fn reset_signals(&self) {
        self.stop_flag.store(false, Ordering::SeqCst);
        self.pending_ponderhit.store(false, Ordering::SeqCst);
    }

    pub fn set_nnue_net(&mut self, net: Arc<NnueNet>) {
        self.net = net;
        self.tt.clear();
        self.clear_heuristics();
    }

    pub fn resize_tt(&mut self, tt_mb: usize) {
        self.tt = Arc::new(TranspositionTable::placeholder());
        self.tt = Arc::new(TranspositionTable::new_mb(tt_mb.clamp(1, 2048)));
    }

    pub fn clear_tt(&self) {
        self.tt.clear();
    }

    pub fn clear_heuristics(&self) {
        let new_epoch = self.clear_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        if let Ok(mut guard) = self.main_worker.lock() {
            if let Some(ref mut w) = *guard {
                w.clear_heuristics();
                w.last_clear_epoch = new_epoch;
            }
        }
    }

    /// Full new-game reset (`ucinewgame`): clears TT, zeroes all histories/countermoves,
    /// and resets `timeman` cross-move persistent state.
    pub fn reset_game_state(&self) {
        self.tt.clear();
        self.clear_heuristics();
        self.timeman.reset();
    }

    pub fn set_move_overhead_ms(&self, ms: u64) {
        self.timeman.set_move_overhead_ms(ms);
    }

    pub fn on_ponderhit(&self) {
        self.pending_ponderhit.store(true, Ordering::SeqCst);
        self.timeman.on_ponderhit();
    }

    pub fn stop_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop_flag)
    }

    pub fn request_stop(&self) {
        self.stop_flag.store(true, Ordering::SeqCst);
    }

    pub fn search(&self, board: &Board, config: &SearchConfig) -> SearchResult {
        self.search_with_progress(board, config, |_| {})
    }

    /// Runs a Lazy SMP PVS search with aspiration windows, TT aging, decayed ordering
    /// histories, persistent correction history, and `crate::search::timemgr` time control.
    /// The callback may signal stop or ponderhit. Do not reenter search or resize the
    /// pool from the callback while this session holds exclusive ownership.
    pub fn search_with_progress<F>(
        &self,
        board: &Board,
        config: &SearchConfig,
        on_info: F,
    ) -> SearchResult
    where
        F: FnMut(SearchInfo),
    {
        let _session = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        self.reset_signals();
        self.run_search(board, config, None, Instant::now(), on_info)
    }

    pub(crate) fn search_uci<F: FnMut(SearchInfo)>(
        &self,
        board: &Board,
        config: &SearchConfig,
        allowed: Option<&[Move]>,
        received: Instant,
        on_info: F,
    ) -> SearchResult {
        let _session = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        self.run_search(board, config, allowed, received, on_info)
    }

    fn run_search<F: FnMut(SearchInfo)>(
        &self,
        board: &Board,
        config: &SearchConfig,
        allowed: Option<&[Move]>,
        received: Instant,
        mut on_info: F,
    ) -> SearchResult {
        // Advance TT generation once per root search instead of clearing.
        self.tt.next_generation();

        let start_time = received;
        let mut scratch = board.clone();
        let mut legal_list = MoveList::new();
        generate_legal(&mut scratch, &mut legal_list);
        let terminal = legal_list.is_empty();
        if let Some(allowed) = allowed {
            let mut kept = 0;
            for i in 0..legal_list.len() {
                if allowed.contains(&legal_list[i]) {
                    legal_list.swap(kept, i);
                    kept += 1;
                }
            }
            legal_list.truncate(kept);
        }

        if legal_list.is_empty() {
            return SearchResult {
                best_move: Move::NONE,
                ponder_move: None,
                score_cp: if terminal && board.in_check(board.side) {
                    -MATE_SCORE
                } else {
                    0
                },
                depth: 0,
                nodes: 0,
                nps: 0,
                elapsed_ms: 0,
                pv: Vec::new(),
            };
        }

        // Initialize sole-authority TimeManager for this search.
        let limits = config.limits;
        let game_ctx = GameContext::from_board(board, legal_list.len());
        let mut tm = self
            .timeman
            .start_search_at(limits, game_ctx, Arc::clone(&self.stop_flag), received);
        if self.pending_ponderhit.load(Ordering::SeqCst) {
            tm.on_ponderhit();
        }
        let max_depth = tm.max_depth(config.strength);
        let hard_handle = tm.hard_handle();

        let tb = self.syzygy.start(&hard_handle);
        let filtered = tb.as_ref().is_some_and(|probes| probes.filter(&mut scratch, &mut legal_list));
        let restricted = allowed.is_some() || filtered;
        let tbhits = || tb.as_ref().map_or(0, |probes| probes.hits());

        let eff_threads = config.threads.clamp(1, 64);
        let clear_epoch = self.clear_epoch.load(Ordering::Acquire);
        let global_nodes = Arc::new(AtomicU64::new(0));

        // Reuse persistent main worker (zero per-move allocation; RAII-restored on exit/panic).
        let taken_main = {
            let mut guard = self.main_worker.lock().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        let mut main_guard = MainWorkerGuard {
            slot: &self.main_worker,
            worker: Some(taken_main.unwrap_or_else(|| Worker::new_unprimed(0, clear_epoch))),
        };
        let main_worker = main_guard.worker.as_mut().unwrap();
        main_worker.restricted_root = restricted;
        main_worker.prepare_for_search(
            board,
            Arc::clone(&self.net),
            Arc::clone(&self.tt),
            hard_handle.clone(),
            Arc::clone(&global_nodes),
            tb.clone(),
            clear_epoch,
        );

        let root_threats = board.compute_threats(board.side.flip());
        let tt_root_move = self.tt.probe(board.hash, 0).map_or(Move::NONE, |h| h.mv);
        let mut root_moves: Vec<(Move, i32)> = legal_list
            .as_slice()
            .iter()
            .copied()
            .map(|mv| {
                (
                    mv,
                    score_root_move_cpu(
                        board,
                        mv,
                        tt_root_move,
                        root_threats.all,
                        main_worker,
                    ),
                )
            })
            .collect();
        root_moves.sort_by(|a, b| b.1.cmp(&a.1));
        main_worker.init_root_nodes(&root_moves);
        if tm.is_clock_managed() && !tm.is_pondering() {
            self.timeman.record_setup(tm.elapsed_ms());
        }
        main_worker.aborted |= hard_handle.check_hard_limit_unmasked(0);

        // Bypass waking helper threads on trivial, forced, depth-1, or extreme low-time searches.
        let desired_helpers = if main_worker.aborted || eff_threads <= 1
            || limits.nodes.is_some_and(|n| n <= 65_536)
            || legal_list.len() <= 1
            || max_depth <= 1
            || (tm.is_timed() && !tm.is_pondering() && tm.maximum_ms().saturating_sub(tm.elapsed_ms()) <= 20)
        {
            0
        } else {
            eff_threads - 1
        };

        let mut pool_guard = if desired_helpers > 0 {
            let pool = self.smp_pool.lock().unwrap_or_else(|e| e.into_inner());
            let mut pool = pool;
            let active_helpers = pool.ensure_helpers(desired_helpers, clear_epoch);
            if active_helpers > 0 {
                let job = Arc::new(SmpJob {
                    board: board.clone(),
                    net: Arc::clone(&self.net),
                    tt: Arc::clone(&self.tt),
                    hard_limit: hard_handle,
                    global_nodes: Arc::clone(&global_nodes),
                    max_depth,
                    root_moves: root_moves.clone(),
                    restricted,
                    tb: tb.clone(),
                    clear_epoch,
                });
                let shared = Arc::clone(&pool.shared);
                pool.dispatch(active_helpers, job);
                PoolWaitGuard {
                    shared: Some(shared),
                    stop_flag: &self.stop_flag,
                    active_helpers,
                }
            } else {
                PoolWaitGuard {
                    shared: None,
                    stop_flag: &self.stop_flag,
                    active_helpers: 0,
                }
            }
        } else {
            PoolWaitGuard {
                shared: None,
                stop_flag: &self.stop_flag,
                active_helpers: 0,
            }
        };

        let mut best_move = root_moves[0].0;
        let mut best_score = 0i32;
        let mut completed_depth = 0u8;
        let mut best_seldepth = 0u8;
        let mut best_pv = vec![best_move];
        let mut final_root_scores = Vec::new();
        let collect_human = config.strength < 100;
        let mut collected_exact = false;

        for depth in 1..=max_depth {
            if main_worker.aborted {
                break;
            }
            main_worker.seldepth = depth;
            let collect_this = collect_human && depth >= 2;
            let mut aspiration_researches: u8 = 0;

            let (iter_move, iter_score) =
                if depth >= 4 && !collect_this && best_score.abs() < MATE_THRESHOLD {
                    let mut delta = 21i32;
                    let mut alpha = (best_score - delta).max(-INF_SCORE);
                    let mut beta = (best_score + delta).min(INF_SCORE);

                    loop {
                        let (m, s) = main_worker.search_root_depth(
                            &mut root_moves,
                            depth as i32,
                            alpha,
                            beta,
                            false,
                        );
                        if main_worker.aborted {
                            break (m, s);
                        }
                        if s <= alpha {
                            // Fail-low: tighten beta to midpoint and widen alpha exponentially
                            aspiration_researches = aspiration_researches.saturating_add(1);
                            beta = (alpha + beta) / 2;
                            alpha = (s - delta).max(-INF_SCORE);
                        } else if s >= beta {
                            // Fail-high: widen beta exponentially (commit only when depth finishes cleanly)
                            aspiration_researches = aspiration_researches.saturating_add(1);
                            beta = (s + delta).min(INF_SCORE);
                        } else {
                            break (m, s);
                        }

                        delta += delta / 2 + ASPIRATION_STEP;
                        if delta > 1200 {
                            alpha = -INF_SCORE;
                            beta = INF_SCORE;
                        }
                    }
                } else {
                    main_worker.search_root_depth(
                        &mut root_moves,
                        depth as i32,
                        -INF_SCORE,
                        INF_SCORE,
                        collect_this,
                    )
                };

            if main_worker.aborted {
                break;
            }

            let mut total_nodes = global_nodes.load(Ordering::Relaxed) + main_worker.unpublished;

            if !iter_move.is_none() {
                best_move = iter_move;
                best_score = iter_score;
                completed_depth = depth;
                collected_exact = collect_this;
                if collect_this {
                    final_root_scores.clone_from(&root_moves);
                }
                best_pv = main_worker.current_pv(board, best_move, (depth as usize + 8).min(32));

                let elapsed_ms = start_time.elapsed().as_millis().max(1) as u64;
                total_nodes = global_nodes.load(Ordering::Relaxed) + main_worker.unpublished;
                let nps = total_nodes.saturating_mul(1000) / elapsed_ms;

                let backend_label = "CPU SMP";

                best_seldepth = main_worker.seldepth.max(depth);

                on_info(SearchInfo {
                    depth,
                    seldepth: best_seldepth,
                    score_cp: best_score,
                    nodes: total_nodes,
                    nps,
                    hashfull: self.tt.hashfull(),
                    tbhits: tbhits(),
                    elapsed_ms,
                    best_move,
                    pv: best_pv.clone(),
                    backend_label,
                });
            }

            // Soft-bound check strictly between completed iterative deepening depths.
            let root_total_nodes = main_worker.total_root_nodes;
            let best_move_nodes = main_worker.root_nodes_for(best_move);
            let (fb_total_nodes, fb_best_nodes) = if limits.nodes.is_some() {
                let scaled_best = if root_total_nodes > 0 {
                    ((best_move_nodes as u128 * total_nodes as u128) / root_total_nodes as u128)
                        as u64
                } else {
                    0
                };
                (total_nodes, scaled_best)
            } else {
                (root_total_nodes, best_move_nodes)
            };

            let feedback = DepthFeedback {
                depth,
                best_move,
                score_cp: best_score,
                total_nodes: fb_total_nodes,
                best_move_nodes: fb_best_nodes,
                legal_moves: legal_list.len(),
                aspiration_researches,
            };

            if limits
                .mate
                .is_some_and(|n| best_score >= MATE_SCORE - (2 * i32::from(n) - 1))
                || tm.should_stop_soft(&feedback)
            {
                break;
            }
        }

        // Stop and wait for all active Lazy SMP helpers BEFORE flushing main remainder.
        let helper_votes = pool_guard.wait_and_take_results();
        drop(pool_guard);
        main_worker.flush_nodes();
        drop(main_guard);

        // Mate-safe weighted thread voting across thread 0 and completed helper threads.
        if !helper_votes.is_empty() && config.strength >= 100 && completed_depth >= 1 {
            let mut candidates = Vec::with_capacity(1 + helper_votes.len());
            candidates.push(ThreadVote {
                best_move,
                score_cp: best_score,
                completed_depth,
                seldepth: best_seldepth.max(completed_depth),
                pv: best_pv.clone(),
            });
            for v in helper_votes {
                if v.completed_depth >= 1 && !v.best_move.is_none() {
                    candidates.push(v);
                }
            }
            if candidates.len() > 1 {
                if let Some(w) = select_voted_winner(&candidates) {
                    best_move = w.best_move;
                    best_score = w.score_cp;
                    completed_depth = w.completed_depth;
                    best_seldepth = w.seldepth.max(w.completed_depth);
                    best_pv = w.pv.clone();
                }
            }
        }
        if completed_depth != 0 {
            self.timeman.finish_search(&tm, best_score);
        }

        // Apply humanized move selection below 100% strength
        if collected_exact && final_root_scores.len() > 1 {
            final_root_scores.sort_by(|a, b| b.1.cmp(&a.1));
            let (chosen_mv, chosen_sc) = choose_humanized_move(
                board,
                &final_root_scores,
                config.strength,
                config.seed ^ global_nodes.load(Ordering::Relaxed),
            );
            if !chosen_mv.is_none() {
                best_move = chosen_mv;
                best_score = chosen_sc;
                best_pv = extract_pv(board, &self.tt, best_move, 16);
            }
        }

        let elapsed_ms = start_time.elapsed().as_millis().max(1) as u64;
        let total_nodes = global_nodes.load(Ordering::Relaxed);
        let nps = total_nodes.saturating_mul(1000) / elapsed_ms;

        let backend_label = "CPU SMP";

        emit_final_info(
            board,
            &self.tt,
            best_move,
            best_score,
            completed_depth,
            best_seldepth,
            &mut best_pv,
            total_nodes,
            elapsed_ms,
            nps,
            backend_label,
            tbhits(),
            &mut on_info,
        );

        // Extract legal ponder move from PV, falling back to verified-legal TT follow-up.
        let ponder_move = if best_move.is_none() {
            None
        } else {
            let mut after = board.clone();
            after.make_move(best_move);
            let mut leg = MoveList::new();
            generate_legal(&mut after, &mut leg);
            let pv_cand = if best_pv.first().copied() == Some(best_move) {
                best_pv
                    .get(1)
                    .copied()
                    .filter(|m| !m.is_none() && leg.as_slice().contains(m))
            } else {
                None
            };
            pv_cand.or_else(|| {
                self.tt.probe(after.hash, 1).and_then(|hit| {
                    (!hit.mv.is_none() && leg.as_slice().contains(&hit.mv)).then_some(hit.mv)
                })
            })
        };

        SearchResult {
            best_move,
            ponder_move,
            score_cp: best_score,
            depth: completed_depth,
            nodes: total_nodes,
            nps,
            elapsed_ms,
            pv: best_pv,
        }
    }
}
