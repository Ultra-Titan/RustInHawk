//! Lazy SMP PVS search engine with fixed-point fractional LMR (`LMR_SCALE = 1024`),
//! hindsight depth adjustments, threat/pawn/continuation histories, and 6-table correction history.

use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
#[cfg(test)]
use std::time::Duration;
use std::time::Instant;

use crate::chess::bitboard::*;
use crate::chess::board::{Board, ThreatMasks};
use crate::chess::movegen::{generate_legal, has_legal_move, MoveList};
use crate::eval::nnue::{NnueNet, NnueStack};
#[cfg(feature = "gui")]
use crate::gui::gpu_eval::GpuEvaluator;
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
    /// Unified UCI/GUI search limits governed solely by `crate::search::timemgr`.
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
    root_move_nodes: [(Move, u64); 256],
    root_move_count: usize,
    total_root_nodes: u64,
    pv_table: Box<[[Move; MAX_PLY]; MAX_PLY]>,
    pv_len: [usize; MAX_PLY + 1],
    last_clear_epoch: u64,
    has_searched: bool,
}

impl Worker {
    #[inline(always)]
    fn table(&self) -> &TranspositionTable {
        &self.session.as_ref().expect("active worker").tt
    }

    #[cfg(test)]
    fn new_boxed(
        thread_id: usize,
        board: Board,
        net: Arc<NnueNet>,
        tt: Arc<TranspositionTable>,
        hard_limit: HardLimitHandle,
        global_nodes: Arc<AtomicU64>,
        mut heuristics: PersistentHeuristics,
    ) -> Box<Self> {
        heuristics.ensure_allocated();
        let mut nnue = NnueStack::new();
        nnue.refresh(&board, &net);

        let mut lmr_table = [[0i32; 64]; 64];
        for d in 1..64 {
            for m in 1..64 {
                let r = ((0.75 + (d as f64).ln() * (m as f64).ln() / 2.25) * LMR_SCALE as f64)
                    .round() as i32;
                lmr_table[d][m] = r.max(0);
            }
        }

        Box::new(Self {
            thread_id,
            board,
            nnue,
            restricted_root: false,
            unpublished: 0,
            poll_stride: hard_limit.poll_stride(0),
            session: Some(WorkerSession {
                net,
                tt,
                hard_limit,
                global_nodes,
            }),
            local_nodes: 0,
            seldepth: 0,
            aborted: false,
            nmp_min_ply: 0,
            root_move_nodes: [(Move::NONE, 0); 256],
            root_move_count: 0,
            total_root_nodes: 0,
            stack: [StackEntry::default(); MAX_PLY + 4],
            threats: Box::new([ThreatMasks::default(); MAX_PLY + 4]),
            threats_valid: [false; MAX_PLY + 4],
            pv_table: Box::new([[Move::NONE; MAX_PLY]; MAX_PLY]),
            pv_len: [0; MAX_PLY + 1],
            killers: [[Move::NONE; 2]; MAX_PLY],
            countermoves: heuristics.countermoves,
            threat_history: heuristics.threat_history,
            pawn_history: heuristics.pawn_history,
            capture_history: heuristics.capture_history,
            cont_history: heuristics.cont_history,
            corr: heuristics.corr,
            lmr_table,
            last_clear_epoch: 0,
            has_searched: false,
        })
    }

    fn new_unprimed(thread_id: usize, clear_epoch: u64) -> Box<Self> {
        let mut heuristics = PersistentHeuristics::new();
        heuristics.ensure_allocated();

        let mut lmr_table = [[0i32; 64]; 64];
        for d in 1..64 {
            for m in 1..64 {
                let r = ((0.75 + (d as f64).ln() * (m as f64).ln() / 2.25) * LMR_SCALE as f64)
                    .round() as i32;
                lmr_table[d][m] = r.max(0);
            }
        }

        Box::new(Self {
            thread_id,
            board: Board::empty(),
            nnue: NnueStack::new(),
            restricted_root: false,
            unpublished: 0,
            poll_stride: NODE_CHECK_MASK + 1,
            session: None,
            local_nodes: 0,
            seldepth: 0,
            aborted: false,
            nmp_min_ply: 0,
            root_move_nodes: [(Move::NONE, 0); 256],
            root_move_count: 0,
            total_root_nodes: 0,
            stack: [StackEntry::default(); MAX_PLY + 4],
            threats: Box::new([ThreatMasks::default(); MAX_PLY + 4]),
            threats_valid: [false; MAX_PLY + 4],
            pv_table: Box::new([[Move::NONE; MAX_PLY]; MAX_PLY]),
            pv_len: [0; MAX_PLY + 1],
            killers: [[Move::NONE; 2]; MAX_PLY],
            countermoves: heuristics.countermoves,
            threat_history: heuristics.threat_history,
            pawn_history: heuristics.pawn_history,
            capture_history: heuristics.capture_history,
            cont_history: heuristics.cont_history,
            corr: heuristics.corr,
            lmr_table,
            last_clear_epoch: clear_epoch,
            has_searched: false,
        })
    }

    fn decay_for_new_move(&mut self) {
        for v in &mut self.threat_history {
            *v >>= 1;
        }
        for v in &mut self.pawn_history {
            *v >>= 1;
        }
        for piece_row in &mut self.capture_history {
            for sq_row in piece_row {
                for v in sq_row {
                    *v >>= 1;
                }
            }
        }
        for v in &mut self.cont_history {
            *v >>= 1;
        }
    }

    fn clear_heuristics(&mut self) {
        self.countermoves = [[Move::NONE; 64]; 12];
        self.threat_history.fill(0);
        self.pawn_history.fill(0);
        self.capture_history = [[[0i16; 6]; 64]; 12];
        self.cont_history.fill(0);
        self.corr.clear();
    }

    fn prepare_for_search(
        &mut self,
        board: &Board,
        net: Arc<NnueNet>,
        tt: Arc<TranspositionTable>,
        hard_limit: HardLimitHandle,
        global_nodes: Arc<AtomicU64>,
        clear_epoch: u64,
    ) {
        self.board.clone_from(board);
        self.unpublished = 0;
        self.poll_stride = hard_limit.poll_stride(0);
        self.nnue.refresh(&self.board, &net);
        self.session = Some(WorkerSession {
            net,
            tt,
            hard_limit,
            global_nodes,
        });
        self.local_nodes = 0;
        self.seldepth = 0;
        self.aborted = false;
        self.nmp_min_ply = 0;
        self.root_move_count = 0;
        self.total_root_nodes = 0;
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        self.stack.fill(StackEntry::default());
        self.threats_valid.fill(false);
        self.pv_len.fill(0);

        if self.last_clear_epoch != clear_epoch {
            self.clear_heuristics();
            self.last_clear_epoch = clear_epoch;
        } else if self.has_searched {
            self.decay_for_new_move();
        }
        self.has_searched = true;
    }

    #[inline(always)]
    fn cont_corr_index(&self, ply: usize) -> Option<usize> {
        if ply < 2 {
            return None;
        }
        let p1 = &self.stack[ply - 1];
        let p2 = &self.stack[ply - 2];
        if p1.current_move.is_none() || p2.current_move.is_none() {
            return None;
        }
        let (Some(piece1), Some(piece2)) = (p1.moved_piece, p2.moved_piece) else {
            return None;
        };
        let prev1_slot = piece1.index12() * 64 + (p1.current_move.to_sq() as usize);
        let prev2_slot = piece2.index12() * 64 + (p2.current_move.to_sq() as usize);
        Some(prev2_slot * CONT_STRIDE + prev1_slot)
    }

    #[inline(always)]
    fn correct_eval(&self, ply: usize) -> i32 {
        self.corr.correction_cp(
            self.board.side.index(),
            self.board.pawn_hash,
            self.board.non_pawn_hash,
            self.board.minor_hash,
            self.board.major_hash,
            self.cont_corr_index(ply),
        )
    }

    #[inline]
    fn store_bound(
        &self,
        mv: Move,
        score: i32,
        raw: i32,
        depth: i32,
        flag: u8,
        pv: bool,
        ply: i32,
    ) {
        if !(ply == 0 && self.restricted_root) && score_eligible(self.board.halfmove_clock) {
            self.table()
                .store(self.board.hash, mv, score, raw, depth, flag, pv, ply);
        }
    }

    #[inline]
    fn init_root_nodes(&mut self, root_moves: &[(Move, i32)]) {
        self.root_move_count = root_moves.len().min(256);
        self.total_root_nodes = 0;
        for (i, &(mv, _)) in root_moves.iter().take(self.root_move_count).enumerate() {
            self.root_move_nodes[i] = (mv, 0);
        }
    }

    #[inline(always)]
    fn record_root_move_nodes(&mut self, mv: Move, delta: u64) {
        self.total_root_nodes = self.total_root_nodes.saturating_add(delta);
        for i in 0..self.root_move_count {
            if self.root_move_nodes[i].0 == mv {
                self.root_move_nodes[i].1 = self.root_move_nodes[i].1.saturating_add(delta);
                return;
            }
        }
    }

    #[inline(always)]
    fn root_nodes_for(&self, mv: Move) -> u64 {
        for i in 0..self.root_move_count {
            if self.root_move_nodes[i].0 == mv {
                return self.root_move_nodes[i].1;
            }
        }
        0
    }

    #[inline(always)]
    fn ensure_threats(&mut self, ply: usize) -> ThreatMasks {
        if !self.threats_valid[ply] {
            self.threats[ply] = self.board.compute_threats(self.board.side.flip());
            self.threats_valid[ply] = true;
        }
        self.threats[ply]
    }

    #[inline(always)]
    fn draw_score(&self) -> i32 {
        1 - ((self.local_nodes & 2) as i32)
    }

    #[inline(never)]
    fn fifty_move_score(&mut self, ply: usize) -> i32 {
        if self.board.in_check(self.board.side) {
            let mut legal = MoveList::new();
            generate_legal(&mut self.board, &mut legal);
            if legal.is_empty() {
                return -MATE_SCORE + ply as i32;
            }
        }
        self.draw_score()
    }

    #[inline(always)]
    fn check_stop(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        self.local_nodes += 1;
        self.unpublished += 1;
        if self.unpublished < self.poll_stride {
            return false;
        }
        let session = self.session.as_ref().unwrap();
        let total = session
            .global_nodes
            .fetch_add(self.unpublished, Ordering::Relaxed)
            + self.unpublished;
        self.unpublished = 0;
        self.poll_stride = session.hard_limit.poll_stride(total);
        self.aborted = session.hard_limit.check_hard_limit_unmasked(total);
        self.aborted
    }

    fn flush_nodes(&mut self) {
        if self.unpublished != 0 {
            self.session
                .as_ref()
                .unwrap()
                .global_nodes
                .fetch_add(self.unpublished, Ordering::Relaxed);
            self.unpublished = 0;
        }
    }

    /// Evaluates the current leaf position with NNUE + Opposite-Colored Bishop / Fortress
    /// endgame draw scaling (undampened so TT `static_eval` and `corr` stay clock-independent).
    #[inline]
    fn eval_leaf(&mut self) -> i32 {
        let net = &self.session.as_ref().expect("active worker").net;
        let mut eval = self.nnue.evaluate(&self.board, net);
        eval = scale_endgame_fortress(&self.board, eval, net.is_external);
        eval.clamp(-MATE_THRESHOLD + 100, MATE_THRESHOLD - 100)
    }

    #[inline(always)]
    fn dampen_eval_50move(&self, eval: i32) -> i32 {
        eval * (200 - self.board.halfmove_clock.min(100) as i32) / 200
    }

    #[inline(always)]
    fn make_and_record(&mut self, mv: Move, ply: usize) {
        let moved = self.board.mailbox[mv.from_sq() as usize];
        self.stack[ply].current_move = mv;
        self.stack[ply].moved_piece = moved;
        self.nnue
            .push_move(&self.board, mv, &self.session.as_ref().unwrap().net);
        self.board.make_move(mv);
    }

    #[inline(always)]
    fn unmake(&mut self) {
        self.board.unmake_move_fast();
        self.nnue.pop_move();
    }

    #[inline(always)]
    fn cont_index(prev_piece: Piece, prev_to: u8, cur_piece: Piece, cur_to: u8) -> usize {
        let prev_slot = prev_piece.index12() * 64 + (prev_to as usize);
        let cur_slot = cur_piece.index12() * 64 + (cur_to as usize);
        prev_slot * CONT_STRIDE + cur_slot
    }

    #[inline(always)]
    fn cont_score_at(&self, prev_ply: usize, cur_piece: Piece, cur_to: u8) -> i32 {
        let entry = &self.stack[prev_ply];
        if entry.current_move.is_none() {
            return 0;
        }
        if let Some(pp) = entry.moved_piece {
            let idx = Self::cont_index(pp, entry.current_move.to_sq(), cur_piece, cur_to);
            unsafe { *self.cont_history.get_unchecked(idx) as i32 }
        } else {
            0
        }
    }

    #[inline(always)]
    fn quiet_history_score_with_piece(
        &self,
        mv: Move,
        cur_piece: Option<Piece>,
        ply: usize,
        enemy_threats_all: u64,
    ) -> i32 {
        let from_sq = mv.from_sq();
        let to = mv.to_sq();
        let side = self.board.side.index();
        let ft = (enemy_threats_all & sq_bb(from_sq)) != 0;
        let tt = (enemy_threats_all & sq_bb(to)) != 0;
        let th_idx = threat_hist_index(side, from_sq as usize, to as usize, ft, tt);
        let mut score = unsafe { *self.threat_history.get_unchecked(th_idx) as i32 };

        if let Some(cur_piece) = cur_piece {
            let ph_idx = pawn_hist_index(self.board.pawn_hash, cur_piece.index12(), to as usize);
            score += unsafe { *self.pawn_history.get_unchecked(ph_idx) as i32 };
            if ply >= 1 {
                score += self.cont_score_at(ply - 1, cur_piece, to);
            }
            if ply >= 2 {
                score += self.cont_score_at(ply - 2, cur_piece, to);
            }
            if ply >= 4 {
                score += self.cont_score_at(ply - 4, cur_piece, to) / 2;
            }
        }
        score
    }

    #[inline(always)]
    fn quiet_history_score(&self, mv: Move, ply: usize, enemy_threats_all: u64) -> i32 {
        self.quiet_history_score_with_piece(
            mv,
            self.board.mailbox[mv.from_sq() as usize],
            ply,
            enemy_threats_all,
        )
    }

    #[inline(always)]
    fn capture_history_entry(&self, moved: Piece, to: u8, cap_kind: PieceKind) -> i32 {
        self.capture_history[moved.index12()][to as usize][cap_kind.index()] as i32
    }

    #[inline(always)]
    fn countermove_for(&self, ply: usize) -> Move {
        if ply == 0 {
            return Move::NONE;
        }
        let prev = &self.stack[ply - 1];
        if prev.current_move.is_none() {
            return Move::NONE;
        }
        if let Some(pp) = prev.moved_piece {
            self.countermoves[pp.index12()][prev.current_move.to_sq() as usize]
        } else {
            Move::NONE
        }
    }

    #[inline]
    fn update_quiet_history_all(
        &mut self,
        mv: Move,
        moved: Piece,
        ply: usize,
        enemy_threats_all: u64,
        pawn_hash: u64,
        bonus: i32,
    ) {
        let side = moved.color.index();
        let from_sq = mv.from_sq();
        let to = mv.to_sq();
        let ft = (enemy_threats_all & sq_bb(from_sq)) != 0;
        let tt = (enemy_threats_all & sq_bb(to)) != 0;

        let th_idx = threat_hist_index(side, from_sq as usize, to as usize, ft, tt);
        update_history_entry(&mut self.threat_history[th_idx], bonus);

        let ph_idx = pawn_hist_index(pawn_hash, moved.index12(), to as usize);
        update_history_entry(&mut self.pawn_history[ph_idx], bonus);

        // Sum-of-conthist gravity: read active 1/2/4-ply base sum BEFORE mutating.
        let mut indices = [None::<usize>; 3];
        let mut cont_total = 0i32;
        for (slot, &offset) in [1usize, 2, 4].iter().enumerate() {
            if ply >= offset {
                let prev = &self.stack[ply - offset];
                if !prev.current_move.is_none() {
                    if let Some(pp) = prev.moved_piece {
                        let idx = Self::cont_index(pp, prev.current_move.to_sq(), moved, to);
                        indices[slot] = Some(idx);
                        cont_total += self.cont_history[idx] as i32;
                    }
                }
            }
        }
        for (slot, &offset) in [1usize, 2, 4].iter().enumerate() {
            if let Some(idx) = indices[slot] {
                let scaled = if offset == 4 { bonus / 2 } else { bonus };
                update_cont_entry_with_base(&mut self.cont_history[idx], cont_total, scaled);
            }
        }
    }

    #[inline]
    fn update_capture_history_one(&mut self, moved: Piece, to: u8, cap_kind: PieceKind, bonus: i32) {
        update_history_entry(
            &mut self.capture_history[moved.index12()][to as usize][cap_kind.index()],
            bonus,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn update_cutoff_heuristics(
        &mut self,
        best_mv: Move,
        best_moved: Piece,
        best_cap_kind: Option<PieceKind>,
        ply: usize,
        depth: i32,
        enemy_threats_all: u64,
        pawn_hash: u64,
        failing_node: bool,
        quiets_tried: &[(Move, Piece)],
        captures_tried: &[(Move, Piece, PieceKind)],
    ) {
        let bonus_depth = if failing_node { depth + 1 } else { depth };
        let bonus = (16 * bonus_depth * bonus_depth + 128 * bonus_depth - 64).clamp(64, 2400);
        let malus = (12 * depth * depth + 96 * depth - 48).clamp(48, 1800);

        if !best_mv.is_tactical() {
            // Update Killer moves
            if ply < MAX_PLY && self.killers[ply][0] != best_mv {
                self.killers[ply][1] = self.killers[ply][0];
                self.killers[ply][0] = best_mv;
            }
            // Update Countermove
            if ply >= 1 {
                let prev = &self.stack[ply - 1];
                if !prev.current_move.is_none() {
                    if let Some(pp) = prev.moved_piece {
                        self.countermoves[pp.index12()][prev.current_move.to_sq() as usize] =
                            best_mv;
                    }
                }
            }
            // Positive reinforcement for cutoff quiet move
            self.update_quiet_history_all(
                best_mv,
                best_moved,
                ply,
                enemy_threats_all,
                pawn_hash,
                bonus,
            );

            // Asymmetric gravity malus for earlier quiet moves that failed to cut off
            for &(qm, qp) in quiets_tried {
                if qm != best_mv {
                    self.update_quiet_history_all(
                        qm,
                        qp,
                        ply,
                        enemy_threats_all,
                        pawn_hash,
                        -malus,
                    );
                }
            }
        } else if let Some(ck) = best_cap_kind {
            self.update_capture_history_one(best_moved, best_mv.to_sq(), ck, bonus);
        }

        // Apply capture history malus to earlier captures that failed to cut off
        for &(cm, cp, ck) in captures_tried {
            if cm != best_mv {
                self.update_capture_history_one(cp, cm.to_sq(), ck, -malus);
            }
        }
    }

    #[inline(always)]
    fn update_pv(&mut self, ply: usize, mv: Move) {
        if ply >= MAX_PLY {
            return;
        }
        self.pv_table[ply][ply] = mv;
        let child_end = if ply + 1 < MAX_PLY {
            self.pv_len[ply + 1].min(MAX_PLY)
        } else {
            ply + 1
        };
        for j in (ply + 1)..child_end {
            self.pv_table[ply][j] = self.pv_table[ply + 1][j];
        }
        self.pv_len[ply] = child_end.max(ply + 1);
    }

    // Quiescence search with TT probe/store, delta pruning, and SEE pruning.

    fn quiescence(&mut self, alpha: i32, beta: i32, ply: usize) -> i32 {
        if self.check_stop() {
            return 0;
        }
        if ply as u8 > self.seldepth {
            self.seldepth = ply as u8;
        }

        if self.board.is_fifty_move_rule() {
            return self.fifty_move_score(ply);
        }
        if self.board.is_insufficient_material() || self.board.is_repetition_with_ply(ply) {
            return self.draw_score();
        }

        self.quiescence_entered(alpha, beta, ply)
    }

    // Both callers have already counted this node and checked terminal draws.
    fn quiescence_entered(&mut self, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        let in_check = self.board.in_check(self.board.side);
        if !in_check
            && !self.board.has_non_pawn_material(self.board.side)
            && !has_legal_move(&mut self.board)
        {
            return 0;
        }
        if ply >= MAX_PLY - 2 {
            let raw = self.eval_leaf();
            return self.dampen_eval_50move(raw);
        }

        let pv_node = beta - alpha > 1;

        // Probe TT at depth = 0
        let mut tt_move = Move::NONE;
        let mut tt_pv = pv_node;
        let mut cached_eval = EVAL_NONE;
        if let Some(hit) = self.table().probe(self.board.hash, ply as i32) {
            tt_move = hit.mv;
            tt_pv = tt_pv || hit.tt_pv;
            cached_eval = hit.static_eval;
            if !pv_node && score_eligible(self.board.halfmove_clock) {
                match hit.flag {
                    TT_FLAG_EXACT => return hit.score,
                    TT_FLAG_LOWER if hit.score >= beta => return hit.score,
                    TT_FLAG_UPPER if hit.score <= alpha => return hit.score,
                    _ => {}
                }
            }
        }

        let mut raw_stand_pat = EVAL_NONE;
        let mut stand_pat = EVAL_NONE;
        let mut best_score = -INF_SCORE;

        if !in_check {
            raw_stand_pat = if cached_eval != EVAL_NONE {
                cached_eval
            } else {
                self.eval_leaf()
            };
            stand_pat = self
                .dampen_eval_50move(raw_stand_pat + self.correct_eval(ply))
                .clamp(-MATE_THRESHOLD + 100, MATE_THRESHOLD - 100);
            best_score = stand_pat;
            if stand_pat >= beta {
                if cached_eval == EVAL_NONE {
                    self.store_bound(
                        Move::NONE,
                        stand_pat,
                        raw_stand_pat,
                        0,
                        TT_FLAG_LOWER,
                        tt_pv,
                        ply as i32,
                    );
                }
                return stand_pat;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
        }

        let mut picker = MovePicker::new_qsearch(tt_move, in_check);
        let us = self.board.side;
        let mut pin_info: Option<(u64, u8)> = None;
        let mut best_move = Move::NONE;
        let mut legal_count = 0usize;

        while let Some(picked) = picker.next(
            &self.board,
            |m| self.quiet_history_score(m, ply, 0),
            |moved, to, ck| self.capture_history_entry(moved, to, ck),
        ) {
            let mv = picked.mv;
            let needs_post_make_check = if in_check {
                true
            } else {
                let from = mv.from_sq();
                let is_king = self.board.mailbox[from as usize]
                    .map_or(false, |p| p.kind == PieceKind::King);
                if mv.is_castle() {
                    false
                } else if is_king || mv.is_ep() {
                    true
                } else {
                    let (pinned, ksq) = *pin_info.get_or_insert_with(|| {
                        (self.board.blockers_for_king(us).0, self.board.king_sq(us))
                    });
                    if (pinned & sq_bb(from)) != 0
                        && (attacks().line[ksq as usize][from as usize] & sq_bb(mv.to_sq())) == 0
                    {
                        continue;
                    }
                    false
                }
            };

            if !in_check {
                // QS SEE Pruning: pin-aware, en-passant-aware, and promotion-aware (`crate::search::see`).
                // Keeps sound/equal captures, en passant captures, and sound promotions (incl. `=N`);
                // discards losing captures and suicidal promotions cleanly.
                if !see_ge(&self.board, mv, 0) {
                    continue;
                }
                // Delta Pruning: credit both captured piece (incl. EP pawn despite empty `to`)
                // and promotion material gain (`SEE_PIECE_VALUES[pk] - SEE_PAWN`).
                let cap_val = captured_value(&self.board, mv);
                let promo_gain = match mv.promotion_piece() {
                    Some(pk) => SEE_PIECE_VALUES[pk.index()] - SEE_PAWN,
                    None => 0,
                };
                if stand_pat + cap_val + promo_gain + 200 <= alpha {
                    continue;
                }
            }

            self.table().prefetch(self.board.key_after(mv));
            self.make_and_record(mv, ply);
            if needs_post_make_check {
                if self.board.in_check(us) {
                    self.unmake();
                    continue;
                }
            } else {
                debug_assert!(!self.board.in_check(us));
            }
            legal_count += 1;

            let score = -self.quiescence(-beta, -alpha, ply + 1);
            self.unmake();

            if self.aborted {
                return 0;
            }

            if score > best_score {
                best_score = score;
                if score > alpha {
                    best_move = mv;
                    alpha = score;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }

        if in_check && legal_count == 0 {
            return -MATE_SCORE + ply as i32;
        }

        let flag = if best_score >= beta {
            TT_FLAG_LOWER
        } else {
            TT_FLAG_UPPER
        };
        let store_ev = if in_check { EVAL_NONE } else { raw_stand_pat };
        self.store_bound(best_move, best_score, store_ev, 0, flag, tt_pv, ply as i32);

        best_score
    }

    // Principal variation search (negamax) parameterized on `NodeType`.

    fn negamax<N: NodeType>(
        &mut self,
        mut depth: i32,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
        cut_node: bool,
    ) -> i32 {
        if N::IS_PV && ply < MAX_PLY {
            self.pv_len[ply] = ply;
        }

        if self.check_stop() {
            return 0;
        }
        if ply as u8 > self.seldepth {
            self.seldepth = ply as u8;
        }

        let excluded_move = self.stack[ply].excluded_move;
        let in_singular = !excluded_move.is_none();

        if self.board.is_fifty_move_rule() {
            return self.fifty_move_score(ply);
        }
        // Draw detection (insufficient material, 2-fold repetition inside search)
        if self.board.is_insufficient_material() || self.board.is_repetition_with_ply(ply) {
            return self.draw_score();
        }
        // Upcoming repetition detection via cuckoo table (skipped in singular verification)
        let mut cycle_draw_floor: Option<i32> = None;
        let draw = self.draw_score();
        if !in_singular && alpha < draw && self.board.has_game_cycle(ply) {
            alpha = draw;
            cycle_draw_floor = Some(draw);
            if alpha >= beta {
                return alpha;
            }
        }

        // Mate-distance pruning
        alpha = alpha.max(-MATE_SCORE + ply as i32);
        beta = beta.min(MATE_SCORE - ply as i32 - 1);
        if alpha >= beta {
            return alpha;
        }

        if depth <= 0 || ply >= MAX_PLY - 2 {
            return self.quiescence_entered(alpha, beta, ply);
        }

        let in_check = self.board.in_check(self.board.side);
        self.stack[ply].in_check = in_check;
        self.stack[ply].reduction = 0;
        self.threats_valid[ply] = false;
        if ply > 0 {
            self.stack[ply].double_extensions = self.stack[ply - 1].double_extensions;
        } else {
            self.stack[ply].double_extensions = 0;
        }

        // Clear next-ply killers, excluded move, and child cutoff counter for fresh child traversal
        if ply + 1 < MAX_PLY {
            self.killers[ply + 1] = [Move::NONE; 2];
            self.stack[ply + 1].excluded_move = Move::NONE;
            self.stack[ply + 1].cutoff_count = 0;
        }

        // Transposition table probe (skipped during singular verification search).
        let mut tt_hit: Option<TtHit> = None;
        let mut tt_move = Move::NONE;
        let mut tt_pv = N::IS_PV;

        if !in_singular {
            if let Some(hit) = self.table().probe(self.board.hash, ply as i32) {
                tt_hit = score_eligible(self.board.halfmove_clock).then_some(hit);
                tt_move = hit.mv;
                tt_pv = tt_pv || hit.tt_pv;

                if !N::IS_PV && hit.depth >= depth && tt_hit.is_some() {
                    let cutoff = match hit.flag {
                        TT_FLAG_EXACT => true,
                        TT_FLAG_LOWER => hit.score >= beta,
                        TT_FLAG_UPPER => hit.score <= alpha,
                        _ => false,
                    };
                    if cutoff {
                        return hit.score;
                    }
                }
            }
        }
        self.stack[ply].tt_pv = tt_pv;
        let tt_capture = !tt_move.is_none() && tt_move.is_capture();

        // Raw static evaluation (cached in TT) plus correction history (no double-correction).
        let raw_static_eval = if in_check {
            EVAL_NONE
        } else if let Some(hit) = tt_hit {
            if hit.static_eval != EVAL_NONE {
                hit.static_eval
            } else {
                self.eval_leaf()
            }
        } else {
            self.eval_leaf()
        };
        let corr = if in_check { 0 } else { self.correct_eval(ply) };
        let undampened_eval = if in_check {
            EVAL_NONE
        } else {
            (raw_static_eval + corr).clamp(-MATE_THRESHOLD + 100, MATE_THRESHOLD - 100)
        };
        let corrected_eval = if in_check {
            EVAL_NONE
        } else {
            self.dampen_eval_50move(undampened_eval)
                .clamp(-MATE_THRESHOLD + 100, MATE_THRESHOLD - 100)
        };
        self.stack[ply].static_eval = corrected_eval;

        // Refine corrected static eval using TT bound when more informative
        let mut static_eval = corrected_eval;
        if !in_check {
            if let Some(hit) = tt_hit {
                let can_use = match hit.flag {
                    TT_FLAG_EXACT => true,
                    TT_FLAG_LOWER => hit.score > static_eval,
                    TT_FLAG_UPPER => hit.score < static_eval,
                    _ => false,
                };
                if can_use && hit.score.abs() < MATE_THRESHOLD {
                    static_eval = hit.score;
                }
            }
        }

        let improving = if in_check {
            false
        } else if ply >= 2 && self.stack[ply - 2].static_eval != EVAL_NONE {
            corrected_eval > self.stack[ply - 2].static_eval
        } else if ply >= 4 && self.stack[ply - 4].static_eval != EVAL_NONE {
            corrected_eval > self.stack[ply - 4].static_eval
        } else {
            true
        };

        let opponent_worsening = !in_check
            && ply >= 1
            && self.stack[ply - 1].static_eval != EVAL_NONE
            && (corrected_eval + self.stack[ply - 1].static_eval > 1);

        // Hindsight extensions / reductions based on opponent's prior LMR reduction
        if !in_check
            && !in_singular
            && ply >= 1
            && corrected_eval != EVAL_NONE
            && self.stack[ply - 1].static_eval != EVAL_NONE
        {
            let prior_reduction = self.stack[ply - 1].reduction;
            let eval_sum = corrected_eval + self.stack[ply - 1].static_eval;
            if prior_reduction >= 3 && !opponent_worsening && ply < MAX_PLY - 4 && depth < 16 {
                depth += 1;
            } else if prior_reduction >= 2 && depth >= 2 && eval_sum > 166 {
                depth -= 1;
            }
        }

        // Pre-move-loop pruning (non-PV, not in check, non-singular).
        // `enemy_threats` is computed lazily only inside RFP's 55 cp threat band or at the move loop.
        if !N::IS_PV && !in_check && !in_singular {
            // Threat-aware, correction-scaled reverse futility pruning (blended fail-high).
            if depth <= 8 && beta.abs() < MATE_THRESHOLD {
                let mut base_margin = 78 * depth - if improving { 65 } else { 0 };
                if opponent_worsening {
                    base_margin -= 18;
                }
                base_margin += corr.abs() / 4;
                if static_eval - (base_margin + 55).max(25) >= beta {
                    return (static_eval + beta) / 2;
                }
                if static_eval - base_margin.max(25) >= beta {
                    let et = self.ensure_threats(ply);
                    let lesser_threats = lesser_threats_bb(&self.board, self.board.side, &et);
                    let threat_bonus = if lesser_threats != 0 {
                        if (lesser_threats & lesser_threats.wrapping_sub(1)) != 0 {
                            55
                        } else {
                            28
                        }
                    } else {
                        0
                    };
                    let eff_margin = (base_margin + threat_bonus).max(25);
                    if static_eval - eff_margin >= beta {
                        return (static_eval + beta) / 2;
                    }
                }
            }

            // Razoring.
            if depth <= 2 && alpha.abs() < MATE_THRESHOLD {
                let razor_margin = 380 + 220 * depth * depth - if improving { 0 } else { 40 };
                if static_eval + razor_margin < alpha {
                    let q_score = self.quiescence(alpha, beta, ply);
                    if self.aborted {
                        return 0;
                    }
                    if q_score <= alpha {
                        return q_score;
                    }
                }
            }

            // Null move pruning with high-depth verification search.
            let prev_was_null = ply > 0 && self.stack[ply - 1].current_move.is_none();
            let tt_blocks_nmp = tt_hit.map_or(false, |h| {
                h.flag == TT_FLAG_UPPER && h.depth >= depth - 3 && h.score < beta
            });

            if depth >= 3
                && !prev_was_null
                && ply >= self.nmp_min_ply
                && static_eval >= beta
                && beta > -MATE_THRESHOLD
                && !tt_blocks_nmp
                && self.board.halfmove_clock < 90
                && self.board.has_non_pawn_material(self.board.side)
            {
                let r = (3 + depth / 3 + ((static_eval - beta) / 200).clamp(0, 3)).min(depth);
                self.stack[ply].current_move = Move::NONE;
                self.stack[ply].moved_piece = None;
                self.stack[ply].reduction = 0;
                let null_undo = self.board.make_null_move();
                let mut null_score =
                    -self.negamax::<NonPvNode>(depth - r, -beta, -beta + 1, ply + 1, !cut_node);
                self.board.unmake_null_move(null_undo);

                if self.aborted {
                    return 0;
                }

                if null_score >= beta {
                    if null_score >= MATE_THRESHOLD {
                        null_score = beta;
                    }

                    if depth < 12 || self.nmp_min_ply > 0 {
                        return null_score;
                    }

                    // Verification re-search with NMP disabled to prevent zugzwang blunders
                    let saved_stack = self.stack[ply];
                    let saved_threats = self.threats[ply];
                    let saved_threats_valid = self.threats_valid[ply];
                    let saved_child_cutoffs = self.stack[ply + 1].cutoff_count;
                    self.nmp_min_ply = ply + ((3 * (depth - r)) / 4).max(1) as usize;
                    let v_score = self.negamax::<NonPvNode>(depth - r, beta - 1, beta, ply, false);
                    self.nmp_min_ply = 0;
                    self.stack[ply] = saved_stack;
                    self.threats[ply] = saved_threats;
                    self.threats_valid[ply] = saved_threats_valid;
                    self.stack[ply + 1].cutoff_count = saved_child_cutoffs;

                    if self.aborted {
                        return 0;
                    }
                    if v_score >= beta {
                        return null_score;
                    }
                }
            }

            // ProbCut: prune non-PV nodes where a tactical capture clears beta + 180.
            if depth >= 5 && beta.abs() < MATE_THRESHOLD {
                let probcut_beta = (beta + 180).min(MATE_THRESHOLD - 1);
                let tt_blocks_pc = tt_hit.map_or(false, |h| {
                    h.depth >= depth - 3
                        && (h.flag == TT_FLAG_UPPER || h.flag == TT_FLAG_EXACT)
                        && h.score < probcut_beta
                });

                if !tt_blocks_pc {
                    let us = self.board.side;
                    let see_thresh = (probcut_beta - corrected_eval).max(0);
                    let mut pc_picker = MovePicker::new_probcut(tt_move, see_thresh);

                    while let Some(picked) = pc_picker.next(
                        &self.board,
                        |_| 0,
                        |moved, to, ck| self.capture_history_entry(moved, to, ck),
                    ) {
                        let mv = picked.mv;

                        self.make_and_record(mv, ply);
                        if self.board.in_check(us) {
                            self.unmake();
                            continue;
                        }
                        self.table().prefetch(self.board.hash);

                        // Fast qsearch filter before reduced main search
                        let mut pc_score = -self.quiescence(-probcut_beta, -probcut_beta + 1, ply + 1);
                        if pc_score >= probcut_beta && !self.aborted {
                            pc_score = -self.negamax::<NonPvNode>(
                                depth - 4,
                                -probcut_beta,
                                -probcut_beta + 1,
                                ply + 1,
                                !cut_node,
                            );
                        }
                        self.unmake();

                        if self.aborted {
                            return 0;
                        }
                        if pc_score >= probcut_beta {
                            let pc_ret = if pc_score >= MATE_THRESHOLD {
                                beta
                            } else {
                                pc_score
                            };
                            self.store_bound(
                                mv,
                                pc_ret,
                                raw_static_eval,
                                depth - 3,
                                TT_FLAG_LOWER,
                                tt_pv,
                                ply as i32,
                            );
                            return pc_ret;
                        }
                    }
                }
            }
        }

        // Internal iterative reduction when missing a TT move at PV or cut nodes.
        if !in_singular && depth >= 4 && tt_move.is_none() && (N::IS_PV || cut_node) {
            depth -= 1;
        }

        // Compute enemy threats lazily once we actually enter the main move loop.
        let enemy_threats = self.ensure_threats(ply);

        // Lazy staged move picker (skips movegen/SEE/history on TT cutoffs).
        let countermove = self.countermove_for(ply);
        let (k1, k2) = if ply < MAX_PLY {
            (self.killers[ply][0], self.killers[ply][1])
        } else {
            (Move::NONE, Move::NONE)
        };
        let mut picker = MovePicker::new_main(tt_move, k1, k2, countermove, in_check);

        let us = self.board.side;
        let mut pin_info: Option<(u64, u8)> = None;
        let orig_alpha = alpha;
        let mut best_move = Move::NONE;
        let mut best_score = -INF_SCORE;
        let mut legal_moves = 0usize;
        let mut skip_quiets = false;

        let mut quiets_tried: [MaybeUninit<(Move, Piece)>; 64] =
            [const { MaybeUninit::uninit() }; 64];
        let mut quiet_count = 0usize;
        let mut captures_tried: [MaybeUninit<(Move, Piece, PieceKind)>; 32] =
            [const { MaybeUninit::uninit() }; 32];
        let mut capture_count = 0usize;

        while let Some(picked) = picker.next(
            &self.board,
            |m| {
                let p = self.board.mailbox[m.from_sq() as usize];
                let tb = p.map_or(0, |piece| {
                    lesser_threat_order_bonus(piece.kind, m.from_sq(), m.to_sq(), &enemy_threats)
                });
                self.quiet_history_score_with_piece(m, p, ply, enemy_threats.all) + tb
            },
            |moved, to, ck| self.capture_history_entry(moved, to, ck),
        ) {
            let mv = picked.mv;

            if mv == excluded_move {
                continue;
            }

            let is_quiet = !mv.is_tactical();
            if is_quiet && skip_quiets {
                continue;
            }

            let Some(moved_piece) = self.board.mailbox[mv.from_sq() as usize] else {
                continue;
            };
            let cap_kind = if mv.is_capture() {
                captured_piece_kind(&self.board, mv)
            } else {
                None
            };

            let quiet_hist = if is_quiet {
                if picked.stage == PickStage::Quiet {
                    let tb = lesser_threat_order_bonus(
                        moved_piece.kind,
                        mv.from_sq(),
                        mv.to_sq(),
                        &enemy_threats,
                    );
                    picked.score - tb
                } else {
                    self.quiet_history_score_with_piece(
                        mv,
                        Some(moved_piece),
                        ply,
                        enemy_threats.all,
                    )
                }
            } else {
                0
            };
            let cap_hist = match cap_kind {
                Some(ck) => self.capture_history_entry(moved_piece, mv.to_sq(), ck),
                None => 0,
            };
            let is_killer_or_counter = is_quiet
                && (matches!(
                    picked.stage,
                    PickStage::Killer1 | PickStage::Killer2 | PickStage::Countermove
                ) || (matches!(picked.stage, PickStage::Tt | PickStage::Evasion)
                    && ((mv == k1 || mv == k2)
                        || (!countermove.is_none() && mv == countermove))));
            let gives_check = move_gives_check(&self.board, mv);

            // Move-loop pruning (after at least one legal move searched and not mated).
            if legal_moves >= 1 && best_score > -MATE_THRESHOLD && !gives_check {
                let d_idx = (depth as usize).clamp(1, 63);
                let m_idx = legal_moves.clamp(1, 63);
                let lmr_est = (self.lmr_table[d_idx][m_idx] + LMR_SCALE / 2) >> 10;
                let lmr_depth = (depth - lmr_est).max(0);

                if is_quiet {
                    // Late Move Pruning (LMP / Move Count Pruning)
                    if !N::IS_PV && depth <= 8 {
                        let lmp_limit = if improving {
                            3 + depth * depth
                        } else {
                            (3 + depth * depth) / 2
                        };
                        if (legal_moves as i32) >= lmp_limit {
                            skip_quiets = true;
                            picker.skip_quiets();
                            continue;
                        }
                    }

                    // Futility Pruning at shallow depths
                    if !N::IS_PV && !in_check && lmr_depth <= 7 && alpha.abs() < MATE_THRESHOLD {
                        let fut_margin =
                            100 + 85 * lmr_depth + if improving { 45 } else { 0 };
                        if static_eval + fut_margin <= alpha {
                            skip_quiets = true;
                            picker.skip_quiets();
                            continue;
                        }
                    }

                    // History Pruning for deeply disfavored quiet moves
                    if !N::IS_PV && !in_check && depth <= 5 && quiet_hist < -2400 * depth {
                        continue;
                    }

                    // PVS SEE Pruning for quiet moves
                    if !in_check && depth <= 8 && !see_ge(&self.board, mv, -20 * depth * depth) {
                        continue;
                    }
                } else {
                    // PVS SEE Pruning for bad captures
                    if !in_check
                        && depth <= 8
                        && !mv.is_promotion()
                        && picked.stage != PickStage::GoodNoisy
                        && !see_ge(&self.board, mv, -90 * depth)
                    {
                        continue;
                    }
                }
            }

            // Singular extensions (single, double, negative) and multi-cut.
            let mut extension: i32 = 0;
            let mut did_double_ext = false;

            if !in_singular
                && depth >= 7
                && mv == tt_move
                && ply < MAX_PLY - 8
            {
                if let Some(hit) = tt_hit {
                    if hit.depth >= depth - 3
                        && (hit.flag == TT_FLAG_LOWER || hit.flag == TT_FLAG_EXACT)
                        && hit.score.abs() < MATE_THRESHOLD
                    {
                        if in_check || moved_piece.kind == PieceKind::King || mv.is_ep() {
                            self.board.make_move(mv);
                            let illegal = self.board.in_check(us);
                            self.board.unmake_move_fast();
                            if illegal {
                                continue;
                            }
                        } else {
                            let (pinned, ksq) = *pin_info.get_or_insert_with(|| {
                                (self.board.blockers_for_king(us).0, self.board.king_sq(us))
                            });
                            let from = mv.from_sq();
                            if (pinned & sq_bb(from)) != 0
                                && (attacks().line[ksq as usize][from as usize] & sq_bb(mv.to_sq()))
                                    == 0
                            {
                                continue;
                            }
                        }
                        let s_beta = (hit.score - 2 * depth).max(-MATE_THRESHOLD + 1);
                        let s_depth = (depth - 1) / 2;

                        let saved_stack = self.stack[ply];
                        let saved_threats = self.threats[ply];
                        let saved_threats_valid = self.threats_valid[ply];
                        let saved_child_cutoffs = self.stack[ply + 1].cutoff_count;
                        self.stack[ply].excluded_move = mv;
                        let s_score = self.negamax::<NonPvNode>(
                            s_depth,
                            s_beta - 1,
                            s_beta,
                            ply,
                            cut_node,
                        );
                        self.stack[ply] = saved_stack;
                        self.threats[ply] = saved_threats;
                        self.threats_valid[ply] = saved_threats_valid;
                        self.stack[ply + 1].cutoff_count = saved_child_cutoffs;

                        if self.aborted {
                            return 0;
                        }

                        if s_score < s_beta {
                            extension = 1;
                            // Double Extension on Non-PV nodes when TT move is overwhelmingly singular
                            if !N::IS_PV
                                && s_score < s_beta - 25
                                && self.stack[ply].double_extensions < 6
                            {
                                extension = 2;
                                did_double_ext = true;
                            }
                        } else if !N::IS_PV && s_beta >= beta {
                            // Multi-Cut: reduced search without TT move already fails high above beta
                            return s_beta;
                        } else if !N::IS_PV && s_score >= beta && beta < MATE_THRESHOLD {
                            // Cap unverified mate scores from reduced search to beta (no fake 28999)
                            return if s_score >= MATE_THRESHOLD {
                                beta
                            } else {
                                s_score
                            };
                        } else if !N::IS_PV && hit.score >= beta {
                            // Negative Extension: TT move isn't singular and already beats beta
                            extension = -1;
                        } else if !N::IS_PV && cut_node {
                            // Negative Extension at expected cut nodes
                            extension = -1;
                        }
                    }
                }
            }

            let need_check_ext_see = extension == 0 && gives_check && ply < MAX_PLY - 4;
            let need_cap_lmr_see = !is_quiet
                && !N::IS_PV
                && !gives_check
                && !mv.is_promotion()
                && depth >= 3
                && legal_moves >= 1;

            let good_see_zero = if need_check_ext_see || need_cap_lmr_see {
                if !is_quiet {
                    match picked.stage {
                        PickStage::GoodNoisy => true,
                        PickStage::BadNoisy => false,
                        _ => see_ge(&self.board, mv, 0),
                    }
                } else {
                    depth <= 4 || see_ge(&self.board, mv, 0)
                }
            } else {
                false
            };

            // Make move & verify legality (lazy O(1) pin check skips illegal make/unmake)
            let needs_post_make_check = if !in_check && mv.is_castle() {
                false
            } else if in_check || moved_piece.kind == PieceKind::King || mv.is_ep() {
                true
            } else {
                let (pinned, ksq) = *pin_info.get_or_insert_with(|| {
                    (self.board.blockers_for_king(us).0, self.board.king_sq(us))
                });
                let from = mv.from_sq();
                if (pinned & sq_bb(from)) != 0
                    && (attacks().line[ksq as usize][from as usize] & sq_bb(mv.to_sq())) == 0
                {
                    continue;
                }
                false
            };
            self.table().prefetch(self.board.key_after(mv));
            self.make_and_record(mv, ply);
            if needs_post_make_check {
                if self.board.in_check(us) {
                    self.unmake();
                    continue;
                }
            } else {
                debug_assert!(!self.board.in_check(us));
            }
            legal_moves += 1;
            debug_assert_eq!(gives_check, self.board.in_check(self.board.side));

            // Check Extension (safe when SEE >= 0, shallow depth, or double check)
            if extension == 0
                && gives_check
                && ply < MAX_PLY - 4
                && (good_see_zero || self.board.is_double_check(self.board.side))
            {
                extension = 1;
            }

            if did_double_ext {
                self.stack[ply].double_extensions = self.stack[ply].double_extensions.saturating_add(1);
            }

            let new_depth = (depth - 1 + extension).max(0);
            let mut score;
            let mut searched_as_pv = false;

            // Principal variation search with fixed-point fractional LMR.
            if legal_moves == 1 {
                if N::IS_PV {
                    searched_as_pv = true;
                    score = -self.negamax::<PvNode>(new_depth, -beta, -alpha, ply + 1, false);
                } else {
                    score = -self.negamax::<NonPvNode>(
                        new_depth,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        !cut_node,
                    );
                }
            } else {
                let mut reduction: i32 = 0;

                if depth >= 3 && new_depth >= 2 && legal_moves >= 2 {
                    let d_idx = (depth as usize).clamp(1, 63);
                    let m_idx = legal_moves.clamp(1, 63);

                    if is_quiet {
                        let mut r = self.lmr_table[d_idx][m_idx];
                        if N::IS_PV {
                            r -= LMR_SCALE;
                        }
                        if tt_pv {
                            r -= 768;
                        }
                        if !improving {
                            r += LMR_SCALE;
                        }
                        if cut_node {
                            r += if tt_pv { LMR_SCALE } else { 1792 };
                        }
                        if tt_capture {
                            r += LMR_SCALE;
                        }
                        if is_killer_or_counter {
                            r -= LMR_SCALE;
                        }
                        if gives_check {
                            r -= LMR_SCALE;
                        }
                        let child_cutoffs = self.stack[ply + 1].cutoff_count;
                        if child_cutoffs > 3 {
                            r += LMR_SCALE;
                        }
                        // Smooth continuous fractional history modulation (zero integer truncation)
                        r -= quiet_hist_lmr_delta(quiet_hist);
                        // Gentle fractional Lazy SMP thread diversity
                        if self.thread_id > 0 && ((self.thread_id + legal_moves) & 3) == 0 {
                            r -= 512;
                        }
                        reduction = round_lmr(r, new_depth);
                    } else if !N::IS_PV && !gives_check && !mv.is_promotion() && !good_see_zero {
                        // Modest fractional LMR for late losing captures
                        let mut r = self.lmr_table[d_idx][m_idx] / 2;
                        r -= ((cap_hist * LMR_SCALE) / 8192).clamp(-LMR_SCALE, LMR_SCALE);
                        reduction = round_lmr(r, new_depth);
                    }
                }

                // Zero-window LMR scout search
                if reduction > 0 {
                    let d_reduced = new_depth - reduction;
                    self.stack[ply].reduction = reduction;
                    score = -self.negamax::<NonPvNode>(
                        d_reduced,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        true,
                    );
                    self.stack[ply].reduction = 0;

                    // Re-search with deeper/shallower adjustment when reduced scout beat alpha
                    if score > alpha && !self.aborted {
                        let do_deeper = best_score > -MATE_THRESHOLD
                            && score > best_score + 50 + 2 * new_depth
                            && ply < MAX_PLY - 4;
                        let do_shallower = best_score > -MATE_THRESHOLD
                            && score < best_score + new_depth
                            && new_depth > 1;
                        let re_depth =
                            (new_depth + i32::from(do_deeper) - i32::from(do_shallower)).max(1);
                        if re_depth > d_reduced {
                            score = -self.negamax::<NonPvNode>(
                                re_depth,
                                -alpha - 1,
                                -alpha,
                                ply + 1,
                                !cut_node,
                            );
                        }
                    }
                } else {
                    score = -self.negamax::<NonPvNode>(
                        new_depth,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        !cut_node,
                    );
                }

                // Full-window PV re-search if scout beat alpha in a PV node
                if N::IS_PV && score > alpha && score < beta && !self.aborted {
                    searched_as_pv = true;
                    score = -self.negamax::<PvNode>(new_depth, -beta, -alpha, ply + 1, false);
                }
            }

            if did_double_ext {
                self.stack[ply].double_extensions = self.stack[ply].double_extensions.saturating_sub(1);
            }

            self.unmake();

            if self.aborted {
                return 0;
            }

            if score > best_score {
                best_score = score;
                if score > alpha {
                    best_move = mv;
                    alpha = score;

                    if N::IS_PV {
                        if searched_as_pv {
                            self.update_pv(ply, mv);
                        } else if ply < MAX_PLY {
                            self.pv_table[ply][ply] = mv;
                            self.pv_len[ply] = ply + 1;
                        }
                    }

                    if alpha >= beta {
                        if !in_singular && (extension < 2 || N::IS_PV) {
                            self.stack[ply].cutoff_count =
                                self.stack[ply].cutoff_count.saturating_add(1);
                        }
                        let failing_node =
                            corrected_eval != EVAL_NONE && corrected_eval <= orig_alpha;
                        let quiets_slice = unsafe {
                            std::slice::from_raw_parts(
                                quiets_tried.as_ptr() as *const (Move, Piece),
                                quiet_count,
                            )
                        };
                        let captures_slice = unsafe {
                            std::slice::from_raw_parts(
                                captures_tried.as_ptr() as *const (Move, Piece, PieceKind),
                                capture_count,
                            )
                        };
                        self.update_cutoff_heuristics(
                            mv,
                            moved_piece,
                            cap_kind,
                            ply,
                            depth,
                            enemy_threats.all,
                            self.board.pawn_hash,
                            failing_node,
                            quiets_slice,
                            captures_slice,
                        );
                        break;
                    }
                }
            }

            if is_quiet && quiet_count < quiets_tried.len() {
                quiets_tried[quiet_count].write((mv, moved_piece));
                quiet_count += 1;
            } else if let Some(ck) = cap_kind {
                if capture_count < captures_tried.len() {
                    captures_tried[capture_count].write((mv, moved_piece, ck));
                    capture_count += 1;
                }
            }
        }

        if legal_moves == 0 {
            return if in_singular {
                alpha
            } else if in_check {
                -MATE_SCORE + ply as i32
            } else {
                0
            };
        }

        // Preserve forced cycle draw floor if all searched moves failed low or the draw move was pruned.
        if let Some(draw_val) = cycle_draw_floor {
            if best_score < draw_val {
                best_score = draw_val;
            }
        }

        // Prior-move fail-low bonus: if this node failed low after a quiet opponent move,
        // reward that prior quiet move for refuting our position.
        if !in_singular && legal_moves > 0 && best_score <= orig_alpha && ply >= 1 && depth >= 2 {
            let prev = self.stack[ply - 1];
            if !prev.current_move.is_none() && !prev.current_move.is_tactical() {
                if let Some(prev_piece) = prev.moved_piece {
                    if let Some(last_undo) = self.board.history.last() {
                        if last_undo.mv == prev.current_move {
                            let prev_pawn_hash = last_undo.prev_pawn_hash;
                            let prior_bonus = (12 * depth * depth + 96 * depth).clamp(64, 1400);
                            self.update_quiet_history_all(
                                prev.current_move,
                                prev_piece,
                                ply - 1,
                                self.threats[ply - 1].all,
                                prev_pawn_hash,
                                prior_bonus,
                            );
                        }
                    }
                }
            }
        }

        // Transposition table store and correction history update (skipped in singular search).
        if !in_singular {
            let flag = if best_score >= beta {
                TT_FLAG_LOWER
            } else if best_score > orig_alpha {
                TT_FLAG_EXACT
            } else {
                TT_FLAG_UPPER
            };
            if cycle_draw_floor.map_or(true, |d| best_score != d) {
                self.store_bound(
                    best_move,
                    best_score,
                    raw_static_eval,
                    depth,
                    flag,
                    tt_pv,
                    ply as i32,
                );
            }

            // Update 6-table correction history on undampened residual error (best_score - undampened_eval).
            if !in_check
                && undampened_eval != EVAL_NONE
                && self.board.halfmove_clock < 60
                && best_score.abs() < MATE_THRESHOLD
                && (best_move.is_none() || !best_move.is_tactical())
                && cycle_draw_floor.map_or(true, |d| best_score != d)
            {
                let should_update = match flag {
                    TT_FLAG_EXACT => true,
                    TT_FLAG_LOWER => best_score > undampened_eval,
                    TT_FLAG_UPPER => best_score < undampened_eval,
                    _ => false,
                };
                if should_update {
                    self.corr.update(
                        self.board.side.index(),
                        self.board.pawn_hash,
                        self.board.non_pawn_hash,
                        self.board.minor_hash,
                        self.board.major_hash,
                        self.cont_corr_index(ply),
                        best_score - undampened_eval,
                        depth,
                    );
                }
            }
        }

        best_score
    }

    /// Searches a fixed ordered list of root moves at `depth` using aspiration window `(alpha, beta)`.
    /// Returns `(best_move, best_score)` and updates `root_moves` ordering + triangular PV table.
    fn search_root_depth(
        &mut self,
        root_moves: &mut Vec<(Move, i32)>,
        depth: i32,
        mut alpha: i32,
        beta: i32,
        collect_all_scores: bool,
    ) -> (Move, i32) {
        self.pv_len[0] = 0;
        let in_check = self.board.in_check(self.board.side);
        let raw_eval = if in_check {
            EVAL_NONE
        } else {
            self.eval_leaf()
        };
        let corrected_root_eval = if in_check {
            EVAL_NONE
        } else {
            self.dampen_eval_50move(raw_eval + self.correct_eval(0))
                .clamp(-MATE_THRESHOLD + 100, MATE_THRESHOLD - 100)
        };
        let root_threats = self.board.compute_threats(self.board.side.flip());
        self.threats[0] = root_threats;
        self.threats_valid[0] = true;
        self.stack[0] = StackEntry {
            static_eval: corrected_root_eval,
            reduction: 0,
            current_move: Move::NONE,
            moved_piece: None,
            excluded_move: Move::NONE,
            in_check,
            tt_pv: true,
            cutoff_count: 0,
            double_extensions: 0,
        };
        self.killers[1] = [Move::NONE; 2];
        self.stack[1].excluded_move = Move::NONE;
        self.stack[1].cutoff_count = 0;

        let mut best_move = root_moves[0].0;
        let mut best_score = -INF_SCORE;
        let orig_alpha = alpha;

        for idx in 0..root_moves.len() {
            let mv = root_moves[idx].0;
            let is_quiet = !mv.is_tactical();
            let gives_check = move_gives_check(&self.board, mv);
            let base_ext = gives_check && (!is_quiet || depth <= 4 || see_ge(&self.board, mv, 0));
            let nodes_before = self.local_nodes;

            self.make_and_record(mv, 0);
            self.table().prefetch(self.board.hash);
            debug_assert_eq!(gives_check, self.board.in_check(self.board.side));
            let ext = if base_ext || (gives_check && self.board.is_double_check(self.board.side)) {
                1
            } else {
                0
            };
            let new_depth = (depth - 1 + ext).max(0);

            let mut score;
            let mut searched_as_pv = false;
            if idx == 0 {
                searched_as_pv = true;
                score = -self.negamax::<PvNode>(new_depth, -beta, -alpha, 1, false);
            } else if collect_all_scores {
                searched_as_pv = true;
                // Humanized move scoring: obtain accurate scores within the maximum 405 cp selection band
                let floor = (best_score - 410).max(-INF_SCORE);
                score = -self.negamax::<PvNode>(new_depth, -beta, -floor, 1, false);
            } else {
                // Root LMR + PVS scout
                let mut r = 0;
                if depth >= 3 && new_depth >= 2 && idx >= 3 && is_quiet && !gives_check {
                    let d_idx = (depth as usize).clamp(1, 63);
                    let m_idx = (idx + 1).clamp(1, 63);
                    r = round_lmr(self.lmr_table[d_idx][m_idx] - LMR_SCALE, new_depth);
                }

                if r > 0 {
                    self.stack[0].reduction = r;
                    score = -self.negamax::<NonPvNode>(
                        new_depth - r,
                        -alpha - 1,
                        -alpha,
                        1,
                        true,
                    );
                    self.stack[0].reduction = 0;
                    if score > alpha && !self.aborted {
                        score = -self.negamax::<NonPvNode>(new_depth, -alpha - 1, -alpha, 1, true);
                    }
                } else {
                    score = -self.negamax::<NonPvNode>(new_depth, -alpha - 1, -alpha, 1, true);
                }

                if score > alpha && score < beta && !self.aborted {
                    searched_as_pv = true;
                    score = -self.negamax::<PvNode>(new_depth, -beta, -alpha, 1, false);
                }
            }

            self.unmake();

            let delta_nodes = self.local_nodes.saturating_sub(nodes_before);
            if self.thread_id == 0 {
                self.record_root_move_nodes(mv, delta_nodes);
            }

            if self.aborted {
                return (best_move, best_score);
            }

            root_moves[idx].1 = score;

            if score > best_score {
                best_score = score;
                best_move = mv;
                if score > alpha {
                    alpha = score;
                    if searched_as_pv {
                        self.update_pv(0, mv);
                    } else {
                        self.pv_table[0][0] = mv;
                        self.pv_len[0] = 1;
                    }
                    if !collect_all_scores && alpha >= beta {
                        break;
                    }
                }
            }
        }

        let flag = if best_score <= orig_alpha {
            TT_FLAG_UPPER
        } else if best_score >= beta {
            TT_FLAG_LOWER
        } else {
            TT_FLAG_EXACT
        };
        self.store_bound(best_move, best_score, raw_eval, depth, flag, true, 0);

        // Move best move to front for next iteration while preserving secondary order
        if let Some(pos) = root_moves.iter().position(|(m, _)| *m == best_move) {
            let best_item = root_moves.remove(pos);
            root_moves.insert(0, best_item);
        }

        (best_move, best_score)
    }

    fn current_pv(&self, root: &Board, best_move: Move, max_len: usize) -> Vec<Move> {
        let len = self.pv_len[0].min(max_len);
        let mut pv = Vec::with_capacity(max_len);
        if len > 0 && self.pv_table[0][0] == best_move {
            for j in 0..len {
                let m = self.pv_table[0][j];
                if m.is_none() {
                    break;
                }
                pv.push(m);
            }
        }
        if pv.is_empty() && !best_move.is_none() {
            return extract_pv(root, self.table(), best_move, max_len);
        }
        pv
    }
}

// Opposite-colored bishop and single-flank fortress draw scaling.

/// Scales evaluation down toward 0 in pure opposite-colored bishop endgames and single-flank
/// pawn fortresses so the engine avoids shuffling into 50-move draws and plays for real wins.
pub fn scale_endgame_fortress(board: &Board, eval: i32, is_external_nnue: bool) -> i32 {
    // Check if any knights, rooks, or queens remain on the board
    let non_bishop_pieces = board.pieces[1]
        | board.pieces[3]
        | board.pieces[4]
        | board.pieces[7]
        | board.pieces[9]
        | board.pieces[10];

    if non_bishop_pieces != 0 {
        return eval;
    }

    let wb = board.pieces[2];
    let bb = board.pieces[8];
    if wb.count_ones() == 1 && bb.count_ones() == 1 {
        let w_light = (wb & LIGHT_SQUARES) != 0;
        let b_light = (bb & LIGHT_SQUARES) != 0;
        if w_light != b_light {
            let all_pawns = board.pieces[0] | board.pieces[6];
            let queenside = FILE_A | FILE_B | FILE_C | FILE_D;
            let kingside = FILE_E | FILE_F | FILE_G | FILE_H;
            let single_flank = (all_pawns & queenside) == 0 || (all_pawns & kingside) == 0;

            if is_external_nnue {
                return if single_flank { eval / 3 } else { eval / 2 };
            } else {
                // Legacy non-external branch; retains compatibility scaling for non-external nets.
                return if single_flank {
                    (eval * 55) / 100
                } else {
                    (eval * 78) / 100
                };
            }
        }
    }

    eval
}

/// Extracts the Principal Variation by following Transposition Table best moves from `root`.
fn extract_pv(root: &Board, tt: &TranspositionTable, first_move: Move, max_len: usize) -> Vec<Move> {
    let mut pv = Vec::with_capacity(max_len);
    if first_move.is_none() {
        return pv;
    }
    let mut b = root.clone();
    let mut seen = Vec::with_capacity(max_len);
    let mut cur_mv = first_move;

    for _ in 0..max_len {
        let mut legal = MoveList::new();
        generate_legal(&mut b, &mut legal);
        if !legal.as_slice().contains(&cur_mv) {
            break;
        }
        pv.push(cur_mv);
        seen.push(b.hash);
        b.make_move(cur_mv);
        if seen.contains(&b.hash) {
            break;
        }
        if let Some(hit) = tt.probe(b.hash, pv.len() as i32) {
            if hit.mv.is_none() {
                break;
            }
            cur_mv = hit.mv;
        } else {
            break;
        }
    }
    pv
}

// Humanized move selection below 100% strength.

fn choose_humanized_move(
    root: &Board,
    scored_moves: &[(Move, i32)],
    strength: u8,
    seed: u64,
) -> (Move, i32) {
    if scored_moves.is_empty() {
        return (Move::NONE, 0);
    }
    if strength >= 100 || scored_moves.len() == 1 {
        return scored_moves[0];
    }

    let best_score = scored_moves.iter().map(|(_, s)| *s).max().unwrap_or(0);

    // Do not sample bounded alternatives to a winning mate.
    if best_score >= MATE_THRESHOLD {
        return scored_moves[0];
    }

    // Softmax temperature decreases from ~182 cp (strength=0) to ~12 cp (strength=99).
    let frac = (100.0 - strength as f64) / 100.0;
    let temperature = 12.0 + 170.0 * frac * frac;
    let max_drop = (45.0 + 360.0 * frac) as i32;

    let last_to = root.history.last().map(|u| u.mv.to_sq());

    let mut weights = Vec::with_capacity(scored_moves.len());
    let mut sum_w = 0.0f64;
    let mut scratch = root.clone();

    for &(mv, sc) in scored_moves {
        // Avoid unprovoked self-mates unless every move gets mated
        if sc <= -MATE_THRESHOLD && best_score > -MATE_THRESHOLD {
            weights.push(0.0);
            continue;
        }
        let drop = best_score - sc;
        if drop > max_drop {
            weights.push(0.0);
            continue;
        }

        let mut human_bias = 0.0f64;
        if last_to == Some(mv.to_sq()) && mv.is_capture() {
            human_bias += 24.0 * frac;
        }
        if mv.is_castle() {
            human_bias += 20.0 * frac;
        }
        scratch.make_move(mv);
        if scratch.in_check(scratch.side) {
            human_bias += 16.0 * frac;
        }
        scratch.unmake_move();

        let eff_diff = (sc as f64 + human_bias) - (best_score as f64);
        let w = (eff_diff / temperature).exp().max(1e-9);
        weights.push(w);
        sum_w += w;
    }

    if sum_w <= 0.0 {
        return scored_moves[0];
    }

    let mut rng = SplitMix64::new(seed ^ root.hash ^ (strength as u64).wrapping_mul(0x9E37_79B9));
    let u = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
    let mut acc = 0.0;
    let target = u * sum_w;

    for (i, &w) in weights.iter().enumerate() {
        acc += w;
        if acc >= target {
            return scored_moves[i];
        }
    }
    scored_moves[0]
}

fn score_root_move_cpu(
    board: &Board,
    mv: Move,
    tt_move: Move,
    enemy_threats_all: u64,
    worker: &Worker,
) -> i32 {
    if mv == tt_move {
        return 10_000_000;
    }
    if mv.is_tactical() {
        let victim = captured_value(board, mv);
        let attacker = board.mailbox[mv.from_sq() as usize]
            .map(|p| SEE_PIECE_VALUES[p.kind.index()])
            .unwrap_or(SEE_PAWN);
        let promo = mv
            .promotion_piece()
            .map(|pk| SEE_PIECE_VALUES[pk.index()])
            .unwrap_or(0);
        let mvv_lva = victim * 12 - attacker + promo * 10;
        let cap_hist = if mv.is_capture() {
            let from = mv.from_sq() as usize;
            let to = mv.to_sq() as usize;
            match (board.mailbox[from], captured_piece_kind(board, mv)) {
                (Some(moved), Some(ck)) => {
                    worker.capture_history[moved.index12()][to][ck.index()] as i32
                }
                _ => 0,
            }
        } else {
            0
        };
        if see_ge(board, mv, 0) {
            return 5_000_000 + mvv_lva * 16 + cap_hist;
        } else {
            return -2_000_000 + mvv_lva * 8 + cap_hist;
        }
    }
    let from = mv.from_sq();
    let to = mv.to_sq();
    let ft = (enemy_threats_all & sq_bb(from)) != 0;
    let tt = (enemy_threats_all & sq_bb(to)) != 0;
    let th_idx = threat_hist_index(board.side.index(), from as usize, to as usize, ft, tt);
    let mut score = worker.threat_history[th_idx] as i32;
    if let Some(moved) = board.mailbox[from as usize] {
        let ph_idx = pawn_hist_index(board.pawn_hash, moved.index12(), to as usize);
        score += worker.pawn_history[ph_idx] as i32;
    }
    score
}

// Persistent Lazy SMP thread pool (zero per-move spawn/alloc/join overhead).

struct SmpJob {
    board: Board,
    net: Arc<NnueNet>,
    tt: Arc<TranspositionTable>,
    hard_limit: HardLimitHandle,
    global_nodes: Arc<AtomicU64>,
    max_depth: u8,
    root_moves: Vec<(Move, i32)>,
    restricted: bool,
    clear_epoch: u64,
}

#[derive(Clone, Debug)]
struct ThreadVote {
    best_move: Move,
    score_cp: i32,
    completed_depth: u8,
    seldepth: u8,
    pv: Vec<Move>,
}

/// Mate-safe weighted vote across thread 0 and completed helper threads.
fn select_voted_winner<'a>(candidates: &'a [ThreadVote]) -> Option<&'a ThreadVote> {
    if candidates.is_empty() {
        return None;
    }
    if candidates.iter().any(|c| c.score_cp >= MATE_THRESHOLD) {
        candidates
            .iter()
            .filter(|c| c.score_cp >= MATE_THRESHOLD)
            .max_by_key(|c| (c.score_cp, c.completed_depth))
    } else if candidates.iter().all(|c| c.score_cp <= -MATE_THRESHOLD) {
        candidates
            .iter()
            .max_by_key(|c| (c.score_cp, c.completed_depth))
    } else {
        let non_losing: Vec<&ThreadVote> = candidates
            .iter()
            .filter(|c| c.score_cp > -MATE_THRESHOLD)
            .collect();
        let min_score = non_losing.iter().map(|c| c.score_cp).min().unwrap_or(0);
        let mut tally: Vec<(Move, i64)> = Vec::new();
        for c in &non_losing {
            let w = (c.score_cp - min_score + 10).max(1) as i64 * c.completed_depth as i64;
            if let Some(entry) = tally.iter_mut().find(|(m, _)| *m == c.best_move) {
                entry.1 += w;
            } else {
                tally.push((c.best_move, w));
            }
        }
        tally
            .iter()
            .max_by_key(|(_, w)| *w)
            .and_then(|(mv, _)| {
                non_losing
                    .iter()
                    .filter(|c| c.best_move == *mv)
                    .max_by_key(|c| c.completed_depth)
                    .copied()
            })
    }
}

/// Returns a non-empty PV starting with `best_move`, keeping only strictly legal moves
/// and terminating immediately upon checkmate or stalemate.
fn sanitize_pv(root: &Board, best_move: Move, raw_pv: &[Move]) -> Vec<Move> {
    if best_move.is_none() {
        return Vec::new();
    }
    if raw_pv.first().copied() != Some(best_move) {
        return vec![best_move];
    }
    let mut b = root.clone();
    let mut out = Vec::with_capacity(raw_pv.len());
    for &mv in raw_pv {
        if mv.is_none() {
            break;
        }
        let mut legal = MoveList::new();
        generate_legal(&mut b, &mut legal);
        if !legal.as_slice().contains(&mv) {
            break;
        }
        out.push(mv);
        b.make_move(mv);
    }
    if out.is_empty() {
        out.push(best_move);
    }
    out
}

/// Emit the selected PV and complete counters after all workers flush.
#[allow(clippy::too_many_arguments)]
fn emit_final_info<F: FnMut(SearchInfo)>(
    board: &Board,
    tt: &TranspositionTable,
    best_move: Move,
    best_score: i32,
    completed_depth: u8,
    best_seldepth: u8,
    best_pv: &mut Vec<Move>,
    total_nodes: u64,
    elapsed_ms: u64,
    nps: u64,
    backend_label: &'static str,
    on_info: &mut F,
) -> bool {
    if completed_depth == 0 || best_move.is_none() {
        return false;
    }
    *best_pv = sanitize_pv(board, best_move, best_pv);
    let sync_depth = completed_depth;
    let sync_seldepth = best_seldepth.max(sync_depth);
    on_info(SearchInfo {
        depth: sync_depth,
        seldepth: sync_seldepth,
        score_cp: best_score,
        nodes: total_nodes,
        nps,
        hashfull: tt.hashfull(),
        elapsed_ms,
        best_move,
        pv: best_pv.clone(),
        backend_label,
    });
    true
}

struct PoolState {
    generation: u64,
    active_helpers: usize,
    finished_helpers: usize,
    max_live_tid: usize,
    shutdown: bool,
    job: Option<Arc<SmpJob>>,
    results: Vec<Option<ThreadVote>>,
}

struct HelperDoneGuard {
    shared: Arc<(Mutex<PoolState>, Condvar, Condvar)>,
    tid: usize,
    my_gen: u64,
    vote: Option<ThreadVote>,
}

impl Drop for HelperDoneGuard {
    fn drop(&mut self) {
        let (lock, _, done_cv) = &*self.shared;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        if st.generation == self.my_gen && self.tid >= 1 && self.tid <= st.results.len() {
            st.results[self.tid - 1] = self.vote.take();
        }
        st.finished_helpers += 1;
        if st.finished_helpers == st.active_helpers {
            done_cv.notify_one();
        }
    }
}

struct PoolWaitGuard<'a> {
    shared: Option<Arc<(Mutex<PoolState>, Condvar, Condvar)>>,
    stop_flag: &'a AtomicBool,
    active_helpers: usize,
}

impl PoolWaitGuard<'_> {
    fn wait_and_take_results(&mut self) -> Vec<ThreadVote> {
        let mut votes = Vec::new();
        if let Some(shared) = self.shared.take() {
            self.stop_flag.store(true, Ordering::SeqCst);
            let (lock, _, done_cv) = &*shared;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            while st.finished_helpers < self.active_helpers {
                st = done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            votes.extend(st.results.iter_mut().filter_map(|r| r.take()));
            st.job = None;
            st.active_helpers = 0;
        }
        votes
    }
}

impl Drop for PoolWaitGuard<'_> {
    fn drop(&mut self) {
        let _ = self.wait_and_take_results();
    }
}

struct MainWorkerGuard<'a> {
    slot: &'a Mutex<Option<Box<Worker>>>,
    worker: Option<Box<Worker>>,
}

impl Drop for MainWorkerGuard<'_> {
    fn drop(&mut self) {
        if let Some(mut w) = self.worker.take() {
            w.session = None;
            let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(w);
        }
    }
}

struct SmpPool {
    shared: Arc<(Mutex<PoolState>, Condvar, Condvar)>,
    handles: Vec<thread::JoinHandle<()>>,
}

impl SmpPool {
    fn converged(score: i32, alpha: i32, beta: i32, aborted: bool) -> bool {
        !aborted && alpha < score && score < beta
    }

    fn new() -> Self {
        Self {
            shared: Arc::new((
                Mutex::new(PoolState {
                    generation: 0,
                    active_helpers: 0,
                    finished_helpers: 0,
                    max_live_tid: 0,
                    shutdown: false,
                    job: None,
                    results: Vec::new(),
                }),
                Condvar::new(),
                Condvar::new(),
            )),
            handles: Vec::new(),
        }
    }

    fn spawn_helper(
        shared: Arc<(Mutex<PoolState>, Condvar, Condvar)>,
        tid: usize,
        initial_gen: u64,
        clear_epoch: u64,
    ) -> std::io::Result<thread::JoinHandle<()>> {
        thread::Builder::new()
            .name(format!("rh-smp-{}", tid))
            .stack_size(4 * 1024 * 1024)
            .spawn(move || {
                let mut worker = Worker::new_unprimed(tid, clear_epoch);
                let mut my_gen = initial_gen;
                let (lock, start_cv, _) = &*shared;

                loop {
                    let job = {
                        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if st.shutdown || tid > st.max_live_tid {
                                return;
                            }
                            if st.generation != my_gen && tid <= st.active_helpers {
                                my_gen = st.generation;
                                if let Some(ref j) = st.job {
                                    break Arc::clone(j);
                                }
                            }
                            st = start_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                        }
                    };

                    let mut done_guard = HelperDoneGuard {
                        shared: Arc::clone(&shared),
                        tid,
                        my_gen,
                        vote: None,
                    };

                    if !job.hard_limit.is_stopped() {
                        worker.restricted_root = job.restricted;
                        worker.prepare_for_search(
                            &job.board,
                            Arc::clone(&job.net),
                            Arc::clone(&job.tt),
                            job.hard_limit.clone(),
                            Arc::clone(&job.global_nodes),
                            job.clear_epoch,
                        );
                        if !job.hard_limit.is_stopped() {
                            let mut helper_moves = job.root_moves.clone();
                            let mut h_best_move = Move::NONE;
                            let mut h_best_score = 0i32;
                            let mut h_completed_depth = 0u8;
                            let mut h_best_seldepth = 0u8;
                            let mut h_best_pv = Vec::new();
                            let mut d = 1 + (tid as i32 % 2);
                            while d <= job.max_depth as i32
                                && !worker.aborted
                                && !job.hard_limit.is_stopped()
                            {
                                if d >= 5
                                    && d < job.max_depth as i32
                                    && ((d + tid as i32) & 3) == 0
                                {
                                    d += 1;
                                    continue;
                                }
                                worker.seldepth = d as u8;
                                let mut aspiration_ok = true;
                                let (iter_move, iter_score) =
                                    if d >= 4 && h_best_score.abs() < MATE_THRESHOLD {
                                        let mut delta = 18 + (tid as i32 % 3) * 4;
                                        let mut alpha = (h_best_score - delta).max(-INF_SCORE);
                                        let mut beta = (h_best_score + delta).min(INF_SCORE);
                                        loop {
                                            let (m, s) = worker.search_root_depth(
                                                &mut helper_moves,
                                                d,
                                                alpha,
                                                beta,
                                                false,
                                            );
                                            aspiration_ok =
                                                Self::converged(s, alpha, beta, worker.aborted);
                                            if aspiration_ok
                                                || worker.aborted
                                                || job.hard_limit.is_stopped()
                                            {
                                                break (m, s);
                                            }
                                            if s <= alpha {
                                                beta = (alpha + beta) / 2;
                                                alpha = (s - delta).max(-INF_SCORE);
                                            } else {
                                                beta = (s + delta).min(INF_SCORE);
                                            }
                                            delta += delta / 2 + 6;
                                            if delta > 1200 {
                                                alpha = -INF_SCORE;
                                                beta = INF_SCORE;
                                            }
                                        }
                                    } else {
                                        worker.search_root_depth(
                                            &mut helper_moves,
                                            d,
                                            -INF_SCORE,
                                            INF_SCORE,
                                            false,
                                        )
                                    };
                                if aspiration_ok && !worker.aborted && !iter_move.is_none() {
                                    h_best_move = iter_move;
                                    h_best_score = iter_score;
                                    h_completed_depth = d as u8;
                                    h_best_seldepth = worker.seldepth.max(h_completed_depth);
                                    h_best_pv = worker.current_pv(
                                        &job.board,
                                        iter_move,
                                        (d as usize + 8).min(32),
                                    );
                                }
                                d += 1;
                            }
                            if h_completed_depth >= 1 && !h_best_move.is_none() {
                                done_guard.vote = Some(ThreadVote {
                                    best_move: h_best_move,
                                    score_cp: h_best_score,
                                    completed_depth: h_completed_depth,
                                    seldepth: h_best_seldepth.max(h_completed_depth),
                                    pv: h_best_pv,
                                });
                            }
                            worker.flush_nodes();
                        }
                    }

                    worker.session = None;
                    drop(job);
                    drop(done_guard);
                }
            })
    }

    fn resize(
        &mut self,
        want_helpers: usize,
        clear_epoch: u64,
    ) {
        if want_helpers > self.handles.len() {
            let initial_gen = {
                let (lock, _, _) = &*self.shared;
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                st.max_live_tid = want_helpers;
                st.generation
            };
            while self.handles.len() < want_helpers {
                let tid = self.handles.len() + 1;
                match Self::spawn_helper(
                    Arc::clone(&self.shared),
                    tid,
                    initial_gen,
                    clear_epoch,
                ) {
                    Ok(h) => self.handles.push(h),
                    Err(_) => break,
                }
            }
            if self.handles.len() < want_helpers {
                let (lock, _, _) = &*self.shared;
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                st.max_live_tid = self.handles.len();
            }
        } else if want_helpers < self.handles.len() {
            {
                let (lock, start_cv, _) = &*self.shared;
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                st.max_live_tid = want_helpers;
                start_cv.notify_all();
            }
            for h in self.handles.drain(want_helpers..) {
                let _ = h.join();
            }
        }
    }

    fn ensure_helpers(
        &mut self,
        need_helpers: usize,
        clear_epoch: u64,
    ) -> usize {
        if need_helpers > self.handles.len() {
            self.resize(need_helpers, clear_epoch);
        }
        need_helpers.min(self.handles.len())
    }

    fn dispatch(&self, active_helpers: usize, job: Arc<SmpJob>) {
        let (lock, start_cv, _) = &*self.shared;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.job = Some(job);
        st.active_helpers = active_helpers;
        st.finished_helpers = 0;
        st.results.clear();
        st.results.resize(active_helpers, None);
        st.generation = st.generation.wrapping_add(1);
        start_cv.notify_all();
    }
}

impl Drop for SmpPool {
    fn drop(&mut self) {
        {
            let (lock, start_cv, _) = &*self.shared;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            st.max_live_tid = 0;
            st.job = None;
            start_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

// Engine coordinator (Lazy SMP threads and root move ordering).

pub struct Engine {
    pub tt: Arc<TranspositionTable>,
    pub net: Arc<NnueNet>,
    #[cfg(feature = "gui")]
    // Search only reports the backend. Retaining the evaluator would pin its fallback net.
    backend_label: &'static str,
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
            tt: Arc::new(TranspositionTable::new_mb(tt_mb)),
            net,
            #[cfg(feature = "gui")]
            backend_label: "CPU SMP",
            stop_flag: Arc::new(AtomicBool::new(false)),
            lifecycle: Mutex::new(()),
            pending_ponderhit: AtomicBool::new(false),
            timeman: TimeController::default(),
            clear_epoch: AtomicU64::new(0),
            main_worker: Mutex::new(None),
            smp_pool: Mutex::new(SmpPool::new()),
        }
    }

    #[cfg(feature = "gui")]
    pub fn new(tt_mb: usize, gpu: Option<Arc<GpuEvaluator>>) -> Self {
        let mut engine = Self::with_net(tt_mb, NnueNet::embedded());
        if let Some(gpu) = gpu {
            engine.backend_label = gpu.backend_label();
        }
        engine
    }

    #[cfg(feature = "gui")]
    pub fn with_net_and_gpu(tt_mb: usize, net: Arc<NnueNet>, gpu: Arc<GpuEvaluator>) -> Self {
        let mut engine = Self::with_net(tt_mb, net);
        engine.backend_label = gpu.backend_label();
        engine
    }

    /// Pre-spawns or shrinks persistent Lazy SMP helper threads (`threads` clamped `1..=64`).
    pub fn set_threads(&self, threads: usize) {
        let _session = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        let want_helpers = threads.clamp(1, 64).saturating_sub(1);
        let epoch = self.clear_epoch.load(Ordering::Acquire);
        let mut pool = self.smp_pool.lock().unwrap_or_else(|e| e.into_inner());
        pool.resize(want_helpers, epoch);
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
        self.run_search(board, config, None, on_info)
    }

    /// The GUI owns the engine exclusively and checks cancellation after arming.
    #[cfg(feature = "gui")]
    pub(crate) fn search_with_progress_armed<F: FnMut(SearchInfo)>(
        &mut self,
        board: &Board,
        config: &SearchConfig,
        on_info: F,
    ) -> SearchResult {
        self.run_search(board, config, None, on_info)
    }

    pub(crate) fn search_uci<F: FnMut(SearchInfo)>(
        &self,
        board: &Board,
        config: &SearchConfig,
        allowed: Option<&[Move]>,
        on_info: F,
    ) -> SearchResult {
        let _session = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        self.run_search(board, config, allowed, on_info)
    }

    fn run_search<F: FnMut(SearchInfo)>(
        &self,
        board: &Board,
        config: &SearchConfig,
        allowed: Option<&[Move]>,
        mut on_info: F,
    ) -> SearchResult {
        // Advance TT generation once per root search instead of clearing.
        self.tt.next_generation();

        let start_time = Instant::now();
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
            .start_search(limits, game_ctx, Arc::clone(&self.stop_flag));
        if self.pending_ponderhit.load(Ordering::SeqCst) {
            tm.on_ponderhit();
        }
        let max_depth = tm.max_depth(config.strength);
        let hard_handle = tm.hard_handle();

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
        main_worker.restricted_root = allowed.is_some();
        main_worker.prepare_for_search(
            board,
            Arc::clone(&self.net),
            Arc::clone(&self.tt),
            hard_handle.clone(),
            Arc::clone(&global_nodes),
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
        main_worker.aborted = self.stop_flag.load(Ordering::Acquire);

        // Bypass waking helper threads on trivial, forced, depth-1, or extreme low-time searches.
        let desired_helpers = if eff_threads <= 1
            || limits.nodes.is_some_and(|n| n <= 65_536)
            || legal_list.len() <= 1
            || max_depth <= 1
            || (tm.is_timed() && !tm.is_pondering() && tm.maximum_ms() <= 20)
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
                    restricted: allowed.is_some(),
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
                    let mut delta = 14i32;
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

                        delta += delta / 2 + 6;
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

                #[cfg(feature = "gui")]
                let backend_label = self.backend_label;
                #[cfg(not(feature = "gui"))]
                let backend_label = "CPU SMP";

                best_seldepth = main_worker.seldepth.max(depth);

                on_info(SearchInfo {
                    depth,
                    seldepth: best_seldepth,
                    score_cp: best_score,
                    nodes: total_nodes,
                    nps,
                    hashfull: self.tt.hashfull(),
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

        #[cfg(feature = "gui")]
        let backend_label = self.backend_label;
        #[cfg(not(feature = "gui"))]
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_see_xray_capture_chains() {
        // 1. Winning orthogonal X-ray capture:
        // White Re2 + X-ray Re1 vs Black Re7 defended only by Kf7 -> Rxe7 wins full Rook (+500)
        let b_win = Board::from_fen("8/4rk2/8/8/8/8/4R3/4R1K1 w - - 0 1").unwrap();
        let rxe7 = Move::new(
            str_to_sq("e2").unwrap(),
            str_to_sq("e7").unwrap(),
            FLAG_CAPTURE,
        );
        assert_eq!(see(&b_win, rxe7), 500);
        assert!(see_ge(&b_win, rxe7, 500));
        assert!(!see_ge(&b_win, rxe7, 501));

        // 2. Equal orthogonal X-ray exchange:
        // White Re2 + Qe1 vs Black Re7 + Ra7 + Qe8 -> Rxe7 Rxe7 (White stops before Qxe7 Qxe7) -> SEE = 0
        let b_eq = Board::from_fen("4q2k/r3r3/8/8/8/8/4R3/4Q1K1 w - - 0 1").unwrap();
        assert_eq!(see(&b_eq, rxe7), 0);
        assert!(see_ge(&b_eq, rxe7, 0));
        assert!(!see_ge(&b_eq, rxe7, 1));

        // 3. Losing diagonal X-ray exchange:
        // White Bd4 + Rf1 vs Black Pf6 defended by Bg7 + X-ray Qh8 behind Bg7:
        // Bxf6 (+100), Bxf6 (-330, uncovers Qh8!), Rxf6 (+330), Qxf6 (-500) -> best White stops at -230
        let b_lose = Board::from_fen("k6q/6b1/5p2/8/3B4/8/8/5RK1 w - - 0 1").unwrap();
        let bxf6 = Move::new(
            str_to_sq("d4").unwrap(),
            str_to_sq("f6").unwrap(),
            FLAG_CAPTURE,
        );
        assert_eq!(see(&b_lose, bxf6), -230);
        assert!(!see_ge(&b_lose, bxf6, 0));
        assert!(see_ge(&b_lose, bxf6, -230));
        assert!(!see_ge(&b_lose, bxf6, -229));

        // 4. Without the X-ray Queen on h8, Bxf6 wins a pawn (+100)
        let b_no_xray = Board::from_fen("k7/6b1/5p2/8/3B4/8/8/5RK1 w - - 0 1").unwrap();
        assert_eq!(see(&b_no_xray, bxf6), 100);
        assert!(see_ge(&b_no_xray, bxf6, 100));
        assert!(!see_ge(&b_no_xray, bxf6, 101));
    }

    fn test_engine(tt_mb: usize) -> Engine {
        Engine::with_net(tt_mb, NnueNet::embedded())
    }

    #[test]
    fn test_search_finds_mate_in_2() {
        // Back-rank deflection Mate in 2: 1. Qd8+ Rxd8 2. Rxd8#
        let board = Board::from_fen("2r3k1/5ppp/8/8/8/8/3Q1PPP/3R2K1 w - - 0 1").unwrap();
        let engine = test_engine(16);
        let cfg = SearchConfig {
            limits: SearchLimits::fixed_depth(6),
            strength: 100,
            threads: 2,
            seed: 42,
        };
        let res = engine.search(&board, &cfg);
        assert_eq!(res.best_move.to_uci(), "d2d8");
        assert!(
            res.score_cp >= MATE_THRESHOLD,
            "Expected mate-in-2 score, got {}",
            res.score_cp
        );
    }

    #[test]
    fn test_search_finds_mate_in_3() {
        // Classic Philidor smothered Mate in 3: 1. Nh6+ Kh8 2. Qg8+ Rxg8 3. Nf7#
        let board = Board::from_fen("5rk1/5Npp/8/8/8/1Q6/6PP/7K w - - 0 1").unwrap();
        let engine = test_engine(16);
        let cfg = SearchConfig {
            limits: SearchLimits::fixed_depth(14),
            strength: 100,
            threads: 2,
            seed: 99,
        };
        let res = engine.search(&board, &cfg);
        assert_eq!(res.best_move.to_uci(), "f7h6");
        assert!(
            res.score_cp >= MATE_THRESHOLD,
            "Expected mate-in-3 score, got {}",
            res.score_cp
        );
    }

    #[test]
    fn test_stop_and_time_limit_abort_returns_legal_move() {
        // Complex tactical Kiwipete position interrupted early by external stop signal
        let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
        let mut board = Board::from_fen(fen).unwrap();
        let mut legal = MoveList::new();
        generate_legal(&mut board, &mut legal);

        let engine = Arc::new(test_engine(16));
        let eng_bg = Arc::clone(&engine);
        let b_bg = board.clone();
        let started = Arc::new(AtomicBool::new(false));
        let started_bg = Arc::clone(&started);

        let handle = thread::spawn(move || {
            let cfg = SearchConfig {
                limits: SearchLimits::infinite(),
                strength: 100,
                threads: 2,
                seed: 7,
            };
            eng_bg.search_with_progress(&b_bg, &cfg, |_| {
                started_bg.store(true, Ordering::Release);
            })
        });

        let wait_start = Instant::now();
        while !started.load(Ordering::Acquire) && wait_start.elapsed() < Duration::from_secs(5) {
            thread::sleep(Duration::from_millis(2));
        }
        assert!(started.load(Ordering::Acquire), "Background search never started");
        thread::sleep(Duration::from_millis(30));
        engine.request_stop();

        let res = handle.join().expect("search thread should not panic");
        assert!(!res.best_move.is_none(), "Aborted search returned Move::NONE");
        assert!(
            legal.as_slice().contains(&res.best_move),
            "Aborted search returned illegal move {}",
            res.best_move.to_uci()
        );

        // Also test tight fixed_time_ms(25) limit
        let timed_cfg = SearchConfig {
            limits: SearchLimits::fixed_time_ms(25),
            strength: 100,
            threads: 2,
            seed: 13,
        };
        let timed_res = engine.search(&board, &timed_cfg);
        assert!(!timed_res.best_move.is_none());
        assert!(legal.as_slice().contains(&timed_res.best_move));
    }

    #[test]
    fn test_opposite_colored_bishop_fortress_scaling() {
        // Pure OCB single-flank fortress: White light-squared Be2, Black dark-squared Be5, all pawns on kingside
        let ocb_single = Board::from_fen("8/6k1/5p2/4b1p1/6P1/5P2/4BK2/8 w - - 0 1").unwrap();
        assert_eq!(scale_endgame_fortress(&ocb_single, 300, true), 100);

        // Pure OCB two-flank position: pawns on both a-file and g-file
        let ocb_two = Board::from_fen("8/p5k1/5p2/4b1p1/6P1/P4P2/4BK2/8 w - - 0 1").unwrap();
        assert_eq!(scale_endgame_fortress(&ocb_two, 300, true), 150);

        // Same-colored bishops should NOT be scaled down
        let same_color = Board::from_fen("8/6k1/5p2/3b2p1/6P1/5P2/4BK2/8 w - - 0 1").unwrap();
        assert_eq!(scale_endgame_fortress(&same_color, 300, true), 300);
    }


    #[test]
    fn test_worker_check_stop_with_unaligned_global_nodes() {
        let board = Board::startpos();
        let net = NnueNet::embedded();
        let tt = Arc::new(TranspositionTable::new_mb(1));
        let stop = Arc::new(AtomicBool::new(false));
        let controller = TimeController::default();
        let tm = controller.start_search(
            SearchLimits::infinite(),
            GameContext::from_board(&board, 20),
            Arc::clone(&stop),
        );
        // Deliberately poison global_nodes modulo 2048 to simulate the old freeze bug.
        let global_nodes = Arc::new(AtomicU64::new(37));
        let mut worker = Worker::new_boxed(
            1,
            board,
            net,
            tt,
            tm.hard_handle(),
            Arc::clone(&global_nodes),
            PersistentHeuristics::new(),
        );
        stop.store(true, Ordering::SeqCst);

        let mut stopped = false;
        for _ in 0..=NODE_CHECK_MASK {
            if worker.check_stop() {
                stopped = true;
                break;
            }
        }
        assert!(
            stopped,
            "Helper worker failed to observe stop_flag with unaligned global_nodes"
        );
        assert_eq!(global_nodes.load(Ordering::Relaxed), 37 + NODE_CHECK_MASK + 1);
    }

    #[test]
    fn test_is_double_check() {
        // Double check: Black King e8, White Rook e1 (file check) + White Knight f6 (knight check).
        let dbl = Board::from_fen("4k3/8/5N2/8/8/8/8/4R1K1 b - - 0 1").unwrap();
        assert!(dbl.in_check(Color::Black));
        assert!(dbl.is_double_check(Color::Black));

        // Single check only (remove rook)
        let single = Board::from_fen("4k3/8/5N2/8/8/8/8/6K1 b - - 0 1").unwrap();
        assert!(single.in_check(Color::Black));
        assert!(!single.is_double_check(Color::Black));

        // Not in check
        let none = Board::startpos();
        assert!(!none.is_double_check(Color::White));
    }

    #[test]
    fn test_corrhist_cont_null_safety_and_tt_raw_eval() {
        let board = Board::startpos();
        let net = NnueNet::embedded();
        let tt = Arc::new(TranspositionTable::new_mb(1));
        let stop = Arc::new(AtomicBool::new(false));
        let controller = TimeController::default();
        let tm = controller.start_search(
            SearchLimits::infinite(),
            GameContext::from_board(&board, 20),
            Arc::clone(&stop),
        );
        let mut heur = PersistentHeuristics::new();
        // Saturate all hash tables with a huge positive correction bias.
        heur.corr.pawn.fill(16_000);
        heur.corr.non_pawn.fill(16_000);
        heur.corr.minor.fill(16_000);
        heur.corr.major.fill(16_000);
        let mut worker = Worker::new_boxed(
            0,
            board.clone(),
            net,
            Arc::clone(&tt),
            tm.hard_handle(),
            Arc::new(AtomicU64::new(0)),
            heur,
        );

        // cont_corr_index null & shallow-ply safety
        assert_eq!(worker.cont_corr_index(0), None);
        assert_eq!(worker.cont_corr_index(1), None);
        let mv1 = Move::new(str_to_sq("e2").unwrap(), str_to_sq("e4").unwrap(), FLAG_DOUBLE_PAWN);
        let mv2 = Move::new(str_to_sq("e7").unwrap(), str_to_sq("e5").unwrap(), FLAG_DOUBLE_PAWN);
        worker.stack[0].current_move = mv1;
        worker.stack[0].moved_piece = Some(Piece::new(Color::White, PieceKind::Pawn));
        worker.stack[1].current_move = mv2;
        worker.stack[1].moved_piece = Some(Piece::new(Color::Black, PieceKind::Pawn));
        assert!(worker.cont_corr_index(2).is_some());
        // Null move at ply-1
        worker.stack[1].current_move = Move::NONE;
        worker.stack[1].moved_piece = None;
        assert_eq!(worker.cont_corr_index(2), None);
        // Null move at ply-2
        worker.stack[1].current_move = mv2;
        worker.stack[1].moved_piece = Some(Piece::new(Color::Black, PieceKind::Pawn));
        worker.stack[0].current_move = Move::NONE;
        worker.stack[0].moved_piece = None;
        assert_eq!(worker.cont_corr_index(2), None);

        // Ensure raw eval (NOT corrected eval) is stored into TT by both quiescence & negamax
        let raw = worker.eval_leaf();
        let bias = worker.correct_eval(0);
        assert!(bias > 100, "expected large positive bias, got {}", bias);

        // 1. Quiescence stand-pat cutoff store
        let q_ret = worker.quiescence(-INF_SCORE, raw - 10, 0);
        assert!(q_ret >= raw + bias - 1); // corrected stand-pat used for return/cutoff
        assert_eq!(
            tt.probe(board.hash, 0).unwrap().static_eval,
            raw,
            "quiescence must store raw_stand_pat into TT"
        );

        // 2. Negamax full search store (fresh TT)
        tt.clear();
        let _ = worker.negamax::<PvNode>(2, -INF_SCORE, INF_SCORE, 0, false);
        assert_eq!(
            tt.probe(board.hash, 0).unwrap().static_eval,
            raw,
            "negamax must store raw_static_eval into TT"
        );
    }

    #[test]
    fn test_heuristics_pool_reuse_and_clear() {
        let board = Board::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        let engine = test_engine(16);
        assert_eq!(engine.smp_pool.lock().unwrap().handles.len(), 0);
        assert!(engine.main_worker.lock().unwrap().is_none());

        // Threads=4 lazily spawns 3 persistent helpers alongside persistent main_worker
        let cfg4 = SearchConfig {
            limits: SearchLimits::fixed_depth(7),
            strength: 100,
            threads: 4,
            seed: 1,
        };
        let _ = engine.search(&board, &cfg4);
        assert_eq!(engine.smp_pool.lock().unwrap().handles.len(), 3);
        assert!(
            engine
                .main_worker
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .corr
                .any_nonzero(),
            "expected main worker correction tables to learn after depth-7 Kiwipete search"
        );

        // Second Threads=4 search reuses all persistent workers (no growth, no wipe)
        let _ = engine.search(&board, &cfg4);
        assert_eq!(engine.smp_pool.lock().unwrap().handles.len(), 3);
        assert!(engine
            .main_worker
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .corr
            .any_nonzero());

        // reset_game_state bumps clear_epoch and zeroes main_worker immediately
        let prev_epoch = engine.clear_epoch.load(Ordering::Acquire);
        engine.reset_game_state();
        let new_epoch = engine.clear_epoch.load(Ordering::Acquire);
        assert!(new_epoch > prev_epoch);
        let guard = engine.main_worker.lock().unwrap();
        let mw = guard.as_ref().unwrap();
        assert!(!mw.corr.any_nonzero(), "main_worker corr not cleared");
        assert_eq!(mw.last_clear_epoch, new_epoch);
    }

    #[test]
    fn test_persistent_smp_pool_lifecycle_and_resize() {
        let board = Board::startpos();
        let engine = test_engine(16);

        let check_search = |threads: usize| {
            let cfg = SearchConfig {
                limits: SearchLimits::fixed_depth(4),
                strength: 100,
                threads,
                seed: 7,
            };
            let res = engine.search(&board, &cfg);
            let mut b = board.clone();
            let mut leg = MoveList::new();
            generate_legal(&mut b, &mut leg);
            assert!(
                leg.as_slice().contains(&res.best_move),
                "illegal best move {} at threads={}",
                res.best_move.to_uci(),
                threads
            );
        };

        engine.set_threads(4);
        assert_eq!(engine.smp_pool.lock().unwrap().handles.len(), 3);
        check_search(4);
        check_search(4);

        engine.reset_game_state();
        engine.set_threads(8);
        assert_eq!(engine.smp_pool.lock().unwrap().handles.len(), 7);
        check_search(8);

        engine.set_threads(2);
        assert_eq!(engine.smp_pool.lock().unwrap().handles.len(), 1);
        check_search(2);

        engine.set_threads(1);
        assert_eq!(engine.smp_pool.lock().unwrap().handles.len(), 0);
        check_search(1);
        drop(engine);
    }

    #[test]
    fn test_lesser_threat_order_bonus_and_rfp_threat_detection() {
        // White knight c3 attacked by Black pawn b4; White rook d1 attacked by Black bishop g4;
        // White queen a1 safe.
        let b = Board::from_fen("4k3/8/8/8/1p4b1/2N5/8/Q2RK3 w - - 0 1").unwrap();
        let enemy_threats = b.compute_threats(Color::Black);
        let c3 = str_to_sq("c3").unwrap();
        let d5 = str_to_sq("d5").unwrap();
        let d1 = str_to_sq("d1").unwrap();
        let f1 = str_to_sq("f1").unwrap();
        let e1 = str_to_sq("e1").unwrap();
        let b4 = str_to_sq("b4").unwrap();
        assert_eq!(lesser_threat_order_bonus(PieceKind::Knight, c3, d5, &enemy_threats), 1_800);
        assert_eq!(lesser_threat_order_bonus(PieceKind::Knight, d5, c3, &enemy_threats), -1_800);
        assert_eq!(lesser_threat_order_bonus(PieceKind::Rook, d1, f1, &enemy_threats), 2_800);
        assert_eq!(lesser_threat_order_bonus(PieceKind::King, e1, f1, &enemy_threats), 0);
        assert_eq!(lesser_threat_order_bonus(PieceKind::Pawn, c3, b4, &enemy_threats), 0);

        let lt = lesser_threats_bb(&b, Color::White, &enemy_threats);
        assert_eq!(lt, sq_bb(c3) | sq_bb(d1));
        assert_ne!(lt & lt.wrapping_sub(1), 0);

        let single_b = Board::from_fen("4k3/8/8/8/1p6/2N5/8/Q2RK3 w - - 0 1").unwrap();
        let st = single_b.compute_threats(Color::Black);
        let slt = lesser_threats_bb(&single_b, Color::White, &st);
        assert_eq!(slt, sq_bb(c3));
        assert_eq!(slt & slt.wrapping_sub(1), 0);
    }

    #[test]
    fn test_fractional_lmr_table_and_fixed_point_rounding() {
        let board = Board::startpos();
        let net = NnueNet::embedded();
        let tt = Arc::new(TranspositionTable::new_mb(1));
        let stop = Arc::new(AtomicBool::new(false));
        let controller = TimeController::default();
        let tm = controller.start_search(
            SearchLimits::infinite(),
            GameContext::from_board(&board, 20),
            Arc::clone(&stop),
        );
        let worker = Worker::new_boxed(
            0,
            board,
            net,
            tt,
            tm.hard_handle(),
            Arc::new(AtomicU64::new(0)),
            PersistentHeuristics::new(),
        );

        assert_eq!(LMR_SCALE, 1024);
        assert_eq!(worker.lmr_table[1][1], 768);
        assert_eq!(round_lmr(worker.lmr_table[1][1], 2), 1);
        assert!((3150..=3210).contains(&worker.lmr_table[10][10]));

        // Monotonic in both depth and move count.
        for d in 1..63 {
            for m in 1..63 {
                assert!(worker.lmr_table[d][m] >= 0);
                assert!(worker.lmr_table[d][m] <= worker.lmr_table[d + 1][m]);
                assert!(worker.lmr_table[d][m] <= worker.lmr_table[d][m + 1]);
            }
        }

        // Smooth continuous fractional history response without integer cliff truncation.
        assert_eq!(quiet_hist_lmr_delta(0), 0);
        assert_eq!(quiet_hist_lmr_delta(4096), 512);
        assert_eq!(quiet_hist_lmr_delta(2048), 256);
        assert_eq!(quiet_hist_lmr_delta(8192), 1024);
        assert_eq!(quiet_hist_lmr_delta(100_000), 2560);
        assert_eq!(quiet_hist_lmr_delta(-100_000), -2560);

        // Rounding + clamping never exceeds new_depth - 1 or drops below 0.
        let base = worker.lmr_table[10][10];
        assert_eq!(round_lmr(base - quiet_hist_lmr_delta(0), 5), 3);
        assert_eq!(round_lmr(base - quiet_hist_lmr_delta(4096), 5), 3);
        assert_eq!(round_lmr(base - quiet_hist_lmr_delta(8192), 5), 2);
        assert_eq!(round_lmr(base - 10_000, 5), 0);
        assert_eq!(round_lmr(base + 10_000, 2), 1);
        assert_eq!(round_lmr(base + 10_000, 5), 4);
    }

    #[test]
    fn test_cutoff_count_propagates_to_parent_and_resets_cleanly() {
        let board = Board::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        let net = NnueNet::embedded();
        let tt = Arc::new(TranspositionTable::new_mb(16));
        let stop = Arc::new(AtomicBool::new(false));
        let controller = TimeController::default();
        let tm = controller.start_search(
            SearchLimits::infinite(),
            GameContext::from_board(&board, 48),
            Arc::clone(&stop),
        );
        let mut worker = Worker::new_boxed(
            0,
            board,
            net,
            Arc::clone(&tt),
            tm.hard_handle(),
            Arc::new(AtomicU64::new(0)),
            PersistentHeuristics::new(),
        );

        // Entering ply=0 must reset child stack[1].cutoff_count to 0 while leaving
        // parent-owned stack[0].cutoff_count untouched.
        worker.stack[0].cutoff_count = 3;
        worker.stack[1].cutoff_count = 7;
        let _ = worker.negamax::<PvNode>(1, -INF_SCORE, INF_SCORE, 0, false);
        assert_eq!(worker.stack[0].cutoff_count, 3);
        assert_eq!(worker.stack[1].cutoff_count, 0);

        // At depth 4 on Kiwipete, beta cutoffs at ply=1 must propagate into stack[1].cutoff_count.
        tt.clear();
        worker.stack[0].cutoff_count = 0;
        worker.stack[1].cutoff_count = 0;
        let _ = worker.negamax::<PvNode>(4, -INF_SCORE, INF_SCORE, 0, false);
        assert!(
            worker.stack[1].cutoff_count > 0,
            "expected beta cutoffs at ply=1 to increment stack[1].cutoff_count"
        );
    }

    #[test]
    fn test_pv_terminates_cleanly_at_checkmate() {
        let engine = Engine::with_net(16, NnueNet::embedded());
        let cases = [
            ("7k/6pp/5Q2/8/8/8/6R1/6K1 w - - 0 1", 4),
            ("6k1/5rpp/8/8/8/8/5RR1/4R1K1 w - - 0 1", 6),
            ("7k/p5p1/6Bp/8/8/8/6R1/4R1K1 b - - 0 1", 4),
        ];
        for (fen, depth) in cases {
            engine.clear_tt();
            let board = Board::from_fen(fen).unwrap();
            let cfg = SearchConfig {
                limits: SearchLimits::fixed_depth(depth),
                strength: 100,
                threads: 1,
                seed: 1,
            };
            let res = engine.search(&board, &cfg);
            assert!(
                res.score_cp.abs() >= MATE_THRESHOLD,
                "expected mate score on {}, got {}",
                fen,
                res.score_cp
            );
            let mut b = board.clone();
            let mut mate_seen = false;
            for (idx, &mv) in res.pv.iter().enumerate() {
                assert!(
                    !mate_seen,
                    "PV continued past checkmate on {} at idx {}: {:?}",
                    fen, idx, res.pv
                );
                let mut legal = MoveList::new();
                generate_legal(&mut b, &mut legal);
                assert!(
                    legal.as_slice().contains(&mv),
                    "illegal PV move {} on {} at idx {}",
                    mv.to_uci(),
                    fen,
                    idx
                );
                b.make_move(mv);
                if b.in_check(b.side) {
                    let mut replies = MoveList::new();
                    generate_legal(&mut b, &mut replies);
                    if replies.is_empty() {
                        mate_seen = true;
                    }
                }
            }
            assert!(mate_seen, "expected mate termination in PV on {}", fen);
        }
    }

    #[test]
    fn test_move_gives_check_castle_vacated_rook() {
        let mut wk = Board::from_fen("7k/8/8/8/8/8/7p/4K2R w K - 0 1").unwrap();
        wk.set_piece(str_to_sq("h2").unwrap(), None);
        let e1g1 = Move::new(4, 6, FLAG_KING_CASTLE);
        assert!(!move_gives_check(&wk, e1g1));

        let mut wq = Board::from_fen("k7/8/8/8/8/8/p7/R3K3 w Q - 0 1").unwrap();
        wq.set_piece(str_to_sq("a2").unwrap(), None);
        let e1c1 = Move::new(4, 2, FLAG_QUEEN_CASTLE);
        assert!(!move_gives_check(&wq, e1c1));
    }

    #[test]
    fn test_halfmove_clock_99_capture_into_mate() {
        let engine = Engine::with_net(16, NnueNet::embedded());
        let board = Board::from_fen("7k/6pp/5Q2/8/8/8/6R1/6K1 w - - 99 80").unwrap();
        let cfg = SearchConfig {
            limits: SearchLimits::fixed_depth(5),
            strength: 100,
            threads: 1,
            seed: 1,
        };
        let res = engine.search(&board, &cfg);
        assert_eq!(res.best_move.to_uci(), "f6g7");
        assert!(
            res.score_cp >= MATE_THRESHOLD,
            "expected forced mate score at halfmove_clock=99, got {}",
            res.score_cp
        );
    }

    #[test]
    fn test_thread_vote_override_emits_synced_final_info_pv() {
        let tt = TranspositionTable::new_mb(1);
        let start = Board::startpos();
        let e2e4 = Move::new(
            str_to_sq("e2").unwrap(),
            str_to_sq("e4").unwrap(),
            FLAG_DOUBLE_PAWN,
        );
        let d2d4 = Move::new(
            str_to_sq("d2").unwrap(),
            str_to_sq("d4").unwrap(),
            FLAG_DOUBLE_PAWN,
        );
        let d7d5 = Move::new(
            str_to_sq("d7").unwrap(),
            str_to_sq("d5").unwrap(),
            FLAG_DOUBLE_PAWN,
        );
        let g1f3 = Move::new(str_to_sq("g1").unwrap(), str_to_sq("f3").unwrap(), 0);

        let candidates = vec![
            ThreadVote {
                best_move: e2e4,
                score_cp: 25,
                completed_depth: 8,
                seldepth: 11,
                pv: vec![e2e4],
            },
            ThreadVote {
                best_move: d2d4,
                score_cp: 40,
                completed_depth: 9,
                seldepth: 14,
                pv: vec![d2d4, d7d5, g1f3],
            },
        ];
        let winner = select_voted_winner(&candidates).expect("winner expected");
        assert_eq!(winner.best_move, d2d4);

        let mut emitted = Vec::new();
        let mut best_pv = winner.pv.clone();
        let synced = emit_final_info(
            &start,
            &tt,
            winner.best_move,
            winner.score_cp,
            winner.completed_depth,
            winner.seldepth,
            &mut best_pv,
            123_456,
            50,
            2_469_120,
            "CPU SMP",
            &mut |info| emitted.push(info),
        );
        assert!(synced);
        assert_eq!(emitted.len(), 1);
        let info = &emitted[0];
        assert_eq!(info.best_move, d2d4);
        assert_eq!(info.pv.first().copied(), Some(d2d4));
        assert_eq!(info.pv, vec![d2d4, d7d5, g1f3]);
        assert_eq!(info.depth, 9);
        assert_eq!(info.seldepth, 14);
        assert_eq!(info.score_cp, 40);
        assert_eq!(info.nodes, 123_456);
        assert_eq!(info.elapsed_ms, 50);
        assert_eq!(info.nps, 2_469_120);

        // The same head can have a new score, PV, depth or final counters.
        let mut same_pv = vec![d2d4, d7d5];
        let synced_again = emit_final_info(
            &start,
            &tt,
            d2d4,
            40,
            9,
            14,
            &mut same_pv,
            123_456,
            50,
            2_469_120,
            "CPU SMP",
            &mut |info| emitted.push(info),
        );
        assert!(synced_again);
        assert_eq!(emitted.len(), 2);

        // Mate-in-1 PV sanitization strips trailing post-mate move and clamps seldepth >= depth.
        let mate_board = Board::from_fen("7k/6pp/5Q2/8/8/8/6R1/6K1 w - - 0 1").unwrap();
        let qxg7 = Move::new(
            str_to_sq("f6").unwrap(),
            str_to_sq("g7").unwrap(),
            FLAG_CAPTURE,
        );
        let bogus_trailing = Move::new(str_to_sq("h8").unwrap(), str_to_sq("g8").unwrap(), 0);
        let mut mate_pv = vec![qxg7, bogus_trailing];
        let mut mate_emitted = Vec::new();
        let mate_synced = emit_final_info(
            &mate_board,
            &tt,
            qxg7,
            MATE_SCORE - 1,
            6,
            3,
            &mut mate_pv,
            500,
            10,
            50_000,
            "CPU SMP",
            &mut |info| mate_emitted.push(info),
        );
        assert!(mate_synced);
        assert_eq!(mate_emitted[0].pv, vec![qxg7]);
        assert_eq!(mate_emitted[0].seldepth, 6);
    }

    fn probe_worker(fen: &str, tt: Arc<TranspositionTable>) -> Box<Worker> {
        let board = Board::from_fen(fen).unwrap();
        let tm = TimeController::default().start_search(
            SearchLimits::infinite(),
            GameContext::from_board(&board, 1),
            Arc::new(AtomicBool::new(false)),
        );
        Worker::new_boxed(
            0,
            board,
            NnueNet::embedded(),
            tt,
            tm.hard_handle(),
            Arc::new(AtomicU64::new(0)),
            PersistentHeuristics::new(),
        )
    }

    #[test]
    fn horizon_stalemate_before_stand_pat() {
        for fen in [
            "7k/5K2/6Q1/8/8/8/P7/8 b - - 0 1",
            "7k/5K2/6Q1/8/8/8/8/R7 b - - 0 1",
            "k7/8/1QK5/8/8/8/8/8 b - - 0 1",
        ] {
            let mut w = probe_worker(fen, Arc::new(TranspositionTable::new_mb(1)));
            assert_eq!(w.quiescence(-2001, -2000, 1), 0);
            assert_eq!(w.negamax::<PvNode>(0, -INF_SCORE, INF_SCORE, 1, false), 0);
            assert_eq!(w.local_nodes, 2);
        }
        let mut b = Board::from_fen("7k/8/8/8/8/8/8/KQ6 b - - 0 1").unwrap();
        let fen = b.to_fen();
        assert!(has_legal_move(&mut b));
        assert_eq!(b.to_fen(), fen);
    }

    #[test]
    fn rule50_tt_boundary_both_directions() {
        for clock in [89, 90, 98, 99] {
            let fen = format!("7k/8/8/8/8/8/8/KQ6 w - - {clock} 1");
            let tt = Arc::new(TranspositionTable::new_mb(1));
            let mut w = probe_worker(&fen, tt.clone());
            let score = w.negamax::<PvNode>(3, -INF_SCORE, INF_SCORE, 1, false);
            if clock == 99 {
                assert!(score.abs() <= 1);
            }
            assert!(tt.probe(w.board.hash, 1).is_none());
            w.board.halfmove_clock = 0;
            assert!(w.negamax::<NonPvNode>(3, 99, 100, 1, false) >= 100);
            tt.store(
                w.board.hash,
                Move::NONE,
                7777,
                EVAL_NONE,
                30,
                TT_FLAG_EXACT,
                false,
                1,
            );
            w.board.halfmove_clock = clock;
            assert_ne!(w.negamax::<NonPvNode>(3, 99, 100, 1, false), 7777);
            assert_ne!(w.quiescence(99, 100, 1), 7777);
        }
    }

    #[test]
    fn parked_workers_release_resources() {
        let mut e = Engine::with_net(4, Arc::new(NnueNet::default_calibrated()));
        e.set_threads(4);
        let old = Arc::downgrade(&e.tt);
        e.resize_tt(2);
        assert!(old.upgrade().is_none());
        let cfg = SearchConfig {
            limits: SearchLimits::fixed_depth(4),
            threads: 4,
            strength: 100,
            seed: 0,
        };
        e.search(&Board::startpos(), &cfg);
        let old = Arc::downgrade(&e.tt);
        let net = Arc::downgrade(&e.net);
        e.resize_tt(1);
        e.set_nnue_net(NnueNet::embedded());
        assert!(old.upgrade().is_none() && net.upgrade().is_none());
        assert_eq!(e.smp_pool.lock().unwrap().handles.len(), 3);
    }

    #[test]
    fn helper_vote_requires_convergence() {
        assert!(!SmpPool::converged(20, -20, 20, false));
        assert!(!SmpPool::converged(-20, -20, 20, false));
        assert!(!SmpPool::converged(10, -20, 20, true));
        assert!(SmpPool::converged(10, -20, 20, false));
    }

    #[test]
    fn small_budget_and_pre_cancel() {
        let mut e = test_engine(1);
        let b = Board::startpos();
        let mut cfg = SearchConfig {
            limits: SearchLimits::fixed_nodes(1),
            threads: 4,
            strength: 0,
            seed: 1,
        };
        let r = e.search_with_progress(&b, &cfg, |_| panic!("unfinished depth"));
        assert_eq!((r.nodes, r.depth, r.score_cp), (1, 0, 0));
        assert!(!r.best_move.is_none());
        cfg.limits = SearchLimits::fixed_nodes(100);
        assert_eq!(e.search(&b, &cfg).nodes, 100);
        assert!(e.smp_pool.lock().unwrap().handles.is_empty());
        e.arm_search();
        e.request_stop();
        let r = e.search_uci(&b, &cfg, None, |_| panic!("unfinished depth"));
        assert_eq!((r.depth, r.nodes), (0, 0));
        assert!(!r.best_move.is_none());
    }

    #[test]
    fn exclusive_session_and_stop() {
        use std::sync::mpsc::channel;
        let e = Arc::new(test_engine(1));
        let (ready, started) = channel();
        let (release, wait) = channel();
        let first = e.clone();
        let cfg = SearchConfig {
            limits: SearchLimits::fixed_depth(4),
            threads: 1,
            strength: 100,
            seed: 0,
        };
        let c = cfg.clone();
        let a = thread::spawn(move || {
            let mut once = true;
            first.search_with_progress(&Board::startpos(), &c, |_| {
                if once {
                    once = false;
                    ready.send(()).unwrap();
                    wait.recv_timeout(Duration::from_secs(5)).unwrap();
                }
            })
        });
        started.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(e.lifecycle.try_lock().is_err());
        let second = e.clone();
        let b = thread::spawn(move || second.search(&Board::startpos(), &cfg));
        e.request_stop();
        e.on_ponderhit();
        release.send(()).unwrap();
        assert_eq!(a.join().unwrap().depth, 1);
        assert_eq!(b.join().unwrap().depth, 4);
    }

    #[test]
    fn restricted_root_isolation_and_final_stats() {
        let mut e = test_engine(1);
        let mut b = Board::startpos();
        let m = crate::chess::movegen::find_legal_move_uci(&mut b, "a2a3").unwrap();
        let mut cfg = SearchConfig {
            limits: SearchLimits::fixed_depth(3),
            threads: 4,
            strength: 100,
            seed: 0,
        };
        e.arm_search();
        let r = e.search_uci(&b, &cfg, Some(&[m]), |_| {});
        assert_eq!(r.best_move, m);
        assert!(e.tt.probe(b.hash, 0).is_none());
        cfg.limits = SearchLimits::fixed_nodes(100_000);
        let mut last = None;
        let r = e.search_with_progress(&b, &cfg, |info| last = Some(info));
        let info = last.unwrap();
        assert_eq!(
            (info.nodes, info.depth, info.score_cp),
            (r.nodes, r.depth, r.score_cp)
        );
        assert_eq!(info.pv, r.pv);
        assert_eq!(info.pv.first(), Some(&r.best_move));
    }

    #[test]
    fn second_historical_occurrence_is_not_a_search_draw() {
        let mut w = probe_worker(
            "7k/8/8/8/8/8/8/KQ6 w - - 0 1",
            Arc::new(TranspositionTable::new_mb(1)),
        );
        for m in ["a1a2", "h8g8", "a2a1", "g8h8"] {
            let mv = crate::chess::movegen::find_legal_move_uci(&mut w.board, m).unwrap();
            w.board.make_move(mv);
        }
        assert!(w.board.is_repetition(2));
        assert!(w.negamax::<PvNode>(3, -INF_SCORE, INF_SCORE, 1, false) > 1);
        assert!(w.quiescence(-INF_SCORE, INF_SCORE, 5).abs() <= 1);
    }
}
