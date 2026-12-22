//! Pin-aware Static Exchange Evaluation (`see_ge` and exact `see`) reusing precomputed
//! magic bitboards and ray tables with en passant, promotion, and X-ray discovery support.

use crate::chess::bitboard::{
    attacks, pop_lsb, sq_bb, AttackTables, Color, Move, PieceKind, RANK_1, RANK_8,
};
use crate::chess::board::Board;

// SEE material values indexed by `PieceKind::index()` (P, N, B, R, Q, K).

pub const SEE_PAWN: i32 = 100;
pub const SEE_KNIGHT: i32 = 320;
pub const SEE_BISHOP: i32 = 330;
pub const SEE_ROOK: i32 = 500;
pub const SEE_QUEEN: i32 = 950;
pub const SEE_KING: i32 = 20_000;
pub const SEE_NONE: i32 = 0;

/// Centipawn material values indexed by `PieceKind::index()`.
pub const SEE_PIECE_VALUES: [i32; 6] = [
    SEE_PAWN,
    SEE_KNIGHT,
    SEE_BISHOP,
    SEE_ROOK,
    SEE_QUEEN,
    SEE_KING,
];

/// Returns the tuned SEE value for an optional `PieceKind`.
#[inline(always)]
pub const fn piece_value(kind: Option<PieceKind>) -> i32 {
    match kind {
        Some(k) => SEE_PIECE_VALUES[k.index()],
        None => SEE_NONE,
    }
}

/// Returns the captured `PieceKind` of `mv`, accounting for en passant where
/// the destination square is empty.
#[inline(always)]
pub fn captured_piece_kind(board: &Board, mv: Move) -> Option<PieceKind> {
    if mv.is_ep() {
        Some(PieceKind::Pawn)
    } else {
        board.mailbox[mv.to_sq() as usize].map(|p| p.kind)
    }
}

/// Returns the SEE value of the piece captured by `mv` (including en passant).
#[inline(always)]
pub fn captured_value(board: &Board, mv: Move) -> i32 {
    piece_value(captured_piece_kind(board, mv))
}

// Pin and move-setup helpers (computed lazily after early exits).

#[derive(Copy, Clone)]
struct SidePins {
    /// Own pieces pinned along a ray that does NOT contain `to` (cannot capture on `to`
    /// while their pinner remains in `occ`).
    pinned: u64,
    /// Enemy sliders responsible for the pins in `pinned`.
    pinners: u64,
    /// Own king square (`0..63`, valid when `pinners != 0`).
    king_sq: u8,
}

impl SidePins {
    const EMPTY: Self = Self {
        pinned: 0,
        pinners: 0,
        king_sq: 0,
    };
}

/// Computes absolute pin masks for side `color` on the post-move occupancy `occ`
/// targeting `to`. Excludes pieces pinned *along* the `king_sq <-> to` line because
/// they can legally move along their pin ray onto `to`. Safe on kingless positions.
#[inline]
fn compute_side_pins(
    board: &Board,
    atk: &AttackTables,
    color: Color,
    king_sq_override: Option<u8>,
    to: u8,
    occ: u64,
) -> SidePins {
    let ks = match king_sq_override {
        Some(sq) => sq,
        None => {
            let kbb = board.piece_bb(color, PieceKind::King);
            if kbb == 0 {
                return SidePins::EMPTY;
            }
            kbb.trailing_zeros() as u8
        }
    };

    let enemy = color.flip();
    let e_base = enemy.index() * 6;
    // Exclude `to`: any captured enemy piece on `to` is gone, and our own piece on `to`
    // could only pin an opponent piece along the ray containing `to` (which is legal to capture).
    let enemy_mask = occ & !sq_bb(to);

    let enemy_ortho = (board.pieces[e_base + 3] | board.pieces[e_base + 4]) & enemy_mask;
    let enemy_diag = (board.pieces[e_base + 2] | board.pieces[e_base + 4]) & enemy_mask;

    let mut snipers =
        (atk.rook_attacks(ks, 0) & enemy_ortho) | (atk.bishop_attacks(ks, 0) & enemy_diag);
    if snipers == 0 {
        return SidePins::EMPTY;
    }

    let own_pieces = board.occ_color[color.index()] & occ & !sq_bb(to);
    let to_bb = sq_bb(to);
    let mut pinned = 0u64;
    let mut pinners = 0u64;

    while snipers != 0 {
        let s_sq = pop_lsb(&mut snipers);
        // Pieces pinned along the ray passing through `to` remain legal capturers on `to`.
        if (atk.line[ks as usize][s_sq as usize] & to_bb) != 0 {
            continue;
        }
        let between = atk.between[ks as usize][s_sq as usize] & occ;
        if between != 0 && (between & (between - 1)) == 0 && (between & own_pieces) != 0 {
            pinned |= between;
            pinners |= sq_bb(s_sq);
        }
    }

    SidePins {
        pinned,
        pinners,
        king_sq: ks,
    }
}

/// Returns the subset of `pins.pinned` that is still actively pinned given current `occ`.
/// Fast-paths the 0-pinner, all-pinners-present, and all-pinners-removed cases in O(1),
/// and falls back to exact per-pinner recomputation in the rare multi-pinner partial case.
#[inline(always)]
fn active_pinned_mask(pins: &SidePins, occ: u64, atk: &AttackTables) -> u64 {
    if pins.pinners == 0 {
        return 0;
    }
    let remaining = pins.pinners & occ;
    if remaining == pins.pinners {
        return pins.pinned;
    }
    if remaining == 0 {
        return 0;
    }

    let mut active = 0u64;
    let mut rem = remaining;
    let ks = pins.king_sq as usize;
    while rem != 0 {
        let s_sq = pop_lsb(&mut rem) as usize;
        active |= atk.between[ks][s_sq] & pins.pinned;
    }
    active
}

/// Returns `true` if `mv` is a two-rank pawn advance (`FLAG_DOUBLE_PAWN` or any
/// non-capture pawn move travelling exactly 16 squares).
#[inline(always)]
fn is_double_pawn_advance(mv: Move, moved_kind: PieceKind) -> bool {
    mv.is_double_pawn()
        || (moved_kind == PieceKind::Pawn
            && !mv.is_capture()
            && !mv.is_promotion()
            && mv.from_sq().abs_diff(mv.to_sq()) == 16)
}

/// Returns the skipped en passant square for a double pawn advance, safely checked.
#[inline(always)]
fn double_push_ep_sq(us: Color, from: u8) -> Option<u8> {
    match us {
        Color::White => (from < 56).then_some(from + 8),
        Color::Black => from.checked_sub(8),
    }
}

/// Returns the captured enemy pawn's square for an en passant capture, safely checked.
#[inline(always)]
fn ep_captured_sq(us: Color, to: u8) -> Option<u8> {
    match us {
        Color::White => to.checked_sub(8),
        Color::Black => (to < 56).then_some(to + 8),
    }
}

/// Checks whether an enemy en passant counter-capture (`ep_pawn -> ep_sq`, removing
/// our pawn from `to`) leaves `them`'s king exposed to a slider check on `occ_after_ep`.
/// Handles diagonal, vertical, and horizontal (rank 4/5) en passant pins.
#[inline]
fn is_ep_refutation_legal(
    board: &Board,
    atk: &AttackTables,
    us: Color,
    them: Color,
    occ_after_ep: u64,
) -> bool {
    let tk_bb = board.piece_bb(them, PieceKind::King);
    if tk_bb == 0 {
        return true;
    }
    let tk_sq = tk_bb.trailing_zeros() as u8;
    let us_base = us.index() * 6;

    // `occ_after_ep` already has `from`, `to`, and `ep_pawn` cleared and `ep_sq` set.
    let us_ortho = (board.pieces[us_base + 3] | board.pieces[us_base + 4]) & occ_after_ep;
    if us_ortho != 0 && (atk.rook_attacks(tk_sq, occ_after_ep) & us_ortho) != 0 {
        return false;
    }
    let us_diag = (board.pieces[us_base + 2] | board.pieces[us_base + 4]) & occ_after_ep;
    if us_diag != 0 && (atk.bishop_attacks(tk_sq, occ_after_ep) & us_diag) != 0 {
        return false;
    }
    true
}

#[inline(always)]
fn promotion_can_flip(board: &Board, to: u8, side: Color, occ: u64, margin: i32) -> bool {
    let is_promo_sq = (sq_bb(to) & (RANK_1 | RANK_8)) != 0;
    is_promo_sq
        && margin < SEE_QUEEN - SEE_PAWN
        && (attacks().pawn_attacks(side.flip(), to) & board.piece_bb(side, PieceKind::Pawn) & occ)
            != 0
}

/// Core pin-aware thresholded swap loop on target square `to`.
///
/// Preconditions:
/// - `occ` reflects the board state immediately after the triggering move(s).
/// - `stm` is the side about to recapture on `to`.
/// - `balance` is already adjusted by `-threshold - val(next_victim)` from `stm.flip()`'s
///   perspective (with `res == 1` if `stm.flip() == us`, `0` if `stm.flip() == them`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn swap_ge_loop(
    board: &Board,
    atk: &AttackTables,
    to: u8,
    init_occ: u64,
    mut occ: u64,
    mut stm: Color,
    mut balance: i32,
    mut res: u8,
    init_mover: Color,
    king_override: Option<u8>,
    mut attackers: u64,
    pins: &mut [Option<SidePins>; 2],
) -> bool {
    let diag_sliders = board.pieces[2] | board.pieces[4] | board.pieces[8] | board.pieces[10];
    let ortho_sliders = board.pieces[3] | board.pieces[4] | board.pieces[9] | board.pieces[10];

    loop {
        attackers &= occ;
        let stm_idx = stm.index();
        let side_pins = match pins[stm_idx] {
            Some(p) => p,
            None => {
                let k_override = if stm == init_mover {
                    king_override
                } else {
                    None
                };
                let p = compute_side_pins(board, atk, stm, k_override, to, init_occ);
                pins[stm_idx] = Some(p);
                p
            }
        };
        let blocked = active_pinned_mask(&side_pins, occ, atk);
        let my_attackers = attackers & board.occ_color[stm_idx] & !blocked;
        if my_attackers == 0 {
            break;
        }

        // Select least valuable attacker for `stm`.
        let base = stm_idx * 6;
        let mut pt = 0usize;
        let mut lsb = 0u64;
        while pt < 6 {
            let subset = my_attackers & board.pieces[base + pt];
            if subset != 0 {
                lsb = subset & subset.wrapping_neg();
                break;
            }
            pt += 1;
        }

        // Remove attacker from occupancy and reveal hidden X-ray sliders behind it.
        // A nonnegative margin reaches this loop only for a potential promotion.
        // After pin filtering an ordinary recapture cannot reverse that bound.
        if balance >= 0 && pt != 0 {
            break;
        }

        occ ^= lsb;
        if pt == 0 || pt == 2 || pt == 4 || pt == 5 {
            attackers |= atk.bishop_attacks(to, occ) & diag_sliders;
        }
        if pt == 3 || pt == 4 || pt == 5 {
            attackers |= atk.rook_attacks(to, occ) & ortho_sliders;
        }

        // King capture legality: King cannot capture if opponent has ANY attacker on `to`
        // (even a pinned opponent piece still delivers check to the capturing King).
        if pt == 5 {
            let opp_attackers = attackers & occ & board.occ_color[stm.flip().index()];
            if opp_attackers != 0 {
                break;
            }
        }

        res ^= 1;
        // On promotion the gain and the extra value of the new victim cancel.
        // The next side can still gain a promotion even after a nominal break-even.
        balance = -balance - 1 - SEE_PIECE_VALUES[pt];
        if balance >= 0 && !promotion_can_flip(board, to, stm.flip(), occ, balance) {
            break;
        }

        stm = stm.flip();
    }

    res != 0
}

/// Core pin-aware exact swap loop returning the exchange value from `initial_mover`'s
/// perspective, given `initial_gain` and `initial_victim_val` sitting on `to`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn swap_exact_loop(
    board: &Board,
    atk: &AttackTables,
    to: u8,
    mut occ: u64,
    mut stm: Color,
    initial_gain: i32,
    mut current_on_target: i32,
    pins: [SidePins; 2],
) -> i32 {
    let diag_sliders = board.pieces[2] | board.pieces[4] | board.pieces[8] | board.pieces[10];
    let ortho_sliders = board.pieces[3] | board.pieces[4] | board.pieces[9] | board.pieces[10];

    let mut gain = [0i32; 32];
    let is_promo_sq = (sq_bb(to) & (RANK_1 | RANK_8)) != 0;
    let mut d = 0usize;
    gain[0] = initial_gain;

    let mut attackers = board.attackers_to(to, occ);

    while d + 1 < 32 {
        attackers &= occ;
        let stm_idx = stm.index();
        let blocked = active_pinned_mask(&pins[stm_idx], occ, atk);
        let my_attackers = attackers & board.occ_color[stm_idx] & !blocked;
        if my_attackers == 0 {
            break;
        }

        let base = stm_idx * 6;
        let mut pt = 0usize;
        let mut lsb = 0u64;
        while pt < 6 {
            let subset = my_attackers & board.pieces[base + pt];
            if subset != 0 {
                lsb = subset & subset.wrapping_neg();
                break;
            }
            pt += 1;
        }

        occ ^= lsb;
        if pt == 0 || pt == 2 || pt == 4 || pt == 5 {
            attackers |= atk.bishop_attacks(to, occ) & diag_sliders;
        }
        if pt == 3 || pt == 4 || pt == 5 {
            attackers |= atk.rook_attacks(to, occ) & ortho_sliders;
        }

        // King cannot legally capture into any opponent attack (including pinned defenders).
        if pt == 5 {
            let opp_attackers = attackers & occ & board.occ_color[stm.flip().index()];
            if opp_attackers != 0 {
                break;
            }
        }

        d += 1;
        let promotion = if is_promo_sq && pt == 0 {
            SEE_QUEEN - SEE_PAWN
        } else {
            0
        };
        gain[d] = current_on_target + promotion - gain[d - 1];
        current_on_target = SEE_PIECE_VALUES[pt] + promotion;
        stm = stm.flip();
    }

    while d > 0 {
        gain[d - 1] = -((-gain[d - 1]).max(gain[d]));
        d -= 1;
    }

    gain[0]
}

// Public API.

/// Fast thresholded Static Exchange Evaluation (`SEE(board, mv) >= threshold`).
///
/// Uses early-exit material bounds before computing attackers or pins, handles en passant captures, double-pawn-push en passant refutations, promotions
/// and underpromotions, full X-ray slider discovery, King legality, and absolute pins.
#[inline]
pub fn see_ge(board: &Board, mv: Move, threshold: i32) -> bool {
    if mv.is_castle() {
        return 0 >= threshold;
    }

    let from = mv.from_sq();
    let to = mv.to_sq();
    let moved = match board.mailbox[from as usize] {
        Some(p) => p,
        None => return 0 >= threshold,
    };

    let us = board.side;
    let them = us.flip();

    let next_victim = mv.promotion_piece().unwrap_or(moved.kind);
    let cap_val = captured_value(board, mv);
    let promo_delta = match mv.promotion_piece() {
        Some(pk) => SEE_PIECE_VALUES[pk.index()] - SEE_PAWN,
        None => 0,
    };

    // Fast Exit 1: even if opponent never recaptures, we fail to reach `threshold`.
    let mut balance = cap_val + promo_delta - threshold;
    if balance < 0 {
        return false;
    }

    // Fast Exit 2: even if opponent captures our piece for free, we still beat `threshold`.
    balance -= SEE_PIECE_VALUES[next_victim.index()];
    if balance >= 0 && !promotion_can_flip(board, to, them, board.occ_all, balance) {
        return true;
    }

    let atk = attacks();

    // Update occupancy for initial move (clearing both `from` and `cap_sq` for en passant).
    let mut occ = (board.occ_all ^ sq_bb(from)) | sq_bb(to);
    if mv.is_ep() {
        if let Some(cap_sq) = ep_captured_sq(us, to) {
            occ ^= sq_bb(cap_sq);
        }
    }

    // Compute attackers first and defer Stockfish-style pin masks until a side actually captures.
    let attackers = board.attackers_to(to, occ);
    let us_king_override = (moved.kind == PieceKind::King).then_some(to);

    if (attackers & board.occ_color[them.index()]) != 0 {
        let mut pins: [Option<SidePins>; 2] = [None, None];
        // Evaluate standard recapture sequence on `to`.
        if !swap_ge_loop(
            board,
            atk,
            to,
            occ,
            occ,
            them,
            balance,
            1,
            us,
            us_king_override,
            attackers,
            &mut pins,
        ) {
            return false;
        }
    }

    // Double pawn push refuted by enemy en passant on `ep_sq`.
    // Because Fast Exits 1 & 2 already passed for a quiet pawn move, we know
    // `-SEE_PAWN < threshold <= 0` here, so an undefended EP refutation loses to `threshold`.
    if is_double_pawn_advance(mv, moved.kind) {
        if let Some(ep_sq) = double_push_ep_sq(us, from) {
            // Enemy pawns adjacent to `to` are exactly `pawn_attacks(us, ep_sq)`.
            let mut ep_capturers =
                atk.pawn_attacks(us, ep_sq) & board.piece_bb(them, PieceKind::Pawn);
            while ep_capturers != 0 {
                let ep_pawn_sq = pop_lsb(&mut ep_capturers);
                // After `from -> to` and `ep_pawn_sq -> ep_sq` (removing `to`),
                // `from`, `to`, and `ep_pawn_sq` are all empty while `ep_sq` is occupied.
                let occ_after_ep =
                    (board.occ_all ^ sq_bb(from) ^ sq_bb(ep_pawn_sq)) | sq_bb(ep_sq);
                if !is_ep_refutation_legal(board, atk, us, them, occ_after_ep) {
                    continue;
                }

                // After `them` captures our pawn en passant on `ep_sq`, our balance is
                // `-SEE_PAWN`. From `them`'s perspective relative to `threshold`:
                // `us` fails iff `us` cannot win back enough on `ep_sq` to reach `threshold`.
                // `them`'s pawn sitting on `ep_sq` is worth `SEE_PAWN`.
                let ep_balance = -balance - 1 - SEE_PAWN;
                if ep_balance >= 0 {
                    // Even if `us` immediately captures `them`'s pawn on `ep_sq` for free,
                    // `us` still cannot reach `threshold` (impossible when threshold <= 0,
                    // kept for complete algebraic symmetry).
                    return false;
                }

                let ep_attackers = board.attackers_to(ep_sq, occ_after_ep);
                if (ep_attackers & board.occ_color[us.index()]) == 0 {
                    return false;
                }
                let mut ep_pins: [Option<SidePins>; 2] = [None, None];

                // Now it is `us`'s turn to recapture on `ep_sq`; if `us` has no recapture,
                // `res == 0` -> `false` (`-SEE_PAWN < threshold`).
                if !swap_ge_loop(
                    board,
                    atk,
                    ep_sq,
                    occ_after_ep,
                    occ_after_ep,
                    us,
                    ep_balance,
                    0,
                    us,
                    None,
                    ep_attackers,
                    &mut ep_pins,
                ) {
                    return false;
                }
            }
        }
    }

    true
}

/// Exact Static Exchange Evaluation returning the net centipawn material outcome of `mv`.
///
/// Zero-allocation fixed stack array (`[i32; 32]`) negamax pass guaranteed to satisfy
/// `see_ge(board, mv, t) == (see(board, mv) >= t)` across all thresholds `t`.
pub fn see(board: &Board, mv: Move) -> i32 {
    if mv.is_castle() {
        return 0;
    }

    let from = mv.from_sq();
    let to = mv.to_sq();
    let moved = match board.mailbox[from as usize] {
        Some(p) => p,
        None => return 0,
    };

    let us = board.side;
    let them = us.flip();

    let next_victim = mv.promotion_piece().unwrap_or(moved.kind);
    let cap_val = captured_value(board, mv);
    let promo_delta = match mv.promotion_piece() {
        Some(pk) => SEE_PIECE_VALUES[pk.index()] - SEE_PAWN,
        None => 0,
    };
    let initial_gain = cap_val + promo_delta;

    let atk = attacks();

    let mut occ = (board.occ_all ^ sq_bb(from)) | sq_bb(to);
    if mv.is_ep() {
        if let Some(cap_sq) = ep_captured_sq(us, to) {
            occ ^= sq_bb(cap_sq);
        }
    }

    let us_king_override = (moved.kind == PieceKind::King).then_some(to);
    let pins = [
        compute_side_pins(
            board,
            atk,
            Color::White,
            if us == Color::White { us_king_override } else { None },
            to,
            occ,
        ),
        compute_side_pins(
            board,
            atk,
            Color::Black,
            if us == Color::Black { us_king_override } else { None },
            to,
            occ,
        ),
    ];

    let mut best_for_us = swap_exact_loop(
        board,
        atk,
        to,
        occ,
        them,
        initial_gain,
        SEE_PIECE_VALUES[next_victim.index()],
        pins,
    );

    // Double pawn push refuted by enemy en passant counter-capture on `ep_sq`.
    if is_double_pawn_advance(mv, moved.kind) {
        if let Some(ep_sq) = double_push_ep_sq(us, from) {
            let mut ep_capturers =
                atk.pawn_attacks(us, ep_sq) & board.piece_bb(them, PieceKind::Pawn);
            while ep_capturers != 0 {
                let ep_pawn_sq = pop_lsb(&mut ep_capturers);
                let occ_after_ep =
                    (board.occ_all ^ sq_bb(from) ^ sq_bb(ep_pawn_sq)) | sq_bb(ep_sq);
                if !is_ep_refutation_legal(board, atk, us, them, occ_after_ep) {
                    continue;
                }

                let ep_pins = [
                    compute_side_pins(board, atk, Color::White, None, ep_sq, occ_after_ep),
                    compute_side_pins(board, atk, Color::Black, None, ep_sq, occ_after_ep),
                ];

                // From `them`'s perspective, `them` just gained `SEE_PAWN` and sits a Pawn
                // on `ep_sq`; negate `them`'s optimal outcome to get `us`'s score.
                let them_outcome = swap_exact_loop(
                    board,
                    atk,
                    ep_sq,
                    occ_after_ep,
                    us,
                    SEE_PAWN,
                    SEE_PAWN,
                    ep_pins,
                );
                let us_outcome = -them_outcome;
                if us_outcome < best_for_us {
                    best_for_us = us_outcome;
                }
            }
        }
    }

    best_for_us
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chess::bitboard::{
        str_to_sq, Piece, FLAG_CAPTURE, FLAG_DOUBLE_PAWN, FLAG_EP_CAPTURE, FLAG_KING_CASTLE,
        FLAG_PROMO_CAP_Q, FLAG_PROMO_N, FLAG_PROMO_Q, FLAG_QUEEN_CASTLE,
    };

    fn mv(from: &str, to: &str, flags: u8) -> Move {
        Move::new(str_to_sq(from).unwrap(), str_to_sq(to).unwrap(), flags)
    }

    fn assert_see_consistent(board: &Board, m: Move, expected: i32, label: &str) {
        let exact = see(board, m);
        assert_eq!(exact, expected, "{}: exact see() mismatch", label);

        let thresholds = [
            -1000,
            -500,
            -100,
            -1,
            0,
            1,
            100,
            500,
            expected - 1,
            expected,
            expected + 1,
        ];
        for t in thresholds {
            assert_eq!(
                see_ge(board, m, t),
                exact >= t,
                "{}: see_ge(t={}) disagreed with see()={}",
                label,
                t,
                exact
            );
        }
    }

    // Basic exchanges.
    #[test]
    fn test_basic_exchanges() {
        // Undefended Queen capture: Rxe5 (+950)
        let b_undef = Board::from_fen("6k1/8/8/4q3/8/8/8/4R1K1 w - - 0 1").unwrap();
        assert_see_consistent(&b_undef, mv("e1", "e5", FLAG_CAPTURE), SEE_QUEEN, "undefended Rxe5");

        // Equal Rook trade: Rxe7 Rxe7 (0)
        let b_eq = Board::from_fen("6k1/r3r3/8/8/8/8/8/4R1K1 w - - 0 1").unwrap();
        assert_see_consistent(&b_eq, mv("e1", "e7", FLAG_CAPTURE), 0, "equal RxR");

        // Losing Queen capture: Qxe5 dxe5 (100 - 950 = -850)
        let b_lose = Board::from_fen("6k1/8/3p4/4p3/8/8/4Q3/6K1 w - - 0 1").unwrap();
        assert_see_consistent(
            &b_lose,
            mv("e2", "e5", FLAG_CAPTURE),
            SEE_PAWN - SEE_QUEEN,
            "losing QxP",
        );

        // Winning minor-for-rook: Bxf6 gxf6 (500 - 330 = +170)
        let b_minor = Board::from_fen("7k/6p1/5r2/8/8/2B5/8/6K1 w - - 0 1").unwrap();
        assert_see_consistent(
            &b_minor,
            mv("c3", "f6", FLAG_CAPTURE),
            SEE_ROOK - SEE_BISHOP,
            "winning BxR",
        );

        // Multi-step 4-ply exchange with strict LVA ordering (Bb8 < Re8):
        // QxP (+100), BxQ (-950), PxB (+330), RxP (-100) => -620
        let b_trap = Board::from_fen("1b2r1k1/8/8/4p3/5P2/8/4Q3/6K1 w - - 0 1").unwrap();
        assert_see_consistent(
            &b_trap,
            mv("e2", "e5", FLAG_CAPTURE),
            SEE_PAWN - SEE_QUEEN + SEE_BISHOP - SEE_PAWN,
            "QxP BxQ PxB RxP",
        );
    }

    // X-ray batteries (orthogonal, diagonal, queen behind pawn).
    #[test]
    fn test_deep_xray_batteries() {
        // Orthogonal Rook + Queen battery: Rxe7 (+500), Rxe7 (-500), Qxe7 (+500) => +500
        let b_ortho = Board::from_fen("6k1/r3r3/8/8/8/8/4R3/4Q1K1 w - - 0 1").unwrap();
        assert_see_consistent(
            &b_ortho,
            mv("e2", "e7", FLAG_CAPTURE),
            SEE_ROOK,
            "orthogonal R+Q battery",
        );

        // Diagonal Bishop + Queen battery: Bxf6 (+320), Bxf6 (-330), Qxf6 (+330) => +320
        let b_diag = Board::from_fen("7k/6b1/5n2/8/3B4/8/1Q6/6K1 w - - 0 1").unwrap();
        assert_see_consistent(
            &b_diag,
            mv("d4", "f6", FLAG_CAPTURE),
            SEE_KNIGHT,
            "diagonal B+Q battery",
        );

        // Queen hidden behind a Pawn on a diagonal (d8-e7-f6):
        // Bxf6 (+100), exf6 (-330, reveals Qd8!), Rxf6 (+100), Qxf6 (-500) => White stops at -230
        let b_q_behind_p = Board::from_fen("3q3k/4p3/5p2/8/3B4/8/8/5RK1 w - - 0 1").unwrap();
        assert_see_consistent(
            &b_q_behind_p,
            mv("d4", "f6", FLAG_CAPTURE),
            SEE_PAWN - SEE_BISHOP,
            "Queen hidden behind Pawn",
        );

        // Without the hidden Queen on d8, White wins back the Pawn on f6 => -130
        let b_no_q = Board::from_fen("7k/4p3/5p2/8/3B4/8/8/5RK1 w - - 0 1").unwrap();
        assert_see_consistent(
            &b_no_q,
            mv("d4", "f6", FLAG_CAPTURE),
            2 * SEE_PAWN - SEE_BISHOP,
            "same position without hidden Queen",
        );
    }

    // En passant capture with double-vacated X-ray discovery.
    #[test]
    fn test_en_passant_capture_double_vacated_xray() {
        // White d5xe6 e.p. removes BOTH d5 (`from`) and e5 (`cap_sq`).
        // Black Rook on e2 is hidden strictly behind `cap_sq = e5` along the e-file!
        // Uncovering Re2 lets Black recapture on e6 => +100 - 100 = 0.
        let b_cap_xray = Board::from_fen("6k1/8/8/3Pp3/8/8/4r3/6K1 w - e6 0 1").unwrap();
        assert_see_consistent(
            &b_cap_xray,
            mv("d5", "e6", FLAG_EP_CAPTURE),
            0,
            "EP uncovers Rook behind cap_sq",
        );

        // Without Re2, d5xe6 e.p. cleanly wins a Pawn (+100).
        let b_ep_clean = Board::from_fen("6k1/8/8/3Pp3/8/8/8/6K1 w - e6 0 1").unwrap();
        assert_see_consistent(
            &b_ep_clean,
            mv("d5", "e6", FLAG_EP_CAPTURE),
            SEE_PAWN,
            "undefended EP capture",
        );

        // Black Bishop on b3 hidden behind `from = d5` along b3-c4-d5-e6 diagonal => 0.
        let b_from_xray = Board::from_fen("6k1/8/8/3Pp3/8/1b6/8/6K1 w - e6 0 1").unwrap();
        assert_see_consistent(
            &b_from_xray,
            mv("d5", "e6", FLAG_EP_CAPTURE),
            0,
            "EP uncovers Bishop behind from",
        );
    }

    // Double pawn push refuted by en passant.
    #[test]
    fn test_double_pawn_push_refuted_by_en_passant() {
        // e4 has zero normal attackers, but Black's d4 pawn can capture e2-e4 en passant on e3
        // where White has no defender => -100!
        let b_ep_refuted = Board::from_fen("6k1/8/8/8/3p4/8/4P3/6K1 w - - 0 1").unwrap();
        assert_see_consistent(
            &b_ep_refuted,
            mv("e2", "e4", FLAG_DOUBLE_PAWN),
            -SEE_PAWN,
            "double push refuted by EP",
        );

        // When White defends e3 with f2, dxe3 fxe3 => 0.
        let b_ep_defended = Board::from_fen("6k1/8/8/8/3p4/8/4PP2/6K1 w - - 0 1").unwrap();
        assert_see_consistent(
            &b_ep_defended,
            mv("e2", "e4", FLAG_DOUBLE_PAWN),
            0,
            "double push with e3 defended",
        );

        // Horizontal EP pin: Black's d4 pawn CANNOT capture en passant because vacating
        // both d4 and e4 exposes Black's King on a4 to White's Rook on h4 => 0.
        let b_ep_pinned = Board::from_fen("8/8/8/8/k2p3R/8/4P3/6K1 w - - 0 1").unwrap();
        assert_see_consistent(
            &b_ep_pinned,
            mv("e2", "e4", FLAG_DOUBLE_PAWN),
            0,
            "double push with horizontally pinned EP capturer",
        );
    }

    // Promotions (capture-promotion and quiet underpromotion).
    #[test]
    fn test_promotions() {
        // Capture-promotion exd8=Q (capturing Black Knight, defended by Black Rook on a8):
        // Initial gain = 320 + 950 - 100 = +1170, next_victim = Queen (950).
        // Black plays Rxd8 (-950) => net +220 (proving Queen, not Pawn, was recaptured).
        let b_cap_promo = Board::from_fen("r2n2k1/4P3/8/8/8/8/8/6K1 w - - 0 1").unwrap();
        assert_see_consistent(
            &b_cap_promo,
            mv("e7", "d8", FLAG_PROMO_CAP_Q),
            SEE_KNIGHT - SEE_PAWN,
            "capture-promotion exd8=Q defended by Rook",
        );

        // Quiet promotion e8=Q defended by Black Rook => 850 - 950 = -100.
        let b_q_def = Board::from_fen("r5k1/4P3/8/8/8/8/8/6K1 w - - 0 1").unwrap();
        assert_see_consistent(
            &b_q_def,
            mv("e7", "e8", FLAG_PROMO_Q),
            -SEE_PAWN,
            "quiet promotion e8=Q into Rook",
        );

        // Quiet underpromotion e8=N undefended => 320 - 100 = +220.
        let b_under_undef = Board::from_fen("6k1/4P3/8/8/8/8/8/6K1 w - - 0 1").unwrap();
        assert_see_consistent(
            &b_under_undef,
            mv("e7", "e8", FLAG_PROMO_N),
            SEE_KNIGHT - SEE_PAWN,
            "undefended quiet underpromotion e8=N",
        );

        // Quiet underpromotion e8=N defended by Black Ra8 but backed by White Re1:
        // Black declines Rxe8 (losing Rook for Knight), leaving +220.
        let b_under_backed = Board::from_fen("r5k1/4P3/8/8/8/8/8/4R1K1 w - - 0 1").unwrap();
        assert_see_consistent(
            &b_under_backed,
            mv("e7", "e8", FLAG_PROMO_N),
            SEE_KNIGHT - SEE_PAWN,
            "backed underpromotion e8=N",
        );
    }

    // King capture legality.
    #[test]
    fn test_king_capture_legality() {
        // King captures undefended Knight: Kxe5 (+320)
        let b_king_ok = Board::from_fen("6k1/8/8/4n3/4K3/8/8/8 w - - 0 1").unwrap();
        assert_see_consistent(
            &b_king_ok,
            mv("e4", "e5", FLAG_CAPTURE),
            SEE_KNIGHT,
            "King captures undefended piece",
        );

        // Opponent King cannot recapture on a defended square:
        // White Re2 + Re1 vs Black Re7 + Kd7 => Rxe7 wins clean Rook (+500).
        let b_king_blocked = Board::from_fen("8/3kr3/8/8/8/8/4R3/4R1K1 w - - 0 1").unwrap();
        assert_see_consistent(
            &b_king_blocked,
            mv("e2", "e7", FLAG_CAPTURE),
            SEE_ROOK,
            "opponent King blocked by Rook defender",
        );

        // Opponent King CANNOT capture on a square defended by a PINNED White Rook:
        // White Rb7 is pinned to Kb1 by Black Rb8, yet still forbids Kf7xe7 => +500.
        let b_pinned_defends_vs_king =
            Board::from_fen("1r6/1R2rk2/8/8/8/8/4R3/1K6 w - - 0 1").unwrap();
        assert_see_consistent(
            &b_pinned_defends_vs_king,
            mv("e2", "e7", FLAG_CAPTURE),
            SEE_ROOK,
            "pinned Rook still forbids opponent King recapture",
        );
    }

    // Pin-aware exchanges.
    #[test]
    fn test_pin_aware_see() {
        // Black Re5 is pinned to Ke8 by White Qe1, so Re5 cannot recapture after Bxf5 => +320.
        let b_pinned = Board::from_fen("4k3/8/8/4rn2/8/8/2B5/4Q1K1 w - - 0 1").unwrap();
        assert_see_consistent(
            &b_pinned,
            mv("c2", "f5", FLAG_CAPTURE),
            SEE_KNIGHT,
            "pinned defender cannot recapture",
        );

        // Black Re6 is pinned to Ke8 along the e-file by White Re1, BUT `to = e5` lies on
        // the e-file, so Re6 CAN legally recapture: Bxe5 (+320), Rxe5 (-330), Rxe5 (+500),
        // Qxe5 (-500) => -10.
        let b_ray_legal = Board::from_fen("4k3/8/4r3/3qn3/8/2B5/8/4R1K1 w - - 0 1").unwrap();
        assert_see_consistent(
            &b_ray_legal,
            mv("c3", "e5", FLAG_CAPTURE),
            SEE_KNIGHT - SEE_BISHOP,
            "pinned defender moving along pin ray CAN recapture",
        );

        // Mid-loop unpin: White Qa4 pins Black Nc6 to Ke8.
        // Rd1xd4 (+500), Rg4xd4 (-500). If White plays Qa4xd4 (+500), Qa4 leaves a4,
        // UNPINNING Nc6 so Nxd4 (-950) wins the Queen! Thus White stops at 0.
        let b_unpin = Board::from_fen("4k3/8/2n5/8/Q2r2r1/8/8/3R3K w - - 0 1").unwrap();
        assert_see_consistent(
            &b_unpin,
            mv("d1", "d4", FLAG_CAPTURE),
            0,
            "pinner moving onto target unpins defender",
        );
    }

    // Castling and kingless safety.
    #[test]
    fn test_castling_and_kingless_safety() {
        let b_castle =
            Board::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        let oo = mv("e1", "g1", FLAG_KING_CASTLE);
        let ooo = mv("e1", "c1", FLAG_QUEEN_CASTLE);
        assert_see_consistent(&b_castle, oo, 0, "kingside castle");
        assert_see_consistent(&b_castle, ooo, 0, "queenside castle");
        assert!(see_ge(&b_castle, oo, 0));
        assert!(!see_ge(&b_castle, oo, 1));

        // Malformed kingless board must never panic during pin computation.
        let mut kingless = Board::empty();
        kingless.set_piece(str_to_sq("e2").unwrap(), Some(Piece::new(Color::White, PieceKind::Rook)));
        kingless.set_piece(str_to_sq("e7").unwrap(), Some(Piece::new(Color::Black, PieceKind::Rook)));
        kingless.set_piece(str_to_sq("a7").unwrap(), Some(Piece::new(Color::Black, PieceKind::Rook)));
        assert_see_consistent(
            &kingless,
            mv("e2", "e7", FLAG_CAPTURE),
            0,
            "kingless board safety",
        );
    }

    #[test]
    fn promotion_recapture_chain() {
        for (fen, expected) in [
            ("7k/8/8/8/8/8/p2N4/1r2K3 w - - 0 1", -670),
            ("7k/8/8/8/8/8/p2N4/1rR1K3 w - - 0 1", 280),
            ("7k/8/8/8/8/8/p1pN4/1rR1K3 w - - 0 1", -670),
        ] {
            let mut board = Board::from_fen(fen).unwrap();
            let m = crate::chess::movegen::find_legal_move_uci(&mut board, "d2b1").unwrap();
            assert_see_consistent(&board, m, expected, fen);
        }
        let mut board = Board::from_fen("1R2k3/P2n4/8/8/8/8/8/7K b - - 0 1").unwrap();
        let m = crate::chess::movegen::find_legal_move_uci(&mut board, "d7b8").unwrap();
        assert_see_consistent(&board, m, -670, "white promotion recapture");
    }
}
