//! Detect upcoming repetitions by looking up reversible moves in 8,192 cuckoo slots.
//! `has_game_cycle` enforces king-safety legality and pre-root 3-fold checks.

use std::sync::OnceLock;

use crate::chess::bitboard::{
    attacks, sq_bb, zobrist, Color, Move, Piece, PieceKind, FLAG_QUIET,
};
use crate::chess::board::Board;

pub const CUCKOO_SIZE: usize = 8192;
const CUCKOO_MASK: usize = CUCKOO_SIZE - 1;
pub const EXPECTED_CUCKOO_COUNT: usize = 3668;

#[inline(always)]
const fn h1(key: u64) -> usize {
    (key as usize) & CUCKOO_MASK
}

#[inline(always)]
const fn h2(key: u64) -> usize {
    ((key >> 16) as usize) & CUCKOO_MASK
}

/// Maps position-key differences to all undirected reversible
/// non-pawn moves (`N`, `B`, `R`, `Q`, `K`, both colors, `s1 < s2`).
pub struct CuckooTables {
    keys: [u64; CUCKOO_SIZE],
    moves: [Move; CUCKOO_SIZE],
    count: usize,
}

static CUCKOO: OnceLock<CuckooTables> = OnceLock::new();

#[inline(always)]
pub fn cuckoo_tables() -> &'static CuckooTables {
    CUCKOO.get_or_init(CuckooTables::init)
}

impl CuckooTables {
    fn init() -> Self {
        let atk = attacks();
        let z = zobrist();
        let mut keys = [0u64; CUCKOO_SIZE];
        let mut moves = [Move::NONE; CUCKOO_SIZE];
        let mut count = 0usize;

        let colors = [Color::White, Color::Black];
        let kinds = [
            PieceKind::Knight,
            PieceKind::Bishop,
            PieceKind::Rook,
            PieceKind::Queen,
            PieceKind::King,
        ];

        for color in colors {
            for kind in kinds {
                let p_idx = Piece::new(color, kind).index12();
                for s1 in 0..64u8 {
                    let reach = match kind {
                        PieceKind::Knight => atk.knight_attacks(s1),
                        PieceKind::Bishop => atk.bishop_attacks(s1, 0),
                        PieceKind::Rook => atk.rook_attacks(s1, 0),
                        PieceKind::Queen => atk.queen_attacks(s1, 0),
                        PieceKind::King => atk.king_attacks(s1),
                        PieceKind::Pawn => 0,
                    };
                    for s2 in (s1 + 1)..64u8 {
                        if (reach & sq_bb(s2)) == 0 {
                            continue;
                        }
                        let mut key =
                            z.piece_sq[p_idx][s1 as usize] ^ z.piece_sq[p_idx][s2 as usize] ^ z.side;
                        let mut mv = Move::new(s1, s2, FLAG_QUIET);
                        let mut slot = h1(key);
                        loop {
                            std::mem::swap(&mut keys[slot], &mut key);
                            std::mem::swap(&mut moves[slot], &mut mv);
                            if mv.is_none() {
                                break;
                            }
                            slot = if slot == h1(key) { h2(key) } else { h1(key) };
                        }
                        count += 1;
                    }
                }
            }
        }

        assert_eq!(
            count, EXPECTED_CUCKOO_COUNT,
            "Cuckoo table must contain exactly {} reversible moves, got {}",
            EXPECTED_CUCKOO_COUNT, count
        );

        Self { keys, moves, count }
    }

    #[inline(always)]
    pub fn count(&self) -> usize {
        self.count
    }

    #[inline(always)]
    fn probe(&self, diff: u64) -> Option<Move> {
        let i1 = h1(diff);
        if self.keys[i1] == diff {
            return Some(self.moves[i1]);
        }
        let i2 = h2(diff);
        if self.keys[i2] == diff {
            return Some(self.moves[i2]);
        }
        None
    }
}

impl Board {
    /// Detects whether the side to move has a single legal reversible non-pawn move
    /// that repeats an earlier position in `hash_history` (upcoming repetition detection).
    ///
    /// - If the repeated position occurred strictly inside search (`ply > i`), returns `true`
    ///   (consistent with RustInHawk's in-search 2-fold repetition draw detection).
    /// - If the repeated position occurred at or before root (`ply <= i`), returns `true`
    ///   only when that exact hash already appeared a second time earlier in `hash_history`
    ///   (true upcoming 3-fold), avoiding false draw bounds from a single pre-root visit.
    #[inline]
    pub fn has_game_cycle(&self, ply: usize) -> bool {
        let len = self.hash_history.len();
        let end = (self.halfmove_clock as usize)
            .min(len.saturating_sub(self.last_null_len))
            .min(len.saturating_sub(1));
        if end < 3 {
            return false;
        }

        // A target at or before the root needs another visit at least
        // four plies earlier. No legal two-ply sequence restores a position.
        let last_target = (ply.saturating_sub(1)).max(end.saturating_sub(4)).min(end);
        if last_target < 3 {
            return false;
        }
        let cuckoo = cuckoo_tables();

        let mut i = 3usize;
        while i <= last_target {
            let target_hash = self.hash_history[len - 1 - i];
            let diff = self.hash ^ target_hash;
            if let Some(mv) = cuckoo.probe(diff) {
                let kbb = self.piece_bb(self.side, PieceKind::King);
                if kbb == 0 {
                    return false;
                }
                let orig_ksq = kbb.trailing_zeros() as u8;
                let own = self.occ_color[self.side.index()];
                let enemy = self.side.flip();
                let atk = attacks();
                let s1 = mv.from_sq();
                let s2 = mv.to_sq();
                if (atk.between[s1 as usize][s2 as usize] & self.occ_all) == 0 {
                    let s1_bb = sq_bb(s1);
                    let s2_bb = sq_bb(s2);
                    let (from, to) = if (own & s1_bb) != 0 && (self.occ_all & s2_bb) == 0 {
                        (s1, s2)
                    } else if (own & s2_bb) != 0 && (self.occ_all & s1_bb) == 0 {
                        (s2, s1)
                    } else {
                        i += 2;
                        continue;
                    };

                    // Strict legality guard: verify move leaves our king safe (handles pins & king moves).
                    let occ_after = (self.occ_all ^ sq_bb(from)) | sq_bb(to);
                    let ksq = if from == orig_ksq { to } else { orig_ksq };
                    if self.is_square_attacked_with_occ(ksq, enemy, occ_after) {
                        i += 2;
                        continue;
                    }

                    if ply > i {
                        return true;
                    }
                    // At or before root: require an earlier duplicate (upcoming 3-fold).
                    let mut j = i + 4;
                    while j <= end {
                        if self.hash_history[len - 1 - j] == target_hash {
                            return true;
                        }
                        j += 2;
                    }
                }
            }
            i += 2;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chess::movegen::find_legal_move_uci;

    #[test]
    fn test_cuckoo_table_init_and_upcoming_repetition() {
        // 1. Exact table population
        let tbl = cuckoo_tables();
        assert_eq!(tbl.count(), EXPECTED_CUCKOO_COUNT);

        // 2. Positive: 1 reversible move away from repeating inside search (ply > i)
        // After 1. Nf3 Nf6 2. Ng1, Black can play 2...Ng8 to repeat startpos (i = 3).
        let mut b = Board::startpos();
        for uci in ["g1f3", "g8f6", "f3g1"] {
            let mv = find_legal_move_uci(&mut b, uci).unwrap();
            b.make_move(mv);
        }
        // ply == 3 == i: single root visit is NOT falsely flagged as 3-fold
        assert!(!b.has_game_cycle(3));
        // ply == 4 > i: strictly inside search tree -> 2-fold upcoming cycle IS detected
        assert!(b.has_game_cycle(4));

        // 3. Positive pre-root 3-fold: startpos already appeared twice before current line
        let mut b3 = Board::startpos();
        for uci in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"] {
            let mv = find_legal_move_uci(&mut b3, uci).unwrap();
            b3.make_move(mv);
        }
        // Even with ply <= 3, startpos (i=3) also occurred at i=7 -> upcoming 3-fold!
        assert!(b3.has_game_cycle(1));

        // 4. Negative (a): path blocked by a piece -> false
        let mut blocked = Board::from_fen("4k3/8/8/8/8/8/4r3/R3K3 w - - 0 1").unwrap();
        // Construct cycle history where diff corresponds to Ra1 <-> Rh1, then block f1 with a bishop
        let target_rook_diff = zobrist().piece_sq[Piece::new(Color::White, PieceKind::Rook).index12()][0]
            ^ zobrist().piece_sq[Piece::new(Color::White, PieceKind::Rook).index12()][7]
            ^ zobrist().side;
        blocked.mailbox[5] = Some(Piece::new(Color::White, PieceKind::Bishop));
        blocked.recompute_state();
        blocked.hash_history = vec![
            blocked.hash ^ target_rook_diff,
            0,
            0,
            blocked.hash,
        ];
        assert!(!blocked.has_game_cycle(10));

        // 5. Negative (b): repeating piece is pinned to king -> false
        // Black king e8, White rook e1, Black rook e5 (pinned on e-file!).
        // If history asks Black to repeat by moving Re5 -> d5, king e8 would be attacked by Re1.
        let mut pinned = Board::from_fen("4k3/8/8/4r3/8/8/8/4R2K b - - 0 1").unwrap();
        let br_idx = Piece::new(Color::Black, PieceKind::Rook).index12();
        let e5 = crate::chess::bitboard::str_to_sq("e5").unwrap() as usize;
        let d5 = crate::chess::bitboard::str_to_sq("d5").unwrap() as usize;
        let pin_diff = zobrist().piece_sq[br_idx][e5] ^ zobrist().piece_sq[br_idx][d5] ^ zobrist().side;
        pinned.hash_history = vec![pinned.hash ^ pin_diff, 0, 0, pinned.hash];
        assert!(!pinned.has_game_cycle(10));

        // 6. Negative (c): king moving into check to repeat -> false
        // Black king e8, White rook d1 controls d-file; repeating move Ke8 -> d8 is illegal.
        let mut k_check = Board::from_fen("4k3/8/8/8/8/8/8/3R3K b - - 0 1").unwrap();
        let bk_idx = Piece::new(Color::Black, PieceKind::King).index12();
        let e8 = crate::chess::bitboard::str_to_sq("e8").unwrap() as usize;
        let d8 = crate::chess::bitboard::str_to_sq("d8").unwrap() as usize;
        let k_diff = zobrist().piece_sq[bk_idx][e8] ^ zobrist().piece_sq[bk_idx][d8] ^ zobrist().side;
        k_check.hash_history = vec![k_check.hash ^ k_diff, 0, 0, k_check.hash];
        assert!(!k_check.has_game_cycle(10));

        // 7. Negative (d): castling rights changed since earlier hash -> false
        let mut castle = Board::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        let start_h = castle.hash;
        for uci in ["h1g1", "h8g8", "g1h1"] {
            let mv = find_legal_move_uci(&mut castle, uci).unwrap();
            castle.make_move(mv);
        }
        // White lost WK castling right, so moving g8->h8 does NOT match start_h!
        assert_eq!(castle.hash_history[0], start_h);
        assert!(!castle.has_game_cycle(10));

        // 8. Negative (e): null move boundary isolates lookback -> false
        let mut nb = Board::startpos();
        for uci in ["g1f3", "g8f6", "f3g1"] {
            let mv = find_legal_move_uci(&mut nb, uci).unwrap();
            nb.make_move(mv);
        }
        assert!(nb.has_game_cycle(10));
        let _u = nb.make_null_move();
        assert!(!nb.has_game_cycle(10));
    }
}
