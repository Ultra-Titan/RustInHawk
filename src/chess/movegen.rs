//! Pseudo-legal, staged noisy/quiet/evasion, capture, and legal move generators plus
//! O(1) `is_pseudo_legal` validation and `perft`.

use std::mem::MaybeUninit;
use std::ops::{Index, IndexMut};
use crate::chess::bitboard::*;
use crate::chess::board::Board;
// For n friendly pieces, each non-friendly target has at most eight ray
// sources (including king and pawn moves), plus at most eight moves per
// friendly knight across the board. Thus 8*(64-n)+8*n, plus at most
// 8*3*3 extra promotion choices and two castles. Includes custom FENs.
pub const MOVE_CAPACITY: usize = 8 * 64 + 8 * 3 * 3 + 2;

pub struct MoveList {
    moves: [MaybeUninit<Move>; MOVE_CAPACITY],
    len: usize,
}
impl MoveList {
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            moves: [const { MaybeUninit::uninit() }; MOVE_CAPACITY],
            len: 0,
        }
    }
    #[inline(always)]
    pub fn clear(&mut self) {
        self.len = 0;
    }
    #[inline(always)]
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
        }
    }
    #[inline(always)]
    pub fn push(&mut self, mv: Move) {
        self.moves[self.len].write(mv);
        self.len += 1;
    }
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        debug_assert!(self.len <= MOVE_CAPACITY);
        unsafe { std::slice::from_raw_parts(self.moves.as_ptr() as *const Move, self.len) }
    }
    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [Move] {
        debug_assert!(self.len <= MOVE_CAPACITY);
        unsafe { std::slice::from_raw_parts_mut(self.moves.as_mut_ptr() as *mut Move, self.len) }
    }
    #[inline(always)]
    pub fn iter(&self) -> std::slice::Iter<'_, Move> {
        self.as_slice().iter()
    }
    #[inline(always)]
    pub fn swap(&mut self, a: usize, b: usize) {
        self.as_mut_slice().swap(a, b);
    }
}
impl Clone for MoveList {
    fn clone(&self) -> Self {
        let mut out = Self::new();
        for i in 0..self.len {
            out.moves[i].write(self[i]);
        }
        out.len = self.len;
        out
    }
}
impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}
impl Index<usize> for MoveList {
    type Output = Move;
    #[inline(always)]
    fn index(&self, index: usize) -> &Self::Output {
        &self.as_slice()[index]
    }
}
impl IndexMut<usize> for MoveList {
    #[inline(always)]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.as_mut_slice()[index]
    }
}
#[inline(always)]
fn push_promotions(list: &mut MoveList, from: u8, to: u8, is_capture: bool, only_queen: bool) {
    if is_capture {
        list.push(Move::new(from, to, FLAG_PROMO_CAP_Q));
        if !only_queen {
            list.push(Move::new(from, to, FLAG_PROMO_CAP_R));
            list.push(Move::new(from, to, FLAG_PROMO_CAP_B));
            list.push(Move::new(from, to, FLAG_PROMO_CAP_N));
        }
    } else {
        list.push(Move::new(from, to, FLAG_PROMO_Q));
        if !only_queen {
            list.push(Move::new(from, to, FLAG_PROMO_R));
            list.push(Move::new(from, to, FLAG_PROMO_B));
            list.push(Move::new(from, to, FLAG_PROMO_N));
        }
    }
}
/// Generates all pseudo-legal moves (quiet, captures, promotions, en passant, castling).
pub fn generate_pseudo_legal(board: &Board, list: &mut MoveList) {
    list.clear();
    let atk = attacks();
    let us = board.side;
    let them = us.flip();
    let own = board.occ_color[us.index()];
    let enemy = board.occ_color[them.index()];
    let occ = board.occ_all;
    let empty = !occ;
    let base = us.index() * 6;
    // 1. Pawns
    let pawns = board.pieces[base];
    if us == Color::White {
        let non_promo = pawns & !RANK_7;
        let promo = pawns & RANK_7;
        // Single pushes
        let mut s1 = (non_promo << 8) & empty;
        let mut s2 = ((s1 & RANK_3) << 8) & empty;
        while s1 != 0 {
            let to = pop_lsb(&mut s1);
            list.push(Move::new(to - 8, to, FLAG_QUIET));
        }
        while s2 != 0 {
            let to = pop_lsb(&mut s2);
            list.push(Move::new(to - 16, to, FLAG_DOUBLE_PAWN));
        }
        // Captures (non-promo)
        let mut cap_l = ((non_promo & NOT_FILE_A) << 7) & enemy;
        while cap_l != 0 {
            let to = pop_lsb(&mut cap_l);
            list.push(Move::new(to - 7, to, FLAG_CAPTURE));
        }
        let mut cap_r = ((non_promo & NOT_FILE_H) << 9) & enemy;
        while cap_r != 0 {
            let to = pop_lsb(&mut cap_r);
            list.push(Move::new(to - 9, to, FLAG_CAPTURE));
        }
        // Promotions
        if promo != 0 {
            let mut p_push = (promo << 8) & empty;
            while p_push != 0 {
                let to = pop_lsb(&mut p_push);
                push_promotions(list, to - 8, to, false, false);
            }
            let mut p_cap_l = ((promo & NOT_FILE_A) << 7) & enemy;
            while p_cap_l != 0 {
                let to = pop_lsb(&mut p_cap_l);
                push_promotions(list, to - 7, to, true, false);
            }
            let mut p_cap_r = ((promo & NOT_FILE_H) << 9) & enemy;
            while p_cap_r != 0 {
                let to = pop_lsb(&mut p_cap_r);
                push_promotions(list, to - 9, to, true, false);
            }
        }
    } else {
        let non_promo = pawns & !RANK_2;
        let promo = pawns & RANK_2;
        // Single pushes
        let mut s1 = (non_promo >> 8) & empty;
        let mut s2 = ((s1 & RANK_6) >> 8) & empty;
        while s1 != 0 {
            let to = pop_lsb(&mut s1);
            list.push(Move::new(to + 8, to, FLAG_QUIET));
        }
        while s2 != 0 {
            let to = pop_lsb(&mut s2);
            list.push(Move::new(to + 16, to, FLAG_DOUBLE_PAWN));
        }
        // Captures (non-promo)
        let mut cap_l = ((non_promo & NOT_FILE_A) >> 9) & enemy;
        while cap_l != 0 {
            let to = pop_lsb(&mut cap_l);
            list.push(Move::new(to + 9, to, FLAG_CAPTURE));
        }
        let mut cap_r = ((non_promo & NOT_FILE_H) >> 7) & enemy;
        while cap_r != 0 {
            let to = pop_lsb(&mut cap_r);
            list.push(Move::new(to + 7, to, FLAG_CAPTURE));
        }
        // Promotions
        if promo != 0 {
            let mut p_push = (promo >> 8) & empty;
            while p_push != 0 {
                let to = pop_lsb(&mut p_push);
                push_promotions(list, to + 8, to, false, false);
            }
            let mut p_cap_l = ((promo & NOT_FILE_A) >> 9) & enemy;
            while p_cap_l != 0 {
                let to = pop_lsb(&mut p_cap_l);
                push_promotions(list, to + 9, to, true, false);
            }
            let mut p_cap_r = ((promo & NOT_FILE_H) >> 7) & enemy;
            while p_cap_r != 0 {
                let to = pop_lsb(&mut p_cap_r);
                push_promotions(list, to + 7, to, true, false);
            }
        }
    }
    // En passant
    if let Some(ep) = board.ep_sq {
        let cap_sq = if us == Color::White {
            ep.checked_sub(8)
        } else {
            (ep < 56).then_some(ep + 8)
        };
        if let Some(cs) = cap_sq {
            if board.mailbox[ep as usize].is_none()
                && board.mailbox[cs as usize] == Some(Piece::new(them, PieceKind::Pawn))
            {
                let mut ep_froms = atk.pawn_attacks(them, ep) & pawns;
                while ep_froms != 0 {
                    let from = pop_lsb(&mut ep_froms);
                    list.push(Move::new(from, ep, FLAG_EP_CAPTURE));
                }
            }
        }
    }
    // 2. Knights
    let mut knights = board.pieces[base + 1];
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let targets = atk.knight_attacks(from) & !own;
        let mut caps = targets & enemy;
        let mut quiets = targets & empty;
        while caps != 0 {
            list.push(Move::new(from, pop_lsb(&mut caps), FLAG_CAPTURE));
        }
        while quiets != 0 {
            list.push(Move::new(from, pop_lsb(&mut quiets), FLAG_QUIET));
        }
    }
    // 3. Bishops
    let mut bishops = board.pieces[base + 2];
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let targets = atk.bishop_attacks(from, occ) & !own;
        let mut caps = targets & enemy;
        let mut quiets = targets & empty;
        while caps != 0 {
            list.push(Move::new(from, pop_lsb(&mut caps), FLAG_CAPTURE));
        }
        while quiets != 0 {
            list.push(Move::new(from, pop_lsb(&mut quiets), FLAG_QUIET));
        }
    }
    // 4. Rooks
    let mut rooks = board.pieces[base + 3];
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let targets = atk.rook_attacks(from, occ) & !own;
        let mut caps = targets & enemy;
        let mut quiets = targets & empty;
        while caps != 0 {
            list.push(Move::new(from, pop_lsb(&mut caps), FLAG_CAPTURE));
        }
        while quiets != 0 {
            list.push(Move::new(from, pop_lsb(&mut quiets), FLAG_QUIET));
        }
    }
    // 5. Queens
    let mut queens = board.pieces[base + 4];
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let targets = atk.queen_attacks(from, occ) & !own;
        let mut caps = targets & enemy;
        let mut quiets = targets & empty;
        while caps != 0 {
            list.push(Move::new(from, pop_lsb(&mut caps), FLAG_CAPTURE));
        }
        while quiets != 0 {
            list.push(Move::new(from, pop_lsb(&mut quiets), FLAG_QUIET));
        }
    }
    // 6. King + Castling
    let king_bb = board.pieces[base + 5];
    if king_bb != 0 {
        let from = king_bb.trailing_zeros() as u8;
        let targets = atk.king_attacks(from) & !own;
        let mut caps = targets & enemy;
        let mut quiets = targets & empty;
        while caps != 0 {
            list.push(Move::new(from, pop_lsb(&mut caps), FLAG_CAPTURE));
        }
        while quiets != 0 {
            list.push(Move::new(from, pop_lsb(&mut quiets), FLAG_QUIET));
        }
        // Castling (path empty AND king not in check / not passing through check)
        if us == Color::White {
            let mut e_sq_safe: Option<bool> = None;
            if (board.castling & CASTLE_WK) != 0
                && (occ & ((1u64 << 5) | (1u64 << 6))) == 0
                && *e_sq_safe.get_or_insert_with(|| !board.is_square_attacked(4, Color::Black))
                && !board.is_square_attacked(5, Color::Black)
                && !board.is_square_attacked(6, Color::Black)
            {
                list.push(Move::new(4, 6, FLAG_KING_CASTLE));
            }
            if (board.castling & CASTLE_WQ) != 0
                && (occ & ((1u64 << 1) | (1u64 << 2) | (1u64 << 3))) == 0
                && *e_sq_safe.get_or_insert_with(|| !board.is_square_attacked(4, Color::Black))
                && !board.is_square_attacked(3, Color::Black)
                && !board.is_square_attacked(2, Color::Black)
            {
                list.push(Move::new(4, 2, FLAG_QUEEN_CASTLE));
            }
        } else {
            let mut e_sq_safe: Option<bool> = None;
            if (board.castling & CASTLE_BK) != 0
                && (occ & ((1u64 << 61) | (1u64 << 62))) == 0
                && *e_sq_safe.get_or_insert_with(|| !board.is_square_attacked(60, Color::White))
                && !board.is_square_attacked(61, Color::White)
                && !board.is_square_attacked(62, Color::White)
            {
                list.push(Move::new(60, 62, FLAG_KING_CASTLE));
            }
            if (board.castling & CASTLE_BQ) != 0
                && (occ & ((1u64 << 57) | (1u64 << 58) | (1u64 << 59))) == 0
                && *e_sq_safe.get_or_insert_with(|| !board.is_square_attacked(60, Color::White))
                && !board.is_square_attacked(59, Color::White)
                && !board.is_square_attacked(58, Color::White)
            {
                list.push(Move::new(60, 58, FLAG_QUEEN_CASTLE));
            }
        }
    }
}
/// Generates pseudo-legal tactical moves (captures + queen/knight promotions) for Quiescence Search.
pub fn generate_captures(board: &Board, list: &mut MoveList) {
    list.clear();
    let atk = attacks();
    let us = board.side;
    let them = us.flip();
    let enemy = board.occ_color[them.index()];
    let occ = board.occ_all;
    let empty = !occ;
    let base = us.index() * 6;
    let push_qn_promotions = |list: &mut MoveList, from: u8, to: u8, is_capture: bool| {
        if is_capture {
            list.push(Move::new(from, to, FLAG_PROMO_CAP_Q));
            list.push(Move::new(from, to, FLAG_PROMO_CAP_N));
        } else {
            list.push(Move::new(from, to, FLAG_PROMO_Q));
            list.push(Move::new(from, to, FLAG_PROMO_N));
        }
    };
    // 1. Pawns (captures + queen/knight promotions)
    let pawns = board.pieces[base];
    if us == Color::White {
        let non_promo = pawns & !RANK_7;
        let promo = pawns & RANK_7;
        let mut cap_l = ((non_promo & NOT_FILE_A) << 7) & enemy;
        while cap_l != 0 {
            let to = pop_lsb(&mut cap_l);
            list.push(Move::new(to - 7, to, FLAG_CAPTURE));
        }
        let mut cap_r = ((non_promo & NOT_FILE_H) << 9) & enemy;
        while cap_r != 0 {
            let to = pop_lsb(&mut cap_r);
            list.push(Move::new(to - 9, to, FLAG_CAPTURE));
        }
        if promo != 0 {
            let mut p_push = (promo << 8) & empty;
            while p_push != 0 {
                let to = pop_lsb(&mut p_push);
                push_qn_promotions(list, to - 8, to, false);
            }
            let mut p_cap_l = ((promo & NOT_FILE_A) << 7) & enemy;
            while p_cap_l != 0 {
                let to = pop_lsb(&mut p_cap_l);
                push_qn_promotions(list, to - 7, to, true);
            }
            let mut p_cap_r = ((promo & NOT_FILE_H) << 9) & enemy;
            while p_cap_r != 0 {
                let to = pop_lsb(&mut p_cap_r);
                push_qn_promotions(list, to - 9, to, true);
            }
        }
    } else {
        let non_promo = pawns & !RANK_2;
        let promo = pawns & RANK_2;
        let mut cap_l = ((non_promo & NOT_FILE_A) >> 9) & enemy;
        while cap_l != 0 {
            let to = pop_lsb(&mut cap_l);
            list.push(Move::new(to + 9, to, FLAG_CAPTURE));
        }
        let mut cap_r = ((non_promo & NOT_FILE_H) >> 7) & enemy;
        while cap_r != 0 {
            let to = pop_lsb(&mut cap_r);
            list.push(Move::new(to + 7, to, FLAG_CAPTURE));
        }
        if promo != 0 {
            let mut p_push = (promo >> 8) & empty;
            while p_push != 0 {
                let to = pop_lsb(&mut p_push);
                push_qn_promotions(list, to + 8, to, false);
            }
            let mut p_cap_l = ((promo & NOT_FILE_A) >> 9) & enemy;
            while p_cap_l != 0 {
                let to = pop_lsb(&mut p_cap_l);
                push_qn_promotions(list, to + 9, to, true);
            }
            let mut p_cap_r = ((promo & NOT_FILE_H) >> 7) & enemy;
            while p_cap_r != 0 {
                let to = pop_lsb(&mut p_cap_r);
                push_qn_promotions(list, to + 7, to, true);
            }
        }
    }
    if let Some(ep) = board.ep_sq {
        let cap_sq = if us == Color::White {
            ep.checked_sub(8)
        } else {
            (ep < 56).then_some(ep + 8)
        };
        if let Some(cs) = cap_sq {
            if board.mailbox[ep as usize].is_none()
                && board.mailbox[cs as usize] == Some(Piece::new(them, PieceKind::Pawn))
            {
                let mut ep_froms = atk.pawn_attacks(them, ep) & pawns;
                while ep_froms != 0 {
                    let from = pop_lsb(&mut ep_froms);
                    list.push(Move::new(from, ep, FLAG_EP_CAPTURE));
                }
            }
        }
    }
    // 2. Knights
    let mut knights = board.pieces[base + 1];
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut caps = atk.knight_attacks(from) & enemy;
        while caps != 0 {
            list.push(Move::new(from, pop_lsb(&mut caps), FLAG_CAPTURE));
        }
    }
    // 3. Bishops
    let mut bishops = board.pieces[base + 2];
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let mut caps = atk.bishop_attacks(from, occ) & enemy;
        while caps != 0 {
            list.push(Move::new(from, pop_lsb(&mut caps), FLAG_CAPTURE));
        }
    }
    // 4. Rooks
    let mut rooks = board.pieces[base + 3];
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let mut caps = atk.rook_attacks(from, occ) & enemy;
        while caps != 0 {
            list.push(Move::new(from, pop_lsb(&mut caps), FLAG_CAPTURE));
        }
    }
    // 5. Queens
    let mut queens = board.pieces[base + 4];
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let mut caps = atk.queen_attacks(from, occ) & enemy;
        while caps != 0 {
            list.push(Move::new(from, pop_lsb(&mut caps), FLAG_CAPTURE));
        }
    }
    // 6. King
    let king_bb = board.pieces[base + 5];
    if king_bb != 0 {
        let from = king_bb.trailing_zeros() as u8;
        let mut caps = atk.king_attacks(from) & enemy;
        while caps != 0 {
            list.push(Move::new(from, pop_lsb(&mut caps), FLAG_CAPTURE));
        }
    }
}
/// Generates pseudo-legal noisy moves: captures, en passant, and all 4 promotion types
/// (both quiet and capture promotions). Clears `list` first.
pub fn generate_noisy(board: &Board, list: &mut MoveList) {
    list.clear();
    let atk = attacks();
    let us = board.side;
    let them = us.flip();
    let enemy = board.occ_color[them.index()];
    let occ = board.occ_all;
    let empty = !occ;
    let base = us.index() * 6;
    // 1. Pawns (captures + all 4 quiet/capture promotions + en passant)
    let pawns = board.pieces[base];
    if us == Color::White {
        let non_promo = pawns & !RANK_7;
        let promo = pawns & RANK_7;
        let mut cap_l = ((non_promo & NOT_FILE_A) << 7) & enemy;
        while cap_l != 0 {
            let to = pop_lsb(&mut cap_l);
            list.push(Move::new(to - 7, to, FLAG_CAPTURE));
        }
        let mut cap_r = ((non_promo & NOT_FILE_H) << 9) & enemy;
        while cap_r != 0 {
            let to = pop_lsb(&mut cap_r);
            list.push(Move::new(to - 9, to, FLAG_CAPTURE));
        }
        if promo != 0 {
            let mut p_push = (promo << 8) & empty;
            while p_push != 0 {
                let to = pop_lsb(&mut p_push);
                push_promotions(list, to - 8, to, false, false);
            }
            let mut p_cap_l = ((promo & NOT_FILE_A) << 7) & enemy;
            while p_cap_l != 0 {
                let to = pop_lsb(&mut p_cap_l);
                push_promotions(list, to - 7, to, true, false);
            }
            let mut p_cap_r = ((promo & NOT_FILE_H) << 9) & enemy;
            while p_cap_r != 0 {
                let to = pop_lsb(&mut p_cap_r);
                push_promotions(list, to - 9, to, true, false);
            }
        }
    } else {
        let non_promo = pawns & !RANK_2;
        let promo = pawns & RANK_2;
        let mut cap_l = ((non_promo & NOT_FILE_A) >> 9) & enemy;
        while cap_l != 0 {
            let to = pop_lsb(&mut cap_l);
            list.push(Move::new(to + 9, to, FLAG_CAPTURE));
        }
        let mut cap_r = ((non_promo & NOT_FILE_H) >> 7) & enemy;
        while cap_r != 0 {
            let to = pop_lsb(&mut cap_r);
            list.push(Move::new(to + 7, to, FLAG_CAPTURE));
        }
        if promo != 0 {
            let mut p_push = (promo >> 8) & empty;
            while p_push != 0 {
                let to = pop_lsb(&mut p_push);
                push_promotions(list, to + 8, to, false, false);
            }
            let mut p_cap_l = ((promo & NOT_FILE_A) >> 9) & enemy;
            while p_cap_l != 0 {
                let to = pop_lsb(&mut p_cap_l);
                push_promotions(list, to + 9, to, true, false);
            }
            let mut p_cap_r = ((promo & NOT_FILE_H) >> 7) & enemy;
            while p_cap_r != 0 {
                let to = pop_lsb(&mut p_cap_r);
                push_promotions(list, to + 7, to, true, false);
            }
        }
    }
    if let Some(ep) = board.ep_sq {
        let cap_sq = if us == Color::White {
            ep.checked_sub(8)
        } else {
            (ep < 56).then_some(ep + 8)
        };
        if let Some(cs) = cap_sq {
            if board.mailbox[ep as usize].is_none()
                && board.mailbox[cs as usize] == Some(Piece::new(them, PieceKind::Pawn))
            {
                let mut ep_froms = atk.pawn_attacks(them, ep) & pawns;
                while ep_froms != 0 {
                    let from = pop_lsb(&mut ep_froms);
                    list.push(Move::new(from, ep, FLAG_EP_CAPTURE));
                }
            }
        }
    }
    // 2. Knights
    let mut knights = board.pieces[base + 1];
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut caps = atk.knight_attacks(from) & enemy;
        while caps != 0 {
            list.push(Move::new(from, pop_lsb(&mut caps), FLAG_CAPTURE));
        }
    }
    // 3. Bishops
    let mut bishops = board.pieces[base + 2];
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let mut caps = atk.bishop_attacks(from, occ) & enemy;
        while caps != 0 {
            list.push(Move::new(from, pop_lsb(&mut caps), FLAG_CAPTURE));
        }
    }
    // 4. Rooks
    let mut rooks = board.pieces[base + 3];
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let mut caps = atk.rook_attacks(from, occ) & enemy;
        while caps != 0 {
            list.push(Move::new(from, pop_lsb(&mut caps), FLAG_CAPTURE));
        }
    }
    // 5. Queens
    let mut queens = board.pieces[base + 4];
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let mut caps = atk.queen_attacks(from, occ) & enemy;
        while caps != 0 {
            list.push(Move::new(from, pop_lsb(&mut caps), FLAG_CAPTURE));
        }
    }
    // 6. King
    let king_bb = board.pieces[base + 5];
    if king_bb != 0 {
        let from = king_bb.trailing_zeros() as u8;
        let mut caps = atk.king_attacks(from) & enemy;
        while caps != 0 {
            list.push(Move::new(from, pop_lsb(&mut caps), FLAG_CAPTURE));
        }
    }
}
/// Appends strictly quiet (non-capture, non-promotion) pseudo-legal moves, including castling,
/// to `list` without clearing it (used by lazy MovePicker to place quiets right after `bad_noisy`).
pub fn generate_quiets_append(board: &Board, list: &mut MoveList) {
    let atk = attacks();
    let us = board.side;
    let occ = board.occ_all;
    let empty = !occ;
    let base = us.index() * 6;
    // 1. Pawns (single & double non-promo pushes only)
    let pawns = board.pieces[base];
    if us == Color::White {
        let non_promo = pawns & !RANK_7;
        let mut s1 = (non_promo << 8) & empty;
        let mut s2 = ((s1 & RANK_3) << 8) & empty;
        while s1 != 0 {
            let to = pop_lsb(&mut s1);
            list.push(Move::new(to - 8, to, FLAG_QUIET));
        }
        while s2 != 0 {
            let to = pop_lsb(&mut s2);
            list.push(Move::new(to - 16, to, FLAG_DOUBLE_PAWN));
        }
    } else {
        let non_promo = pawns & !RANK_2;
        let mut s1 = (non_promo >> 8) & empty;
        let mut s2 = ((s1 & RANK_6) >> 8) & empty;
        while s1 != 0 {
            let to = pop_lsb(&mut s1);
            list.push(Move::new(to + 8, to, FLAG_QUIET));
        }
        while s2 != 0 {
            let to = pop_lsb(&mut s2);
            list.push(Move::new(to + 16, to, FLAG_DOUBLE_PAWN));
        }
    }
    // 2. Knights
    let mut knights = board.pieces[base + 1];
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut quiets = atk.knight_attacks(from) & empty;
        while quiets != 0 {
            list.push(Move::new(from, pop_lsb(&mut quiets), FLAG_QUIET));
        }
    }
    // 3. Bishops
    let mut bishops = board.pieces[base + 2];
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let mut quiets = atk.bishop_attacks(from, occ) & empty;
        while quiets != 0 {
            list.push(Move::new(from, pop_lsb(&mut quiets), FLAG_QUIET));
        }
    }
    // 4. Rooks
    let mut rooks = board.pieces[base + 3];
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let mut quiets = atk.rook_attacks(from, occ) & empty;
        while quiets != 0 {
            list.push(Move::new(from, pop_lsb(&mut quiets), FLAG_QUIET));
        }
    }
    // 5. Queens
    let mut queens = board.pieces[base + 4];
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let mut quiets = atk.queen_attacks(from, occ) & empty;
        while quiets != 0 {
            list.push(Move::new(from, pop_lsb(&mut quiets), FLAG_QUIET));
        }
    }
    // 6. King + Castling
    let king_bb = board.pieces[base + 5];
    if king_bb != 0 {
        let from = king_bb.trailing_zeros() as u8;
        let mut quiets = atk.king_attacks(from) & empty;
        while quiets != 0 {
            list.push(Move::new(from, pop_lsb(&mut quiets), FLAG_QUIET));
        }
        if us == Color::White {
            let mut e_sq_safe: Option<bool> = None;
            if (board.castling & CASTLE_WK) != 0
                && (occ & ((1u64 << 5) | (1u64 << 6))) == 0
                && *e_sq_safe.get_or_insert_with(|| !board.is_square_attacked(4, Color::Black))
                && !board.is_square_attacked(5, Color::Black)
                && !board.is_square_attacked(6, Color::Black)
            {
                list.push(Move::new(4, 6, FLAG_KING_CASTLE));
            }
            if (board.castling & CASTLE_WQ) != 0
                && (occ & ((1u64 << 1) | (1u64 << 2) | (1u64 << 3))) == 0
                && *e_sq_safe.get_or_insert_with(|| !board.is_square_attacked(4, Color::Black))
                && !board.is_square_attacked(3, Color::Black)
                && !board.is_square_attacked(2, Color::Black)
            {
                list.push(Move::new(4, 2, FLAG_QUEEN_CASTLE));
            }
        } else {
            let mut e_sq_safe: Option<bool> = None;
            if (board.castling & CASTLE_BK) != 0
                && (occ & ((1u64 << 61) | (1u64 << 62))) == 0
                && *e_sq_safe.get_or_insert_with(|| !board.is_square_attacked(60, Color::White))
                && !board.is_square_attacked(61, Color::White)
                && !board.is_square_attacked(62, Color::White)
            {
                list.push(Move::new(60, 62, FLAG_KING_CASTLE));
            }
            if (board.castling & CASTLE_BQ) != 0
                && (occ & ((1u64 << 57) | (1u64 << 58) | (1u64 << 59))) == 0
                && *e_sq_safe.get_or_insert_with(|| !board.is_square_attacked(60, Color::White))
                && !board.is_square_attacked(59, Color::White)
                && !board.is_square_attacked(58, Color::White)
            {
                list.push(Move::new(60, 58, FLAG_QUEEN_CASTLE));
            }
        }
    }
}
/// Generates strictly quiet (non-capture, non-promotion) pseudo-legal moves, clearing `list` first.
#[inline]
pub fn generate_quiets(board: &Board, list: &mut MoveList) {
    list.clear();
    generate_quiets_append(board, list);
}
/// Generates pseudo-legal check evasions using `board.checkers(us)`.
/// Double checks emit king moves only; single checks restrict non-king moves to
/// capturing the checker or blocking along `between[ksq][checker_sq]` (handling both
/// EP-captures-checking-pawn and EP-blocks-discovered-slider-check).
pub fn generate_evasions(board: &Board, list: &mut MoveList) {
    list.clear();
    let us = board.side;
    let them = us.flip();
    let base = us.index() * 6;
    let king_bb = board.pieces[base + 5];
    if king_bb == 0 {
        return;
    }
    let checkers = board.checkers(us);
    if checkers == 0 {
        debug_assert!(false, "generate_evasions called when not in check");
        generate_pseudo_legal(board, list);
        return;
    }

    let atk = attacks();
    let own = board.occ_color[us.index()];
    let enemy = board.occ_color[them.index()];
    let occ = board.occ_all;
    let empty = !occ;
    let ksq = king_bb.trailing_zeros() as u8;

    // King evasions (never castling)
    let k_targets = atk.king_attacks(ksq) & !own;
    let mut k_caps = k_targets & enemy;
    let mut k_quiets = k_targets & empty;
    while k_caps != 0 {
        list.push(Move::new(ksq, pop_lsb(&mut k_caps), FLAG_CAPTURE));
    }
    while k_quiets != 0 {
        list.push(Move::new(ksq, pop_lsb(&mut k_quiets), FLAG_QUIET));
    }

    // Double check: only king moves can evade
    if (checkers & checkers.wrapping_sub(1)) != 0 {
        return;
    }

    // Single check
    let checker_sq = checkers.trailing_zeros() as u8;
    let capture_mask = checkers;
    let block_mask = atk.between[ksq as usize][checker_sq as usize];
    let allow_blocks = block_mask != 0;

    // Pawns
    let pawns = board.pieces[base];
    if us == Color::White {
        let non_promo = pawns & !RANK_7;
        let promo = pawns & RANK_7;
        let mut cap_l = ((non_promo & NOT_FILE_A) << 7) & capture_mask;
        while cap_l != 0 {
            let to = pop_lsb(&mut cap_l);
            list.push(Move::new(to - 7, to, FLAG_CAPTURE));
        }
        let mut cap_r = ((non_promo & NOT_FILE_H) << 9) & capture_mask;
        while cap_r != 0 {
            let to = pop_lsb(&mut cap_r);
            list.push(Move::new(to - 9, to, FLAG_CAPTURE));
        }
        if promo != 0 {
            let mut p_cap_l = ((promo & NOT_FILE_A) << 7) & capture_mask;
            while p_cap_l != 0 {
                let to = pop_lsb(&mut p_cap_l);
                push_promotions(list, to - 7, to, true, false);
            }
            let mut p_cap_r = ((promo & NOT_FILE_H) << 9) & capture_mask;
            while p_cap_r != 0 {
                let to = pop_lsb(&mut p_cap_r);
                push_promotions(list, to - 9, to, true, false);
            }
        }
        if allow_blocks {
            let s1_all = (non_promo << 8) & empty;
            let mut s1 = s1_all & block_mask;
            let mut s2 = (((s1_all & RANK_3) << 8) & empty) & block_mask;
            while s1 != 0 {
                let to = pop_lsb(&mut s1);
                list.push(Move::new(to - 8, to, FLAG_QUIET));
            }
            while s2 != 0 {
                let to = pop_lsb(&mut s2);
                list.push(Move::new(to - 16, to, FLAG_DOUBLE_PAWN));
            }
            if promo != 0 {
                let mut p_push = ((promo << 8) & empty) & block_mask;
                while p_push != 0 {
                    let to = pop_lsb(&mut p_push);
                    push_promotions(list, to - 8, to, false, false);
                }
            }
        }
    } else {
        let non_promo = pawns & !RANK_2;
        let promo = pawns & RANK_2;
        let mut cap_l = ((non_promo & NOT_FILE_A) >> 9) & capture_mask;
        while cap_l != 0 {
            let to = pop_lsb(&mut cap_l);
            list.push(Move::new(to + 9, to, FLAG_CAPTURE));
        }
        let mut cap_r = ((non_promo & NOT_FILE_H) >> 7) & capture_mask;
        while cap_r != 0 {
            let to = pop_lsb(&mut cap_r);
            list.push(Move::new(to + 7, to, FLAG_CAPTURE));
        }
        if promo != 0 {
            let mut p_cap_l = ((promo & NOT_FILE_A) >> 9) & capture_mask;
            while p_cap_l != 0 {
                let to = pop_lsb(&mut p_cap_l);
                push_promotions(list, to + 9, to, true, false);
            }
            let mut p_cap_r = ((promo & NOT_FILE_H) >> 7) & capture_mask;
            while p_cap_r != 0 {
                let to = pop_lsb(&mut p_cap_r);
                push_promotions(list, to + 7, to, true, false);
            }
        }
        if allow_blocks {
            let s1_all = (non_promo >> 8) & empty;
            let mut s1 = s1_all & block_mask;
            let mut s2 = (((s1_all & RANK_6) >> 8) & empty) & block_mask;
            while s1 != 0 {
                let to = pop_lsb(&mut s1);
                list.push(Move::new(to + 8, to, FLAG_QUIET));
            }
            while s2 != 0 {
                let to = pop_lsb(&mut s2);
                list.push(Move::new(to + 16, to, FLAG_DOUBLE_PAWN));
            }
            if promo != 0 {
                let mut p_push = ((promo >> 8) & empty) & block_mask;
                while p_push != 0 {
                    let to = pop_lsb(&mut p_push);
                    push_promotions(list, to + 8, to, false, false);
                }
            }
        }
    }

    // En passant evasion: either captures checking pawn OR lands on block_mask to block slider check
    if let Some(ep) = board.ep_sq {
        let valid_ep = (us == Color::White && ep >= 8) || (us == Color::Black && ep < 56);
        if valid_ep {
            let cap_sq = if us == Color::White { ep - 8 } else { ep + 8 };
            if board.mailbox[ep as usize].is_none()
                && board.mailbox[cap_sq as usize] == Some(Piece::new(them, PieceKind::Pawn))
                && (cap_sq == checker_sq || (sq_bb(ep) & block_mask) != 0)
            {
                let mut ep_froms = atk.pawn_attacks(them, ep) & pawns;
                while ep_froms != 0 {
                    let from = pop_lsb(&mut ep_froms);
                    list.push(Move::new(from, ep, FLAG_EP_CAPTURE));
                }
            }
        }
    }

    // Knights
    let mut knights = board.pieces[base + 1];
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let t = atk.knight_attacks(from);
        if (t & capture_mask) != 0 {
            list.push(Move::new(from, checker_sq, FLAG_CAPTURE));
        }
        if allow_blocks {
            let mut blocks = t & block_mask;
            while blocks != 0 {
                list.push(Move::new(from, pop_lsb(&mut blocks), FLAG_QUIET));
            }
        }
    }
    // Bishops
    let mut bishops = board.pieces[base + 2];
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let t = atk.bishop_attacks(from, occ);
        if (t & capture_mask) != 0 {
            list.push(Move::new(from, checker_sq, FLAG_CAPTURE));
        }
        if allow_blocks {
            let mut blocks = t & block_mask;
            while blocks != 0 {
                list.push(Move::new(from, pop_lsb(&mut blocks), FLAG_QUIET));
            }
        }
    }
    // Rooks
    let mut rooks = board.pieces[base + 3];
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let t = atk.rook_attacks(from, occ);
        if (t & capture_mask) != 0 {
            list.push(Move::new(from, checker_sq, FLAG_CAPTURE));
        }
        if allow_blocks {
            let mut blocks = t & block_mask;
            while blocks != 0 {
                list.push(Move::new(from, pop_lsb(&mut blocks), FLAG_QUIET));
            }
        }
    }
    // Queens
    let mut queens = board.pieces[base + 4];
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let t = atk.queen_attacks(from, occ);
        if (t & capture_mask) != 0 {
            list.push(Move::new(from, checker_sq, FLAG_CAPTURE));
        }
        if allow_blocks {
            let mut blocks = t & block_mask;
            while blocks != 0 {
                list.push(Move::new(from, pop_lsb(&mut blocks), FLAG_QUIET));
            }
        }
    }
}
/// O(1) pseudo-legality validator for cached moves (TT, killers, countermove).
pub fn is_pseudo_legal(board: &Board, mv: Move) -> bool {
    if mv.is_none() {
        return false;
    }
    let from = mv.from_sq();
    let to = mv.to_sq();
    let Some(piece) = board.mailbox[from as usize] else {
        return false;
    };
    let us = board.side;
    if piece.color != us {
        return false;
    }
    let them = us.flip();
    let target = board.mailbox[to as usize];
    if let Some(tp) = target {
        if tp.color == us || tp.kind == PieceKind::King {
            return false;
        }
    }

    let flags = mv.flags();
    let occ = board.occ_all;
    if flags == FLAG_KING_CASTLE || flags == FLAG_QUEEN_CASTLE {
        if piece.kind != PieceKind::King {
            return false;
        }
        return match (us, flags, from, to) {
            (Color::White, FLAG_KING_CASTLE, 4, 6) => {
                (board.castling & CASTLE_WK) != 0
                    && (occ & ((1u64 << 5) | (1u64 << 6))) == 0
                    && !board.is_square_attacked(4, Color::Black)
                    && !board.is_square_attacked(5, Color::Black)
                    && !board.is_square_attacked(6, Color::Black)
            }
            (Color::White, FLAG_QUEEN_CASTLE, 4, 2) => {
                (board.castling & CASTLE_WQ) != 0
                    && (occ & ((1u64 << 1) | (1u64 << 2) | (1u64 << 3))) == 0
                    && !board.is_square_attacked(4, Color::Black)
                    && !board.is_square_attacked(3, Color::Black)
                    && !board.is_square_attacked(2, Color::Black)
            }
            (Color::Black, FLAG_KING_CASTLE, 60, 62) => {
                (board.castling & CASTLE_BK) != 0
                    && (occ & ((1u64 << 61) | (1u64 << 62))) == 0
                    && !board.is_square_attacked(60, Color::White)
                    && !board.is_square_attacked(61, Color::White)
                    && !board.is_square_attacked(62, Color::White)
            }
            (Color::Black, FLAG_QUEEN_CASTLE, 60, 58) => {
                (board.castling & CASTLE_BQ) != 0
                    && (occ & ((1u64 << 57) | (1u64 << 58) | (1u64 << 59))) == 0
                    && !board.is_square_attacked(60, Color::White)
                    && !board.is_square_attacked(59, Color::White)
                    && !board.is_square_attacked(58, Color::White)
            }
            _ => false,
        };
    }

    let atk = attacks();
    let to_bb = sq_bb(to);

    if piece.kind == PieceKind::Pawn {
        let r_from = sq_rank(from);
        let r_to = sq_rank(to);
        return match flags {
            FLAG_QUIET => {
                target.is_none()
                    && r_to != 0
                    && r_to != 7
                    && if us == Color::White {
                        from < 56 && to == from + 8
                    } else {
                        from >= 8 && to == from - 8
                    }
            }
            FLAG_DOUBLE_PAWN => {
                target.is_none()
                    && if us == Color::White {
                        r_from == 1
                            && to == from + 16
                            && board.mailbox[(from + 8) as usize].is_none()
                    } else {
                        r_from == 6
                            && to == from - 16
                            && board.mailbox[(from - 8) as usize].is_none()
                    }
            }
            FLAG_CAPTURE => {
                target.is_some()
                    && r_to != 0
                    && r_to != 7
                    && (atk.pawn_attacks(us, from) & to_bb) != 0
            }
            FLAG_EP_CAPTURE => {
                target.is_none()
                    && board.ep_sq == Some(to)
                    && (atk.pawn_attacks(us, from) & to_bb) != 0
                    && if us == Color::White {
                        r_to == 5
                            && board.mailbox[(to - 8) as usize]
                                == Some(Piece::new(them, PieceKind::Pawn))
                    } else {
                        r_to == 2
                            && board.mailbox[(to + 8) as usize]
                                == Some(Piece::new(them, PieceKind::Pawn))
                    }
            }
            FLAG_PROMO_N..=FLAG_PROMO_Q => {
                target.is_none()
                    && if us == Color::White {
                        r_from == 6 && to == from + 8
                    } else {
                        r_from == 1 && to == from - 8
                    }
            }
            FLAG_PROMO_CAP_N..=FLAG_PROMO_CAP_Q => {
                target.is_some()
                    && (atk.pawn_attacks(us, from) & to_bb) != 0
                    && if us == Color::White {
                        r_from == 6
                    } else {
                        r_from == 1
                    }
            }
            _ => false,
        };
    }

    match flags {
        FLAG_QUIET => {
            if target.is_some() {
                return false;
            }
        }
        FLAG_CAPTURE => {
            if target.is_none() {
                return false;
            }
        }
        _ => return false,
    }

    let reach = match piece.kind {
        PieceKind::Knight => atk.knight_attacks(from),
        PieceKind::Bishop => atk.bishop_attacks(from, occ),
        PieceKind::Rook => atk.rook_attacks(from, occ),
        PieceKind::Queen => atk.queen_attacks(from, occ),
        PieceKind::King => atk.king_attacks(from),
        PieceKind::Pawn => 0,
    };
    (reach & to_bb) != 0
}

/// Short-circuit on the first legal move. Only one promotion is needed for
/// king safety because the resulting occupancy is identical for all four.
pub fn has_legal_move(board: &mut Board) -> bool {
    let us = board.side;
    let atk = attacks();
    let own = board.occ_color[us.index()];
    let enemy = board.occ_color[us.flip().index()];
    let occ = board.occ_all;
    let king = board.king_sq(us);
    let mut exits = atk.king_attacks(king) & !own;
    while exits != 0 {
        let to = pop_lsb(&mut exits);
        // A captured piece on the destination cannot attack its own square.
        if !board.is_square_attacked_with_occ(to, us.flip(), occ ^ sq_bb(king)) {
            return true;
        }
    }
    let legal = |b: &mut Board, mv: Move| {
        b.make_move(mv);
        let ok = !b.in_check(us);
        b.unmake_move_fast();
        ok
    };
    for kind in [
        PieceKind::Pawn,
        PieceKind::Knight,
        PieceKind::Bishop,
        PieceKind::Rook,
        PieceKind::Queen,
    ] {
        let mut pieces = board.piece_bb(us, kind);
        while pieces != 0 {
            let from = pop_lsb(&mut pieces);
            let mut targets = match kind {
                PieceKind::King => atk.king_attacks(from),
                PieceKind::Knight => atk.knight_attacks(from),
                PieceKind::Bishop => atk.bishop_attacks(from, occ),
                PieceKind::Rook => atk.rook_attacks(from, occ),
                PieceKind::Queen => atk.queen_attacks(from, occ),
                PieceKind::Pawn => {
                    let step = if us == Color::White { 8 } else { -8 };
                    let to = (from as i16 + step) as u8;
                    let mut moves =
                        atk.pawn_attacks(us, from) & (enemy | board.ep_sq.map_or(0, sq_bb));
                    if to < 64 && occ & sq_bb(to) == 0 {
                        moves |= sq_bb(to);
                        if sq_rank(from) == if us == Color::White { 1 } else { 6 } {
                            moves |= sq_bb((to as i16 + step) as u8) & !occ;
                        }
                    }
                    moves
                }
            } & !own;
            while targets != 0 {
                let to = pop_lsb(&mut targets);
                let capture = enemy & sq_bb(to) != 0;
                let flag = if kind == PieceKind::Pawn && sq_bb(to) & (RANK_1 | RANK_8) != 0 {
                    if capture {
                        FLAG_PROMO_CAP_Q
                    } else {
                        FLAG_PROMO_Q
                    }
                } else if kind == PieceKind::Pawn && Some(to) == board.ep_sq {
                    FLAG_EP_CAPTURE
                } else if kind == PieceKind::Pawn && from.abs_diff(to) == 16 {
                    FLAG_DOUBLE_PAWN
                } else if capture {
                    FLAG_CAPTURE
                } else {
                    FLAG_QUIET
                };
                if legal(board, Move::new(from, to, flag)) {
                    return true;
                }
            }
        }
    }
    let king = if us == Color::White { 4 } else { 60 };
    board.castling != 0
        && (is_pseudo_legal(board, Move::new(king, king + 2, FLAG_KING_CASTLE))
            || is_pseudo_legal(board, Move::new(king, king - 2, FLAG_QUEEN_CASTLE)))
}
/// Generates strictly legal moves into `list`.
pub fn generate_legal(board: &mut Board, list: &mut MoveList) {
    let mut pseudo = MoveList::new();
    generate_pseudo_legal(board, &mut pseudo);
    list.clear();
    let us = board.side;
    for i in 0..pseudo.len() {
        let mv = pseudo[i];
        board.make_move(mv);
        let legal = !board.in_check(us);
        board.unmake_move_fast();
        if legal {
            list.push(mv);
        }
    }
}
pub fn legal_moves_from(board: &mut Board, from: u8) -> Vec<Move> {
    let mut list = MoveList::new();
    generate_legal(board, &mut list);
    list.iter().copied().filter(|m| m.from_sq() == from).collect()
}
pub fn find_legal_move(
    board: &mut Board,
    from: u8,
    to: u8,
    promo: Option<PieceKind>,
) -> Option<Move> {
    let mut list = MoveList::new();
    generate_legal(board, &mut list);
    for &mv in list.as_slice() {
        if mv.from_sq() == from && mv.to_sq() == to {
            if mv.is_promotion() {
                let want = promo.unwrap_or(PieceKind::Queen);
                if mv.promotion_piece() == Some(want) {
                    return Some(mv);
                }
            } else {
                return Some(mv);
            }
        }
    }
    None
}
pub fn find_legal_move_uci(board: &mut Board, uci: &str) -> Option<Move> {
    if !uci.is_ascii() || uci.len() < 4 || uci.len() > 5 {
        return None;
    }
    let from = str_to_sq(&uci[0..2])?;
    let to = str_to_sq(&uci[2..4])?;
    let promo = match uci.as_bytes().get(4).map(u8::to_ascii_lowercase) {
        None => None,
        Some(b'q') => Some(PieceKind::Queen),
        Some(b'r') => Some(PieceKind::Rook),
        Some(b'b') => Some(PieceKind::Bishop),
        Some(b'n') => Some(PieceKind::Knight),
        _ => return None,
    };
    find_legal_move(board, from, to, promo).filter(|m| m.promotion_piece() == promo)
}
/// Perft node counter for move generator verification.
pub fn perft(board: &mut Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = MoveList::new();
    generate_legal(board, &mut list);
    if depth == 1 {
        return list.len() as u64;
    }
    let mut nodes = 0u64;
    for i in 0..list.len() {
        board.make_move(list[i]);
        nodes += perft(board, depth - 1);
        board.unmake_move_fast();
    }
    nodes
}
pub fn perft_divide(board: &mut Board, depth: u32) -> Vec<(Move, u64)> {
    let mut list = MoveList::new();
    generate_legal(board, &mut list);
    let mut out = Vec::with_capacity(list.len());
    for i in 0..list.len() {
        let mv = list[i];
        board.make_move(mv);
        let cnt = if depth <= 1 { 1 } else { perft(board, depth - 1) };
        board.unmake_move_fast();
        out.push((mv, cnt));
    }
    out
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::chess::board::STARTPOS_FEN;
    #[test]
    fn test_perft_startpos() {
        let mut board = Board::startpos();
        assert_eq!(perft(&mut board, 1), 20);
        assert_eq!(perft(&mut board, 2), 400);
        assert_eq!(perft(&mut board, 3), 8_902);
        assert_eq!(perft(&mut board, 4), 197_281);
        assert_eq!(perft(&mut board, 5), 4_865_609);
    }
    #[test]
    fn test_perft_kiwipete() {
        let mut board = Board::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        assert_eq!(perft(&mut board, 1), 48);
        assert_eq!(perft(&mut board, 2), 2_039);
        assert_eq!(perft(&mut board, 3), 97_862);
        assert_eq!(perft(&mut board, 4), 4_085_603);
    }
    #[test]
    fn test_perft_ep_discovered_check_and_promotions() {
        // Position 3: En passant horizontal pin / discovered check
        let mut pos3 = Board::from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1").unwrap();
        assert_eq!(perft(&mut pos3, 1), 14);
        assert_eq!(perft(&mut pos3, 2), 191);
        assert_eq!(perft(&mut pos3, 3), 2_812);
        assert_eq!(perft(&mut pos3, 4), 43_238);
        // Position 5: Promotions + castling through check
        let mut pos5 =
            Board::from_fen("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8").unwrap();
        assert_eq!(perft(&mut pos5, 1), 44);
        assert_eq!(perft(&mut pos5, 2), 1_486);
        assert_eq!(perft(&mut pos5, 3), 62_379);
    }
    #[test]
    fn test_staged_movegen_matches_pseudo_and_legal() {
        use std::collections::HashSet;

        let to_set = |list: &MoveList| -> HashSet<u16> {
            let mut s = HashSet::with_capacity(list.len());
            for &m in list.as_slice() {
                assert!(s.insert(m.0), "duplicate move {} in movelist", m.to_uci());
            }
            s
        };

        // Non-check FENs: noisy ∪ quiets == pseudo_legal and disjoint
        let quiet_fens = [
            STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        ];
        for fen in quiet_fens {
            let b = Board::from_fen(fen).unwrap();
            assert!(!b.in_check(b.side));
            let mut pseudo = MoveList::new();
            let mut noisy = MoveList::new();
            let mut quiets = MoveList::new();
            generate_pseudo_legal(&b, &mut pseudo);
            generate_noisy(&b, &mut noisy);
            generate_quiets(&b, &mut quiets);
            let ps = to_set(&pseudo);
            let ns = to_set(&noisy);
            let qs = to_set(&quiets);
            assert!(ns.is_disjoint(&qs), "noisy/quiets overlap on {}", fen);
            let union: HashSet<u16> = ns.union(&qs).copied().collect();
            assert_eq!(union, ps, "staged union mismatch on {}", fen);
        }

        // Check FENs: double check, single slider check, EP captures checker, EP blocks discovered slider check
        let mut ep_cap_checker = Board::from_fen("4k3/3p4/8/4P3/2K5/8/8/8 b - - 0 1").unwrap();
        let d7d5 = find_legal_move_uci(&mut ep_cap_checker, "d7d5").unwrap();
        ep_cap_checker.make_move(d7d5);
        assert!(ep_cap_checker.in_check(Color::White));

        // Synthetic EP-blocks-slider-check evasion test: Bd8 checks Kh4 along d8-e7-f6-g5-h4,
        // and ep_sq = f6 lets White's e5 pawn play e5f6 (EP) to interpose on f6.
        let ep_block_slider = Board::from_fen("3b2k1/8/8/4Pp2/7K/8/8/8 w - f6 0 1").unwrap();
        assert!(ep_block_slider.in_check(Color::White));

        let mut check_boards = vec![
            Board::from_fen("4k3/8/5N2/8/8/8/8/4R1K1 b - - 0 1").unwrap(), // double check
            Board::from_fen("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1").unwrap(),  // orthogonal check
            Board::from_fen("4k3/4R3/8/8/8/8/8/4K3 b - - 0 1").unwrap(),  // adjacent rank check
            ep_cap_checker,
            ep_block_slider,
        ];
        for b in &check_boards {
            assert!(b.in_check(b.side));
        }

        let mut ep_cap_found = false;
        let mut ep_block_found = false;
        for b in &mut check_boards {
            let mut ev = MoveList::new();
            let mut leg = MoveList::new();
            generate_evasions(b, &mut ev);
            generate_legal(b, &mut leg);
            let ev_set = to_set(&ev);
            let leg_set = to_set(&leg);

            let us = b.side;
            let mut ev_legal = HashSet::new();
            for &m in ev.as_slice() {
                b.make_move(m);
                let ok = !b.in_check(us);
                b.unmake_move();
                if ok {
                    ev_legal.insert(m.0);
                    if m.to_uci() == "e5d6" && m.is_ep() {
                        ep_cap_found = true;
                    }
                    if m.to_uci() == "e5f6" && m.is_ep() {
                        ep_block_found = true;
                    }
                }
            }
            assert_eq!(ev_legal, leg_set, "evasion mismatch on {}", b.to_fen());
            assert!(leg_set.is_subset(&ev_set));
        }
        assert!(ep_cap_found, "missing EP-captures-checking-pawn evasion");
        assert!(ep_block_found, "missing EP-blocks-discovered-slider-check evasion");
    }
    #[test]
    fn test_is_pseudo_legal_exhaustive_and_negative() {
        let fens = [
            STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        ];
        for fen in fens {
            let b = Board::from_fen(fen).unwrap();
            let mut pseudo = MoveList::new();
            generate_pseudo_legal(&b, &mut pseudo);
            for &m in pseudo.as_slice() {
                assert!(is_pseudo_legal(&b, m), "valid move {} rejected on {}", m.to_uci(), fen);
            }
        }

        let start = Board::startpos();
        // Move::NONE, wrong side, own-piece capture, double push blocked, pawn non-pawn flag
        assert!(!is_pseudo_legal(&start, Move::NONE));
        assert!(!is_pseudo_legal(&start, Move::new(str_to_sq("e7").unwrap(), str_to_sq("e5").unwrap(), FLAG_DOUBLE_PAWN)));
        assert!(!is_pseudo_legal(&start, Move::new(str_to_sq("g1").unwrap(), str_to_sq("e2").unwrap(), FLAG_CAPTURE)));
        assert!(!is_pseudo_legal(&start, Move::new(str_to_sq("a1").unwrap(), str_to_sq("a5").unwrap(), FLAG_QUIET))); // blocked slider
        assert!(!is_pseudo_legal(&start, Move::new(str_to_sq("g1").unwrap(), str_to_sq("f3").unwrap(), FLAG_PROMO_Q)));
        assert!(!is_pseudo_legal(&start, Move::new(str_to_sq("g1").unwrap(), str_to_sq("f3").unwrap(), FLAG_EP_CAPTURE)));
        assert!(!is_pseudo_legal(&start, Move::new(str_to_sq("g1").unwrap(), str_to_sq("f3").unwrap(), FLAG_DOUBLE_PAWN)));
        // Missing castling right
        assert!(!is_pseudo_legal(&start, Move::new(4, 6, FLAG_KING_CASTLE)));
        // Stale EP
        assert!(!is_pseudo_legal(&start, Move::new(str_to_sq("e2").unwrap(), str_to_sq("f3").unwrap(), FLAG_EP_CAPTURE)));
        // Double push blocked mid-square
        let blocked_dp = Board::from_fen("4k3/8/8/8/8/4n3/4P3/4K3 w - - 0 1").unwrap();
        assert!(!is_pseudo_legal(&blocked_dp, Move::new(str_to_sq("e2").unwrap(), str_to_sq("e4").unwrap(), FLAG_DOUBLE_PAWN)));
        // Castle through check
        let castle_chk = Board::from_fen("4k3/8/8/8/8/8/5r2/4K2R w K - 0 1").unwrap();
        assert!(!is_pseudo_legal(&castle_chk, Move::new(4, 6, FLAG_KING_CASTLE)));
        // King capture (blocked/unaligned rejected by King target check)
        let kcap = Board::from_fen("4k3/8/8/8/8/8/8/4K2Q w - - 0 1").unwrap();
        assert!(!is_pseudo_legal(&kcap, Move::new(str_to_sq("h1").unwrap(), str_to_sq("e8").unwrap(), FLAG_CAPTURE)));
        // Pawn to rank 8 without promo flag, quiet promo onto occupied, capture promo onto empty
        let promo_b = Board::from_fen("2k3n1/5P2/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert!(!is_pseudo_legal(&promo_b, Move::new(str_to_sq("f7").unwrap(), str_to_sq("f8").unwrap(), FLAG_QUIET)));
        assert!(!is_pseudo_legal(&promo_b, Move::new(str_to_sq("f7").unwrap(), str_to_sq("g8").unwrap(), FLAG_CAPTURE)));
        assert!(!is_pseudo_legal(&promo_b, Move::new(str_to_sq("f7").unwrap(), str_to_sq("e8").unwrap(), FLAG_PROMO_CAP_Q))); // empty target
        let promo_blk = Board::from_fen("2k2r2/5P2/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert!(!is_pseudo_legal(&promo_blk, Move::new(str_to_sq("f7").unwrap(), str_to_sq("f8").unwrap(), FLAG_PROMO_Q))); // occupied target
    }
    #[test]
    fn oversized_custom_position_keeps_all_moves() {
        let mut b =
            Board::from_fen("QQQQQQnk/Q5nn/Q6Q/Q6Q/Q6Q/Q6Q/Q6Q/QQQQQQQK w - - 0 1").unwrap();
        let mut pseudo = MoveList::new();
        generate_pseudo_legal(&b, &mut pseudo);
        assert!(pseudo.len() > 256);

        let mut legal = MoveList::new();
        generate_legal(&mut b, &mut legal);
        assert_eq!(legal.len(), pseudo.len());
    }
    #[test]
    fn test_find_legal_move_uci_non_ascii_safe() {
        let mut b = Board::startpos();
        assert_eq!(find_legal_move_uci(&mut b, "aéa"), None);
    }

    #[test]
    fn movelist_enforces_initialized_prefix() {
        use std::panic::catch_unwind;
        assert!(catch_unwind(|| MoveList::new()[0]).is_err());
        assert!(catch_unwind(|| MoveList::new()[0] = Move::NONE).is_err());
        assert!(catch_unwind(|| {
            let mut list = MoveList::new();
            list.push(Move::NONE);
            list.swap(0, 1);
        })
        .is_err());
    }

    #[test]
    fn strict_uci_coordinate_suffixes() {
        let mut b = Board::startpos();
        for m in ["e2e4z", "e2e4q"] {
            assert!(find_legal_move_uci(&mut b, m).is_none());
        }
        let mut b = Board::from_fen("7k/P7/8/8/8/8/8/K7 w - - 0 1").unwrap();
        for m in ["a7a8", "a7a8z", "a7a8k"] {
            assert!(find_legal_move_uci(&mut b, m).is_none());
        }
        assert_eq!(
            find_legal_move_uci(&mut b, "a7a8N").unwrap().to_uci(),
            "a7a8n"
        );
    }

    #[test]
    fn legal_move_existence_matches_generation() {
        let mut rng = SplitMix64::new(7331);
        for _ in 0..16 {
            let mut board = Board::startpos();
            for _ in 0..90 {
                let mut legal = MoveList::new();
                generate_legal(&mut board, &mut legal);
                let old = board.hash;
                assert_eq!(has_legal_move(&mut board), !legal.is_empty());
                assert_eq!(board.hash, old);
                if legal.is_empty() {
                    break;
                }
                board.make_move(legal[rng.next_u64() as usize % legal.len()]);
            }
        }
    }
}
