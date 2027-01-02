//! Resolve tactical exchanges at the horizon. In check, search evasions.
//! Outside check, establish mobility before using the static stand-pat score.
use super::*;

impl Worker {
    // Only valid outside check. An unpinned pawn push proves mobility
    // without generating moves in most middlegames.
    #[inline]
    pub(super) fn stalemated_outside_check(&mut self) -> bool {
        !has_free_push(&self.board) && !has_legal_move(&mut self.board)
    }

    // Quiescence search with TT probe/store, delta pruning, and SEE pruning.

    pub(super) fn quiescence(&mut self, alpha: i32, beta: i32, ply: usize) -> i32 {
        if self.check_stop() {
            return 0;
        }
        if ply as u8 > self.seldepth {
            self.seldepth = ply as u8;
        }

        if self.board.is_fifty_move_rule() {
            return self.fifty_move_score(ply);
        }
        if self.board.is_insufficient_material() {
            return self.draw_score();
        }
        if self.board.is_repetition_with_ply(ply) {
            self.history_epoch = self.history_epoch.wrapping_add(1);
            return self.draw_score();
        }

        let entry_epoch = self.history_epoch;
        let draw = self.draw_score();
        if self.board.halfmove_clock >= 3 && self.board.has_game_cycle(ply) {
            self.history_epoch = self.history_epoch.wrapping_add(1);
            if draw >= beta {
                return draw;
            }
            let score = self.quiescence_entered(alpha.max(draw), beta, ply, entry_epoch, draw);
            return if self.aborted { 0 } else { score.max(draw) };
        }
        self.quiescence_entered(alpha, beta, ply, entry_epoch, -INF_SCORE)
    }

    // Both callers have already counted this node and checked terminal draws.
    pub(super) fn quiescence_entered(
        &mut self, mut alpha: i32, beta: i32, ply: usize, entry_epoch: u64, floor: i32,
    ) -> i32 {
        let in_check = self.board.in_check(self.board.side);
        if !in_check && self.stalemated_outside_check() {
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
                        entry_epoch,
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
                if stand_pat + cap_val + promo_gain + 250 <= alpha {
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

        best_score = best_score.max(floor);
        let flag = if best_score >= beta {
            TT_FLAG_LOWER
        } else {
            TT_FLAG_UPPER
        };
        let store_ev = if in_check { EVAL_NONE } else { raw_stand_pat };
        self.store_bound(entry_epoch, best_move, best_score, store_ev, 0, flag, tt_pv, ply as i32);

        best_score
    }
}

// Outside check a straight pawn push cannot expose the king unless its source
// shares a rank or diagonal with the king. A file blocker stays on the file.
#[inline(always)]
fn has_free_push(b: &Board) -> bool {
    let pawns = b.piece_bb(b.side, PieceKind::Pawn);
    let mobile = if b.side == Color::White {
        pawns & !(b.occ_all >> 8)
    } else {
        pawns & !(b.occ_all << 8)
    };
    mobile & FREE_PUSH[b.king_sq(b.side) as usize] != 0
}

const FREE_PUSH: [u64; 64] = {
    let mut masks = [0; 64];
    let mut k = 0usize;
    while k < 64 {
        let mut p = 0usize;
        while p < 64 {
            let ranks = (p / 8).abs_diff(k / 8);
            if ranks != 0 && ranks != (p % 8).abs_diff(k % 8) {
                masks[k] |= 1 << p;
            }
            p += 1;
        }
        k += 1;
    }
    masks
};
