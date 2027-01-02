//! Search one ordered root list at a given depth and aspiration window.
//! Track move scores and node shares for the next iteration and time control.
use super::*;

impl Worker {
    /// Searches a fixed ordered list of root moves at `depth` using aspiration window `(alpha, beta)`.
    /// Returns `(best_move, best_score)` and updates `root_moves` ordering + triangular PV table.
    pub(super) fn search_root_depth(
        &mut self,
        root_moves: &mut Vec<(Move, i32)>,
        depth: i32,
        mut alpha: i32,
        beta: i32,
        collect_all_scores: bool,
    ) -> (Move, i32) {
        let entry_epoch = self.history_epoch;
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
        self.store_bound(entry_epoch, best_move, best_score, raw_eval, depth, flag, true, 0);

        // Move best move to front for next iteration while preserving secondary order
        if let Some(pos) = root_moves.iter().position(|(m, _)| *m == best_move) {
            let best_item = root_moves.remove(pos);
            root_moves.insert(0, best_item);
        }

        (best_move, best_score)
    }

    pub(super) fn current_pv(&self, root: &Board, best_move: Move, max_len: usize) -> Vec<Move> {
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
pub fn scale_endgame_fortress(board: &Board, eval: i32) -> i32 {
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

            return if single_flank { eval / 3 } else { eval / 2 };
        }
    }

    eval
}

/// Extracts the Principal Variation by following Transposition Table best moves from `root`.
pub(super) fn extract_pv(root: &Board, tt: &TranspositionTable, first_move: Move, max_len: usize) -> Vec<Move> {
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

pub(super) fn choose_humanized_move(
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

pub(super) fn score_root_move_cpu(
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
