//! Recursive principal variation search with draw and mate bounds.
//! Full-depth verification and reduced probes share the worker's board and
//! history. Horizon nodes enter quiescence for tactical continuations.
use super::*;

impl Worker {
    // Principal variation search (negamax) parameterized on `NodeType`.

    pub(super) fn negamax<N: NodeType>(
        &mut self,
        depth: i32,
        mut alpha: i32,
        beta: i32,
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
        let cycle = self.board.halfmove_clock >= 3
            && self.stack[ply].excluded_move.is_none()
            && self.board.has_game_cycle(ply);
        if cycle {
            self.history_epoch = self.history_epoch.wrapping_add(1);
            if draw >= beta {
                return draw;
            }
            alpha = alpha.max(draw);
        }
        // Keep the floor outside every exit, including TT hits, pruning and qsearch.
        let mut floor = if cycle { draw } else { -INF_SCORE };
        let mut ceiling = INF_SCORE;
        if let Some(tb) = &self.session.as_ref().unwrap().tb {
            if self.stack[ply].excluded_move.is_none() {
                if let Some(value) = tb.score(&self.board, depth, ply) {
                    // Do not cache history-sensitive TB bounds as ordinary cp.
                    self.history_epoch = self.history_epoch.wrapping_add(1);
                    if value == 0 {
                        return 0;
                    }
                    if value > 0 {
                        if value >= beta {
                            return value;
                        }
                        floor = floor.max(value);
                        alpha = alpha.max(value);
                    } else {
                        if value <= alpha {
                            return value.max(floor);
                        }
                        ceiling = value;
                    }
                }
            }
        }
        let score = self.search_position::<N>(depth, alpha, beta, ply, cut_node, entry_epoch, floor, ceiling);
        if self.aborted {
            return 0;
        }
        score.min(ceiling).max(floor)
    }

    #[inline(always)]
    fn search_position<N: NodeType>(
        &mut self, mut depth: i32, mut alpha: i32, mut beta: i32, ply: usize,
        cut_node: bool, entry_epoch: u64, floor: i32, ceiling: i32,
    ) -> i32 {
        let excluded_move = self.stack[ply].excluded_move;
        let in_singular = !excluded_move.is_none();

        // Mate-distance pruning
        alpha = alpha.max(-MATE_SCORE + ply as i32);
        beta = beta.min(MATE_SCORE - ply as i32 - 1);
        if alpha >= beta {
            return alpha;
        }

        if depth <= 0 || ply >= MAX_PLY - 2 {
            return self.quiescence_entered(alpha, beta, ply, entry_epoch, floor);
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
            } else if prior_reduction >= 2 && depth >= 2 && eval_sum > 210 {
                depth -= 1;
            }
        }

        // Pre-move-loop pruning (non-PV, not in check, non-singular).
        // `enemy_threats` is computed lazily only inside RFP's threat band or at the move loop.
        if !N::IS_PV && !in_check && !in_singular {
            // Threat-aware, correction-scaled reverse futility pruning (blended fail-high).
            if depth <= 8 && beta.abs() < MATE_THRESHOLD {
                // The early cutoff must cover the largest possible threat bonus.
                const MULTIPLE_THREATS: i32 = 70;
                const MIN_MARGIN: i32 = 32;
                let mut base_margin = 98 * depth - if improving { 82 } else { 0 };
                if opponent_worsening {
                    base_margin -= 23;
                }
                base_margin += corr.abs() / 4;
                let cutoff = if static_eval - (base_margin + MULTIPLE_THREATS).max(MIN_MARGIN) >= beta {
                    true
                } else if static_eval - base_margin.max(MIN_MARGIN) >= beta {
                    let et = self.ensure_threats(ply);
                    let lesser_threats = lesser_threats_bb(&self.board, self.board.side, &et);
                    let threat_bonus = if lesser_threats != 0 {
                        if (lesser_threats & lesser_threats.wrapping_sub(1)) != 0 {
                            MULTIPLE_THREATS
                        } else {
                            35
                        }
                    } else {
                        0
                    };
                    let eff_margin = (base_margin + threat_bonus).max(MIN_MARGIN);
                    static_eval - eff_margin >= beta
                } else {
                    false
                };
                if cutoff {
                    return if self.stalemated_outside_check() { 0 } else { (static_eval + beta) / 2 };
                }
            }

            // Razoring.
            if depth <= 2 && alpha.abs() < MATE_THRESHOLD {
                let razor_margin = 570 + 330 * depth * depth - if improving { 0 } else { 60 };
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
                // A null move cannot stand in for a legal move in stalemate.
                if self.stalemated_outside_check() {
                    return 0;
                }
                let r = (3 + depth / 3 + ((static_eval - beta) / 250).clamp(0, 3)).min(depth);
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

            // ProbCut: prune non-PV nodes where a tactical capture clears the raised beta.
            if depth >= 5 && beta.abs() < MATE_THRESHOLD {
                let probcut_beta = (beta + 225).min(MATE_THRESHOLD - 1);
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
                                entry_epoch,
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
                            150 + 128 * lmr_depth + if improving { 68 } else { 0 };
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

        // Apply the floor before history updates and bound classification too.
        best_score = best_score.min(ceiling).max(floor);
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
            self.store_bound(
                entry_epoch, best_move, best_score, raw_static_eval, depth, flag, tt_pv, ply as i32,
            );

            // Update 6-table correction history on undampened residual error (best_score - undampened_eval).
            if !in_check
                && undampened_eval != EVAL_NONE
                && self.board.halfmove_clock < 60
                && best_score.abs() < MATE_THRESHOLD
                && (best_move.is_none() || !best_move.is_tactical())
                && best_score != floor && best_score != ceiling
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
}
