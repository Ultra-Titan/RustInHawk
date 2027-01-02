//! Keep the private board, accumulator stack, histories and PV in sync.
//! Session resources are attached for search and released before parking.
use super::*;

impl Worker {
    #[inline(always)]
    pub(super) fn table(&self) -> &TranspositionTable {
        &self.session.as_ref().expect("active worker").tt
    }

    #[cfg(test)]
    pub(super) fn new_boxed(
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
                tb: None,
                net,
                tt,
                hard_limit,
                global_nodes,
            }),
            local_nodes: 0,
            seldepth: 0,
            aborted: false,
            nmp_min_ply: 0,
            root_move_nodes: [(Move::NONE, 0); MOVE_CAPACITY],
            root_move_count: 0,
            history_epoch: 0,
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

    pub(super) fn new_unprimed(thread_id: usize, clear_epoch: u64) -> Box<Self> {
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
            root_move_nodes: [(Move::NONE, 0); MOVE_CAPACITY],
            root_move_count: 0,
            history_epoch: 0,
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

    pub(super) fn decay_for_new_move(&mut self) {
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

    pub(super) fn clear_heuristics(&mut self) {
        self.countermoves = [[Move::NONE; 64]; 12];
        self.threat_history.fill(0);
        self.pawn_history.fill(0);
        self.capture_history = [[[0i16; 6]; 64]; 12];
        self.cont_history.fill(0);
        self.corr.clear();
    }

    pub(super) fn prepare_for_search(
        &mut self,
        board: &Board,
        net: Arc<NnueNet>,
        tt: Arc<TranspositionTable>,
        hard_limit: HardLimitHandle,
        global_nodes: Arc<AtomicU64>,
        tb: Option<Arc<syzygy::Probes>>,
        clear_epoch: u64,
    ) {
        self.board.clone_from(board);
        self.unpublished = 0;

        self.nnue.refresh(&self.board, &net);
        self.session = Some(WorkerSession {
            tb,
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
        let limit = &self.session.as_ref().unwrap().hard_limit;
        self.poll_stride = limit.poll_stride(0);
        self.aborted = limit.check_hard_limit_unmasked(0);
    }

    #[inline(always)]
    pub(super) fn cont_corr_index(&self, ply: usize) -> Option<usize> {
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
    pub(super) fn correct_eval(&self, ply: usize) -> i32 {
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
    pub(super) fn store_bound(
        &self,
        entry_epoch: u64,
        mv: Move,
        score: i32,
        raw: i32,
        depth: i32,
        flag: u8,
        pv: bool,
        ply: i32,
    ) {
        // Repetition scores are +/-1 at any distance (negamax only negates).
        // Suppress the whole draw band if a descendant saw a path-dependent
        // draw, without discarding unrelated winning or losing continuations.
        // A TB bound carries distance from the current root, and a probe
        // can depend on the rule-50 clock. Neither belongs in a reusable TT score.
        if (self.history_epoch == entry_epoch || (self.session.as_ref().unwrap().tb.is_none() && score.abs() > 1))
            && !(ply == 0 && self.restricted_root)
            && score_eligible(self.board.halfmove_clock)
        {
            self.table()
                .store(self.board.hash, mv, score, raw, depth, flag, pv, ply);
        }
    }

    #[inline]
    pub(super) fn init_root_nodes(&mut self, root_moves: &[(Move, i32)]) {
        self.root_move_count = root_moves.len();
        self.total_root_nodes = 0;
        for (i, &(mv, _)) in root_moves.iter().enumerate() {
            self.root_move_nodes[i] = (mv, 0);
        }
    }

    #[inline(always)]
    pub(super) fn record_root_move_nodes(&mut self, mv: Move, delta: u64) {
        self.total_root_nodes = self.total_root_nodes.saturating_add(delta);
        for i in 0..self.root_move_count {
            if self.root_move_nodes[i].0 == mv {
                self.root_move_nodes[i].1 = self.root_move_nodes[i].1.saturating_add(delta);
                return;
            }
        }
    }

    #[inline(always)]
    pub(super) fn root_nodes_for(&self, mv: Move) -> u64 {
        for i in 0..self.root_move_count {
            if self.root_move_nodes[i].0 == mv {
                return self.root_move_nodes[i].1;
            }
        }
        0
    }

    #[inline(always)]
    pub(super) fn ensure_threats(&mut self, ply: usize) -> ThreatMasks {
        if !self.threats_valid[ply] {
            self.threats[ply] = self.board.compute_threats(self.board.side.flip());
            self.threats_valid[ply] = true;
        }
        self.threats[ply]
    }

    #[inline(always)]
    pub(super) fn draw_score(&self) -> i32 {
        1 - ((self.local_nodes & 2) as i32)
    }

    #[inline(never)]
    pub(super) fn fifty_move_score(&mut self, ply: usize) -> i32 {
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
    pub(super) fn check_stop(&mut self) -> bool {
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
        let elapsed = session.hard_limit.elapsed_ms();
        self.poll_stride = session.hard_limit.poll_stride_at(total, elapsed);
        self.aborted = session.hard_limit.check_hard_limit_unmasked_at(total, elapsed);
        self.aborted
    }

    pub(super) fn flush_nodes(&mut self) {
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
    pub(super) fn eval_leaf(&mut self) -> i32 {
        let net = &self.session.as_ref().expect("active worker").net;
        let mut eval = self.nnue.evaluate(&self.board, net);
        eval = scale_endgame_fortress(&self.board, eval);
        eval.clamp(-MATE_THRESHOLD + 100, MATE_THRESHOLD - 100)
    }

    #[inline(always)]
    pub(super) fn dampen_eval_50move(&self, eval: i32) -> i32 {
        eval * (200 - self.board.halfmove_clock.min(100) as i32) / 200
    }

    #[inline(always)]
    pub(super) fn make_and_record(&mut self, mv: Move, ply: usize) {
        let moved = self.board.mailbox[mv.from_sq() as usize];
        self.stack[ply].current_move = mv;
        self.stack[ply].moved_piece = moved;
        self.nnue
            .push_move(&self.board, mv, &self.session.as_ref().unwrap().net);
        self.board.make_move(mv);
    }

    #[inline(always)]
    pub(super) fn unmake(&mut self) {
        self.board.unmake_move_fast();
        self.nnue.pop_move();
    }

    #[inline(always)]
    pub(super) fn cont_index(prev_piece: Piece, prev_to: u8, cur_piece: Piece, cur_to: u8) -> usize {
        let prev_slot = prev_piece.index12() * 64 + (prev_to as usize);
        let cur_slot = cur_piece.index12() * 64 + (cur_to as usize);
        prev_slot * CONT_STRIDE + cur_slot
    }

    #[inline(always)]
    pub(super) fn cont_score_at(&self, prev_ply: usize, cur_piece: Piece, cur_to: u8) -> i32 {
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
    pub(super) fn quiet_history_score_with_piece(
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
    pub(super) fn quiet_history_score(&self, mv: Move, ply: usize, enemy_threats_all: u64) -> i32 {
        self.quiet_history_score_with_piece(
            mv,
            self.board.mailbox[mv.from_sq() as usize],
            ply,
            enemy_threats_all,
        )
    }

    #[inline(always)]
    pub(super) fn capture_history_entry(&self, moved: Piece, to: u8, cap_kind: PieceKind) -> i32 {
        self.capture_history[moved.index12()][to as usize][cap_kind.index()] as i32
    }

    #[inline(always)]
    pub(super) fn countermove_for(&self, ply: usize) -> Move {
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
    pub(super) fn update_quiet_history_all(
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
    pub(super) fn update_capture_history_one(&mut self, moved: Piece, to: u8, cap_kind: PieceKind, bonus: i32) {
        update_history_entry(
            &mut self.capture_history[moved.index12()][to as usize][cap_kind.index()],
            bonus,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_cutoff_heuristics(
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
    pub(super) fn update_pv(&mut self, ply: usize, mv: Move) {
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
}
