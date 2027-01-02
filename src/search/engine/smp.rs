//! Persistent Lazy SMP helpers share a search job and publish completed
//! iterations. The coordinator combines votes and checks the final PV by replay.
use super::*;

pub(super) struct SmpJob {
    pub(super) tb: Option<Arc<syzygy::Probes>>,
    pub(super) board: Board,
    pub(super) net: Arc<NnueNet>,
    pub(super) tt: Arc<TranspositionTable>,
    pub(super) hard_limit: HardLimitHandle,
    pub(super) global_nodes: Arc<AtomicU64>,
    pub(super) max_depth: u8,
    pub(super) root_moves: Vec<(Move, i32)>,
    pub(super) restricted: bool,
    pub(super) clear_epoch: u64,
}

#[derive(Clone, Debug)]
pub(super) struct ThreadVote {
    pub(super) best_move: Move,
    pub(super) score_cp: i32,
    pub(super) completed_depth: u8,
    pub(super) seldepth: u8,
    pub(super) pv: Vec<Move>,
}

/// Mate-safe weighted vote across thread 0 and completed helper threads.
pub(super) fn select_voted_winner<'a>(candidates: &'a [ThreadVote]) -> Option<&'a ThreadVote> {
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
pub(super) fn sanitize_pv(root: &Board, best_move: Move, raw_pv: &[Move]) -> Vec<Move> {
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
pub(super) fn emit_final_info<F: FnMut(SearchInfo)>(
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
    tbhits: u64,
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
        tbhits,
        elapsed_ms,
        best_move,
        pv: best_pv.clone(),
        backend_label,
    });
    true
}

pub(super) struct PoolState {
    pub(super) generation: u64,
    pub(super) active_helpers: usize,
    pub(super) finished_helpers: usize,
    pub(super) max_live_tid: usize,
    pub(super) shutdown: bool,
    pub(super) job: Option<Arc<SmpJob>>,
    pub(super) results: Vec<Option<ThreadVote>>,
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

pub(super) struct PoolWaitGuard<'a> {
    pub(super) shared: Option<Arc<(Mutex<PoolState>, Condvar, Condvar)>>,
    pub(super) stop_flag: &'a AtomicBool,
    pub(super) active_helpers: usize,
}

impl PoolWaitGuard<'_> {
    pub(super) fn wait_and_take_results(&mut self) -> Vec<ThreadVote> {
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

pub(super) struct MainWorkerGuard<'a> {
    pub(super) slot: &'a Mutex<Option<Box<Worker>>>,
    pub(super) worker: Option<Box<Worker>>,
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

pub(super) struct SmpPool {
    pub(super) shared: Arc<(Mutex<PoolState>, Condvar, Condvar)>,
    pub(super) handles: Vec<thread::JoinHandle<()>>,
}

impl SmpPool {
    pub(super) fn converged(score: i32, alpha: i32, beta: i32, aborted: bool) -> bool {
        !aborted && alpha < score && score < beta
    }

    pub(super) fn new() -> Self {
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

    pub(super) fn spawn_helper(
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
                            job.tb.clone(),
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
                                        let mut delta = 27 + (tid as i32 % 3) * 6;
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
                                            delta += delta / 2 + ASPIRATION_STEP;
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

    pub(super) fn resize(
        &mut self,
        want_helpers: usize,
        clear_epoch: u64,
    ) -> Option<std::io::Error> {
        let mut failure = None;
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
                    Err(err) => {
                        failure = Some(err);
                        break;
                    }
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
        failure
    }

    pub(super) fn ensure_helpers(
        &mut self,
        need_helpers: usize,
        clear_epoch: u64,
    ) -> usize {
        if need_helpers > self.handles.len() {
            if let Some(err) = self.resize(need_helpers, clear_epoch) {
                eprintln!("Helper provisioning failed ({}/{}): {err}", self.handles.len(), need_helpers);
            }
        }
        need_helpers.min(self.handles.len())
    }

    pub(super) fn dispatch(&self, active_helpers: usize, job: Arc<SmpJob>) {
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
