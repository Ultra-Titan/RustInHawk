//! Engine regressions covering legal roots, draw and mate boundaries,
//! search limits, worker lifetime and result publication.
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
    assert_eq!(scale_endgame_fortress(&ocb_single, 300), 100);

    // Pure OCB two-flank position: pawns on both a-file and g-file
    let ocb_two = Board::from_fen("8/p5k1/5p2/4b1p1/6P1/P4P2/4BK2/8 w - - 0 1").unwrap();
    assert_eq!(scale_endgame_fortress(&ocb_two, 300), 150);

    // Same-colored bishops should NOT be scaled down
    let same_color = Board::from_fen("8/6k1/5p2/3b2p1/6P1/5P2/4BK2/8 w - - 0 1").unwrap();
    assert_eq!(scale_endgame_fortress(&same_color, 300), 300);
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
fn quiet_mate_on_halfmove_100_beats_draw() {
    let mut engine = test_engine(1);
    let mut board = Board::from_fen("7k/8/5KQ1/8/8/8/8/8 w - - 99 80").unwrap();
    let mv = crate::chess::movegen::find_legal_move_uci(&mut board, "g6g7").unwrap();
    let cfg = SearchConfig {
        limits: SearchLimits::fixed_depth(1),
        strength: 100,
        threads: 1,
        seed: 1,
    };
    engine.arm_search();
    let result = engine.search_uci(&board, &cfg, Some(&[mv]), Instant::now(), |_| {});
    assert_eq!(result.best_move, mv);
    assert_eq!(result.score_cp, MATE_SCORE - 1);
    board.make_move(mv);
    assert_eq!(board.halfmove_clock, 100);
    assert!(board.in_check(board.side) && !has_legal_move(&mut board));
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
        0,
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
        0,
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
        0,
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
fn main_search_stalemate_before_static_cutoffs() {
    const PINNED: &str = "7k/5K1b/6Q1/8/8/8/8/7R b - - 0 1";
    const MOBILE: &str = "7k/5K1b/6Q1/8/8/8/8/R7 b - - 0 1";
    // A depth-zero TT entry supplies the static eval but cannot cut at depth one.
    for (fen, depth, eval, beta, expected) in [
        (PINNED, 1, 2000, 100, 0),
        (MOBILE, 1, 2000, 100, 1050),
        (PINNED, 9, 2000, 100, 0), // NMP without RFP
        (PINNED, 1, -2000, 100, 0), // razoring delegates to qsearch
    ] {
        let tt = Arc::new(TranspositionTable::new_mb(1));
        let mut w = probe_worker(fen, tt.clone());
        assert!(!w.board.in_check(w.board.side));
        assert_eq!(has_legal_move(&mut w.board), fen == MOBILE);
        tt.store(w.board.hash, Move::NONE, eval, eval, 0, TT_FLAG_EXACT, false, 0);
        assert_eq!(w.negamax::<NonPvNode>(depth, beta - 1, beta, 0, false), expected);
        assert!(!w.aborted);
        assert_eq!(w.local_nodes, if eval < 0 { 2 } else { 1 });
    }
}

#[test]
fn horizon_stalemate_before_stand_pat() {
    for fen in [
        "7k/5K1b/6Q1/8/8/8/8/7R b - - 1 1",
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
    let r = e.search_uci(&b, &cfg, None, Instant::now(), |_| panic!("unfinished depth"));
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
    let r = e.search_uci(&b, &cfg, Some(&[m]), Instant::now(), |_| {});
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

#[test]
fn cycle_floor_survives_horizon_and_table_cutoffs() {
    let tt = Arc::new(TranspositionTable::new_mb(1));
    let mut w = probe_worker("1n4k1/8/8/8/8/8/8/1N1Q2K1 w - - 0 1", Arc::clone(&tt));
    for token in ["b1c3", "b8c6", "c3b1", "c6b8", "b1c3", "b8c6", "c3b1"] {
        let mv = crate::chess::movegen::find_legal_move_uci(&mut w.board, token).unwrap();
        w.board.make_move(mv);
    }
    assert!(w.board.has_game_cycle(1));
    let hash = w.board.hash;
    assert!(w.negamax::<PvNode>(0, -INF_SCORE, INF_SCORE, 1, false).abs() <= 1);
    assert!(tt.probe(hash, 1).is_none());
    assert!(w.negamax::<NonPvNode>(0, 50, 51, 1, false).abs() <= 1);
    assert!(w.quiescence(-INF_SCORE, INF_SCORE, 1).abs() <= 1);
    assert!(tt.probe(hash, 1).is_none());
    tt.store(hash, Move::NONE, -900, -900, 5, TT_FLAG_EXACT, false, 1);
    assert!(w.negamax::<NonPvNode>(2, -10, 10, 1, false).abs() <= 1);
}

#[test]
fn dispatch_delay_uses_up_the_deadline() {
    let mut engine = test_engine(1);
    let cfg = SearchConfig {
        limits: SearchLimits::fixed_time_ms(10),
        threads: 4,
        ..SearchConfig::default()
    };
    engine.arm_search();
    let received = Instant::now() - Duration::from_millis(50);
    let result = engine.search_uci(&Board::startpos(), &cfg, None, received, |_| {});
    assert_eq!((result.depth, result.nodes), (0, 0));
    assert!(!result.best_move.is_none());
    assert!(engine.smp_pool.lock().unwrap().handles.is_empty());
}
