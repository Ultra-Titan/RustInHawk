//! CLI `--perft` and deterministic 44-position `--bench` harnesses.

use std::time::Instant;

use crate::chess::board::Board;
use crate::chess::movegen::perft;
use crate::eval::nnue::NnueNet;
use crate::search::timemgr::SearchLimits;
use crate::search::{Engine, SearchConfig};

const BENCH_DEPTH: u8 = 12;
const BENCH_HASH_MB: usize = 16;

const BENCH_FENS: &[&str] = &[
    // Openings (10)
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",
    "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4",
    "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
    "rnbqk2r/ppp2ppp/4pn2/3p4/1bPP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4",
    "rnbqkbnr/pp2pppp/2p5/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3",
    "rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP2BPPP/R1BQK2R b KQ - 3 6",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2P5/2N2N2/PP1PPPPP/R1BQKB1R w KQkq - 4 4",
    "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    // Middlegames (12)
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r2q1rk1/1b1nbppp/pp1ppn2/8/2PNP3/2N1BP2/PPQ3PP/R3KB1R w KQ - 0 11",
    "r1bq1rk1/pp3ppp/2nbpn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 b - - 2 8",
    "r1b2rk1/2q1bppp/p2ppn2/1pn5/3NP3/1BN1BP2/PPP3PP/R2Q1RK1 w - - 0 13",
    "r2qk2r/pb1nbppp/1p2pn2/2pp4/2PP4/2NBPN2/PP3PPP/R1BQ1RK1 w kq - 2 8",
    "r3r1k1/1p1q1pbp/p1np1np1/2p1p3/4P3/2PPBN1P/PP1N1PP1/R2QR1K1 w - - 0 13",
    "r1b1k2r/pp1n1ppp/2p1pn2/q7/1bPP4/2N1PN2/PP1B1PPP/R2QKB1R w KQkq - 2 8",
    "2rr2k1/1b2bppp/pqn1pn2/1p6/3P4/1BN1PN2/PP2BPPP/R2Q1RK1 w - - 0 13",
    "r4rk1/1bqn1ppp/pp2p3/2bpP3/3N1P2/2NB4/PPP3PP/R1BQ1R1K w - - 0 14",
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 9",
    "r2q1rk1/pp2ppbp/2np1np1/2p5/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 8",
    "r3k2r/pbppqppp/1pn2n2/4p3/1bP1P3/2N2NP1/PP1P1PBP/R1BQK2R w KQkq - 0 7",
    // Tactics & Special Moves (12)
    "2r3k1/5ppp/8/8/8/8/3Q1PPP/3R2K1 w - - 0 1",
    "5rk1/5Npp/8/8/8/1Q6/6PP/7K w - - 0 1",
    "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "3r1rk1/p5pp/2p5/2p1B3/4q3/6P1/PP2QP1P/3RR1K1 w - - 0 22",
    "4r1k1/1b3ppp/p7/3q4/3N4/1B6/PP3PPP/R2Q2K1 w - - 0 20",
    "6k1/5ppp/8/8/3B4/8/2q2PPP/4R1K1 w - - 0 1",
    "r2qkb1r/ppp2ppp/2n5/3pN3/3Pn3/8/PPP2PPP/RNBQKB1R w KQkq - 0 7",
    "4k3/P6p/8/8/8/8/7p/4K3 w - - 0 1",
    // Endgames (10)
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "8/8/4kpp1/3p1b2/p6P/2B5/6P1/6K1 b - - 2 47",
    "8/6k1/5p2/4b1p1/6P1/5P2/4BK2/8 w - - 0 1",
    "8/p5k1/5p2/4b1p1/6P1/P4P2/4BK2/8 w - - 0 1",
    "8/8/8/8/4K3/4P3/4k3/8 w - - 0 1",
    "1K6/1P1k4/8/8/8/8/r7/5R2 w - - 0 1",
    "8/8/3k4/8/3P4/3K4/8/4r3 b - - 0 1",
    "8/5k2/3p2pp/p2P4/P1p2P2/2P3P1/6K1/8 w - - 0 1",
    "4k3/8/8/3Q4/8/8/5q2/4K3 w - - 0 1",
    "8/6k1/5p2/4b1p1/6P1/5P2/4BK2/8 w - - 92 120",
];

pub fn run_perft_cli() {
    let mut b = Board::startpos();
    for d in 1..=5 {
        let t0 = Instant::now();
        let nodes = perft(&mut b, d);
        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        println!(
            "Startpos perft({}): {:>10} nodes ({:.3}s, {:.2} Mnps)",
            d,
            nodes,
            dt,
            (nodes as f64 / dt) / 1e6
        );
    }
    let mut kiwi = Board::from_fen(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    )
    .unwrap();
    for d in 1..=4 {
        let t0 = Instant::now();
        let nodes = perft(&mut kiwi, d);
        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        println!(
            "Kiwipete perft({}): {:>10} nodes ({:.3}s, {:.2} Mnps)",
            d,
            nodes,
            dt,
            (nodes as f64 / dt) / 1e6
        );
    }
}

pub fn run_bench_cli() {
    let engine = Engine::with_net(BENCH_HASH_MB, NnueNet::embedded());
    let cfg = SearchConfig {
        limits: SearchLimits::fixed_depth(BENCH_DEPTH),
        strength: 100,
        threads: 1,
        seed: 0x1234_5678_9ABC_DEF0,
    };

    let t0 = Instant::now();
    let mut total_nodes: u64 = 0;

    for (i, fen) in BENCH_FENS.iter().enumerate() {
        let board = Board::from_fen(fen).unwrap_or_else(|e| {
            panic!("Invalid bench FEN at index {}: {} ({})", i, fen, e);
        });
        engine.reset_game_state();
        let res = engine.search(&board, &cfg);
        total_nodes = total_nodes.saturating_add(res.nodes);
        println!(
            "Position {:>2}/{}: {:>10} nodes | best {:<5} | score {:>6} | {}",
            i + 1,
            BENCH_FENS.len(),
            res.nodes,
            res.best_move.to_uci(),
            res.score_cp,
            fen
        );
    }

    let elapsed_ms = t0.elapsed().as_millis().max(1) as u64;
    let nps = total_nodes.saturating_mul(1000) / elapsed_ms;
    println!();
    println!("Bench: {} positions, depth {}, Hash {} MB, Threads 1", BENCH_FENS.len(), BENCH_DEPTH, BENCH_HASH_MB);
    println!("Total nodes: {}", total_nodes);
    println!("Time: {} ms", elapsed_ms);
    println!("Nodes/second: {}", nps);
}

