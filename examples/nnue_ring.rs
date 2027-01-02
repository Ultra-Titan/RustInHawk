//! Run with cargo run --release --example nnue_ring. No book, TT or search.
#![cfg(not(test))]
#[path = "../src/chess/mod.rs"]
pub mod chess;
#[path = "../src/eval/mod.rs"]
pub mod eval;

use chess::{bitboard::SplitMix64, generate_legal, Board, Move, MoveList, PieceKind};
use eval::nnue::*;
use std::{collections::HashSet, hint::black_box, time::Instant};

const RING: usize = 256;
const NAMES: [&str; 5] = ["quiet", "capture", "king_same", "king_flip", "lazy4"];

fn sparse_net() -> NnueNet {
    let mut data = NnueNet::embedded().serialize_to_bytes();
    assert_eq!(data.len(), TTNN_V3_FILE_SIZE);
    assert_eq!(&data[12..16], &TTNN_FLAG_MIRROR.to_le_bytes());
    // Bias the same 13 of 64 four-byte blocks in both halves. SB200's
    // piece and pawn rows still contribute, so measure actual sparsity.
    for i in 0..512 {
        let bias: i16 = if (i % 256 / 4) % 5 == 0 { 160 } else { -256 };
        let start = 14_106_784 + i * 2;
        data[start..start + 2].copy_from_slice(&bias.to_le_bytes());
    }
    let mut rng = SplitMix64::new(26);
    for x in &mut data[14_107_808..46_716_064] {
        *x = ((rng.next_u64() % 5) as i8 - 2) as u8;
    }
    NnueNet::load_from_bytes(&data, "ring".into()).unwrap()
}

struct Case {
    board: Board,
    line: Vec<Move>,
}
fn positions() -> [Vec<Case>; 5] {
    let mut sets: [Vec<Case>; 5] = std::array::from_fn(|_| Vec::new());
    let mut seen = HashSet::new();
    let mut rng = SplitMix64::new(2600);
    for _ in 0..1000 {
        let mut b = Board::startpos();
        for ply in 0..140 {
            let mut legal = MoveList::new();
            generate_legal(&mut b, &mut legal);
            if legal.is_empty() {
                break;
            }
            let pick = rng.next_u64() as usize % legal.len();
            if ply >= 8 && seen.insert(b.hash) {
                let mut first = [None; 4];
                for offset in 0..legal.len() {
                    let mv = legal[(offset + pick) % legal.len()];
                    if mv.is_castle() || mv.is_promotion() || mv.is_ep() {
                        continue;
                    }
                    let class = if b.piece_at(mv.from_sq()).unwrap().kind == PieceKind::King {
                        if mv.is_capture() {
                            continue;
                        }
                        let state = |s| Perspective::new(b.side.index(), s, &BUCKET_LAYOUT);
                        if state(mv.from_sq()) == state(mv.to_sq()) {
                            2
                        } else {
                            3
                        }
                    } else {
                        usize::from(mv.is_capture())
                    };
                    first[class].get_or_insert(mv);
                }
                for (k, mv) in first.into_iter().enumerate() {
                    if sets[k].len() < RING {
                        if let Some(m) = mv {
                            sets[k].push(Case {
                                board: b.clone(),
                                line: vec![m],
                            });
                        }
                    }
                }
                if sets[4].len() < RING {
                    let mut child = b.clone();
                    let mut line = vec![];
                    for _ in 0..4 {
                        let mut list = MoveList::new();
                        generate_legal(&mut child, &mut list);
                        if list.is_empty() {
                            break;
                        }
                        let m = list[rng.next_u64() as usize % list.len()];
                        child.make_move(m);
                        line.push(m);
                    }
                    if line.len() == 4 {
                        sets[4].push(Case {
                            board: b.clone(),
                            line,
                        });
                    }
                }
                if sets.iter().all(|s| s.len() == RING) {
                    return sets;
                }
            }
            b.make_move(legal[pick]);
        }
    }
    panic!("not enough distinct positions")
}

// Count symmetric differences across both POVs, independent of cache hits.
fn changed(c: &Case, n: &NnueNet) -> [usize; 3] {
    let mut child = c.board.clone();
    for &m in &c.line {
        child.make_move(m);
    }
    let x = dump_active_features(&c.board, n);
    let y = dump_active_features(&child, n);
    let mut out = [0; 3];
    for p in 0..2 {
        for (j, (a, b)) in [
            (&x[p].psq, &y[p].psq),
            (&x[p].pp, &y[p].pp),
            (&x[p].threats, &y[p].threats),
        ]
        .into_iter()
        .enumerate()
        {
            out[j] +=
                a.len() + b.len() - 2 * a.iter().filter(|i| b.binary_search(i).is_ok()).count();
        }
    }
    out
}

fn time<const EVAL: bool>(
    cases: &mut [Case],
    stacks: &mut [NnueStack],
    n: &NnueNet,
    iters: usize,
) -> f64 {
    let start = Instant::now();
    for i in 0..iters {
        let j = i & (cases.len() - 1);
        let Case { board, line } = &mut cases[j];
        let s = &mut stacks[j];
        for &m in line.iter() {
            if EVAL {
                s.push_move(board, m, n);
            }
            board.make_move(m);
        }
        black_box(&*board);
        if EVAL {
            black_box(s.evaluate(board, n));
        }
        for _ in 0..line.len() {
            if EVAL {
                s.pop_move();
            }
            board.unmake_move_fast();
        }
    }
    start.elapsed().as_secs_f64() * 1e9 / iters as f64
}
fn median(mut f: impl FnMut() -> f64) -> f64 {
    let mut v = std::array::from_fn::<_, 7, _>(|_| f());
    v.sort_by(f64::total_cmp);
    v[3]
}
fn bench(cases: &mut [Case], stacks: &mut [NnueStack], n: &NnueNet) -> f64 {
    time::<true>(cases, stacks, n, 1024);
    median(|| {
        let base = time::<false>(cases, stacks, n, 8192);
        time::<true>(cases, stacks, n, 8192) - base
    })
}
fn forward(n: &NnueNet) -> (f64, usize) {
    let b = Board::startpos();
    let mut a = Accumulator::zeroed();
    a.refresh(&b, n);
    let nonzero = a
        .persp
        .iter()
        .map(|h| {
            (0..256)
                .filter(|&i| {
                    let x = |j: usize| i32::from(h.0[j]).clamp(0, 255);
                    x(i) * x(i + 256) >= 256
                })
                .count()
        })
        .sum();
    let ns = median(|| {
        let start = Instant::now();
        for _ in 0..131072 {
            black_box(black_box(&a).forward(b.side, 7, black_box(n)));
        }
        start.elapsed().as_secs_f64() * 1e9 / 131072.
    });
    (ns, nonzero)
}
fn main() {
    let n = sparse_net();
    for (name, mut cases) in NAMES.into_iter().zip(positions()) {
        let mut stacks: Vec<_> = cases
            .iter()
            .map(|c| {
                let mut s = NnueStack::new();
                s.refresh(&c.board, &n);
                s
            })
            .collect();
        let mut avg = [0.; 3];
        for c in &cases {
            for (j, x) in changed(c, &n).into_iter().enumerate() {
                avg[j] += x as f64 / RING as f64;
            }
        }
        let hot = bench(&mut cases[..1], &mut stacks[..1], &n);
        let cold = bench(&mut cases, &mut stacks, &n);
        println!("{name} hot {hot:.1} cold {cold:.1} ns/eval rows {avg:.2?}");
    }
    for (label, net) in [("SB200", &*NnueNet::embedded()), ("sparse", &n)] {
        let (ns, nz) = forward(net);
        println!("forward {label} {ns:.1} ns/eval nonzero {nz}/512");
    }
}
