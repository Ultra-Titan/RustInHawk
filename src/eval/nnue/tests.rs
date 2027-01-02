use super::*;
use crate::chess::movegen::{find_legal_move_uci, generate_legal, MoveList};
const KIWI: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

#[test]
fn canonical_indices_are_dense_and_mirrored() {
    let v = Perspective::new(0, 0, &BUCKET_LAYOUT);
    let mirror = Perspective::new(0, 7, &BUCKET_LAYOUT);
    let black = Perspective::new(1, 56, &BUCKET_LAYOUT);
    let mut pp = vec![false; NNUE_PP_FEATURES];
    for a in 0..64 {
        for b in a..64 {
            for c in 0..2 {
                for d in 0..2 {
                    let f = v.pawn_pair(a, c, b, d);
                    assert_eq!(f, v.pawn_pair(b, d, a, c));
                    assert_eq!(f, mirror.pawn_pair(a ^ 7, c, b ^ 7, d));
                    assert_eq!(f, black.pawn_pair(a ^ 56, c ^ 1, b ^ 56, d ^ 1));
                    if let Some(i) = f {
                        assert!(!pp[i]);
                        pp[i] = true;
                    }
                }
            }
        }
    }
    assert!(pp.iter().all(|&x| x));
    let mut count = 0;
    for a in 0..768 {
        for b in 0..768 {
            let (p, q, s, t) = (a / 64, b / 64, (a % 64) as u8, (b % 64) as u8);
            let id = v.threat(p, s, q, t);
            assert_eq!(mirror.threat(p, s ^ 7, q, t ^ 7), id);
            assert_eq!(black.threat((p + 6) % 12, s ^ 56, (q + 6) % 12, t ^ 56), id);
            if let Some(i) = id {
                assert_eq!(i, count);
                count += 1;
            }
        }
    }
    assert_eq!(count, NNUE_THREAT_FEATURES);
    for k in 0..64 {
        let x = Perspective::new(1, k ^ 56, &BUCKET_LAYOUT);
        assert_eq!(x.bucket, BUCKET_LAYOUT[k as usize] as usize);
        assert_eq!(
            x.psq(6, 48),
            Perspective::new(0, k, &BUCKET_LAYOUT).psq(0, 8)
        );
    }
    assert_eq!(material_bucket(2), 0);
    assert_eq!(material_bucket(32), 7);
}

#[test]
fn canonical_bytes_roundtrip_and_invalid_files() {
    let n = NnueNet::embedded();
    let mut bytes = n.serialize_to_bytes();
    assert_eq!(bytes.len(), 46_787_776);
    let m = NnueNet::load_from_bytes(&bytes, "fixture".into()).unwrap();
    assert!(m.wide && m.bounds.is_some());
    assert_eq!(bytes[88..92], 400u32.to_le_bytes());
    assert_eq!(m.flags(), TTNN_FLAG_MIRROR);
    assert_eq!(bytes[12..20], [1, 0, 0, 0, 4, 0, 0, 0]);
    assert_eq!(bytes[84..88], 16_256u32.to_le_bytes());
    assert!(n.requires_wide());
    assert_eq!(size_of::<Accumulator>(), 2048);
    assert_eq!(align_of::<Accumulator>(), 64);
    assert!(bytes == m.serialize_to_bytes());
    for b in [Board::startpos(), Board::from_fen(KIWI).unwrap()] {
        assert_eq!(evaluate_static(&b, &n), evaluate_static(&b, &m));
    }
    drop(m);
    for i in 0..TTNN_HEADER_BYTES {
        bytes[i] ^= 1;
        assert!(NnueNet::load_from_bytes(&bytes, String::new()).is_err());
        bytes[i] ^= 1;
    }
    assert!(NnueNet::load_from_bytes(&bytes[1..], String::new()).is_err());
    bytes.push(0);
    assert!(NnueNet::load_from_bytes(&bytes, String::new()).is_err());
    struct Temp(std::path::PathBuf);
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let path =
        std::env::temp_dir().join(format!("ttnn3-{}-{}.nnue", std::process::id(), n.net_id()));
    let mut file = std::fs::File::create_new(&path).unwrap();
    let tmp = Temp(path);
    for len in [TTNN_V3_FILE_SIZE + 1, TTNN_V3_FILE_SIZE - 1] {
        file.set_len(len as u64).unwrap();
        assert!(NnueNet::load_from_file(&tmp.0).is_err());
    }
    use std::io::Write;
    file.write_all(&bytes[..TTNN_V3_FILE_SIZE]).unwrap();
    drop(file);
    assert!(NnueNet::load_from_file(&tmp.0).is_ok());
}

fn check(s: &mut NnueStack, b: &Board, n: &NnueNet) {
    let mut fresh = Accumulator::zeroed();
    fresh.refresh(b, n);
    let value = s.evaluate(b, n);
    s.verify_certificate(b, n);
    assert_eq!(s.current(), &fresh, "{}", b.to_fen());
    assert_eq!(value, evaluate_static(b, n), "{}", b.to_fen());
    if n.wide {
        assert_eq!(value, stack::scalar_reference(b, n));
    }
}
fn play(b: &mut Board, s: &mut NnueStack, n: &NnueNet, mv: Move) {
    s.push_move(b, mv, n);
    b.make_move(mv);
}
fn undo(b: &mut Board, s: &mut NnueStack) {
    b.unmake_move().unwrap();
    s.pop_move();
}

// Optional local gate for trained files that should stay on the i16 path.
// A failed active-row proof deliberately leaves the current ply uncached.
#[test]
fn external_incremental_parity() {
    let Some(path) = std::env::var_os("TTNN_PARITY_NET") else {
        return;
    };
    let net = NnueNet::load_from_file(Path::new(&path)).unwrap();
    random_walk(&net);
}

#[test]
fn random_10000_moves_and_unmakes() {
    random_walk(&NnueNet::embedded());
}

fn random_walk(n: &NnueNet) {
    let mut rng = SplitMix64::new(404);
    let mut stack = NnueStack::new();
    let mut count = 0;
    while count < 10000 {
        let mut b = if rng.next_u64() & 1 == 0 {
            Board::startpos()
        } else {
            Board::from_fen(KIWI).unwrap()
        };
        stack.refresh(&b, n);
        check(&mut stack, &b, n);
        for _ in 0..120 {
            let mut moves = MoveList::new();
            generate_legal(&mut b, &mut moves);
            if moves.is_empty() {
                break;
            }
            let m = moves[rng.next_u64() as usize % moves.len()];
            play(&mut b, &mut stack, n, m);
            check(&mut stack, &b, n);
            assert!(stack.cached(), "wide fallback at {}", b.to_fen());
            count += 1;
            if count == 10000 {
                break;
            }
        }
        while !b.history.is_empty() {
            undo(&mut b, &mut stack);
            check(&mut stack, &b, n);
        }
    }
    assert_eq!(count, 10000);
}

fn line(n: &NnueNet, fen: &str, line: &str) {
    let mut b = Board::from_fen(fen).unwrap();
    let mut s = NnueStack::new();
    let mut lazy = NnueStack::new();
    s.refresh(&b, n);
    lazy.refresh(&b, n);
    for uci in line.split_whitespace() {
        let m = find_legal_move_uci(&mut b, uci).unwrap_or_else(|| panic!("{fen} {uci}"));
        lazy.push_move(&b, m, n);
        play(&mut b, &mut s, n, m);
        check(&mut s, &b, n);
        if !b.in_check(b.side) {
            let null = b.make_null_move();
            check(&mut s, &b, n);
            b.unmake_null_move(null);
            check(&mut s, &b, n);
        }
    }
    check(&mut lazy, &b, n);
    while !b.history.is_empty() {
        undo(&mut b, &mut s);
        lazy.pop_move();
        check(&mut s, &b, n);
        check(&mut lazy, &b, n);
    }
}
#[test]
fn castles_promotions_ep_double_ray_king_walks_null_and_lazy() {
    let n = NnueNet::embedded();
    for uci in ["e1g1", "e1c1"] {
        line(&n, KIWI, uci);
    }
    let castles = "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1";
    for uci in ["e8g8", "e8c8"] {
        line(&n, castles, uci);
    }
    for suffix in ['n', 'b', 'r', 'q'] {
        for uci in ["a7a8", "a7b8"] {
            line(
                &n,
                "1r5k/P7/8/8/8/8/8/7K w - - 0 1",
                &format!("{uci}{suffix}"),
            );
        }
        for uci in ["a2a1", "a2b1"] {
            line(
                &n,
                "7k/8/8/8/8/8/p7/1R5K b - - 0 1",
                &format!("{uci}{suffix}"),
            );
        }
    }
    // e5xd6 uncovers Ra5-h5 and Bc3's diagonal (c3-f6 via d4,e5).
    line(&n, "7k/8/5n2/R2pP2r/8/2B5/8/K7 w - d6 0 1", "e5d6");
    line(&n, "k7/8/2b5/8/r2Pp2R/5N2/8/7K b - d3 0 1", "e4d3");
    line(
        &n,
        "3k4/7p/8/8/8/8/P7/3K4 w - - 0 1",
        "d1e1 d8e8 e1e2 e8e7 e2d2 e7d7 d2d1 d7d8",
    );
    line(
        &n,
        &Board::startpos().to_fen(),
        "e2e4 d7d5 e4d5 d8d5 b1c3 d5d8",
    );
}

#[test]
fn wide_weights_network_switch_and_alignment() {
    let n = NnueNet::embedded();
    let mut m = NnueNet::default_calibrated();
    for row in &mut m.psq {
        row.0[0] = i16::MAX;
        row.0[1] = i16::MIN;
    }
    m.wide = m.requires_wide();
    m.bounds = Some(stack::RowBounds::new(&m));
    assert!(m.wide);
    line(&m, KIWI, "e1g1");
    let mut b = Board::startpos();
    let mut s = NnueStack::new();
    s.refresh(&b, &n);
    assert_eq!(s.current() as *const _ as usize % 64, 0);
    let mv = find_legal_move_uci(&mut b, "e2e4").unwrap();
    play(&mut b, &mut s, &n, mv);
    check(&mut s, &b, &m);
    undo(&mut b, &mut s);
    check(&mut s, &b, &m);
    check(&mut s, &b, &n);
}

#[test]
fn asymmetric_color_symmetry() {
    let n = NnueNet::embedded();
    let a = Board::from_fen("r5k1/1p3pp1/2n5/4P3/2P5/5Q2/1P4PP/3K4 w - - 0 1").unwrap();
    let b = Board::from_fen("3k4/1p4pp/5q2/2p5/4p3/2N5/1P3PP1/R5K1 b - - 0 1").unwrap();
    let mut f = dump_active_features(&a, &n);
    f.swap(0, 1);
    assert_eq!(f, dump_active_features(&b, &n));
    assert_ne!(evaluate_static(&a, &n), 0);
    assert_eq!(evaluate_static(&a, &n), evaluate_static(&b, &n));
}

#[test]
fn certification_flags_and_adversarial_weights() {
    let mut bytes = NnueNet::embedded().serialize_to_bytes();
    for row in bytes[160..12_583_072].chunks_exact_mut(1024) {
        row[..2].copy_from_slice(&i16::MAX.to_le_bytes());
        row[2..4].copy_from_slice(&i16::MIN.to_le_bytes());
    }
    // Deliberately forge a certificate on the adversarial payload.
    bytes[12] = TTNN_FLAGS as u8;
    let certified = NnueNet::load_from_bytes(&bytes, "certified".into()).unwrap();
    assert_eq!(certified.flags(), 3);
    assert!(certified.wide, "an untrusted certificate cannot override the proof");
    let mut acc = Accumulator::zeroed();
    acc.refresh(&Board::startpos(), &certified);
    assert_eq!(acc.persp[0].0[..2], [i16::MAX, i16::MIN]);
    line(&certified, KIWI, "e1g1");
    drop(certified);
    bytes[12] = 1;
    let wide = NnueNet::load_from_bytes(&bytes, "uncertified".into()).unwrap();
    assert_eq!(wide.flags(), 1);
    assert!(wide.wide);
    assert!(wide.serialize_to_bytes() == bytes);
    drop(bytes);
    line(&wide, KIWI, "e1g1");
    line(
        &wide,
        &Board::startpos().to_fen(),
        "e2e4 d7d5 e4d5 d8d5 b1c3 d5d8",
    );
    let mut s = NnueStack::new();
    let b = Board::startpos();
    s.refresh(&b, &wide);
    check(&mut s, &b, &wide);
    assert_eq!(s.current().persp[0].0[..2], [i16::MAX, i16::MIN]);
    check(&mut s, &b, &NnueNet::embedded());
    check(&mut s, &b, &wide);
    for bad in [0, 2, 7, 255] {
        let mut bad_header = header(bad);
        bad_header.resize(TTNN_V3_FILE_SIZE, 0);
        assert!(NnueNet::load_from_bytes(&bad_header, String::new()).is_err());
    }
}

#[test]
fn cache_flank_reuse_and_oversized_material() {
    let n = NnueNet::embedded();
    line(
        &n,
        "3k4/7p/8/8/8/8/P7/3K4 w - - 0 1",
        "d1c1 d8c8 a2a4 h7h5 c1c2 c8c7 c2d2 c7d7 d2e2 d7e7 e2d2 e7d7",
    );
    let b =
        Board::from_fen("4k3/pppppppp/pppppppp/pppppppp/PPPPPPPP/PPPPPPPP/PPPPPPPP/4K3 w - - 0 1")
            .unwrap();
    let mut stack = NnueStack::new();
    stack.refresh(&b, &n);
    check(&mut stack, &b, &n);
}

#[test]
fn direct_rays_and_skipped_stack_words() {
    let n = NnueNet::embedded();
    // Both endpoints on one ray from the fixed rook. The new blocker
    // can be closer, farther or a replacement on the captured square.
    for (fen, mv) in [
        ("7k/8/8/8/r1R3b1/8/8/7K w - - 0 1", "c4f4"),
        ("7k/8/8/8/r4Rb1/8/8/7K w - - 0 1", "f4c4"),
        ("7k/8/8/8/r1R3b1/8/8/7K w - - 0 1", "c4g4"),
        ("7k/P7/8/8/r7/8/8/7K w - - 0 1", "a7a8q"),
        ("6k1/8/8/r2pP2R/8/8/8/7K w - d6 0 1", "e5d6"),
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1"),
        ("7k/8/8/8/r1K3B1/8/8/8 w - - 0 1", "c4d3"),
    ] {
        line(&n, fen, mv);
    }
    let mut b = Board::startpos();
    let mut s = NnueStack::new();
    s.refresh(&b, &n);
    for i in 0..177 {
        let m = find_legal_move_uci(&mut b, ["g1f3", "g8f6", "f3g1", "f6g8"][i % 4]).unwrap();
        play(&mut b, &mut s, &n, m);
        if i == 3 || i == 176 {
            check(&mut s, &b, &n);
        }
    }
    for _ in 0..177 {
        undo(&mut b, &mut s);
        check(&mut s, &b, &n);
    }
    let mv = find_legal_move_uci(&mut b, "e2e4").unwrap();
    s.push_move(&b, mv, &n);
    let other = find_legal_move_uci(&mut b, "d2d4").unwrap();
    b.make_move(other);
    check(&mut s, &b, &n);
}

// A single active row can invalidate the proof mid-line. Finny entries
// must retain residues, and descendants must skip the clipped parent.
#[test]
fn active_certificate_fallback_and_recovery() {
    let mut bytes = NnueNet::embedded().serialize_to_bytes();
    let board = Board::startpos();
    let king = board.pieces[5].trailing_zeros() as u8;
    let row = Perspective::new(0, king, &BUCKET_LAYOUT).psq(0, 28); // White pawn e4
    let offset = TTNN_HEADER_BYTES + row * H * 2;
    bytes[offset..offset + 2].copy_from_slice(&i16::MAX.to_le_bytes());
    bytes[offset + 2..offset + 4].copy_from_slice(&i16::MIN.to_le_bytes());
    let net = NnueNet::load_from_bytes(&bytes, "active proof".into()).unwrap();
    assert!(net.uses_wide_accumulators());
    let mut s = NnueStack::new();
    let mut b = board;
    s.refresh(&b, &net);
    check(&mut s, &b, &net);
    assert!(s.cached());
    for (uci, ok) in [("e2e4", false), ("d7d5", false), ("e4d5", true)] {
        let mv = find_legal_move_uci(&mut b, uci).unwrap();
        play(&mut b, &mut s, &net, mv);
        check(&mut s, &b, &net);
        assert_eq!(s.cached(), ok);
    }
    for ok in [false, false, true] {
        undo(&mut b, &mut s);
        check(&mut s, &b, &net);
        assert_eq!(s.cached(), ok);
    }
}
