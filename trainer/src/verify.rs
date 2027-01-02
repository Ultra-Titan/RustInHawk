use crate::{
    chess::{Board, STARTPOS_FEN},
    eval::nnue::*,
    export::export_ttnn_v3,
    inputs::*,
    model::Model,
};
pub fn positions() -> Vec<Board> {
    [
        STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "7k/8/5n2/R2pP2r/8/2B5/8/K7 w - d6 0 1",
        "k7/8/2b5/8/r2Pp2R/5N2/8/7K b - d3 0 1",
        "1r5k/P7/8/8/8/8/8/7K w - - 0 1",
        "7k/8/8/8/8/8/p7/1R5K b - - 0 1",
        "3k4/7p/8/8/8/8/P7/3K4 w - - 0 1",
        "r5k1/1p3pp1/2n5/4P3/2P5/5Q2/1P4PP/3K4 w - - 0 1",
        "3k4/1p4pp/5q2/2p5/4p3/2N5/1P3PP1/R5K1 b - - 0 1",
        "7k/8/8/8/8/8/8/K7 b - - 0 1",
        "k7/8/8/8/8/8/8/7K w - - 0 1",
        "4k3/pppp4/8/8/8/8/4PPPP/4K3 b - - 0 1",
        "4k3/pppppp2/8/8/8/8/2PPPPPP/4K3 w - - 0 1",
        "4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 b - - 0 1",
        "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
        "r1b1kb1r/pppppppp/8/8/8/8/PPPPPPPP/R1B1KB1R b KQkq - 0 1",
        "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1",
        "rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP2BPPP/R1BQK2R b KQ - 3 6",
        "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
        "2k5/pppppppp/qqq5/8/8/5QQQ/PPPPPPPP/5K2 b - - 0 1",
        "6k1/8/8/r2pP2R/8/8/8/7K w - d6 0 1",
        "7k/5K2/6Q1/8/8/8/P7/8 b - - 0 1",
    ]
    .iter()
    .map(|f| Board::from_fen(f).unwrap())
    .collect()
}
pub fn parity() {
    let boards = positions();
    let data: Vec<_> = boards.iter().map(convert).collect();
    let mut m = Model::new(2.6);
    m.feed(&data, 0.);
    let predictions = m.predict();
    let bytes = export_ttnn_v3(&m).unwrap();
    assert_eq!(bytes.len(), 46_787_776);
    let net = NnueNet::load_from_bytes(&bytes, "parity".into()).unwrap();
    assert_eq!(net.flags(), 3);
    let mut buckets = 0;
    let mut errors = vec![];
    for ((b, d), p) in boards.iter().zip(data).zip(predictions) {
        let mut got: [Vec<usize>; 7] = Default::default();
        extract(d, |g, i| got[g].push(i));
        for g in &mut got {
            g.sort_unstable();
        }
        let ids = dump_active_features(b, &net);
        for c in 0..2 {
            let v = &ids[c ^ b.side.index()];
            let mut main = v.psq.clone();
            main.extend(v.pp.iter().map(|i| i + NNUE_PSQ_FEATURES));
            assert_eq!(got[3 * c], main);
            assert_eq!(
                got[3 * c + 1],
                v.psq.iter().map(|i| i % 768).collect::<Vec<_>>()
            );
            assert_eq!(got[3 * c + 2], v.threats);
        }
        assert_eq!(got[6], [output_bucket(b)]);
        buckets |= 1 << got[6][0];
        let expected = p * NNUE_SCALE as f32 * CALIBRATION_PERCENT as f32 / 100.;
        let delta = (expected - evaluate_static(b, &net) as f32).abs();
        assert!(delta <= 15., "{delta} cp");
        errors.push(delta);
    }
    assert_eq!(buckets, 255);
    assert_eq!(errors.len(), 24);
    println!(
        "24/24 feature parity, both POVs, buckets 0..7, {} bytes flags={} max={:.6} mean={:.6} cp",
        bytes.len(),
        net.flags(),
        errors.iter().copied().fold(0f32, f32::max),
        errors.iter().sum::<f32>() / 24.
    );
}
