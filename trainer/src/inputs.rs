use crate::{
    chess::{
        bitboard::{attacks, pop_lsb},
        Board, Color,
    },
    eval::features::*,
};
pub use bullet_lib::game::formats::bulletformat::ChessBoard;

// Bullet normalises black-to-move by flipping ranks and swapping colours.
pub fn convert(b: &Board) -> ChessBoard {
    let mut bb = [0; 8];
    bb[..2].copy_from_slice(&b.occ_color);
    for k in 0..6 {
        bb[k + 2] = b.pieces[k] | b.pieces[k + 6];
    }
    ChessBoard::from_raw(bb, b.side as usize, 0, 0.5).unwrap()
}
pub const WIDTH: [usize; 3] = [
    NNUE_PSQ_FEATURES + NNUE_PP_FEATURES,
    768,
    NNUE_THREAT_FEATURES,
];
pub const NNZ: [usize; 3] = [152, 32, 192];
pub const IDS: [&str; 7] = [
    "main",
    "fact",
    "threat",
    "other_main",
    "other_fact",
    "other_threat",
    "bucket",
];
pub fn extract(b: ChessBoard, mut emit: impl FnMut(usize, usize)) {
    let mut pieces = [0; 64];
    let mut kings = [0; 2];
    for (pc, s) in b {
        let p = (pc & 7) as usize + 6 * (pc >> 3) as usize;
        pieces[s as usize] = p;
        if p % 6 == 5 {
            kings[p / 6] = s;
        }
    }
    let views = [0, 1].map(|c| Perspective::new(c, kings[c], &BUCKET_LAYOUT));
    let at = attacks();
    let mut occ = b.occ();
    let mut pawns = 0;
    while occ != 0 {
        let s = pop_lsb(&mut occ);
        let p = pieces[s as usize];
        for (i, v) in views.iter().enumerate() {
            let id = v.psq(p, s);
            emit(3 * i, id);
            emit(3 * i + 1, id % 768);
        }
        let mut edges = match p % 6 {
            0 => {
                let mut prev = pawns;
                while prev != 0 {
                    let t = pop_lsb(&mut prev);
                    for (i, v) in views.iter().enumerate() {
                        if let Some(id) = v.pawn_pair(s, p / 6, t, pieces[t as usize] / 6) {
                            emit(3 * i, NNUE_PSQ_FEATURES + id);
                        }
                    }
                }
                pawns |= 1u64 << s;
                at.pawn_attacks(if p < 6 { Color::White } else { Color::Black }, s)
            }
            1 => at.knight_attacks(s),
            2 => at.bishop_attacks(s, b.occ()),
            3 => at.rook_attacks(s, b.occ()),
            4 => at.queen_attacks(s, b.occ()),
            _ => continue,
        } & b.occ();
        while edges != 0 {
            let t = pop_lsb(&mut edges);
            for (i, v) in views.iter().enumerate() {
                if let Some(id) = v.threat(p, s, pieces[t as usize], t) {
                    emit(3 * i + 2, id);
                }
            }
        }
    }
    emit(6, material_bucket(b.occ().count_ones()));
}
