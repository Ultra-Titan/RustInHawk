//! Bitboard constants, 16-bit `Move` encoding, Zobrist keys, and magic slider attack tables.

use std::sync::OnceLock;
pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_B: u64 = FILE_A << 1;
pub const FILE_C: u64 = FILE_A << 2;
pub const FILE_D: u64 = FILE_A << 3;
pub const FILE_E: u64 = FILE_A << 4;
pub const FILE_F: u64 = FILE_A << 5;
pub const FILE_G: u64 = FILE_A << 6;
pub const FILE_H: u64 = FILE_A << 7;
pub const FILES: [u64; 8] = [
    FILE_A, FILE_B, FILE_C, FILE_D, FILE_E, FILE_F, FILE_G, FILE_H,
];
pub const NOT_FILE_A: u64 = !FILE_A;
pub const NOT_FILE_H: u64 = !FILE_H;
pub const NOT_FILE_AB: u64 = !(FILE_A | FILE_B);
pub const NOT_FILE_GH: u64 = !(FILE_G | FILE_H);
pub const RANK_1: u64 = 0x0000_0000_0000_00FF;
pub const RANK_2: u64 = RANK_1 << 8;
pub const RANK_3: u64 = RANK_1 << 16;
pub const RANK_4: u64 = RANK_1 << 24;
pub const RANK_5: u64 = RANK_1 << 32;
pub const RANK_6: u64 = RANK_1 << 40;
pub const RANK_7: u64 = RANK_1 << 48;
pub const RANK_8: u64 = RANK_1 << 56;
pub const RANKS: [u64; 8] = [
    RANK_1, RANK_2, RANK_3, RANK_4, RANK_5, RANK_6, RANK_7, RANK_8,
];
// a1 (sq 0, rank 0 + file 0 = even) is a dark square
pub const DARK_SQUARES: u64 = 0xAA55_AA55_AA55_AA55;
pub const LIGHT_SQUARES: u64 = 0x55AA_55AA_55AA_55AA;
pub const CASTLE_WK: u8 = 1 << 0;
pub const CASTLE_WQ: u8 = 1 << 1;
pub const CASTLE_BK: u8 = 1 << 2;
pub const CASTLE_BQ: u8 = 1 << 3;
pub const CASTLE_ALL: u8 = CASTLE_WK | CASTLE_WQ | CASTLE_BK | CASTLE_BQ;
pub const CASTLE_MASK: [u8; 64] = {
    let mut m = [CASTLE_ALL; 64];
    m[0] &= !CASTLE_WQ; // a1
    m[4] &= !(CASTLE_WK | CASTLE_WQ); // e1
    m[7] &= !CASTLE_WK; // h1
    m[56] &= !CASTLE_BQ; // a8
    m[60] &= !(CASTLE_BK | CASTLE_BQ); // e8
    m[63] &= !CASTLE_BK; // h8
    m
};
#[inline(always)]
pub const fn sq_file(sq: u8) -> u8 {
    sq & 7
}
#[inline(always)]
pub const fn sq_rank(sq: u8) -> u8 {
    sq >> 3
}
#[inline(always)]
pub const fn make_sq(file: u8, rank: u8) -> u8 {
    (rank << 3) | file
}
#[inline(always)]
pub const fn sq_bb(sq: u8) -> u64 {
    1u64 << sq
}
#[inline(always)]
pub fn pop_lsb(bb: &mut u64) -> u8 {
    let sq = bb.trailing_zeros() as u8;
    *bb &= *bb - 1;
    sq
}
pub fn sq_to_str(sq: u8) -> String {
    let f = (b'a' + sq_file(sq)) as char;
    let r = (b'1' + sq_rank(sq)) as char;
    let mut s = String::with_capacity(2);
    s.push(f);
    s.push(r);
    s
}
pub fn str_to_sq(s: &str) -> Option<u8> {
    let bytes = s.as_bytes();
    if bytes.len() != 2 {
        return None;
    }
    let f = bytes[0];
    let r = bytes[1];
    if (b'a'..=b'h').contains(&f) && (b'1'..=b'8').contains(&r) {
        Some(make_sq(f - b'a', r - b'1'))
    } else {
        None
    }
}
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Color {
    White = 0,
    Black = 1,
}
impl Color {
    #[inline(always)]
    pub const fn flip(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }
    #[inline(always)]
    pub const fn index(self) -> usize {
        self as usize
    }
    pub const fn name(self) -> &'static str {
        match self {
            Color::White => "White",
            Color::Black => "Black",
        }
    }
}
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PieceKind {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}
impl PieceKind {
    pub const ALL: [PieceKind; 6] = [
        PieceKind::Pawn,
        PieceKind::Knight,
        PieceKind::Bishop,
        PieceKind::Rook,
        PieceKind::Queen,
        PieceKind::King,
    ];
    #[inline(always)]
    pub const fn index(self) -> usize {
        self as usize
    }
    #[inline(always)]
    pub const fn from_index(idx: usize) -> PieceKind {
        match idx {
            0 => PieceKind::Pawn,
            1 => PieceKind::Knight,
            2 => PieceKind::Bishop,
            3 => PieceKind::Rook,
            4 => PieceKind::Queen,
            _ => PieceKind::King,
        }
    }
    pub const fn to_san_char(self) -> char {
        match self {
            PieceKind::Pawn => 'P',
            PieceKind::Knight => 'N',
            PieceKind::Bishop => 'B',
            PieceKind::Rook => 'R',
            PieceKind::Queen => 'Q',
            PieceKind::King => 'K',
        }
    }
    pub const fn to_uci_promo_char(self) -> char {
        match self {
            PieceKind::Knight => 'n',
            PieceKind::Bishop => 'b',
            PieceKind::Rook => 'r',
            PieceKind::Queen => 'q',
            _ => 'q',
        }
    }
    pub const fn from_char(c: char) -> Option<PieceKind> {
        match c {
            'P' | 'p' => Some(PieceKind::Pawn),
            'N' | 'n' => Some(PieceKind::Knight),
            'B' | 'b' => Some(PieceKind::Bishop),
            'R' | 'r' => Some(PieceKind::Rook),
            'Q' | 'q' => Some(PieceKind::Queen),
            'K' | 'k' => Some(PieceKind::King),
            _ => None,
        }
    }
    #[inline(always)]
    pub const fn material_cp(self) -> i32 {
        match self {
            PieceKind::Pawn => 100,
            PieceKind::Knight => 320,
            PieceKind::Bishop => 330,
            PieceKind::Rook => 500,
            PieceKind::Queen => 900,
            PieceKind::King => 20000,
        }
    }
    #[inline(always)]
    pub const fn material_pawns(self) -> i32 {
        match self {
            PieceKind::Pawn => 1,
            PieceKind::Knight => 3,
            PieceKind::Bishop => 3,
            PieceKind::Rook => 5,
            PieceKind::Queen => 9,
            PieceKind::King => 0,
        }
    }
}
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Piece {
    pub color: Color,
    pub kind: PieceKind,
}
impl Piece {
    #[inline(always)]
    pub const fn new(color: Color, kind: PieceKind) -> Self {
        Self { color, kind }
    }
    #[inline(always)]
    pub const fn index12(self) -> usize {
        self.color.index() * 6 + self.kind.index()
    }
    #[inline(always)]
    pub const fn from_index12(idx: usize) -> Self {
        let color = if idx < 6 { Color::White } else { Color::Black };
        let kind = PieceKind::from_index(idx % 6);
        Self { color, kind }
    }
    pub const fn to_fen_char(self) -> char {
        let c = self.kind.to_san_char();
        match self.color {
            Color::White => c,
            Color::Black => c.to_ascii_lowercase(),
        }
    }
    pub const fn from_fen_char(c: char) -> Option<Self> {
        let color = if c.is_ascii_uppercase() {
            Color::White
        } else if c.is_ascii_lowercase() {
            Color::Black
        } else {
            return None;
        };
        match PieceKind::from_char(c) {
            Some(kind) => Some(Self { color, kind }),
            None => None,
        }
    }
}
// Compact 16-bit Move encoding:
// bits 0..6:  from square (0..63)
// bits 6..12: to square (0..63)
// bits 12..16: move flags
pub const FLAG_QUIET: u8 = 0;
pub const FLAG_DOUBLE_PAWN: u8 = 1;
pub const FLAG_KING_CASTLE: u8 = 2;
pub const FLAG_QUEEN_CASTLE: u8 = 3;
pub const FLAG_CAPTURE: u8 = 4;
pub const FLAG_EP_CAPTURE: u8 = 5;
pub const FLAG_PROMO_N: u8 = 8;
pub const FLAG_PROMO_B: u8 = 9;
pub const FLAG_PROMO_R: u8 = 10;
pub const FLAG_PROMO_Q: u8 = 11;
pub const FLAG_PROMO_CAP_N: u8 = 12;
pub const FLAG_PROMO_CAP_B: u8 = 13;
pub const FLAG_PROMO_CAP_R: u8 = 14;
pub const FLAG_PROMO_CAP_Q: u8 = 15;
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct Move(pub u16);
impl Move {
    pub const NONE: Move = Move(0);
    #[inline(always)]
    pub const fn new(from: u8, to: u8, flags: u8) -> Self {
        Move((from as u16) | ((to as u16) << 6) | ((flags as u16) << 12))
    }
    #[inline(always)]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }
    #[inline(always)]
    pub const fn from_sq(self) -> u8 {
        (self.0 & 0x3F) as u8
    }
    #[inline(always)]
    pub const fn to_sq(self) -> u8 {
        ((self.0 >> 6) & 0x3F) as u8
    }
    #[inline(always)]
    pub const fn flags(self) -> u8 {
        (self.0 >> 12) as u8
    }
    #[inline(always)]
    pub const fn is_capture(self) -> bool {
        (self.flags() & 4) != 0
    }
    #[inline(always)]
    pub const fn is_promotion(self) -> bool {
        (self.flags() & 8) != 0
    }
    #[inline(always)]
    pub const fn is_ep(self) -> bool {
        self.flags() == FLAG_EP_CAPTURE
    }
    #[inline(always)]
    pub const fn is_double_pawn(self) -> bool {
        self.flags() == FLAG_DOUBLE_PAWN
    }
    #[inline(always)]
    pub const fn is_castle(self) -> bool {
        let f = self.flags();
        f == FLAG_KING_CASTLE || f == FLAG_QUEEN_CASTLE
    }
    #[inline(always)]
    pub const fn is_tactical(self) -> bool {
        self.is_capture() || self.is_promotion()
    }
    #[inline(always)]
    pub const fn promotion_piece(self) -> Option<PieceKind> {
        if !self.is_promotion() {
            return None;
        }
        Some(match self.flags() & 3 {
            0 => PieceKind::Knight,
            1 => PieceKind::Bishop,
            2 => PieceKind::Rook,
            _ => PieceKind::Queen,
        })
    }
    pub fn to_uci(self) -> String {
        if self.is_none() {
            return "0000".to_string();
        }
        let mut s = String::with_capacity(5);
        s.push((b'a' + sq_file(self.from_sq())) as char);
        s.push((b'1' + sq_rank(self.from_sq())) as char);
        s.push((b'a' + sq_file(self.to_sq())) as char);
        s.push((b'1' + sq_rank(self.to_sq())) as char);
        if let Some(promo) = self.promotion_piece() {
            s.push(promo.to_uci_promo_char());
        }
        s
    }
}
// Deterministic SplitMix64 PRNG for Zobrist keys & Magic bitboard generation
#[derive(Clone)]
pub struct SplitMix64 {
    state: u64,
}
impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    #[inline(always)]
    pub fn next_sparse(&mut self) -> u64 {
        self.next_u64() & self.next_u64() & self.next_u64()
    }
}
pub struct ZobristKeys {
    pub piece_sq: [[u64; 64]; 12],
    pub side: u64,
    pub castling: [u64; 16],
    pub ep_file: [u64; 8],
}
static ZOBRIST: OnceLock<ZobristKeys> = OnceLock::new();
pub fn zobrist() -> &'static ZobristKeys {
    ZOBRIST.get_or_init(|| {
        let mut rng = SplitMix64::new(0x5449_5441_4E5F_4348); // Fixed Zobrist PRNG seed
        let mut piece_sq = [[0u64; 64]; 12];
        for p in 0..12 {
            for sq in 0..64 {
                piece_sq[p][sq] = rng.next_u64();
            }
        }
        let side = rng.next_u64();
        let mut castling = [0u64; 16];
        for c in 0..16 {
            castling[c] = rng.next_u64();
        }
        let mut ep_file = [0u64; 8];
        for f in 0..8 {
            ep_file[f] = rng.next_u64();
        }
        ZobristKeys {
            piece_sq,
            side,
            castling,
            ep_file,
        }
    })
}
#[derive(Copy, Clone)]
struct MagicEntry {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: usize,
}
pub struct AttackTables {
    pub pawn_attacks: [[u64; 64]; 2],
    pub knight_attacks: [u64; 64],
    pub king_attacks: [u64; 64],
    pub king_zone: [u64; 64],
    pub between: [[u64; 64]; 64],
    pub line: [[u64; 64]; 64],
    /// Squares strictly past the second square, looking from the first.
    pub ray_beyond: [[u64; 64]; 64],
    pub passed_mask: [[u64; 64]; 2],
    pub adjacent_files: [u64; 8],
    rook_magics: [MagicEntry; 64],
    bishop_magics: [MagicEntry; 64],
    rook_table: Vec<u64>,
    bishop_table: Vec<u64>,
}
static ATTACKS: OnceLock<AttackTables> = OnceLock::new();
#[inline(always)]
pub fn attacks() -> &'static AttackTables {
    ATTACKS.get_or_init(AttackTables::init)
}
impl AttackTables {
    fn init() -> Self {
        let mut pawn_attacks = [[0u64; 64]; 2];
        let mut knight_attacks = [0u64; 64];
        let mut king_attacks = [0u64; 64];
        let mut king_zone = [0u64; 64];
        let mut passed_mask = [[0u64; 64]; 2];
        let mut adjacent_files = [0u64; 8];
        for f in 0..8 {
            if f > 0 {
                adjacent_files[f] |= FILES[f - 1];
            }
            if f < 7 {
                adjacent_files[f] |= FILES[f + 1];
            }
        }
        for sq in 0..64u8 {
            let b = sq_bb(sq);
            let r = sq_rank(sq) as i32;
            let f = sq_file(sq) as i32;
            // Pawn attacks
            pawn_attacks[0][sq as usize] = ((b & NOT_FILE_A) << 7) | ((b & NOT_FILE_H) << 9);
            pawn_attacks[1][sq as usize] = ((b & NOT_FILE_A) >> 9) | ((b & NOT_FILE_H) >> 7);
            // Knight attacks
            let k_offsets = [
                (-2, -1),
                (-2, 1),
                (-1, -2),
                (-1, 2),
                (1, -2),
                (1, 2),
                (2, -1),
                (2, 1),
            ];
            let mut kn = 0u64;
            for (dr, df) in k_offsets {
                let nr = r + dr;
                let nf = f + df;
                if (0..8).contains(&nr) && (0..8).contains(&nf) {
                    kn |= sq_bb(make_sq(nf as u8, nr as u8));
                }
            }
            knight_attacks[sq as usize] = kn;
            // King attacks
            let mut kg = 0u64;
            for dr in -1..=1 {
                for df in -1..=1 {
                    if dr == 0 && df == 0 {
                        continue;
                    }
                    let nr = r + dr;
                    let nf = f + df;
                    if (0..8).contains(&nr) && (0..8).contains(&nf) {
                        kg |= sq_bb(make_sq(nf as u8, nr as u8));
                    }
                }
            }
            king_attacks[sq as usize] = kg;
            // Extended king safety zone (king + ring + 1 rank forward/backward)
            let mut kz = kg | b;
            for dr in -2..=2 {
                for df in -1..=1 {
                    let nr = r + dr;
                    let nf = f + df;
                    if (0..8).contains(&nr) && (0..8).contains(&nf) {
                        kz |= sq_bb(make_sq(nf as u8, nr as u8));
                    }
                }
            }
            king_zone[sq as usize] = kz;
            // Passed pawn masks (file + adjacent files strictly ahead)
            let file_span = FILES[f as usize] | adjacent_files[f as usize];
            let mut w_ahead = 0u64;
            for rr in (r + 1)..8 {
                w_ahead |= RANKS[rr as usize];
            }
            passed_mask[0][sq as usize] = file_span & w_ahead;
            let mut b_ahead = 0u64;
            for rr in 0..r {
                b_ahead |= RANKS[rr as usize];
            }
            passed_mask[1][sq as usize] = file_span & b_ahead;
        }
        // Between and Line tables
        let mut between = [[0u64; 64]; 64];
        let mut line = [[0u64; 64]; 64];
        let mut ray_beyond = [[0u64; 64]; 64];
        for s1 in 0..64u8 {
            for s2 in 0..64u8 {
                if s1 == s2 {
                    continue;
                }
                let r1 = sq_rank(s1) as i32;
                let f1 = sq_file(s1) as i32;
                let r2 = sq_rank(s2) as i32;
                let f2 = sq_file(s2) as i32;
                let dr = r2 - r1;
                let df = f2 - f1;
                if r1 == r2 || f1 == f2 || dr.abs() == df.abs() {
                    let sr = dr.signum();
                    let sf = df.signum();
                    // Between (strictly exclusive)
                    let mut cr = r1 + sr;
                    let mut cf = f1 + sf;
                    let mut btw = 0u64;
                    while cr != r2 || cf != f2 {
                        btw |= sq_bb(make_sq(cf as u8, cr as u8));
                        cr += sr;
                        cf += sf;
                    }
                    between[s1 as usize][s2 as usize] = btw;
                    // Full line through s1 and s2
                    let mut ln = sq_bb(s1);
                    let mut lr = r1 + sr;
                    let mut lf = f1 + sf;
                    while (0..8).contains(&lr) && (0..8).contains(&lf) {
                        ln |= sq_bb(make_sq(lf as u8, lr as u8));
                        lr += sr;
                        lf += sf;
                    }
                    ray_beyond[s1 as usize][s2 as usize] = ln & !(btw | sq_bb(s1) | sq_bb(s2));
                    let mut lr = r1 - sr;
                    let mut lf = f1 - sf;
                    while (0..8).contains(&lr) && (0..8).contains(&lf) {
                        ln |= sq_bb(make_sq(lf as u8, lr as u8));
                        lr -= sr;
                        lf -= sf;
                    }
                    line[s1 as usize][s2 as usize] = ln;
                }
            }
        }
        // Build magic bitboard tables deterministically.
        let mut rng = SplitMix64::new(0x004D_4147_4943_5F31);
        let (rook_magics, rook_table) = Self::build_magics(false, &mut rng);
        let (bishop_magics, bishop_table) = Self::build_magics(true, &mut rng);
        AttackTables {
            pawn_attacks,
            knight_attacks,
            king_attacks,
            king_zone,
            between,
            line,
            ray_beyond,
            passed_mask,
            adjacent_files,
            rook_magics,
            bishop_magics,
            rook_table,
            bishop_table,
        }
    }
    fn rook_mask(sq: u8) -> u64 {
        let r = sq_rank(sq);
        let f = sq_file(sq);
        let mut mask = 0u64;
        for rr in (r + 1)..7 {
            mask |= sq_bb(make_sq(f, rr));
        }
        for rr in 1..r {
            mask |= sq_bb(make_sq(f, rr));
        }
        for ff in (f + 1)..7 {
            mask |= sq_bb(make_sq(ff, r));
        }
        for ff in 1..f {
            mask |= sq_bb(make_sq(ff, r));
        }
        mask
    }
    fn bishop_mask(sq: u8) -> u64 {
        let r = sq_rank(sq) as i32;
        let f = sq_file(sq) as i32;
        let mut mask = 0u64;
        for (dr, df) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
            let mut cr = r + dr;
            let mut cf = f + df;
            while cr > 0 && cr < 7 && cf > 0 && cf < 7 {
                mask |= sq_bb(make_sq(cf as u8, cr as u8));
                cr += dr;
                cf += df;
            }
        }
        mask
    }
    fn slider_attacks_slow(sq: u8, occ: u64, is_bishop: bool) -> u64 {
        let r = sq_rank(sq) as i32;
        let f = sq_file(sq) as i32;
        let dirs: [(i32, i32); 4] = if is_bishop {
            [(1, 1), (1, -1), (-1, 1), (-1, -1)]
        } else {
            [(1, 0), (-1, 0), (0, 1), (0, -1)]
        };
        let mut atk = 0u64;
        for (dr, df) in dirs {
            let mut cr = r + dr;
            let mut cf = f + df;
            while (0..8).contains(&cr) && (0..8).contains(&cf) {
                let b = sq_bb(make_sq(cf as u8, cr as u8));
                atk |= b;
                if (occ & b) != 0 {
                    break;
                }
                cr += dr;
                cf += df;
            }
        }
        atk
    }
    fn build_magics(is_bishop: bool, rng: &mut SplitMix64) -> ([MagicEntry; 64], Vec<u64>) {
        let mut entries = [MagicEntry {
            mask: 0,
            magic: 0,
            shift: 0,
            offset: 0,
        }; 64];
        let mut table = Vec::with_capacity(if is_bishop { 5248 } else { 102400 });
        let mut subsets = vec![0u64; 4096];
        let mut ref_atks = vec![0u64; 4096];
        let mut used_atk = vec![0u64; 4096];
        let mut used_epoch = vec![0u32; 4096];
        let mut epoch: u32 = 0;
        for sq in 0..64u8 {
            let mask = if is_bishop {
                Self::bishop_mask(sq)
            } else {
                Self::rook_mask(sq)
            };
            let bits = mask.count_ones();
            let shift = 64 - bits;
            let size = 1usize << bits;
            // Enumerate all occupancy subsets via Carry-Rippler
            let mut count = 0usize;
            let mut sub = 0u64;
            loop {
                subsets[count] = sub;
                ref_atks[count] = Self::slider_attacks_slow(sq, sub, is_bishop);
                count += 1;
                sub = sub.wrapping_sub(mask) & mask;
                if sub == 0 {
                    break;
                }
            }
            let offset = table.len();
            table.resize(offset + size, 0u64);
            let magic = loop {
                let cand = rng.next_sparse();
                if bits >= 6 && (mask.wrapping_mul(cand) & 0xFF00_0000_0000_0000).count_ones() < 6 {
                    continue;
                }
                epoch = epoch.wrapping_add(1);
                if epoch == 0 {
                    used_epoch.fill(0);
                    epoch = 1;
                }
                let mut ok = true;
                for i in 0..count {
                    let idx = (subsets[i].wrapping_mul(cand) >> shift) as usize;
                    if used_epoch[idx] != epoch {
                        used_epoch[idx] = epoch;
                        used_atk[idx] = ref_atks[i];
                    } else if used_atk[idx] != ref_atks[i] {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    for i in 0..count {
                        let idx = (subsets[i].wrapping_mul(cand) >> shift) as usize;
                        table[offset + idx] = ref_atks[i];
                    }
                    break cand;
                }
            };
            entries[sq as usize] = MagicEntry {
                mask,
                magic,
                shift,
                offset,
            };
        }
        (entries, table)
    }
    #[inline(always)]
    pub fn pawn_attacks(&self, color: Color, sq: u8) -> u64 {
        self.pawn_attacks[color.index()][sq as usize]
    }
    #[inline(always)]
    pub fn knight_attacks(&self, sq: u8) -> u64 {
        self.knight_attacks[sq as usize]
    }
    #[inline(always)]
    pub fn king_attacks(&self, sq: u8) -> u64 {
        self.king_attacks[sq as usize]
    }
    #[inline(always)]
    pub fn rook_attacks(&self, sq: u8, occ: u64) -> u64 {
        let e = &self.rook_magics[sq as usize];
        let idx = ((occ & e.mask).wrapping_mul(e.magic) >> e.shift) as usize;
        unsafe { *self.rook_table.get_unchecked(e.offset + idx) }
    }
    #[inline(always)]
    pub fn bishop_attacks(&self, sq: u8, occ: u64) -> u64 {
        let e = &self.bishop_magics[sq as usize];
        let idx = ((occ & e.mask).wrapping_mul(e.magic) >> e.shift) as usize;
        unsafe { *self.bishop_table.get_unchecked(e.offset + idx) }
    }
    #[inline(always)]
    pub fn queen_attacks(&self, sq: u8, occ: u64) -> u64 {
        self.rook_attacks(sq, occ) | self.bishop_attacks(sq, occ)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_magic_bitboards_match_slow_rays() {
        let tbl = attacks();
        let mut rng = SplitMix64::new(0xDEADBEEF_CAFEBABE);
        for sq in 0..64u8 {
            for _ in 0..64 {
                let occ = rng.next_u64();
                assert_eq!(
                    tbl.rook_attacks(sq, occ),
                    AttackTables::slider_attacks_slow(sq, occ, false),
                    "Rook attack mismatch on sq {}",
                    sq
                );
                assert_eq!(
                    tbl.bishop_attacks(sq, occ),
                    AttackTables::slider_attacks_slow(sq, occ, true),
                    "Bishop attack mismatch on sq {}",
                    sq
                );
            }
        }
    }
    #[test]
    fn test_move_encoding_roundtrip() {
        let m = Move::new(12, 28, FLAG_DOUBLE_PAWN);
        assert_eq!(m.from_sq(), 12);
        assert_eq!(m.to_sq(), 28);
        assert!(m.is_double_pawn());
        assert!(!m.is_capture());
        assert_eq!(m.to_uci(), "e2e4");
        let promo = Move::new(52, 61, FLAG_PROMO_CAP_Q);
        assert!(promo.is_capture());
        assert!(promo.is_promotion());
        assert_eq!(promo.promotion_piece(), Some(PieceKind::Queen));
        assert_eq!(promo.to_uci(), "e7f8q");
    }

    #[test]
    fn slider_square_bounds() {
        assert!(std::panic::catch_unwind(|| attacks().rook_attacks(64, 0)).is_err());
        assert!(std::panic::catch_unwind(|| attacks().bishop_attacks(255, 0)).is_err());
    }
}
