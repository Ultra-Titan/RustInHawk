//! Canonical TTNN v3 feature indices shared with the trainer.
//! Squares use a1=0 through h8=63 and pieces use PNBRQKpnbrqk=0..11.
//! Orient ranks for Black, then mirror files by the friendly king's flank.
//! Piece-square, unordered pawn-pair and directed threat IDs are tensor-local.
//! Threats include defenses but exclude kings at either endpoint.

pub const NNUE_INPUT_BUCKETS: usize = 16;
pub const NNUE_INPUT_SIZE: usize = 768;
pub const NNUE_PSQ_FEATURES: usize = NNUE_INPUT_BUCKETS * NNUE_INPUT_SIZE;
pub const NNUE_PP_FEATURES: usize = (8 * 15 + 7 * 36) * 4;
pub const NNUE_THREAT_FEATURES: usize = 63_688;
pub const NNUE_OUTPUT_BUCKETS: usize = 8;

// Fold files about d/e. Give the home ranks finer resolution.
#[rustfmt::skip]
pub const BUCKET_LAYOUT: [u8;64] = [
    0,1,2,3,3,2,1,0,
    4,5,6,7,7,6,5,4,
    8,9,10,11,11,10,9,8,
    8,9,10,11,11,10,9,8,
    12,12,13,13,13,13,12,12,
    12,12,13,13,13,13,12,12,
    14,14,15,15,15,15,14,14,
    14,14,15,15,15,15,14,14,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Perspective {
    pov: usize,
    flip: u8,
    pub bucket: usize,
    pub mirrored: bool,
}

impl Perspective {
    pub fn new(pov: usize, king: u8, layout: &[u8; 64]) -> Self {
        let vertical = if pov == 1 { 56 } else { 0 };
        let k = king ^ vertical;
        let mirrored = k & 4 != 0;
        Self {
            pov,
            flip: vertical ^ if mirrored { 7 } else { 0 },
            bucket: layout[k as usize] as usize,
            mirrored,
        }
    }
    #[inline(always)]
    fn code(self, piece: usize, sq: u8) -> usize {
        let relative = if self.pov == 0 {
            piece
        } else if piece >= 6 {
            piece - 6
        } else {
            piece + 6
        };
        relative * 64 + (sq ^ self.flip) as usize
    }
    #[inline(always)]
    pub fn psq(self, piece: usize, sq: u8) -> usize {
        self.bucket * NNUE_INPUT_SIZE + self.code(piece, sq)
    }

    /// Sort by oriented square. Same file uses C(6,2) rank pairs per file.
    /// Adjacent files use 6x6 ranks in left/right order. Low bits are colors.
    #[inline(always)]
    pub fn pawn_pair(self, a: u8, ca: usize, b: u8, cb: usize) -> Option<usize> {
        let x = (a ^ self.flip) as usize;
        let y = (b ^ self.flip) as usize;
        let base = PAIR_BASE[x][y];
        let (first, second) = if x < y { (ca, cb) } else { (cb, ca) };
        (base != u16::MAX).then_some(base as usize + ((first * 2 + second) ^ (3 * self.pov)))
    }
    /// Emit edges from a non-king attacker. Callers supply legal geometry,
    /// occupied non-king endpoints and PNBRQKpnbrqk codes (12 = empty).
    #[inline(always)]
    pub fn emit_edges(
        self,
        attacker: usize,
        from: u8,
        mut targets: u64,
        mail: &[u8; 64],
        mut emit: impl FnMut(usize),
    ) {
        const MAP: [[usize; 12]; 2] = [
            [0, 1, 2, 3, 4, 10, 5, 6, 7, 8, 9, 10],
            [5, 6, 7, 8, 9, 10, 0, 1, 2, 3, 4, 10],
        ];
        let map = &MAP[self.pov];
        let row = map[attacker] * 64 + (from ^ self.flip) as usize;
        let atk_mask = THREATS.attacks[row];
        let base_row = &THREATS.base[row];
        while targets != 0 {
            let t = targets.trailing_zeros() as usize;
            targets &= targets - 1;
            let v = map[mail[t] as usize];
            let target = 1u64 << ((t as u8) ^ self.flip);
            let mask = atk_mask & victim_mask(v);
            debug_assert_ne!(mask & target, 0);
            emit(base_row[v] as usize + (mask & (target - 1)).count_ones() as usize);
        }
    }
    /// Enumerate physical targets once for the white and black views.
    #[inline(always)]
    pub(crate) fn dual_edges(
        views: [Self; 2],
        from: u8,
        mut targets: u64,
        mail: &[u8; 64],
        mut emit: impl FnMut([usize; 2]),
    ) {
        const MAP: [[usize; 2]; 12] = [
            [0, 5],
            [1, 6],
            [2, 7],
            [3, 8],
            [4, 9],
            [10, 10],
            [5, 0],
            [6, 1],
            [7, 2],
            [8, 3],
            [9, 4],
            [10, 10],
        ];
        let attacker = MAP[mail[from as usize] as usize];
        let rows: [_; 2] = std::array::from_fn(|p| {
            let i = attacker[p] * 64 + (from ^ views[p].flip) as usize;
            (&THREATS.base[i], THREATS.attacks[i])
        });
        while targets != 0 {
            let t = targets.trailing_zeros() as usize;
            targets &= targets - 1;
            let victim = MAP[mail[t] as usize];
            let valid = victim_mask(victim[0]);
            emit(std::array::from_fn(|p| {
                let (base, mask) = rows[p];
                let below = (1u64 << (t as u8 ^ views[p].flip)) - 1;
                base[victim[p]] as usize + (mask & valid & below).count_ones() as usize
            }));
        }
    }

    #[inline(always)]
    pub fn threat(self, attacker: usize, from: u8, victim: usize, to: u8) -> Option<usize> {
        // Exclude kings from both axes without changing lexicographic order.
        let ac = self.code(attacker, from);
        let vc = self.code(victim, to);
        let map = [0usize, 1, 2, 3, 4, 10, 5, 6, 7, 8, 9, 10];
        let a = map[ac / 64];
        let v = map[vc / 64];
        if a == 10 || v == 10 {
            return None;
        }
        let row = a * 64 + ac % 64;
        let mask = THREATS.attacks[row] & victim_mask(v);
        let target = 1u64 << (vc % 64);
        if mask & target == 0 {
            return None;
        }
        Some(THREATS.base[row][v] as usize + (mask & (target - 1)).count_ones() as usize)
    }
}

// Precompute geometry only. Color bits follow oriented square order.
static PAIR_BASE: [[u16; 64]; 64] = {
    let mut table = [[u16::MAX; 64]; 64];
    let mut x = 8usize;
    while x < 56 {
        let mut y = x + 1;
        while y < 56 {
            let (f, g) = (x % 8, y % 8);
            let (r, s) = (x / 8 - 1, y / 8 - 1);
            if f.abs_diff(g) <= 1 {
                let pair = if f == g {
                    f * 15 + s * (s - 1) / 2 + r
                } else if f < g {
                    120 + f * 36 + 6 * r + s
                } else {
                    120 + g * 36 + 6 * s + r
                };
                table[x][y] = (pair * 4) as u16;
                table[y][x] = table[x][y];
            }
            y += 1;
        }
        x += 1;
    }
    table
};

pub fn material_bucket(count: u32) -> usize {
    ((count.saturating_sub(2) / 4) as usize).min(NNUE_OUTPUT_BUCKETS - 1)
}

// Lexicographic (attacker code, victim code) on an empty board. Occupancy
// cuts rays at inference time. Both friendly and hostile targets count.
const fn victim_mask(piece: usize) -> u64 {
    if piece == 0 || piece == 5 {
        0x00ff_ffff_ffff_ff00
    } else {
        u64::MAX
    }
}

struct ThreatIndex {
    base: [[u16; 10]; 640],
    attacks: [u64; 640],
}
const _: () = assert!(size_of::<ThreatIndex>() == 17_920);

static THREATS: ThreatIndex = {
    let mut table = ThreatIndex {
        base: [[0; 10]; 640],
        attacks: [0; 640],
    };
    let mut a = 0usize;
    let mut n = 0u16;
    while a < 640 {
        let kind = a / 64;
        let from = a % 64;
        let mut mask = 0;
        if victim_mask(kind) & (1 << from) != 0 {
            let mut to = 0;
            while to < 64 {
                let dx = (from % 8).abs_diff(to % 8);
                let dy = (to / 8) as i32 - (from / 8) as i32;
                let rook = dx == 0 || dy == 0;
                let bishop = dx == dy.unsigned_abs() as usize;
                if from != to
                    && match kind % 5 {
                        0 => dx == 1 && dy == if kind == 0 { 1 } else { -1 },
                        1 => dx * dy.unsigned_abs() as usize == 2,
                        2 => bishop,
                        3 => rook,
                        _ => rook || bishop,
                    }
                {
                    mask |= 1u64 << to;
                }
                to += 1;
            }
        }
        table.attacks[a] = mask;
        let mut v = 0;
        while v < 10 {
            table.base[a][v] = n;
            n += (mask & victim_mask(v)).count_ones() as u16;
            v += 1;
        }
        a += 1;
    }
    assert!(n as usize == NNUE_THREAT_FEATURES);
    table
};

// Independent layout-3 enumeration, compiled only for the compatibility test.
#[cfg(test)]
fn threat_table() -> &'static [u16] {
    use std::sync::OnceLock;
    static TABLE: OnceLock<Box<[u16]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = vec![u16::MAX; 768 * 768];
        let valid = |p: usize| p / 64 % 6 != 5 && (p / 64 % 6 != 0 || (8..56).contains(&(p % 64)));
        let mut n = 0;
        for a in (0..768).filter(|&a| valid(a)) {
            for b in (0..768).filter(|&b| valid(b)) {
                let dx = (a % 8).abs_diff(b % 8);
                let dy = (b % 64 / 8) as i32 - (a % 64 / 8) as i32;
                let rook = dx == 0 || dy == 0;
                let bishop = dx == dy.unsigned_abs() as usize;
                if a % 64 != b % 64
                    && match a / 64 % 6 {
                        0 => dx == 1 && dy == if a < 384 { 1 } else { -1 },
                        1 => dx * dy.unsigned_abs() as usize == 2,
                        2 => bishop,
                        3 => rook,
                        4 => rook || bishop,
                        _ => false,
                    }
                {
                    table[a * 768 + b] = n;
                    n += 1;
                }
            }
        }
        assert_eq!(n as usize, NNUE_THREAT_FEATURES);
        table.into_boxed_slice()
    })
}

#[test]
fn every_threat_id_matches_layout_three() {
    let view = Perspective::new(0, 0, &BUCKET_LAYOUT);
    for (i, &id) in threat_table().iter().enumerate() {
        let (a, b) = (i / 768, i % 768);
        assert_eq!(
            view.threat(a / 64, (a % 64) as u8, b / 64, (b % 64) as u8),
            (id != u16::MAX).then_some(id as usize),
            "{a} -> {b}"
        );
    }
}

#[test]
fn dual_edges_match_each_perspective() {
    for w in [0, 7] {
        for b in [56, 63] {
            let views = [
                Perspective::new(0, w, &BUCKET_LAYOUT),
                Perspective::new(1, b, &BUCKET_LAYOUT),
            ];
            for (i, &id) in threat_table().iter().enumerate() {
                if id == u16::MAX {
                    continue;
                }
                let (a, t) = (i / 768, i % 768);
                let mut mail = [12; 64];
                mail[a % 64] = (a / 64) as u8;
                mail[t % 64] = (t / 64) as u8;
                let from = (a % 64) as u8;
                let to = (t % 64) as u8;
                let mut pair = None;
                Perspective::dual_edges(views, from, 1 << to, &mail, |ids| pair = Some(ids));
                assert_eq!(
                    pair.unwrap(),
                    views.map(|v| v.threat(a / 64, from, t / 64, to).unwrap())
                );
            }
        }
    }
}
