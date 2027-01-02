//! TTNN v3 is RustInHawk's custom binary NNUE weight format.
//! The 160-byte little-endian header starts with magic `TTNN`, version 3 and
//! header length, followed by flags, Layout 4, dimensions, scales and king map.
//! The payload stores 12,288 piece-square rows, 1,488 pawn-pair rows, one bias
//! row and 63,688 threat rows, then eight 512 → 16 → 32 → 1 heads.
//! Both embedded SB200 and external weights pass the same loader and width checks.
pub use super::features::*;
use crate::chess::{bitboard::*, board::Board};
use std::{
    io::Read,
    path::Path,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock,
    },
};
mod kernels;
mod stack;
pub use stack::{dump_active_features, Accumulator, ActiveFeatures, NnueStack};
#[cfg(test)]
mod tests;

pub const NNUE_HIDDEN_SIZE: usize = 512;
pub const QA: i32 = 255;
pub const NNUE_QA: i32 = QA;
pub const SCALE: i32 = 400;
pub const NNUE_SCALE: i32 = SCALE;
pub const PAIR_SHIFT: u32 = 9;
pub const ACTIVATION_MAX: i32 = 127;
pub const L2: usize = 16;
pub const L3: usize = 32;
pub const L2_SHIFT: u32 = 6;
pub const L3_SHIFT: u32 = 6;
pub const OUT_SCALE: i64 = 16_256;
pub const EVAL_CLAMP: i32 = 25000;

// Layout 4 engine calibration is separate from the serialized quantization scales.
pub const CALIBRATION_PERCENT: i32 = 65;
pub const MAX_STACK_PLY: usize = 160;
pub const TTNN_HEADER_BYTES: usize = 160;
pub const TTNN_FLAG_MIRROR: u32 = 1;
pub const TTNN_FLAG_CERTIFIED_I16: u32 = 1 << 1;
pub const TTNN_FLAGS: u32 = TTNN_FLAG_MIRROR | TTNN_FLAG_CERTIFIED_I16;
pub const TTNN_LAYOUT_ID: u32 = 4;
const H: usize = NNUE_HIDDEN_SIZE;
const HEAD_BYTES: usize = H * L2 + 4 * L2 + L2 * L3 + 4 * L3 + 2 * L3 + 4;
pub const TTNN_V3_FILE_SIZE: usize = TTNN_HEADER_BYTES
    + 2 * H * (NNUE_PSQ_FEATURES + NNUE_PP_FEATURES + 1)
    + H * NNUE_THREAT_FEATURES
    + HEAD_BYTES * NNUE_OUTPUT_BUCKETS;
const _: () = assert!(H % 128 == 0);

// 0..4 magic, 4..96 LE u32 fields in this order, 96..160 king map.
// Tensor order follows serialize_to_bytes. No SIMD padding in the file.
pub fn header(flags: u32) -> Vec<u8> {
    let mut h = b"TTNN".to_vec();
    for x in [
        3,
        TTNN_HEADER_BYTES as u32,
        flags,
        TTNN_LAYOUT_ID,
        NNUE_INPUT_BUCKETS as u32,
        NNUE_INPUT_SIZE as u32,
        NNUE_PSQ_FEATURES as u32,
        NNUE_PP_FEATURES as u32,
        NNUE_THREAT_FEATURES as u32,
        H as u32,
        (H / 2) as u32,
        H as u32,
        L2 as u32,
        L3 as u32,
        NNUE_OUTPUT_BUCKETS as u32,
        NNUE_QA as u32,
        PAIR_SHIFT,
        ACTIVATION_MAX as u32,
        L2_SHIFT,
        L3_SHIFT,
        OUT_SCALE as u32,
        NNUE_SCALE as u32,
        EVAL_CLAMP as u32,
    ] {
        h.extend(x.to_le_bytes());
    }
    h.extend(BUCKET_LAYOUT);
    assert_eq!(h.len(), TTNN_HEADER_BYTES);
    h
}

#[repr(C, align(64))]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct AlignedHidden(pub [i16; H]);
impl AlignedHidden {
    pub const ZERO: Self = Self([0; H]);
}

#[repr(C, align(64))]
#[derive(Clone)]
struct Threat([i8; H]);

// On disk [input][output]. Internally tile four consecutive inputs for
// each output so maddubs + madd produce eight independent i32 lanes.
#[derive(Clone)]
#[repr(C, align(64))]
struct Block<const O: usize>([[i8; 4]; O]);
const _: () = assert!(size_of::<Block<L2>>() == 64 && size_of::<Block<L3>>() == 128);
#[derive(Clone)]
struct Dense<const I: usize, const O: usize> {
    weights: Box<[Block<O>]>,
    bias: [i32; O],
}
impl<const I: usize, const O: usize> Dense<I, O> {
    fn new() -> Self {
        Self {
            weights: vec![Block([[0; 4]; O]); I / 4].into_boxed_slice(),
            bias: [0; O],
        }
    }
    fn weight(&mut self, i: usize, j: usize) -> &mut i8 {
        &mut self.weights[i / 4].0[j][i % 4]
    }
    fn read(&mut self, r: &mut Reader) {
        for i in 0..I {
            for j in 0..O {
                *self.weight(i, j) = r.byte();
            }
        }
        for b in &mut self.bias {
            *b = r.int();
        }
    }
    fn write(&self, w: &mut Vec<u8>) {
        for i in 0..I {
            for j in 0..O {
                w.push(self.weights[i / 4].0[j][i % 4] as u8);
            }
        }
        for &b in &self.bias {
            w.extend(b.to_le_bytes());
        }
    }
}
#[derive(Clone)]
struct Head {
    l2: Dense<H, L2>,
    l3: Dense<L2, L3>,
    out: [i16; L3],
    bias: i32,
}
impl Head {
    fn new() -> Self {
        Self {
            l2: Dense::new(),
            l3: Dense::new(),
            out: [0; L3],
            bias: 0,
        }
    }
}
struct Reader<'a>(&'a [u8]);
impl Reader<'_> {
    fn byte(&mut self) -> i8 {
        let b = self.0[0];
        self.0 = &self.0[1..];
        b as i8
    }
    fn int(&mut self) -> i32 {
        let (b, r) = self.0.split_at(4);
        self.0 = r;
        i32::from_le_bytes(b.try_into().unwrap())
    }
    fn row(&mut self, row: &mut AlignedHidden) {
        let (bytes, r) = self.0.split_at(H * 2);
        self.0 = r;
        for (v, b) in row.0.iter_mut().zip(bytes.chunks_exact(2)) {
            *v = i16::from_le_bytes([b[0], b[1]]);
        }
    }
}
static NEXT_ID: AtomicU64 = AtomicU64::new(1);
#[derive(Clone)]
pub struct NnueNet {
    psq: Box<[AlignedHidden]>,
    pp: Box<[AlignedHidden]>,
    bias: AlignedHidden,
    threats: Box<[Threat]>,
    heads: [Head; NNUE_OUTPUT_BUCKETS],
    wide: bool,
    bounds: Option<stack::RowBounds>,
    flags: u32,
    id: u64,
    pub source_label: String,
}
impl NnueNet {
    fn empty(source_label: String) -> Self {
        Self {
            psq: vec![AlignedHidden::ZERO; NNUE_PSQ_FEATURES].into_boxed_slice(),
            pp: vec![AlignedHidden::ZERO; NNUE_PP_FEATURES].into_boxed_slice(),
            bias: AlignedHidden::ZERO,
            threats: vec![Threat([0; H]); NNUE_THREAT_FEATURES].into_boxed_slice(),
            heads: std::array::from_fn(|_| Head::new()),
            wide: true,
            bounds: None,
            flags: TTNN_FLAG_MIRROR,
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            source_label,
        }
    }
    pub fn embedded() -> Arc<Self> {
        const SB200: &[u8; TTNN_V3_FILE_SIZE] = include_bytes!("../../ttnn3_sb0200.nnue");
        static NET: OnceLock<Arc<NnueNet>> = OnceLock::new();
        NET.get_or_init(|| {
            let net = Self::load_from_bytes(SB200, "ttnn3_sb0200.nnue".into())
                .expect("invalid embedded Layout 4 SB200 network");
            Arc::new(net)
        }).clone()
    }
    pub fn default_calibrated() -> Self {
        let mut n = (*Self::embedded()).clone();
        n.id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        n
    }
    pub fn net_id(&self) -> u64 {
        self.id
    }
    pub fn flags(&self) -> u32 {
        self.flags
    }
    pub fn layout_id(&self) -> u32 {
        TTNN_LAYOUT_ID
    }
    pub fn bucket_layout(&self) -> &[u8; 64] {
        &BUCKET_LAYOUT
    }
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        if file.metadata().map_err(|e| e.to_string())?.len() != TTNN_V3_FILE_SIZE as u64 {
            return Err("incorrect TTNN v3 file size".into());
        }
        let mut bytes = vec![0; TTNN_V3_FILE_SIZE];
        file.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        if file.read(&mut [0]).map_err(|e| e.to_string())? != 0 {
            return Err("trailing TTNN data".into());
        }
        Self::load_from_bytes(&bytes, path.to_string_lossy().into_owned())
    }
    pub fn load_from_bytes(bytes: &[u8], source_label: String) -> Result<Self, String> {
        if bytes.len() != TTNN_V3_FILE_SIZE {
            return Err("incorrect TTNN v3 file size".into());
        }
        let flags = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        if !matches!(flags, TTNN_FLAG_MIRROR | TTNN_FLAGS) || !bytes.starts_with(&header(flags)) {
            return Err(
                "expected canonical TTNN v3 dimensions, layout, quantization and file size".into(),
            );
        }
        let mut n = Self::empty(source_label);
        n.flags = flags;
        let mut r = Reader(&bytes[TTNN_HEADER_BYTES..]);
        for row in n.psq.iter_mut().chain(&mut n.pp) {
            r.row(row);
        }
        r.row(&mut n.bias);
        for row in &mut n.threats {
            for v in &mut row.0 {
                *v = r.byte();
            }
        }
        for h in &mut n.heads {
            h.l2.read(&mut r);
            h.l3.read(&mut r);
            for v in &mut h.out {
                *v = i16::from_le_bytes([r.byte() as u8, r.byte() as u8]);
            }
            h.bias = r.int();
        }
        assert!(r.0.is_empty());
        // Preserve the serialized flags for round trips. A claim in a file
        // never authorizes modular i16 arithmetic on its own.
        n.wide = n.requires_wide();
        if n.wide {
            n.bounds = Some(stack::RowBounds::new(&n));
        }
        Ok(n)
    }

    pub fn uses_wide_accumulators(&self) -> bool {
        self.wide
    }

    fn requires_wide(&self) -> bool {
        // CompactPos::standard_material limits us to 32 pieces and 16 pawns.
        // Each directed threat has one of at most eight targets per source.
        // Larger positions always use a full widened refresh. Intermediate
        // add/sub steps may wrap modulo 2^16, but the final sum must fit.
        const PAIRS: usize = 16 * 15 / 2;
        const EDGES: usize = 32 * 8;
        let mut psq = [0u16; H];
        let mut pp = [0u16; H];
        let mut threats = [0u8; H];
        for (rows, maxima) in [(&self.psq, &mut psq), (&self.pp, &mut pp)] {
            for row in rows.iter() {
                for (m, v) in maxima.iter_mut().zip(&row.0) {
                    *m = (*m).max(v.unsigned_abs());
                }
            }
        }
        for row in self.threats.iter() {
            for (m, v) in threats.iter_mut().zip(&row.0) {
                *m = (*m).max(v.unsigned_abs());
            }
        }

        // Tighten only inconclusive lanes. Active features are unique and
        // all piece-square rows for one perspective share one king bucket.
        let mut scratch = Vec::new();
        let mut largest = |rows: &[AlignedHidden], lane: usize, count: usize| -> u32 {
            scratch.clear();
            scratch.extend(rows.iter().map(|r| r.0[lane].unsigned_abs()));
            let (top, _, _) = scratch.select_nth_unstable_by(count, |a, b| b.cmp(a));
            top.iter().map(|&v| u32::from(v)).sum()
        };
        for h in 0..H {
            let bias = u32::from(self.bias.0[h].unsigned_abs());
            let coarse = bias + 32 * u32::from(psq[h]) + PAIRS as u32 * u32::from(pp[h])
                + EDGES as u32 * u32::from(threats[h]);
            if coarse <= i16::MAX as u32 {
                continue;
            }
            let pieces = self.psq.chunks_exact(NNUE_INPUT_SIZE)
                .map(|rows| largest(rows, h, 32)).max().unwrap();
            let mut bound = bias + pieces + largest(&self.pp, h, PAIRS);
            if bound > i16::MAX as u32 {
                return true;
            }
            if bound + EDGES as u32 * u32::from(threats[h]) > i16::MAX as u32 {
                let mut counts = [0u32; 129];
                for row in self.threats.iter() {
                    counts[row.0[h].unsigned_abs() as usize] += 1;
                }
                let mut remaining = EDGES as u32;
                for (value, count) in counts.into_iter().enumerate().rev() {
                    let used = count.min(remaining);
                    bound += used * value as u32;
                    remaining -= used;
                }
                if bound > i16::MAX as u32 {
                    return true;
                }
            }
        }
        false
    }

    pub fn serialize_to_bytes(&self) -> Vec<u8> {
        let mut w = Vec::with_capacity(TTNN_V3_FILE_SIZE);
        w.extend(header(self.flags));
        for row in self.psq.iter().chain(&self.pp).chain([&self.bias]) {
            for &v in &row.0 {
                w.extend(v.to_le_bytes());
            }
        }
        for row in &self.threats {
            w.extend(row.0.iter().map(|&x| x as u8));
        }
        for h in &self.heads {
            h.l2.write(&mut w);
            h.l3.write(&mut w);
            for &v in &h.out {
                w.extend(v.to_le_bytes());
            }
            w.extend(h.bias.to_le_bytes());
        }
        assert_eq!(w.len(), TTNN_V3_FILE_SIZE);
        w
    }
}
pub fn feature_index(
    perspective: Color,
    king_sq: u8,
    piece: Piece,
    sq: u8,
    net: &NnueNet,
) -> usize {
    Perspective::new(perspective.index(), king_sq, net.bucket_layout()).psq(piece.index12(), sq)
}
#[inline]
pub fn output_bucket(board: &Board) -> usize {
    material_bucket(board.occ_all.count_ones())
}
pub fn evaluate_static(board: &Board, net: &NnueNet) -> i32 {
    stack::evaluate_static(board, net)
}
