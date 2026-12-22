//! `TTNN v2` dual-perspective `(8x768 -> 512)x2 -> 8` SCReLU NNUE evaluator with
//! per-worker Finny Table caching and AVX2/scalar kernels (embeds `titan_trained_v3.nnue`).

use std::fs::File;
use std::io::Read;
use std::mem::MaybeUninit;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use crate::chess::bitboard::{
    pop_lsb, Color, Move, Piece, PieceKind, FLAG_CAPTURE, FLAG_DOUBLE_PAWN, FLAG_EP_CAPTURE,
    FLAG_KING_CASTLE, FLAG_QUEEN_CASTLE, FLAG_QUIET,
};
use crate::chess::board::Board;

// Architecture and `TTNN v2` binary format constants.

pub const NNUE_INPUT_BUCKETS: usize = 8;
pub const NNUE_INPUT_SIZE: usize = 768;
pub const NNUE_HIDDEN_SIZE: usize = 512;
pub const NNUE_OUTPUT_BUCKETS: usize = 8;
pub const NNUE_QA: i32 = 255;
pub const NNUE_QB: i32 = 64;
pub const NNUE_SCALE: i32 = 400;
pub const MAX_STACK_PLY: usize = 160;

const NNUE_TOTAL_FEATURES: usize = NNUE_INPUT_BUCKETS * NNUE_INPUT_SIZE; // 6,144
const TTNN_MAGIC: [u8; 4] = *b"TTNN";
const TTNN_VERSION: u32 = 2;
const TTNN_LAYOUT_ID: u32 = 1;
const TTNN_FLAG_MIRROR: u32 = 1;
const TTNN_HEADER_BYTES: usize = 104;
const TTNN_FT_WEIGHTS_LEN: usize = NNUE_TOTAL_FEATURES * NNUE_HIDDEN_SIZE; // 3,145,728 i16
const TTNN_OUT_WEIGHTS_PER_BUCKET: usize = NNUE_HIDDEN_SIZE * 2; // 1,024 i16
const TTNN_OUT_WEIGHTS_LEN: usize = NNUE_OUTPUT_BUCKETS * TTNN_OUT_WEIGHTS_PER_BUCKET; // 8,192 i16
const TTNN_PAYLOAD_BYTES: usize = (TTNN_FT_WEIGHTS_LEN * 2)
    + (NNUE_HIDDEN_SIZE * 2)
    + (TTNN_OUT_WEIGHTS_LEN * 2)
    + (NNUE_OUTPUT_BUCKETS * 4); // 6,308,896
const TTNN_V2_FILE_SIZE: usize = TTNN_HEADER_BYTES + TTNN_PAYLOAD_BYTES; // 6,309,000

const EVAL_CLAMP: i32 = 25_000;
const NO_KING_MOVE: u8 = 2;

static EMBEDDED_NET_BYTES: &[u8] =
    include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/titan_trained_v3.nnue"));
static EMBEDDED_NET: OnceLock<Arc<NnueNet>> = OnceLock::new();
static NEXT_NET_ID: AtomicU64 = AtomicU64::new(1);

// 64-byte cache-line-aligned storage types.

/// 512 x `i16` (1,024 bytes = 16 cache lines = 32 AVX2 YMM registers), 64-byte aligned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(64))]
pub struct AlignedHidden(pub [i16; NNUE_HIDDEN_SIZE]);

impl AlignedHidden {
    pub const ZERO: Self = Self([0i16; NNUE_HIDDEN_SIZE]);
}

/// One output bucket's weights: `[0..512 (us), 512..1024 (them)]`, 64-byte aligned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(64))]
struct AlignedOutBucket {
    us: AlignedHidden,
    them: AlignedHidden,
}

impl AlignedOutBucket {
    const ZERO: Self = Self {
        us: AlignedHidden::ZERO,
        them: AlignedHidden::ZERO,
    };
}

// Heap-backed `TTNN v2` network container.

#[derive(Clone)]
pub struct NnueNet {
    ft_weights: Box<[AlignedHidden]>,
    ft_bias: Box<AlignedHidden>,
    out_weights: Box<[AlignedOutBucket]>,
    out_bias: [i32; NNUE_OUTPUT_BUCKETS],
    bucket_layout: [u8; 64],
    flags: u32,
    layout_id: u32,
    net_id: u64,
    pub is_external: bool,
    pub source_label: String,
}

impl NnueNet {
    /// Returns the lazily-parsed, heap-allocated embedded `titan_trained_v3.nnue` network.
    pub fn embedded() -> Arc<NnueNet> {
        Arc::clone(EMBEDDED_NET.get_or_init(|| {
            let net = Self::load_from_bytes(
                EMBEDDED_NET_BYTES,
                "<embedded:titan_trained_v3.nnue>".to_string(),
            )
            .expect("embedded titan_trained_v3.nnue must satisfy TTNN v2 contract");
            Arc::new(net)
        }))
    }

    /// Returns an owned clone of the embedded `titan_trained_v3.nnue` net with a fresh `net_id`.
    pub fn default_calibrated() -> NnueNet {
        let embedded = Self::embedded();
        let mut owned = (*embedded).clone();
        owned.net_id = NEXT_NET_ID.fetch_add(1, Ordering::Relaxed);
        owned
    }

    #[inline(always)]
    pub fn net_id(&self) -> u64 {
        self.net_id
    }

    #[inline(always)]
    pub fn bucket_layout(&self) -> &[u8; 64] {
        &self.bucket_layout
    }

    #[inline(always)]
    pub fn flags(&self) -> u32 {
        self.flags
    }

    #[inline(always)]
    pub fn layout_id(&self) -> u32 {
        self.layout_id
    }

    /// Parses and validates a `TTNN v2` binary blob strictly from little-endian bytes.
    pub fn load_from_bytes(bytes: &[u8], source_label: String) -> Result<Self, String> {
        if bytes.len() != TTNN_V2_FILE_SIZE {
            return Err(format!(
                "invalid TTNN v2 file size for '{}': expected {} bytes, got {}",
                source_label,
                TTNN_V2_FILE_SIZE,
                bytes.len()
            ));
        }

        if bytes[0..4] != TTNN_MAGIC {
            return Err(format!(
                "invalid TTNN magic in '{}': expected {:?}, got {:?}",
                source_label,
                TTNN_MAGIC,
                &bytes[0..4]
            ));
        }

        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };

        let version = read_u32(4);
        let input_buckets = read_u32(8);
        let hidden_size = read_u32(12);
        let output_buckets = read_u32(16);
        let qa = read_u32(20);
        let qb = read_u32(24);
        let scale = read_u32(28);
        let flags = read_u32(32);
        let layout_id = read_u32(36);

        if version != TTNN_VERSION {
            return Err(format!(
                "unsupported TTNN version {} in '{}' (expected {})",
                version, source_label, TTNN_VERSION
            ));
        }
        if input_buckets != NNUE_INPUT_BUCKETS as u32 {
            return Err(format!(
                "invalid input_buckets {} in '{}' (expected {})",
                input_buckets, source_label, NNUE_INPUT_BUCKETS
            ));
        }
        if hidden_size != NNUE_HIDDEN_SIZE as u32 {
            return Err(format!(
                "invalid hidden_size {} in '{}' (expected {})",
                hidden_size, source_label, NNUE_HIDDEN_SIZE
            ));
        }
        if output_buckets != NNUE_OUTPUT_BUCKETS as u32 {
            return Err(format!(
                "invalid output_buckets {} in '{}' (expected {})",
                output_buckets, source_label, NNUE_OUTPUT_BUCKETS
            ));
        }
        if qa != NNUE_QA as u32 {
            return Err(format!(
                "invalid QA {} in '{}' (expected {})",
                qa, source_label, NNUE_QA
            ));
        }
        if qb != NNUE_QB as u32 {
            return Err(format!(
                "invalid QB {} in '{}' (expected {})",
                qb, source_label, NNUE_QB
            ));
        }
        if scale != NNUE_SCALE as u32 {
            return Err(format!(
                "invalid scale {} in '{}' (expected {})",
                scale, source_label, NNUE_SCALE
            ));
        }
        if (flags & !TTNN_FLAG_MIRROR) != 0 {
            return Err(format!(
                "unsupported TTNN v2 flags 0x{:08x} in '{}'",
                flags, source_label
            ));
        }
        if layout_id != TTNN_LAYOUT_ID {
            return Err(format!(
                "unsupported TTNN v2 layout_id {} in '{}' (expected {})",
                layout_id, source_label, TTNN_LAYOUT_ID
            ));
        }

        let mut bucket_layout = [0u8; 64];
        bucket_layout.copy_from_slice(&bytes[40..104]);
        for (sq, &b) in bucket_layout.iter().enumerate() {
            if b as usize >= NNUE_INPUT_BUCKETS {
                return Err(format!(
                    "invalid bucket_layout[{}] = {} in '{}' (must be < {})",
                    sq, b, source_label, NNUE_INPUT_BUCKETS
                ));
            }
        }

        let mut cursor = TTNN_HEADER_BYTES;

        // 1. ft_weights: [6144][512] i16 (heap-allocated, 64-byte aligned)
        let mut ft_weights = vec![AlignedHidden::ZERO; NNUE_TOTAL_FEATURES].into_boxed_slice();
        for row in ft_weights.iter_mut() {
            let row_bytes = &bytes[cursor..cursor + NNUE_HIDDEN_SIZE * 2];
            for (dst, ch) in row.0.iter_mut().zip(row_bytes.chunks_exact(2)) {
                *dst = i16::from_le_bytes([ch[0], ch[1]]);
            }
            cursor += NNUE_HIDDEN_SIZE * 2;
        }

        // 2. ft_bias: [512] i16 (heap-allocated, 64-byte aligned)
        let mut ft_bias = Box::new(AlignedHidden::ZERO);
        {
            let bias_bytes = &bytes[cursor..cursor + NNUE_HIDDEN_SIZE * 2];
            for (dst, ch) in ft_bias.0.iter_mut().zip(bias_bytes.chunks_exact(2)) {
                *dst = i16::from_le_bytes([ch[0], ch[1]]);
            }
            cursor += NNUE_HIDDEN_SIZE * 2;
        }

        // 3. out_weights: [8][1024] i16 (bucket-major: 0..512 us, 512..1024 them)
        // Hard Load-Time Invariant: every output weight MUST lie in [-128, 127]
        // to guarantee overflow-free i16 AVX2 `_mm256_mullo_epi16(v, w)` (|v*w| <= 32,640).
        let mut out_weights = vec![AlignedOutBucket::ZERO; NNUE_OUTPUT_BUCKETS].into_boxed_slice();
        for (b_idx, bucket) in out_weights.iter_mut().enumerate() {
            let us_bytes = &bytes[cursor..cursor + NNUE_HIDDEN_SIZE * 2];
            for (h, (dst, ch)) in bucket.us.0.iter_mut().zip(us_bytes.chunks_exact(2)).enumerate() {
                let w = i16::from_le_bytes([ch[0], ch[1]]);
                if !(-128..=127).contains(&w) {
                    return Err(format!(
                        "TTNN v2 invariant violation in '{}': out_weights[{}][{}] = {} outside [-128, 127]",
                        source_label, b_idx, h, w
                    ));
                }
                *dst = w;
            }
            cursor += NNUE_HIDDEN_SIZE * 2;

            let them_bytes = &bytes[cursor..cursor + NNUE_HIDDEN_SIZE * 2];
            for (h, (dst, ch)) in bucket
                .them
                .0
                .iter_mut()
                .zip(them_bytes.chunks_exact(2))
                .enumerate()
            {
                let w = i16::from_le_bytes([ch[0], ch[1]]);
                if !(-128..=127).contains(&w) {
                    return Err(format!(
                        "TTNN v2 invariant violation in '{}': out_weights[{}][{}] = {} outside [-128, 127]",
                        source_label,
                        b_idx,
                        NNUE_HIDDEN_SIZE + h,
                        w
                    ));
                }
                *dst = w;
            }
            cursor += NNUE_HIDDEN_SIZE * 2;
        }

        // 4. out_bias: [8] i32
        let mut out_bias = [0i32; NNUE_OUTPUT_BUCKETS];
        {
            let ob_bytes = &bytes[cursor..cursor + NNUE_OUTPUT_BUCKETS * 4];
            for (dst, ch) in out_bias.iter_mut().zip(ob_bytes.chunks_exact(4)) {
                *dst = i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
            cursor += NNUE_OUTPUT_BUCKETS * 4;
        }

        debug_assert_eq!(cursor, TTNN_V2_FILE_SIZE);

        Ok(Self {
            ft_weights,
            ft_bias,
            out_weights,
            out_bias,
            bucket_layout,
            flags,
            layout_id,
            net_id: NEXT_NET_ID.fetch_add(1, Ordering::Relaxed),
            is_external: true,
            source_label,
        })
    }

    /// Loads and validates a `TTNN v2` network from disk.
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let read = || -> std::io::Result<Vec<u8>> {
            let mut file = File::open(path)?;
            if file.metadata()?.len() != TTNN_V2_FILE_SIZE as u64 {
                return Err(std::io::Error::other("invalid TTNN v2 file size"));
            }
            let mut bytes = vec![0; TTNN_V2_FILE_SIZE];
            file.read_exact(&mut bytes)?;
            if file.read(&mut [0])? != 0 {
                return Err(std::io::Error::other("trailing TTNN data"));
            }
            Ok(bytes)
        };
        let bytes = read().map_err(|e| format!("failed to read NNUE '{}': {e}", path.display()))?;
        // Network producers must keep active feature sums plus bias in i16 range.
        // Independent row extrema can overestimate the bound for mutually exclusive features.
        Self::load_from_bytes(&bytes, path.display().to_string())
    }

    /// Serializes this network into exact canonical `TTNN v2` little-endian bytes (`6,309,000` B).
    pub fn serialize_to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(TTNN_V2_FILE_SIZE);

        // Header (104 bytes)
        out.extend_from_slice(&TTNN_MAGIC);
        out.extend_from_slice(&TTNN_VERSION.to_le_bytes());
        out.extend_from_slice(&(NNUE_INPUT_BUCKETS as u32).to_le_bytes());
        out.extend_from_slice(&(NNUE_HIDDEN_SIZE as u32).to_le_bytes());
        out.extend_from_slice(&(NNUE_OUTPUT_BUCKETS as u32).to_le_bytes());
        out.extend_from_slice(&(NNUE_QA as u32).to_le_bytes());
        out.extend_from_slice(&(NNUE_QB as u32).to_le_bytes());
        out.extend_from_slice(&(NNUE_SCALE as u32).to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&self.layout_id.to_le_bytes());
        out.extend_from_slice(&self.bucket_layout);

        // 1. ft_weights
        for row in self.ft_weights.iter() {
            for &v in row.0.iter() {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }

        // 2. ft_bias
        for &v in self.ft_bias.0.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }

        // 3. out_weights (bucket-major: 0..512 us, 512..1024 them)
        for bucket in self.out_weights.iter() {
            for &v in bucket.us.0.iter() {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for &v in bucket.them.0.iter() {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }

        // 4. out_bias
        for &v in self.out_bias.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }

        debug_assert_eq!(out.len(), TTNN_V2_FILE_SIZE);
        out
    }
}

// Feature indexing and output bucketing (`bullet` layout).

/// Returns `(bucket, mirrored, sq_xor)` for `perspective` given its own `king_sq` (`0..64`).
/// Vertical flip (`^ 56` for Black) strictly precedes bucket lookup and mirror check.
#[inline(always)]
fn perspective_king_state(perspective: Color, king_sq: u8, net: &NnueNet) -> (usize, bool, u8) {
    let vert_flip = if perspective == Color::White { 0u8 } else { 56u8 };
    let king_sq_p = king_sq ^ vert_flip;
    let bucket = net.bucket_layout[king_sq_p as usize] as usize;
    let mirrored = (net.flags & TTNN_FLAG_MIRROR) != 0 && (king_sq_p & 4) != 0;
    let horiz_flip = if mirrored { 7u8 } else { 0u8 };
    (bucket, mirrored, vert_flip ^ horiz_flip)
}

#[inline(always)]
fn king_bucket_or_mirror_changed(perspective: Color, from: u8, to: u8, net: &NnueNet) -> bool {
    let vert_flip = if perspective == Color::White { 0u8 } else { 56u8 };
    let from_p = from ^ vert_flip;
    let to_p = to ^ vert_flip;
    let bucket_changed = net.bucket_layout[from_p as usize] != net.bucket_layout[to_p as usize];
    let mirror_changed = (net.flags & TTNN_FLAG_MIRROR) != 0 && ((from_p ^ to_p) & 4) != 0;
    bucket_changed || mirror_changed
}

/// Computes the exact `bullet` feature index (`0..6144`) for `piece` at `sq` from `perspective`.
#[inline(always)]
pub fn feature_index(
    perspective: Color,
    king_sq: u8,
    piece: Piece,
    sq: u8,
    net: &NnueNet,
) -> usize {
    let (bucket, _, sq_xor) = perspective_king_state(perspective, king_sq, net);
    let rel_color = if piece.color == perspective { 0usize } else { 1usize };
    let rel_sq = (sq ^ sq_xor) as usize;
    bucket * NNUE_INPUT_SIZE + rel_color * 384 + piece.kind.index() * 64 + rel_sq
}

/// Computes the `MaterialCount::<8>` output bucket (`0..8`) from total piece count.
#[inline(always)]
pub fn output_bucket(board: &Board) -> usize {
    ((board.occ_all.count_ones() as usize).saturating_sub(2) / 4).min(NNUE_OUTPUT_BUCKETS - 1)
}

#[inline(always)]
fn piece12_feature_index(pov: Color, bucket_base: usize, sq_xor: u8, idx12: usize, sq: u8) -> usize {
    let rel_piece = if pov == Color::White {
        idx12
    } else if idx12 >= 6 {
        idx12 - 6
    } else {
        idx12 + 6
    };
    bucket_base + rel_piece * 64 + ((sq ^ sq_xor) as usize)
}

// Portable scalar reference kernels (used as fallback and test ground truth).

#[allow(dead_code)]
#[inline]
fn sub1_add1_scalar(
    dst: &mut AlignedHidden,
    src: &AlignedHidden,
    sub0: &AlignedHidden,
    add0: &AlignedHidden,
) {
    for i in 0..NNUE_HIDDEN_SIZE {
        dst.0[i] = src.0[i].wrapping_sub(sub0.0[i]).wrapping_add(add0.0[i]);
    }
}

#[allow(dead_code)]
#[inline]
fn sub2_add1_scalar(
    dst: &mut AlignedHidden,
    src: &AlignedHidden,
    sub0: &AlignedHidden,
    sub1: &AlignedHidden,
    add0: &AlignedHidden,
) {
    for i in 0..NNUE_HIDDEN_SIZE {
        dst.0[i] = src.0[i]
            .wrapping_sub(sub0.0[i])
            .wrapping_sub(sub1.0[i])
            .wrapping_add(add0.0[i]);
    }
}

#[allow(dead_code)]
#[inline]
fn sub2_add2_scalar(
    dst: &mut AlignedHidden,
    src: &AlignedHidden,
    sub0: &AlignedHidden,
    sub1: &AlignedHidden,
    add0: &AlignedHidden,
    add1: &AlignedHidden,
) {
    for i in 0..NNUE_HIDDEN_SIZE {
        dst.0[i] = src.0[i]
            .wrapping_sub(sub0.0[i])
            .wrapping_sub(sub1.0[i])
            .wrapping_add(add0.0[i])
            .wrapping_add(add1.0[i]);
    }
}

#[allow(dead_code)]
#[inline]
fn batch_add_sub_scalar(
    acc: &mut AlignedHidden,
    ft_weights: &[AlignedHidden],
    adds: &[u16],
    subs: &[u16],
) {
    for &idx in adds {
        let w = &ft_weights[idx as usize].0;
        for i in 0..NNUE_HIDDEN_SIZE {
            acc.0[i] = acc.0[i].wrapping_add(w[i]);
        }
    }
    for &idx in subs {
        let w = &ft_weights[idx as usize].0;
        for i in 0..NNUE_HIDDEN_SIZE {
            acc.0[i] = acc.0[i].wrapping_sub(w[i]);
        }
    }
}

#[allow(dead_code)]
#[inline]
fn screlu_forward_scalar(
    us: &AlignedHidden,
    them: &AlignedHidden,
    w_us: &AlignedHidden,
    w_them: &AlignedHidden,
) -> i64 {
    let mut sum: i64 = 0;
    for h in 0..NNUE_HIDDEN_SIZE {
        let vu = us.0[h].clamp(0, NNUE_QA as i16);
        let prod_u = ((vu * w_us.0[h]) as i32) * (vu as i32);
        sum += prod_u as i64;

        let vt = them.0[h].clamp(0, NNUE_QA as i16);
        let prod_t = ((vt * w_them.0[h]) as i32) * (vt as i32);
        sum += prod_t as i64;
    }
    sum
}

// AVX2 kernels (64-byte aligned loads/stores, overflow-free SCReLU).

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sub1_add1_avx2(
    dst: &mut AlignedHidden,
    src: &AlignedHidden,
    sub0: &AlignedHidden,
    add0: &AlignedHidden,
) {
    use std::arch::x86_64::*;

    let d_ptr = dst.0.as_mut_ptr();
    let s_ptr = src.0.as_ptr();
    let s0_ptr = sub0.0.as_ptr();
    let a0_ptr = add0.0.as_ptr();

    let mut i = 0usize;
    while i < NNUE_HIDDEN_SIZE {
        let mut r0 = _mm256_load_si256(s_ptr.add(i) as *const __m256i);
        let mut r1 = _mm256_load_si256(s_ptr.add(i + 16) as *const __m256i);
        let mut r2 = _mm256_load_si256(s_ptr.add(i + 32) as *const __m256i);
        let mut r3 = _mm256_load_si256(s_ptr.add(i + 48) as *const __m256i);
        let mut r4 = _mm256_load_si256(s_ptr.add(i + 64) as *const __m256i);
        let mut r5 = _mm256_load_si256(s_ptr.add(i + 80) as *const __m256i);
        let mut r6 = _mm256_load_si256(s_ptr.add(i + 96) as *const __m256i);
        let mut r7 = _mm256_load_si256(s_ptr.add(i + 112) as *const __m256i);

        r0 = _mm256_sub_epi16(r0, _mm256_load_si256(s0_ptr.add(i) as *const __m256i));
        r1 = _mm256_sub_epi16(r1, _mm256_load_si256(s0_ptr.add(i + 16) as *const __m256i));
        r2 = _mm256_sub_epi16(r2, _mm256_load_si256(s0_ptr.add(i + 32) as *const __m256i));
        r3 = _mm256_sub_epi16(r3, _mm256_load_si256(s0_ptr.add(i + 48) as *const __m256i));
        r4 = _mm256_sub_epi16(r4, _mm256_load_si256(s0_ptr.add(i + 64) as *const __m256i));
        r5 = _mm256_sub_epi16(r5, _mm256_load_si256(s0_ptr.add(i + 80) as *const __m256i));
        r6 = _mm256_sub_epi16(r6, _mm256_load_si256(s0_ptr.add(i + 96) as *const __m256i));
        r7 = _mm256_sub_epi16(r7, _mm256_load_si256(s0_ptr.add(i + 112) as *const __m256i));

        r0 = _mm256_add_epi16(r0, _mm256_load_si256(a0_ptr.add(i) as *const __m256i));
        r1 = _mm256_add_epi16(r1, _mm256_load_si256(a0_ptr.add(i + 16) as *const __m256i));
        r2 = _mm256_add_epi16(r2, _mm256_load_si256(a0_ptr.add(i + 32) as *const __m256i));
        r3 = _mm256_add_epi16(r3, _mm256_load_si256(a0_ptr.add(i + 48) as *const __m256i));
        r4 = _mm256_add_epi16(r4, _mm256_load_si256(a0_ptr.add(i + 64) as *const __m256i));
        r5 = _mm256_add_epi16(r5, _mm256_load_si256(a0_ptr.add(i + 80) as *const __m256i));
        r6 = _mm256_add_epi16(r6, _mm256_load_si256(a0_ptr.add(i + 96) as *const __m256i));
        r7 = _mm256_add_epi16(r7, _mm256_load_si256(a0_ptr.add(i + 112) as *const __m256i));

        _mm256_store_si256(d_ptr.add(i) as *mut __m256i, r0);
        _mm256_store_si256(d_ptr.add(i + 16) as *mut __m256i, r1);
        _mm256_store_si256(d_ptr.add(i + 32) as *mut __m256i, r2);
        _mm256_store_si256(d_ptr.add(i + 48) as *mut __m256i, r3);
        _mm256_store_si256(d_ptr.add(i + 64) as *mut __m256i, r4);
        _mm256_store_si256(d_ptr.add(i + 80) as *mut __m256i, r5);
        _mm256_store_si256(d_ptr.add(i + 96) as *mut __m256i, r6);
        _mm256_store_si256(d_ptr.add(i + 112) as *mut __m256i, r7);

        i += 128;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sub2_add1_avx2(
    dst: &mut AlignedHidden,
    src: &AlignedHidden,
    sub0: &AlignedHidden,
    sub1: &AlignedHidden,
    add0: &AlignedHidden,
) {
    use std::arch::x86_64::*;

    let d_ptr = dst.0.as_mut_ptr();
    let s_ptr = src.0.as_ptr();
    let s0_ptr = sub0.0.as_ptr();
    let s1_ptr = sub1.0.as_ptr();
    let a0_ptr = add0.0.as_ptr();

    let mut i = 0usize;
    while i < NNUE_HIDDEN_SIZE {
        let mut r0 = _mm256_load_si256(s_ptr.add(i) as *const __m256i);
        let mut r1 = _mm256_load_si256(s_ptr.add(i + 16) as *const __m256i);
        let mut r2 = _mm256_load_si256(s_ptr.add(i + 32) as *const __m256i);
        let mut r3 = _mm256_load_si256(s_ptr.add(i + 48) as *const __m256i);
        let mut r4 = _mm256_load_si256(s_ptr.add(i + 64) as *const __m256i);
        let mut r5 = _mm256_load_si256(s_ptr.add(i + 80) as *const __m256i);
        let mut r6 = _mm256_load_si256(s_ptr.add(i + 96) as *const __m256i);
        let mut r7 = _mm256_load_si256(s_ptr.add(i + 112) as *const __m256i);

        r0 = _mm256_sub_epi16(r0, _mm256_load_si256(s0_ptr.add(i) as *const __m256i));
        r1 = _mm256_sub_epi16(r1, _mm256_load_si256(s0_ptr.add(i + 16) as *const __m256i));
        r2 = _mm256_sub_epi16(r2, _mm256_load_si256(s0_ptr.add(i + 32) as *const __m256i));
        r3 = _mm256_sub_epi16(r3, _mm256_load_si256(s0_ptr.add(i + 48) as *const __m256i));
        r4 = _mm256_sub_epi16(r4, _mm256_load_si256(s0_ptr.add(i + 64) as *const __m256i));
        r5 = _mm256_sub_epi16(r5, _mm256_load_si256(s0_ptr.add(i + 80) as *const __m256i));
        r6 = _mm256_sub_epi16(r6, _mm256_load_si256(s0_ptr.add(i + 96) as *const __m256i));
        r7 = _mm256_sub_epi16(r7, _mm256_load_si256(s0_ptr.add(i + 112) as *const __m256i));

        r0 = _mm256_sub_epi16(r0, _mm256_load_si256(s1_ptr.add(i) as *const __m256i));
        r1 = _mm256_sub_epi16(r1, _mm256_load_si256(s1_ptr.add(i + 16) as *const __m256i));
        r2 = _mm256_sub_epi16(r2, _mm256_load_si256(s1_ptr.add(i + 32) as *const __m256i));
        r3 = _mm256_sub_epi16(r3, _mm256_load_si256(s1_ptr.add(i + 48) as *const __m256i));
        r4 = _mm256_sub_epi16(r4, _mm256_load_si256(s1_ptr.add(i + 64) as *const __m256i));
        r5 = _mm256_sub_epi16(r5, _mm256_load_si256(s1_ptr.add(i + 80) as *const __m256i));
        r6 = _mm256_sub_epi16(r6, _mm256_load_si256(s1_ptr.add(i + 96) as *const __m256i));
        r7 = _mm256_sub_epi16(r7, _mm256_load_si256(s1_ptr.add(i + 112) as *const __m256i));

        r0 = _mm256_add_epi16(r0, _mm256_load_si256(a0_ptr.add(i) as *const __m256i));
        r1 = _mm256_add_epi16(r1, _mm256_load_si256(a0_ptr.add(i + 16) as *const __m256i));
        r2 = _mm256_add_epi16(r2, _mm256_load_si256(a0_ptr.add(i + 32) as *const __m256i));
        r3 = _mm256_add_epi16(r3, _mm256_load_si256(a0_ptr.add(i + 48) as *const __m256i));
        r4 = _mm256_add_epi16(r4, _mm256_load_si256(a0_ptr.add(i + 64) as *const __m256i));
        r5 = _mm256_add_epi16(r5, _mm256_load_si256(a0_ptr.add(i + 80) as *const __m256i));
        r6 = _mm256_add_epi16(r6, _mm256_load_si256(a0_ptr.add(i + 96) as *const __m256i));
        r7 = _mm256_add_epi16(r7, _mm256_load_si256(a0_ptr.add(i + 112) as *const __m256i));

        _mm256_store_si256(d_ptr.add(i) as *mut __m256i, r0);
        _mm256_store_si256(d_ptr.add(i + 16) as *mut __m256i, r1);
        _mm256_store_si256(d_ptr.add(i + 32) as *mut __m256i, r2);
        _mm256_store_si256(d_ptr.add(i + 48) as *mut __m256i, r3);
        _mm256_store_si256(d_ptr.add(i + 64) as *mut __m256i, r4);
        _mm256_store_si256(d_ptr.add(i + 80) as *mut __m256i, r5);
        _mm256_store_si256(d_ptr.add(i + 96) as *mut __m256i, r6);
        _mm256_store_si256(d_ptr.add(i + 112) as *mut __m256i, r7);

        i += 128;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sub2_add2_avx2(
    dst: &mut AlignedHidden,
    src: &AlignedHidden,
    sub0: &AlignedHidden,
    sub1: &AlignedHidden,
    add0: &AlignedHidden,
    add1: &AlignedHidden,
) {
    use std::arch::x86_64::*;

    let d_ptr = dst.0.as_mut_ptr();
    let s_ptr = src.0.as_ptr();
    let s0_ptr = sub0.0.as_ptr();
    let s1_ptr = sub1.0.as_ptr();
    let a0_ptr = add0.0.as_ptr();
    let a1_ptr = add1.0.as_ptr();

    let mut i = 0usize;
    while i < NNUE_HIDDEN_SIZE {
        let mut r0 = _mm256_load_si256(s_ptr.add(i) as *const __m256i);
        let mut r1 = _mm256_load_si256(s_ptr.add(i + 16) as *const __m256i);
        let mut r2 = _mm256_load_si256(s_ptr.add(i + 32) as *const __m256i);
        let mut r3 = _mm256_load_si256(s_ptr.add(i + 48) as *const __m256i);
        let mut r4 = _mm256_load_si256(s_ptr.add(i + 64) as *const __m256i);
        let mut r5 = _mm256_load_si256(s_ptr.add(i + 80) as *const __m256i);
        let mut r6 = _mm256_load_si256(s_ptr.add(i + 96) as *const __m256i);
        let mut r7 = _mm256_load_si256(s_ptr.add(i + 112) as *const __m256i);

        r0 = _mm256_sub_epi16(r0, _mm256_load_si256(s0_ptr.add(i) as *const __m256i));
        r1 = _mm256_sub_epi16(r1, _mm256_load_si256(s0_ptr.add(i + 16) as *const __m256i));
        r2 = _mm256_sub_epi16(r2, _mm256_load_si256(s0_ptr.add(i + 32) as *const __m256i));
        r3 = _mm256_sub_epi16(r3, _mm256_load_si256(s0_ptr.add(i + 48) as *const __m256i));
        r4 = _mm256_sub_epi16(r4, _mm256_load_si256(s0_ptr.add(i + 64) as *const __m256i));
        r5 = _mm256_sub_epi16(r5, _mm256_load_si256(s0_ptr.add(i + 80) as *const __m256i));
        r6 = _mm256_sub_epi16(r6, _mm256_load_si256(s0_ptr.add(i + 96) as *const __m256i));
        r7 = _mm256_sub_epi16(r7, _mm256_load_si256(s0_ptr.add(i + 112) as *const __m256i));

        r0 = _mm256_sub_epi16(r0, _mm256_load_si256(s1_ptr.add(i) as *const __m256i));
        r1 = _mm256_sub_epi16(r1, _mm256_load_si256(s1_ptr.add(i + 16) as *const __m256i));
        r2 = _mm256_sub_epi16(r2, _mm256_load_si256(s1_ptr.add(i + 32) as *const __m256i));
        r3 = _mm256_sub_epi16(r3, _mm256_load_si256(s1_ptr.add(i + 48) as *const __m256i));
        r4 = _mm256_sub_epi16(r4, _mm256_load_si256(s1_ptr.add(i + 64) as *const __m256i));
        r5 = _mm256_sub_epi16(r5, _mm256_load_si256(s1_ptr.add(i + 80) as *const __m256i));
        r6 = _mm256_sub_epi16(r6, _mm256_load_si256(s1_ptr.add(i + 96) as *const __m256i));
        r7 = _mm256_sub_epi16(r7, _mm256_load_si256(s1_ptr.add(i + 112) as *const __m256i));

        r0 = _mm256_add_epi16(r0, _mm256_load_si256(a0_ptr.add(i) as *const __m256i));
        r1 = _mm256_add_epi16(r1, _mm256_load_si256(a0_ptr.add(i + 16) as *const __m256i));
        r2 = _mm256_add_epi16(r2, _mm256_load_si256(a0_ptr.add(i + 32) as *const __m256i));
        r3 = _mm256_add_epi16(r3, _mm256_load_si256(a0_ptr.add(i + 48) as *const __m256i));
        r4 = _mm256_add_epi16(r4, _mm256_load_si256(a0_ptr.add(i + 64) as *const __m256i));
        r5 = _mm256_add_epi16(r5, _mm256_load_si256(a0_ptr.add(i + 80) as *const __m256i));
        r6 = _mm256_add_epi16(r6, _mm256_load_si256(a0_ptr.add(i + 96) as *const __m256i));
        r7 = _mm256_add_epi16(r7, _mm256_load_si256(a0_ptr.add(i + 112) as *const __m256i));

        r0 = _mm256_add_epi16(r0, _mm256_load_si256(a1_ptr.add(i) as *const __m256i));
        r1 = _mm256_add_epi16(r1, _mm256_load_si256(a1_ptr.add(i + 16) as *const __m256i));
        r2 = _mm256_add_epi16(r2, _mm256_load_si256(a1_ptr.add(i + 32) as *const __m256i));
        r3 = _mm256_add_epi16(r3, _mm256_load_si256(a1_ptr.add(i + 48) as *const __m256i));
        r4 = _mm256_add_epi16(r4, _mm256_load_si256(a1_ptr.add(i + 64) as *const __m256i));
        r5 = _mm256_add_epi16(r5, _mm256_load_si256(a1_ptr.add(i + 80) as *const __m256i));
        r6 = _mm256_add_epi16(r6, _mm256_load_si256(a1_ptr.add(i + 96) as *const __m256i));
        r7 = _mm256_add_epi16(r7, _mm256_load_si256(a1_ptr.add(i + 112) as *const __m256i));

        _mm256_store_si256(d_ptr.add(i) as *mut __m256i, r0);
        _mm256_store_si256(d_ptr.add(i + 16) as *mut __m256i, r1);
        _mm256_store_si256(d_ptr.add(i + 32) as *mut __m256i, r2);
        _mm256_store_si256(d_ptr.add(i + 48) as *mut __m256i, r3);
        _mm256_store_si256(d_ptr.add(i + 64) as *mut __m256i, r4);
        _mm256_store_si256(d_ptr.add(i + 80) as *mut __m256i, r5);
        _mm256_store_si256(d_ptr.add(i + 96) as *mut __m256i, r6);
        _mm256_store_si256(d_ptr.add(i + 112) as *mut __m256i, r7);

        i += 128;
    }
}

/// Register-tiled batched add/sub: holds 8 YMM registers (128 `i16`s = 4 cache lines) live
/// across all `adds` and `subs`, so `acc` is read once and written once per tile (4 tiles total).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn batch_add_sub_avx2(
    acc: &mut AlignedHidden,
    ft_weights: &[AlignedHidden],
    adds: &[u16],
    subs: &[u16],
) {
    use std::arch::x86_64::*;

    let acc_ptr = acc.0.as_mut_ptr();
    let mut offset = 0usize;
    while offset < NNUE_HIDDEN_SIZE {
        let mut r0 = _mm256_load_si256(acc_ptr.add(offset) as *const __m256i);
        let mut r1 = _mm256_load_si256(acc_ptr.add(offset + 16) as *const __m256i);
        let mut r2 = _mm256_load_si256(acc_ptr.add(offset + 32) as *const __m256i);
        let mut r3 = _mm256_load_si256(acc_ptr.add(offset + 48) as *const __m256i);
        let mut r4 = _mm256_load_si256(acc_ptr.add(offset + 64) as *const __m256i);
        let mut r5 = _mm256_load_si256(acc_ptr.add(offset + 80) as *const __m256i);
        let mut r6 = _mm256_load_si256(acc_ptr.add(offset + 96) as *const __m256i);
        let mut r7 = _mm256_load_si256(acc_ptr.add(offset + 112) as *const __m256i);

        for &idx in adds {
            let w = ft_weights.get_unchecked(idx as usize).0.as_ptr().add(offset);
            r0 = _mm256_add_epi16(r0, _mm256_load_si256(w as *const __m256i));
            r1 = _mm256_add_epi16(r1, _mm256_load_si256(w.add(16) as *const __m256i));
            r2 = _mm256_add_epi16(r2, _mm256_load_si256(w.add(32) as *const __m256i));
            r3 = _mm256_add_epi16(r3, _mm256_load_si256(w.add(48) as *const __m256i));
            r4 = _mm256_add_epi16(r4, _mm256_load_si256(w.add(64) as *const __m256i));
            r5 = _mm256_add_epi16(r5, _mm256_load_si256(w.add(80) as *const __m256i));
            r6 = _mm256_add_epi16(r6, _mm256_load_si256(w.add(96) as *const __m256i));
            r7 = _mm256_add_epi16(r7, _mm256_load_si256(w.add(112) as *const __m256i));
        }

        for &idx in subs {
            let w = ft_weights.get_unchecked(idx as usize).0.as_ptr().add(offset);
            r0 = _mm256_sub_epi16(r0, _mm256_load_si256(w as *const __m256i));
            r1 = _mm256_sub_epi16(r1, _mm256_load_si256(w.add(16) as *const __m256i));
            r2 = _mm256_sub_epi16(r2, _mm256_load_si256(w.add(32) as *const __m256i));
            r3 = _mm256_sub_epi16(r3, _mm256_load_si256(w.add(48) as *const __m256i));
            r4 = _mm256_sub_epi16(r4, _mm256_load_si256(w.add(64) as *const __m256i));
            r5 = _mm256_sub_epi16(r5, _mm256_load_si256(w.add(80) as *const __m256i));
            r6 = _mm256_sub_epi16(r6, _mm256_load_si256(w.add(96) as *const __m256i));
            r7 = _mm256_sub_epi16(r7, _mm256_load_si256(w.add(112) as *const __m256i));
        }

        _mm256_store_si256(acc_ptr.add(offset) as *mut __m256i, r0);
        _mm256_store_si256(acc_ptr.add(offset + 16) as *mut __m256i, r1);
        _mm256_store_si256(acc_ptr.add(offset + 32) as *mut __m256i, r2);
        _mm256_store_si256(acc_ptr.add(offset + 48) as *mut __m256i, r3);
        _mm256_store_si256(acc_ptr.add(offset + 64) as *mut __m256i, r4);
        _mm256_store_si256(acc_ptr.add(offset + 80) as *mut __m256i, r5);
        _mm256_store_si256(acc_ptr.add(offset + 96) as *mut __m256i, r6);
        _mm256_store_si256(acc_ptr.add(offset + 112) as *mut __m256i, r7);

        offset += 128;
    }
}

/// Overflow-free AVX2 SCReLU dot product:
/// - `v = clamp(acc, 0, 255)` (`i16`)
/// - `vw = _mm256_mullo_epi16(v, w)` (exact `i16`, `|vw| <= 255 * 128 = 32,640 <= 32,768`)
/// - `_mm256_madd_epi16(vw, v)` accumulates pairs into `i32` lanes (each lane accumulates at most
///   128 products = `<= 1,065,369,600 < i32::MAX`)
/// - Widens all 8 `i32` lanes to `i64` BEFORE horizontal summation (exact up to `8 * 1.065B`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn screlu_forward_avx2(
    us: &AlignedHidden,
    them: &AlignedHidden,
    w_us: &AlignedHidden,
    w_them: &AlignedHidden,
) -> i64 {
    use std::arch::x86_64::*;

    let zero = _mm256_setzero_si256();
    let qa = _mm256_set1_epi16(NNUE_QA as i16);

    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();

    let us_ptr = us.0.as_ptr();
    let them_ptr = them.0.as_ptr();
    let wu_ptr = w_us.0.as_ptr();
    let wt_ptr = w_them.0.as_ptr();

    let mut i = 0usize;
    while i < NNUE_HIDDEN_SIZE {
        let u0 = _mm256_load_si256(us_ptr.add(i) as *const __m256i);
        let u1 = _mm256_load_si256(us_ptr.add(i + 16) as *const __m256i);
        let wu0 = _mm256_load_si256(wu_ptr.add(i) as *const __m256i);
        let wu1 = _mm256_load_si256(wu_ptr.add(i + 16) as *const __m256i);

        let cu0 = _mm256_min_epi16(_mm256_max_epi16(u0, zero), qa);
        let cu1 = _mm256_min_epi16(_mm256_max_epi16(u1, zero), qa);

        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_mullo_epi16(cu0, wu0), cu0));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_mullo_epi16(cu1, wu1), cu1));

        let t0 = _mm256_load_si256(them_ptr.add(i) as *const __m256i);
        let t1 = _mm256_load_si256(them_ptr.add(i + 16) as *const __m256i);
        let wt0 = _mm256_load_si256(wt_ptr.add(i) as *const __m256i);
        let wt1 = _mm256_load_si256(wt_ptr.add(i + 16) as *const __m256i);

        let ct0 = _mm256_min_epi16(_mm256_max_epi16(t0, zero), qa);
        let ct1 = _mm256_min_epi16(_mm256_max_epi16(t1, zero), qa);

        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_mullo_epi16(ct0, wt0), ct0));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_mullo_epi16(ct1, wt1), ct1));

        i += 32;
    }

    let acc = _mm256_add_epi32(
        _mm256_add_epi32(acc0, acc1),
        _mm256_add_epi32(acc2, acc3),
    );

    // Widen 8 x i32 -> 2 x (4 x i64) before horizontal reduction.
    let lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(acc));
    let hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(acc));
    let sum4 = _mm256_add_epi64(lo, hi);
    let sum2 = _mm_add_epi64(
        _mm256_castsi256_si128(sum4),
        _mm256_extracti128_si256::<1>(sum4),
    );
    let lane0 = _mm_cvtsi128_si64(sum2);
    let lane1 = _mm_cvtsi128_si64(_mm_unpackhi_epi64(sum2, sum2));
    lane0 + lane1
}

// Compile-time / runtime SIMD dispatch wrappers.

#[inline(always)]
fn dispatch_sub1_add1(
    dst: &mut AlignedHidden,
    src: &AlignedHidden,
    sub0: &AlignedHidden,
    add0: &AlignedHidden,
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        sub1_add1_avx2(dst, src, sub0, add0);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                sub1_add1_avx2(dst, src, sub0, add0);
            }
        } else {
            sub1_add1_scalar(dst, src, sub0, add0);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        sub1_add1_scalar(dst, src, sub0, add0);
    }
}

#[inline(always)]
fn dispatch_sub2_add1(
    dst: &mut AlignedHidden,
    src: &AlignedHidden,
    sub0: &AlignedHidden,
    sub1: &AlignedHidden,
    add0: &AlignedHidden,
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        sub2_add1_avx2(dst, src, sub0, sub1, add0);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                sub2_add1_avx2(dst, src, sub0, sub1, add0);
            }
        } else {
            sub2_add1_scalar(dst, src, sub0, sub1, add0);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        sub2_add1_scalar(dst, src, sub0, sub1, add0);
    }
}

#[inline(always)]
fn dispatch_sub2_add2(
    dst: &mut AlignedHidden,
    src: &AlignedHidden,
    sub0: &AlignedHidden,
    sub1: &AlignedHidden,
    add0: &AlignedHidden,
    add1: &AlignedHidden,
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        sub2_add2_avx2(dst, src, sub0, sub1, add0, add1);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                sub2_add2_avx2(dst, src, sub0, sub1, add0, add1);
            }
        } else {
            sub2_add2_scalar(dst, src, sub0, sub1, add0, add1);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        sub2_add2_scalar(dst, src, sub0, sub1, add0, add1);
    }
}

#[inline(always)]
fn dispatch_batch_add_sub(
    acc: &mut AlignedHidden,
    ft_weights: &[AlignedHidden],
    adds: &[u16],
    subs: &[u16],
) {
    debug_assert!(adds.iter().all(|&i| (i as usize) < ft_weights.len()));
    debug_assert!(subs.iter().all(|&i| (i as usize) < ft_weights.len()));

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        batch_add_sub_avx2(acc, ft_weights, adds, subs);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                batch_add_sub_avx2(acc, ft_weights, adds, subs);
            }
        } else {
            batch_add_sub_scalar(acc, ft_weights, adds, subs);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        batch_add_sub_scalar(acc, ft_weights, adds, subs);
    }
}

#[inline(always)]
fn dispatch_screlu_forward(
    us: &AlignedHidden,
    them: &AlignedHidden,
    w_us: &AlignedHidden,
    w_them: &AlignedHidden,
) -> i64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        screlu_forward_avx2(us, them, w_us, w_them)
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { screlu_forward_avx2(us, them, w_us, w_them) }
        } else {
            screlu_forward_scalar(us, them, w_us, w_them)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        screlu_forward_scalar(us, them, w_us, w_them)
    }
}

// Dual-perspective 64-byte-aligned accumulator.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(64))]
pub struct Accumulator {
    /// Indexed by `Color::index()` (`0` = White perspective, `1` = Black perspective).
    pub persp: [AlignedHidden; 2],
}

impl Accumulator {
    #[inline]
    pub const fn zeroed() -> Self {
        Self {
            persp: [AlignedHidden::ZERO, AlignedHidden::ZERO],
        }
    }

    /// Rebuilds both White and Black perspective accumulators from scratch for `board`.
    pub fn refresh(&mut self, board: &Board, net: &NnueNet) {
        self.refresh_perspective(board, Color::White, net);
        self.refresh_perspective(board, Color::Black, net);
    }

    fn refresh_perspective(&mut self, board: &Board, pov: Color, net: &NnueNet) {
        let (bucket, _, sq_xor) = perspective_king_state(pov, board.king_sq(pov), net);
        let bucket_base = bucket * NNUE_INPUT_SIZE;

        let mut adds: [MaybeUninit<u16>; 64] = [const { MaybeUninit::uninit() }; 64];
        let mut add_len = 0usize;

        for idx12 in 0..12 {
            let mut bb = board.pieces[idx12];
            while bb != 0 {
                let sq = pop_lsb(&mut bb);
                adds[add_len].write(piece12_feature_index(pov, bucket_base, sq_xor, idx12, sq) as u16);
                add_len += 1;
            }
        }

        let dst = &mut self.persp[pov.index()];
        *dst = *net.ft_bias;
        if add_len > 0 {
            let add_slice =
                unsafe { std::slice::from_raw_parts(adds.as_ptr() as *const u16, add_len) };
            dispatch_batch_add_sub(dst, &net.ft_weights, add_slice, &[]);
        }
    }

    /// Runs the exact integer SCReLU forward pass for `(side_to_move, out_bucket)` and returns
    /// raw NNUE centipawns clamped to `[-25_000, 25_000]`.
    #[inline]
    pub fn forward(&self, side_to_move: Color, out_bucket: usize, net: &NnueNet) -> i32 {
        let us = &self.persp[side_to_move.index()];
        let them = &self.persp[side_to_move.flip().index()];
        let bucket = out_bucket.min(NNUE_OUTPUT_BUCKETS - 1);
        let ob = &net.out_weights[bucket];

        let sum_i64 = dispatch_screlu_forward(us, them, &ob.us, &ob.them);
        let raw = (sum_i64 / NNUE_QA as i64) + (net.out_bias[bucket] as i64);
        let eval_cp = ((raw * NNUE_SCALE as i64) / ((NNUE_QA * NNUE_QB) as i64)) as i32;
        eval_cp.clamp(-EVAL_CLAMP, EVAL_CLAMP)
    }
}

/// Evaluates `board` from scratch using pure `TTNN v2` NNUE centipawns (no 50-move dampening).
pub fn evaluate_static(board: &Board, net: &NnueNet) -> i32 {
    let mut acc = Accumulator::zeroed();
    acc.refresh(board, net);
    acc.forward(board.side, output_bucket(board), net)
}

// Per-worker Finny Table SoA (`[pov: 2][mirrored: 2][bucket: 8]`, heap-boxed, zero padding).

struct FinnyTable {
    /// Flattened `[pov: 2][mirrored: 2][bucket: 8]` (`32` entries: 32 KiB accs + 3 KiB pieces).
    accs: Box<[AlignedHidden]>,
    pieces: Box<[[u64; 12]]>,
}

impl FinnyTable {
    const ENTRY_COUNT: usize = 2 * 2 * NNUE_INPUT_BUCKETS;

    fn new() -> Self {
        Self {
            accs: vec![AlignedHidden::ZERO; Self::ENTRY_COUNT].into_boxed_slice(),
            pieces: vec![[0u64; 12]; Self::ENTRY_COUNT].into_boxed_slice(),
        }
    }

    fn reset_for_net(&mut self, net: &NnueNet) {
        let bias = *net.ft_bias;
        self.accs.fill(bias);
        self.pieces.fill([0u64; 12]);
    }

    #[inline(always)]
    fn entry_idx(pov: usize, mirrored: bool, bucket: usize) -> usize {
        (pov * 2 + (mirrored as usize)) * NNUE_INPUT_BUCKETS + bucket
    }
}

// Compact O(1) dirty move record and lazy per-perspective `NnueStack`.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum DirtyKind {
    None = 0,
    Sub1Add1 = 1,
    Sub2Add1 = 2,
    Sub2Add2 = 3,
}

#[derive(Clone, Copy, Debug, Default)]
struct DirtyPiece {
    idx12: u8,
    sq: u8,
}

#[derive(Clone, Copy, Debug)]
struct DirtyMove {
    kind: DirtyKind,
    /// `0` = White king moved, `1` = Black king moved, `2` = no king moved.
    /// Whenever a king moves (including castling), `sub0.sq` is `from` and `add0.sq` is `to`.
    king_moved_color: u8,
    sub0: DirtyPiece,
    sub1: DirtyPiece,
    add0: DirtyPiece,
    add1: DirtyPiece,
}

impl DirtyMove {
    const EMPTY: Self = Self {
        kind: DirtyKind::None,
        king_moved_color: NO_KING_MOVE,
        sub0: DirtyPiece { idx12: 0, sq: 0 },
        sub1: DirtyPiece { idx12: 0, sq: 0 },
        add0: DirtyPiece { idx12: 0, sq: 0 },
        add1: DirtyPiece { idx12: 0, sq: 0 },
    };

    /// Records the exact piece delta BEFORE `board.make_move(mv)` in O(1) with zero feature math.
    #[inline(always)]
    fn from_pre_move(board: &Board, mv: Move) -> Self {
        let from = mv.from_sq();
        let to = mv.to_sq();
        let flags = mv.flags();
        let us = board.side;
        let them = us.flip();

        let Some(moved) = board.mailbox[from as usize] else {
            return Self::EMPTY;
        };
        let moved_idx12 = moved.index12() as u8;
        let king_moved_color = if moved.kind == PieceKind::King {
            us.index() as u8
        } else {
            NO_KING_MOVE
        };

        let sub0 = DirtyPiece {
            idx12: moved_idx12,
            sq: from,
        };

        match flags {
            FLAG_QUIET | FLAG_DOUBLE_PAWN => Self {
                kind: DirtyKind::Sub1Add1,
                king_moved_color,
                sub0,
                sub1: DirtyPiece::default(),
                add0: DirtyPiece {
                    idx12: moved_idx12,
                    sq: to,
                },
                add1: DirtyPiece::default(),
            },
            FLAG_CAPTURE => {
                let cap_idx12 = board.mailbox[to as usize]
                    .map(|p| p.index12() as u8)
                    .unwrap_or(0);
                Self {
                    kind: DirtyKind::Sub2Add1,
                    king_moved_color,
                    sub0,
                    sub1: DirtyPiece {
                        idx12: cap_idx12,
                        sq: to,
                    },
                    add0: DirtyPiece {
                        idx12: moved_idx12,
                        sq: to,
                    },
                    add1: DirtyPiece::default(),
                }
            }
            FLAG_EP_CAPTURE => {
                let cap_sq = if us == Color::White { to - 8 } else { to + 8 };
                let cap_idx12 = Piece::new(them, PieceKind::Pawn).index12() as u8;
                Self {
                    kind: DirtyKind::Sub2Add1,
                    king_moved_color,
                    sub0,
                    sub1: DirtyPiece {
                        idx12: cap_idx12,
                        sq: cap_sq,
                    },
                    add0: DirtyPiece {
                        idx12: moved_idx12,
                        sq: to,
                    },
                    add1: DirtyPiece::default(),
                }
            }
            FLAG_KING_CASTLE => {
                let (r_from, r_to) = if us == Color::White { (7, 5) } else { (63, 61) };
                let rook_idx12 = Piece::new(us, PieceKind::Rook).index12() as u8;
                Self {
                    kind: DirtyKind::Sub2Add2,
                    king_moved_color,
                    sub0,
                    sub1: DirtyPiece {
                        idx12: rook_idx12,
                        sq: r_from,
                    },
                    add0: DirtyPiece {
                        idx12: moved_idx12,
                        sq: to,
                    },
                    add1: DirtyPiece {
                        idx12: rook_idx12,
                        sq: r_to,
                    },
                }
            }
            FLAG_QUEEN_CASTLE => {
                let (r_from, r_to) = if us == Color::White { (0, 3) } else { (56, 59) };
                let rook_idx12 = Piece::new(us, PieceKind::Rook).index12() as u8;
                Self {
                    kind: DirtyKind::Sub2Add2,
                    king_moved_color,
                    sub0,
                    sub1: DirtyPiece {
                        idx12: rook_idx12,
                        sq: r_from,
                    },
                    add0: DirtyPiece {
                        idx12: moved_idx12,
                        sq: to,
                    },
                    add1: DirtyPiece {
                        idx12: rook_idx12,
                        sq: r_to,
                    },
                }
            }
            _ => {
                // Promotions (quiet or capture)
                let promo_kind = mv.promotion_piece().unwrap_or(PieceKind::Queen);
                let promo_idx12 = Piece::new(us, promo_kind).index12() as u8;
                if let Some(cap) = board.mailbox[to as usize] {
                    Self {
                        kind: DirtyKind::Sub2Add1,
                        king_moved_color,
                        sub0,
                        sub1: DirtyPiece {
                            idx12: cap.index12() as u8,
                            sq: to,
                        },
                        add0: DirtyPiece {
                            idx12: promo_idx12,
                            sq: to,
                        },
                        add1: DirtyPiece::default(),
                    }
                } else {
                    Self {
                        kind: DirtyKind::Sub1Add1,
                        king_moved_color,
                        sub0,
                        sub1: DirtyPiece::default(),
                        add0: DirtyPiece {
                            idx12: promo_idx12,
                            sq: to,
                        },
                        add1: DirtyPiece::default(),
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SlotMeta {
    dirty: DirtyMove,
    computed: [bool; 2],
}

impl SlotMeta {
    const EMPTY: Self = Self {
        dirty: DirtyMove::EMPTY,
        computed: [false, false],
    };
}

/// Per-worker lazy dual-perspective accumulator stack with SoA metadata and Finny Table.
/// All large buffers are heap-allocated (`Box<[...]>`), keeping `NnueStack` tiny on the stack.
pub struct NnueStack {
    accs: Box<[Accumulator]>,
    meta: Box<[SlotMeta]>,
    finny: FinnyTable,
    ply: usize,
    overflow_depth: usize,
    loaded_net_id: u64,
}

impl Default for NnueStack {
    fn default() -> Self {
        Self::new()
    }
}

impl NnueStack {
    pub fn new() -> Self {
        Self {
            accs: vec![Accumulator::zeroed(); MAX_STACK_PLY].into_boxed_slice(),
            meta: vec![SlotMeta::EMPTY; MAX_STACK_PLY].into_boxed_slice(),
            finny: FinnyTable::new(),
            ply: 0,
            overflow_depth: 0,
            loaded_net_id: 0,
        }
    }

    #[inline(always)]
    fn ensure_net_synced(&mut self, net: &NnueNet) {
        if self.loaded_net_id != net.net_id {
            self.finny.reset_for_net(net);
            for m in self.meta[..=self.ply].iter_mut() {
                m.computed = [false, false];
            }
            self.loaded_net_id = net.net_id;
        }
    }

    /// Resets the stack to ply 0 and refreshes both perspectives through the Finny Table
    /// (preserving warm Finny entries whenever `net.net_id()` is unchanged).
    pub fn refresh(&mut self, board: &Board, net: &NnueNet) {
        self.ply = 0;
        self.overflow_depth = 0;
        self.ensure_net_synced(net);
        self.refresh_perspective_finny(board, Color::White, net);
        self.refresh_perspective_finny(board, Color::Black, net);
    }

    /// Records a compact piece delta in O(1) with ZERO accumulator math.
    /// MUST be called strictly BEFORE `board.make_move(mv)`.
    #[inline(always)]
    pub fn push_move(&mut self, board: &Board, mv: Move, _net: &NnueNet) {
        if self.overflow_depth > 0 || self.ply + 1 >= MAX_STACK_PLY {
            self.overflow_depth += 1;
            return;
        }
        self.ply += 1;
        let m = &mut self.meta[self.ply];
        m.dirty = DirtyMove::from_pre_move(board, mv);
        m.computed = [false, false];
    }

    /// Pops the top accumulator ply in O(1).
    #[inline(always)]
    pub fn pop_move(&mut self) {
        if self.overflow_depth > 0 {
            self.overflow_depth -= 1;
        } else if self.ply > 0 {
            self.ply -= 1;
        }
    }

    /// Returns a reference to the active ply's `Accumulator`.
    /// Call after `refresh()` or `evaluate()` to observe fully materialized perspectives.
    #[inline(always)]
    pub fn current(&self) -> &Accumulator {
        &self.accs[self.ply]
    }

    /// Lazily materializes both perspectives independently (via fused incremental SIMD updates
    /// or Finny Table refresh on king-bucket/mirror crossings) and evaluates `board` in raw cp.
    #[inline]
    pub fn evaluate(&mut self, board: &Board, net: &NnueNet) -> i32 {
        if self.overflow_depth > 0 {
            return evaluate_static(board, net);
        }

        self.ensure_net_synced(net);
        self.materialize_perspective(board, Color::White, net);
        self.materialize_perspective(board, Color::Black, net);

        self.accs[self.ply].forward(board.side, output_bucket(board), net)
    }

    #[inline]
    fn materialize_perspective(&mut self, board: &Board, pov: Color, net: &NnueNet) {
        let pov_idx = pov.index();
        if self.meta[self.ply].computed[pov_idx] {
            return;
        }

        // Walk backward through compact 12 B `SlotMeta` entries to find the nearest clean
        // ancestor for `pov`, aborting if any ply crosses a bucket or mirror boundary.
        let mut clean_ply: Option<usize> = None;
        let mut need_finny = false;
        let mut cur = self.ply;

        while cur > 0 {
            let dirty = self.meta[cur].dirty;
            if dirty.king_moved_color == pov_idx as u8
                && king_bucket_or_mirror_changed(pov, dirty.sub0.sq, dirty.add0.sq, net)
            {
                need_finny = true;
                break;
            }
            cur -= 1;
            if self.meta[cur].computed[pov_idx] {
                clean_ply = Some(cur);
                break;
            }
        }

        if need_finny || clean_ply.is_none() {
            self.refresh_perspective_finny(board, pov, net);
            return;
        }

        // No ply in `(start_clean + 1)..=self.ply` changed `pov`'s king bucket or mirror state,
        // so `board.king_sq(pov)` defines the exact `(bucket, sq_xor)` for every ply in the segment.
        let start_clean = clean_ply.unwrap();
        let (bucket, _, sq_xor) = perspective_king_state(pov, board.king_sq(pov), net);
        let bucket_base = bucket * NNUE_INPUT_SIZE;
        let ft_weights = &net.ft_weights;

        for p in (start_clean + 1)..=self.ply {
            let (left, right) = self.accs.split_at_mut(p);
            let src = &left[p - 1].persp[pov_idx];
            let dst = &mut right[0].persp[pov_idx];
            let dirty = self.meta[p].dirty;

            match dirty.kind {
                DirtyKind::Sub1Add1 => {
                    let s0 = piece12_feature_index(
                        pov,
                        bucket_base,
                        sq_xor,
                        dirty.sub0.idx12 as usize,
                        dirty.sub0.sq,
                    );
                    let a0 = piece12_feature_index(
                        pov,
                        bucket_base,
                        sq_xor,
                        dirty.add0.idx12 as usize,
                        dirty.add0.sq,
                    );
                    debug_assert!(s0 < ft_weights.len() && a0 < ft_weights.len());
                    unsafe {
                        dispatch_sub1_add1(
                            dst,
                            src,
                            ft_weights.get_unchecked(s0),
                            ft_weights.get_unchecked(a0),
                        );
                    }
                }
                DirtyKind::Sub2Add1 => {
                    let s0 = piece12_feature_index(
                        pov,
                        bucket_base,
                        sq_xor,
                        dirty.sub0.idx12 as usize,
                        dirty.sub0.sq,
                    );
                    let s1 = piece12_feature_index(
                        pov,
                        bucket_base,
                        sq_xor,
                        dirty.sub1.idx12 as usize,
                        dirty.sub1.sq,
                    );
                    let a0 = piece12_feature_index(
                        pov,
                        bucket_base,
                        sq_xor,
                        dirty.add0.idx12 as usize,
                        dirty.add0.sq,
                    );
                    debug_assert!(
                        s0 < ft_weights.len() && s1 < ft_weights.len() && a0 < ft_weights.len()
                    );
                    unsafe {
                        dispatch_sub2_add1(
                            dst,
                            src,
                            ft_weights.get_unchecked(s0),
                            ft_weights.get_unchecked(s1),
                            ft_weights.get_unchecked(a0),
                        );
                    }
                }
                DirtyKind::Sub2Add2 => {
                    let s0 = piece12_feature_index(
                        pov,
                        bucket_base,
                        sq_xor,
                        dirty.sub0.idx12 as usize,
                        dirty.sub0.sq,
                    );
                    let s1 = piece12_feature_index(
                        pov,
                        bucket_base,
                        sq_xor,
                        dirty.sub1.idx12 as usize,
                        dirty.sub1.sq,
                    );
                    let a0 = piece12_feature_index(
                        pov,
                        bucket_base,
                        sq_xor,
                        dirty.add0.idx12 as usize,
                        dirty.add0.sq,
                    );
                    let a1 = piece12_feature_index(
                        pov,
                        bucket_base,
                        sq_xor,
                        dirty.add1.idx12 as usize,
                        dirty.add1.sq,
                    );
                    debug_assert!(
                        s0 < ft_weights.len()
                            && s1 < ft_weights.len()
                            && a0 < ft_weights.len()
                            && a1 < ft_weights.len()
                    );
                    unsafe {
                        dispatch_sub2_add2(
                            dst,
                            src,
                            ft_weights.get_unchecked(s0),
                            ft_weights.get_unchecked(s1),
                            ft_weights.get_unchecked(a0),
                            ft_weights.get_unchecked(a1),
                        );
                    }
                }
                DirtyKind::None => {
                    *dst = *src;
                }
            }

            self.meta[p].computed[pov_idx] = true;
        }
    }

    /// Updates the Finny Table entry for `(pov, mirrored, bucket)` via XOR piece diff +
    /// register-tiled batch SIMD update, then copies the refreshed accumulator into `self.ply`.
    fn refresh_perspective_finny(&mut self, board: &Board, pov: Color, net: &NnueNet) {
        let pov_idx = pov.index();
        let (bucket, mirrored, sq_xor) = perspective_king_state(pov, board.king_sq(pov), net);
        let bucket_base = bucket * NNUE_INPUT_SIZE;

        let f_idx = FinnyTable::entry_idx(pov_idx, mirrored, bucket);
        let entry_acc = &mut self.finny.accs[f_idx];
        let entry_pieces = &mut self.finny.pieces[f_idx];

        let mut adds: [MaybeUninit<u16>; 64] = [const { MaybeUninit::uninit() }; 64];
        let mut subs: [MaybeUninit<u16>; 64] = [const { MaybeUninit::uninit() }; 64];
        let mut add_len = 0usize;
        let mut sub_len = 0usize;

        for idx12 in 0..12 {
            let old_bb = entry_pieces[idx12];
            let new_bb = board.pieces[idx12];
            if old_bb == new_bb {
                continue;
            }
            entry_pieces[idx12] = new_bb;

            let mut added = new_bb & !old_bb;
            while added != 0 {
                let sq = pop_lsb(&mut added);
                adds[add_len]
                    .write(piece12_feature_index(pov, bucket_base, sq_xor, idx12, sq) as u16);
                add_len += 1;
            }

            let mut removed = old_bb & !new_bb;
            while removed != 0 {
                let sq = pop_lsb(&mut removed);
                subs[sub_len]
                    .write(piece12_feature_index(pov, bucket_base, sq_xor, idx12, sq) as u16);
                sub_len += 1;
            }
        }

        if add_len > 0 || sub_len > 0 {
            let add_slice =
                unsafe { std::slice::from_raw_parts(adds.as_ptr() as *const u16, add_len) };
            let sub_slice =
                unsafe { std::slice::from_raw_parts(subs.as_ptr() as *const u16, sub_len) };
            dispatch_batch_add_sub(entry_acc, &net.ft_weights, add_slice, sub_slice);
        }

        self.accs[self.ply].persp[pov_idx] = *entry_acc;
        self.meta[self.ply].computed[pov_idx] = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chess::bitboard::SplitMix64;
    use crate::chess::movegen::find_legal_move_uci;

    fn assert_stack_matches_fresh(stack: &mut NnueStack, board: &Board, net: &NnueNet, ctx: &str) {
        let eval_stack = stack.evaluate(board, net);
        let mut fresh = Accumulator::zeroed();
        fresh.refresh(board, net);
        let eval_fresh = fresh.forward(board.side, output_bucket(board), net);

        assert_eq!(
            *stack.current(),
            fresh,
            "Accumulator mismatch vs from-scratch refresh ({})",
            ctx
        );
        assert_eq!(
            eval_stack, eval_fresh,
            "Eval mismatch vs from-scratch forward ({})",
            ctx
        );
        assert_eq!(
            eval_stack,
            evaluate_static(board, net),
            "Eval mismatch vs evaluate_static ({})",
            ctx
        );
    }

    #[test]
    fn test_embedded_ttnn_v2_load_startpos_roundtrip_and_invariants() {
        let net = NnueNet::embedded();
        assert!(net.is_external);
        assert_eq!(net.flags(), TTNN_FLAG_MIRROR);
        assert_eq!(net.layout_id(), TTNN_LAYOUT_ID);
        assert!(net.bucket_layout().iter().all(|&b| (b as usize) < NNUE_INPUT_BUCKETS));

        for b in net.out_weights.iter() {
            for &w in b.us.0.iter().chain(b.them.0.iter()) {
                assert!(
                    (-128..=127).contains(&w),
                    "Embedded output weight {} outside [-128, 127]",
                    w
                );
            }
        }

        // Quantized TTNN v2 startpos eval is +22 cp (raw 908 * 400 / 16320).
        let startpos = Board::startpos();
        let sp_eval = evaluate_static(&startpos, &net);
        assert_eq!(
            sp_eval, 22,
            "Expected exact quantized TTNN v2 startpos eval 22 cp, got {} cp",
            sp_eval
        );

        // Exact binary roundtrip: serialize_to_bytes -> load_from_bytes
        let bytes = net.serialize_to_bytes();
        assert_eq!(bytes.len(), TTNN_V2_FILE_SIZE);
        assert_eq!(bytes.as_slice(), EMBEDDED_NET_BYTES);

        let reloaded = NnueNet::load_from_bytes(&bytes, "roundtrip".to_string())
            .expect("roundtrip load must succeed");
        assert_ne!(net.net_id(), reloaded.net_id());
        assert_eq!(evaluate_static(&startpos, &reloaded), sp_eval);

        // Hard load-time invariant: reject out_weights = 128 and -129
        let out_weights_offset =
            TTNN_HEADER_BYTES + (TTNN_FT_WEIGHTS_LEN * 2) + (NNUE_HIDDEN_SIZE * 2);

        let mut bad_hi = bytes.clone();
        bad_hi[out_weights_offset..out_weights_offset + 2].copy_from_slice(&128i16.to_le_bytes());
        assert!(
            NnueNet::load_from_bytes(&bad_hi, "bad_hi".to_string()).is_err(),
            "Must reject out_weight = 128"
        );

        let mut bad_lo = bytes.clone();
        let last_w = out_weights_offset + (TTNN_OUT_WEIGHTS_LEN - 1) * 2;
        bad_lo[last_w..last_w + 2].copy_from_slice(&(-129i16).to_le_bytes());
        assert!(
            NnueNet::load_from_bytes(&bad_lo, "bad_lo".to_string()).is_err(),
            "Must reject out_weight = -129"
        );

        // Bucket layout entry >= 8 must also be rejected
        let mut bad_bucket = bytes;
        bad_bucket[40 + 7] = 8;
        assert!(
            NnueNet::load_from_bytes(&bad_bucket, "bad_bucket".to_string()).is_err(),
            "Must reject bucket_layout entry >= 8"
        );
    }

    #[test]
    fn test_lazy_finny_incremental_parity_all_move_types_and_edge_cases() {
        let net = NnueNet::embedded();

        // 1. Kiwipete: both castles (king bucket/mirror shifts), EP, captures, lazy multi-ply skip
        let kiwi_fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
        let mut board = Board::from_fen(kiwi_fen).unwrap();
        let mut stack = NnueStack::new();
        stack.refresh(&board, &net);
        assert_stack_matches_fresh(&mut stack, &board, &net, "kiwipete root");

        // Branch A: kingside White castle, queenside Black castle (mirror flip!), EP, check evasion (c8b8), capture
        let seq_a = ["e1g1", "e8c8", "a2a4", "b4a3", "e2a6", "c8b8", "g2g3", "d7d6"];
        for uci in seq_a {
            let mv = find_legal_move_uci(&mut board, uci).expect(uci);
            stack.push_move(&board, mv, &net);
            board.make_move(mv);
            assert_stack_matches_fresh(&mut stack, &board, &net, uci);
        }
        for _ in seq_a {
            board.unmake_move();
            stack.pop_move();
        }
        assert_stack_matches_fresh(&mut stack, &board, &net, "kiwipete after unwind A");

        // Branch B: multi-ply lazy skip (push 5 plies incl. queenside White castle + kingside Black
        // castle WITHOUT calling evaluate in between, then evaluate, pop 2, branch, evaluate)
        let lazy_seq = ["e1c1", "e8g8", "g2h3", "b6d5", "e4d5"];
        for uci in lazy_seq {
            let mv = find_legal_move_uci(&mut board, uci).expect(uci);
            stack.push_move(&board, mv, &net);
            board.make_move(mv);
        }
        assert_stack_matches_fresh(&mut stack, &board, &net, "kiwipete after 5-ply lazy skip");

        // Pop 2 plies and branch onto a different line (tests intermediate uncomputed slots)
        for _ in 0..2 {
            board.unmake_move();
            stack.pop_move();
        }
        assert_stack_matches_fresh(&mut stack, &board, &net, "kiwipete after pop 2 from lazy");
        let alt = find_legal_move_uci(&mut board, "f6d5").expect("f6d5");
        stack.push_move(&board, alt, &net);
        board.make_move(alt);
        assert_stack_matches_fresh(&mut stack, &board, &net, "kiwipete alt branch f6d5");

        // 2. Manual king walks crossing d/e mirror line AND bucket ranks
        let mut king_board = Board::from_fen("4k3/p6p/8/8/8/8/P6P/4K3 w - - 0 1").unwrap();
        stack.refresh(&king_board, &net);
        assert_stack_matches_fresh(&mut stack, &king_board, &net, "king walk root");

        let king_walk = [
            "e1d1", "e8d8", // cross mirror line e<->d for both sides
            "d1e1", "d8e8", // cross back d<->e (hits warm Finny entries!)
            "e1e2", "e8e7", // rank 1->2
            "e2e3", "e7e6", // rank 2->3 (bucket boundary)
            "e3d3", "e6f6", // lateral separation before rank 3->4/5 step
            "d3c4", "f6g5", // rank 3->4 (bucket boundary) without adjacent kings
            "c4d4", "g5h5", // mirror crossing on rank 4
        ];
        for uci in king_walk {
            let mv = find_legal_move_uci(&mut king_board, uci).expect(uci);
            stack.push_move(&king_board, mv, &net);
            king_board.make_move(mv);
            assert_stack_matches_fresh(&mut stack, &king_board, &net, uci);
        }

        // Lazy skip across a mirror roundtrip (d4->e4->d4) then pop back to intermediate ply!
        let mirror_skip = ["d4e4", "h5g5", "e4d4", "g5h5"];
        for uci in mirror_skip {
            let mv = find_legal_move_uci(&mut king_board, uci).expect(uci);
            stack.push_move(&king_board, mv, &net);
            king_board.make_move(mv);
        }
        assert_stack_matches_fresh(&mut stack, &king_board, &net, "mirror skip tip");
        for step in 0..mirror_skip.len() {
            king_board.unmake_move();
            stack.pop_move();
            assert_stack_matches_fresh(
                &mut stack,
                &king_board,
                &net,
                &format!("mirror skip unwind {}", step),
            );
        }

        // 3. All 4 quiet promotions & all 4 capture promotions (both White and Black)
        let promo_w = "3r1n1k/4P3/8/8/8/8/8/K7 w - - 0 1";
        let mut pb = Board::from_fen(promo_w).unwrap();
        stack.refresh(&pb, &net);
        for uci in [
            "e7e8q", "e7e8r", "e7e8b", "e7e8n", "e7d8q", "e7d8r", "e7d8b", "e7d8n", "e7f8q",
        ] {
            let mv = find_legal_move_uci(&mut pb, uci).expect(uci);
            stack.push_move(&pb, mv, &net);
            pb.make_move(mv);
            assert_stack_matches_fresh(&mut stack, &pb, &net, uci);
            pb.unmake_move();
            stack.pop_move();
        }

        let promo_b = "k7/8/8/8/8/8/4p3/3R1N1K b - - 0 1";
        let mut pb_b = Board::from_fen(promo_b).unwrap();
        stack.refresh(&pb_b, &net);
        for uci in [
            "e2e1q", "e2e1r", "e2e1b", "e2e1n", "e2d1q", "e2d1r", "e2d1b", "e2d1n",
        ] {
            let mv = find_legal_move_uci(&mut pb_b, uci).expect(uci);
            stack.push_move(&pb_b, mv, &net);
            pb_b.make_move(mv);
            assert_stack_matches_fresh(&mut stack, &pb_b, &net, uci);
            pb_b.unmake_move();
            stack.pop_move();
        }

        // 4. Null moves (both after materialized state and after lazy pending moves)
        let mut nb = Board::startpos();
        stack.refresh(&nb, &net);
        for uci in ["e2e4", "e7e5", "g1f3"] {
            let mv = find_legal_move_uci(&mut nb, uci).expect(uci);
            stack.push_move(&nb, mv, &net);
            nb.make_move(mv);
        }
        // Make null move while plies 1..=3 are still lazy/uncomputed!
        let null_undo = nb.make_null_move();
        assert_stack_matches_fresh(&mut stack, &nb, &net, "after lazy null move");
        let after_null = find_legal_move_uci(&mut nb, "f1c4").expect("f1c4");
        stack.push_move(&nb, after_null, &net);
        nb.make_move(after_null);
        assert_stack_matches_fresh(&mut stack, &nb, &net, "move after null move");
        nb.unmake_move();
        stack.pop_move();
        nb.unmake_null_move(null_undo);
        assert_stack_matches_fresh(&mut stack, &nb, &net, "after unmake null move");

        // 5. Net-swap Finny invalidation (same NnueStack, different net_id without explicit refresh)
        let mut alt_bytes = net.serialize_to_bytes();
        // Flip sign of all out_bias entries and shift ft_bias[0] by +17
        let ft_bias_off = TTNN_HEADER_BYTES + TTNN_FT_WEIGHTS_LEN * 2;
        let b0 = i16::from_le_bytes([alt_bytes[ft_bias_off], alt_bytes[ft_bias_off + 1]]);
        alt_bytes[ft_bias_off..ft_bias_off + 2].copy_from_slice(&b0.wrapping_add(17).to_le_bytes());
        let ob_off = TTNN_V2_FILE_SIZE - NNUE_OUTPUT_BUCKETS * 4;
        for k in 0..NNUE_OUTPUT_BUCKETS {
            let off = ob_off + k * 4;
            let v = i32::from_le_bytes([
                alt_bytes[off],
                alt_bytes[off + 1],
                alt_bytes[off + 2],
                alt_bytes[off + 3],
            ]);
            alt_bytes[off..off + 4].copy_from_slice(&v.wrapping_neg().to_le_bytes());
        }
        let alt_net = NnueNet::load_from_bytes(&alt_bytes, "alt_net".to_string()).unwrap();

        assert_stack_matches_fresh(&mut stack, &nb, &alt_net, "net swap to alt_net");
        assert_stack_matches_fresh(&mut stack, &nb, &net, "net swap back to embedded");
    }

    #[test]
    fn test_avx2_vs_scalar_bit_exactness_extreme_and_random() {
        #[cfg(target_arch = "x86_64")]
        {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return;
            }

            let mut rng = SplitMix64::new(0x5449_5441_4E5F_5633);
            let boundary_acts: [i16; 11] = [
                i16::MIN,
                -255,
                -1,
                0,
                1,
                181,
                182,
                254,
                255,
                256,
                i16::MAX,
            ];
            let boundary_weights: [i16; 6] = [-128, -127, -1, 0, 1, 127];

            // 1. Worst-case SCReLU overflow stress (all +255 * +127 * +255, and all +255 * -128 * +255)
            // Total sum magnitude = 1024 * 255 * 128 * 255 = 8,522,956,800 > i32::MAX (tests i64 widening!)
            let all_255 = AlignedHidden([255i16; NNUE_HIDDEN_SIZE]);
            let all_127 = AlignedHidden([127i16; NNUE_HIDDEN_SIZE]);
            let all_neg128 = AlignedHidden([-128i16; NNUE_HIDDEN_SIZE]);

            let s_max = screlu_forward_scalar(&all_255, &all_255, &all_127, &all_127);
            let a_max = unsafe { screlu_forward_avx2(&all_255, &all_255, &all_127, &all_127) };
            assert_eq!(s_max, 1024i64 * 255 * 127 * 255);
            assert_eq!(a_max, s_max, "SCReLU max-positive overflow mismatch");

            let s_min = screlu_forward_scalar(&all_255, &all_255, &all_neg128, &all_neg128);
            let a_min =
                unsafe { screlu_forward_avx2(&all_255, &all_255, &all_neg128, &all_neg128) };
            assert_eq!(s_min, 1024i64 * 255 * (-128) * 255);
            assert_eq!(a_min, s_min, "SCReLU max-negative overflow mismatch");

            // 2. Boundary combinations including 181/182 (where v*v overflows i16, proving v*w first!)
            for &act_val in &boundary_acts {
                for &w_val in &boundary_weights {
                    let u = AlignedHidden([act_val; NNUE_HIDDEN_SIZE]);
                    let t = AlignedHidden([act_val.wrapping_neg(); NNUE_HIDDEN_SIZE]);
                    let wu = AlignedHidden([w_val; NNUE_HIDDEN_SIZE]);
                    let wt = AlignedHidden([w_val; NNUE_HIDDEN_SIZE]);
                    let sc = screlu_forward_scalar(&u, &t, &wu, &wt);
                    let av = unsafe { screlu_forward_avx2(&u, &t, &wu, &wt) };
                    assert_eq!(
                        av, sc,
                        "SCReLU boundary mismatch for act={}, w={}",
                        act_val, w_val
                    );
                }
            }

            // 3. Randomized stress across all 5 AVX2 kernels
            let mut pool = vec![AlignedHidden::ZERO; 64];
            for row in pool.iter_mut() {
                for v in row.0.iter_mut() {
                    *v = (rng.next_u64() & 0xFFFF) as i16;
                }
            }

            for iter in 0..64 {
                let mut u = AlignedHidden::ZERO;
                let mut t = AlignedHidden::ZERO;
                let mut wu = AlignedHidden::ZERO;
                let mut wt = AlignedHidden::ZERO;
                for h in 0..NNUE_HIDDEN_SIZE {
                    u.0[h] = if (h & 7) == 0 {
                        boundary_acts[(iter + h) % boundary_acts.len()]
                    } else {
                        ((rng.next_u64() % 600) as i32 - 150) as i16
                    };
                    t.0[h] = if (h & 7) == 1 {
                        boundary_acts[(iter + h + 3) % boundary_acts.len()]
                    } else {
                        ((rng.next_u64() % 600) as i32 - 150) as i16
                    };
                    wu.0[h] = ((rng.next_u64() % 256) as i32 - 128) as i16;
                    wt.0[h] = ((rng.next_u64() % 256) as i32 - 128) as i16;
                }

                // SCReLU forward
                assert_eq!(
                    unsafe { screlu_forward_avx2(&u, &t, &wu, &wt) },
                    screlu_forward_scalar(&u, &t, &wu, &wt),
                    "Random SCReLU mismatch at iter {}",
                    iter
                );

                let src = &pool[iter % 64];
                let s0 = &pool[(iter + 7) % 64];
                let s1 = &pool[(iter + 19) % 64];
                let a0 = &pool[(iter + 31) % 64];
                let a1 = &pool[(iter + 47) % 64];

                // sub1_add1
                let (mut d_sc, mut d_av) = (AlignedHidden::ZERO, AlignedHidden::ZERO);
                sub1_add1_scalar(&mut d_sc, src, s0, a0);
                unsafe { sub1_add1_avx2(&mut d_av, src, s0, a0) };
                assert_eq!(d_av, d_sc, "sub1_add1 mismatch at iter {}", iter);

                // sub2_add1
                sub2_add1_scalar(&mut d_sc, src, s0, s1, a0);
                unsafe { sub2_add1_avx2(&mut d_av, src, s0, s1, a0) };
                assert_eq!(d_av, d_sc, "sub2_add1 mismatch at iter {}", iter);

                // sub2_add2
                sub2_add2_scalar(&mut d_sc, src, s0, s1, a0, a1);
                unsafe { sub2_add2_avx2(&mut d_av, src, s0, s1, a0, a1) };
                assert_eq!(d_av, d_sc, "sub2_add2 mismatch at iter {}", iter);

                // batch_add_sub (Finny refresh kernel)
                let add_cnt = (rng.next_u64() % 17) as usize;
                let sub_cnt = (rng.next_u64() % 17) as usize;
                let adds: Vec<u16> = (0..add_cnt)
                    .map(|_| ((rng.next_u64() as usize) % pool.len()) as u16)
                    .collect();
                let subs: Vec<u16> = (0..sub_cnt)
                    .map(|_| ((rng.next_u64() as usize) % pool.len()) as u16)
                    .collect();
                let mut b_sc = *src;
                let mut b_av = *src;
                batch_add_sub_scalar(&mut b_sc, &pool, &adds, &subs);
                unsafe { batch_add_sub_avx2(&mut b_av, &pool, &adds, &subs) };
                assert_eq!(b_av, b_sc, "batch_add_sub mismatch at iter {}", iter);
            }
        }
    }

    #[test]
    fn test_alignment_material_sensitivity_and_color_symmetry() {
        assert_eq!(std::mem::align_of::<AlignedHidden>(), 64);
        assert_eq!(std::mem::align_of::<Accumulator>(), 64);
        assert_eq!(std::mem::size_of::<AlignedHidden>(), 1024);
        assert_eq!(std::mem::size_of::<Accumulator>(), 2048);
        assert!(std::mem::size_of::<SlotMeta>() <= 16);

        let net = NnueNet::embedded();

        // Material sensitivity: White up a full Queen must score > +600 cp
        let white_up_q =
            Board::from_fen("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
        let eval_wq = evaluate_static(&white_up_q, &net);
        assert!(
            eval_wq > 600,
            "Expected White up a queen > +600 cp, got {} cp",
            eval_wq
        );

        let black_down_q =
            Board::from_fen("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1").unwrap();
        let eval_bq = evaluate_static(&black_down_q, &net);
        assert!(
            eval_bq < -600,
            "Expected Black down a queen < -600 cp, got {} cp",
            eval_bq
        );

        // Color symmetry: vertically mirrored + color-flipped asymmetric position (with kings on
        // opposite flanks c1/g8 <-> c8/g1 to exercise mirrored and non-mirrored buckets together)
        let pos_w =
            Board::from_fen("r1bq1rk1/pp3ppp/2n1pn2/3p4/1bPP4/2N1PN2/PP2BPPP/2KR3R w - - 0 10")
                .unwrap();
        let pos_b =
            Board::from_fen("2kr3r/pp2bppp/2n1pn2/1Bpp4/3P4/2N1PN2/PP3PPP/R1BQ1RK1 b - - 0 10")
                .unwrap();
        assert_eq!(
            evaluate_static(&pos_w, &net),
            evaluate_static(&pos_b, &net),
            "Vertically mirrored & color-flipped position must yield identical side-to-move eval"
        );
    }

    #[test]
    fn external_size_limits() {
        let path = std::env::temp_dir().join(format!("rh-net-{}.tmp", std::process::id()));
        let file = File::create_new(&path).unwrap();
        for size in [TTNN_V2_FILE_SIZE - 1, TTNN_V2_FILE_SIZE + 1] {
            file.set_len(size as u64).unwrap();
            assert!(NnueNet::load_from_file(&path)
                .err()
                .unwrap()
                .contains("file size"));
        }
        drop(file);
        std::fs::remove_file(path).unwrap();
    }
}
