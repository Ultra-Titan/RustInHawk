//! Scalar and AVX2 row updates and integer inference for TTNN v3.
//! Pair the clipped halves of each perspective, then run one material head.
//! Sparse L2 skips zero input blocks. AVX-VNNI requires an explicit build target.
//! Apply the engine's 65% calibration only after clamping the raw score.
use super::*;

#[derive(Clone, Copy, Default)]
pub(super) struct Rows<'a> {
    pub psq: &'a [u32],
    pub pp: &'a [u32],
    pub threats: &'a [u32],
}

#[cfg(target_arch = "x86_64")]
impl Rows<'_> {
    #[inline(always)]
    fn validate(self, n: &NnueNet) {
        for &i in self.psq {
            assert!((i as usize) < n.psq.len());
        }
        for &i in self.pp {
            assert!((i as usize) < n.pp.len());
        }
        for &i in self.threats {
            assert!((i as usize) < n.threats.len());
        }
    }
}

/// A separate source allows a direct parent -> child update. None means
/// the destination is a persistent cache entry, updated in place.
#[inline(always)]
pub(super) fn batch_update_i16<const SIMD: bool>(
    dst: &mut AlignedHidden,
    src: Option<&AlignedHidden>,
    net: &NnueNet,
    subs: Rows,
    adds: Rows,
) {
    #[cfg(target_arch = "x86_64")]
    if SIMD {
        // SAFETY: CPU checked, typed aligned rows and fixed-size accumulators.
        return unsafe { x86::batch_update_i16(dst, src, net, subs, adds) };
    }
    if let Some(h) = src {
        *dst = *h;
    }
    scalar_update(&mut dst.0, net, subs, adds);
}

#[inline(always)]
pub(super) fn batch_update_wide<const SIMD: bool>(
    dst: &mut [i32; H],
    src: Option<&[i32; H]>,
    net: &NnueNet,
    subs: Rows,
    adds: Rows,
) {
    #[cfg(target_arch = "x86_64")]
    if SIMD {
        // SAFETY: CPU checked. Wide buffers use unaligned loads and stores.
        return unsafe { x86::batch_update_wide(dst, src, net, subs, adds) };
    }
    if let Some(h) = src {
        *dst = *h;
    }
    scalar_update(dst, net, subs, adds);
}

trait Lane: Copy + From<i16> {
    fn apply(self, x: Self, add: bool) -> Self;
}
impl Lane for i16 {
    #[inline(always)]
    fn apply(self, x: Self, add: bool) -> Self {
        if add {
            self.wrapping_add(x)
        } else {
            self.wrapping_sub(x)
        }
    }
}
impl Lane for i32 {
    #[inline(always)]
    fn apply(self, x: Self, add: bool) -> Self {
        if add {
            self + x
        } else {
            self - x
        }
    }
}
fn scalar_update<T: Lane>(dst: &mut [T; H], net: &NnueNet, subs: Rows, adds: Rows) {
    for (rows, add) in [(subs, false), (adds, true)] {
        for (weights, ids) in [(&net.psq, rows.psq), (&net.pp, rows.pp)] {
            for &i in ids {
                for (x, &v) in dst.iter_mut().zip(&weights[i as usize].0) {
                    *x = x.apply(T::from(v), add);
                }
            }
        }
        for &i in rows.threats {
            for (x, &v) in dst.iter_mut().zip(&net.threats[i as usize].0) {
                *x = x.apply(T::from(v as i16), add);
            }
        }
    }
}

#[inline(always)]
pub(super) fn merge<const SIMD: bool>(
    dst: &mut AlignedHidden,
    a: &AlignedHidden,
    b: &AlignedHidden,
) {
    #[cfg(target_arch = "x86_64")]
    if SIMD {
        // SAFETY: selected at the CPU boundary, all arrays have H aligned lanes.
        unsafe {
            use std::arch::x86_64::*;
            for i in (0..H).step_by(16) {
                let x = _mm256_load_si256(a.0.as_ptr().add(i).cast());
                let y = _mm256_load_si256(b.0.as_ptr().add(i).cast());
                _mm256_store_si256(dst.0.as_mut_ptr().add(i).cast(), _mm256_add_epi16(x, y));
            }
        }
        return;
    }
    for j in 0..H {
        dst.0[j] = a.0[j].wrapping_add(b.0[j]);
    }
}
#[inline(always)]
pub(super) fn forward<const SIMD: bool>(us: &AlignedHidden, them: &AlignedHidden, h: &Head) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if SIMD {
        // The inline sparse AVX2 head won on portable builds. Native builds
        // targeting AVX-VNNI can inline its dot product without a trampoline.
        return unsafe { x86::forward::<{ cfg!(target_feature = "avxvnni") }>(us, them, h) };
    }
    scalar(us, them, h)
}
fn pair(us: &AlignedHidden, them: &AlignedHidden) -> [u8; H] {
    std::array::from_fn(|i| {
        let x = if i < H / 2 { us } else { them };
        let j = i % (H / 2);
        let v = |k: usize| i32::from(x.0[k]).clamp(0, NNUE_QA);
        ((v(j) * v(j + H / 2) + 256) >> PAIR_SHIFT) as u8
    })
}

#[inline]
fn activate(sum: i32, bias: i32, shift: u32) -> u8 {
    // Untrusted biases span all of i32. Clip only after adding in i64.
    (((sum as i64 + bias as i64) >> shift).clamp(0, ACTIVATION_MAX as i64)) as u8
}
fn dense<const I: usize, const O: usize>(x: &[u8; I], d: &Dense<I, O>, shift: u32) -> [u8; O] {
    std::array::from_fn(|j| {
        let mut sum = 0;
        for i in 0..I {
            sum += i32::from(x[i]) * i32::from(d.weights[i / 4].0[j][i % 4]);
        }
        activate(sum, d.bias[j], shift)
    })
}
// |dot| <= 32 * 127 * 32768. Add arbitrary i32 bias and scale in i64.
fn scale(dot: i32, bias: i32) -> i32 {
    let cp = (dot as i64 + bias as i64) * NNUE_SCALE as i64 / OUT_SCALE;
    // Preserve the raw integer conversion and clamp before calibrating.
    // Both divisions truncate toward zero, including for negative scores.
    let raw = cp.clamp(-i64::from(EVAL_CLAMP), i64::from(EVAL_CLAMP)) as i32;
    raw * CALIBRATION_PERCENT / 100
}
fn scalar(us: &AlignedHidden, them: &AlignedHidden, h: &Head) -> i32 {
    let y = dense(&pair(us, them), &h.l2, L2_SHIFT);
    let z = dense(&y, &h.l3, L3_SHIFT);
    let dot = z
        .iter()
        .zip(h.out)
        .map(|(&a, b)| i32::from(a) * i32::from(b))
        .sum();
    scale(dot, h.bias)
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    // H is divisible by 128. Each 64-byte aligned weight row contains H
    // elements. The 32-byte reads below stay inside that row for every tile.
    #[inline(always)]
    pub(super) unsafe fn batch_update_i16(
        dst: &mut AlignedHidden,
        src: Option<&AlignedHidden>,
        net: &NnueNet,
        subs: Rows,
        adds: Rows,
    ) {
        // Resolve rows with checked indexing inside the tiled loop. This
        // keeps row validation on the load path without a separate scan.
        let out = dst.0.as_mut_ptr();
        let base = src.map_or(out.cast_const(), |h| h.0.as_ptr());
        for start in (0..H).step_by(128) {
            let mut acc = [_mm256_setzero_si256(); 8];
            for j in 0..8 {
                acc[j] = _mm256_load_si256(base.add(start + 16 * j).cast());
            }
            macro_rules! apply {
                ($rows:ident,$op:ident) => {
                    for (tensor, ids) in [(&net.psq, $rows.psq), (&net.pp, $rows.pp)] {
                        for &idx in ids {
                            let w = tensor[idx as usize].0.as_ptr().add(start);
                            for j in 0..8 {
                                acc[j] = $op(acc[j], _mm256_load_si256(w.add(16 * j).cast()));
                            }
                        }
                    }
                    for &idx in $rows.threats {
                        let w = net.threats[idx as usize].0.as_ptr().add(start);
                        for j in 0..8 {
                            let bytes = _mm_load_si128(w.add(16 * j).cast());
                            acc[j] = $op(acc[j], _mm256_cvtepi8_epi16(bytes));
                        }
                    }
                };
            }
            apply!(subs, _mm256_sub_epi16);
            apply!(adds, _mm256_add_epi16);
            for j in 0..8 {
                _mm256_store_si256(out.add(start + 16 * j).cast(), acc[j]);
            }
        }
    }

    #[inline(always)]
    pub(super) unsafe fn batch_update_wide(
        dst: &mut [i32; H],
        src: Option<&[i32; H]>,
        net: &NnueNet,
        subs: Rows,
        adds: Rows,
    ) {
        // Check every slice once. All subsequent tile offsets stay in the
        // corresponding validated row for both add and subtract passes.
        subs.validate(net);
        adds.validate(net);
        let out = dst.as_mut_ptr();
        let base = src.map_or(out.cast_const(), |h| h.as_ptr());
        // Eight i32 vectors cover 64 lanes. Weight reads span 8 i16 or 8 i8.
        for start in (0..H).step_by(64) {
            let mut acc = [_mm256_setzero_si256(); 8];
            for j in 0..8 {
                acc[j] = _mm256_loadu_si256(base.add(start + 8 * j).cast());
            }
            macro_rules! apply {
                ($rows:ident,$op:ident) => {
                    for (tensor, ids) in [(&net.psq, $rows.psq), (&net.pp, $rows.pp)] {
                        for &idx in ids {
                            let w = tensor.get_unchecked(idx as usize).0.as_ptr().add(start);
                            for j in 0..8 {
                                let lanes = _mm_load_si128(w.add(8 * j).cast());
                                acc[j] = $op(acc[j], _mm256_cvtepi16_epi32(lanes));
                            }
                        }
                    }
                    for &idx in $rows.threats {
                        let w = net
                            .threats
                            .get_unchecked(idx as usize)
                            .0
                            .as_ptr()
                            .add(start);
                        for j in 0..8 {
                            let bytes = _mm_loadl_epi64(w.add(8 * j).cast());
                            acc[j] = $op(acc[j], _mm256_cvtepi8_epi32(bytes));
                        }
                    }
                };
            }
            apply!(subs, _mm256_sub_epi32);
            apply!(adds, _mm256_add_epi32);
            for j in 0..8 {
                _mm256_storeu_si256(out.add(start + 8 * j).cast(), acc[j]);
            }
        }
    }

    const LUT: [[u16; 8]; 256] = {
        let mut table = [[0; 8]; 256];
        let mut m = 0;
        while m < 256 {
            let (mut i, mut n) = (0, 0);
            while i < 8 {
                if m & (1 << i) != 0 {
                    table[m][n] = i as u16;
                    n += 1;
                }
                i += 1;
            }
            m += 1;
        }
        table
    };
    pub(super) struct Nnz {
        indices: [u16; H / 4],
        len: usize,
        high: bool,
    }
    impl Nnz {
        const EMPTY: Self = Self {
            indices: [0; H / 4],
            len: 0,
            high: false,
        };
        #[inline(always)]
        unsafe fn append(&mut self, packed: __m256i, offset: usize) {
            let zero = _mm256_cmpeq_epi32(packed, _mm256_setzero_si256());
            let mask = (!_mm256_movemask_ps(_mm256_castsi256_ps(zero))) as usize & 255;
            let offsets = _mm_loadu_si128(LUT[mask].as_ptr().cast());
            let indices = _mm_add_epi16(offsets, _mm_set1_epi16((offset / 4) as i16));
            // Each previous block contributed at most 8 entries.
            debug_assert!(self.len <= offset / 4 && offset + 32 <= H);
            _mm_storeu_si128(self.indices.as_mut_ptr().add(self.len).cast(), indices);
            self.len += mask.count_ones() as usize;
        }
    }
    #[inline(always)]
    pub(super) unsafe fn pair(us: &AlignedHidden, them: &AlignedHidden, x: &mut [u8; H]) -> Nnz {
        let mut nnz = Nnz::EMPTY;
        for (p, h) in [us, them].into_iter().enumerate() {
            for j in (0..H / 2).step_by(32) {
                let load = |i: usize| {
                    _mm256_min_epi16(
                        _mm256_set1_epi16(NNUE_QA as i16),
                        _mm256_max_epi16(
                            _mm256_setzero_si256(),
                            _mm256_load_si256(h.0.as_ptr().add(i).cast()),
                        ),
                    )
                };
                // (64*a*b + 16384) >> 15 = (a*b + 256) >> 9.
                let product =
                    |i| _mm256_mulhrs_epi16(_mm256_slli_epi16::<6>(load(i)), load(i + H / 2));
                let packed = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(
                    product(j),
                    product(j + 16),
                ));
                let offset = p * (H / 2) + j;
                _mm256_storeu_si256(x.as_mut_ptr().add(offset).cast(), packed);
                nnz.append(packed, offset);
            }
        }
        nnz
    }
    #[cfg(test)]
    #[inline(always)]
    pub(super) unsafe fn index(x: &[u8; H]) -> Nnz {
        let mut nnz = Nnz::EMPTY;
        for i in (0..H).step_by(32) {
            let v = _mm256_loadu_si256(x.as_ptr().add(i).cast());
            nnz.append(v, i);
            nnz.high |= _mm256_movemask_epi8(v) != 0;
        }
        nnz
    }
    #[inline(always)]
    pub(super) unsafe fn dense<const VNNI: bool, const I: usize, const O: usize>(
        x: &[u8; I],
        d: &Dense<I, O>,
        shift: u32,
        nnz: Option<&Nnz>,
    ) -> [u8; O] {
        assert!(I % 4 == 0 && O % 8 == 0 && O <= 32);
        let mut sums = [_mm256_setzero_si256(); 4];
        let words = x.as_chunks::<4>().0;
        // Expand in the feature-enabled caller, including on baseline builds.
        macro_rules! update {
            ($idx:expr,$high:expr) => {{
                let i = $idx;
                let a = _mm256_set1_epi32(i32::from_le_bytes(words[i]));
                let block = &d.weights[i];
                for g in 0..O / 8 {
                    let w = _mm256_load_si256(block.0.as_ptr().add(g * 8).cast());
                    if VNNI {
                        sums[g] = _mm256_dpbusd_avx_epi32(sums[g], a, w);
                    } else {
                        let ones = _mm256_set1_epi16(1);
                        let dot = |a| _mm256_madd_epi16(_mm256_maddubs_epi16(a, w), ones);
                        // Inference has 7-bit inputs. For full-byte inputs split
                        // bit 7 so neither maddubs partial sum can saturate.
                        let value = if $high {
                            let hi = _mm256_and_si256(a, _mm256_set1_epi8(-128));
                            _mm256_add_epi32(dot(hi), dot(_mm256_xor_si256(a, hi)))
                        } else {
                            dot(a)
                        };
                        sums[g] = _mm256_add_epi32(sums[g], value);
                    }
                }
            }};
        }
        if I == H {
            let nnz = nnz.unwrap();
            for &idx in &nnz.indices[..nnz.len] {
                update!(idx as usize, nnz.high);
            }
        } else {
            for i in 0..I / 4 {
                update!(i, false);
            }
        }
        let mut tmp = [0i32; O];
        for g in 0..O / 8 {
            _mm256_storeu_si256(tmp.as_mut_ptr().add(g * 8).cast(), sums[g]);
        }
        std::array::from_fn(|i| activate(tmp[i], d.bias[i], shift))
    }
    #[cfg(test)]
    #[target_feature(enable = "avx2,avxvnni")]
    pub(super) unsafe fn forward_vnni(us: &AlignedHidden, them: &AlignedHidden, h: &Head) -> i32 {
        forward::<true>(us, them, h)
    }

    // VNNI requires a matching compile target or a runtime-checked test call.
    #[inline(always)]
    pub(super) unsafe fn forward<const VNNI: bool>(us: &AlignedHidden, them: &AlignedHidden, h: &Head) -> i32 {
        let mut x = [0; H];
        let idx = pair(us, them, &mut x);
        let y = dense::<VNNI, _, _>(&x, &h.l2, L2_SHIFT, Some(&idx));
        let z = dense::<VNNI, _, _>(&y, &h.l3, L3_SHIFT, None);
        let half = |offset: usize| {
            let lanes = _mm_loadu_si128(z.as_ptr().add(offset).cast());
            let weights = _mm256_loadu_si256(h.out.as_ptr().add(offset).cast());
            _mm256_madd_epi16(_mm256_cvtepu8_epi16(lanes), weights)
        };
        let v = _mm256_add_epi32(half(0), half(16));
        let mut tmp = [0i32; 8];
        _mm256_storeu_si256(tmp.as_mut_ptr().cast(), v);
        scale(tmp.into_iter().sum(), h.bias)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn saturation_and_signed_rounding() {
        assert_eq!(activate(512 * 127 * 127, i32::MAX, 6), 127);
        assert_eq!(activate(512 * 127 * (-128), i32::MIN, 6), 0);
        assert_eq!(scale(-1, 0), 0);
        assert_eq!(scale(0, i32::MIN), -16250);
        assert_eq!(scale(0, i32::MAX), 16250);
        let x = AlignedHidden([255; H]);
        assert_eq!(pair(&x, &x), [127; H]);
        let tie = AlignedHidden([16; H]);
        assert_eq!(pair(&tie, &tie), [1; H]);
        assert_eq!(scale(-41, 0), 0);
        for sign in [-1, 1] {
            assert_eq!(scale(sign * 16256, 0), sign * 260);
            assert_eq!(scale(sign * 80, 0), 0);
            assert_eq!(scale(sign * 82, 0), sign);
        }
        assert_eq!(scale(40, 0), 0);
        for sign in [-1, 1] {
            assert_eq!(
                scale(sign * 32 * 127 * 32768, sign * i32::MAX),
                sign * 16250
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn scalar_avx2_random_and_extreme() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = SplitMix64::new(0x33445566);
        for case in 0..256 {
            let mut lane = || match case {
                0..=3 => i16::MAX,
                4 => i16::MIN,
                5 => 255,
                6 => 254,
                _ => rng.next_u64() as i16,
            };
            let a = AlignedHidden(std::array::from_fn(|_| lane()));
            let b = AlignedHidden(std::array::from_fn(|_| lane()));
            let mut h = Head::new();
            let mut weight = || match case {
                0 | 2 => 127,
                1 | 3 => -128,
                _ => rng.next_u64() as i8,
            };
            for v in
                h.l2.weights
                    .iter_mut()
                    .flat_map(|b| b.0.iter_mut().flatten())
                    .chain(
                        h.l3.weights
                            .iter_mut()
                            .flat_map(|b| b.0.iter_mut().flatten()),
                    )
            {
                *v = weight();
            }
            for v in &mut h.out {
                *v = match case {
                    0 | 2 => i16::MAX,
                    1 | 3 => i16::MIN,
                    _ => rng.next_u64() as i16,
                };
            }
            assert_eq!(h.l2.weights.as_ptr() as usize % 64, 0);
            assert_eq!(h.l3.weights.as_ptr() as usize % 64, 0);
            let mut bias = || match case {
                0 | 1 => 0,
                2 => i32::MAX,
                3 => i32::MIN,
                _ => rng.next_u64() as i16 as i32,
            };
            h.l2.bias = std::array::from_fn(|_| bias());
            h.l3.bias = std::array::from_fn(|_| bias());
            h.bias = bias();
            // SAFETY: AVX2 checked above and all arrays have their specified widths.
            unsafe {
                let x = pair(&a, &b);
                let mut packed = [0; H];
                let idx = x86::pair(&a, &b, &mut packed);
                assert_eq!(x, packed);
                let y = dense(&x, &h.l2, L2_SHIFT);
                assert_eq!(y, x86::dense::<false, _, _>(&x, &h.l2, L2_SHIFT, Some(&idx)));
                assert_eq!(
                    dense(&y, &h.l3, L3_SHIFT),
                    x86::dense::<false, _, _>(&y, &h.l3, L3_SHIFT, None)
                );
                let expected = scalar(&a, &b, &h);
                assert_eq!(expected, x86::forward::<false>(&a, &b, &h));
                if is_x86_feature_detected!("avxvnni") {
                    assert_eq!(expected, x86::forward_vnni(&a, &b, &h));
                }

                let sparse = std::array::from_fn(|i| if i / 4 % 5 == 0 { 127 } else { 0 });
                assert_eq!(
                    dense(&sparse, &h.l2, L2_SHIFT),
                    x86::dense::<false, _, _>(&sparse, &h.l2, L2_SHIFT, Some(&x86::index(&sparse)))
                );
            }
        }
        let mut net = NnueNet::default_calibrated();
        for row in net.psq[..4].iter_mut().chain(&mut net.pp[..4]) {
            for lane in &mut row.0 {
                *lane = rng.next_u64() as i16;
            }
        }
        for row in &mut net.threats[..4] {
            for lane in &mut row.0 {
                *lane = rng.next_u64() as i8;
            }
        }
        let sub = Rows {
            psq: &[0, 3],
            pp: &[2],
            threats: &[3, 0, 2],
        };
        let add = Rows {
            psq: &[1],
            pp: &[0, 1],
            threats: &[1],
        };
        let base = AlignedHidden([i16::MAX; H]);
        let w = base.0.map(i32::from);
        let (mut narrow, mut wide) = (base, w);
        scalar_update(&mut narrow.0, &net, sub, add);
        scalar_update(&mut wide, &net, sub, add);
        let mut got = AlignedHidden::ZERO;
        let mut got_w = [0; H];
        // SAFETY: AVX2 checked above, fixed-size destination and typed weight rows.
        unsafe {
            x86::batch_update_i16(&mut got, Some(&base), &net, sub, add);
            x86::batch_update_wide(&mut got_w, Some(&w), &net, sub, add);
            assert_eq!(got, narrow);
            assert_eq!(got_w, wide);
            x86::batch_update_i16(&mut got, None, &net, add, sub);
            x86::batch_update_wide(&mut got_w, None, &net, add, sub);
        }
        assert_eq!(got, base);
        assert_eq!(got_w, w);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn exhaustive_rounding_and_sparse_dense() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        // SAFETY: AVX2 checked above, all buffers have their fixed widths.
        unsafe {
            for a in 0..=255 {
                let mut h = AlignedHidden([a; H]);
                for i in 0..256 {
                    h.0[i + 256] = i as i16;
                }
                let mut x = [0; H];
                x86::pair(&h, &h, &mut x);
                assert_eq!(x, pair(&h, &h));
            }
            let mut d = Dense::<H, L2>::new();
            let mut rng = SplitMix64::new(2626);
            for pct in [0, 10, 20, 50, 100] {
                for round in 0..16 {
                    for i in 0..H {
                        for j in 0..L2 {
                            *d.weight(i, j) = rng.next_u64() as i8;
                        }
                    }
                    let mut x = [0; H];
                    for i in 0..(pct * H / 400) {
                        let j = (i * 71 + round) % 128;
                        x[4 * j..4 * j + 4].copy_from_slice(if round % 2 == 0 {
                            &[0, 1, 127, 255]
                        } else {
                            &[255, 255, 255, 255]
                        });
                    }
                    let idx = x86::index(&x);
                    assert_eq!(
                        dense(&x, &d, L2_SHIFT),
                        x86::dense::<false, _, _>(&x, &d, L2_SHIFT, Some(&idx))
                    );
                }
            }
        }
    }
}
