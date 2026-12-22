//! Move-ordering history tables (`threat`, `pawn`, `capture`, `continuation`) and
//! 6-table residual-gravity `CorrectionHistory`.

use crate::chess::bitboard::Move;

pub const MAX_HISTORY: i32 = 16_384;
pub const CONT_STRIDE: usize = 12 * 64; // 768 (piece12 * sq64)
pub const CONT_GRAVITY_DIV: i32 = 32_768;

pub const THREAT_HIST_LEN: usize = 2 * 64 * 64 * 4; // 32,768 i16 = 64 KiB
pub const PAWN_HIST_SIZE: usize = 512;
pub const PAWN_HIST_MASK: usize = PAWN_HIST_SIZE - 1;
pub const PAWN_HIST_LEN: usize = PAWN_HIST_SIZE * CONT_STRIDE; // 393,216 i16 = 768 KiB

// Fixed-point Correction History constants (128 stored units = 1 cp, ±128 cp per table).
pub const CORRHIST_SIZE: usize = 16_384;
pub const CORRHIST_MASK: usize = CORRHIST_SIZE - 1;
pub const CORRHIST_GRAIN: i32 = 128;
pub const CORRHIST_LIMIT: i32 = 16_384;
pub const MAX_CORR_BONUS: i32 = CORRHIST_LIMIT / 4; // 4,096 (±32 cp max step)
pub const MAX_TOTAL_CORRECTION: i32 = 250;

#[inline(always)]
pub fn threat_hist_index(
    side: usize,
    from: usize,
    to: usize,
    from_threat: bool,
    to_threat: bool,
) -> usize {
    ((((side * 64 + from) * 64 + to) * 2 + (from_threat as usize)) * 2) + (to_threat as usize)
}

#[inline(always)]
pub fn pawn_hist_index(pawn_hash: u64, piece12: usize, to: usize) -> usize {
    ((pawn_hash as usize) & PAWN_HIST_MASK) * CONT_STRIDE + piece12 * 64 + to
}

#[inline(always)]
pub fn update_history_entry(entry: &mut i16, bonus: i32) {
    let clamped = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
    let cur = *entry as i32;
    let delta = clamped - (cur * clamped.abs()) / MAX_HISTORY;
    *entry = (cur + delta).clamp(-MAX_HISTORY, MAX_HISTORY) as i16;
}

/// Gravity update scaled by the sum of active continuation-history entries (`1/2/4`-ply).
/// `|cont_total * clamped.abs()| <= 49_152 * 2_400 = 117.9M << i32::MAX`.
#[inline(always)]
pub fn update_cont_entry_with_base(entry: &mut i16, cont_total: i32, bonus: i32) {
    let clamped = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
    let cur = *entry as i32;
    let delta = clamped - (cont_total * clamped.abs()) / CONT_GRAVITY_DIV;
    *entry = (cur + delta).clamp(-MAX_HISTORY, MAX_HISTORY) as i16;
}

/// Signed-gravity update matching Stockfish's overflow-proof fixed-point formula.
/// `|cur * bonus| <= 16_384 * 4_096 = 67,108,864 << i32::MAX`.
#[inline(always)]
pub fn update_corr_entry(entry: &mut i16, bonus: i32) {
    let cur = *entry as i32;
    let delta = bonus - (cur * bonus.abs()) / CORRHIST_LIMIT;
    *entry = (cur + delta).clamp(-CORRHIST_LIMIT, CORRHIST_LIMIT) as i16;
}

/// 6-table residual-gravity correction history (heap-backed; never decayed between
/// moves, zeroed only on `ucinewgame`, `Clear Hash`, or `set_nnue_net`).
#[derive(Clone)]
pub struct CorrectionHistory {
    pub pawn: Vec<i16>,     // 2 * CORRHIST_SIZE: [stm][pawn_hash & mask]
    pub non_pawn: Vec<i16>, // 2 * 2 * CORRHIST_SIZE: [stm][color_idx][non_pawn_hash[color_idx] & mask]
    pub minor: Vec<i16>,    // 2 * CORRHIST_SIZE: [stm][minor_hash & mask]
    pub major: Vec<i16>,    // 2 * CORRHIST_SIZE: [stm][major_hash & mask]
    pub cont: Vec<i16>,     // CONT_STRIDE * CONT_STRIDE: [prev2_slot * CONT_STRIDE + prev1_slot]
}

impl CorrectionHistory {
    pub fn new() -> Self {
        Self {
            pawn: vec![0i16; 2 * CORRHIST_SIZE],
            non_pawn: vec![0i16; 2 * 2 * CORRHIST_SIZE],
            minor: vec![0i16; 2 * CORRHIST_SIZE],
            major: vec![0i16; 2 * CORRHIST_SIZE],
            cont: vec![0i16; CONT_STRIDE * CONT_STRIDE],
        }
    }

    pub fn empty() -> Self {
        Self {
            pawn: Vec::new(),
            non_pawn: Vec::new(),
            minor: Vec::new(),
            major: Vec::new(),
            cont: Vec::new(),
        }
    }

    pub fn ensure_allocated(&mut self) {
        if self.pawn.len() != 2 * CORRHIST_SIZE {
            self.pawn.resize(2 * CORRHIST_SIZE, 0);
        }
        if self.non_pawn.len() != 4 * CORRHIST_SIZE {
            self.non_pawn.resize(4 * CORRHIST_SIZE, 0);
        }
        if self.minor.len() != 2 * CORRHIST_SIZE {
            self.minor.resize(2 * CORRHIST_SIZE, 0);
        }
        if self.major.len() != 2 * CORRHIST_SIZE {
            self.major.resize(2 * CORRHIST_SIZE, 0);
        }
        if self.cont.len() != CONT_STRIDE * CONT_STRIDE {
            self.cont.resize(CONT_STRIDE * CONT_STRIDE, 0);
        }
    }

    pub fn clear(&mut self) {
        self.pawn.fill(0);
        self.non_pawn.fill(0);
        self.minor.fill(0);
        self.major.fill(0);
        self.cont.fill(0);
    }

    #[inline(always)]
    fn idx2(stm: usize, hash: u64) -> usize {
        stm * CORRHIST_SIZE + ((hash as usize) & CORRHIST_MASK)
    }

    #[inline(always)]
    fn idx_np(stm: usize, color_idx: usize, hash: u64) -> usize {
        (stm * 2 + color_idx) * CORRHIST_SIZE + ((hash as usize) & CORRHIST_MASK)
    }

    /// Returns the combined static-eval correction in centipawns (clamped to `±MAX_TOTAL_CORRECTION`).
    /// `|sum| <= 16_384 * 384 = 6,291,456 << i32::MAX`.
    #[inline(always)]
    pub fn correction_cp(
        &self,
        stm: usize,
        pawn_h: u64,
        np_h: [u64; 2],
        minor_h: u64,
        major_h: u64,
        cont_idx: Option<usize>,
    ) -> i32 {
        let pawn = self.pawn[Self::idx2(stm, pawn_h)] as i32;
        let np_w = self.non_pawn[Self::idx_np(stm, 0, np_h[0])] as i32;
        let np_b = self.non_pawn[Self::idx_np(stm, 1, np_h[1])] as i32;
        let minor = self.minor[Self::idx2(stm, minor_h)] as i32;
        let major = self.major[Self::idx2(stm, major_h)] as i32;
        let cont = match cont_idx {
            Some(idx) => self.cont[idx] as i32,
            None => 0,
        };
        let sum = pawn * 100 + np_w * 60 + np_b * 60 + minor * 56 + major * 44 + cont * 64;
        (sum / (CORRHIST_GRAIN * 256)).clamp(-MAX_TOTAL_CORRECTION, MAX_TOTAL_CORRECTION)
    }

    /// Updates all 6 tables on residual error `error_cp = best_score - corrected_eval`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        stm: usize,
        pawn_h: u64,
        np_h: [u64; 2],
        minor_h: u64,
        major_h: u64,
        cont_idx: Option<usize>,
        error_cp: i32,
        depth: i32,
    ) {
        let weight = (depth + 1).min(16);
        let bonus = (error_cp * weight * 8).clamp(-MAX_CORR_BONUS, MAX_CORR_BONUS);
        if bonus == 0 {
            return;
        }
        let p_idx = Self::idx2(stm, pawn_h);
        let nw_idx = Self::idx_np(stm, 0, np_h[0]);
        let nb_idx = Self::idx_np(stm, 1, np_h[1]);
        let mi_idx = Self::idx2(stm, minor_h);
        let ma_idx = Self::idx2(stm, major_h);
        update_corr_entry(&mut self.pawn[p_idx], bonus);
        update_corr_entry(&mut self.non_pawn[nw_idx], bonus);
        update_corr_entry(&mut self.non_pawn[nb_idx], bonus);
        update_corr_entry(&mut self.minor[mi_idx], bonus);
        update_corr_entry(&mut self.major[ma_idx], bonus);
        if let Some(idx) = cont_idx {
            update_corr_entry(&mut self.cont[idx], bonus);
        }
    }

    #[cfg(test)]
    pub fn any_nonzero(&self) -> bool {
        self.pawn.iter().any(|&v| v != 0)
            || self.non_pawn.iter().any(|&v| v != 0)
            || self.minor.iter().any(|&v| v != 0)
            || self.major.iter().any(|&v| v != 0)
            || self.cont.iter().any(|&v| v != 0)
    }
}

/// Persistent cross-move ordering histories plus correction history.
/// Ordering histories decay via `>>= 1` per move; `corr` persists until `clear()`.
#[derive(Clone)]
pub struct PersistentHeuristics {
    pub countermoves: [[Move; 64]; 12],
    pub threat_history: Vec<i16>, // THREAT_HIST_LEN (64 KiB)
    pub pawn_history: Vec<i16>,   // PAWN_HIST_LEN (768 KiB)
    pub capture_history: [[[i16; 6]; 64]; 12],
    pub cont_history: Vec<i16>,   // CONT_STRIDE * CONT_STRIDE (1.125 MiB)
    pub corr: CorrectionHistory,
}

impl PersistentHeuristics {
    pub fn new() -> Self {
        Self {
            countermoves: [[Move::NONE; 64]; 12],
            threat_history: vec![0i16; THREAT_HIST_LEN],
            pawn_history: vec![0i16; PAWN_HIST_LEN],
            capture_history: [[[0i16; 6]; 64]; 12],
            cont_history: vec![0i16; CONT_STRIDE * CONT_STRIDE],
            corr: CorrectionHistory::new(),
        }
    }

    pub fn empty_placeholder() -> Self {
        Self {
            countermoves: [[Move::NONE; 64]; 12],
            threat_history: Vec::new(),
            pawn_history: Vec::new(),
            capture_history: [[[0i16; 6]; 64]; 12],
            cont_history: Vec::new(),
            corr: CorrectionHistory::empty(),
        }
    }

    pub fn ensure_allocated(&mut self) {
        if self.threat_history.len() != THREAT_HIST_LEN {
            self.threat_history.resize(THREAT_HIST_LEN, 0);
        }
        if self.pawn_history.len() != PAWN_HIST_LEN {
            self.pawn_history.resize(PAWN_HIST_LEN, 0);
        }
        if self.cont_history.len() != CONT_STRIDE * CONT_STRIDE {
            self.cont_history.resize(CONT_STRIDE * CONT_STRIDE, 0);
        }
        self.corr.ensure_allocated();
    }

    /// Halves move-ordering histories between moves of the same game so ordering stays
    /// warm without saturating. Intentionally leaves `corr` untouched.
    pub fn decay_for_new_move(&mut self) {
        self.ensure_allocated();
        for v in &mut self.threat_history {
            *v >>= 1;
        }
        for v in &mut self.pawn_history {
            *v >>= 1;
        }
        for piece_row in &mut self.capture_history {
            for sq_row in piece_row {
                for v in sq_row {
                    *v >>= 1;
                }
            }
        }
        for v in &mut self.cont_history {
            *v >>= 1;
        }
    }

    /// Fully zeroes all ordering and correction history tables (`ucinewgame` / `Clear Hash`).
    pub fn clear(&mut self) {
        self.countermoves = [[Move::NONE; 64]; 12];
        self.threat_history.fill(0);
        self.pawn_history.fill(0);
        self.capture_history = [[[0i16; 6]; 64]; 12];
        self.cont_history.fill(0);
        self.corr.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_corrhist_residual_gravity_clamp_and_decay_isolation() {
        let mut h = PersistentHeuristics::new();
        let stm = 0usize;
        let pawn_h = 0x1234_5678u64;
        let np_h = [0x1111_2222u64, 0x3333_4444u64];
        let minor_h = 0x5555_6666u64;
        let major_h = 0x7777_8888u64;
        let cont_idx = Some(42usize);

        // Zero residual error -> zero change
        h.corr.update(stm, pawn_h, np_h, minor_h, major_h, cont_idx, 0, 10);
        assert_eq!(h.corr.correction_cp(stm, pawn_h, np_h, minor_h, major_h, cont_idx), 0);
        assert!(!h.corr.any_nonzero());

        // Extreme positive residual errors saturate smoothly at +CORRHIST_LIMIT without overflow
        for _ in 0..200 {
            h.corr.update(stm, pawn_h, np_h, minor_h, major_h, cont_idx, 5_000, 30);
        }
        assert_eq!(h.corr.pawn[CorrectionHistory::idx2(stm, pawn_h)], CORRHIST_LIMIT as i16);
        assert_eq!(h.corr.non_pawn[CorrectionHistory::idx_np(stm, 0, np_h[0])], CORRHIST_LIMIT as i16);
        assert_eq!(h.corr.non_pawn[CorrectionHistory::idx_np(stm, 1, np_h[1])], CORRHIST_LIMIT as i16);
        assert_eq!(h.corr.minor[CorrectionHistory::idx2(stm, minor_h)], CORRHIST_LIMIT as i16);
        assert_eq!(h.corr.major[CorrectionHistory::idx2(stm, major_h)], CORRHIST_LIMIT as i16);
        assert_eq!(h.corr.cont[42], CORRHIST_LIMIT as i16);
        let pos_cp = h.corr.correction_cp(stm, pawn_h, np_h, minor_h, major_h, cont_idx);
        assert_eq!(pos_cp, 192); // (16384 * 384) / 32768 = 192 cp <= MAX_TOTAL_CORRECTION
        assert!(pos_cp <= MAX_TOTAL_CORRECTION);

        // decay_for_new_move halves ordering histories while leaving ALL 6 corr tables bit-exact
        let th_i = threat_hist_index(0, 1, 2, false, true);
        let ph_i = pawn_hist_index(pawn_h, 1, 2);
        h.threat_history[th_i] = 1000;
        h.pawn_history[ph_i] = 900;
        h.capture_history[0][1][2] = -800;
        h.cont_history[17] = 600;
        let snap_corr = h.corr.clone();
        h.decay_for_new_move();
        assert_eq!(h.threat_history[th_i], 500);
        assert_eq!(h.pawn_history[ph_i], 450);
        assert_eq!(h.capture_history[0][1][2], -400);
        assert_eq!(h.cont_history[17], 300);
        assert_eq!(h.corr.pawn, snap_corr.pawn);
        assert_eq!(h.corr.non_pawn, snap_corr.non_pawn);
        assert_eq!(h.corr.minor, snap_corr.minor);
        assert_eq!(h.corr.major, snap_corr.major);
        assert_eq!(h.corr.cont, snap_corr.cont);

        // Extreme negative residual errors saturate symmetrically at -CORRHIST_LIMIT
        for _ in 0..400 {
            h.corr.update(stm, pawn_h, np_h, minor_h, major_h, cont_idx, -5_000, 30);
        }
        assert_eq!(h.corr.pawn[CorrectionHistory::idx2(stm, pawn_h)], -(CORRHIST_LIMIT as i16));
        assert_eq!(h.corr.correction_cp(stm, pawn_h, np_h, minor_h, major_h, cont_idx), -192);

        // clear() zeroes all 6 tables
        h.clear();
        assert!(!h.corr.any_nonzero());
    }

    #[test]
    fn test_threat_and_pawn_history_indexing_decay_and_clear() {
        let mut h = PersistentHeuristics::new();
        let i00 = threat_hist_index(0, 12, 28, false, false);
        let i01 = threat_hist_index(0, 12, 28, false, true);
        let i10 = threat_hist_index(0, 12, 28, true, false);
        let i11 = threat_hist_index(0, 12, 28, true, true);
        let indices = [i00, i01, i10, i11];
        for a in 0..4 {
            assert!(indices[a] < THREAT_HIST_LEN);
            for b in (a + 1)..4 {
                assert_ne!(indices[a], indices[b], "threat index collision");
            }
        }
        let p1 = pawn_hist_index(0x001, 1, 20);
        let p2 = pawn_hist_index(0x002, 1, 20);
        let p_wrap = pawn_hist_index(0x001 + PAWN_HIST_SIZE as u64, 1, 20);
        assert_ne!(p1, p2);
        assert_eq!(p1, p_wrap);

        h.threat_history[i01] = 1200;
        h.pawn_history[p1] = -700;
        h.corr.pawn[0] = 555;
        h.decay_for_new_move();
        assert_eq!(h.threat_history[i01], 600);
        assert_eq!(h.pawn_history[p1], -350);
        assert_eq!(h.corr.pawn[0], 555);
        h.clear();
        assert_eq!(h.threat_history[i01], 0);
        assert_eq!(h.pawn_history[p1], 0);
        assert_eq!(h.corr.pawn[0], 0);
    }

    #[test]
    fn test_sum_of_conthist_gravity_equilibrium_and_no_overflow() {
        let mut c1: i16 = 0;
        let mut c2: i16 = 0;
        let mut c4: i16 = 0;
        for _ in 0..200 {
            let total = c1 as i32 + c2 as i32 + c4 as i32;
            update_cont_entry_with_base(&mut c1, total, 2_400);
            update_cont_entry_with_base(&mut c2, total, 2_400);
            update_cont_entry_with_base(&mut c4, total, 1_200);
            assert!(c1.abs() as i32 <= MAX_HISTORY);
            assert!(c2.abs() as i32 <= MAX_HISTORY);
            assert!(c4.abs() as i32 <= MAX_HISTORY);
        }
        let sum = c1 as i32 + c2 as i32 + c4 as i32;
        assert!(
            (sum - CONT_GRAVITY_DIV).abs() <= 50,
            "expected equilibrium near {}, got {}",
            CONT_GRAVITY_DIV,
            sum
        );

        // Over-saturated extreme positive sum pulls smoothly back down without overflow
        c1 = MAX_HISTORY as i16;
        c2 = MAX_HISTORY as i16;
        c4 = MAX_HISTORY as i16;
        let over = c1 as i32 + c2 as i32 + c4 as i32;
        update_cont_entry_with_base(&mut c1, over, 2_400);
        assert!(c1 < MAX_HISTORY as i16);
    }
}
