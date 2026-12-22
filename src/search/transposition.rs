//! Lockless 4-way bucketed atomic transposition table with XOR-verified keys.
//! Supports read-only probing, generation aging, `hashfull`, and bucket prefetching.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use crate::chess::bitboard::Move;
use crate::search::MATE_THRESHOLD;

pub const EVAL_NONE: i32 = i16::MIN as i32;

pub const TT_FLAG_NONE: u8 = 0;
pub const TT_FLAG_EXACT: u8 = 1;
pub const TT_FLAG_LOWER: u8 = 2;
pub const TT_FLAG_UPPER: u8 = 3;

const TT_BUCKET_SIZE: usize = 4;

// Entry layout inside packed `u64`: Move (16b), Score (16b), StaticEval (16b),
// Depth (8b), Bound Flag (2b), tt_pv (1b), Generation (5b).

struct AtomicTtEntry {
    key_xor_data: AtomicU64,
    data: AtomicU64,
}

#[repr(align(64))]
struct TtBucket {
    slots: [AtomicTtEntry; TT_BUCKET_SIZE],
}

pub struct TranspositionTable {
    buckets: Vec<TtBucket>,
    mask: usize,
    generation: AtomicU8,
}

#[derive(Copy, Clone, Debug)]
pub struct TtHit {
    pub mv: Move,
    pub score: i32,
    pub static_eval: i32,
    pub depth: i32,
    pub flag: u8,
    pub tt_pv: bool,
}

#[inline(always)]
fn score_to_tt(score: i32, ply: i32) -> i32 {
    if score >= MATE_THRESHOLD {
        score + ply
    } else if score <= -MATE_THRESHOLD {
        score - ply
    } else {
        score
    }
}

#[inline(always)]
fn score_from_tt(score: i32, ply: i32) -> i32 {
    if score >= MATE_THRESHOLD {
        score - ply
    } else if score <= -MATE_THRESHOLD {
        score + ply
    } else {
        score
    }
}

// Mitigate rule-50 contamination starting at 89, including the ply before 90.
// Earlier searches can still reach the draw boundary. Repetition keys stay clock-free.
#[inline(always)]
pub(super) fn score_eligible(halfmove_clock: u16) -> bool {
    halfmove_clock < 89
}

impl TranspositionTable {
    pub fn new_mb(mb: usize) -> Self {
        let bytes = mb.max(1).saturating_mul(1024 * 1024);
        let bucket_size = std::mem::size_of::<TtBucket>();
        let mut cap = (bytes / bucket_size).max(256);
        if !cap.is_power_of_two() {
            cap = cap.next_power_of_two() >> 1;
        }
        cap = cap.max(256);

        Self::with_buckets(cap)
    }

    // Keep a valid single bucket during replacement, releasing the old allocation first.
    pub(super) fn placeholder() -> Self {
        Self::with_buckets(1)
    }

    fn with_buckets(cap: usize) -> Self {
        let mut buckets = Vec::with_capacity(cap);
        for _ in 0..cap {
            buckets.push(TtBucket {
                slots: [
                    AtomicTtEntry {
                        key_xor_data: AtomicU64::new(0),
                        data: AtomicU64::new(0),
                    },
                    AtomicTtEntry {
                        key_xor_data: AtomicU64::new(0),
                        data: AtomicU64::new(0),
                    },
                    AtomicTtEntry {
                        key_xor_data: AtomicU64::new(0),
                        data: AtomicU64::new(0),
                    },
                    AtomicTtEntry {
                        key_xor_data: AtomicU64::new(0),
                        data: AtomicU64::new(0),
                    },
                ],
            });
        }
        Self {
            buckets,
            mask: cap - 1,
            generation: AtomicU8::new(0),
        }
    }

    pub fn clear(&self) {
        for b in &self.buckets {
            for s in &b.slots {
                s.key_xor_data.store(0, Ordering::Relaxed);
                s.data.store(0, Ordering::Relaxed);
            }
        }
        self.generation.store(0, Ordering::Relaxed);
    }

    /// Advances the 5-bit modulo-32 generation counter once per root search.
    /// Every stored entry carries a non-zero 2-bit bound flag (`1..=3`), so `gen == 0`
    /// never collides with an empty `data == 0` slot.
    pub fn next_generation(&self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
    }

    #[inline(always)]
    fn pack(
        mv: Move,
        score: i32,
        static_eval: i32,
        depth: i32,
        flag: u8,
        tt_pv: bool,
        gen: u8,
    ) -> u64 {
        let m = mv.0 as u64;
        let s = (score.clamp(-32_000, 32_000) as i16 as u16) as u64;
        let ev = if static_eval == EVAL_NONE {
            (i16::MIN as u16) as u64
        } else {
            (static_eval.clamp(-30_000, 30_000) as i16 as u16) as u64
        };
        let d = (depth.clamp(0, 255) as u8) as u64;
        let f = (flag & 0x3) as u64;
        let pv = if tt_pv { 1u64 } else { 0u64 };
        let g = (gen & 0x1F) as u64;
        m | (s << 16) | (ev << 32) | (d << 48) | (f << 56) | (pv << 58) | (g << 59)
    }

    #[inline(always)]
    fn unpack(data: u64) -> (Move, i32, i32, i32, u8, bool, u8) {
        let mv = Move((data & 0xFFFF) as u16);
        let score = (((data >> 16) & 0xFFFF) as u16 as i16) as i32;
        let ev_raw = ((data >> 32) & 0xFFFF) as u16 as i16;
        let static_eval = if ev_raw == i16::MIN {
            EVAL_NONE
        } else {
            ev_raw as i32
        };
        let depth = ((data >> 48) & 0xFF) as i32;
        let flag = ((data >> 56) & 0x3) as u8;
        let tt_pv = ((data >> 58) & 0x1) != 0;
        let gen = ((data >> 59) & 0x1F) as u8;
        (mv, score, static_eval, depth, flag, tt_pv, gen)
    }

    /// Samples up to the first 1,000 TT slots matching the current generation
    /// and returns occupancy in per-mille (`0..=1000`).
    pub fn hashfull(&self) -> u32 {
        const SAMPLE_SLOTS: usize = 1000;
        let cur_gen = self.generation.load(Ordering::Relaxed) & 0x1F;
        let mut used = 0usize;
        let mut sampled = 0usize;
        'outer: for bucket in &self.buckets {
            for slot in &bucket.slots {
                let data = slot.data.load(Ordering::Relaxed);
                if data != 0 {
                    let flag = ((data >> 56) & 0x3) as u8;
                    let entry_gen = ((data >> 59) & 0x1F) as u8;
                    if flag != TT_FLAG_NONE && entry_gen == cur_gen {
                        used += 1;
                    }
                }
                sampled += 1;
                if sampled >= SAMPLE_SLOTS {
                    break 'outer;
                }
            }
        }
        if sampled == 0 {
            return 0;
        }
        ((used * 1000) / sampled).min(1000) as u32
    }

    #[cfg(test)]
    pub(crate) fn bucket_count(&self) -> usize {
        self.buckets.len()
    }

    #[cfg(any(test, feature = "gui"))]
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.buckets.len() * std::mem::size_of::<TtBucket>()
    }

    /// Prefetches the cache-line-aligned bucket for `key` into L1 cache (called from `engine.rs`).
    #[inline(always)]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let idx = (key as usize) & self.mask;
            let ptr = self.buckets.as_ptr().add(idx) as *const i8;
            _mm_prefetch(ptr, _MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = key;
        }
    }

    /// Read-only probe (no warm-refresh writeback, avoiding cross-thread clobber races
    /// and `extract_pv` mutation side effects).
    ///
    /// Concurrency note: `store` writes `key_xor_data` (`Relaxed`) then `data` (`Release`),
    /// and `probe` loads `data` (`Acquire`) then `key_xor_data` (`Relaxed`) so readers never
    /// observe a published `data` word paired with a stale or reordered `key_xor_data` on ARM64.
    #[inline(always)]
    pub fn probe(&self, key: u64, ply: i32) -> Option<TtHit> {
        let idx = (key as usize) & self.mask;
        let bucket = unsafe { self.buckets.get_unchecked(idx) };
        for slot in &bucket.slots {
            let data = slot.data.load(Ordering::Acquire);
            if data == 0 {
                continue;
            }
            let kxd = slot.key_xor_data.load(Ordering::Relaxed);
            if (kxd ^ data) == key {
                let (mv, raw_score, static_eval, depth, flag, tt_pv, _entry_gen) =
                    Self::unpack(data);
                if flag == TT_FLAG_NONE {
                    continue;
                }
                return Some(TtHit {
                    mv,
                    score: score_from_tt(raw_score, ply),
                    static_eval,
                    depth,
                    flag,
                    tt_pv,
                });
            }
        }
        None
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn store(
        &self,
        key: u64,
        mv: Move,
        score: i32,
        static_eval: i32,
        depth: i32,
        flag: u8,
        tt_pv: bool,
        ply: i32,
    ) {
        let tt_score = score_to_tt(score, ply);
        let idx = (key as usize) & self.mask;
        let bucket = unsafe { self.buckets.get_unchecked(idx) };
        let gen = self.generation.load(Ordering::Relaxed) & 0x1F;

        let mut victim_idx = 0usize;
        let mut worst_quality = i32::MAX;

        for (i, slot) in bucket.slots.iter().enumerate() {
            let old_data = slot.data.load(Ordering::Relaxed);
            if old_data == 0 {
                let new_data = Self::pack(mv, tt_score, static_eval, depth, flag, tt_pv, gen);
                slot.key_xor_data.store(key ^ new_data, Ordering::Relaxed);
                slot.data.store(new_data, Ordering::Release);
                return;
            }
            let old_kxd = slot.key_xor_data.load(Ordering::Relaxed);
            if (old_kxd ^ old_data) == key {
                let (old_mv, old_score, old_ev, old_depth, old_flag, old_pv, old_gen) =
                    Self::unpack(old_data);
                let preserve_mv = if mv.is_none() { old_mv } else { mv };
                let preserve_ev = if static_eval == EVAL_NONE {
                    old_ev
                } else {
                    static_eval
                };
                let merged_pv = if old_gen == gen {
                    tt_pv || old_pv
                } else {
                    tt_pv
                };
                let should_replace = old_gen != gen
                    || flag == TT_FLAG_EXACT
                    || depth + 4 + 2 * (tt_pv as i32) > old_depth;
                if should_replace {
                    let new_data = Self::pack(
                        preserve_mv,
                        tt_score,
                        preserve_ev,
                        depth,
                        flag,
                        merged_pv,
                        gen,
                    );
                    slot.key_xor_data.store(key ^ new_data, Ordering::Relaxed);
                    slot.data.store(new_data, Ordering::Release);
                } else if (old_mv.is_none() && !mv.is_none())
                    || (old_ev == EVAL_NONE && static_eval != EVAL_NONE)
                {
                    let new_data = Self::pack(
                        preserve_mv,
                        old_score,
                        preserve_ev,
                        old_depth,
                        old_flag,
                        old_pv,
                        old_gen,
                    );
                    slot.key_xor_data.store(key ^ new_data, Ordering::Relaxed);
                    slot.data.store(new_data, Ordering::Release);
                }
                return;
            }

            let (_, _, _, old_depth, old_flag, old_pv, old_gen) = Self::unpack(old_data);
            let age_delta = (gen.wrapping_sub(old_gen) & 0x1F) as i32;
            let quality = old_depth
                - 8 * age_delta
                + 2 * (old_pv as i32)
                + 2 * ((old_flag == TT_FLAG_EXACT) as i32);
            if quality < worst_quality {
                worst_quality = quality;
                victim_idx = i;
            }
        }

        let slot = &bucket.slots[victim_idx];
        let new_data = Self::pack(mv, tt_score, static_eval, depth, flag, tt_pv, gen);
        slot.key_xor_data.store(key ^ new_data, Ordering::Relaxed);
        slot.data.store(new_data, Ordering::Release);
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tt_new_mb_power_of_two_and_floor() {
        let tt64 = TranspositionTable::new_mb(64);
        assert!(tt64.bucket_count().is_power_of_two());
        assert_eq!(tt64.allocated_bytes(), 64 * 1024 * 1024);

        let tt48 = TranspositionTable::new_mb(48);
        assert!(tt48.bucket_count().is_power_of_two());
        assert_eq!(tt48.allocated_bytes(), 32 * 1024 * 1024);
    }

    #[test]
    fn test_tt_hashfull_bounds_and_generation() {
        let tt = TranspositionTable::new_mb(1);
        assert_eq!(tt.hashfull(), 0);
        for key in 1u64..=500 {
            tt.store(key, Move::NONE, 10, 10, 4, TT_FLAG_EXACT, false, 0);
        }
        let hf = tt.hashfull();
        assert!((1..=1000).contains(&hf), "unexpected hashfull {}", hf);
        tt.next_generation();
        assert_eq!(tt.hashfull(), 0, "stale entries should not count toward current gen");
    }

    #[test]
    fn test_tt_store_depth0_lower_does_not_clobber_deeper_upper() {
        let tt = TranspositionTable::new_mb(1);
        let key = 0x1234_5678_9ABC_DEF0u64;
        let orig_mv = Move(0x0102);

        // Seed a same-gen deep UPPER entry.
        tt.store(key, orig_mv, -50, -40, 10, TT_FLAG_UPPER, false, 0);

        // A depth-0 LOWER store (e.g., qsearch stand-pat) must NOT clobber depth 10.
        tt.store(key, Move::NONE, 200, 100, 0, TT_FLAG_LOWER, true, 0);
        let hit = tt.probe(key, 0).expect("entry should remain in TT");
        assert_eq!(hit.depth, 10);
        assert_eq!(hit.score, -50);
        assert_eq!(hit.flag, TT_FLAG_UPPER);
        assert_eq!(hit.mv, orig_mv);
        assert_eq!(hit.static_eval, -40);

        // A same-gen EXACT store replaces cleanly while preserving missing static_eval.
        let exact_mv = Move(0x0304);
        tt.store(key, exact_mv, 15, EVAL_NONE, 0, TT_FLAG_EXACT, false, 0);
        let hit = tt.probe(key, 0).expect("exact entry should replace");
        assert_eq!(hit.depth, 0);
        assert_eq!(hit.score, 15);
        assert_eq!(hit.flag, TT_FLAG_EXACT);
        assert_eq!(hit.mv, exact_mv);
        assert_eq!(hit.static_eval, -40);

        // A newer generation replaces a deep UPPER entry even at depth 0 LOWER.
        let key2 = 0x0F1E_2D3C_4B5A_6978u64;
        tt.store(key2, orig_mv, -30, -20, 10, TT_FLAG_UPPER, false, 0);
        tt.next_generation();
        tt.store(key2, Move::NONE, 77, 66, 0, TT_FLAG_LOWER, false, 0);
        let hit2 = tt.probe(key2, 0).expect("new-gen entry should replace");
        assert_eq!(hit2.depth, 0);
        assert_eq!(hit2.score, 77);
        assert_eq!(hit2.flag, TT_FLAG_LOWER);
        assert_eq!(hit2.mv, orig_mv);
        assert_eq!(hit2.static_eval, 66);
    }

}
