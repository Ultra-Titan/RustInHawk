//! Zero-allocation, lifetime-free lazy staged move picker for main search, qsearch,
//! and ProbCut, using in-place `bad_noisy` compaction inside a single `MoveList`.

use std::mem::MaybeUninit;

use crate::chess::bitboard::{Move, Piece, PieceKind};
use crate::chess::board::Board;
use crate::chess::movegen::{
    generate_captures, generate_evasions, generate_noisy, generate_quiets_append, is_pseudo_legal,
    MoveList, MOVE_CAPACITY,
};
use crate::search::see::{captured_piece_kind, piece_value, see_ge, SEE_PAWN, SEE_PIECE_VALUES};

/// Public stage label returned with each picked move so `engine.rs` can reuse
/// SEE and quiet-history work without redundant lookups.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PickStage {
    Tt,
    GoodNoisy,
    Killer1,
    Killer2,
    Countermove,
    Quiet,
    BadNoisy,
    Evasion,
}

#[derive(Copy, Clone, Debug)]
pub struct PickedMove {
    pub mv: Move,
    pub stage: PickStage,
    pub score: i32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Stage {
    MainTt,
    NoisyInit,
    GoodNoisy,
    Killer1,
    Killer2,
    Countermove,
    QuietInit,
    Quiets,
    BadNoisy,

    EvasionTt,
    EvasionInit,
    EvasionMoves,

    QsTt,
    QsNoisyInit,
    QsNoisy,

    ProbCutTt,
    ProbCutInit,
    ProbCutNoisy,

    Done,
}

#[inline(always)]
fn is_qsearch_tactical(mv: Move) -> bool {
    match mv.promotion_piece() {
        Some(kind) => matches!(kind, PieceKind::Queen | PieceKind::Knight),
        None => mv.is_capture(),
    }
}

#[inline(always)]
fn tactical_score<FC>(board: &Board, mv: Move, cap_score: &mut FC) -> i32
where
    FC: FnMut(Piece, u8, PieceKind) -> i32,
{
    let moved = board.mailbox[mv.from_sq() as usize];
    let cap_kind = if mv.is_capture() {
        captured_piece_kind(board, mv)
    } else {
        None
    };
    let victim = piece_value(cap_kind);
    let attacker = moved
        .map(|p| SEE_PIECE_VALUES[p.kind.index()])
        .unwrap_or(SEE_PAWN);
    let promo = mv
        .promotion_piece()
        .map(|pk| SEE_PIECE_VALUES[pk.index()])
        .unwrap_or(0);
    let hist = match (moved, cap_kind) {
        (Some(m), Some(ck)) => cap_score(m, mv.to_sq(), ck),
        _ => 0,
    };
    (victim * 12 - attacker + promo * 10) * 16 + hist
}

/// Zero-allocation, lifetime-free lazy staged move picker.
///
/// Uses a single `MoveList` + `scores` buffer with in-place `bad_noisy` compaction:
/// during `GoodNoisy`, losing tacticals (`!see_ge(board, mv, 0)`) are compacted into
/// `list[0..bad_len]` (`bad_len < cur` always holds, preserving unvisited moves and
/// maintaining descending MVV-LVA + capture-history order automatically). At `QuietInit`,
/// `list` is truncated to `bad_len` and `generate_quiets_append` writes quiets into
/// `list[bad_len..end]` within the same capacity as the full pseudo-legal list.
pub struct MovePicker {
    stage: Stage,
    tt_move: Move,
    k1: Move,
    k2: Move,
    countermove: Move,
    see_thresh: i32,
    skip_quiets: bool,
    cur: usize,
    end: usize,
    bad_len: usize,
    list: MoveList,
    scores: [MaybeUninit<i32>; MOVE_CAPACITY],
}

impl MovePicker {
    #[inline]
    pub fn new_main(
        tt_move: Move,
        k1: Move,
        k2: Move,
        countermove: Move,
        in_check: bool,
    ) -> Self {
        Self {
            stage: if in_check {
                Stage::EvasionTt
            } else {
                Stage::MainTt
            },
            tt_move,
            k1,
            k2,
            countermove,
            see_thresh: 0,
            skip_quiets: false,
            cur: 0,
            end: 0,
            bad_len: 0,
            list: MoveList::new(),
            scores: [const { MaybeUninit::uninit() }; MOVE_CAPACITY],
        }
    }

    #[inline]
    pub fn new_qsearch(tt_move: Move, in_check: bool) -> Self {
        Self {
            stage: if in_check {
                Stage::EvasionTt
            } else {
                Stage::QsTt
            },
            tt_move,
            k1: Move::NONE,
            k2: Move::NONE,
            countermove: Move::NONE,
            see_thresh: 0,
            skip_quiets: false,
            cur: 0,
            end: 0,
            bad_len: 0,
            list: MoveList::new(),
            scores: [const { MaybeUninit::uninit() }; MOVE_CAPACITY],
        }
    }

    #[inline]
    pub fn new_probcut(tt_move: Move, see_thresh: i32) -> Self {
        Self {
            stage: Stage::ProbCutTt,
            tt_move,
            k1: Move::NONE,
            k2: Move::NONE,
            countermove: Move::NONE,
            see_thresh,
            skip_quiets: false,
            cur: 0,
            end: 0,
            bad_len: 0,
            list: MoveList::new(),
            scores: [const { MaybeUninit::uninit() }; MOVE_CAPACITY],
        }
    }

    #[inline(always)]
    pub fn skip_quiets(&mut self) {
        self.skip_quiets = true;
        match self.stage {
            Stage::Killer1
            | Stage::Killer2
            | Stage::Countermove
            | Stage::QuietInit
            | Stage::Quiets => {
                self.cur = 0;
                self.end = self.bad_len;
                self.stage = Stage::BadNoisy;
            }
            _ => {}
        }
    }

    #[inline(always)]
    fn enter_bad_noisy(&mut self) {
        self.cur = 0;
        self.end = self.bad_len;
        self.stage = Stage::BadNoisy;
    }

    #[inline(always)]
    fn pick_best(&mut self) -> (Move, i32) {
        debug_assert!(self.cur < self.end && self.end <= MOVE_CAPACITY);
        let start = self.cur;
        let mut best_idx = start;
        let mut best_score = unsafe { self.scores[start].assume_init() };
        for i in (start + 1)..self.end {
            let sc = unsafe { self.scores[i].assume_init() };
            if sc > best_score {
                best_score = sc;
                best_idx = i;
            }
        }
        if best_idx != start {
            self.list.swap(start, best_idx);
            self.scores.swap(start, best_idx);
        }
        self.cur += 1;
        (self.list[start], best_score)
    }

    #[inline]
    pub fn next<FQ, FC>(
        &mut self,
        board: &Board,
        mut quiet_score: FQ,
        mut cap_score: FC,
    ) -> Option<PickedMove>
    where
        FQ: FnMut(Move) -> i32,
        FC: FnMut(Piece, u8, PieceKind) -> i32,
    {
        loop {
            match self.stage {
                Stage::MainTt => {
                    self.stage = Stage::NoisyInit;
                    if !self.tt_move.is_none() && is_pseudo_legal(board, self.tt_move) {
                        return Some(PickedMove {
                            mv: self.tt_move,
                            stage: PickStage::Tt,
                            score: 10_000_000,
                        });
                    }
                }
                Stage::NoisyInit => {
                    generate_noisy(board, &mut self.list);
                    self.cur = 0;
                    self.end = self.list.len();
                    self.bad_len = 0;
                    for i in 0..self.end {
                        let mv = self.list[i];
                        self.scores[i].write(tactical_score(board, mv, &mut cap_score));
                    }
                    self.stage = Stage::GoodNoisy;
                }
                Stage::GoodNoisy => {
                    while self.cur < self.end {
                        let (mv, score) = self.pick_best();
                        if mv == self.tt_move {
                            continue;
                        }
                        if see_ge(board, mv, 0) {
                            return Some(PickedMove {
                                mv,
                                stage: PickStage::GoodNoisy,
                                score,
                            });
                        }
                        // Compact losing tactical into `list[0..bad_len]` (`bad_len < cur` always).
                        debug_assert!(self.bad_len < self.cur);
                        self.list[self.bad_len] = mv;
                        self.scores[self.bad_len].write(score);
                        self.bad_len += 1;
                    }
                    self.stage = Stage::Killer1;
                }
                Stage::Killer1 => {
                    if self.skip_quiets {
                        self.enter_bad_noisy();
                        continue;
                    }
                    self.stage = Stage::Killer2;
                    let mv = self.k1;
                    if !mv.is_none()
                        && !mv.is_tactical()
                        && mv != self.tt_move
                        && is_pseudo_legal(board, mv)
                    {
                        return Some(PickedMove {
                            mv,
                            stage: PickStage::Killer1,
                            score: 4_000_000,
                        });
                    }
                }
                Stage::Killer2 => {
                    if self.skip_quiets {
                        self.enter_bad_noisy();
                        continue;
                    }
                    self.stage = Stage::Countermove;
                    let mv = self.k2;
                    if !mv.is_none()
                        && !mv.is_tactical()
                        && mv != self.tt_move
                        && mv != self.k1
                        && is_pseudo_legal(board, mv)
                    {
                        return Some(PickedMove {
                            mv,
                            stage: PickStage::Killer2,
                            score: 3_900_000,
                        });
                    }
                }
                Stage::Countermove => {
                    if self.skip_quiets {
                        self.enter_bad_noisy();
                        continue;
                    }
                    self.stage = Stage::QuietInit;
                    let mv = self.countermove;
                    if !mv.is_none()
                        && !mv.is_tactical()
                        && mv != self.tt_move
                        && mv != self.k1
                        && mv != self.k2
                        && is_pseudo_legal(board, mv)
                    {
                        return Some(PickedMove {
                            mv,
                            stage: PickStage::Countermove,
                            score: 3_800_000,
                        });
                    }
                }
                Stage::QuietInit => {
                    if self.skip_quiets {
                        self.enter_bad_noisy();
                        continue;
                    }
                    self.list.truncate(self.bad_len);
                    generate_quiets_append(board, &mut self.list);
                    self.cur = self.bad_len;
                    self.end = self.list.len();
                    for i in self.cur..self.end {
                        self.scores[i].write(quiet_score(self.list[i]));
                    }
                    self.stage = Stage::Quiets;
                }
                Stage::Quiets => {
                    if self.skip_quiets {
                        self.enter_bad_noisy();
                        continue;
                    }
                    while self.cur < self.end {
                        let (mv, score) = self.pick_best();
                        if mv == self.tt_move
                            || mv == self.k1
                            || mv == self.k2
                            || mv == self.countermove
                        {
                            continue;
                        }
                        return Some(PickedMove {
                            mv,
                            stage: PickStage::Quiet,
                            score,
                        });
                    }
                    self.enter_bad_noisy();
                }
                Stage::BadNoisy => {
                    if self.cur < self.end {
                        let idx = self.cur;
                        self.cur += 1;
                        return Some(PickedMove {
                            mv: self.list[idx],
                            stage: PickStage::BadNoisy,
                            score: unsafe { self.scores[idx].assume_init() },
                        });
                    }
                    self.stage = Stage::Done;
                }

                // Check evasions (shared by main search and qsearch).
                Stage::EvasionTt => {
                    self.stage = Stage::EvasionInit;
                    if !self.tt_move.is_none() && is_pseudo_legal(board, self.tt_move) {
                        return Some(PickedMove {
                            mv: self.tt_move,
                            stage: PickStage::Tt,
                            score: 10_000_000,
                        });
                    }
                }
                Stage::EvasionInit => {
                    generate_evasions(board, &mut self.list);
                    self.cur = 0;
                    self.end = self.list.len();
                    for i in 0..self.end {
                        let mv = self.list[i];
                        self.scores[i].write(if mv.is_tactical() {
                            let tac_sc = tactical_score(board, mv, &mut cap_score);
                            if see_ge(board, mv, 0) {
                                1_000_000 + tac_sc
                            } else {
                                -1_000_000 + tac_sc
                            }
                        } else if !self.k1.is_none() && mv == self.k1 {
                            500_000
                        } else if !self.k2.is_none() && mv == self.k2 {
                            490_000
                        } else if !self.countermove.is_none() && mv == self.countermove {
                            480_000
                        } else {
                            quiet_score(mv)
                        });
                    }
                    self.stage = Stage::EvasionMoves;
                }
                Stage::EvasionMoves => {
                    while self.cur < self.end {
                        let (mv, score) = self.pick_best();
                        if mv == self.tt_move {
                            continue;
                        }
                        return Some(PickedMove {
                            mv,
                            stage: PickStage::Evasion,
                            score,
                        });
                    }
                    self.stage = Stage::Done;
                }

                // Quiescence (not in check).
                Stage::QsTt => {
                    self.stage = Stage::QsNoisyInit;
                    if !self.tt_move.is_none()
                        && is_qsearch_tactical(self.tt_move)
                        && is_pseudo_legal(board, self.tt_move)
                    {
                        return Some(PickedMove {
                            mv: self.tt_move,
                            stage: PickStage::Tt,
                            score: 10_000_000,
                        });
                    }
                }
                Stage::QsNoisyInit => {
                    generate_captures(board, &mut self.list);
                    self.cur = 0;
                    self.end = self.list.len();
                    for i in 0..self.end {
                        let mv = self.list[i];
                        self.scores[i].write(1_000_000 + tactical_score(board, mv, &mut cap_score));
                    }
                    self.stage = Stage::QsNoisy;
                }
                Stage::QsNoisy => {
                    while self.cur < self.end {
                        let (mv, score) = self.pick_best();
                        if mv == self.tt_move {
                            continue;
                        }
                        return Some(PickedMove {
                            mv,
                            stage: PickStage::GoodNoisy,
                            score,
                        });
                    }
                    self.stage = Stage::Done;
                }

                // ProbCut.
                Stage::ProbCutTt => {
                    self.stage = Stage::ProbCutInit;
                    if !self.tt_move.is_none()
                        && is_qsearch_tactical(self.tt_move)
                        && is_pseudo_legal(board, self.tt_move)
                        && see_ge(board, self.tt_move, self.see_thresh)
                    {
                        return Some(PickedMove {
                            mv: self.tt_move,
                            stage: PickStage::Tt,
                            score: 10_000_000,
                        });
                    }
                }
                Stage::ProbCutInit => {
                    generate_captures(board, &mut self.list);
                    self.cur = 0;
                    self.end = self.list.len();
                    for i in 0..self.end {
                        let mv = self.list[i];
                        self.scores[i].write(1_000_000 + tactical_score(board, mv, &mut cap_score));
                    }
                    self.stage = Stage::ProbCutNoisy;
                }
                Stage::ProbCutNoisy => {
                    while self.cur < self.end {
                        let (mv, score) = self.pick_best();
                        if mv == self.tt_move {
                            continue;
                        }
                        if !see_ge(board, mv, self.see_thresh) {
                            continue;
                        }
                        return Some(PickedMove {
                            mv,
                            stage: PickStage::GoodNoisy,
                            score,
                        });
                    }
                    self.stage = Stage::Done;
                }

                Stage::Done => return None,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chess::movegen::{find_legal_move_uci, generate_pseudo_legal};
    use std::collections::HashSet;

    #[test]
    fn oversized_position_picker_keeps_every_move() {
        let board = Board::from_fen("QQQQQQnk/Q5nn/Q6Q/Q6Q/Q6Q/Q6Q/Q6Q/QQQQQQQK w - - 0 1").unwrap();
        let mut pseudo = MoveList::new();
        generate_pseudo_legal(&board, &mut pseudo);
        assert!(pseudo.len() > 256);
        let mut picker = MovePicker::new_main(Move::NONE, Move::NONE, Move::NONE, Move::NONE, false);
        let mut seen = HashSet::new();
        while let Some(picked) = picker.next(&board, |_| 0, |_, _, _| 0) {
            assert!(seen.insert(picked.mv.0));
        }
        assert_eq!(seen.len(), pseudo.len());
        assert!(pseudo.iter().all(|mv| seen.contains(&mv.0)));
    }

    #[test]
    fn test_movepicker_order_no_dups_and_skip_quiets() {
        // Kiwipete has both good captures, losing captures (e.g., Qxf6? / Bxf7 / etc.), and many quiets
        let mut b = Board::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        let tt_mv = find_legal_move_uci(&mut b, "e2a6").unwrap(); // capture TT move
        let k1 = find_legal_move_uci(&mut b, "e1g1").unwrap();
        let k2 = find_legal_move_uci(&mut b, "c3b5").unwrap();
        let cm = find_legal_move_uci(&mut b, "a2a3").unwrap();

        // 1. Full traversal: exact stage ordering, exact set equality, zero duplicates
        let mut picker = MovePicker::new_main(tt_mv, k1, k2, cm, false);
        let mut seen = HashSet::new();
        let mut stages = Vec::new();
        let mut bad_count = 0usize;
        while let Some(p) = picker.next(&b, |_| 0, |_, _, _| 0) {
            assert!(seen.insert(p.mv.0), "duplicate move {}", p.mv.to_uci());
            stages.push(p.stage);
            if p.stage == PickStage::BadNoisy {
                bad_count += 1;
            }
        }
        assert!(bad_count > 0, "expected at least one bad noisy move on Kiwipete");

        let rank = |s: PickStage| match s {
            PickStage::Tt => 0,
            PickStage::GoodNoisy => 1,
            PickStage::Killer1 => 2,
            PickStage::Killer2 => 3,
            PickStage::Countermove => 4,
            PickStage::Quiet => 5,
            PickStage::BadNoisy => 6,
            PickStage::Evasion => 7,
        };
        for w in stages.windows(2) {
            assert!(
                rank(w[0]) <= rank(w[1]),
                "stage out of order: {:?} -> {:?}",
                w[0],
                w[1]
            );
        }
        assert_eq!(stages[0], PickStage::Tt);
        assert!(stages.contains(&PickStage::Killer1));
        assert!(stages.contains(&PickStage::Killer2));
        assert!(stages.contains(&PickStage::Countermove));

        let mut pseudo = MoveList::new();
        generate_pseudo_legal(&b, &mut pseudo);
        let pseudo_set: HashSet<u16> = pseudo.iter().map(|m| m.0).collect();
        assert_eq!(seen, pseudo_set);

        // 2. skip_quiets() drops killers/counter/quiets but still yields BadNoisy
        let mut p_skip = MovePicker::new_main(tt_mv, k1, k2, cm, false);
        let first = p_skip.next(&b, |_| 0, |_, _, _| 0).unwrap();
        assert_eq!(first.stage, PickStage::Tt);
        p_skip.skip_quiets();
        let mut skip_bad = 0usize;
        while let Some(p) = p_skip.next(&b, |_| panic!("quiet_score must not be called when skipped"), |_, _, _| 0) {
            assert!(
                matches!(p.stage, PickStage::GoodNoisy | PickStage::BadNoisy),
                "unexpected stage {:?} after skip_quiets",
                p.stage
            );
            if p.stage == PickStage::BadNoisy {
                skip_bad += 1;
            }
        }
        assert_eq!(skip_bad, bad_count);

        // 3. Lazy MainTt exits without generating quiets or calling quiet_score
        let mut p_lazy = MovePicker::new_main(tt_mv, k1, k2, cm, false);
        let lazy_first = p_lazy
            .next(
                &b,
                |_| panic!("quiet_score must not be called on TT pick"),
                |_, _, _| panic!("cap_score must not be called on TT pick"),
            )
            .unwrap();
        assert_eq!(lazy_first.mv, tt_mv);
        assert_eq!(lazy_first.stage, PickStage::Tt);
        assert_eq!(p_lazy.list.len(), 0);
    }
}
