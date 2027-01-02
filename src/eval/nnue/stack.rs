//! Per-worker lazy accumulators for TTNN v3. Compare the nearest evaluated
//! ancestor with the current pieces, including replacements on occupied squares.
//! Cache piece-square sums by king bucket and flank, and pawn pairs and threats
//! by flank for each view. Recompute in i32 when active rows cannot prove i16 safety.
//! On x86-64 dispatch to AVX2 with POPCNT and BMI1/BMI2, AVX2 alone, or scalar.
use super::*;
use kernels::Rows;
use std::mem::MaybeUninit;

#[derive(Clone, Copy)]
struct CompactPos {
    bb: [u64; 12],
    mail: [u8; 64],
    occ: u64,
}
impl CompactPos {
    #[inline(always)]
    fn new(b: &Board) -> Self {
        Self {
            bb: b.pieces,
            mail: b.mailbox.map(|x| x.map_or(12, |p| p.index12() as u8)),
            occ: b.occ_all,
        }
    }
    #[inline(always)]
    fn view(&self, p: usize, n: &NnueNet) -> Perspective {
        Perspective::new(
            p,
            self.bb[6 * p + 5].trailing_zeros() as u8,
            n.bucket_layout(),
        )
    }
    #[inline(always)]
    fn pawns(&self) -> u64 {
        self.bb[0] | self.bb[6]
    }
    #[inline(always)]
    fn standard_material(&self) -> bool {
        self.occ.count_ones() <= 32 && self.pawns().count_ones() <= 16
    }
    #[inline(always)]
    fn kings(&self) -> u64 {
        self.bb[5] | self.bb[11]
    }
    #[inline(always)]
    fn targets(&self, from: u8) -> u64 {
        let a = attacks();
        let piece = Piece::from_index12(self.mail[from as usize] as usize);
        let mask = match piece.kind {
            PieceKind::Pawn => a.pawn_attacks(piece.color, from),
            PieceKind::Knight => a.knight_attacks(from),
            PieceKind::Bishop => a.bishop_attacks(from, self.occ),
            PieceKind::Rook => a.rook_attacks(from, self.occ),
            PieceKind::Queen => a.queen_attacks(from, self.occ),
            PieceKind::King => 0,
        };
        mask & self.occ & !self.kings()
    }
    // The closest dirty square on each ray is visible in the old
    // occupancy, even when a farther target is visible only in the new one.
    #[inline(always)]
    fn sources(&self, mut dirty: u64) -> (u64, u64, u64) {
        let b = &self.bb;
        let a = attacks();
        let (mut leapers, mut diag, mut ortho) = (dirty, 0, 0);
        while dirty != 0 {
            let s = pop_lsb(&mut dirty);
            leapers |= a.pawn_attacks(Color::White, s) & b[6]
                | a.pawn_attacks(Color::Black, s) & b[0]
                | a.knight_attacks(s) & (b[1] | b[7]);
            diag |= a.bishop_attacks(s, self.occ);
            ortho |= a.rook_attacks(s, self.occ);
        }
        let queens = b[4] | b[10];
        diag &= queens | b[2] | b[8];
        ortho &= queens | b[3] | b[9];
        (leapers | diag | ortho, diag, ortho)
    }
    #[inline(always)]
    fn psq(&self, v: Perspective, mut squares: u64, mut emit: impl FnMut(usize)) {
        squares &= self.occ;
        while squares != 0 {
            let s = pop_lsb(&mut squares);
            emit(v.psq(self.mail[s as usize] as usize, s));
        }
    }
    #[inline(always)]
    fn pairs(&self, v: Perspective, dirty: u64, mut emit: impl FnMut(usize)) {
        self.physical_pairs(dirty, |a, ca, b, cb| {
            if let Some(idx) = v.pawn_pair(a, ca, b, cb) {
                emit(idx);
            }
        });
    }
    #[inline(always)]
    fn physical_pairs(&self, dirty: u64, mut emit: impl FnMut(u8, usize, u8, usize)) {
        let mut pawns = self.pawns();
        let mut changed = dirty & pawns;
        while changed != 0 {
            let a = pop_lsb(&mut changed);
            pawns &= !sq_bb(a); // enumerate each unordered pair once
            let file = FILE_A << (a & 7);
            let adjacent = ((file & !FILE_H) << 1) | ((file & !FILE_A) >> 1);
            let mut others = pawns & (file | adjacent);
            while others != 0 {
                let b = pop_lsb(&mut others);
                let color = |s: u8| ((self.bb[6] >> s) & 1) as usize;
                emit(a, color(a), b, color(b));
            }
        }
    }
    #[inline(always)]
    fn edges(&self, v: Perspective, a: u8, targets: u64, emit: impl FnMut(usize)) {
        if targets != 0 {
            v.emit_edges(self.mail[a as usize] as usize, a, targets, &self.mail, emit);
        }
    }
    #[inline(always)]
    fn threats(&self, v: Perspective, mut emit: impl FnMut(usize)) {
        let mut froms = self.occ & !self.kings();
        while froms != 0 {
            let a = pop_lsb(&mut froms);
            self.edges(v, a, self.targets(a), &mut emit);
        }
    }
}

// Only the initialized prefix is read. Capacity checks stay enabled in
// release builds, including for positions loaded from external FENs.
struct List<T: Copy, const N: usize> {
    data: [MaybeUninit<T>; N],
    len: usize,
}
impl<T: Copy, const N: usize> List<T, N> {
    const EMPTY: Self = Self {
        data: [MaybeUninit::uninit(); N],
        len: 0,
    };
    #[inline(always)]
    fn push(&mut self, v: T) {
        self.data[self.len].write(v);
        self.len += 1;
    }
    #[inline(always)]
    fn slice(&self) -> &[T] {
        // SAFETY: push initializes each element before incrementing len.
        unsafe { std::slice::from_raw_parts(self.data.as_ptr().cast(), self.len) }
    }
}

// Parallel arrays avoid seven padding bytes per (square, targets) pair.
struct Edges {
    // Two endpoints, each with up to eight knights and eight rays
    // (a pawn on a diagonal blocks that slider), plus two movers.
    src: [u8; 40],
    masks: List<u64, 40>,
}
impl Edges {
    const EMPTY: Self = Self {
        src: [0; 40],
        masks: List::EMPTY,
    };
    #[inline(always)]
    fn push(&mut self, sq: u8, mask: u64) {
        if mask != 0 {
            self.src[self.masks.len] = sq;
            self.masks.push(mask);
        }
    }
}
struct Delta {
    dirty: u64,
    edges: [Edges; 2],
}
impl Delta {
    #[inline(always)]
    fn dirty(old: &CompactPos, new: &CompactPos) -> u64 {
        let mut dirty = 0;
        for i in 0..12 {
            dirty |= old.bb[i] ^ new.bb[i];
        }
        dirty
    }
    #[inline(always)]
    fn for_step(&mut self, old: &CompactPos, new: &CompactPos, mv: Move, changes: u64) {
        let from = mv.from_sq();
        let to = mv.to_sq();
        let dirty = sq_bb(from) | sq_bb(to);
        let expected = if mv.is_capture() { sq_bb(from) } else { dirty };
        if mv.is_none()
            || mv.is_ep()
            || mv.is_castle()
            || from == to
            || old.occ ^ new.occ != expected
            || old.occ & sq_bb(from) == 0
            || new.occ & sq_bb(to) == 0
            || changes != dirty
        {
            return self.between(old, new, changes);
        }
        let d = self;
        d.dirty = dirty;
        d.edges[0].masks.len = 0;
        d.edges[1].masks.len = 0;
        // Changed pieces have entirely new outgoing edges (including promotion).
        d.edges[0].push(from, old.targets(from));
        if mv.is_capture() {
            d.edges[0].push(to, old.targets(to));
        }
        d.edges[1].push(to, new.targets(to));

        let a = attacks();
        let b = &old.bb;
        let fixed = old.occ & !dirty;
        let queens = b[4] | b[10];
        for sq in [from, to] {
            let bit = sq_bb(sq);
            let mut leapers = fixed
                & (a.pawn_attacks(Color::White, sq) & b[6]
                    | a.pawn_attacks(Color::Black, sq) & b[0]
                    | a.knight_attacks(sq) & (b[1] | b[7]));
            // A capture destination remains occupied. Fixed sliders
            // reaching it without passing through the origin have exactly
            // one changed target, just like leapers. Keep the origin as a
            // blocker here: its own pass handles any newly revealed ray.
            let replaced = sq == to && mv.is_capture();
            let occupancy = if replaced { old.occ } else { fixed };
            let mut sliders = fixed
                & (a.bishop_attacks(sq, occupancy) & (queens | b[2] | b[8])
                    | a.rook_attacks(sq, occupancy) & (queens | b[3] | b[9]));
            if replaced {
                leapers |= sliders;
                sliders = 0;
            }
            // A fixed leaper only gains or loses this endpoint. Kings
            // block rays but have no incoming threat features.
            for (side, pos) in [old, new].into_iter().enumerate() {
                if bit & pos.occ & !pos.kings() != 0 {
                    let mut sources = leapers;
                    while sources != 0 {
                        d.edges[side].push(pop_lsb(&mut sources), bit);
                    }
                }
            }
            // If both changes lie on the same ray, only the nearer one
            // owns it. In particular the origin can reveal the destination.
            while sliders != 0 {
                let s = pop_lsb(&mut sliders);
                if a.between[s as usize][sq as usize] & dirty != 0 {
                    continue;
                }
                let ray = bit | a.ray_beyond[s as usize][sq as usize];
                let first = |p: &CompactPos| {
                    let hits = p.occ & ray;
                    let end = if sq > s {
                        hits & hits.wrapping_neg()
                    } else if hits == 0 {
                        0
                    } else {
                        (1u64 << 63) >> hits.leading_zeros()
                    };
                    end & !p.kings()
                };
                d.edges[0].push(s, first(old));
                d.edges[1].push(s, first(new));
            }
        }
    }

    #[inline(always)]
    fn between(&mut self, old: &CompactPos, new: &CompactPos, dirty: u64) {
        let d = self;
        d.dirty = dirty;
        d.edges[0].masks.len = 0;
        d.edges[1].masks.len = 0;
        let (mut sources, diag, ortho) = old.sources(dirty);
        let a = attacks();
        while sources != 0 {
            let s = pop_lsb(&mut sources);
            let src = sq_bb(s);
            let (before, after) = if src & dirty != 0 {
                let targets = |p: &CompactPos| if p.occ & src != 0 { p.targets(s) } else { 0 };
                (targets(old), targets(new))
            } else {
                let piece = Piece::from_index12(old.mail[s as usize] as usize);
                let changed = match piece.kind {
                    PieceKind::Pawn => a.pawn_attacks(piece.color, s) & dirty,
                    PieceKind::Knight => a.knight_attacks(s) & dirty,
                    _ => {
                        let targets = |p: &CompactPos| {
                            let mut rays = 0;
                            if diag & src != 0 {
                                rays |= a.bishop_attacks(s, p.occ);
                            }
                            if ortho & src != 0 {
                                rays |= a.rook_attacks(s, p.occ);
                            }
                            rays & p.occ & !p.kings()
                        };
                        let x = targets(old);
                        let y = targets(new);
                        let common = x & y & !dirty;
                        d.edges[0].push(s, x & !common);
                        d.edges[1].push(s, y & !common);
                        continue;
                    }
                };
                (
                    changed & old.occ & !old.kings(),
                    changed & new.occ & !new.kings(),
                )
            };
            d.edges[0].push(s, before);
            d.edges[1].push(s, after);
        }
    }
    // Used only when both king views survive. Physical pairs and edges
    // are shared, but IDs and the proof totals are perspective-specific.
    #[inline(always)]
    fn collect_both(
        &self,
        pos: &CompactPos,
        views: [Perspective; 2],
        side: usize,
        rows: &mut [[Ids; 2]; 2],
        bounds: Option<&RowBounds>,
    ) -> [Bound; 2] {
        let mut total = [0; 2];
        for p in 0..2 {
            let ids = &mut rows[p][side];
            ids.clear();
            pos.psq(views[p], self.dirty, |i| {
                ids.psq.push(i as u32);
                if let Some(b) = bounds {
                    total[p] += u32::from(b.psq[i]);
                }
            });
        }
        pos.physical_pairs(self.dirty, |a, ca, b, cb| {
            for p in 0..2 {
                if let Some(i) = views[p].pawn_pair(a, ca, b, cb) {
                    rows[p][side].pp.push(i as u32);
                    if let Some(b) = bounds {
                        total[p] += u32::from(b.pp[i]);
                    }
                }
            }
        });
        let e = &self.edges[side];
        for (&src, &mask) in e.src.iter().zip(e.masks.slice()) {
            Perspective::dual_edges(views, src, mask, &pos.mail, |ids| {
                for p in 0..2 {
                    rows[p][side].threats.push(ids[p] as u32);
                    if let Some(b) = bounds {
                        total[p] += u32::from(b.threats[ids[p]]);
                    }
                }
            });
        }
        total
    }
    #[inline(always)]
    fn collect(
        &self,
        pos: &CompactPos,
        v: Perspective,
        side: usize,
        with_psq: bool,
        ids: &mut Ids,
        bounds: Option<&RowBounds>,
    ) -> Bound {
        let mut total = 0;
        if with_psq {
            pos.psq(v, self.dirty, |i| {
                ids.psq.push(i as u32);
                if let Some(b) = bounds {
                    total += u32::from(b.psq[i]);
                }
            });
        }
        pos.pairs(v, self.dirty, |i| {
            ids.pp.push(i as u32);
            if let Some(b) = bounds {
                total += u32::from(b.pp[i]);
            }
        });
        let e = &self.edges[side];
        for (&src, &mask) in e.src.iter().zip(e.masks.slice()) {
            pos.edges(v, src, mask, |i| {
                ids.threats.push(i as u32);
                if let Some(b) = bounds {
                    total += u32::from(b.threats[i]);
                }
            });
        }
        total
    }
}

// Legal material: at most 32 sources with eight targets each. At most
// 96 pawn pairs fit into 16 pawns on files of capacity six (4,6,6).
struct Ids<const P: usize = 32, const B: usize = 96, const T: usize = 256> {
    psq: List<u32, P>,
    pp: List<u32, B>,
    threats: List<u32, T>,
}
impl<const P: usize, const B: usize, const T: usize> Ids<P, B, T> {
    const EMPTY: Self = Self {
        psq: List::EMPTY,
        pp: List::EMPTY,
        threats: List::EMPTY,
    };
    #[inline(always)]
    fn clear(&mut self) {
        self.psq.len = 0;
        self.pp.len = 0;
        self.threats.len = 0;
    }
    #[inline(always)]
    fn rows(&self) -> Rows<'_> {
        Rows {
            psq: self.psq.slice(),
            pp: self.pp.slice(),
            threats: self.threats.slice(),
        }
    }
    #[inline(always)]
    fn extras(&mut self, pos: &CompactPos, v: Perspective) {
        pos.pairs(v, pos.occ, |i| self.pp.push(i as u32));
        pos.threats(v, |i| self.threats.push(i as u32));
    }
}
#[derive(Debug, PartialEq, Eq, Default)]
pub struct ActiveFeatures {
    pub psq: Vec<usize>,
    pub pp: Vec<usize>,
    pub threats: Vec<usize>,
}
/// [White, Black], sorted block-local IDs for trainer comparisons.
pub fn dump_active_features(board: &Board, net: &NnueNet) -> [ActiveFeatures; 2] {
    let pos = CompactPos::new(board);
    std::array::from_fn(|p| {
        let mut f = ActiveFeatures::default();
        let v = pos.view(p, net);
        pos.psq(v, pos.occ, |i| f.psq.push(i));
        pos.pairs(v, pos.occ, |i| f.pp.push(i));
        pos.threats(v, |i| f.threats.push(i));
        f.psq.sort_unstable();
        f.pp.sort_unstable();
        f.threats.sort_unstable();
        f
    })
}

#[derive(Clone, Copy)]
struct Cpu {
    #[cfg(target_arch = "x86_64")]
    has_v3: bool,
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
}
impl Cpu {
    #[inline]
    fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = is_x86_feature_detected!("avx2");
            let has_v3 = avx2
                && is_x86_feature_detected!("popcnt")
                && is_x86_feature_detected!("bmi1")
                && is_x86_feature_detected!("bmi2");
            Self { has_v3, avx2 }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {}
        }
    }
}

// Each public operation makes a single CPU decision. Only the checked
// trampolines instantiate the inline SIMD pipeline on portable x86-64.
macro_rules! dispatch {
    ($cpu:expr,$op:path,($($arg:ident:$ty:ty=$value:expr),*) -> $ret:ty) => {{
        #[cfg(target_arch="x86_64")]
        #[target_feature(enable="avx2,popcnt,bmi1,bmi2")]
        unsafe fn evaluate_v3($($arg:$ty),*)->$ret{ $op($($arg,)* Mode::<true>) }
        #[cfg(target_arch="x86_64")]
        #[target_feature(enable="avx2")]
        unsafe fn evaluate_avx2($($arg:$ty),*)->$ret{ $op($($arg,)* Mode::<true>) }
        let _cpu=$cpu;
        #[cfg(target_arch="x86_64")]
        // SAFETY: the CPU flags are immutable, cached from the runtime detector.
        unsafe{
            if cfg!(all(target_feature="avx2",target_feature="popcnt",target_feature="bmi1",target_feature="bmi2")) || _cpu.has_v3{
                return evaluate_v3($($value),*);
            }
            if _cpu.avx2{return evaluate_avx2($($value),*);}
        }
        $op($($value,)* Mode::<false>)
    }};
}
struct Mode<const SIMD: bool>;

pub(super) fn evaluate_static(board: &Board, net: &NnueNet) -> i32 {
    dispatch!(Cpu::detect(),static_impl,(b:&Board=board,n:&NnueNet=net)->i32)
}
#[inline(always)]
fn static_impl<const SIMD: bool>(b: &Board, n: &NnueNet, _: Mode<SIMD>) -> i32 {
    let mut a = Accumulator::zeroed();
    a.refresh_impl(b, n, Mode::<SIMD>);
    a.forward_impl(b.side, output_bucket(b), n, Mode::<SIMD>)
}

type Wide = [i32; H];
fn clip(dst: &mut AlignedHidden, w: &Wide) {
    for (d, &x) in dst.0.iter_mut().zip(w) {
        *d = x.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    }
}

#[repr(C, align(64))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Accumulator {
    pub persp: [AlignedHidden; 2],
}
const _: () = assert!(size_of::<Accumulator>() == 2048 && align_of::<Accumulator>() == 64);
impl Accumulator {
    pub const fn zeroed() -> Self {
        Self {
            persp: [AlignedHidden::ZERO; 2],
        }
    }
    pub fn refresh(&mut self, b: &Board, n: &NnueNet) {
        dispatch!(Cpu::detect(),Accumulator::refresh_impl,(a:&mut Accumulator=self,b:&Board=b,n:&NnueNet=n)->())
    }
    #[inline(always)]
    fn refresh_impl<const SIMD: bool>(&mut self, b: &Board, n: &NnueNet, _: Mode<SIMD>) {
        let pos = CompactPos::new(b);
        for p in 0..2 {
            let v = pos.view(p, n);
            // Full refresh also supports non-game material from the editor.
            let mut ids = Ids::<64, 372, 512>::EMPTY;
            pos.psq(v, pos.occ, |i| ids.psq.push(i as u32));
            ids.extras(&pos, v);
            if n.wide || !pos.standard_material() {
                let mut wide = n.bias.0.map(i32::from);
                kernels::batch_update_wide::<SIMD>(&mut wide, None, n, Rows::default(), ids.rows());
                clip(&mut self.persp[p], &wide);
            } else {
                kernels::batch_update_i16::<SIMD>(
                    &mut self.persp[p],
                    Some(&n.bias),
                    n,
                    Rows::default(),
                    ids.rows(),
                );
            }
        }
    }
    pub fn forward(&self, side: Color, out_bucket: usize, n: &NnueNet) -> i32 {
        dispatch!(Cpu::detect(),Accumulator::forward_impl,(a:&Accumulator=self,s:Color=side,o:usize=out_bucket,n:&NnueNet=n)->i32)
    }
    #[inline(always)]
    fn forward_impl<const SIMD: bool>(
        &self,
        side: Color,
        out_bucket: usize,
        n: &NnueNet,
        _: Mode<SIMD>,
    ) -> i32 {
        kernels::forward::<SIMD>(
            &self.persp[side.index()],
            &self.persp[side.flip().index()],
            &n.heads[out_bucket],
        )
    }
}

// Sum row maxima over *active* IDs. Even an all-i16::MIN input fits u32:
// at most 1 bias + 32 PSQ + 120 pairs + 256 edges per perspective.
// The triangle inequality holds independently in every lane.
type Bound = u32;
#[derive(Clone)]
pub(super) struct RowBounds {
    bias: Bound,
    psq: Box<[u16]>,
    pp: Box<[u16]>,
    threats: Box<[u8]>,
}
impl RowBounds {
    pub(super) fn new(n: &NnueNet) -> Self {
        let maximum = |row: &AlignedHidden| row.0.iter().map(|x| x.unsigned_abs()).max().unwrap();
        Self {
            bias: maximum(&n.bias).into(),
            psq: n.psq.iter().map(maximum).collect(),
            pp: n.pp.iter().map(maximum).collect(),
            threats: n
                .threats
                .iter()
                .map(|row| row.0.iter().map(|x| x.unsigned_abs()).max().unwrap())
                .collect(),
        }
    }
}

#[derive(Clone)]
struct Finny {
    bound: Bound,
    pieces: [u64; 12],
    h: AlignedHidden,
    net: u64,
}
impl Finny {
    #[inline(always)]
    fn refresh<const SIMD: bool>(&mut self, n: &NnueNet, pos: &CompactPos, v: Perspective) {
        let reset = self.net != n.id;
        if reset {
            self.net = n.id;
            self.pieces = [0; 12];
            self.bound = n.bounds.as_ref().map_or(0, |b| b.bias);
        }
        let mut sub = List::<u32, 32>::EMPTY;
        let mut add = List::<u32, 32>::EMPTY;
        for i in 0..12 {
            let changes = self.pieces[i] ^ pos.bb[i];
            let mut removed = changes & self.pieces[i];
            let mut added = changes & pos.bb[i];
            while removed != 0 {
                let id = v.psq(i, pop_lsb(&mut removed));
                sub.push(id as u32);
                if let Some(b) = &n.bounds {
                    self.bound -= u32::from(b.psq[id]);
                }
            }
            while added != 0 {
                let id = v.psq(i, pop_lsb(&mut added));
                add.push(id as u32);
                if let Some(b) = &n.bounds {
                    self.bound += u32::from(b.psq[id]);
                }
            }
        }
        self.pieces = pos.bb;
        let subs = Rows {
            psq: sub.slice(),
            ..Rows::default()
        };
        let adds = Rows {
            psq: add.slice(),
            ..Rows::default()
        };
        kernels::batch_update_i16::<SIMD>(&mut self.h, reset.then_some(&n.bias), n, subs, adds);
    }
}

struct PpThreatCache {
    bound: Bound,
    pos: Option<CompactPos>,
    h: AlignedHidden,
    net: u64,
}
impl PpThreatCache {
    #[inline(always)]
    fn refresh<const SIMD: bool>(
        &mut self,
        n: &NnueNet,
        pos: &CompactPos,
        v: Perspective,
        d: &mut Delta,
        rows: &mut [Ids; 2],
    ) {
        let [sub, add] = rows;
        sub.clear();
        add.clear();
        let prev = self
            .pos
            .as_ref()
            .filter(|old| self.net == n.id && Delta::dirty(old, pos).count_ones() <= 10);
        let reset = prev.is_none();
        if let Some(old) = prev {
            d.between(old, pos, Delta::dirty(old, pos));
            if d.dirty == 0 {
                return;
            }
            self.bound -= d.collect(old, v, 0, false, sub, n.bounds.as_ref());
            self.bound += d.collect(pos, v, 1, false, add, n.bounds.as_ref());
        } else {
            self.bound = 0;
            pos.pairs(v, pos.occ, |i| {
                add.pp.push(i as u32);
                if let Some(b) = &n.bounds {
                    self.bound += u32::from(b.pp[i]);
                }
            });
            pos.threats(v, |i| {
                add.threats.push(i as u32);
                if let Some(b) = &n.bounds {
                    self.bound += u32::from(b.threats[i]);
                }
            });
        }
        kernels::batch_update_i16::<SIMD>(
            &mut self.h,
            reset.then_some(&AlignedHidden::ZERO),
            n,
            sub.rows(),
            add.rows(),
        );
        self.net = n.id;
        self.pos = Some(*pos);
    }
}

const FINNY_COUNT: usize = 4 * NNUE_INPUT_BUCKETS;
const EMPTY: CompactPos = CompactPos {
    bb: [0; 12],
    mail: [12; 64],
    occ: 0,
};

pub struct NnueStack {
    accs: Box<[Accumulator]>,
    positions: Box<[CompactPos]>,
    computed_bits: Box<[u64]>,
    // Last computed ply preceding each 64-ply word. Skips empty words in O(1).
    prior: Box<[Option<usize>]>,
    last_mv: Box<[Move]>,
    finny: Box<[Finny]>,
    pp_threat: [PpThreatCache; 4],
    bounds: Box<[[Bound; 2]]>,
    ply: usize,
    net: u64,
    cpu: Cpu,
    scratch: Box<[[Ids; 2]; 2]>,
    delta: Box<Delta>,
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
            positions: vec![EMPTY; MAX_STACK_PLY].into_boxed_slice(),
            computed_bits: vec![0; MAX_STACK_PLY.div_ceil(64)].into_boxed_slice(),
            prior: vec![None; MAX_STACK_PLY.div_ceil(64)].into_boxed_slice(),
            last_mv: vec![Move::NONE; MAX_STACK_PLY].into_boxed_slice(),
            finny: vec![
                Finny {
                    bound: 0,
                    pieces: [0; 12],
                    h: AlignedHidden::ZERO,
                    net: 0
                };
                FINNY_COUNT
            ]
            .into_boxed_slice(),
            pp_threat: std::array::from_fn(|_| PpThreatCache {
                bound: 0,
                pos: None,
                h: AlignedHidden::ZERO,
                net: 0,
            }),
            bounds: vec![[0; 2]; MAX_STACK_PLY].into_boxed_slice(),
            net: 0,
            ply: 0,
            cpu: Cpu::detect(),
            delta: Box::new(Delta {
                dirty: 0,
                edges: [Edges::EMPTY, Edges::EMPTY],
            }),
            scratch: Box::new([[Ids::EMPTY, Ids::EMPTY], [Ids::EMPTY, Ids::EMPTY]]),
        }
    }
    #[cold]
    fn bind(&mut self, n: &NnueNet) {
        self.net = n.id;
        self.computed_bits.fill(0);
        self.prior.fill(None);
        for c in &mut self.finny {
            c.net = 0;
        }
        for c in &mut self.pp_threat {
            c.net = 0;
        }
    }
    pub fn refresh(&mut self, b: &Board, n: &NnueNet) {
        self.ply = 0;
        self.computed_bits.fill(0);
        self.prior.fill(None);
        if self.net != n.id {
            self.bind(n);
        }
        dispatch!(self.cpu,NnueStack::materialize,(s:&mut NnueStack=self,b:&Board=b,n:&NnueNet=n)->())
    }
    #[cold]
    fn grow(&mut self) {
        fn resize<T: Clone>(a: &mut Box<[T]>, len: usize, init: T) {
            let mut v = std::mem::take(a).into_vec();
            v.resize(len, init);
            *a = v.into_boxed_slice();
        }
        let len = self.accs.len() * 2;
        resize(&mut self.accs, len, Accumulator::zeroed());
        resize(&mut self.positions, len, EMPTY);
        resize(&mut self.last_mv, len, Move::NONE);
        resize(&mut self.computed_bits, len.div_ceil(64), 0);
        resize(&mut self.prior, len.div_ceil(64), None);
        resize(&mut self.bounds, len, [0; 2]);
    }
    #[inline(always)]
    fn nearest(&self, word: usize, mask: u64) -> Option<usize> {
        let bits = self.computed_bits[word] & mask;
        if bits != 0 {
            Some(word * 64 + 63 - bits.leading_zeros() as usize)
        } else {
            self.prior[word]
        }
    }
    #[inline]
    pub fn push_move(&mut self, _board: &Board, mv: Move, _net: &NnueNet) {
        self.ply += 1;
        if self.ply >= self.accs.len() {
            self.grow();
        }
        let word = self.ply / 64;
        if self.ply % 64 == 0 {
            self.prior[word] = self.nearest(word - 1, !0);
        }
        self.computed_bits[word] &= !(1u64 << (self.ply % 64));
        self.last_mv[self.ply] = mv;
    }
    #[inline]
    pub fn pop_move(&mut self) {
        self.ply = self.ply.saturating_sub(1);
    }
    #[cfg(test)]
    pub(super) fn cached(&self) -> bool {
        self.computed_bits[self.ply / 64] & (1 << (self.ply % 64)) != 0
    }
    #[cfg(test)]
    pub(super) fn verify_certificate(&self, board: &Board, net: &NnueNet) {
        if !CompactPos::new(board).standard_material() {
            assert!(!self.cached());
            return;
        }
        if let Some(b) = &net.bounds {
            let expected = dump_active_features(board, net).map(|f| {
                b.bias
                    + f.psq.iter().map(|&i| u32::from(b.psq[i])).sum::<u32>()
                    + f.pp.iter().map(|&i| u32::from(b.pp[i])).sum::<u32>()
                    + f.threats
                        .iter()
                        .map(|&i| u32::from(b.threats[i]))
                        .sum::<u32>()
            });
            assert_eq!(self.bounds[self.ply], expected, "{}", board.to_fen());
            assert_eq!(
                self.cached(),
                expected.iter().all(|&x| x <= i16::MAX as u32)
            );
        }
    }
    pub fn current(&self) -> &Accumulator {
        &self.accs[self.ply]
    }
    #[inline]
    pub fn evaluate(&mut self, b: &Board, n: &NnueNet) -> i32 {
        if self.net != n.id {
            self.bind(n);
        }
        dispatch!(self.cpu,NnueStack::infer,(s:&mut NnueStack=self,b:&Board=b,n:&NnueNet=n)->i32)
    }
    #[inline(always)]
    fn infer<const SIMD: bool>(&mut self, b: &Board, n: &NnueNet, _: Mode<SIMD>) -> i32 {
        self.materialize(b, n, Mode::<SIMD>);
        self.current()
            .forward_impl(b.side, output_bucket(b), n, Mode::<SIMD>)
    }
    #[inline(always)]
    fn materialize<const SIMD: bool>(&mut self, b: &Board, n: &NnueNet, _: Mode<SIMD>) {
        let ply = self.ply;
        let word = ply / 64;
        let bit = 1u64 << (ply % 64);
        if self.computed_bits[word] & bit != 0 && self.positions[ply].bb == b.pieces {
            return;
        }
        let parent = self.nearest(word, bit - 1);
        // Use the actual bitboard diff even for a single ply. A move hint
        // may be stale, and captures can replace an occupied square.
        let mut changes = 0;
        let pos = if let Some(i) = parent {
            let old = &self.positions[i];
            let mut next = CompactPos {
                bb: b.pieces,
                occ: b.occ_all,
                mail: old.mail,
            };
            changes = Delta::dirty(old, &next);
            let mut dirty = changes;
            while dirty != 0 {
                let sq = pop_lsb(&mut dirty) as usize;
                next.mail[sq] = b.mailbox[sq].map_or(12, |piece| piece.index12() as u8);
            }
            next
        } else {
            CompactPos::new(b)
        };
        if !pos.standard_material() || (n.wide && n.bounds.is_none()) {
            self.computed_bits[word] &= !bit;
            self.accs[ply].refresh_impl(b, n, Mode::<SIMD>);
            return;
        }
        let views = [pos.view(0, n), pos.view(1, n)];
        // Reuse index storage. Only the initialized prefixes are live.
        let rows = &mut *self.scratch;
        let mut incremental = [false; 2];
        if let Some(i) = parent {
            let old = &self.positions[i];
            let delta = &mut *self.delta;
            if i + 1 == ply {
                delta.for_step(old, &pos, self.last_mv[ply], changes)
            } else {
                delta.between(old, &pos, changes)
            };
            incremental = std::array::from_fn(|p| old.view(p, n) == views[p]);
            if incremental == [true, true] {
                let removed = delta.collect_both(old, views, 0, rows, n.bounds.as_ref());
                let added = delta.collect_both(&pos, views, 1, rows, n.bounds.as_ref());
                self.bounds[ply] =
                    std::array::from_fn(|p| self.bounds[i][p] - removed[p] + added[p]);
            } else if let Some(p) = incremental.iter().position(|&x| x) {
                let v = views[p];
                let [sub, add] = &mut rows[p];
                sub.clear();
                add.clear();
                let removed = delta.collect(old, v, 0, true, sub, n.bounds.as_ref());
                let added = delta.collect(&pos, v, 1, true, add, n.bounds.as_ref());
                self.bounds[ply][p] = self.bounds[i][p] - removed + added;
            }
        }
        let (parents, rest) = self.accs.split_at_mut(ply);
        for p in 0..2 {
            let v = views[p];
            let dst = &mut rest[0].persp[p];
            if incremental[p] {
                let i = parent.unwrap();
                let [sub, add] = &rows[p];
                kernels::batch_update_i16::<SIMD>(
                    dst,
                    Some(&parents[i].persp[p]),
                    n,
                    sub.rows(),
                    add.rows(),
                );
            } else {
                let pm = p * 2 + v.mirrored as usize;
                let idx = pm * NNUE_INPUT_BUCKETS + v.bucket;
                let psq = &mut self.finny[idx];
                let ppt = &mut self.pp_threat[pm];
                psq.refresh::<SIMD>(n, &pos, v);
                ppt.refresh::<SIMD>(n, &pos, v, &mut self.delta, &mut rows[p]);
                if n.bounds.is_some() {
                    self.bounds[ply][p] = psq.bound + ppt.bound;
                }
                kernels::merge::<SIMD>(dst, &psq.h, &ppt.h);
            }
        }
        // Finny entries are residues modulo 2^16, never clipped. Only a
        // certified final sum may be consumed or reused as a parent. A
        // clipped wide result would lose information on subsequent removes.
        if n.wide && self.bounds[ply].iter().any(|&x| x > i16::MAX as u32) {
            self.computed_bits[word] &= !bit;
            rest[0].refresh_impl(b, n, Mode::<SIMD>);
            return;
        }
        self.positions[ply] = pos;
        self.computed_bits[word] |= bit;
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn portable_dispatch_matches_scalar() {
    let cpu = Cpu::detect();
    let vnni = cpu.avx2 && is_x86_feature_detected!("avxvnni");
    println!("CPU AVX2={}, BMI1/BMI2/POPCNT={}, AVX-VNNI={vnni}", cpu.avx2, cpu.has_v3);
    let board = Board::startpos();
    let net = NnueNet::embedded();
    let reference = scalar_reference(&board, &net);
    let mut stack = NnueStack::new();
    for features in [cpu, Cpu { avx2: cpu.avx2, has_v3: false }, Cpu { avx2: false, has_v3: false }] {
        stack.cpu = features;
        stack.refresh(&board, &net);
        assert_eq!(stack.evaluate(&board, &net), reference);
    }
}

#[cfg(test)]
pub(super) fn scalar_reference(b: &Board, net: &NnueNet) -> i32 {
    static_impl(b, net, Mode::<false>)
}
