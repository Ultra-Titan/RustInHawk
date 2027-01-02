//! Phase-aware time management with soft/hard bounds, search-feedback scaling,
//! `go ponder` -> `ponderhit` handling, and lock-free worker abort checks.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::chess::bitboard::{Color, Move};
use crate::chess::board::Board;
use crate::search::{MATE_SCORE, MATE_THRESHOLD};

/// Default UCI `Move Overhead` in milliseconds to cover client, pipe and OS latency.
pub const DEFAULT_MOVE_OVERHEAD_MS: u64 = 20;

/// Power-of-two node mask for hot-path `Instant::now()` and atomic stop polling.
/// Maximum batch size is 2,048 nodes. Workers shorten it near a limit.
pub const NODE_CHECK_MASK: u64 = 2047;

/// Reserved beyond Move Overhead for polling jitter, helper join and output flush.
const DEFAULT_HARD_JITTER_MARGIN_MS: u64 = 3;

/// Maximum iterative deepening depth (64); search ply stack depth is `MAX_PLY = 128`.
const MAX_SEARCH_DEPTH: u8 = 64;

/// Sentinel stored in `SharedClock::hard_limit_ms` / `node_limit` when unbounded.
const UNBOUNDED: u64 = u64::MAX;

// Configuration and UCI `go` parameters.

/// Static tuning parameters for the time manager.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TimeManagerConfig {
    /// Configurable via UCI `option name Move Overhead type spin default 20 min 0 max 5000`.
    pub move_overhead_ms: u64,
    /// Extra safety buffer for Windows `Instant` / thread scheduling jitter.
    pub hard_jitter_margin_ms: u64,
}

impl Default for TimeManagerConfig {
    fn default() -> Self {
        Self {
            move_overhead_ms: DEFAULT_MOVE_OVERHEAD_MS,
            hard_jitter_margin_ms: DEFAULT_HARD_JITTER_MARGIN_MS,
        }
    }
}

/// Complete representation of UCI `go` search limits.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SearchLimits {
    pub wtime_ms: Option<u64>,
    pub btime_ms: Option<u64>,
    pub winc_ms: u64,
    pub binc_ms: u64,
    pub movestogo: Option<u32>,
    pub movetime_ms: Option<u64>,
    pub depth: Option<u8>,
    pub nodes: Option<u64>,
    pub mate: Option<u8>,
    pub infinite: bool,
    pub ponder: bool,
}

impl SearchLimits {
    #[inline]
    pub const fn infinite() -> Self {
        Self {
            wtime_ms: None,
            btime_ms: None,
            winc_ms: 0,
            binc_ms: 0,
            movestogo: None,
            movetime_ms: None,
            depth: None,
            nodes: None,
            infinite: true,
            ponder: false,
            mate: None,
        }
    }

    #[inline]
    pub const fn fixed_depth(depth: u8) -> Self {
        let clamped = if depth < 1 {
            1
        } else if depth > MAX_SEARCH_DEPTH {
            MAX_SEARCH_DEPTH
        } else {
            depth
        };
        Self {
            wtime_ms: None,
            btime_ms: None,
            winc_ms: 0,
            binc_ms: 0,
            movestogo: None,
            movetime_ms: None,
            depth: Some(clamped),
            nodes: None,
            infinite: false,
            ponder: false,
            mate: None,
        }
    }

    #[inline]
    pub const fn fixed_time_ms(ms: u64) -> Self {
        Self {
            wtime_ms: None,
            btime_ms: None,
            winc_ms: 0,
            binc_ms: 0,
            movestogo: None,
            movetime_ms: Some(ms),
            depth: None,
            nodes: None,
            infinite: false,
            ponder: false,
            mate: None,
        }
    }

    #[inline]
    pub const fn fixed_nodes(nodes: u64) -> Self {
        Self {
            wtime_ms: None,
            btime_ms: None,
            winc_ms: 0,
            binc_ms: 0,
            movestogo: None,
            movetime_ms: None,
            depth: None,
            nodes: Some(nodes),
            infinite: false,
            ponder: false,
            mate: None,
        }
    }

    #[inline]
    pub const fn clock(
        wtime_ms: u64,
        btime_ms: u64,
        winc_ms: u64,
        binc_ms: u64,
        movestogo: Option<u32>,
    ) -> Self {
        Self {
            wtime_ms: Some(wtime_ms),
            btime_ms: Some(btime_ms),
            winc_ms,
            binc_ms,
            movestogo,
            movetime_ms: None,
            depth: None,
            nodes: None,
            infinite: false,
            ponder: false,
            mate: None,
        }
    }

    /// Parses a full UCI `go ...` token slice (where `tokens[0] == "go"`).
    /// Rejects malformed limits before the implicit unlimited-search fallback.
    pub fn parse_uci_go(tokens: &[&str]) -> Result<Self, &'static str> {
        let mut limits = Self::default();
        let mut i = if tokens.first().copied() == Some("go") {
            1
        } else {
            0
        };

        while let Some(&key) = tokens.get(i) {
            i += 1;
            match key {
                "infinite" => limits.infinite = true,
                "ponder" => limits.ponder = true,
                "mate" | "depth" | "movestogo" | "nodes" | "movetime" | "wtime" | "btime"
                | "winc" | "binc" => {
                    let invalid = if key == "mate" {
                        "mate requires a positive move count"
                    } else {
                        "Invalid or missing numeric go limit"
                    };
                    // Client time margins can produce signed clock values. Other
                    // limits remain unsigned, including fixed movetime.
                    let token = *tokens.get(i).ok_or(invalid)?;
                    let clock = matches!(key, "wtime" | "btime" | "winc" | "binc");
                    if token.starts_with('+') || (!clock && token.starts_with('-')) {
                        return Err(invalid);
                    }
                    let value = token.parse::<i64>().map_err(|_| invalid)?.max(0) as u64;
                    i += 1;
                    match key {
                        "wtime" => limits.wtime_ms = Some(value),
                        "btime" => limits.btime_ms = Some(value),
                        "winc" => limits.winc_ms = value,
                        "binc" => limits.binc_ms = value,
                        "movetime" => limits.movetime_ms = Some(value),
                        "movestogo" if value == 0 => limits.movestogo = None,
                        _ if value == 0 => return Err(invalid),
                        "nodes" => limits.nodes = Some(value),
                        _ => {
                            let count = u32::try_from(value).map_err(|_| invalid)?;
                            match key {
                                "depth" => limits.depth = Some(count.min(MAX_SEARCH_DEPTH.into()) as u8),
                                "mate" => limits.mate = Some(count.min((MAX_SEARCH_DEPTH / 2).into()) as u8),
                                _ => limits.movestogo = Some(count),
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if !limits.infinite
            && limits.movetime_ms.is_none()
            && limits.wtime_ms.is_none()
            && limits.btime_ms.is_none()
            && limits.depth.is_none()
            && limits.nodes.is_none()
            && limits.mate.is_none()
        {
            limits.infinite = true;
        }

        Ok(limits)
    }

    #[inline]
    pub const fn is_clock_managed(&self) -> bool {
        !self.infinite
            && self.movetime_ms.is_none()
            && (self.wtime_ms.is_some() || self.btime_ms.is_some())
    }

    #[inline]
    pub const fn is_timed(&self) -> bool {
        !self.infinite && (self.movetime_ms.is_some() || self.is_clock_managed())
    }

    /// True if opening book probing is appropriate for this search request.
    #[inline]
    pub const fn allow_opening_book(&self) -> bool {
        !self.infinite
            && !self.ponder
            && self.depth.is_none()
            && self.nodes.is_none()
            && self.mate.is_none()
            && self.is_timed()
    }

    /// Computes effective maximum iterative deepening depth respecting `strength` (0..=100).
    #[inline]
    pub fn effective_max_depth(&self, strength: u8) -> u8 {
        if let Some(n) = self.mate {
            // A bounded selective search does not prove absence of a mate.
            return self
                .depth
                .unwrap_or(MAX_SEARCH_DEPTH)
                .min(n.saturating_mul(2).saturating_sub(1))
                .max(1);
        }
        if let Some(d) = self.depth {
            return d.clamp(1, MAX_SEARCH_DEPTH);
        }
        if strength >= 100 {
            MAX_SEARCH_DEPTH
        } else {
            (2 + (strength as u16 * 14 / 100)) as u8
        }
    }
}

// Position context and iteration feedback structures.

/// Lightweight root position metadata used to calibrate phase-aware allocations.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GameContext {
    pub side: Color,
    /// 0-based game ply (`0` = startpos White move 1, `1` = Black move 1, etc.).
    pub game_ply: u32,
    /// Optional total non-pawn, non-king pieces on the board (`0..=14` standard).
    pub non_pawn_pieces: Option<u8>,
    /// Number of legal moves at the root position.
    pub legal_moves: usize,
}

impl GameContext {
    /// Extracts `side`, `game_ply`, and non-pawn piece count directly from `Board`.
    pub fn from_board(board: &Board, legal_moves: usize) -> Self {
        let game_ply = (board.fullmove_number.saturating_sub(1) as u32)
            .saturating_mul(2)
            .saturating_add(u32::from(board.side == Color::Black));

        let non_pawn_bb = board.pieces[1]
            | board.pieces[2]
            | board.pieces[3]
            | board.pieces[4]
            | board.pieces[7]
            | board.pieces[8]
            | board.pieces[9]
            | board.pieces[10];

        Self {
            side: board.side,
            game_ply,
            non_pawn_pieces: Some(non_pawn_bb.count_ones() as u8),
            legal_moves,
        }
    }
}

/// Telemetry reported after each completed iterative deepening depth so `TimeManager`
/// can dynamically contract or extend `optimum_ms` within `[1, maximum_ms]`.
#[derive(Copy, Clone, Debug)]
pub struct DepthFeedback {
    /// Completed iterative deepening depth (`1..=64`).
    pub depth: u8,
    /// Best move returned by this depth.
    pub best_move: Move,
    /// Root score in centipawns from side-to-move's perspective (or mate score).
    pub score_cp: i32,
    /// Total root nodes searched across all root moves (cumulative or current iteration).
    pub total_nodes: u64,
    /// Nodes spent specifically on `best_move` at the root (same scope as `total_nodes`).
    pub best_move_nodes: u64,
    /// Number of legal moves at the root.
    pub legal_moves: usize,
    /// Number of aspiration fail-low/fail-high re-searches during this iteration (`0` if none).
    pub aspiration_researches: u8,
}

// Persistent cross-move state (reset on `ucinewgame`).

/// Lightweight cross-move memory persisted across moves of a game.
/// Enables `falling_eval` detection even on Depths 1-4 of the subsequent move.
#[derive(Copy, Clone, Debug)]
pub struct PersistentTimeState {
    pub prev_move_score: Option<i32>,
    /// Ratio `actual_elapsed_ms / base_optimum_ms` of the last completed timed move.
    pub prev_move_time_ratio: f64,
    pub moves_played: u32,
}

impl Default for PersistentTimeState {
    fn default() -> Self {
        Self::new()
    }
}

impl PersistentTimeState {
    pub const fn new() -> Self {
        Self {
            prev_move_score: None,
            prev_move_time_ratio: 1.0,
            moves_played: 0,
        }
    }

    /// Resets cross-move memory on UCI `ucinewgame` or new desktop game.
    pub fn reset(&mut self) {
        self.prev_move_score = None;
        self.prev_move_time_ratio = 1.0;
        self.moves_played = 0;
    }

    /// Records the final result of a completed move for the next move's calibration.
    pub fn record_move(&mut self, final_score: i32, elapsed_ms: u64, base_optimum_ms: u64) {
        if final_score.abs() < MATE_THRESHOLD {
            self.prev_move_score = Some(final_score);
        } else {
            self.prev_move_score = None;
        }
        if base_optimum_ms > 0 {
            self.prev_move_time_ratio =
                (elapsed_ms as f64 / base_optimum_ms as f64).clamp(0.1, 4.0);
        }
        self.moves_played = self.moves_played.saturating_add(1);
    }
}

// Shared clock and worker abort handle.

struct SharedClock {
    start_instant: Instant,
    stop_flag: Arc<AtomicBool>,
    pondering: Arc<AtomicBool>,
    hard_limit_ms: AtomicU64,
}

impl SharedClock {
    fn new(start_instant: Instant, stop_flag: Arc<AtomicBool>, pondering: Arc<AtomicBool>, hard_limit_ms: u64) -> Self {
        Self {
            start_instant,
            stop_flag,
            pondering,
            hard_limit_ms: AtomicU64::new(hard_limit_ms),
        }
    }

    #[inline(always)]
    fn elapsed_ms(&self) -> u64 {
        self.start_instant.elapsed().as_millis() as u64
    }

    /// Transitions a live pondering search into timed mode.
    /// Safe to invoke concurrently from the UCI input thread.
    fn on_ponderhit(&self) {
        self.pondering.store(false, Ordering::Release);
    }
}

/// Cheaply `Clone`-able, `Send + Sync`, zero-allocation handle passed into Lazy SMP
/// `Worker` threads for hot-path hard-limit enforcement.
#[derive(Clone)]
pub struct HardLimitHandle {
    shared: Arc<SharedClock>,
    node_limit: u64,
}

impl HardLimitHandle {
    // Search deadlines already reserve Move Overhead and teardown jitter.
    // Leave additional slack for a cold synchronous table read, including
    // during ponder where a hit can activate the deadline at any moment.
    pub(super) fn allows_tablebase_io(&self) -> bool {
        self.allows_tablebase_io_at(self.elapsed_ms())
    }

    fn allows_tablebase_io_at(&self, elapsed: u64) -> bool {
        const MIN_IO_BUDGET_MS: u64 = 100;
        let hard = self.shared.hard_limit_ms.load(Ordering::Relaxed);
        !self.is_stopped()
            && (hard == UNBOUNDED || hard.saturating_sub(elapsed) >= MIN_IO_BUDGET_MS)
    }

    #[inline]
    pub(super) fn poll_stride(&self, published: u64) -> u64 {
        self.poll_stride_at(published, self.shared.elapsed_ms())
    }

    #[inline]
    pub(super) fn poll_stride_at(&self, published: u64, elapsed: u64) -> u64 {
        if self.node_limit.saturating_sub(published) <= 65_536 {
            return 1;
        }
        let hard = self.shared.hard_limit_ms.load(Ordering::Relaxed);
        if hard == UNBOUNDED {
            return NODE_CHECK_MASK + 1;
        }
        // Bound the work between polls as the reserved teardown window approaches.
        match hard.saturating_sub(elapsed) {
            0..=2 => 16,
            3..=8 => 64,
            9..=32 => 256,
            _ => NODE_CHECK_MASK + 1,
        }
    }

    /// Hot-path search/qsearch abort check.
    ///
    /// Zero allocations, `#[inline(always)]`, and polls `Instant::now()` and
    /// external `stop_flag` only when `(nodes & NODE_CHECK_MASK) == 0`.
    #[inline(always)]
    pub fn check_hard_limit(&self, nodes: u64) -> bool {
        (nodes & NODE_CHECK_MASK) == 0 && self.check_hard_limit_unmasked(nodes)
    }

    /// Unmasked hard-limit check for callers that enforce their own local node polling
    /// cadence (e.g., `(local_nodes & NODE_CHECK_MASK) == 0` in Lazy SMP workers).
    /// Checks `node_limit` against summed `total_nodes`, `stop_flag` (`Acquire`), and
    /// `hard_limit_ms` without re-masking `total_nodes`.
    #[inline(always)]
    pub fn check_hard_limit_unmasked(&self, total_nodes: u64) -> bool {
        self.check_hard_limit_unmasked_at(total_nodes, self.shared.elapsed_ms())
    }

    /// Deterministic unmasked variant taking an explicit `elapsed_ms` (used for testing).
    #[inline(always)]
    pub fn check_hard_limit_unmasked_at(&self, total_nodes: u64, elapsed_ms: u64) -> bool {
        if self.shared.stop_flag.load(Ordering::Acquire) {
            return true;
        }

        if self.node_limit != UNBOUNDED && total_nodes >= self.node_limit {
            self.shared.stop_flag.store(true, Ordering::Release);
            return true;
        }
        if self.shared.pondering.load(Ordering::Acquire) {
            return false;
        }

        let hard_ms = self.shared.hard_limit_ms.load(Ordering::Relaxed);
        if hard_ms != UNBOUNDED && elapsed_ms >= hard_ms {
            self.shared.stop_flag.store(true, Ordering::Release);
            return true;
        }

        false
    }

    /// Deterministic variant taking an explicit `elapsed_ms` (used for testing).
    #[inline(always)]
    pub fn check_hard_limit_at(&self, nodes: u64, elapsed_ms: u64) -> bool {
        (nodes & NODE_CHECK_MASK) == 0 && self.check_hard_limit_unmasked_at(nodes, elapsed_ms)
    }

    #[inline(always)]
    pub fn is_pondering(&self) -> bool {
        self.shared.pondering.load(Ordering::Acquire)
    }

    #[inline(always)]
    pub fn is_stopped(&self) -> bool {
        self.shared.stop_flag.load(Ordering::Acquire)
    }

    #[inline(always)]
    pub fn elapsed_ms(&self) -> u64 {
        self.shared.elapsed_ms()
    }

    #[inline]
    pub fn on_ponderhit(&self) {
        self.shared.on_ponderhit();
    }
}

// Engine-level TimeController.

/// Engine-level coordinator holding persistent cross-move state, configurable
/// `Move Overhead`, and the active search clock for thread-safe `on_ponderhit()`.
pub struct TimeController {
    move_overhead_ms: AtomicU64,
    hard_jitter_margin_ms: AtomicU64,
    state: Mutex<PersistentTimeState>,
    setup_ms: AtomicU64,
    pondering: Arc<AtomicBool>,
}

impl Default for TimeController {
    fn default() -> Self {
        Self::new(TimeManagerConfig::default())
    }
}

impl TimeController {
    pub fn new(config: TimeManagerConfig) -> Self {
        Self {
            move_overhead_ms: AtomicU64::new(config.move_overhead_ms),
            hard_jitter_margin_ms: AtomicU64::new(config.hard_jitter_margin_ms),
            state: Mutex::new(PersistentTimeState::new()),
            setup_ms: AtomicU64::new(0),
            pondering: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn set_move_overhead_ms(&self, ms: u64) {
        self.move_overhead_ms
            .store(ms.min(5_000), Ordering::Relaxed);
    }

    pub fn move_overhead_ms(&self) -> u64 {
        self.move_overhead_ms.load(Ordering::Relaxed)
    }

    pub fn config(&self) -> TimeManagerConfig {
        TimeManagerConfig {
            move_overhead_ms: self.move_overhead_ms.load(Ordering::Relaxed),
            hard_jitter_margin_ms: self.hard_jitter_margin_ms.load(Ordering::Relaxed),
        }
    }

    pub(super) fn record_setup(&self, elapsed_ms: u64) {
        self.setup_ms.store(elapsed_ms, Ordering::Relaxed);
    }

    /// If another dispatch like the last one would spend the remaining
    /// reserve, respond on the input thread. Do not reuse a stale stall
    /// indefinitely: each skipped dispatch halves the estimate.
    pub(crate) fn dispatch_too_late(
        &self, limits: &SearchLimits, side: Color, elapsed_ms: u64,
    ) -> bool {
        if !limits.is_clock_managed() || limits.ponder {
            return false;
        }
        let remaining = match side {
            Color::White => limits.wtime_ms,
            Color::Black => limits.btime_ms,
        };
        let Some(remaining) = remaining else { return false };
        let cfg = self.config();
        let setup = self.setup_ms.load(Ordering::Relaxed);
        let reserve = cfg.move_overhead_ms.saturating_add(cfg.hard_jitter_margin_ms)
            .saturating_add(elapsed_ms).saturating_add(setup);
        if remaining <= reserve {
            self.setup_ms.store(setup / 2, Ordering::Relaxed);
            return true;
        }
        false
    }

    /// Resets cross-move state on UCI `ucinewgame`.
    pub fn reset(&self) {
        self.setup_ms.store(0, Ordering::Relaxed);
        if let Ok(mut st) = self.state.lock() {
            st.reset();
        }
    }

    /// Thread-safe UCI `ponderhit` handler. Seamlessly transitions the currently
    /// running pondering search into timed mode.
    pub fn on_ponderhit(&self) {
        self.pondering.store(false, Ordering::Release);
    }

    /// Initializes a per-search `TimeManager` and registers its shared clock for
    /// live `ponderhit` signaling.
    pub fn start_search(
        &self,
        limits: SearchLimits,
        ctx: GameContext,
        stop_flag: Arc<AtomicBool>,
    ) -> TimeManager {
        self.start_search_at(limits, ctx, stop_flag, Instant::now())
    }

    pub(super) fn start_search_at(
        &self, limits: SearchLimits, ctx: GameContext, stop_flag: Arc<AtomicBool>, received: Instant,
    ) -> TimeManager {
        let snapshot = self
            .state
            .lock()
            .map(|s| *s)
            .unwrap_or_else(|_| PersistentTimeState::new());
        self.pondering.store(limits.ponder, Ordering::Release);
        TimeManager::with_ponder_signal(
            received,
            limits,
            ctx,
            self.config(),
            &snapshot,
            stop_flag,
            Arc::clone(&self.pondering),
        )
    }

    /// Commits final search telemetry into cross-move persistent state.
    pub fn finish_search(&self, tm: &TimeManager, final_score: i32) {
        if tm.is_clock_managed() && !tm.is_pondering() {
            if let Ok(mut st) = self.state.lock() {
                tm.commit_to_state(&mut st, final_score);
            }
        }
    }
}

// Per-search TimeManager.

/// Active per-search time manager governing soft (`optimum_ms`) and hard (`maximum_ms`)
/// bounds, phase-aware scaling, search-feedback adaptation, opponent time-trouble
/// exploitation, and `ponder` -> `ponderhit` transitions.
pub struct TimeManager {
    limits: SearchLimits,
    shared: Arc<SharedClock>,
    node_limit: u64,

    // Mode classification
    is_clock_managed: bool,
    is_fixed_movetime: bool,

    // Clock snapshot for opponent time-trouble exploitation
    our_time_ms: u64,
    opp_time_ms: u64,
    opp_inc_ms: u64,

    // Two-tier bounds
    base_optimum_ms: u64,
    current_optimum_ms: u64,
    maximum_ms: u64,
    emergency_depth_cap: Option<u8>,

    // Cross-move & per-iteration feedback tracking
    prev_move_score: Option<i32>,
    prev_iter_score: Option<i32>,
    last_best_move: Move,
    best_move_stability: u32,
    best_move_changes: f64,
    last_opp_boost_applied: bool,
}

impl TimeManager {
    /// Constructs a calibrated `TimeManager` for a single search.
    pub fn new(
        limits: SearchLimits,
        ctx: GameContext,
        config: TimeManagerConfig,
        prev_state: &PersistentTimeState,
        stop_flag: Arc<AtomicBool>,
    ) -> Self {
        Self::with_ponder_signal(
            Instant::now(),
            limits,
            ctx,
            config,
            prev_state,
            stop_flag,
            Arc::new(AtomicBool::new(limits.ponder)),
        )
    }

    fn with_ponder_signal(
        received: Instant,
        limits: SearchLimits,
        ctx: GameContext,
        config: TimeManagerConfig,
        prev_state: &PersistentTimeState,
        stop_flag: Arc<AtomicBool>,
        pondering: Arc<AtomicBool>,
    ) -> Self {
        let node_limit = limits.nodes.unwrap_or(UNBOUNDED);
        let is_clock_managed = limits.is_clock_managed();
        let is_fixed_movetime = !limits.infinite && limits.movetime_ms.is_some();

        let (our_time_ms, our_inc_ms, opp_time_ms, opp_inc_ms) = match ctx.side {
            Color::White => (
                limits.wtime_ms.unwrap_or(0),
                limits.winc_ms,
                limits.btime_ms.unwrap_or(u64::MAX),
                limits.binc_ms,
            ),
            Color::Black => (
                limits.btime_ms.unwrap_or(0),
                limits.binc_ms,
                limits.wtime_ms.unwrap_or(u64::MAX),
                limits.winc_ms,
            ),
        };

        let (base_optimum_ms, maximum_ms, hard_limit_ms) = if limits.infinite {
            (UNBOUNDED, UNBOUNDED, UNBOUNDED)
        } else if let Some(mt) = limits.movetime_ms {
            let eff_overhead = config.move_overhead_ms.min(mt / 2);
            let eff_jitter = config.hard_jitter_margin_ms.min(mt / 4);
            let hard = mt
                .saturating_sub(eff_overhead)
                .saturating_sub(eff_jitter)
                .max(1);
            if ctx.legal_moves == 1 && !limits.ponder {
                (1, hard.min(20).max(1), hard.min(20).max(1))
            } else {
                (hard, hard, hard)
            }
        } else if is_clock_managed {
            let (opt, max) = calibrate_clock_bounds(
                our_time_ms,
                our_inc_ms,
                limits.movestogo,
                ctx,
                config,
                prev_state,
            );
            if ctx.legal_moves == 1 && !limits.ponder {
                let single_max = max.min(20).max(1);
                (1, single_max, single_max)
            } else {
                (opt, max, max)
            }
        } else {
            // Fixed depth or fixed nodes without time constraint
            (UNBOUNDED, UNBOUNDED, UNBOUNDED)
        };

        let total_overhead = config
            .move_overhead_ms
            .saturating_add(config.hard_jitter_margin_ms);
        let emergency_depth_cap =
            if is_clock_managed && !limits.ponder && limits.depth.is_none() {
                if our_time_ms <= total_overhead {
                    Some(1)
                } else if our_inc_ms == 0 && limits.movestogo.is_none() {
                    if our_time_ms <= total_overhead.saturating_add(15) {
                        Some(1)
                    } else if our_time_ms <= total_overhead.saturating_add(45) {
                        Some(2)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

        let shared = Arc::new(SharedClock::new(received, stop_flag, pondering, hard_limit_ms));

        Self {
            limits,
            shared,
            node_limit,
            is_clock_managed,
            is_fixed_movetime,
            our_time_ms,
            opp_time_ms,
            opp_inc_ms,
            base_optimum_ms,
            current_optimum_ms: base_optimum_ms,
            maximum_ms,
            emergency_depth_cap,
            prev_move_score: prev_state.prev_move_score,
            prev_iter_score: None,
            last_best_move: Move::NONE,
            best_move_stability: 0,
            best_move_changes: 0.0,
            last_opp_boost_applied: false,
        }
    }

    /// Returns a cheaply cloneable hot-path handle for Lazy SMP worker threads.
    #[inline]
    pub fn hard_handle(&self) -> HardLimitHandle {
        HardLimitHandle {
            shared: Arc::clone(&self.shared),
            node_limit: self.node_limit,
        }
    }

    /// Hot-path hard limit check for the main search thread.
    #[inline(always)]
    pub fn check_hard_limit(&self, nodes: u64) -> bool {
        self.hard_handle().check_hard_limit(nodes)
    }

    /// Deterministic hard-limit check with caller-supplied `elapsed_ms`.
    #[inline(always)]
    pub fn check_hard_limit_at(&self, nodes: u64, elapsed_ms: u64) -> bool {
        self.hard_handle().check_hard_limit_at(nodes, elapsed_ms)
    }

    /// Transitions this search out of `ponder` mode into live timed mode.
    /// Already-elapsed ponder time is preserved in `elapsed_ms()`, so RustInHawk stops
    /// immediately if `optimum_ms` has already been met or continues cleanly up to bounds.
    #[inline]
    pub fn on_ponderhit(&self) {
        self.shared.on_ponderhit();
    }

    #[inline(always)]
    pub fn is_pondering(&self) -> bool {
        self.shared.pondering.load(Ordering::Acquire)
    }

    #[inline(always)]
    pub fn is_clock_managed(&self) -> bool {
        self.is_clock_managed
    }

    #[inline(always)]
    pub fn is_timed(&self) -> bool {
        self.is_clock_managed || self.is_fixed_movetime
    }

    #[inline(always)]
    pub fn base_optimum_ms(&self) -> u64 {
        self.base_optimum_ms
    }

    #[inline(always)]
    pub fn optimum_ms(&self) -> u64 {
        self.current_optimum_ms
    }

    #[inline(always)]
    pub fn maximum_ms(&self) -> u64 {
        self.maximum_ms
    }

    #[inline(always)]
    pub fn elapsed_ms(&self) -> u64 {
        self.shared.elapsed_ms()
    }

    #[inline(always)]
    pub fn best_move_stability(&self) -> u32 {
        self.best_move_stability
    }

    #[inline(always)]
    pub fn opp_time_trouble_boost_active(&self) -> bool {
        self.last_opp_boost_applied
    }

    #[inline]
    pub fn max_depth(&self, strength: u8) -> u8 {
        let base = self.limits.effective_max_depth(strength);
        match self.emergency_depth_cap {
            Some(cap) => base.min(cap),
            None => base,
        }
    }

    // Centipawn feedback thresholds for calibrated Layout 4 scores.
    const CALM_DROP: i32 = 24;
    const JUMP_THRESHOLD: i32 = 64;

    /// Soft-bound evaluation called **only** between completed iterative deepening depths.
    /// Dynamically adapts `optimum_ms` from root node distribution (`nodesTm`), stability,
    /// `falling_eval`, volatility, and opponent time-trouble exploitation.
    pub fn should_stop_soft(&mut self, feedback: &DepthFeedback) -> bool {
        let elapsed = self.shared.elapsed_ms();
        self.should_stop_soft_at(feedback, elapsed)
    }

    /// Deterministic soft-bound decision taking an explicit `elapsed_ms`.
    pub fn should_stop_soft_at(&mut self, feedback: &DepthFeedback, elapsed_ms: u64) -> bool {
        // 1. Always update move-stability & eval-trend state (even during pondering so
        //    state is warm the instant `ponderhit` arrives).
        let changed =
            !self.last_best_move.is_none() && feedback.best_move != self.last_best_move;
        if changed {
            self.best_move_stability = 0;
        } else if !feedback.best_move.is_none() {
            self.best_move_stability = self.best_move_stability.saturating_add(1);
        }
        self.best_move_changes = self.best_move_changes * 0.52 + if changed { 1.0 } else { 0.0 };
        self.last_best_move = feedback.best_move;

        let prev_iter = self.prev_iter_score;
        self.prev_iter_score = Some(feedback.score_cp);

        // Compute dynamic `optimum_ms` for clock-managed searches
        let (best_move_fraction, iter_drop, move_drop) =
            self.update_dynamic_optimum(feedback, prev_iter);

        // 2. External stop signal always halts immediately (including while pondering).
        if self.shared.stop_flag.load(Ordering::Relaxed) {
            return true;
        }

        // Pondering suppresses clock limits, never explicit work budgets.
        if self.node_limit != UNBOUNDED && feedback.total_nodes >= self.node_limit {
            return true;
        }
        if self.shared.pondering.load(Ordering::Acquire) {
            return false;
        }

        // 5. Infinite analysis or pure FixedDepth mode never stops early on time.
        if self.limits.infinite || (!self.is_clock_managed && !self.is_fixed_movetime) {
            return false;
        }

        // 6. Single legal move instant exit (once Depth 1 completes).
        if feedback.legal_moves == 1 && feedback.depth >= 1 {
            return true;
        }

        // 7. Proven forced mate early exit (depth exceeds mate distance + 2 safety plies).
        if feedback.score_cp.abs() >= MATE_THRESHOLD {
            let mate_plies = (MATE_SCORE - feedback.score_cp.abs()).max(1);
            if feedback.depth as i32 >= mate_plies + 2 {
                return true;
            }
        }

        // 8. Fixed `movetime`: stop only once target time is met (or hard bound reached).
        if self.is_fixed_movetime {
            return elapsed_ms >= self.current_optimum_ms;
        }

        // 9. Easy-move early exit on high stability + high `nodesTm` dominance + calm eval.
        if feedback.depth >= 7
            && self.best_move_stability >= 5
            && best_move_fraction >= 0.88
            && iter_drop <= Self::CALM_DROP
            && move_drop <= 40
        {
            let easy_target = (self.base_optimum_ms.saturating_mul(35) / 100).max(1);
            if elapsed_ms >= easy_target {
                return true;
            }
        }

        // 10. Standard soft bound check.
        elapsed_ms >= self.current_optimum_ms
    }

    /// Commits final search telemetry into cross-move `PersistentTimeState`.
    pub fn commit_to_state(&self, state: &mut PersistentTimeState, final_score: i32) {
        if self.is_clock_managed && self.base_optimum_ms != UNBOUNDED {
            state.record_move(final_score, self.elapsed_ms(), self.base_optimum_ms);
        }
    }

    /// Recomputes `current_optimum_ms` from `DepthFeedback` and returns
    /// `(best_move_fraction, iter_drop_cp, move_drop_cp)`.
    fn update_dynamic_optimum(
        &mut self,
        feedback: &DepthFeedback,
        prev_iter_score: Option<i32>,
    ) -> (f64, i32, i32) {
        let best_move_fraction = if feedback.total_nodes > 0 {
            (feedback.best_move_nodes.min(feedback.total_nodes) as f64)
                / (feedback.total_nodes as f64)
        } else {
            0.65
        };

        let iter_drop = match prev_iter_score {
            Some(prev) if prev.abs() < MATE_THRESHOLD && feedback.score_cp.abs() < MATE_THRESHOLD => {
                (prev - feedback.score_cp).max(0)
            }
            _ => 0,
        };

        let move_drop = match self.prev_move_score {
            Some(prev) if prev.abs() < MATE_THRESHOLD && feedback.score_cp.abs() < MATE_THRESHOLD => {
                (prev - feedback.score_cp).max(0)
            }
            _ => 0,
        };

        let iter_jump = match prev_iter_score {
            Some(prev) if prev.abs() < MATE_THRESHOLD && feedback.score_cp.abs() < MATE_THRESHOLD => {
                (feedback.score_cp - prev).max(0)
            }
            _ => 0,
        };

        if !self.is_clock_managed || self.base_optimum_ms == UNBOUNDED {
            self.last_opp_boost_applied = false;
            return (best_move_fraction, iter_drop, move_drop);
        }

        // (a) Root node distribution (`nodesTm`): active once depth >= 4 has meaningful tree volume.
        let nodes_tm = if feedback.depth >= 4 && feedback.total_nodes > 0 {
            if best_move_fraction >= 0.85 {
                // Dominant best move (>85% of root nodes): sharply contract optimum_ms.
                let excess = (best_move_fraction - 0.85) / 0.15;
                (0.72 - 0.24 * excess).clamp(0.45, 0.72)
            } else {
                // Contested root: neutral around 0.65, stretches smoothly up to 1.65.
                (1.0 + (0.65 - best_move_fraction) * 1.40).clamp(0.72, 1.65)
            }
        } else {
            1.0
        };

        // (b) Best-move stability & instability stretch.
        let stability_factor = if self.best_move_changes > 0.08 {
            (1.0 + 0.45 * self.best_move_changes).clamp(1.0, 1.85)
        } else if feedback.depth >= 5 && self.best_move_stability >= 4 {
            let extra = (self.best_move_stability - 4).min(8) as f64;
            (0.96 - 0.02 * extra).clamp(0.80, 0.96)
        } else {
            1.0
        };

        // (c) Falling evaluation (`falling_eval`) & score volatility.
        // Uses both previous depth AND cross-move `prev_move_score` (active even on Depths 1-4).
        let eff_drop = (iter_drop as f64 + 0.55 * (move_drop as f64)).min(320.0);
        let falling_eval_factor = if eff_drop > f64::from(Self::CALM_DROP) {
            (1.0 + (eff_drop - f64::from(Self::CALM_DROP)) / 224.0).clamp(1.0, 1.80)
        } else if iter_jump > Self::JUMP_THRESHOLD {
            // Sudden upward tactical jump: spend slightly more to confirm it isn't a mirage.
            (1.0 + f64::from(iter_jump - Self::JUMP_THRESHOLD) / 480.0).clamp(1.0, 1.25)
        } else if iter_drop == 0 && move_drop == 0 && self.best_move_stability >= 3 {
            0.95
        } else {
            1.0
        };

        let research_factor =
            1.0 + (feedback.aspiration_researches.min(4) as f64) * 0.08;

        // (d) Opponent time-trouble exploitation:
        // Bounded 1.20x-1.30x boost when opponent is under acute pressure (<5s, <=500ms inc),
        // RustInHawk holds a >3x clock lead, and position is non-trivial.
        let opp_trouble_factor = if self.opp_time_ms < 5_000
            && self.opp_inc_ms <= 500
            && self.our_time_ms > self.opp_time_ms.saturating_mul(3)
            && feedback.legal_moves > 1
            && feedback.score_cp.abs() < 800
        {
            self.last_opp_boost_applied = true;
            let severity = (5_000u64.saturating_sub(self.opp_time_ms) as f64) / 5_000.0;
            1.20 + 0.10 * severity
        } else {
            self.last_opp_boost_applied = false;
            1.0
        };

        let combined_scale = (nodes_tm
            * stability_factor
            * falling_eval_factor
            * research_factor
            * opp_trouble_factor)
            .clamp(0.35, 2.60);

        let scaled = ((self.base_optimum_ms as f64) * combined_scale).round() as u64;
        self.current_optimum_ms = scaled.clamp(1, self.maximum_ms);

        (best_move_fraction, iter_drop, move_drop)
    }
}

// Time-control and game-phase calibration helpers.

/// Smooth deterministic game-phase multiplier based on `game_ply` and optional
/// non-pawn piece count:
/// - Conserves clock right out of `book.bin` (`ply < 20`),
/// - Peaks during critical structural middlegame transitions (`ply ~20..65`),
/// - Stays disciplined in long technical endgames (`ply > 70`).
fn game_phase_multiplier(game_ply: u32, non_pawn_pieces: Option<u8>) -> f64 {
    let ply = game_ply as f64;

    let opening_ramp = if ply < 20.0 {
        0.72 + 0.28 * (ply / 20.0)
    } else {
        1.0
    };

    let mg_bump = 0.18 * (-((ply - 40.0) / 20.0).powi(2)).exp();

    let eg_taper = if ply > 70.0 {
        let excess = ((ply - 70.0) / 60.0).min(1.0);
        1.0 - 0.22 * excess
    } else {
        1.0
    };

    let mut mult = opening_ramp * (1.0 + mg_bump) * eg_taper;

    if let Some(np) = non_pawn_pieces {
        let piece_adj = match np {
            0..=2 => 0.88,
            3..=4 => 0.93,
            5..=7 => 1.00,
            8..=12 => 1.04,
            _ => 0.98,
        };
        mult *= piece_adj;
    }

    mult.clamp(0.62, 1.25)
}

/// Computes `(base_optimum_ms, maximum_ms)` for cyclic, Fischer increment,
/// sudden death, and emergency ultra-low-time regimes using saturating arithmetic.
fn calibrate_clock_bounds(
    our_time_ms: u64,
    our_inc_ms: u64,
    movestogo: Option<u32>,
    ctx: GameContext,
    config: TimeManagerConfig,
    prev_state: &PersistentTimeState,
) -> (u64, u64) {
    // 1. Emergency ultra-low time survival (`our_time_ms < 200 ms`).
    let total_overhead = config
        .move_overhead_ms
        .saturating_add(config.hard_jitter_margin_ms);

    if our_time_ms <= total_overhead {
        // Clamp to 1 ms bounds without underflow.
        return (1, 1);
    }

    let safe_remaining = our_time_ms.saturating_sub(total_overhead);

    if our_time_ms < 200 {
        if movestogo == Some(1) {
            let hard_cap = (safe_remaining.saturating_mul(70) / 100).max(1);
            let inc_bonus = (our_inc_ms / 4).min(hard_cap.saturating_sub(1));
            let opt = ((safe_remaining / 10).saturating_add(inc_bonus)).clamp(1, hard_cap);
            return (opt, hard_cap);
        } else if our_inc_ms == 0 && movestogo.is_none() {
            // Strict sudden-death survival: pace tightly so 20-30+ endgame moves can finish cleanly.
            let hard_cap = (safe_remaining / 6).max(1);
            let opt = (safe_remaining / 25).clamp(1, hard_cap);
            return (opt, hard_cap);
        } else {
            let hard_cap = (safe_remaining.saturating_mul(35) / 100).max(1);
            let inc_bonus = (our_inc_ms / 4).min(hard_cap.saturating_sub(1));
            let opt = ((safe_remaining / 10).saturating_add(inc_bonus)).clamp(1, hard_cap);
            return (opt, hard_cap);
        }
    }

    // Subtle cross-move pacing adjustment from previous move's actual-vs-optimum ratio.
    let pacing_mult = if prev_state.moves_played > 0 {
        if prev_state.prev_move_time_ratio < 0.65 {
            1.04
        } else if prev_state.prev_move_time_ratio > 1.75 {
            0.95
        } else {
            1.0
        }
    } else {
        1.0
    };

    let phase_mult = game_phase_multiplier(ctx.game_ply, ctx.non_pawn_pieces);

    // 2. Cyclic tournament controls (`40/15`, `40/5`, `40/2`, `40/1`, etc.).
    if let Some(raw_mtg) = movestogo {
        let mtg_u32 = raw_mtg.clamp(1, 50);

        if mtg_u32 == 1 {
            // Final move before clock reset: invest aggressively while guaranteeing anti-flag safety.
            let extra_reserve = (safe_remaining / 10)
                .clamp(15, 250)
                .min(safe_remaining.saturating_sub(1));
            let hard_ceiling = safe_remaining.saturating_sub(extra_reserve).max(1);
            let max_ms = ((safe_remaining as f64 * 0.80).round() as u64)
                .min(hard_ceiling)
                .max(1);
            let opt_ms = ((safe_remaining as f64 * 0.60).round() as u64)
                .clamp(1, max_ms);
            return (opt_ms, max_ms);
        }

        let mtg = mtg_u32 as f64;
        let cycle_pool = safe_remaining as f64 + (our_inc_ms as f64) * (mtg - 1.0);
        // Smooth monotonic denominator: invests progressively more as mtg -> 5..2.
        let denom = mtg + 0.55 * (mtg - 1.0).sqrt();
        let raw_share = cycle_pool / denom;

        // Dampen phase_mult when very close to cycle reset so surplus time is never wasted.
        let eff_phase = if mtg_u32 <= 3 {
            1.0 + (phase_mult - 1.0) * 0.25
        } else {
            phase_mult
        };

        let opt_cap_frac = (0.62 / (mtg - 0.5).powf(0.45)).clamp(0.05, 0.52);
        let opt_f = (raw_share * eff_phase * pacing_mult)
            .min(safe_remaining as f64 * opt_cap_frac);

        // Hard bound ratio smoothly tightens from ~4.0x at mtg=40 down to ~1.66x at mtg=2.
        let max_ratio = 1.60 + 2.40 * ((mtg - 1.0) / 39.0).min(1.0);
        let max_cap_frac = (0.82 / mtg.powf(0.42)).clamp(0.16, 0.65);
        let max_f = (opt_f * max_ratio).min(safe_remaining as f64 * max_cap_frac);

        let max_ms = (max_f.round() as u64).clamp(1, safe_remaining);
        let opt_ms = (opt_f.round() as u64).clamp(1, max_ms);
        return (opt_ms, max_ms);
    }

    // 3. Fischer increment (`15+0.15`, `3+1`, `120+1`, `10+0.1`).
    if our_inc_ms > 0 {
        let ply = ctx.game_ply as f64;
        // Horizon starts ~32 in opening, dips to ~27 in middlegame, stabilizes ~28 in endgame.
        let horizon = (30.5 - 3.5 * (-((ply - 40.0) / 24.0).powi(2)).exp()).clamp(25.0, 34.0);
        let base_opt = (safe_remaining as f64) / horizon + (our_inc_ms as f64) * 0.80;
        let opt_f = base_opt * phase_mult * pacing_mult;

        // Cap hard bound conservatively when rich on clock, relaxing only when living on increment.
        let max_cap_frac = if safe_remaining > our_inc_ms.saturating_mul(6) {
            0.35
        } else {
            0.72
        };
        let max_f = (opt_f * 4.20).min(safe_remaining as f64 * max_cap_frac);

        let max_ms = (max_f.round() as u64).clamp(1, safe_remaining);
        let opt_ms = (opt_f.round() as u64).clamp(1, max_ms);
        return (opt_ms, max_ms);
    }

    // 4. Sudden death (`inc == 0`, `movestogo == None`).
    let ply = ctx.game_ply as f64;
    // Self-preserving horizon curve: stays high (>= 38..44) so 70+ move endgames never flag.
    let horizon = if ply <= 60.0 {
        43.0 - 5.0 * (-((ply - 38.0) / 22.0).powi(2)).exp()
    } else {
        (39.0 + ((ply - 60.0) / 14.0).min(6.0)).min(45.0)
    };

    let base_opt = (safe_remaining as f64) / horizon;
    let opt_f = base_opt * phase_mult * pacing_mult;
    let max_f = (opt_f * 3.40).min(safe_remaining as f64 * 0.18);

    let max_ms = (max_f.round() as u64).clamp(1, safe_remaining);
    let opt_ms = (opt_f.round() as u64).clamp(1, max_ms);
    (opt_ms, max_ms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chess::bitboard::{FLAG_QUIET, str_to_sq};

    fn dummy_move(from: &str, to: &str) -> Move {
        Move::new(
            str_to_sq(from).unwrap(),
            str_to_sq(to).unwrap(),
            FLAG_QUIET,
        )
    }

    fn midgame_ctx() -> GameContext {
        GameContext {
            side: Color::White,
            game_ply: 30,
            non_pawn_pieces: Some(10),
            legal_moves: 30,
        }
    }

    fn make_tm(limits: SearchLimits, ctx: GameContext) -> TimeManager {
        TimeManager::new(
            limits,
            ctx,
            TimeManagerConfig::default(),
            &PersistentTimeState::new(),
            Arc::new(AtomicBool::new(false)),
        )
    }

    #[test]
    fn tablebase_budget_tracks_remaining_hard_time() {
        for limits in [SearchLimits::fixed_depth(8), SearchLimits::fixed_nodes(500),
                       SearchLimits::infinite()] {
            let h = make_tm(limits, midgame_ctx()).hard_handle();
            assert!(h.allows_tablebase_io_at(1_000_000));
            h.shared.stop_flag.store(true, Ordering::Release);
            assert!(!h.allows_tablebase_io_at(0));
        }
        for ms in [20, 100] {
            let h = make_tm(SearchLimits::fixed_time_ms(ms), midgame_ctx()).hard_handle();
            assert!(!h.allows_tablebase_io_at(0));
            assert!(!h.is_stopped());
        }
        for ms in [50, 120_000] {
            let limits = SearchLimits { wtime_ms: Some(ms), btime_ms: Some(ms),
                infinite: false, ..SearchLimits::infinite() };
            let tm = make_tm(limits, midgame_ctx());
            let h = tm.hard_handle();
            assert_eq!(h.allows_tablebase_io_at(0), ms == 120_000);
            if ms == 120_000 {
                assert!(h.allows_tablebase_io_at(tm.maximum_ms() - 100));
                assert!(!h.allows_tablebase_io_at(tm.maximum_ms() - 99));
            }
        }
    }

    // Cyclic controls scaling at mtg = 40, 10, 3, 1.
    #[test]
    fn test_cyclic_tournament_controls_scaling() {
        let controls_ms = [
            ("40/15", 900_000u64),
            ("40/5", 300_000u64),
            ("40/2", 120_000u64),
            ("40/1", 60_000u64),
        ];
        let ctx = midgame_ctx();
        let overhead = TimeManagerConfig::default().move_overhead_ms
            + TimeManagerConfig::default().hard_jitter_margin_ms;

        for (label, rem_ms) in controls_ms {
            let tm40 = make_tm(SearchLimits::clock(rem_ms, rem_ms, 0, 0, Some(40)), ctx);
            let tm10 = make_tm(SearchLimits::clock(rem_ms, rem_ms, 0, 0, Some(10)), ctx);
            let tm3 = make_tm(SearchLimits::clock(rem_ms, rem_ms, 0, 0, Some(3)), ctx);
            let tm1 = make_tm(SearchLimits::clock(rem_ms, rem_ms, 0, 0, Some(1)), ctx);

            // Strictly increasing optimum allocation as movestogo drops toward reset
            assert!(
                tm40.optimum_ms() < tm10.optimum_ms()
                    && tm10.optimum_ms() < tm3.optimum_ms()
                    && tm3.optimum_ms() < tm1.optimum_ms(),
                "{}: expected monotonic optimum scaling: 40={}, 10={}, 3={}, 1={}",
                label,
                tm40.optimum_ms(),
                tm10.optimum_ms(),
                tm3.optimum_ms(),
                tm1.optimum_ms()
            );

            // Strictly increasing hard cap as movestogo drops toward reset
            assert!(
                tm40.maximum_ms() < tm10.maximum_ms()
                    && tm10.maximum_ms() < tm3.maximum_ms()
                    && tm3.maximum_ms() < tm1.maximum_ms(),
                "{}: expected monotonic maximum scaling: 40={}, 10={}, 3={}, 1={}",
                label,
                tm40.maximum_ms(),
                tm10.maximum_ms(),
                tm3.maximum_ms(),
                tm1.maximum_ms()
            );

            // At mtg == 1, invest aggressively (>= 50% opt) while guaranteeing anti-flag safety (<= 82% max)
            let safe_rem = rem_ms - overhead;
            assert!(
                tm1.optimum_ms() >= safe_rem / 2,
                "{}: mtg=1 should aggressively invest leftover time (opt={}, safe={})",
                label,
                tm1.optimum_ms(),
                safe_rem
            );
            assert!(
                tm1.maximum_ms() <= (safe_rem * 82) / 100 && tm1.maximum_ms() < rem_ms - overhead,
                "{}: mtg=1 must keep strict anti-flag safety buffer (max={}, rem={})",
                label,
                tm1.maximum_ms(),
                rem_ms
            );

            // All bounds maintain optimum <= maximum < rem_ms - overhead
            for tm in [&tm40, &tm10, &tm3, &tm1] {
                assert!(tm.optimum_ms() >= 1 && tm.optimum_ms() <= tm.maximum_ms());
                assert!(tm.maximum_ms() < rem_ms - 20);
            }
        }
    }

    // Fischer increment vs. sudden death bounds.
    #[test]
    fn test_fischer_increment_vs_sudden_death_bounds() {
        let ctx = midgame_ctx();

        let fischer_15_015 = make_tm(SearchLimits::clock(15_000, 15_000, 150, 150, None), ctx);
        let fischer_120_1 = make_tm(SearchLimits::clock(120_000, 120_000, 1_000, 1_000, None), ctx);
        let sd_1_0 = make_tm(SearchLimits::clock(60_000, 60_000, 0, 0, None), ctx);

        // Fischer incorporates increment and allocates a larger fraction of clock than sudden death
        let frac_15_015 = fischer_15_015.optimum_ms() as f64 / 15_000.0;
        let frac_120_1 = fischer_120_1.optimum_ms() as f64 / 120_000.0;
        let frac_sd_1_0 = sd_1_0.optimum_ms() as f64 / 60_000.0;

        assert!(
            frac_15_015 > frac_sd_1_0 && frac_120_1 > frac_sd_1_0,
            "Fischer controls should allocate a higher relative share than sudden death: 15+0.15={:.4}, 120+1={:.4}, 1+0={:.4}",
            frac_15_015,
            frac_120_1,
            frac_sd_1_0
        );

        // Hard caps strictly below time_left - move_overhead
        assert!(fischer_15_015.maximum_ms() < 15_000 - DEFAULT_MOVE_OVERHEAD_MS);
        assert!(fischer_120_1.maximum_ms() < 120_000 - DEFAULT_MOVE_OVERHEAD_MS);
        assert!(sd_1_0.maximum_ms() < 60_000 - DEFAULT_MOVE_OVERHEAD_MS);

        // Sudden death 1+0 self-preservation across a 75-move endgame (150 plies):
        // Simulate spending `optimum_ms` for 75 consecutive moves and verify clock never flags.
        let mut remaining = 60_000u64;
        let mut state = PersistentTimeState::new();
        for move_idx in 0..75u32 {
            let endgame_ctx = GameContext {
                side: Color::White,
                game_ply: move_idx * 2,
                non_pawn_pieces: Some(if move_idx < 35 { 10 } else { 4 }),
                legal_moves: 25,
            };
            let tm = TimeManager::new(
                SearchLimits::clock(remaining, remaining, 0, 0, None),
                endgame_ctx,
                TimeManagerConfig::default(),
                &state,
                Arc::new(AtomicBool::new(false)),
            );
            assert!(
                tm.maximum_ms() < remaining.saturating_sub(DEFAULT_MOVE_OVERHEAD_MS),
                "Sudden death move {} hard limit {} unsafe for remaining {}",
                move_idx,
                tm.maximum_ms(),
                remaining
            );
            let spent = tm.optimum_ms();
            remaining = remaining.saturating_sub(spent);
            state.record_move(20, spent, tm.base_optimum_ms());
        }
        assert!(
            remaining > 4_000,
            "1+0 sudden death should preserve >4s after 75 moves, left={}ms",
            remaining
        );
    }

    // Extreme low-time survival.
    #[test]
    fn test_extreme_low_time_survival() {
        let ctx = midgame_ctx();
        let cfg = TimeManagerConfig {
            move_overhead_ms: 20,
            hard_jitter_margin_ms: 3,
        };

        for remaining in [0u64, 1, 5, 19, 20, 23, 50, 150] {
            for mtg in [None, Some(1), Some(10)] {
                let tm = TimeManager::new(
                    SearchLimits::clock(remaining, 60_000, 0, 0, mtg),
                    ctx,
                    cfg,
                    &PersistentTimeState::new(),
                    Arc::new(AtomicBool::new(false)),
                );
                assert!(tm.optimum_ms() >= 1);
                assert!(tm.maximum_ms() >= 1);
                assert!(tm.optimum_ms() <= tm.maximum_ms());

                if remaining <= 23 {
                    assert_eq!(tm.optimum_ms(), 1);
                    assert_eq!(tm.maximum_ms(), 1);
                } else {
                    assert!(
                        tm.maximum_ms() < remaining - cfg.move_overhead_ms,
                        "rem={}, mtg={:?}: max {} must stay strictly below rem-overhead",
                        remaining,
                        mtg,
                        tm.maximum_ms()
                    );
                }
            }
        }

        // Specifically verify 5 ms left with 20 ms overhead triggers hard stop safely at >= 1 ms
        let tm5 = TimeManager::new(
            SearchLimits::clock(5, 5_000, 0, 0, None),
            ctx,
            cfg,
            &PersistentTimeState::new(),
            Arc::new(AtomicBool::new(false)),
        );
        assert_eq!(tm5.optimum_ms(), 1);
        assert_eq!(tm5.maximum_ms(), 1);
        assert!(!tm5.check_hard_limit_at(2048, 0));
        assert!(tm5.check_hard_limit_at(2048, 1));
    }

    // `nodesTm` shrinkage vs. `falling_eval` and instability stretch.
    #[test]
    fn test_nodes_tm_shrinkage_and_falling_eval_instability_stretch() {
        let limits = SearchLimits::clock(60_000, 60_000, 1_000, 1_000, None);
        let ctx = midgame_ctx();
        let e2e4 = dummy_move("e2", "e4");
        let d2d4 = dummy_move("d2", "d4");
        let g1f3 = dummy_move("g1", "f3");

        // Case A: Dominant best move (>90% of root nodes), stable across depths, calm score
        let mut tm_dom = make_tm(limits, ctx);
        let base_opt = tm_dom.base_optimum_ms();
        for d in 1..=6u8 {
            let _ = tm_dom.should_stop_soft_at(
                &DepthFeedback {
                    depth: d,
                    best_move: e2e4,
                    score_cp: 45,
                    total_nodes: 100_000,
                    best_move_nodes: 94_000, // 94% concentration
                    legal_moves: 30,
                    aspiration_researches: 0,
                },
                10,
            );
        }
        assert!(
            tm_dom.optimum_ms() < (base_opt * 70) / 100,
            "Dominant nodesTm (>90%) should sharply shrink optimum: base={}, adapted={}",
            base_opt,
            tm_dom.optimum_ms()
        );

        // Case B: Split root nodes (35%) + best-move instability + sharp falling_eval (-70 cp)
        let mut tm_wild = make_tm(limits, ctx);
        let seq = [(e2e4, 80), (d2d4, 65), (g1f3, 40), (e2e4, 30), (d2d4, -40)];
        for (idx, &(mv, sc)) in seq.iter().enumerate() {
            let _ = tm_wild.should_stop_soft_at(
                &DepthFeedback {
                    depth: (idx + 1) as u8,
                    best_move: mv,
                    score_cp: sc,
                    total_nodes: 100_000,
                    best_move_nodes: 35_000, // 35% split across competing candidates
                    legal_moves: 30,
                    aspiration_researches: 2,
                },
                10,
            );
        }
        assert!(
            tm_wild.optimum_ms() > (base_opt * 160) / 100,
            "Instability + falling_eval + split root should stretch optimum sharply: base={}, adapted={}",
            base_opt,
            tm_wild.optimum_ms()
        );
        assert!(
            tm_wild.optimum_ms() <= tm_wild.maximum_ms(),
            "Adapted optimum {} must never exceed maximum {}",
            tm_wild.optimum_ms(),
            tm_wild.maximum_ms()
        );

        // Case C: Cross-move `falling_eval` triggers even on Depth 2 from PersistentTimeState
        let mut prev_state = PersistentTimeState::new();
        prev_state.record_move(140, base_opt, base_opt);
        let mut tm_next = TimeManager::new(
            limits,
            ctx,
            TimeManagerConfig::default(),
            &prev_state,
            Arc::new(AtomicBool::new(false)),
        );
        let _ = tm_next.should_stop_soft_at(
            &DepthFeedback {
                depth: 2,
                best_move: e2e4,
                score_cp: 30, // -110 cp drop relative to previous move's +140
                total_nodes: 5_000,
                best_move_nodes: 3_250,
                legal_moves: 30,
                aspiration_researches: 0,
            },
            5,
        );
        assert!(
            tm_next.optimum_ms() > tm_next.base_optimum_ms(),
            "Cross-move falling_eval should stretch optimum on Depth 2: base={}, adapted={}",
            tm_next.base_optimum_ms(),
            tm_next.optimum_ms()
        );
    }

    #[test]
    fn calibrated_score_feedback_only_stretches_beyond_the_threshold() {
        let limits = SearchLimits::clock(60_000, 60_000, 1_000, 1_000, None);
        let mut tm = make_tm(limits, midgame_ctx());
        let base = tm.base_optimum_ms();
        // Neutral node distribution and no best-move changes isolate the score factor.
        for (score_cp, factor) in [(-24, 1.0), (-80, 1.25), (64, 1.0), (112, 1.10)] {
            let feedback = DepthFeedback {
                depth: 4,
                best_move: dummy_move("e2", "e4"),
                score_cp,
                total_nodes: 100_000,
                best_move_nodes: 65_000,
                legal_moves: 28,
                aspiration_researches: 0,
            };
            tm.update_dynamic_optimum(&feedback, Some(0));
            assert_eq!(tm.optimum_ms(), (base as f64 * factor).round() as u64);
        }
    }

    // Opponent time-trouble boost.
    #[test]
    fn test_opponent_time_trouble_exploitation() {
        let ctx = midgame_ctx();
        let mv = dummy_move("e2", "e4");
        let neutral_fb = DepthFeedback {
            depth: 4,
            best_move: mv,
            score_cp: 40,
            total_nodes: 100_000,
            best_move_nodes: 65_000, // 65% neutral nodesTm
            legal_moves: 28,
            aspiration_researches: 0,
        };

        // Baseline: opponent has ample clock (30s) -> no boost
        let mut tm_normal = make_tm(SearchLimits::clock(30_000, 30_000, 0, 0, None), ctx);
        let _ = tm_normal.should_stop_soft_at(&neutral_fb, 10);
        assert!(!tm_normal.opp_time_trouble_boost_active());

        // Trigger: opponent has 2s (<5s), 0 inc (<=500ms), RustInHawk has 30s (>3x 2s), non-trivial pos
        let mut tm_press = make_tm(SearchLimits::clock(30_000, 2_000, 0, 0, None), ctx);
        let _ = tm_press.should_stop_soft_at(&neutral_fb, 10);
        assert!(tm_press.opp_time_trouble_boost_active());

        let ratio = tm_press.optimum_ms() as f64 / tm_normal.optimum_ms() as f64;
        assert!(
            (1.20..=1.31).contains(&ratio),
            "Expected ~1.20x-1.30x opponent time-trouble boost, got {:.3}x (normal={}, press={})",
            ratio,
            tm_normal.optimum_ms(),
            tm_press.optimum_ms()
        );
        assert!(tm_press.optimum_ms() <= tm_press.maximum_ms());

        // Guard 1: Opponent increment > 500 ms -> must NOT trigger
        let mut tm_high_inc = make_tm(SearchLimits::clock(30_000, 2_000, 0, 1_000, None), ctx);
        let _ = tm_high_inc.should_stop_soft_at(&neutral_fb, 10);
        assert!(!tm_high_inc.opp_time_trouble_boost_active());

        // Guard 2: Clock lead <= 3x -> must NOT trigger
        let mut tm_close_clock = make_tm(SearchLimits::clock(6_000, 2_000, 0, 0, None), ctx);
        let _ = tm_close_clock.should_stop_soft_at(&neutral_fb, 10);
        assert!(!tm_close_clock.opp_time_trouble_boost_active());

        // Guard 3: the boost ends at 800 cp in either direction.
        for score_cp in [-800, -799, 799, 800] {
            let mut tm = make_tm(SearchLimits::clock(30_000, 2_000, 0, 0, None), ctx);
            let fb = DepthFeedback { score_cp, ..neutral_fb };
            let _ = tm.should_stop_soft_at(&fb, 10);
            assert_eq!(tm.opp_time_trouble_boost_active(), score_cp.abs() < 800);
        }

        // Guard 4: Even at mtg == 1 near maximum_ms, boost must NEVER exceed maximum_ms
        let mut tm_mtg1 = make_tm(SearchLimits::clock(30_000, 1_000, 0, 0, Some(1)), ctx);
        let _ = tm_mtg1.should_stop_soft_at(&neutral_fb, 10);
        assert!(tm_mtg1.opp_time_trouble_boost_active());
        assert!(tm_mtg1.optimum_ms() <= tm_mtg1.maximum_ms());
    }

    // `ponder` -> `ponderhit` state transition.
    #[test]
    fn test_ponder_to_ponderhit_transition() {
        let mut limits = SearchLimits::clock(60_000, 60_000, 1_000, 1_000, None);
        limits.ponder = true;

        let stop_flag = Arc::new(AtomicBool::new(false));
        let controller = TimeController::default();
        let mut tm = controller.start_search(limits, midgame_ctx(), Arc::clone(&stop_flag));
        let worker_handle = tm.hard_handle();

        assert!(tm.is_pondering());
        assert!(worker_handle.is_pondering());

        let fb = DepthFeedback {
            depth: 10,
            best_move: dummy_move("e2", "e4"),
            score_cp: 35,
            total_nodes: 200_000,
            best_move_nodes: 130_000,
            legal_moves: 30,
            aspiration_researches: 0,
        };

        // While pondering: even way past optimum_ms and maximum_ms, must NOT stop on time
        let huge_elapsed = tm.maximum_ms() + 10_000;
        assert!(!worker_handle.check_hard_limit_at(2048, huge_elapsed));
        assert!(!tm.should_stop_soft_at(&fb, huge_elapsed));

        // Thread-safe `on_ponderhit()` transitions live search immediately into timed mode
        controller.on_ponderhit();
        assert!(!tm.is_pondering());
        assert!(!worker_handle.is_pondering());

        // If elapsed ponder time already met optimum_ms, soft stop fires immediately
        let opt = tm.optimum_ms();
        assert!(!tm.should_stop_soft_at(&fb, opt.saturating_sub(1)));
        assert!(tm.should_stop_soft_at(&fb, opt));

        // Hard limit now enforces maximum_ms on the power-of-two node mask
        let max_ms = tm.maximum_ms();
        assert!(!worker_handle.check_hard_limit_at(2047, max_ms + 500)); // Masked out
        assert!(worker_handle.check_hard_limit_at(2048, max_ms)); // Hits hard limit!

        // Explicit UCI `stop` always aborts even during pondering
        let stop2 = Arc::new(AtomicBool::new(false));
        let tm_ponder_stop = controller.start_search(limits, midgame_ctx(), Arc::clone(&stop2));
        let h2 = tm_ponder_stop.hard_handle();
        assert!(!h2.check_hard_limit_at(2048, 999_999));
        stop2.store(true, Ordering::SeqCst);
        assert!(h2.check_hard_limit_at(2048, 0));
    }

    // Single-legal-move and forced-mate early exits.
    #[test]
    fn test_single_legal_move_and_forced_mate_early_exit() {
        let limits = SearchLimits::clock(120_000, 120_000, 1_000, 1_000, None);
        let mv = dummy_move("e1", "f1");

        // A. Single legal move exits immediately at Depth 1 (even at elapsed = 0 ms)
        let single_ctx = GameContext {
            side: Color::White,
            game_ply: 40,
            non_pawn_pieces: Some(6),
            legal_moves: 1,
        };
        let mut tm_single = make_tm(limits, single_ctx);
        assert!(tm_single.should_stop_soft_at(
            &DepthFeedback {
                depth: 1,
                best_move: mv,
                score_cp: 0,
                total_nodes: 1,
                best_move_nodes: 1,
                legal_moves: 1,
                aspiration_researches: 0,
            },
            0
        ));

        // B. Proven forced mate in 3 (5 plies -> MATE_SCORE - 5) exits once depth >= 5 + 2
        let mut tm_mate = make_tm(limits, midgame_ctx());
        let mate_in_3_score = MATE_SCORE - 5;
        assert!(mate_in_3_score >= MATE_THRESHOLD);

        // Depth 6 (< 5 + 2): keep searching to confirm shortest mate
        assert!(!tm_mate.should_stop_soft_at(
            &DepthFeedback {
                depth: 6,
                best_move: mv,
                score_cp: mate_in_3_score,
                total_nodes: 50_000,
                best_move_nodes: 40_000,
                legal_moves: 25,
                aspiration_researches: 0,
            },
            5
        ));

        // Depth 7 (>= 5 + 2): proven forced mate -> immediate early exit
        assert!(tm_mate.should_stop_soft_at(
            &DepthFeedback {
                depth: 7,
                best_move: mv,
                score_cp: mate_in_3_score,
                total_nodes: 80_000,
                best_move_nodes: 65_000,
                legal_moves: 25,
                aspiration_researches: 0,
            },
            8
        ));

        // Infinite mode must NOT early-exit on mate or single legal move
        let mut tm_inf = make_tm(SearchLimits::infinite(), single_ctx);
        assert!(!tm_inf.should_stop_soft_at(
            &DepthFeedback {
                depth: 10,
                best_move: mv,
                score_cp: mate_in_3_score,
                total_nodes: 80_000,
                best_move_nodes: 80_000,
                legal_moves: 1,
                aspiration_researches: 0,
            },
            100_000
        ));
    }

    // UCI `go` parsing and persistent state reset.
    #[test]
    fn uci_clock_margins_and_sudden_death() {
        let parse = |cmd: &str| SearchLimits::parse_uci_go(&cmd.split_whitespace().collect::<Vec<_>>());
        let lim = parse("go wtime -5 btime 1000 winc 100 binc 100").unwrap();
        assert_eq!((lim.wtime_ms, lim.btime_ms), (Some(0), Some(1000)));
        assert_eq!((lim.winc_ms, lim.binc_ms), (100, 100));
        let lim = parse("go wtime 1000 btime 1000 movestogo 0").unwrap();
        assert!(lim.is_clock_managed());
        assert_eq!(lim.movestogo, None);
        let lim = parse("go wtime 1 btime -2 winc -3 binc -4").unwrap();
        assert_eq!((lim.btime_ms, lim.winc_ms, lim.binc_ms), (Some(0), 0, 0));
        for bad in ["depth -1", "nodes -1", "mate -1", "movetime -1", "movestogo -1", "wtime -x"] {
            assert!(parse(&format!("go {bad}")).is_err(), "{bad}");
        }
    }

    #[test]
    fn test_uci_go_parsing_and_persistent_reset() {
        let tokens: Vec<&str> =
            "go ponder wtime 120000 btime 0 winc 1000 binc 500 movestogo 40 nodes 500000"
                .split_whitespace()
                .collect();
        let lim = SearchLimits::parse_uci_go(&tokens).unwrap();
        assert!(lim.ponder);
        assert_eq!(lim.wtime_ms, Some(120_000));
        assert_eq!(lim.btime_ms, Some(0));
        assert_eq!(lim.winc_ms, 1_000);
        assert_eq!(lim.binc_ms, 500);
        assert_eq!(lim.movestogo, Some(40));
        assert_eq!(lim.nodes, Some(500_000));
        assert!(!lim.infinite);

        let mut st = PersistentTimeState::new();
        st.record_move(125, 1_200, 1_000);
        assert_eq!(st.prev_move_score, Some(125));
        assert_eq!(st.moves_played, 1);
        st.reset();
        assert_eq!(st.prev_move_score, None);
        assert_eq!(st.moves_played, 0);
        assert!((st.prev_move_time_ratio - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn low_clock_accounts_for_recent_dispatch_and_recovers() {
        let controller = TimeController::default();
        let mut limits = SearchLimits::clock(35, 500, 12, 12, None);
        controller.record_setup(18);
        assert!(!controller.dispatch_too_late(&limits, Color::Black, 0));
        limits.ponder = true;
        assert!(!controller.dispatch_too_late(&limits, Color::White, 0));
        limits.ponder = false;
        assert!(controller.dispatch_too_late(&limits, Color::White, 0));
        assert!(!controller.dispatch_too_late(&limits, Color::White, 0));
        controller.record_setup(50);
        controller.reset();
        assert!(!controller.dispatch_too_late(&limits, Color::White, 0));
        assert!(controller.dispatch_too_late(&limits, Color::White, 15));
    }

    #[test]
    fn clock_polling_tracks_work_and_time_limits() {
        let handle = make_tm(SearchLimits::fixed_time_ms(4), midgame_ctx()).hard_handle();
        assert_eq!(handle.poll_stride(0), 16);
        let handle = make_tm(SearchLimits::infinite(), midgame_ctx()).hard_handle();
        assert_eq!(handle.poll_stride(0), NODE_CHECK_MASK + 1);
        let handle = make_tm(SearchLimits::fixed_nodes(70_000), midgame_ctx()).hard_handle();
        assert_eq!(handle.poll_stride(5_000), 1);
    }

    #[test]
    fn test_ponder_node_limit_and_depth_clamp() {
        let tokens: Vec<&str> = "go ponder nodes 50000".split_whitespace().collect();
        let lim = SearchLimits::parse_uci_go(&tokens).unwrap();
        assert!(lim.ponder);
        assert_eq!(lim.nodes, Some(50_000));

        let controller = TimeController::default();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let tm = controller.start_search(lim, midgame_ctx(), Arc::clone(&stop_flag));
        let handle = tm.hard_handle();

        assert!(!handle.check_hard_limit_unmasked_at(49_999, 100_000));
        assert!(handle.check_hard_limit_unmasked_at(50_000, 100_000));
        assert!(stop_flag.load(Ordering::Acquire));

        // Large depth clamps cleanly instead of overflowing u8 into infinite search.
        let depth_tokens: Vec<&str> = "go depth 300".split_whitespace().collect();
        let depth_lim = SearchLimits::parse_uci_go(&depth_tokens).unwrap();
        assert_eq!(depth_lim.depth, Some(64));
        assert!(!depth_lim.infinite);
    }

    #[test]
    fn test_mate_limit_clamps_above_32_and_rejects_invalid() {
        for (raw, expected) in [("1", 1), ("32", 32), ("40", 32), ("300", 32)] {
            let lim = SearchLimits::parse_uci_go(&["go", "mate", raw]).unwrap();
            assert_eq!(lim.mate, Some(expected), "mate={raw}");
            assert!(!lim.infinite);
        }
        assert_eq!(
            SearchLimits::parse_uci_go(&["go", "mate", "40"])
                .unwrap()
                .effective_max_depth(100),
            63
        );
        for bad in ["0", "-1", "abc"] {
            assert!(
                SearchLimits::parse_uci_go(&["go", "mate", bad]).is_err(),
                "expected error for mate={bad}"
            );
        }
        assert!(SearchLimits::parse_uci_go(&["go", "mate"]).is_err());
    }

    #[test]
    fn test_emergency_depth_cap_for_sudden_death_and_low_time() {
        let ctx = midgame_ctx();
        let cfg = TimeManagerConfig {
            move_overhead_ms: 20,
            hard_jitter_margin_ms: 3,
        };
        let st = PersistentTimeState::new();
        let stop = || Arc::new(AtomicBool::new(false));

        // 1. <= 23 ms remaining (with inc=0 or inc=100) caps to depth 1.
        for rem in [0u64, 5, 23] {
            for inc in [0u64, 100] {
                let tm = TimeManager::new(
                    SearchLimits::clock(rem, 5_000, inc, inc, None),
                    ctx,
                    cfg,
                    &st,
                    stop(),
                );
                assert_eq!(tm.max_depth(100), 1, "rem={rem}, inc={inc}");
            }
        }

        // 2. Sudden death 50 ms remaining (inc=0, mtg=None) caps to depth 2 and paces tightly.
        let tm_sd50 = TimeManager::new(
            SearchLimits::clock(50, 5_000, 0, 0, None),
            ctx,
            cfg,
            &st,
            stop(),
        );
        assert_eq!(tm_sd50.max_depth(100), 2);
        assert_eq!(tm_sd50.maximum_ms(), (27 / 6).max(1));
        assert_eq!(tm_sd50.optimum_ms(), (27 / 25).max(1));

        // 3. Sudden death 38 ms remaining (<= 23 + 15) caps to depth 1.
        let tm_sd38 = TimeManager::new(
            SearchLimits::clock(38, 5_000, 0, 0, None),
            ctx,
            cfg,
            &st,
            stop(),
        );
        assert_eq!(tm_sd38.max_depth(100), 1);

        // 4. Normal clock is uncapped.
        let tm_norm = TimeManager::new(
            SearchLimits::clock(5_000, 5_000, 0, 0, None),
            ctx,
            cfg,
            &st,
            stop(),
        );
        assert_eq!(tm_norm.max_depth(100), 64);

        // 5. Ponder, fixed movetime, and infinite are never emergency-capped.
        let mut ponder_lim = SearchLimits::clock(5, 5_000, 0, 0, None);
        ponder_lim.ponder = true;
        let tm_ponder = TimeManager::new(ponder_lim, ctx, cfg, &st, stop());
        assert_eq!(tm_ponder.max_depth(100), 64);

        let tm_mt = TimeManager::new(SearchLimits::fixed_time_ms(5), ctx, cfg, &st, stop());
        assert_eq!(tm_mt.max_depth(100), 64);

        let tm_inf = TimeManager::new(SearchLimits::infinite(), ctx, cfg, &st, stop());
        assert_eq!(tm_inf.max_depth(100), 64);
    }
}
