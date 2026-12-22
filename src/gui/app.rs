//! Two-column desktop GUI (`RustInHawkApp`) built on `eframe`/`egui` with
//! live telemetry, 5-tab control center, board editor, PGN/FEN IO, and theme customization.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Frame, Id, Key, Layout, Margin, Order, Painter,
    PointerButton, Pos2, Rect, RichText, ScrollArea, Sense, Shape, Stroke, StrokeKind, Vec2,
};

use crate::book::OpeningBook;
use crate::chess::bitboard::*;
use crate::chess::board::{Board, GameStatus, STARTPOS_FEN};
use crate::chess::movegen::{find_legal_move, legal_moves_from, MoveList};
use crate::eval::nnue::{evaluate_static, NnueNet};
use crate::gui::audio::{SoundEngine, SoundKind};
use crate::gui::pieces::{draw_piece, draw_piece_alpha, PieceStyle};
use crate::gui::theme::{
    adapt_accent_for_mode, AnnotationColor, BoardTheme, Palette, ThemeMode, ACCENT_PRESETS,
    OBSIDIAN,
};
use crate::pgn::{export_pgn, import_pgn_or_fen, move_to_san, PgnExportData};
use crate::search::timemgr::SearchLimits;
use crate::search::{
    format_eval_score, strength_to_elo_label, Engine, SearchConfig, SearchInfo, SearchResult,
    MATE_SCORE, MATE_THRESHOLD,
};

const MOVE_ANIM_SECS: f32 = 0.16;
const TOAST_DURATION_SECS: f32 = 2.2;
const AUTO_REPLAY_INTERVAL_SECS: f32 = 0.85;

static NEXT_GAME_SEED_COUNTER: AtomicU64 = AtomicU64::new(1);

fn next_game_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64 ^ ((d.as_nanos() >> 64) as u64))
        .unwrap_or(0);
    let seq = NEXT_GAME_SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut x = nanos ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

// Background engine worker protocol.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SearchPurpose {
    EngineMove,
    PlayBest,
    Hint,
    Analysis,
}

enum EngineCommand {
    StartSearch {
        id: u64,
        board: Board,
        config: SearchConfig,
        budget_at: Instant,
        purpose: SearchPurpose,
        use_book: bool,
    },
    ClearHash,
    SetHash(usize),
    SetThreads(usize),
    LoadNnue(Arc<NnueNet>),
    LoadBook(Arc<OpeningBook>),
    Shutdown,
}

enum EngineEvent {
    HashAllocated(usize),
    Progress {
        id: u64,
        info: SearchInfo,
        root: Arc<Board>,
    },
    Finished {
        id: u64,
        result: SearchResult,
        root: Arc<Board>,
        finished: Instant,
        purpose: SearchPurpose,
        from_book: bool,
    },
}

// UI configuration enums.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PlayMode {
    HumanWhite,
    HumanBlack,
    AnalysisTwoPlayer,
}

impl PlayMode {
    fn is_engine_turn(self, side: Color) -> bool {
        match self {
            PlayMode::HumanWhite => side == Color::Black,
            PlayMode::HumanBlack => side == Color::White,
            PlayMode::AnalysisTwoPlayer => false,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ControlTab {
    Pgn,
    Editor,
    Engine,
    Io,
    Style,
}

impl ControlTab {
    const ALL: [(ControlTab, &'static str); 5] = [
        (ControlTab::Pgn, "PGN"),
        (ControlTab::Editor, "Editor"),
        (ControlTab::Engine, "Engine"),
        (ControlTab::Io, "IO"),
        (ControlTab::Style, "Style"),
    ];
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum UiSearchMode {
    Unlimited,
    FixedDepth,
    TimedSeconds,
    ClockControlled,
}

impl UiSearchMode {
    fn label(self) -> &'static str {
        match self {
            UiSearchMode::Unlimited => "Unlimited",
            UiSearchMode::FixedDepth => "Fixed Depth",
            UiSearchMode::TimedSeconds => "Time / Move",
            UiSearchMode::ClockControlled => "Clock",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TimeControl {
    Unlimited,
    Bullet1_0,
    Blitz3_2,
    Blitz5_0,
    Rapid10_0,
    Rapid15_10,
}

impl TimeControl {
    const ALL: [TimeControl; 6] = [
        TimeControl::Unlimited,
        TimeControl::Bullet1_0,
        TimeControl::Blitz3_2,
        TimeControl::Blitz5_0,
        TimeControl::Rapid10_0,
        TimeControl::Rapid15_10,
    ];

    fn label(self) -> &'static str {
        match self {
            TimeControl::Unlimited => "Unlimited",
            TimeControl::Bullet1_0 => "1+0",
            TimeControl::Blitz3_2 => "3+2",
            TimeControl::Blitz5_0 => "5+0",
            TimeControl::Rapid10_0 => "10+0",
            TimeControl::Rapid15_10 => "15+10",
        }
    }

    fn base_and_inc_ms(self) -> Option<(u64, u64)> {
        match self {
            TimeControl::Unlimited => None,
            TimeControl::Bullet1_0 => Some((60_000, 0)),
            TimeControl::Blitz3_2 => Some((180_000, 2_000)),
            TimeControl::Blitz5_0 => Some((300_000, 0)),
            TimeControl::Rapid10_0 => Some((600_000, 0)),
            TimeControl::Rapid15_10 => Some((900_000, 10_000)),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct BoardArrow {
    from: u8,
    to: u8,
    color: AnnotationColor,
}

#[derive(Copy, Clone, Debug)]
struct PendingPromotion {
    from: u8,
    to: u8,
    color: Color,
    await_release: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum EditorTool {
    Move,
    Piece(Piece),
    Erase,
}

#[derive(Copy, Clone, Debug)]
struct MoveAnim {
    from: u8,
    to: u8,
    piece: Piece,
    rook_slide: Option<(u8, u8, Color)>,
    start: Instant,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ToastKind {
    Info,
    Error,
}

// Main desktop application state.
// Render-only board. Avoid copying the growing undo and repetition vectors.
#[derive(Clone)]
struct Position {
    board: Board,
    clocks: [f64; 2],
}

impl Position {
    fn new(b: &Board, clocks: [f64; 2]) -> Self {
        Self {
            board: Board {
                pieces: b.pieces,
                occ_color: b.occ_color,
                occ_all: b.occ_all,
                mailbox: b.mailbox,
                side: b.side,
                castling: b.castling,
                ep_sq: b.ep_sq,
                ep_hashed: b.ep_hashed,
                halfmove_clock: b.halfmove_clock,
                fullmove_number: b.fullmove_number,
                hash: b.hash,
                pawn_hash: b.pawn_hash,
                non_pawn_hash: b.non_pawn_hash,
                minor_hash: b.minor_hash,
                major_hash: b.major_hash,
                last_null_len: 0,
                history: Vec::new(),
                hash_history: Vec::new(),
            },
            clocks,
        }
    }
}

// Directional material test for a flag fall, not a proof of helpmate reachability.
fn can_mate(board: &Board, side: Color) -> bool {
    let own = |kind| board.piece_bb(side, kind);
    if own(PieceKind::Pawn) | own(PieceKind::Rook) | own(PieceKind::Queen) != 0 {
        return true;
    }
    let knights = own(PieceKind::Knight);
    let bishops = own(PieceKind::Bishop);
    let enemy = |kind| board.piece_bb(side.flip(), kind);
    if knights != 0 {
        return (knights | bishops).count_ones() > 1
            || enemy(PieceKind::Pawn)
                | enemy(PieceKind::Knight)
                | enemy(PieceKind::Bishop)
                | enemy(PieceKind::Rook)
                != 0;
    }
    if bishops == 0 {
        return false;
    }
    let all = bishops | enemy(PieceKind::Bishop);
    let dark = 0xaa55_aa55_aa55_aa55;
    (all & dark != 0 && all & !dark != 0) || enemy(PieceKind::Pawn) | enemy(PieceKind::Knight) != 0
}

pub struct RustInHawkApp {
    // Theme & style preferences
    theme_mode: ThemeMode,
    board_theme: BoardTheme,
    piece_style: PieceStyle,
    accent_color: Color32,
    theme_applied: bool,
    show_coords: bool,
    show_eval_bar: bool,
    show_hint_arrow: bool,
    sound: SoundEngine,

    // Navigation & active tab
    active_tab: ControlTab,
    auto_replay: bool,
    last_replay_step: Instant,
    scroll_pgn_to_active: bool,

    // Core chess match state
    start_fen: String,
    board: Board,
    positions: Vec<Position>,
    imported_headers: HashMap<String, String>,
    declared_result: Option<String>,
    move_history: Vec<Move>,
    san_history: Vec<String>,
    view_ply: Option<usize>,
    status: GameStatus,
    timeout_winner: Option<Color>,
    claimable_draw: Option<&'static str>,
    opening_name: Option<String>,
    book: Arc<OpeningBook>,
    use_book: bool,
    book_source_label: String,
    game_seed: u64,

    // Match & engine settings
    play_mode: PlayMode,
    last_engine_mode: PlayMode,
    flipped: bool,
    strength: u8,
    hash_mb: usize,
    last_applied_hash_mb: usize,
    threads: usize,
    ui_search_mode: UiSearchMode,
    fixed_depth: u8,
    timed_seconds: u64,
    time_control: TimeControl,
    clocks_ms: [f64; 2],
    turn_started: Option<Instant>,
    turn_base_ms: [f64; 2],
    applied_threads: usize,
    allocated_hash_mb: usize,

    // Background engine worker & telemetry
    tx_engine: Sender<EngineCommand>,
    rx_engine: Receiver<EngineEvent>,
    stop_flag: Arc<AtomicBool>,
    active_search_id: u64,
    latest_search_id: Arc<AtomicU64>,
    active_purpose: Option<SearchPurpose>,
    engine_thinking: bool,
    analysis_active: bool,
    hint_move: Option<Move>,
    adapter_name: String,
    nnue_source_label: String,
    nnue_ref: Arc<NnueNet>,

    // Telemetry
    eval_white_cp: i32,
    eval_bar_target: f32,
    last_depth: u8,
    last_seldepth: u8,
    last_nodes: u64,
    last_nps: u64,
    last_best_san: String,
    last_pv_san: String,
    last_search_board_hash: u64,

    // Board interaction & animation
    selected_sq: Option<u8>,
    selected_targets: Vec<Move>,
    dragging_from: Option<u8>,
    pending_promo: Option<PendingPromotion>,
    move_anim: Option<MoveAnim>,

    // Right-click annotations
    square_highlights: HashMap<u8, AnnotationColor>,
    arrows: Vec<BoardArrow>,
    rmb_drag_start: Option<(u8, AnnotationColor)>,

    // Board editor
    editor_active: bool,
    editor_board: Board,
    editor_tool: EditorTool,
    editor_drag_from: Option<u8>,
    palette_drag: Option<Piece>,

    // IO, loader inputs, modals, toast
    show_new_game_modal: bool,
    io_fen_input: String,
    io_pgn_input: String,
    nnue_path_input: String,
    book_path_input: String,
    toast: Option<(String, ToastKind, Instant)>,
}

impl RustInHawkApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let adapter_name = cc
            .wgpu_render_state
            .as_ref()
            .map(|rs| rs.adapter.get_info().name)
            .unwrap_or_else(|| "Unknown adapter".into());
        let book = Arc::new(OpeningBook::new());
        let mut engine = Engine::with_net(64, NnueNet::embedded());
        let stop_flag = engine.stop_flag();
        let latest_search_id = Arc::new(AtomicU64::new(0));
        let latest_id_worker = Arc::clone(&latest_search_id);

        let (tx_cmd, rx_cmd) = mpsc::channel::<EngineCommand>();
        let (tx_evt, rx_evt) = mpsc::channel::<EngineEvent>();
        let mut book_worker = Arc::clone(&book);
        let ctx_worker = cc.egui_ctx.clone();

        thread::spawn(move || {
            while let Ok(cmd) = rx_cmd.recv() {
                match cmd {
                    EngineCommand::Shutdown => break,
                    EngineCommand::ClearHash => engine.reset_game_state(),
                    EngineCommand::SetHash(mb) => {
                        engine.resize_tt(mb);
                        let _ = tx_evt.send(EngineEvent::HashAllocated(
                            engine.tt.allocated_bytes() >> 20,
                        ));
                        ctx_worker.request_repaint();
                    }
                    EngineCommand::SetThreads(n) => engine.set_threads(n),
                    EngineCommand::LoadNnue(new_net) => engine.set_nnue_net(new_net),
                    EngineCommand::LoadBook(new_book) => book_worker = new_book,
                    EngineCommand::StartSearch {
                        id,
                        board,
                        mut config,
                        budget_at,
                        purpose,
                        use_book,
                    } => {
                        if id != latest_id_worker.load(Ordering::SeqCst) {
                            continue;
                        }
                        let board = Arc::new(board);
                        if use_book {
                            if let Some(book_mv) = book_worker.probe(&board, config.seed) {
                                let res = SearchResult {
                                    best_move: book_mv,
                                    ponder_move: None,
                                    score_cp: evaluate_static(&board, &engine.net),
                                    depth: 1,
                                    nodes: 1,
                                    nps: 1,
                                    elapsed_ms: 1,
                                    pv: vec![book_mv],
                                };
                                let _ = tx_evt.send(EngineEvent::Finished {
                                    id,
                                    result: res,
                                    finished: Instant::now(),
                                    root: board,
                                    purpose,
                                    from_book: true,
                                });
                                ctx_worker.request_repaint();
                                continue;
                            }
                        }
                        engine.arm_search();
                        if id != latest_id_worker.load(Ordering::SeqCst) {
                            engine.request_stop();
                            continue;
                        }
                        // Pool changes and table allocation can delay a queued timed turn.
                        let remaining = match board.side {
                            Color::White => &mut config.limits.wtime_ms,
                            Color::Black => &mut config.limits.btime_ms,
                        };
                        if let Some(ms) = remaining {
                            *ms = ms.saturating_sub(budget_at.elapsed().as_millis() as u64);
                        }
                        let tx_p = tx_evt.clone();
                        let ctx_p = ctx_worker.clone();
                        let result = engine.search_with_progress_armed(&board, &config, |info| {
                            let _ = tx_p.send(EngineEvent::Progress {
                                id,
                                info,
                                root: Arc::clone(&board),
                            });
                            ctx_p.request_repaint();
                        });
                        let _ = tx_evt.send(EngineEvent::Finished {
                            id,
                            result,
                            finished: Instant::now(),
                            root: board,
                            purpose,
                            from_book: false,
                        });
                        ctx_worker.request_repaint();
                    }
                }
            }
        });

        let app = Self::with_worker(
            adapter_name,
            book,
            stop_flag,
            latest_search_id,
            tx_cmd,
            rx_evt,
        );
        app.palette().apply_to_ctx(&cc.egui_ctx, app.theme_mode);
        app
    }

    fn with_worker(
        adapter_name: String,
        book: Arc<OpeningBook>,
        stop_flag: Arc<AtomicBool>,
        latest_search_id: Arc<AtomicU64>,
        tx_cmd: Sender<EngineCommand>,
        rx_evt: Receiver<EngineEvent>,
    ) -> Self {
        let net = NnueNet::embedded();
        let nnue_source_label = net.source_label.clone();
        let book_source_label = book.source_label().to_string();
        let default_hash_mb = 64usize;
        let default_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 16);
        let start_board = Board::startpos();
        let initial_eval = evaluate_static(&start_board, &net);
        let initial_bar = Self::cp_to_bar(initial_eval);
        Self {
            theme_mode: ThemeMode::Light,
            board_theme: BoardTheme::WarmBeige,
            piece_style: PieceStyle::Staunton,
            accent_color: OBSIDIAN,
            theme_applied: false,
            show_coords: true,
            show_eval_bar: true,
            show_hint_arrow: true,
            #[cfg(not(test))]
            sound: SoundEngine::new(),
            #[cfg(test)]
            sound: SoundEngine::silent(),
            active_tab: ControlTab::Pgn,
            auto_replay: false,
            last_replay_step: Instant::now(),
            scroll_pgn_to_active: false,
            start_fen: STARTPOS_FEN.to_string(),
            board: start_board.clone(),
            positions: vec![Position::new(&start_board, [0.0; 2])],
            imported_headers: HashMap::new(),
            declared_result: None,
            move_history: Vec::new(),
            san_history: Vec::new(),
            view_ply: None,
            status: GameStatus::Ongoing,
            timeout_winner: None,
            claimable_draw: None,
            opening_name: None,
            book,
            use_book: true,
            book_source_label,
            game_seed: next_game_seed(),
            play_mode: PlayMode::HumanWhite,
            last_engine_mode: PlayMode::HumanWhite,
            flipped: false,
            strength: 100,
            hash_mb: default_hash_mb,
            last_applied_hash_mb: default_hash_mb,
            threads: default_threads,
            ui_search_mode: UiSearchMode::TimedSeconds,
            fixed_depth: 12,
            timed_seconds: 2,
            time_control: TimeControl::Unlimited,
            clocks_ms: [0.0, 0.0],
            turn_started: None,
            turn_base_ms: [0.0; 2],
            applied_threads: default_threads,
            allocated_hash_mb: default_hash_mb,
            tx_engine: tx_cmd,
            rx_engine: rx_evt,
            stop_flag,
            active_search_id: 0,
            latest_search_id,
            active_purpose: None,
            engine_thinking: false,
            analysis_active: false,
            hint_move: None,
            adapter_name,
            nnue_source_label,
            nnue_ref: net,
            eval_white_cp: initial_eval,
            eval_bar_target: initial_bar,
            last_depth: 0,
            last_seldepth: 0,
            last_nodes: 0,
            last_nps: 0,
            last_best_san: String::new(),
            last_pv_san: String::new(),
            last_search_board_hash: start_board.hash,
            selected_sq: None,
            selected_targets: Vec::new(),
            dragging_from: None,
            pending_promo: None,
            move_anim: None,
            square_highlights: HashMap::new(),
            arrows: Vec::new(),
            rmb_drag_start: None,
            editor_active: false,
            editor_board: start_board,
            editor_tool: EditorTool::Piece(Piece::new(Color::White, PieceKind::Queen)),
            editor_drag_from: None,
            palette_drag: None,
            show_new_game_modal: false,
            io_fen_input: STARTPOS_FEN.to_string(),
            io_pgn_input: String::new(),
            nnue_path_input: String::new(),
            book_path_input: String::new(),
            toast: None,
        }
    }

    fn palette(&self) -> Palette {
        Palette::for_settings(self.theme_mode, self.board_theme, self.accent_color)
    }

    fn apply_theme(&mut self, ctx: &egui::Context) {
        self.accent_color = adapt_accent_for_mode(self.accent_color, self.theme_mode);
        self.palette().apply_to_ctx(ctx, self.theme_mode);
        self.theme_applied = true;
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), ToastKind::Info, Instant::now()));
    }

    fn set_error_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), ToastKind::Error, Instant::now()));
    }

    fn is_game_over(&self) -> bool {
        self.status.is_over() || self.timeout_winner.is_some() || self.declared_result.is_some()
    }

    fn displayed_board(&self) -> &Board {
        if self.editor_active {
            &self.editor_board
        } else if let Some(i) = self.view_ply {
            &self.positions[i].board
        } else {
            &self.board
        }
    }

    fn search_board(&self) -> Board {
        let Some(ply) = self.view_ply else {
            return self.board.clone();
        };
        let mut board = Board::from_fen(&self.start_fen).expect("validated starting position");
        for &mv in &self.move_history[..ply] {
            board.make_move(mv);
        }
        board
    }

    fn effective_status_text(&self, display_board: &Board) -> String {
        if self.editor_active {
            return "Board Editor Active".to_string();
        }
        if let Some(winner) = self.timeout_winner {
            return format!("Time Out · {} Wins", winner.name());
        }
        if self.view_ply.is_none() && !self.status.is_over() {
            if let Some(result) = &self.declared_result {
                return format!("Declared result · {result}");
            }
        }
        if self.view_ply.is_none() && self.status.is_over() {
            return self.status.description().to_string();
        }
        if self.engine_thinking {
            let side = if self.active_purpose == Some(SearchPurpose::EngineMove) {
                self.board.side
            } else {
                display_board.side
            };
            return format!("Thinking ({})…", side.name());
        }
        if display_board.in_check(display_board.side) {
            return format!("{} in Check", display_board.side.name());
        }
        format!("{} to move", display_board.side.name())
    }

    fn cp_to_bar(white_cp: i32) -> f32 {
        if white_cp >= MATE_THRESHOLD {
            return 1.0;
        }
        if white_cp <= -MATE_THRESHOLD {
            return 0.0;
        }
        let x = white_cp.clamp(-1000, 1000) as f32 / 1000.0;
        (0.5 + x * 0.46).clamp(0.04, 0.96)
    }

    fn to_white_pov(score_stm: i32, stm: Color) -> i32 {
        match stm {
            Color::White => score_stm,
            Color::Black => -score_stm,
        }
    }

    fn pv_to_san(root: &Board, pv: &[Move]) -> (String, String) {
        let mut b = root.clone();
        let mut out = Vec::with_capacity(pv.len().min(12));
        for &mv in pv.iter().take(12) {
            let mut legal = MoveList::new();
            crate::chess::movegen::generate_legal(&mut b, &mut legal);
            if !legal.as_slice().contains(&mv) {
                break;
            }
            let san = move_to_san(&mut b, mv);
            out.push(san);
            b.make_move(mv);
        }
        let first = out.first().cloned().unwrap_or_default();
        (first, out.join(" "))
    }

    fn stop_engine(&mut self) {
        self.active_search_id = self.active_search_id.wrapping_add(1);
        self.latest_search_id
            .store(self.active_search_id, Ordering::SeqCst);
        self.stop_flag.store(true, Ordering::SeqCst);
        self.engine_thinking = false;
        self.analysis_active = false;
        self.active_purpose = None;
    }

    fn trigger_play_best(&mut self) {
        if self.editor_active || self.is_game_over() || self.view_ply.is_some() {
            return;
        }
        if self.engine_thinking {
            if matches!(self.active_purpose, Some(SearchPurpose::EngineMove | SearchPurpose::PlayBest)) {
                self.stop_flag.store(true, Ordering::SeqCst);
                return;
            }
            if let Some(hmv) = self.hint_move {
                if self.last_search_board_hash == self.board.hash && self.is_move_legal_on_live(hmv) {
                    self.stop_engine();
                    self.apply_move(hmv);
                    return;
                }
            }
            self.start_search(SearchPurpose::PlayBest);
            return;
        }
        if let Some(hmv) = self.hint_move {
            if self.last_search_board_hash == self.board.hash && self.is_move_legal_on_live(hmv) {
                self.apply_move(hmv);
                return;
            }
        }
        self.start_search(SearchPurpose::PlayBest);
    }

    fn is_move_legal_on_live(&self, mv: Move) -> bool {
        let mut b = self.board.clone();
        let mut legal = MoveList::new();
        crate::chess::movegen::generate_legal(&mut b, &mut legal);
        legal.as_slice().contains(&mv)
    }

    fn toggle_analysis(&mut self) {
        if self.editor_active {
            return;
        }
        if self.engine_thinking {
            self.stop_engine();
        } else {
            self.auto_replay = false;
            self.start_search(SearchPurpose::Analysis);
        }
    }

    fn build_search_config(&self, purpose: SearchPurpose) -> SearchConfig {
        let limits = match purpose {
            SearchPurpose::Analysis => SearchLimits::infinite(),
            SearchPurpose::Hint => {
                let ms = if self.clock_enabled() {
                    (self.clocks_ms[self.board.side.index()] as u64 / 4).clamp(1, 1800)
                } else {
                    1800
                };
                SearchLimits::fixed_time_ms(ms)
            }
            SearchPurpose::EngineMove | SearchPurpose::PlayBest => match self.ui_search_mode {
                UiSearchMode::Unlimited if purpose == SearchPurpose::PlayBest => {
                    SearchLimits::fixed_time_ms(1200)
                }
                UiSearchMode::Unlimited => SearchLimits::infinite(),
                UiSearchMode::FixedDepth => {
                    SearchLimits::fixed_depth(self.fixed_depth.clamp(1, 24))
                }
                UiSearchMode::TimedSeconds => {
                    SearchLimits::fixed_time_ms(self.timed_seconds.clamp(1, 30) * 1000)
                }
                UiSearchMode::ClockControlled => {
                    if let Some((_, inc)) = self.time_control.base_and_inc_ms() {
                        SearchLimits::clock(
                            self.clocks_ms[0].max(0.0) as u64,
                            self.clocks_ms[1].max(0.0) as u64,
                            inc,
                            inc,
                            None,
                        )
                    } else {
                        SearchLimits::fixed_time_ms(2000)
                    }
                }
            },
        };
        let strength = match purpose {
            SearchPurpose::Analysis | SearchPurpose::Hint => 100,
            SearchPurpose::EngineMove | SearchPurpose::PlayBest => self.strength,
        };
        let seed = self.game_seed
            ^ self.board.hash
            ^ (self.move_history.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (self.active_search_id.wrapping_mul(0xBF58_476D_1CE4_E5B9));
        SearchConfig {
            limits,
            strength,
            threads: self.applied_threads.clamp(1, 64),
            seed,
        }
    }

    fn maybe_start_engine_turn(&mut self) {
        if self.editor_active || self.is_game_over() {
            return;
        }
        if !self.play_mode.is_engine_turn(self.board.side) {
            return;
        }
        self.start_search(SearchPurpose::EngineMove);
    }

    fn start_search(&mut self, purpose: SearchPurpose) {
        if self.editor_active {
            return;
        }
        let budget_at = Instant::now();
        self.settle_clock(budget_at);
        let target_board = if matches!(purpose, SearchPurpose::Analysis | SearchPurpose::Hint) {
            self.search_board()
        } else {
            if self.is_game_over()
                || (purpose == SearchPurpose::PlayBest && self.view_ply.is_some())
            {
                return;
            }
            self.board.clone()
        };

        self.stop_engine();
        self.active_search_id = self.active_search_id.wrapping_add(1);
        let id = self.active_search_id;
        self.latest_search_id.store(id, Ordering::SeqCst);
        let config = self.build_search_config(purpose);
        let use_book = purpose == SearchPurpose::EngineMove
            && self.use_book
            && self.strength >= 45
            && config.limits.allow_opening_book();

        self.engine_thinking = true;
        self.analysis_active = purpose == SearchPurpose::Analysis;
        self.active_purpose = Some(purpose);
        self.last_search_board_hash = target_board.hash;
        self.last_seldepth = 0;
        if purpose != SearchPurpose::PlayBest {
            self.hint_move = None;
        }

        let _ = self.tx_engine.send(EngineCommand::StartSearch {
            id,
            board: target_board,
            budget_at,
            config,
            purpose,
            use_book,
        });
    }

    fn clock_enabled(&self) -> bool {
        self.ui_search_mode == UiSearchMode::ClockControlled
            && self.time_control != TimeControl::Unlimited
    }

    fn anchor_clock(&mut self, now: Instant) {
        self.turn_base_ms = self.clocks_ms;
        self.turn_started =
            (self.clock_enabled() && !self.editor_active && !self.is_game_over()).then_some(now);
    }

    fn settle_clock(&mut self, now: Instant) {
        if !self.clock_enabled() || self.editor_active || self.is_game_over() {
            self.turn_started = None;
            return;
        }
        let Some(start) = self.turn_started else {
            self.anchor_clock(now);
            return;
        };
        let side = self.board.side;
        let elapsed = now.saturating_duration_since(start).as_secs_f64() * 1000.0;
        self.clocks_ms[side.index()] = (self.turn_base_ms[side.index()] - elapsed).max(0.0);
        if self.clocks_ms[side.index()] == 0.0 {
            self.turn_started = None;
            self.pending_promo = None;
            self.stop_engine();
            if can_mate(&self.board, side.flip()) {
                self.timeout_winner = Some(side.flip());
            } else {
                self.status = GameStatus::DrawInsufficientMaterial;
            }
            self.sound.play(SoundKind::GameEnd);
        }
    }

    fn reset_clocks(&mut self) {
        if let Some((base, _)) = self.time_control.base_and_inc_ms() {
            self.clocks_ms = [base as f64, base as f64];
        } else {
            self.clocks_ms = [0.0, 0.0];
        }
        // PGN has no reliable per-ply clock data. A time-control change starts a new clock history.
        for pos in &mut self.positions {
            pos.clocks = self.clocks_ms;
        }
        self.anchor_clock(Instant::now());
    }

    fn set_play_mode(&mut self, mode: PlayMode) {
        if self.play_mode == mode {
            return;
        }
        self.play_mode = mode;
        if mode != PlayMode::AnalysisTwoPlayer {
            self.last_engine_mode = mode;
            self.flipped = mode == PlayMode::HumanBlack;
        }
        self.stop_engine();
        self.maybe_start_engine_turn();
    }

    fn start_new_game(&mut self, custom_board: Option<Board>) {
        self.stop_engine();
        self.auto_replay = false;
        self.game_seed = next_game_seed();
        let _ = self.tx_engine.send(EngineCommand::ClearHash);
        let b = custom_board.unwrap_or_else(Board::startpos);
        self.start_fen = b.to_fen();
        self.io_fen_input = self.start_fen.clone();
        self.positions = vec![Position::new(&b, [0.0; 2])];
        self.board = b;
        self.imported_headers.clear();
        self.declared_result = None;
        self.move_history.clear();
        self.san_history.clear();
        self.view_ply = None;
        self.timeout_winner = None;
        self.status = self.board.game_status();
        self.claimable_draw = self.board.can_claim_draw();
        self.opening_name = if self.start_fen == STARTPOS_FEN {
            None
        } else {
            Some("Custom Position".to_string())
        };
        self.selected_sq = None;
        self.selected_targets.clear();
        self.dragging_from = None;
        self.pending_promo = None;
        self.move_anim = None;
        self.hint_move = None;
        self.clear_annotations();
        self.editor_active = false;
        self.reset_clocks();
        let stm_eval = evaluate_static(&self.board, &self.nnue_ref);
        self.eval_white_cp = Self::to_white_pov(stm_eval, self.board.side);
        self.eval_bar_target = Self::cp_to_bar(self.eval_white_cp);
        self.last_depth = 0;
        self.last_seldepth = 0;
        self.last_nodes = 0;
        self.last_nps = 0;
        self.last_best_san.clear();
        self.last_pv_san.clear();
        self.last_search_board_hash = self.board.hash;
        if self.play_mode == PlayMode::HumanBlack {
            self.flipped = true;
        } else if self.play_mode == PlayMode::HumanWhite {
            self.flipped = false;
        }
        self.maybe_start_engine_turn();
    }

    fn trigger_move_anim_for_move(&mut self, board_before: &Board, mv: Move) {
        if let Some(piece) = board_before.piece_at(mv.from_sq()) {
            let rook_slide = match (mv.flags(), board_before.side) {
                (FLAG_KING_CASTLE, Color::White) => Some((7, 5, Color::White)),
                (FLAG_QUEEN_CASTLE, Color::White) => Some((0, 3, Color::White)),
                (FLAG_KING_CASTLE, Color::Black) => Some((63, 61, Color::Black)),
                (FLAG_QUEEN_CASTLE, Color::Black) => Some((56, 59, Color::Black)),
                _ => None,
            };
            self.move_anim = Some(MoveAnim {
                from: mv.from_sq(),
                to: mv.to_sq(),
                piece,
                rook_slide,
                start: Instant::now(),
            });
        }
    }

    fn step_to_ply(&mut self, target_ply: usize) {
        let max_ply = self.positions.len().saturating_sub(1);
        let clamped = target_ply.min(max_ply);
        let prev_ply = self.view_ply.unwrap_or(max_ply);
        if clamped == prev_ply {
            return;
        }
        if clamped == prev_ply + 1 {
            if let (Some(b_before), Some(&mv)) = (
                self.positions.get(prev_ply).map(|p| p.board.clone()),
                self.move_history.get(prev_ply),
            ) {
                self.trigger_move_anim_for_move(&b_before, mv);
            }
        } else if clamped + 1 == prev_ply {
            if let (Some(b_before), Some(&mv)) = (
                self.positions.get(prev_ply).map(|p| p.board.clone()),
                self.move_history.get(clamped),
            ) {
                if let Some(piece) = b_before.piece_at(mv.to_sq()) {
                    let rev_rook = match (mv.flags(), b_before.side.flip()) {
                        (FLAG_KING_CASTLE, Color::White) => Some((5, 7, Color::White)),
                        (FLAG_QUEEN_CASTLE, Color::White) => Some((3, 0, Color::White)),
                        (FLAG_KING_CASTLE, Color::Black) => Some((61, 63, Color::Black)),
                        (FLAG_QUEEN_CASTLE, Color::Black) => Some((59, 56, Color::Black)),
                        _ => None,
                    };
                    self.move_anim = Some(MoveAnim {
                        from: mv.to_sq(),
                        to: mv.from_sq(),
                        piece,
                        rook_slide: rev_rook,
                        start: Instant::now(),
                    });
                }
            }
        } else {
            self.move_anim = None;
        }

        self.view_ply = if clamped == max_ply {
            None
        } else {
            Some(clamped)
        };
        self.selected_sq = None;
        self.selected_targets.clear();
        self.scroll_pgn_to_active = true;
        self.pending_promo = None;
        self.hint_move = None;
        self.last_best_san.clear();
        self.last_pv_san.clear();
        if matches!(
            self.active_purpose,
            Some(SearchPurpose::Hint | SearchPurpose::PlayBest)
        ) {
            self.stop_engine();
        }
        if let Some(b) = self.positions.get(clamped).map(|p| &p.board) {
            let stm_eval = evaluate_static(b, &self.nnue_ref);
            self.eval_white_cp = Self::to_white_pov(stm_eval, b.side);
            self.eval_bar_target = Self::cp_to_bar(self.eval_white_cp);
            self.io_fen_input = b.to_fen();
        }
        if self.analysis_active {
            self.start_search(SearchPurpose::Analysis);
        }
    }

    fn apply_move(&mut self, mv: Move) {
        let now = Instant::now();
        self.apply_move_at(mv, now, now);
    }

    fn apply_move_at(&mut self, mv: Move, completed: Instant, received: Instant) {
        self.settle_clock(completed);
        if self.editor_active || self.is_game_over() {
            return;
        }
        if self.active_purpose == Some(SearchPurpose::Hint) {
            self.stop_engine();
        }
        let reviewing = self.view_ply.is_some();
        let board_before = self.positions.last().unwrap().board.clone();
        let mover = self.board.side;
        let san = move_to_san(&mut self.board, mv);
        let is_cap = mv.is_capture();
        let is_castle = mv.is_castle();
        let was_analyzing = self.analysis_active;
        let skip_anim = self.dragging_from.is_some();

        self.board.make_move(mv);
        self.move_history.push(mv);
        self.san_history.push(san);
        if !reviewing {
            self.io_fen_input = self.board.to_fen();
            self.scroll_pgn_to_active = true;
            self.auto_replay = false;
            if !skip_anim {
                self.trigger_move_anim_for_move(&board_before, mv);
            } else {
                self.move_anim = None;
            }
        }

        if self.clock_enabled() {
            if let Some((_, inc)) = self.time_control.base_and_inc_ms() {
                self.clocks_ms[mover.index()] += inc as f64;
            }
        }
        self.positions
            .push(Position::new(&self.board, self.clocks_ms));
        self.status = self.board.game_status();
        self.claimable_draw = self.board.can_claim_draw();
        if self.start_fen == STARTPOS_FEN {
            if let Some(name) = self.book.identify_opening(&self.board.hash_history) {
                self.opening_name = Some(name.to_string());
            }
        }

        self.anchor_clock(received);
        if self.status.is_over() {
            self.sound.play(SoundKind::GameEnd);
        } else if self.board.in_check(self.board.side) {
            self.sound.play(SoundKind::Check);
        } else if is_castle {
            self.sound.play(SoundKind::Castle);
        } else if is_cap {
            self.sound.play(SoundKind::Capture);
        } else {
            self.sound.play(SoundKind::Move);
        }

        if !reviewing {
            let stm_eval = evaluate_static(&self.board, &self.nnue_ref);
            self.eval_white_cp = Self::to_white_pov(stm_eval, self.board.side);
            self.eval_bar_target = Self::cp_to_bar(self.eval_white_cp);
            self.selected_sq = None;
            self.selected_targets.clear();
            self.dragging_from = None;
            self.pending_promo = None;
            self.hint_move = None;
            self.last_best_san.clear();
            self.last_pv_san.clear();
            self.clear_annotations();
        }
        if !self.is_game_over() {
            if was_analyzing {
                self.start_search(SearchPurpose::Analysis);
            } else {
                self.maybe_start_engine_turn();
            }
        } else {
            self.stop_engine();
        }
    }

    fn undo_turn(&mut self) {
        if self.editor_active || self.move_history.is_empty() {
            return;
        }
        let was_engine_thinking = self.active_purpose == Some(SearchPurpose::EngineMove);
        let was_analyzing = self.analysis_active;
        self.auto_replay = false;
        self.stop_engine();

        let plies_to_pop = match self.play_mode {
            PlayMode::AnalysisTwoPlayer => 1,
            PlayMode::HumanWhite | PlayMode::HumanBlack => {
                if was_engine_thinking || self.play_mode.is_engine_turn(self.board.side) {
                    1
                } else if self.move_history.len() >= 2 {
                    2
                } else {
                    1
                }
            }
        };
        for _ in 0..plies_to_pop {
            if self.move_history.pop().is_some() {
                self.san_history.pop();
                self.positions.pop();
                self.board.unmake_move();
            }
        }
        self.view_ply = None;
        self.timeout_winner = None;
        self.declared_result = None;
        self.imported_headers.remove("Termination");
        self.imported_headers.remove("Opening");
        self.imported_headers.remove("Result");
        self.clocks_ms = self.positions.last().unwrap().clocks;
        self.status = self.board.game_status();
        self.anchor_clock(Instant::now());
        self.claimable_draw = self.board.can_claim_draw();
        self.io_fen_input = self.board.to_fen();
        if self.start_fen == STARTPOS_FEN {
            self.opening_name = self
                .book
                .identify_opening(&self.board.hash_history)
                .map(|s| s.to_string());
        }
        self.selected_sq = None;
        self.selected_targets.clear();
        self.pending_promo = None;
        self.hint_move = None;
        self.move_anim = None;
        self.last_best_san.clear();
        self.last_pv_san.clear();
        let stm_eval = evaluate_static(&self.board, &self.nnue_ref);
        self.eval_white_cp = Self::to_white_pov(stm_eval, self.board.side);
        self.eval_bar_target = Self::cp_to_bar(self.eval_white_cp);
        if was_analyzing {
            self.start_search(SearchPurpose::Analysis);
        } else {
            self.maybe_start_engine_turn();
        }
    }

    fn clear_annotations(&mut self) {
        self.square_highlights.clear();
        self.arrows.clear();
        self.rmb_drag_start = None;
    }

    fn current_pgn_string(&self) -> String {
        let (w_name, b_name) = match self.play_mode {
            PlayMode::HumanWhite => ("Player", "RustInHawk"),
            PlayMode::HumanBlack => ("RustInHawk", "Player"),
            PlayMode::AnalysisTwoPlayer => ("White", "Black"),
        };
        let mut data = PgnExportData::from_game(
            &self.start_fen,
            &self.san_history,
            w_name,
            b_name,
            self.status,
            self.opening_name.as_deref(),
        );
        data.preserve_headers(&self.imported_headers);
        if let Some(r) = &self.declared_result {
            data.result.clone_from(r);
        }
        if let Some(winner) = self.timeout_winner {
            data.result = match winner {
                Color::White => "1-0".to_string(),
                Color::Black => "0-1".to_string(),
            };
        }
        export_pgn(&data)
    }

    fn enter_editor_mode(&mut self) {
        if self.editor_active {
            return;
        }
        self.stop_engine();
        self.auto_replay = false;
        self.settle_clock(Instant::now());
        self.turn_started = None;
        self.editor_board = self.search_board();
        self.editor_active = true;
        self.selected_sq = None;
        self.selected_targets.clear();
        self.dragging_from = None;
        self.pending_promo = None;
        self.clear_annotations();
    }

    fn reconfigure(&mut self, apply: impl FnOnce(&mut Self)) {
        let interrupted = self.active_purpose;
        self.stop_engine();
        self.settle_clock(Instant::now());
        apply(self);
        self.hint_move = None;
        if self.editor_active {
            return;
        }
        match interrupted {
            Some(SearchPurpose::Analysis) => self.start_search(SearchPurpose::Analysis),
            Some(SearchPurpose::EngineMove) => self.maybe_start_engine_turn(),
            _ => (),
        }
    }

    fn apply_loaded_nnue(&mut self, arc_net: Arc<NnueNet>, path_str: Option<String>, msg: &str) {
        self.reconfigure(|app| {
            app.nnue_source_label = arc_net.source_label.clone();
            app.nnue_ref = Arc::clone(&arc_net);
            if let Some(p) = path_str {
                app.nnue_path_input = p;
            }
            let _ = app.tx_engine.send(EngineCommand::LoadNnue(arc_net));
        });
        let disp = self.displayed_board();
        if disp.piece_bb(Color::White, PieceKind::King) != 0
            && disp.piece_bb(Color::Black, PieceKind::King) != 0
        {
            let stm_eval = evaluate_static(disp, &self.nnue_ref);
            self.eval_white_cp = Self::to_white_pov(stm_eval, disp.side);
            self.eval_bar_target = Self::cp_to_bar(self.eval_white_cp);
        }
        self.hint_move = None;
        self.last_depth = 0;
        self.last_seldepth = 0;
        self.last_nodes = 0;
        self.last_nps = 0;
        self.last_best_san.clear();
        self.last_pv_san.clear();
        self.set_toast(msg);
    }

    fn apply_loaded_book(
        &mut self,
        arc_book: Arc<OpeningBook>,
        path_str: Option<String>,
        enable_book: bool,
        msg: String,
    ) {
        self.book_source_label = arc_book.source_label().to_string();
        self.book = Arc::clone(&arc_book);
        if let Some(p) = path_str {
            self.book_path_input = p;
        }
        let _ = self.tx_engine.send(EngineCommand::LoadBook(arc_book));
        if enable_book {
            self.use_book = true;
        }
        self.set_toast(msg);
    }

    fn export_pgn_to_disk(&mut self) {
        let pgn = self.current_pgn_string();
        let Some(path) = rfd::FileDialog::new()
            .add_filter("PGN File", &["pgn"])
            .set_file_name("rustinhawk_game.pgn")
            .save_file()
        else {
            return;
        };
        match fs::write(&path, &pgn) {
            Ok(()) => {
                self.io_pgn_input = pgn;
                let shown = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string());
                self.set_toast(format!("Saved {}", shown));
            }
            Err(e) => self.set_error_toast(format!("Save failed: {}", e)),
        }
    }

    fn poll_engine_events(&mut self) {
        while let Ok(evt) = self.rx_engine.try_recv() {
            match evt {
                EngineEvent::HashAllocated(mb) => self.allocated_hash_mb = mb,
                EngineEvent::Progress {
                    id,
                    info,
                    root: ref_board,
                } => {
                    if id != self.active_search_id || ref_board.hash != self.displayed_board().hash
                    {
                        continue;
                    }
                    self.last_depth = info.depth;
                    self.last_seldepth = info.seldepth;
                    self.last_nodes = info.nodes;
                    self.last_nps = info.nps;
                    self.eval_white_cp = Self::to_white_pov(info.score_cp, ref_board.side);
                    self.eval_bar_target = Self::cp_to_bar(self.eval_white_cp);
                    let (best_san, pv_san) = Self::pv_to_san(&ref_board, &info.pv);
                    if !best_san.is_empty() {
                        self.last_best_san = best_san;
                    }
                    self.last_pv_san = pv_san;
                    if !info.best_move.is_none() {
                        self.hint_move = Some(info.best_move);
                        self.last_search_board_hash = ref_board.hash;
                    }
                }
                EngineEvent::Finished {
                    id,
                    result,
                    purpose,
                    from_book,
                    root: ref_board,
                    finished,
                } => {
                    if id != self.active_search_id || self.active_purpose != Some(purpose) {
                        continue;
                    }
                    self.engine_thinking = false;
                    self.analysis_active = false;
                    self.active_purpose = None;

                    let visible = ref_board.hash == self.displayed_board().hash;
                    if !visible && purpose != SearchPurpose::EngineMove {
                        continue;
                    }
                    if visible {
                        self.last_depth = result.depth;
                        self.last_nodes = result.nodes;
                        self.last_nps = result.nps;
                        self.eval_white_cp = Self::to_white_pov(result.score_cp, ref_board.side);
                        self.eval_bar_target = Self::cp_to_bar(self.eval_white_cp);
                        if from_book || (result.pv.is_empty() && !result.best_move.is_none()) {
                            let mut b_tmp = (*ref_board).clone();
                            let san = move_to_san(&mut b_tmp, result.best_move);
                            self.last_best_san = san.clone();
                            self.last_pv_san = if from_book {
                                format!("{} (Opening Book)", san)
                            } else {
                                san
                            };
                        } else {
                            let (best_san, pv_san) = Self::pv_to_san(&ref_board, &result.pv);
                            if !best_san.is_empty() {
                                self.last_best_san = best_san;
                            }
                            self.last_pv_san = pv_san;
                        }
                    }
                    match purpose {
                        SearchPurpose::Hint => {
                            if !result.best_move.is_none() {
                                self.hint_move = Some(result.best_move);
                                let san = self.last_best_san.clone();
                                self.set_toast(format!("Best move: {}", san));
                            }
                        }
                        SearchPurpose::Analysis => {
                            if !result.best_move.is_none() {
                                self.hint_move = Some(result.best_move);
                            }
                        }
                        SearchPurpose::PlayBest | SearchPurpose::EngineMove => {
                            let eligible = if purpose == SearchPurpose::EngineMove {
                                self.play_mode.is_engine_turn(self.board.side)
                            } else {
                                self.view_ply.is_none()
                            };
                            if eligible
                                && !result.best_move.is_none()
                                && !self.is_game_over()
                                && !self.editor_active
                                && ref_board.hash == self.board.hash
                                && self.is_move_legal_on_live(result.best_move)
                            {
                                self.apply_move_at(result.best_move, finished, Instant::now());
                            }
                        }
                    }
                }
            }
        }
    }

    fn update_timers_and_repaint(&mut self, ctx: &egui::Context, now: Instant) {
        // Finish piece slide animation cleanly after MOVE_ANIM_SECS.
        let mut animating_piece = false;
        if let Some(anim) = self.move_anim {
            if anim.start.elapsed().as_secs_f32() >= MOVE_ANIM_SECS {
                self.move_anim = None;
            } else {
                animating_piece = true;
            }
        }

        self.settle_clock(now);
        let clock_running = self.turn_started.is_some();

        // Auto-replay stepping forward through snapshots.
        if self.auto_replay {
            let max_ply = self.positions.len().saturating_sub(1);
            let cur_ply = self.view_ply.unwrap_or(max_ply);
            if cur_ply >= max_ply {
                self.auto_replay = false;
            } else if self.last_replay_step.elapsed().as_secs_f32() >= AUTO_REPLAY_INTERVAL_SECS {
                self.last_replay_step = now;
                self.step_to_ply(cur_ply + 1);
            }
        }

        // Expire toast overlay.
        let mut toast_active = false;
        if let Some((_, _, ts)) = &self.toast {
            if ts.elapsed().as_secs_f32() >= TOAST_DURATION_SECS {
                self.toast = None;
            } else {
                toast_active = true;
            }
        }

        let dragging =
            self.dragging_from.is_some() || self.editor_drag_from.is_some() || self.palette_drag.is_some();

        // 60 FPS repaint strictly when something is moving, fading, searching, or ticking.
        if animating_piece || dragging || toast_active || self.auto_replay || self.engine_thinking {
            ctx.request_repaint_after(Duration::from_millis(16));
        } else if clock_running {
            ctx.request_repaint_after(Duration::from_millis(80));
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() {
            return;
        }
        let mut nav_target: Option<usize> = None;
        let max_ply = self.positions.len().saturating_sub(1);

        ctx.input(|i| {
            if i.key_pressed(Key::F) {
                self.flipped = !self.flipped;
            }
            if i.key_pressed(Key::Z) && !self.editor_active {
                self.undo_turn();
            }
            if i.key_pressed(Key::H)
                && !self.editor_active
                && (!self.is_game_over() || self.view_ply.is_some())
                && !self.engine_thinking
            {
                self.start_search(SearchPurpose::Hint);
            }
            if i.key_pressed(Key::Space) && self.engine_thinking {
                self.trigger_play_best();
            }
            if i.key_pressed(Key::Escape) {
                self.pending_promo = None;
                self.selected_sq = None;
                self.selected_targets.clear();
                self.dragging_from = None;
                self.palette_drag = None;
                self.editor_drag_from = None;
                self.clear_annotations();
                self.show_new_game_modal = false;
            }
            if !self.editor_active && max_ply > 0 {
                let cur = self.view_ply.unwrap_or(max_ply);
                if i.key_pressed(Key::ArrowLeft) && cur > 0 {
                    self.auto_replay = false;
                    nav_target = Some(cur - 1);
                }
                if i.key_pressed(Key::ArrowRight) && cur < max_ply {
                    self.auto_replay = false;
                    nav_target = Some(cur + 1);
                }
                if i.key_pressed(Key::Home) {
                    self.auto_replay = false;
                    nav_target = Some(0);
                }
                if i.key_pressed(Key::End) {
                    self.auto_replay = false;
                    nav_target = Some(max_ply);
                }
            }
        });

        if let Some(t) = nav_target {
            self.step_to_ply(t);
        }
    }

    // Geometry and vector drawing helpers.
    fn sq_to_rect(&self, board_rect: Rect, sq: u8) -> Rect {
        let sq_size = board_rect.width() / 8.0;
        let f = sq_file(sq) as i32;
        let r = sq_rank(sq) as i32;
        let col = if self.flipped { 7 - f } else { f };
        let row = if self.flipped { r } else { 7 - r };
        let min = Pos2::new(
            board_rect.left() + col as f32 * sq_size,
            board_rect.top() + row as f32 * sq_size,
        );
        Rect::from_min_size(min, Vec2::splat(sq_size))
    }

    fn pos_to_sq(&self, board_rect: Rect, pos: Pos2) -> Option<u8> {
        if !board_rect.contains(pos) {
            return None;
        }
        let sq_size = board_rect.width() / 8.0;
        let col = ((pos.x - board_rect.left()) / sq_size).floor() as i32;
        let row = ((pos.y - board_rect.top()) / sq_size).floor() as i32;
        if !(0..8).contains(&col) || !(0..8).contains(&row) {
            return None;
        }
        let f = if self.flipped { 7 - col } else { col } as u8;
        let r = if self.flipped { row } else { 7 - row } as u8;
        Some(make_sq(f, r))
    }

    fn draw_vector_arrow(
        &self,
        painter: &Painter,
        board_rect: Rect,
        from: u8,
        to: u8,
        color: Color32,
    ) {
        if from == to {
            return;
        }
        let sq_size = board_rect.width() / 8.0;
        let start = self.sq_to_rect(board_rect, from).center();
        let end = self.sq_to_rect(board_rect, to).center();
        let df = (sq_file(to) as i32 - sq_file(from) as i32).abs();
        let dr = (sq_rank(to) as i32 - sq_rank(from) as i32).abs();
        let is_knight = (df == 1 && dr == 2) || (df == 2 && dr == 1);
        let shaft_w = sq_size * 0.165;
        let head_len = sq_size * 0.34;
        let head_half_w = sq_size * 0.245;
        if is_knight {
            let corner = if dr == 2 {
                Pos2::new(start.x, end.y)
            } else {
                Pos2::new(end.x, start.y)
            };
            let leg1_dir = (corner - start).normalized();
            let leg1_start = start + leg1_dir * (sq_size * 0.14);
            let leg2_dir = (end - corner).normalized();
            let shaft_end = end - leg2_dir * (head_len * 0.80);
            painter.line_segment([leg1_start, corner], Stroke::new(shaft_w, color));
            painter.circle_filled(corner, shaft_w * 0.5, color);
            painter.line_segment([corner, shaft_end], Stroke::new(shaft_w, color));
            let perp = Vec2::new(-leg2_dir.y, leg2_dir.x);
            let tip = end - leg2_dir * (sq_size * 0.06);
            let base = tip - leg2_dir * head_len;
            painter.add(Shape::convex_polygon(
                vec![tip, base + perp * head_half_w, base - perp * head_half_w],
                color,
                Stroke::NONE,
            ));
        } else {
            let delta = end - start;
            let len = delta.length();
            if len < 1.0 {
                return;
            }
            let dir = delta / len;
            let perp = Vec2::new(-dir.y, dir.x);
            let shaft_start = start + dir * (sq_size * 0.16);
            let tip = end - dir * (sq_size * 0.06);
            let base = tip - dir * head_len;
            painter.line_segment(
                [shaft_start, base + dir * (head_len * 0.16)],
                Stroke::new(shaft_w, color),
            );
            painter.add(Shape::convex_polygon(
                vec![tip, base + perp * head_half_w, base - perp * head_half_w],
                color,
                Stroke::NONE,
            ));
        }
    }

    fn card_frame(pal: &Palette) -> Frame {
        Frame::new()
            .fill(pal.panel)
            .stroke(Stroke::new(1.0_f32, pal.border))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::same(12))
    }

    fn draw_brand_badge(ui: &mut egui::Ui, pal: &Palette) {
        let (r, _) = ui.allocate_exact_size(Vec2::splat(26.0), Sense::hover());
        let p = ui.painter();
        p.rect_filled(r, CornerRadius::same(7), pal.accent);
        // Simple geometric crown emblem in accent foreground.
        let c = r.center();
        let w = 7.5;
        let pts = vec![
            Pos2::new(c.x - w, c.y + 4.5),
            Pos2::new(c.x - w, c.y - 2.5),
            Pos2::new(c.x - 3.0, c.y + 1.0),
            Pos2::new(c.x, c.y - 5.0),
            Pos2::new(c.x + 3.0, c.y + 1.0),
            Pos2::new(c.x + w, c.y - 2.5),
            Pos2::new(c.x + w, c.y + 4.5),
        ];
        p.add(Shape::closed_line(pts, Stroke::new(1.5_f32, pal.accent_fg)));
    }

    fn draw_speaker_icon(painter: &Painter, rect: Rect, muted: bool, color: Color32) {
        let c = rect.center();
        let st = Stroke::new(1.5_f32, color);
        let cone = vec![
            Pos2::new(c.x - 5.5, c.y - 2.5),
            Pos2::new(c.x - 2.5, c.y - 2.5),
            Pos2::new(c.x + 1.0, c.y - 5.5),
            Pos2::new(c.x + 1.0, c.y + 5.5),
            Pos2::new(c.x - 2.5, c.y + 2.5),
            Pos2::new(c.x - 5.5, c.y + 2.5),
        ];
        painter.add(Shape::convex_polygon(cone, color, Stroke::NONE));
        if muted {
            painter.line_segment([Pos2::new(c.x + 3.2, c.y - 2.8), Pos2::new(c.x + 7.2, c.y + 2.8)], st);
            painter.line_segment([Pos2::new(c.x + 7.2, c.y - 2.8), Pos2::new(c.x + 3.2, c.y + 2.8)], st);
        } else {
            painter.line_segment([Pos2::new(c.x + 3.4, c.y - 2.5), Pos2::new(c.x + 3.8, c.y)], st);
            painter.line_segment([Pos2::new(c.x + 3.8, c.y), Pos2::new(c.x + 3.4, c.y + 2.5)], st);
            painter.line_segment([Pos2::new(c.x + 5.9, c.y - 4.4), Pos2::new(c.x + 6.6, c.y)], st);
            painter.line_segment([Pos2::new(c.x + 6.6, c.y), Pos2::new(c.x + 5.9, c.y + 4.4)], st);
        }
    }

    fn draw_theme_icon(
        painter: &Painter,
        rect: Rect,
        mode: ThemeMode,
        color: Color32,
        bg: Color32,
    ) {
        let c = rect.center();
        let st = Stroke::new(1.5_f32, color);
        if mode == ThemeMode::Light {
            // Crescent moon indicating toggle to dark mode.
            painter.circle_filled(c, 5.3, color);
            painter.circle_filled(Pos2::new(c.x + 2.4, c.y - 2.0), 4.6, bg);
        } else {
            // Sun icon indicating toggle to light mode.
            painter.circle_filled(c, 3.3, color);
            for k in 0..8 {
                let ang = (k as f32) * std::f32::consts::FRAC_PI_4;
                let dir = Vec2::new(ang.cos(), ang.sin());
                painter.line_segment([c + dir * 5.2, c + dir * 7.2], st);
            }
        }
    }

    fn format_clock(ms: f64) -> String {
        let total_tenths = (ms / 100.0).ceil() as u64;
        let total_secs = total_tenths / 10;
        let mins = total_secs / 60;
        let secs = total_secs % 60;
        let tenths = total_tenths % 10;
        if total_secs < 20 {
            format!("{:02}:{:02}.{}", mins, secs, tenths)
        } else {
            format!("{:02}:{:02}", mins, secs)
        }
    }

    fn format_count(n: u64) -> String {
        if n >= 1_000_000 {
            format!("{:.2}M", n as f64 / 1_000_000.0)
        } else if n >= 1_000 {
            format!("{:.1}k", n as f64 / 1_000.0)
        } else {
            format!("{}", n)
        }
    }

    // Top header bar.
    fn render_header(&mut self, ctx: &egui::Context, pal: &Palette) {
        egui::TopBottomPanel::top("studio_header")
            .show_separator_line(false)
            .frame(
                Frame::new()
                    .fill(pal.canvas)
                    .inner_margin(Margin {
                        left: 12,
                        right: 12,
                        top: 10,
                        bottom: 2,
                    }),
            )
            .show(ctx, |ui| {
                Frame::new()
                    .fill(pal.panel)
                    .stroke(Stroke::new(1.0_f32, pal.border))
                    .corner_radius(CornerRadius::same(12))
                    .inner_margin(Margin::symmetric(14, 8))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            // Left: Brand emblem + title + Desktop pill.
                            Self::draw_brand_badge(ui, pal);
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new("RustInHawk")
                                    .strong()
                                    .size(16.0)
                                    .color(pal.ink),
                            );
                            Frame::new()
                                .fill(pal.subsurface)
                                .stroke(Stroke::new(1.0_f32, pal.border))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::symmetric(6, 2))
                                .show(ui, |ui| {
                                    ui.label(
                                        RichText::new("Desktop")
                                            .size(10.5)
                                            .color(pal.ink_secondary),
                                    );
                                });

                            ui.add_space(10.0);

                            // Center: Always-visible opening pill.
                            let opening_txt = if self.move_history.is_empty()
                                && self.start_fen == STARTPOS_FEN
                            {
                                "Starting Position".to_string()
                            } else {
                                self.opening_name
                                    .clone()
                                    .unwrap_or_else(|| "Custom Position".to_string())
                            };
                            let max_op_w = (ui.available_width() - 290.0).max(90.0);
                            Frame::new()
                                .fill(pal.subsurface)
                                .stroke(Stroke::new(1.0_f32, pal.border))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(Margin::symmetric(10, 3))
                                .show(ui, |ui| {
                                    ui.set_max_width(max_op_w);
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(opening_txt)
                                                .size(12.0)
                                                .color(pal.ink_secondary),
                                        )
                                        .truncate(),
                                    );
                                });

                            // Right: Quick actions.
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                // Theme toggle icon button.
                                let (t_rect, t_resp) =
                                    ui.allocate_exact_size(Vec2::splat(28.0), Sense::click());
                                let t_bg = if t_resp.hovered() {
                                    pal.control_hover
                                } else {
                                    pal.subsurface
                                };
                                ui.painter().rect(
                                    t_rect,
                                    CornerRadius::same(8),
                                    t_bg,
                                    Stroke::new(1.0_f32, pal.border),
                                    StrokeKind::Inside,
                                );
                                Self::draw_theme_icon(
                                    ui.painter(),
                                    t_rect,
                                    self.theme_mode,
                                    pal.ink,
                                    t_bg,
                                );
                                if t_resp
                                    .on_hover_text(format!(
                                        "Switch to {} mode",
                                        self.theme_mode.toggle().label()
                                    ))
                                    .clicked()
                                {
                                    self.theme_mode = self.theme_mode.toggle();
                                    self.apply_theme(ctx);
                                }

                                // Sound mute icon button.
                                let muted = self.sound.is_muted();
                                let (s_rect, s_resp) =
                                    ui.allocate_exact_size(Vec2::splat(28.0), Sense::click());
                                let s_bg = if s_resp.hovered() {
                                    pal.control_hover
                                } else {
                                    pal.subsurface
                                };
                                ui.painter().rect(
                                    s_rect,
                                    CornerRadius::same(8),
                                    s_bg,
                                    Stroke::new(1.0_f32, pal.border),
                                    StrokeKind::Inside,
                                );
                                Self::draw_speaker_icon(
                                    ui.painter(),
                                    s_rect,
                                    muted,
                                    if muted { pal.ink_muted } else { pal.ink },
                                );
                                if s_resp
                                    .on_hover_text(if muted { "Unmute sounds" } else { "Mute sounds" })
                                    .clicked()
                                {
                                    self.sound.toggle_mute();
                                }

                                // New Game button.
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("New Game").size(12.0).color(pal.ink),
                                        )
                                        .fill(pal.subsurface)
                                        .stroke(Stroke::new(1.0_f32, pal.border))
                                        .corner_radius(CornerRadius::same(8)),
                                    )
                                    .clicked()
                                {
                                    if self.move_history.is_empty() {
                                        self.start_new_game(None);
                                        self.set_toast("Started new game");
                                    } else {
                                        self.show_new_game_modal = true;
                                    }
                                }

                                // Play Engine toggle.
                                let eng_on = self.play_mode != PlayMode::AnalysisTwoPlayer;
                                let play_btn = egui::Button::new(
                                    RichText::new("Play Engine")
                                        .size(12.0)
                                        .strong()
                                        .color(if eng_on { pal.accent_fg } else { pal.ink }),
                                )
                                .fill(if eng_on { pal.accent } else { pal.subsurface })
                                .stroke(Stroke::new(
                                    1.0_f32,
                                    if eng_on { pal.accent } else { pal.border },
                                ))
                                .corner_radius(CornerRadius::same(8));
                                if ui
                                    .add(play_btn)
                                    .on_hover_text("Toggle between Play vs Engine and Free Analysis")
                                    .clicked()
                                {
                                    if eng_on {
                                        self.set_play_mode(PlayMode::AnalysisTwoPlayer);
                                        self.set_toast("Free analysis mode");
                                    } else {
                                        let target = if self.last_engine_mode
                                            == PlayMode::AnalysisTwoPlayer
                                        {
                                            PlayMode::HumanWhite
                                        } else {
                                            self.last_engine_mode
                                        };
                                        self.set_play_mode(target);
                                        self.set_toast(format!(
                                            "Engine playing {}",
                                            if target == PlayMode::HumanWhite {
                                                "Black"
                                            } else {
                                                "White"
                                            }
                                        ));
                                    }
                                }
                            });
                        });
                    });
            });
    }

    // Left column player strips and toolbar.
    fn player_label(&self, color: Color) -> String {
        let tag = if color == Color::White {
            "White"
        } else {
            "Black"
        };
        if let Some(name) = self.imported_headers.get(tag) {
            return name.clone();
        }
        match self.play_mode {
            PlayMode::HumanWhite if color == Color::Black => {
                format!("RustInHawk · {}", strength_to_elo_label(self.strength))
            }
            PlayMode::HumanBlack if color == Color::White => {
                format!("RustInHawk · {}", strength_to_elo_label(self.strength))
            }
            PlayMode::HumanWhite => "You (White)".to_string(),
            PlayMode::HumanBlack => "You (Black)".to_string(),
            PlayMode::AnalysisTwoPlayer => color.name().to_string(),
        }
    }

    fn render_player_identity(
        &self,
        ui: &mut egui::Ui,
        pal: &Palette,
        color: Color,
        display_board: &Board,
        strip_w: f32,
    ) {
        let (cap_by_white, cap_by_black, white_net) = display_board.captured_and_material();
        let captured = match color {
            Color::White => &cap_by_white,
            Color::Black => &cap_by_black,
        };
        let net_adv = match color {
            Color::White => white_net,
            Color::Black => -white_net,
        };

        let (dot_r, _) = ui.allocate_exact_size(Vec2::splat(12.0), Sense::hover());
        let dot_fill = if color == Color::White {
            Color32::from_rgb(0xFA, 0xF6, 0xEE)
        } else {
            Color32::from_rgb(0x23, 0x22, 0x26)
        };
        ui.painter()
            .circle(dot_r.center(), 5.0, dot_fill, Stroke::new(1.2_f32, pal.border_strong));

        ui.add(
            egui::Label::new(
                RichText::new(self.player_label(color))
                    .strong()
                    .size(12.5)
                    .color(pal.ink),
            )
            .truncate(),
        );

        let max_caps = if strip_w < 480.0 { 7 } else { 12 };
        let cap_sz = if strip_w < 480.0 { 12.0 } else { 14.0 };
        for &kind in captured.iter().take(max_caps) {
            let (ir, _) = ui.allocate_exact_size(Vec2::splat(cap_sz), Sense::hover());
            draw_piece(
                ui.painter(),
                ir,
                Piece::new(color.flip(), kind),
                self.piece_style,
                false,
            );
        }
        if net_adv > 0 {
            ui.label(
                RichText::new(format!("+{}", net_adv))
                    .monospace()
                    .size(11.5)
                    .strong()
                    .color(pal.ink_secondary),
            );
        }

        if self.ui_search_mode == UiSearchMode::ClockControlled
            && self.time_control != TimeControl::Unlimited
        {
            let ms = self.clocks_ms[color.index()];
            let is_active = !self.editor_active && !self.is_game_over() && self.board.side == color;
            let is_low = ms < 20_000.0;
            let bg = if is_active && is_low {
                pal.danger
            } else if is_active {
                pal.accent
            } else {
                pal.subsurface
            };
            let fg = if is_active && is_low {
                Color32::WHITE
            } else if is_active {
                pal.accent_fg
            } else {
                pal.ink
            };
            Frame::new()
                .fill(bg)
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::symmetric(7, 2))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(Self::format_clock(ms))
                            .monospace()
                            .strong()
                            .size(11.5)
                            .color(fg),
                    );
                });
        }
    }

    fn render_top_player_strip(
        &mut self,
        ui: &mut egui::Ui,
        pal: &Palette,
        color: Color,
        width: f32,
    ) {
        Frame::new()
            .fill(pal.panel)
            .stroke(Stroke::new(1.0_f32, pal.border))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.set_width((width - 22.0).max(200.0));
                ui.horizontal(|ui| {
                    self.render_player_identity(ui, pal, color, self.displayed_board(), width);
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let display_board = self.displayed_board();
                        let status_txt = self.effective_status_text(display_board);
                        let (pill_bg, pill_fg, pill_border) = if self.editor_active {
                            (
                                pal.amber.gamma_multiply(0.16),
                                pal.amber,
                                pal.amber.gamma_multiply(0.45),
                            )
                        } else if (self.view_ply.is_none() && self.is_game_over())
                            || display_board.in_check(display_board.side)
                        {
                            (
                                pal.danger.gamma_multiply(0.14),
                                pal.danger,
                                pal.danger.gamma_multiply(0.45),
                            )
                        } else if self.engine_thinking {
                            (
                                pal.status_active.gamma_multiply(0.14),
                                pal.status_active,
                                pal.status_active.gamma_multiply(0.45),
                            )
                        } else {
                            (pal.subsurface, pal.ink_secondary, pal.border)
                        };
                        Frame::new()
                            .fill(pill_bg)
                            .stroke(Stroke::new(1.0_f32, pill_border))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::symmetric(8, 2))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(status_txt)
                                        .size(11.0)
                                        .strong()
                                        .color(pill_fg),
                                );
                            });
                        if self.view_ply.is_none() && !self.editor_active && !self.is_game_over() {
                            if let Some(reason) = self.claimable_draw {
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("Claim Draw")
                                                .size(10.5)
                                                .strong()
                                                .color(pal.amber),
                                        )
                                        .fill(pal.amber.gamma_multiply(0.14))
                                        .stroke(Stroke::new(1.0_f32, pal.amber.gamma_multiply(0.45)))
                                        .corner_radius(CornerRadius::same(6)),
                                    )
                                    .on_hover_text(format!("Claim draw ({reason})"))
                                    .clicked()
                                {
                                    self.stop_engine();
                                    self.status = GameStatus::DrawAgreed;
                                    self.claimable_draw = None;
                                    self.sound.play(SoundKind::GameEnd);
                                    self.set_toast(format!("Draw claimed ({reason})"));
                                }
                            }
                        }
                    });
                });
            });
    }

    fn render_bottom_player_strip(
        &mut self,
        ui: &mut egui::Ui,
        pal: &Palette,
        color: Color,
        width: f32,
    ) {
        let max_ply = self.positions.len().saturating_sub(1);
        let active_ply = self.view_ply.unwrap_or(max_ply);

        Frame::new()
            .fill(pal.panel)
            .stroke(Stroke::new(1.0_f32, pal.border))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.set_width((width - 22.0).max(200.0));
                ui.horizontal(|ui| {
                    self.render_player_identity(ui, pal, color, self.displayed_board(), width);

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        let nav_btn = |ui: &mut egui::Ui, enabled: bool, lbl: &str, tip: &str| {
                            ui.add_enabled(
                                enabled,
                                egui::Button::new(RichText::new(lbl).size(11.5).monospace())
                                    .min_size(Vec2::new(26.0, 24.0))
                                    .corner_radius(CornerRadius::same(6)),
                            )
                            .on_hover_text(tip)
                            .clicked()
                        };

                        if nav_btn(ui, active_ply < max_ply, ">|", "Last move (End)") {
                            self.auto_replay = false;
                            self.step_to_ply(max_ply);
                        }
                        if nav_btn(ui, active_ply < max_ply, ">", "Next move (Right)") {
                            self.auto_replay = false;
                            self.step_to_ply(active_ply + 1);
                        }

                        // Auto-replay Play / Pause button.
                        let can_replay = !self.editor_active && max_ply > 0;
                        let replay_lbl = if self.auto_replay { "Pause" } else { "Play" };
                        let r_btn = egui::Button::new(
                            RichText::new(replay_lbl)
                                .size(11.0)
                                .strong()
                                .color(if self.auto_replay { pal.accent_fg } else { pal.ink }),
                        )
                        .fill(if self.auto_replay { pal.accent } else { pal.subsurface })
                        .min_size(Vec2::new(42.0, 24.0))
                        .corner_radius(CornerRadius::same(6));
                        if ui
                            .add_enabled(can_replay, r_btn)
                            .on_hover_text("Auto-replay move history")
                            .clicked()
                        {
                            if self.auto_replay {
                                self.auto_replay = false;
                            } else {
                                if active_ply >= max_ply {
                                    self.step_to_ply(0);
                                }
                                self.auto_replay = true;
                                self.last_replay_step = Instant::now();
                            }
                        }

                        if nav_btn(ui, active_ply > 0, "<", "Previous move (Left)") {
                            self.auto_replay = false;
                            self.step_to_ply(active_ply.saturating_sub(1));
                        }
                        if nav_btn(ui, active_ply > 0, "|<", "First position (Home)") {
                            self.auto_replay = false;
                            self.step_to_ply(0);
                        }

                        // Subtle divider.
                        let (sep_r, _) = ui.allocate_exact_size(Vec2::new(6.0, 18.0), Sense::hover());
                        ui.painter().line_segment(
                            [
                                Pos2::new(sep_r.center().x, sep_r.top() + 2.0),
                                Pos2::new(sep_r.center().x, sep_r.bottom() - 2.0),
                            ],
                            Stroke::new(1.0_f32, pal.border_strong),
                        );

                        if ui
                            .add_enabled(
                                !self.editor_active && !self.move_history.is_empty(),
                                egui::Button::new(RichText::new("Undo").size(11.0))
                                    .min_size(Vec2::new(38.0, 24.0))
                                    .corner_radius(CornerRadius::same(6)),
                            )
                            .on_hover_text("Undo last turn (Z)")
                            .clicked()
                        {
                            self.undo_turn();
                        }
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Flip").size(11.0))
                                    .min_size(Vec2::new(34.0, 24.0))
                                    .corner_radius(CornerRadius::same(6)),
                            )
                            .on_hover_text("Flip board (F)")
                            .clicked()
                        {
                            self.flipped = !self.flipped;
                        }
                    });
                });
            });
    }

    // Eval bar and interactive chessboard.
    fn render_eval_bar(&self, ui: &mut egui::Ui, ctx: &egui::Context, pal: &Palette, height: f32) {
        let width = 24.0;
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
        let painter = ui.painter();

        let anim_frac = ctx.animate_value_with_time(
            Id::new("rustinhawk_eval_bar_anim"),
            self.eval_bar_target,
            0.35,
        );
        if (anim_frac - self.eval_bar_target).abs() > 0.002 {
            ctx.request_repaint_after(Duration::from_millis(16));
        }

        let rounding = CornerRadius::same(10);
        painter.rect(
            rect,
            rounding,
            pal.eval_black,
            Stroke::new(1.0_f32, pal.border_strong),
            StrokeKind::Outside,
        );

        let inner = rect.shrink(1.0);
        let white_frac = anim_frac.clamp(0.0, 1.0);
        let (top_rect, top_col, bot_rect, bot_col) = if !self.flipped {
            let split_y = inner.bottom() - inner.height() * white_frac;
            (
                Rect::from_min_max(inner.left_top(), Pos2::new(inner.right(), split_y)),
                pal.eval_black,
                Rect::from_min_max(Pos2::new(inner.left(), split_y), inner.right_bottom()),
                pal.eval_white,
            )
        } else {
            let split_y = inner.top() + inner.height() * white_frac;
            (
                Rect::from_min_max(inner.left_top(), Pos2::new(inner.right(), split_y)),
                pal.eval_white,
                Rect::from_min_max(Pos2::new(inner.left(), split_y), inner.right_bottom()),
                pal.eval_black,
            )
        };
        if top_rect.height() > 0.5 {
            painter.rect_filled(
                top_rect,
                CornerRadius {
                    nw: 9,
                    ne: 9,
                    sw: if bot_rect.height() < 1.0 { 9 } else { 0 },
                    se: if bot_rect.height() < 1.0 { 9 } else { 0 },
                },
                top_col,
            );
        }
        if bot_rect.height() > 0.5 {
            painter.rect_filled(
                bot_rect,
                CornerRadius {
                    nw: if top_rect.height() < 1.0 { 9 } else { 0 },
                    ne: if top_rect.height() < 1.0 { 9 } else { 0 },
                    sw: 9,
                    se: 9,
                },
                bot_col,
            );
        }

        let mid_y = inner.center().y;
        painter.line_segment(
            [Pos2::new(inner.left(), mid_y), Pos2::new(inner.right(), mid_y)],
            Stroke::new(1.0_f32, pal.amber.gamma_multiply(0.55)),
        );

        let score_txt = if self.eval_white_cp.abs() >= MATE_THRESHOLD {
            let plies = (MATE_SCORE - self.eval_white_cp.abs()).max(0);
            format!("M{}", (plies + 1) / 2)
        } else {
            format!("{:.1}", (self.eval_white_cp.abs() as f32) / 100.0)
        };
        let white_ahead = self.eval_white_cp >= 0;
        let put_at_bottom = (white_ahead && !self.flipped) || (!white_ahead && self.flipped);
        let text_pos = if put_at_bottom {
            Pos2::new(inner.center().x, inner.bottom() - 12.0)
        } else {
            Pos2::new(inner.center().x, inner.top() + 12.0)
        };
        let text_col = if white_ahead {
            Color32::from_rgb(0x18, 0x18, 0x1B)
        } else {
            Color32::from_rgb(0xF4, 0xF4, 0xF5)
        };
        painter.text(
            text_pos,
            Align2::CENTER_CENTER,
            score_txt,
            FontId::monospace(8.5),
            text_col,
        );

        resp.on_hover_text(format!(
            "White perspective: {}",
            format_eval_score(self.eval_white_cp)
        ));
    }

    fn render_board(&mut self, ui: &mut egui::Ui, pal: &Palette, board_size: f32) -> Rect {
        let (board_rect, response) =
            ui.allocate_exact_size(Vec2::splat(board_size), Sense::click_and_drag());
        let painter = ui.painter();

        let display_board = self.displayed_board();
        let is_viewing_history = !self.editor_active && self.view_ply.is_some();
        let last_move: Option<Move> = if self.editor_active {
            None
        } else if let Some(ply) = self.view_ply {
            if ply > 0 {
                self.move_history.get(ply - 1).copied()
            } else {
                None
            }
        } else {
            self.move_history.last().copied()
        };
        let king_in_check_sq: Option<u8> =
            if !self.editor_active && display_board.in_check(display_board.side) {
                Some(display_board.king_sq(display_board.side))
            } else {
                None
            };

        let hover_sq = ui
            .ctx()
            .pointer_latest_pos()
            .and_then(|pos| self.pos_to_sq(board_rect, pos));
        let sq_size = board_size / 8.0;

        // Outer hairline border around rounded board corners.
        painter.rect_stroke(
            board_rect,
            CornerRadius::same(12),
            Stroke::new(1.0_f32, pal.board_frame),
            StrokeKind::Outside,
        );

        // 1. Squares, highlights, check glow, drag-over border, coordinates.
        for rank in 0..8u8 {
            for file in 0..8u8 {
                let sq = make_sq(file, rank);
                let rect = self.sq_to_rect(board_rect, sq);
                let is_light = ((rank + file) & 1) == 1;
                let visual_col = if self.flipped { 7 - file } else { file };
                let visual_row = if self.flipped { rank } else { 7 - rank };
                let sq_round = CornerRadius {
                    nw: if visual_col == 0 && visual_row == 0 { 11 } else { 0 },
                    ne: if visual_col == 7 && visual_row == 0 { 11 } else { 0 },
                    sw: if visual_col == 0 && visual_row == 7 { 11 } else { 0 },
                    se: if visual_col == 7 && visual_row == 7 { 11 } else { 0 },
                };

                let base_col = if is_light {
                    pal.board_light
                } else {
                    pal.board_dark
                };
                painter.rect_filled(rect, sq_round, base_col);

                if let Some(lm) = last_move {
                    if lm.from_sq() == sq || lm.to_sq() == sq {
                        painter.rect_filled(rect, sq_round, pal.last_move_tint);
                    }
                }
                if !self.editor_active && !is_viewing_history && self.selected_sq == Some(sq) {
                    painter.rect_filled(rect, sq_round, pal.selected_tint);
                }
                if let Some(ann_col) = self.square_highlights.get(&sq) {
                    painter.rect_filled(rect, sq_round, ann_col.square_fill());
                }
                if king_in_check_sq == Some(sq) {
                    // Layered soft crimson glow.
                    painter.circle_filled(
                        rect.center(),
                        sq_size * 0.48,
                        pal.check_tint.gamma_multiply(0.45),
                    );
                    painter.circle_filled(
                        rect.center(),
                        sq_size * 0.36,
                        pal.check_tint.gamma_multiply(0.65),
                    );
                }
                if (self.dragging_from.is_some()
                    || self.editor_drag_from.is_some()
                    || self.palette_drag.is_some())
                    && hover_sq == Some(sq)
                {
                    painter.rect_stroke(
                        rect.shrink(1.5),
                        sq_round,
                        Stroke::new(2.2_f32, pal.accent),
                        StrokeKind::Inside,
                    );
                }

                if self.show_coords {
                    let base_coord = if is_light {
                        pal.board_dark
                    } else {
                        pal.board_light
                    };
                    let coord_col = Color32::from_rgba_unmultiplied(
                        base_coord.r(),
                        base_coord.g(),
                        base_coord.b(),
                        204,
                    );
                    if visual_col == 0 {
                        painter.text(
                            Pos2::new(rect.left() + 4.0, rect.top() + 3.0),
                            Align2::LEFT_TOP,
                            format!("{}", rank + 1),
                            FontId::proportional((sq_size * 0.16).clamp(9.0, 12.5)),
                            coord_col,
                        );
                    }
                    if visual_row == 7 {
                        painter.text(
                            Pos2::new(rect.right() - 4.0, rect.bottom() - 2.0),
                            Align2::RIGHT_BOTTOM,
                            ((b'a' + file) as char).to_string(),
                            FontId::proportional((sq_size * 0.16).clamp(9.0, 12.5)),
                            coord_col,
                        );
                    }
                }
            }
        }

        // 2. Legal move indicators.
        if !self.editor_active && !is_viewing_history && self.pending_promo.is_none() {
            for &mv in &self.selected_targets {
                let target_sq = mv.to_sq();
                let target_rect = self.sq_to_rect(board_rect, target_sq);
                let hovered = hover_sq == Some(target_sq);
                if mv.is_capture() {
                    let stroke_w = (sq_size * 0.075).clamp(3.8, 5.5);
                    painter.circle_stroke(
                        target_rect.center(),
                        sq_size * if hovered { 0.44 } else { 0.42 },
                        Stroke::new(stroke_w, pal.legal_dot),
                    );
                } else {
                    painter.circle_filled(
                        target_rect.center(),
                        sq_size * if hovered { 0.165 } else { 0.13 },
                        pal.legal_dot,
                    );
                }
            }
        }

        // 3. Piece slide animation lookup.
        let active_anim = self.move_anim.and_then(|anim| {
            let t = (anim.start.elapsed().as_secs_f32() / MOVE_ANIM_SECS).clamp(0.0, 1.0);
            if t >= 1.0 {
                None
            } else {
                let eased = 1.0 - (1.0 - t).powi(3);
                Some((anim, eased))
            }
        });
        let anim_dest_sq = active_anim.map(|(a, _)| a.to);
        let anim_rook_dest_sq = active_anim.and_then(|(a, _)| a.rook_slide.map(|(_, to, _)| to));

        // 4. Static pieces (source dimmed to ~20% during active drag).
        let active_drag_sq = if self.editor_active {
            self.editor_drag_from
        } else {
            self.dragging_from
        };
        for sq in 0..64u8 {
            if anim_dest_sq == Some(sq) || anim_rook_dest_sq == Some(sq) {
                continue;
            }
            if let Some(piece) = display_board.piece_at(sq) {
                let rect = self.sq_to_rect(board_rect, sq).shrink(sq_size * 0.045);
                let alpha = if active_drag_sq == Some(sq) { 0.20 } else { 1.0 };
                draw_piece_alpha(painter, rect, piece, self.piece_style, false, alpha);
            }
        }

        // 5. Animated sliding piece(s).
        if let Some((anim, eased)) = active_anim {
            let p_from = self.sq_to_rect(board_rect, anim.from).center();
            let p_to = self.sq_to_rect(board_rect, anim.to).center();
            let cur_pos = Pos2::new(
                p_from.x + (p_to.x - p_from.x) * eased,
                p_from.y + (p_to.y - p_from.y) * eased,
            );
            let r = Rect::from_center_size(cur_pos, Vec2::splat(sq_size * 0.91));
            draw_piece(painter, r, anim.piece, self.piece_style, false);
            if let Some((rf, rt, rcol)) = anim.rook_slide {
                let r_from = self.sq_to_rect(board_rect, rf).center();
                let r_to = self.sq_to_rect(board_rect, rt).center();
                let cur_r = Pos2::new(
                    r_from.x + (r_to.x - r_from.x) * eased,
                    r_from.y + (r_to.y - r_from.y) * eased,
                );
                let rr = Rect::from_center_size(cur_r, Vec2::splat(sq_size * 0.91));
                draw_piece(
                    painter,
                    rr,
                    Piece::new(rcol, PieceKind::Rook),
                    self.piece_style,
                    false,
                );
            }
        }

        // 6. Best move hint arrow in accent color.
        if self.show_hint_arrow && !self.editor_active {
            if let Some(hmv) = self.hint_move {
                if self.last_search_board_hash == display_board.hash {
                    self.draw_vector_arrow(
                        painter,
                        board_rect,
                        hmv.from_sq(),
                        hmv.to_sq(),
                        pal.accent_arrow,
                    );
                }
            }
        }

        // 7. Right-click annotation arrows and live drag preview.
        for arr in &self.arrows {
            self.draw_vector_arrow(painter, board_rect, arr.from, arr.to, arr.color.arrow_fill());
        }
        if let Some((start_sq, ann_col)) = self.rmb_drag_start {
            if let Some(cur_sq) = hover_sq {
                if cur_sq != start_sq {
                    self.draw_vector_arrow(
                        painter,
                        board_rect,
                        start_sq,
                        cur_sq,
                        ann_col.arrow_fill(),
                    );
                }
            }
        }

        // 8. Floating drag ghost (~1.08x with subtle shadow).
        if let Some(from_sq) = active_drag_sq {
            if let Some(piece) = display_board.piece_at(from_sq) {
                if let Some(ptr) = ui.ctx().pointer_latest_pos() {
                    let lift_rect = Rect::from_center_size(ptr, Vec2::splat(sq_size * 1.08));
                    draw_piece(painter, lift_rect, piece, self.piece_style, true);
                }
            }
        }

        // 9. Promotion picker modal.
        if let Some(promo) = self.pending_promo {
            self.render_promotion_overlay(ui, pal, board_rect, promo);
            return board_rect;
        }

        // 10. Pointer input handling.
        if self.editor_active {
            self.handle_editor_board_input(ui, board_rect);
        } else {
            self.handle_game_board_input(ui, board_rect, &response, is_viewing_history);
        }

        board_rect
    }

    fn render_promotion_overlay(
        &mut self,
        ui: &mut egui::Ui,
        pal: &Palette,
        board_rect: Rect,
        promo: PendingPromotion,
    ) {
        let painter = ui.painter();
        painter.rect_filled(board_rect, CornerRadius::same(12), Color32::from_black_alpha(120));

        let choices = [
            PieceKind::Queen,
            PieceKind::Rook,
            PieceKind::Bishop,
            PieceKind::Knight,
        ];
        let tile = (board_rect.width() / 7.2).clamp(48.0, 68.0);
        let pad = 10.0;
        let card_size = Vec2::new(tile * 4.0 + pad * 5.0, tile + pad * 2.0 + 22.0);
        let card_rect = Rect::from_center_size(board_rect.center(), card_size);

        painter.rect(
            card_rect,
            CornerRadius::same(12),
            pal.panel,
            Stroke::new(1.5_f32, pal.accent),
            StrokeKind::Inside,
        );
        painter.text(
            Pos2::new(card_rect.center().x, card_rect.top() + 13.0),
            Align2::CENTER_CENTER,
            "Promote Pawn",
            FontId::proportional(12.0),
            pal.ink_secondary,
        );

        let mut picked: Option<PieceKind> = None;
        for (i, &kind) in choices.iter().enumerate() {
            let item_rect = Rect::from_min_size(
                Pos2::new(
                    card_rect.left() + pad + i as f32 * (tile + pad),
                    card_rect.top() + 24.0 + pad * 0.4,
                ),
                Vec2::splat(tile),
            );
            let resp = ui.interact(
                item_rect,
                ui.id().with(("promo_modal_choice", i)),
                Sense::click(),
            );
            let bg = if resp.hovered() {
                pal.accent_soft
            } else {
                pal.subsurface
            };
            let st = Stroke::new(
                if resp.hovered() { 1.5_f32 } else { 1.0_f32 },
                if resp.hovered() { pal.accent } else { pal.border },
            );
            painter.rect(item_rect, CornerRadius::same(8), bg, st, StrokeKind::Inside);
            draw_piece(
                painter,
                item_rect.shrink(tile * 0.1),
                Piece::new(promo.color, kind),
                self.piece_style,
                false,
            );
            if resp.clicked() {
                picked = Some(kind);
            }
        }

        if let Some(kind) = picked {
            self.pending_promo = None;
            if let Some(mv) = find_legal_move(&mut self.board, promo.from, promo.to, Some(kind)) {
                self.apply_move(mv);
            }
        } else if promo.await_release {
            if !ui.input(|i| i.pointer.primary_down()) {
                if let Some(p) = self.pending_promo.as_mut() {
                    p.await_release = false;
                }
            }
        } else if ui.input(|i| i.pointer.primary_clicked()) {
            if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                if !card_rect.contains(pos) {
                    self.pending_promo = None;
                }
            }
        }
    }

    fn handle_game_board_input(
        &mut self,
        ui: &mut egui::Ui,
        board_rect: Rect,
        _response: &egui::Response,
        is_viewing_history: bool,
    ) {
        let modifiers = ui.input(|i| i.modifiers);
        // Right-click square highlight toggles and drag arrows (preserved).
        if ui.input(|i| i.pointer.button_pressed(PointerButton::Secondary)) {
            if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                if let Some(sq) = self.pos_to_sq(board_rect, pos) {
                    let color = AnnotationColor::from_modifiers(modifiers);
                    self.rmb_drag_start = Some((sq, color));
                }
            }
        }
        if ui.input(|i| i.pointer.button_released(PointerButton::Secondary)) {
            if let Some((start_sq, ann_col)) = self.rmb_drag_start.take() {
                if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                    if let Some(end_sq) = self.pos_to_sq(board_rect, pos) {
                        if start_sq == end_sq {
                            if self.square_highlights.get(&start_sq) == Some(&ann_col) {
                                self.square_highlights.remove(&start_sq);
                            } else {
                                self.square_highlights.insert(start_sq, ann_col);
                            }
                        } else {
                            let arrow = BoardArrow {
                                from: start_sq,
                                to: end_sq,
                                color: ann_col,
                            };
                            if let Some(idx) = self
                                .arrows
                                .iter()
                                .position(|a| a.from == arrow.from && a.to == arrow.to)
                            {
                                if self.arrows[idx].color == arrow.color {
                                    self.arrows.remove(idx);
                                } else {
                                    self.arrows[idx].color = arrow.color;
                                }
                            } else {
                                self.arrows.push(arrow);
                            }
                        }
                    }
                }
            }
        }

        if ui.input(|i| i.pointer.button_pressed(PointerButton::Primary)) {
            if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                if board_rect.contains(pos) {
                    self.clear_annotations();
                }
            }
        }

        let human_can_move = !is_viewing_history
            && !self.is_game_over()
            && !(self.engine_thinking
                && !self.analysis_active
                && self.active_purpose != Some(SearchPurpose::Hint))
            && !self.play_mode.is_engine_turn(self.board.side);
        if !human_can_move {
            self.dragging_from = None;
            return;
        }

        if ui.input(|i| i.pointer.button_pressed(PointerButton::Primary)) {
            if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                if let Some(sq) = self.pos_to_sq(board_rect, pos) {
                    if let Some(sel_from) = self.selected_sq {
                        if self.try_execute_human_move(sel_from, sq) {
                            return;
                        }
                    }
                    if let Some(p) = self.board.piece_at(sq) {
                        if p.color == self.board.side {
                            self.selected_sq = Some(sq);
                            self.selected_targets = legal_moves_from(&mut self.board, sq);
                            self.dragging_from = Some(sq);
                            return;
                        }
                    }
                    self.selected_sq = None;
                    self.selected_targets.clear();
                }
            }
        }
        if ui.input(|i| i.pointer.button_released(PointerButton::Primary)) {
            if let Some(from_sq) = self.dragging_from.take() {
                if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                    if let Some(to_sq) = self.pos_to_sq(board_rect, pos) {
                        if to_sq != from_sq {
                            let _ = self.try_execute_human_move(from_sq, to_sq);
                        }
                    }
                }
            }
        } else if self.dragging_from.is_some()
            && !ui.input(|i| i.pointer.button_down(PointerButton::Primary))
        {
            self.dragging_from = None;
        }
    }

    fn try_execute_human_move(&mut self, from: u8, to: u8) -> bool {
        let matching: Vec<Move> = self
            .selected_targets
            .iter()
            .copied()
            .filter(|m| m.from_sq() == from && m.to_sq() == to)
            .collect();
        if matching.is_empty() {
            return false;
        }
        if matching.iter().any(|m| m.is_promotion()) {
            self.pending_promo = Some(PendingPromotion {
                from,
                to,
                color: self.board.side,
                await_release: true,
            });
            self.dragging_from = None;
            return true;
        }
        self.apply_move(matching[0]);
        true
    }

    fn handle_editor_board_input(&mut self, ui: &mut egui::Ui, board_rect: Rect) {
        if ui.input(|i| i.pointer.button_pressed(PointerButton::Secondary)) {
            if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                if let Some(sq) = self.pos_to_sq(board_rect, pos) {
                    self.editor_board.set_piece(sq, None);
                }
            }
        }
        if ui.input(|i| i.pointer.button_pressed(PointerButton::Primary)) {
            if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                if let Some(sq) = self.pos_to_sq(board_rect, pos) {
                    match self.editor_tool {
                        EditorTool::Erase => self.editor_board.set_piece(sq, None),
                        EditorTool::Move => {
                            if self.editor_board.piece_at(sq).is_some() {
                                self.editor_drag_from = Some(sq);
                            }
                        }
                        EditorTool::Piece(brush_p) => {
                            if self.editor_board.piece_at(sq).is_some() {
                                self.editor_drag_from = Some(sq);
                            } else {
                                self.editor_board.set_piece(sq, Some(brush_p));
                            }
                        }
                    }
                }
            }
        }
        if ui.input(|i| i.pointer.button_released(PointerButton::Primary)) {
            if let Some(from_sq) = self.editor_drag_from.take() {
                let moved_piece = self.editor_board.piece_at(from_sq);
                if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                    if let Some(to_sq) = self.pos_to_sq(board_rect, pos) {
                        if to_sq == from_sq {
                            if let EditorTool::Piece(bp) = self.editor_tool {
                                if moved_piece == Some(bp) {
                                    self.editor_board.set_piece(from_sq, None);
                                } else {
                                    self.editor_board.set_piece(from_sq, Some(bp));
                                }
                            }
                        } else {
                            self.editor_board.mailbox[from_sq as usize] = None;
                            self.editor_board.mailbox[to_sq as usize] = moved_piece;
                            self.editor_board.recompute_state();
                        }
                    } else {
                        self.editor_board.set_piece(from_sq, None);
                    }
                }
            }
        } else if self.editor_drag_from.is_some()
            && !ui.input(|i| i.pointer.button_down(PointerButton::Primary))
        {
            self.editor_drag_from = None;
        }
    }

    // Right column: live telemetry card and 5-tab control center.
    fn render_telemetry_card(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        Self::card_frame(pal).show(ui, |ui| {
            ui.set_width(ui.available_width());
            // Header row.
            ui.horizontal(|ui| {
                let (dot_r, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                let dot_col = if self.engine_thinking {
                    let pulse = ((ui.input(|i| i.time) * 4.5).sin() * 0.5 + 0.5) as f32;
                    pal.status_active.gamma_multiply(0.55 + 0.45 * pulse)
                } else {
                    pal.ink_muted.gamma_multiply(0.65)
                };
                ui.painter().circle_filled(dot_r.center(), 4.2, dot_col);
                ui.label(RichText::new("RustInHawk").strong().size(13.5).color(pal.ink));
                Frame::new()
                    .fill(pal.subsurface)
                    .stroke(Stroke::new(1.0_f32, pal.border))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::symmetric(6, 2))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(format!("Depth {} / {}", self.last_depth, self.last_seldepth))
                                .monospace()
                                .size(10.5)
                                .color(pal.ink_secondary),
                        );
                    });

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let running = self.engine_thinking;
                    let analyze_btn = egui::Button::new(
                        RichText::new(if running { "Stop" } else { "Analyze" })
                            .size(11.5)
                            .strong()
                            .color(if running { Color32::WHITE } else { pal.accent_fg }),
                    )
                    .fill(if running { pal.danger } else { pal.accent })
                    .corner_radius(CornerRadius::same(8));
                    if ui
                        .add_enabled(!self.editor_active, analyze_btn)
                        .clicked()
                    {
                        self.toggle_analysis();
                    }

                    if ui
                        .add_enabled(
                            !self.editor_active && !self.is_game_over() && self.view_ply.is_none(),
                            egui::Button::new(RichText::new("Play Best").size(11.5).color(pal.ink))
                                .fill(pal.subsurface)
                                .stroke(Stroke::new(1.0_f32, pal.border))
                                .corner_radius(CornerRadius::same(8)),
                        )
                        .on_hover_text("Play the engine's top move immediately")
                        .clicked()
                    {
                        self.trigger_play_best();
                    }
                });
            });

            ui.add_space(8.0);

            // 4-tile metrics row.
            let best_txt = if self.last_best_san.is_empty() {
                "—"
            } else {
                self.last_best_san.as_str()
            };
            let tiles = [
                ("Eval", format_eval_score(self.eval_white_cp)),
                ("Nodes", Self::format_count(self.last_nodes)),
                ("NPS", format!("{}/s", Self::format_count(self.last_nps))),
                ("Best", best_txt.to_string()),
            ];
            let gap = 6.0;
            let tile_w = ((ui.available_width() - gap * 3.0) / 4.0).max(60.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for (label, value) in tiles {
                    Frame::new()
                        .fill(pal.subsurface)
                        .stroke(Stroke::new(1.0_f32, pal.border))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(8, 6))
                        .show(ui, |ui| {
                            ui.set_width((tile_w - 18.0).max(40.0));
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 1.0;
                                ui.label(
                                    RichText::new(label)
                                        .size(10.0)
                                        .color(pal.ink_muted),
                                );
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(value)
                                            .monospace()
                                            .strong()
                                            .size(12.5)
                                            .color(pal.ink),
                                    )
                                    .truncate(),
                                );
                            });
                        });
                }
            });

            ui.add_space(7.0);

            // PV line strip.
            Frame::new()
                .fill(pal.subsurface)
                .stroke(Stroke::new(1.0_f32, pal.border))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(9, 6))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        Frame::new()
                            .fill(pal.panel)
                            .stroke(Stroke::new(1.0_f32, pal.border))
                            .corner_radius(CornerRadius::same(5))
                            .inner_margin(Margin::symmetric(5, 1))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(format_eval_score(self.eval_white_cp))
                                        .monospace()
                                        .strong()
                                        .size(10.5)
                                        .color(pal.ink),
                                );
                            });
                        let pv_txt = if self.last_pv_san.is_empty() {
                            "No principal variation yet — press Analyze."
                        } else {
                            self.last_pv_san.as_str()
                        };
                        ui.label(
                            RichText::new(pv_txt)
                                .monospace()
                                .size(11.0)
                                .color(if self.last_pv_san.is_empty() {
                                    pal.ink_muted
                                } else {
                                    pal.ink_secondary
                                }),
                        );
                    });
                });
        });
    }

    fn render_control_center(&mut self, ctx: &egui::Context, ui: &mut egui::Ui, pal: &Palette) {
        let rem_h = ui.available_height().max(260.0);
        Self::card_frame(pal).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.set_min_height((rem_h - 26.0).max(220.0));

            // 5-button segmented tab bar.
            let gap = 4.0;
            let tab_w = ((ui.available_width() - 8.0 - gap * 4.0) / 5.0).max(44.0);
            Frame::new()
                .fill(pal.subsurface)
                .stroke(Stroke::new(1.0_f32, pal.border))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::same(3))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = gap;
                        for (tab, label) in ControlTab::ALL {
                            let active = self.active_tab == tab;
                            let btn = egui::Button::new(
                                RichText::new(label)
                                    .size(11.5)
                                    .strong()
                                    .color(if active { pal.accent_fg } else { pal.ink_secondary }),
                            )
                            .fill(if active { pal.accent } else { Color32::TRANSPARENT })
                            .stroke(Stroke::NONE)
                            .min_size(Vec2::new(tab_w - 2.0, 26.0))
                            .corner_radius(CornerRadius::same(6));
                            if ui.add(btn).clicked() {
                                self.active_tab = tab;
                            }
                        }
                    });
                });

            ui.add_space(10.0);

            match self.active_tab {
                ControlTab::Pgn => self.render_tab_pgn(ui, pal),
                ControlTab::Editor => self.render_tab_editor(ui, pal),
                ControlTab::Engine => self.render_tab_engine(ui, pal),
                ControlTab::Io => self.render_tab_io(ui, pal),
                ControlTab::Style => self.render_tab_style(ctx, ui, pal),
            }
        });
    }

    fn render_tab_pgn(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Move History")
                    .strong()
                    .size(12.5)
                    .color(pal.ink),
            );
            ui.label(
                RichText::new(format!("({} plies)", self.san_history.len()))
                    .size(11.0)
                    .color(pal.ink_muted),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .add(
                        egui::Button::new(RichText::new("Copy FEN").size(11.0))
                            .corner_radius(CornerRadius::same(6)),
                    )
                    .clicked()
                {
                    let fen = self.displayed_board().to_fen();
                    self.copy_to_clipboard(&fen, "Copied FEN to clipboard");
                }
                if ui
                    .add(
                        egui::Button::new(RichText::new("Copy PGN").size(11.0))
                            .corner_radius(CornerRadius::same(6)),
                    )
                    .clicked()
                {
                    let pgn = self.current_pgn_string();
                    self.copy_to_clipboard(&pgn, "Copied PGN to clipboard");
                }
            });
        });

        ui.add_space(6.0);
        let max_ply = self.positions.len().saturating_sub(1);
        let active_ply = self.view_ply.unwrap_or(max_ply);
        let start_board = &self.positions[0].board;
        let starts_black = start_board.side == Color::Black;
        let first_move_num = start_board.fullmove_number as usize;

        let scroll_h = (ui.available_height() - 62.0).max(120.0);
        let mut clicked_ply: Option<usize> = None;

        Frame::new()
            .fill(pal.subsurface.gamma_multiply(0.5))
            .stroke(Stroke::new(1.0_f32, pal.border))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(8))
            .show(ui, |ui| {
                ScrollArea::vertical()
                    .id_salt("studio_pgn_scroll")
                    .max_height(scroll_h)
                    .min_scrolled_height(scroll_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if self.san_history.is_empty() {
                            ui.label(
                                RichText::new("No moves played yet.")
                                    .italics()
                                    .size(12.0)
                                    .color(pal.ink_muted),
                            );
                            return;
                        }
                        let mut rows: Vec<(usize, Option<(usize, &str)>, Option<(usize, &str)>)> =
                            Vec::new();
                        let mut idx = 0usize;
                        let mut mnum = first_move_num;
                        if starts_black && idx < self.san_history.len() {
                            rows.push((mnum, None, Some((1, self.san_history[0].as_str()))));
                            idx = 1;
                            mnum += 1;
                        }
                        while idx < self.san_history.len() {
                            let w = Some((idx + 1, self.san_history[idx].as_str()));
                            let b = (idx + 1 < self.san_history.len())
                                .then(|| (idx + 2, self.san_history[idx + 1].as_str()));
                            rows.push((mnum, w, b));
                            idx += 2;
                            mnum += 1;
                        }
                        let col_w = ((ui.available_width() - 62.0) / 2.0).max(66.0);
                        egui::Grid::new("studio_pgn_grid")
                            .num_columns(3)
                            .spacing([8.0, 4.0])
                            .show(ui, |ui| {
                                for (move_no, w_cell, b_cell) in rows {
                                    ui.add_sized(
                                        [32.0, 22.0],
                                        egui::Label::new(
                                            RichText::new(format!("{}.", move_no))
                                                .monospace()
                                                .size(11.5)
                                                .color(pal.ink_muted),
                                        ),
                                    );
                                    for cell in [w_cell, b_cell] {
                                        if let Some((ply, san)) = cell {
                                            let is_cur = active_ply == ply;
                                            let btn = egui::Button::new(
                                                RichText::new(san)
                                                    .monospace()
                                                    .size(12.0)
                                                    .strong()
                                                    .color(if is_cur {
                                                        pal.accent_fg
                                                    } else {
                                                        pal.ink
                                                    }),
                                            )
                                            .fill(if is_cur {
                                                pal.accent
                                            } else {
                                                Color32::TRANSPARENT
                                            })
                                            .stroke(Stroke::NONE)
                                            .min_size(Vec2::new(col_w, 22.0))
                                            .corner_radius(CornerRadius::same(5));
                                            let resp = ui.add(btn);
                                            if is_cur && self.scroll_pgn_to_active {
                                                resp.scroll_to_me(Some(Align::Center));
                                            }
                                            if resp.clicked() {
                                                clicked_ply = Some(ply);
                                            }
                                        } else {
                                            ui.add_sized(
                                                [col_w, 22.0],
                                                egui::Label::new(
                                                    RichText::new("…")
                                                        .monospace()
                                                        .color(pal.ink_muted),
                                                ),
                                            );
                                        }
                                    }
                                    ui.end_row();
                                }
                            });
                    });
            });
        self.scroll_pgn_to_active = false;
        if let Some(ply) = clicked_ply {
            self.auto_replay = false;
            self.step_to_ply(ply);
        }

        ui.add_space(6.0);
        // Compact read-only Live FEN strip.
        let mut live_fen = self.displayed_board().to_fen();
        ui.horizontal(|ui| {
            ui.label(RichText::new("FEN").size(10.5).strong().color(pal.ink_muted));
            ui.add(
                egui::TextEdit::singleline(&mut live_fen)
                    .font(egui::TextStyle::Monospace)
                    .desired_width(ui.available_width()),
            );
        });
    }

    fn render_tab_editor(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ScrollArea::vertical()
            .id_salt("studio_editor_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                Frame::new()
                    .inner_margin(Margin {
                        left: 2,
                        right: 12,
                        top: 4,
                        bottom: 8,
                    })
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            let btn = egui::Button::new(
                                RichText::new(if self.editor_active {
                                    "Exit Editor"
                                } else {
                                    "Enable Editor"
                                })
                                .strong()
                                .color(if self.editor_active {
                                    Color32::WHITE
                                } else {
                                    pal.accent_fg
                                }),
                            )
                            .fill(if self.editor_active {
                                pal.amber
                            } else {
                                pal.accent
                            })
                            .corner_radius(CornerRadius::same(8));
                            if ui.add(btn).clicked() {
                                if !self.editor_active {
                                    self.enter_editor_mode();
                                } else {
                                    self.editor_active = false;
                                    self.anchor_clock(Instant::now());
                                    self.maybe_start_engine_turn();
                                    self.palette_drag = None;
                                    self.editor_drag_from = None;
                                }
                            }
                            ui.label(
                                RichText::new("Click to place or drag onto board")
                                    .size(11.0)
                                    .color(pal.ink_muted),
                            );
                        });

                        ui.add_space(8.0);
                        let piece_order = [
                            PieceKind::King,
                            PieceKind::Queen,
                            PieceKind::Rook,
                            PieceKind::Bishop,
                            PieceKind::Knight,
                            PieceKind::Pawn,
                        ];
                        for color in [Color::White, Color::Black] {
                            ui.label(
                                RichText::new(format!("{} Pieces", color.name()))
                                    .size(11.0)
                                    .color(pal.ink_secondary),
                            );
                            ui.horizontal(|ui| {
                                let tile = ((ui.available_width() - 30.0) / 6.0).clamp(32.0, 48.0);
                                for &kind in &piece_order {
                                    let piece = Piece::new(color, kind);
                                    let is_sel = self.editor_tool == EditorTool::Piece(piece);
                                    let (r, resp) = ui.allocate_exact_size(
                                        Vec2::splat(tile),
                                        Sense::click_and_drag(),
                                    );
                                    let bg = if is_sel {
                                        pal.accent_soft
                                    } else if resp.hovered() {
                                        pal.control_hover
                                    } else {
                                        pal.subsurface
                                    };
                                    let st = Stroke::new(
                                        if is_sel { 2.0_f32 } else { 1.0_f32 },
                                        if is_sel { pal.accent } else { pal.border },
                                    );
                                    ui.painter()
                                        .rect(r, CornerRadius::same(8), bg, st, StrokeKind::Inside);
                                    draw_piece(
                                        ui.painter(),
                                        r.shrink(3.0),
                                        piece,
                                        self.piece_style,
                                        false,
                                    );
                                    if resp.clicked() || resp.drag_started() {
                                        self.editor_tool = EditorTool::Piece(piece);
                                        self.enter_editor_mode();
                                    }
                                    if resp.drag_started() {
                                        self.palette_drag = Some(piece);
                                    }
                                }
                            });
                            ui.add_space(4.0);
                        }

                        // Move & Erase tools.
                        ui.horizontal(|ui| {
                            for (tool, lbl) in [(EditorTool::Move, "Move"), (EditorTool::Erase, "Erase")] {
                                let active = self.editor_tool == tool;
                                let fill = if active {
                                    if tool == EditorTool::Erase {
                                        pal.danger
                                    } else {
                                        pal.accent
                                    }
                                } else {
                                    pal.subsurface
                                };
                                let fg = if active {
                                    if tool == EditorTool::Erase {
                                        Color32::WHITE
                                    } else {
                                        pal.accent_fg
                                    }
                                } else {
                                    pal.ink
                                };
                                if ui
                                    .add(
                                        egui::Button::new(RichText::new(lbl).size(11.5).strong().color(fg))
                                            .fill(fill)
                                            .corner_radius(CornerRadius::same(8)),
                                    )
                                    .clicked()
                                {
                                    self.editor_tool = tool;
                                    self.enter_editor_mode();
                                }
                            }
                        });

                        ui.add_space(8.0);
                        ui.separator();
                        ui.add_space(6.0);

                        // Side to move & castling rights.
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Side to Move:").size(11.5).color(pal.ink_secondary));
                            for side in [Color::White, Color::Black] {
                                let active = self.editor_board.side == side;
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(side.name())
                                                .size(11.5)
                                                .color(if active { pal.accent_fg } else { pal.ink }),
                                        )
                                        .fill(if active { pal.accent } else { pal.subsurface })
                                        .corner_radius(CornerRadius::same(6)),
                                    )
                                    .clicked()
                                {
                                    self.editor_board.side = side;
                                    self.editor_board.recompute_state();
                                }
                            }
                        });

                        ui.add_space(4.0);
                        ui.label(RichText::new("Castling Rights").size(11.0).color(pal.ink_secondary));
                        let mut wk = (self.editor_board.castling & CASTLE_WK) != 0;
                        let mut wq = (self.editor_board.castling & CASTLE_WQ) != 0;
                        let mut bk = (self.editor_board.castling & CASTLE_BK) != 0;
                        let mut bq = (self.editor_board.castling & CASTLE_BQ) != 0;
                        let mut changed = false;
                        ui.horizontal_wrapped(|ui| {
                            changed |= ui.checkbox(&mut wk, "W O-O").changed();
                            changed |= ui.checkbox(&mut wq, "W O-O-O").changed();
                            changed |= ui.checkbox(&mut bk, "B O-O").changed();
                            changed |= ui.checkbox(&mut bq, "B O-O-O").changed();
                        });
                        if changed {
                            self.editor_board.castling = (if wk { CASTLE_WK } else { 0 })
                                | (if wq { CASTLE_WQ } else { 0 })
                                | (if bk { CASTLE_BK } else { 0 })
                                | (if bq { CASTLE_BQ } else { 0 });
                            self.editor_board.recompute_state();
                        }

                        ui.add_space(10.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .add(egui::Button::new("Start Pos").corner_radius(CornerRadius::same(8)))
                                .clicked()
                            {
                                self.enter_editor_mode();
                                self.editor_board = Board::startpos();
                            }
                            if ui
                                .add(egui::Button::new("Clear Board").corner_radius(CornerRadius::same(8)))
                                .clicked()
                            {
                                self.enter_editor_mode();
                                self.editor_board = Board::empty();
                            }
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Play / Analyze")
                                            .strong()
                                            .color(pal.accent_fg),
                                    )
                                    .fill(pal.accent)
                                    .corner_radius(CornerRadius::same(8)),
                                )
                                .clicked()
                            {
                                match self.editor_board.validate_custom_position() {
                                    Ok(()) => {
                                        let mut ready = self.editor_board.clone();
                                        ready.recompute_state();
                                        self.start_new_game(Some(ready));
                                        self.set_toast("Loaded custom position");
                                    }
                                    Err(err) => self.set_error_toast(err),
                                }
                            }
                        });
                    });
            });
    }

    fn render_tab_engine(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ScrollArea::vertical()
            .id_salt("studio_engine_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                Frame::new()
                    .inner_margin(Margin {
                        left: 2,
                        right: 12,
                        top: 6,
                        bottom: 10,
                    })
                    .show(ui, |ui| {
                        let content_w = ui.available_width();
                        ui.spacing_mut().slider_width = (content_w - 86.0).clamp(100.0, 320.0);

                        // Engine Plays As segmented selector.
                        ui.label(
                            RichText::new("Engine Plays As")
                                .size(11.5)
                                .color(pal.ink_secondary),
                        );
                        ui.horizontal(|ui| {
                            let gap = 6.0;
                            let w = ((ui.available_width() - gap * 2.0) / 3.0).max(60.0);
                            ui.spacing_mut().item_spacing.x = gap;
                            for (mode, lbl) in [
                                (PlayMode::AnalysisTwoPlayer, "Analysis"),
                                (PlayMode::HumanWhite, "Black"),
                                (PlayMode::HumanBlack, "White"),
                            ] {
                                let active = self.play_mode == mode;
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(lbl)
                                                .size(11.5)
                                                .strong()
                                                .color(if active { pal.accent_fg } else { pal.ink }),
                                        )
                                        .fill(if active { pal.accent } else { pal.subsurface })
                                        .min_size(Vec2::new(w, 26.0))
                                        .corner_radius(CornerRadius::same(7)),
                                    )
                                    .clicked()
                                {
                                    self.set_play_mode(mode);
                                }
                            }
                        });

                        ui.add_space(10.0);

                        // Strength slider.
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Strength").size(11.5).color(pal.ink_secondary));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(strength_to_elo_label(self.strength))
                                        .monospace()
                                        .strong()
                                        .size(11.5)
                                        .color(pal.ink),
                                );
                            });
                        });
                        ui.add(egui::Slider::new(&mut self.strength, 0..=100).suffix("%"));

                        // Hash slider (commits only after drag ends or click/key changes).
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Hash (MiB)")
                                    .size(11.5)
                                    .color(pal.ink_secondary),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(format!("{} requested / {} MiB allocated", self.hash_mb,self.allocated_hash_mb))
                                        .monospace()
                                        .strong()
                                        .size(11.5)
                                        .color(pal.ink),
                                );
                            });
                        });
                        let hash_resp = ui.add(
                            egui::Slider::new(&mut self.hash_mb, 16..=1024).logarithmic(true),
                        );
                        if !hash_resp.dragged() && self.hash_mb != self.last_applied_hash_mb {
                            self.last_applied_hash_mb = self.hash_mb;
                            self.reconfigure(|app| { let _ = app.tx_engine.send(EngineCommand::SetHash(app.hash_mb)); });
                        }

                        // Threads slider.
                        ui.add_space(6.0);
                        let detected = thread::available_parallelism()
                            .map(|n| n.get())
                            .unwrap_or(4);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Threads").size(11.5).color(pal.ink_secondary));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(format!("{} ({} logical)", self.threads, detected))
                                        .monospace()
                                        .size(11.0)
                                        .color(pal.ink),
                                );
                            });
                        });
                        let response = ui.add(egui::Slider::new(&mut self.threads, 1..=64));
                        if !response.dragged() && self.threads != self.applied_threads {
                            self.reconfigure(|app| {
                                app.applied_threads = app.threads;
                                let _ = app.tx_engine.send(EngineCommand::SetThreads(app.threads));
                            });
                        }
                        let mut mode = self.ui_search_mode;
                        let mut control = self.time_control;

                        // Search mode & time control.
                        ui.add_space(8.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new("Search Mode")
                                    .size(11.5)
                                    .color(pal.ink_secondary),
                            );
                            egui::ComboBox::from_id_salt("studio_search_mode")
                                .selected_text(self.ui_search_mode.label())
                                .width(135.0)
                                .show_ui(ui, |ui| {
                                    for m in [
                                        UiSearchMode::Unlimited,
                                        UiSearchMode::FixedDepth,
                                        UiSearchMode::TimedSeconds,
                                        UiSearchMode::ClockControlled,
                                    ] {
                                        ui.selectable_value(&mut mode, m, m.label());
                                    }
                                });
                        });
                        match mode {
                            UiSearchMode::FixedDepth => {
                                ui.add(
                                    egui::Slider::new(&mut self.fixed_depth, 1..=24)
                                        .prefix("Depth "),
                                );
                            }
                            UiSearchMode::TimedSeconds => {
                                ui.add(
                                    egui::Slider::new(&mut self.timed_seconds, 1..=30)
                                        .suffix(" s / move"),
                                );
                            }
                            UiSearchMode::ClockControlled => {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("Clock")
                                            .size(11.5)
                                            .color(pal.ink_secondary),
                                    );
                                    egui::ComboBox::from_id_salt("studio_clock_tc")
                                        .selected_text(self.time_control.label())
                                        .width(120.0)
                                        .show_ui(ui, |ui| {
                                            for tc in TimeControl::ALL {
                                                ui.selectable_value(&mut control,tc,tc.label());
                                            }
                                        });
                                });
                            }
                            UiSearchMode::Unlimited => {
                                ui.label(
                                    RichText::new("Runs until stopped or Play Best is pressed.")
                                        .size(11.0)
                                        .color(pal.ink_muted),
                                );
                            }
                        }

                        if mode != self.ui_search_mode || control != self.time_control {
                            self.reconfigure(|app| {
                                app.ui_search_mode = mode;
                                if control != app.time_control {
                                    app.time_control = control;
                                    app.reset_clocks();
                                } else {
                                    app.anchor_clock(Instant::now());
                                }
                            });
                        }
                        ui.add_space(8.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .add(
                                    egui::Button::new("Clear Hash")
                                        .corner_radius(CornerRadius::same(8)),
                                )
                                .clicked()
                            {
                                self.reconfigure(|app| { let _ = app.tx_engine.send(EngineCommand::ClearHash); });
                                self.set_toast("Cleared hash & histories");
                            }
                            if ui
                                .add(
                                    egui::Button::new("Reset Defaults")
                                        .corner_radius(CornerRadius::same(8)),
                                )
                                .clicked()
                            {
                                self.reconfigure(|app| {
                                app.strength = 100;
                                app.hash_mb = 64;
                                app.last_applied_hash_mb = 64;
                                app.threads = detected.clamp(1, 16);
                                app.ui_search_mode = UiSearchMode::TimedSeconds;
                                app.timed_seconds = 2;
                                app.fixed_depth = 12;
                                app.time_control = TimeControl::Unlimited;
                                app.show_hint_arrow = true;
                                app.show_eval_bar = true;
                                app.use_book = true;
                                app.reset_clocks();
                                app.applied_threads = app.threads;
                                let _ = app.tx_engine.send(EngineCommand::SetThreads(app.threads));
                                let _ = app.tx_engine.send(EngineCommand::SetHash(app.hash_mb));
                                });
                                self.set_toast("Engine settings reset");
                            }
                        });

                        ui.add_space(8.0);
                        ui.separator();
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.checkbox(&mut self.show_hint_arrow, "Best Move Arrow");
                            ui.checkbox(&mut self.show_eval_bar, "Eval Bar");
                            ui.checkbox(&mut self.use_book, "OwnBook");
                        });

                        ui.add_space(8.0);

                        // EvalFile sub-card with native file dialog.
                        let nnue_badge = Path::new(&self.nnue_source_label)
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| self.nnue_source_label.clone());
                        Frame::new()
                            .fill(pal.subsurface.gamma_multiply(0.55))
                            .stroke(Stroke::new(1.0_f32, pal.border))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::same(8))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("EvalFile (TTNN v2 .nnue)")
                                            .size(11.0)
                                            .strong()
                                            .color(pal.ink),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(&nnue_badge)
                                                    .monospace()
                                                    .size(10.0)
                                                    .color(pal.ink_muted),
                                            )
                                            .truncate(),
                                        )
                                        .on_hover_text(format!(
                                            "Active: {} (CPU NNUE; GUI renderer: {} wgpu)",
                                            self.nnue_source_label, self.adapter_name
                                        ));
                                    });
                                });
                                ui.add_space(4.0);
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.nnue_path_input)
                                        .hint_text("Optional path or use Browse / Load…")
                                        .font(egui::TextStyle::Monospace)
                                        .desired_width(ui.available_width()),
                                );
                                ui.add_space(4.0);
                                ui.horizontal_wrapped(|ui| {
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("Browse / Load…")
                                                    .size(11.0)
                                                    .strong()
                                                    .color(pal.accent_fg),
                                            )
                                            .fill(pal.accent)
                                            .corner_radius(CornerRadius::same(6)),
                                        )
                                        .clicked()
                                    {
                                        if let Some(path) = rfd::FileDialog::new()
                                            .add_filter("NNUE Weights", &["nnue"])
                                            .pick_file()
                                        {
                                            match NnueNet::load_from_file(&path) {
                                                Ok(net) => {
                                                    let shown = path.display().to_string();
                                                    self.apply_loaded_nnue(
                                                        Arc::new(net),
                                                        Some(shown),
                                                        "Loaded NNUE weights",
                                                    );
                                                }
                                                Err(e) => self.set_error_toast(e),
                                            }
                                        }
                                    }
                                    if !self.nnue_path_input.trim().is_empty()
                                        && ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new("Load Path").size(11.0),
                                                )
                                                .corner_radius(CornerRadius::same(6)),
                                            )
                                            .clicked()
                                    {
                                        let p = self.nnue_path_input.trim().trim_matches('"');
                                        match NnueNet::load_from_file(Path::new(p)) {
                                            Ok(net) => {
                                                self.apply_loaded_nnue(
                                                    Arc::new(net),
                                                    None,
                                                    "Loaded NNUE weights",
                                                );
                                            }
                                            Err(e) => self.set_error_toast(e),
                                        }
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new(RichText::new("Default").size(11.0))
                                                .corner_radius(CornerRadius::same(6)),
                                        )
                                        .clicked()
                                    {
                                        self.apply_loaded_nnue(
                                            NnueNet::embedded(),
                                            Some(String::new()),
                                            "Restored embedded NNUE",
                                        );
                                    }
                                });
                            });

                        ui.add_space(6.0);

                        // BookFile sub-card with native file dialog.
                        let book_badge = Path::new(&self.book_source_label)
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| self.book_source_label.clone());
                        Frame::new()
                            .fill(pal.subsurface.gamma_multiply(0.55))
                            .stroke(Stroke::new(1.0_f32, pal.border))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::same(8))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("BookFile (Polyglot .bin)")
                                            .size(11.0)
                                            .strong()
                                            .color(pal.ink),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(&book_badge)
                                                    .monospace()
                                                    .size(10.0)
                                                    .color(pal.ink_muted),
                                            )
                                            .truncate(),
                                        )
                                        .on_hover_text(format!("Active: {}", self.book_source_label));
                                    });
                                });
                                ui.add_space(4.0);
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.book_path_input)
                                        .hint_text("Optional path or use Browse / Load…")
                                        .font(egui::TextStyle::Monospace)
                                        .desired_width(ui.available_width()),
                                );
                                ui.add_space(4.0);
                                ui.horizontal_wrapped(|ui| {
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("Browse / Load…")
                                                    .size(11.0)
                                                    .strong()
                                                    .color(pal.accent_fg),
                                            )
                                            .fill(pal.accent)
                                            .corner_radius(CornerRadius::same(6)),
                                        )
                                        .clicked()
                                    {
                                        if let Some(path) = rfd::FileDialog::new()
                                            .add_filter("Polyglot Opening Book", &["bin"])
                                            .pick_file()
                                        {
                                            match OpeningBook::with_polyglot_file(&path) {
                                                Ok(new_book) => {
                                                    let shown = path.display().to_string();
                                                    self.apply_loaded_book(
                                                        Arc::new(new_book),
                                                        Some(shown),
                                                        true,
                                                        "Loaded Polyglot book".to_string(),
                                                    );
                                                }
                                                Err(e) => self.set_error_toast(e),
                                            }
                                        }
                                    }
                                    if !self.book_path_input.trim().is_empty()
                                        && ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new("Load Path").size(11.0),
                                                )
                                                .corner_radius(CornerRadius::same(6)),
                                            )
                                            .clicked()
                                    {
                                        let p = self.book_path_input.trim().trim_matches('"');
                                        match OpeningBook::with_polyglot_file(Path::new(p)) {
                                            Ok(new_book) => {
                                                self.apply_loaded_book(
                                                    Arc::new(new_book),
                                                    None,
                                                    true,
                                                    "Loaded Polyglot book".to_string(),
                                                );
                                            }
                                            Err(e) => self.set_error_toast(e),
                                        }
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new(RichText::new("Auto").size(11.0))
                                                .corner_radius(CornerRadius::same(6)),
                                        )
                                        .clicked()
                                    {
                                        let arc_book = Arc::new(OpeningBook::new());
                                        let lbl = arc_book.source_label().to_string();
                                        self.apply_loaded_book(
                                            arc_book,
                                            Some(String::new()),
                                            false,
                                            format!("Book: {}", lbl),
                                        );
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new(RichText::new("Built-in").size(11.0))
                                                .corner_radius(CornerRadius::same(6)),
                                        )
                                        .clicked()
                                    {
                                        self.apply_loaded_book(
                                            Arc::new(OpeningBook::embedded_only()),
                                            Some(String::new()),
                                            false,
                                            "Using built-in opening book".to_string(),
                                        );
                                    }
                                });
                            });

                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(format!("Eval: CPU NNUE · {}", self.nnue_source_label))
                                .size(10.5)
                                .color(pal.ink_muted),
                        )
                        .on_hover_text(format!(
                            "GUI renderer adapter: {} (wgpu). Search NNUE inference always runs on CPU.",
                            self.adapter_name
                        ));
                    });
            });
    }

    fn render_tab_io(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ScrollArea::vertical()
            .id_salt("studio_io_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                Frame::new()
                    .inner_margin(Margin {
                        left: 2,
                        right: 12,
                        top: 4,
                        bottom: 8,
                    })
                    .show(ui, |ui| {
                        // FEN Card.
                        Frame::new()
                            .fill(pal.subsurface.gamma_multiply(0.5))
                            .stroke(Stroke::new(1.0_f32, pal.border))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::same(10))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(RichText::new("FEN").strong().size(12.0).color(pal.ink));
                                ui.add_space(4.0);
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.io_fen_input)
                                        .font(egui::TextStyle::Monospace)
                                        .desired_width(ui.available_width()),
                                );
                                ui.add_space(6.0);
                                ui.horizontal_wrapped(|ui| {
                                    if ui
                                        .add(
                                            egui::Button::new("Copy FEN")
                                                .corner_radius(CornerRadius::same(6)),
                                        )
                                        .clicked()
                                    {
                                        let fen = self.displayed_board().to_fen();
                                        self.io_fen_input = fen.clone();
                                        self.copy_to_clipboard(&fen, "Copied FEN to clipboard");
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("Import FEN")
                                                    .strong()
                                                    .color(pal.accent_fg),
                                            )
                                            .fill(pal.accent)
                                            .corner_radius(CornerRadius::same(6)),
                                        )
                                        .clicked()
                                    {
                                        match Board::from_fen(self.io_fen_input.trim()) {
                                            Ok(b) => {
                                                self.start_new_game(Some(b));
                                                self.set_toast("Imported FEN");
                                            }
                                            Err(e) => self.set_error_toast(e),
                                        }
                                    }
                                });
                            });

                        ui.add_space(10.0);

                        // PGN Card.
                        Frame::new()
                            .fill(pal.subsurface.gamma_multiply(0.5))
                            .stroke(Stroke::new(1.0_f32, pal.border))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::same(10))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(RichText::new("PGN").strong().size(12.0).color(pal.ink));
                                ui.add_space(4.0);
                                ui.add(
                                    egui::TextEdit::multiline(&mut self.io_pgn_input)
                                        .font(egui::TextStyle::Monospace)
                                        .desired_rows(7)
                                        .hint_text("Paste PGN movetext or headers here...")
                                        .desired_width(ui.available_width()),
                                );
                                ui.add_space(6.0);
                                ui.horizontal_wrapped(|ui| {
                                    if ui
                                        .add(
                                            egui::Button::new("Copy PGN")
                                                .corner_radius(CornerRadius::same(6)),
                                        )
                                        .clicked()
                                    {
                                        let pgn = self.current_pgn_string();
                                        self.io_pgn_input = pgn.clone();
                                        self.copy_to_clipboard(&pgn, "Copied PGN to clipboard");
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new("Export .pgn")
                                                .corner_radius(CornerRadius::same(6)),
                                        )
                                        .clicked()
                                    {
                                        self.export_pgn_to_disk();
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("Import PGN")
                                                    .strong()
                                                    .color(pal.accent_fg),
                                            )
                                            .fill(pal.accent)
                                            .corner_radius(CornerRadius::same(6)),
                                        )
                                        .clicked()
                                    {
                                        match import_pgn_or_fen(&self.io_pgn_input) {
                                            Ok(parsed) => {
                                                self.apply_imported_pgn(parsed);
                                            }
                                            Err(e) => {
                                                self.sound.play(SoundKind::Illegal);
                                                self.set_error_toast(e);
                                            }
                                        }
                                    }
                                });
                            });
                    });
            });
    }

    fn render_tab_style(&mut self, ctx: &egui::Context, ui: &mut egui::Ui, pal: &Palette) {
        ScrollArea::vertical()
            .id_salt("studio_style_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                Frame::new()
                    .inner_margin(Margin {
                        left: 2,
                        right: 12,
                        top: 4,
                        bottom: 10,
                    })
                    .show(ui, |ui| {
                        // Interface Theme.
                        ui.label(
                            RichText::new("Interface Theme")
                                .size(11.5)
                                .color(pal.ink_secondary),
                        );
                        ui.horizontal(|ui| {
                            let w = ((ui.available_width() - 6.0) / 2.0).max(80.0);
                            for mode in [ThemeMode::Light, ThemeMode::Dark] {
                                let active = self.theme_mode == mode;
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(mode.label())
                                                .size(12.0)
                                                .strong()
                                                .color(if active { pal.accent_fg } else { pal.ink }),
                                        )
                                        .fill(if active { pal.accent } else { pal.subsurface })
                                        .min_size(Vec2::new(w, 28.0))
                                        .corner_radius(CornerRadius::same(8)),
                                    )
                                    .clicked()
                                {
                                    self.theme_mode = mode;
                                    self.apply_theme(ctx);
                                }
                            }
                        });

                        ui.add_space(10.0);

                        // Board Theme: 5-column 2x2 preview swatches.
                        ui.label(
                            RichText::new("Board Theme")
                                .size(11.5)
                                .color(pal.ink_secondary),
                        );
                        ui.horizontal(|ui| {
                            let gap = 6.0;
                            let cell_w = ((ui.available_width() - gap * 4.0) / 5.0).max(46.0);
                            ui.spacing_mut().item_spacing.x = gap;
                            for bt in BoardTheme::ALL {
                                let (name, light, dark) = bt.swatch();
                                let active = self.board_theme == bt;
                                ui.vertical(|ui| {
                                    ui.set_width(cell_w);
                                    let sw_size = (cell_w - 6.0).clamp(32.0, 50.0);
                                    let (r, resp) =
                                        ui.allocate_exact_size(Vec2::splat(sw_size), Sense::click());
                                    let half = sw_size * 0.5;
                                    let p = ui.painter();
                                    p.rect_filled(
                                        Rect::from_min_size(r.left_top(), Vec2::splat(half)),
                                        CornerRadius { nw: 6, ..Default::default() },
                                        light,
                                    );
                                    p.rect_filled(
                                        Rect::from_min_size(
                                            Pos2::new(r.left() + half, r.top()),
                                            Vec2::splat(half),
                                        ),
                                        CornerRadius { ne: 6, ..Default::default() },
                                        dark,
                                    );
                                    p.rect_filled(
                                        Rect::from_min_size(
                                            Pos2::new(r.left(), r.top() + half),
                                            Vec2::splat(half),
                                        ),
                                        CornerRadius { sw: 6, ..Default::default() },
                                        dark,
                                    );
                                    p.rect_filled(
                                        Rect::from_min_size(
                                            Pos2::new(r.left() + half, r.top() + half),
                                            Vec2::splat(half),
                                        ),
                                        CornerRadius { se: 6, ..Default::default() },
                                        light,
                                    );
                                    p.rect_stroke(
                                        r,
                                        CornerRadius::same(6),
                                        Stroke::new(
                                            if active { 2.2_f32 } else { 1.0_f32 },
                                            if active { pal.accent } else { pal.border_strong },
                                        ),
                                        StrokeKind::Outside,
                                    );
                                    if resp.on_hover_text(name).clicked() {
                                        self.board_theme = bt;
                                        self.apply_theme(ctx);
                                    }
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(name)
                                                .size(9.5)
                                                .color(if active { pal.ink } else { pal.ink_muted }),
                                        )
                                        .truncate(),
                                    );
                                });
                            }
                        });

                        ui.add_space(10.0);

                        // Piece Set: 5 distinct sets laid out cleanly in a 3 + 2 grid.
                        ui.label(
                            RichText::new("Piece Set")
                                .size(11.5)
                                .color(pal.ink_secondary),
                        );
                        let gap = 6.0;
                        let card_w = ((ui.available_width() - gap * 2.0) / 3.0).max(74.0);
                        let rows: [&[PieceStyle]; 2] =
                            [&PieceStyle::ALL[0..3], &PieceStyle::ALL[3..5]];
                        for row_styles in rows {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = gap;
                                for &style in row_styles {
                                    let active = self.piece_style == style;
                                    let (r, resp) = ui.allocate_exact_size(
                                        Vec2::new(card_w, 56.0),
                                        Sense::click(),
                                    );
                                    let bg = if active {
                                        pal.accent_soft
                                    } else if resp.hovered() {
                                        pal.control_hover
                                    } else {
                                        pal.subsurface
                                    };
                                    let st = Stroke::new(
                                        if active { 2.0_f32 } else { 1.0_f32 },
                                        if active { pal.accent } else { pal.border },
                                    );
                                    ui.painter().rect(
                                        r,
                                        CornerRadius::same(8),
                                        bg,
                                        st,
                                        StrokeKind::Inside,
                                    );
                                    let icon_rect = Rect::from_center_size(
                                        Pos2::new(r.center().x, r.top() + 21.0),
                                        Vec2::splat(32.0),
                                    );
                                    draw_piece(
                                        ui.painter(),
                                        icon_rect,
                                        Piece::new(Color::White, PieceKind::Knight),
                                        style,
                                        false,
                                    );
                                    ui.painter().text(
                                        Pos2::new(r.center().x, r.bottom() - 9.0),
                                        Align2::CENTER_CENTER,
                                        style.label(),
                                        FontId::proportional(10.5),
                                        if active { pal.ink } else { pal.ink_secondary },
                                    );
                                    if resp.clicked() {
                                        self.piece_style = style;
                                    }
                                }
                            });
                            ui.add_space(4.0);
                        }

                        ui.add_space(8.0);

                        // UI Accent Color: 5 circular swatches + custom color picker.
                        ui.label(
                            RichText::new("UI Accent Color")
                                .size(11.5)
                                .color(pal.ink_secondary),
                        );
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = 8.0;
                            for (name, preset) in ACCENT_PRESETS {
                                let shown = adapt_accent_for_mode(preset, self.theme_mode);
                                let active =
                                    self.accent_color == shown || self.accent_color == preset;
                                let (r, resp) =
                                    ui.allocate_exact_size(Vec2::splat(26.0), Sense::click());
                                ui.painter().circle_filled(r.center(), 10.5, shown);
                                if active {
                                    ui.painter().circle_stroke(
                                        r.center(),
                                        12.5,
                                        Stroke::new(2.0_f32, pal.ink),
                                    );
                                } else {
                                    ui.painter().circle_stroke(
                                        r.center(),
                                        10.5,
                                        Stroke::new(1.0_f32, pal.border_strong),
                                    );
                                }
                                if resp.on_hover_text(name).clicked() {
                                    self.accent_color = shown;
                                    self.apply_theme(ctx);
                                }
                            }
                            ui.add_space(4.0);
                            let prev = self.accent_color;
                            ui.color_edit_button_srgba(&mut self.accent_color)
                                .on_hover_text("Pick custom accent color");
                            if self.accent_color != prev {
                                self.apply_theme(ctx);
                            }
                        });

                        ui.add_space(10.0);
                        ui.separator();
                        ui.add_space(6.0);

                        let mut sound_on = !self.sound.is_muted();
                        ui.horizontal_wrapped(|ui| {
                            if ui.checkbox(&mut sound_on, "Piece Sounds").changed() {
                                self.sound.set_muted(!sound_on);
                            }
                            ui.add_space(12.0);
                            ui.checkbox(&mut self.show_coords, "Coordinates");
                        });
                    });
            });
    }

    fn render_modals_and_toast(&mut self, ctx: &egui::Context, pal: &Palette) {
        if self.show_new_game_modal {
            egui::Window::new("Start New Game?")
                .collapsible(false)
                .resizable(false)
                .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.label("Your current game will be cleared. Continue?");
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Start New Game")
                                        .strong()
                                        .color(pal.accent_fg),
                                )
                                .fill(pal.accent)
                                .corner_radius(CornerRadius::same(8)),
                            )
                            .clicked()
                        {
                            self.show_new_game_modal = false;
                            self.start_new_game(None);
                            self.set_toast("Started new game");
                        }
                        if ui
                            .add(egui::Button::new("Cancel").corner_radius(CornerRadius::same(8)))
                            .clicked()
                        {
                            self.show_new_game_modal = false;
                        }
                    });
                });
        }

        // Floating bottom-center auto-fading toast.
        if let Some((ref msg, kind, ts)) = self.toast {
            let elapsed = ts.elapsed().as_secs_f32();
            if elapsed < TOAST_DURATION_SECS {
                let fade = if elapsed > TOAST_DURATION_SECS - 0.4 {
                    ((TOAST_DURATION_SECS - elapsed) / 0.4).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let bg = if kind == ToastKind::Error {
                    pal.danger
                } else {
                    pal.accent
                }
                .gamma_multiply(fade);
                let fg = if kind == ToastKind::Error {
                    Color32::WHITE
                } else {
                    pal.accent_fg
                }
                .gamma_multiply(fade);
                egui::Area::new(Id::new("studio_floating_toast"))
                    .order(Order::Foreground)
                    .interactable(false)
                    .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -24.0))
                    .show(ctx, |ui| {
                        Frame::new()
                            .fill(bg)
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(Margin::symmetric(14, 7))
                            .show(ui, |ui| {
                                ui.label(RichText::new(msg).size(12.0).strong().color(fg));
                            });
                    });
            }
        }
    }

    fn apply_imported_pgn(&mut self, parsed: crate::pgn::ParsedPgn) {
        self.stop_engine();
        self.auto_replay = false;
        self.game_seed = next_game_seed();
        let _ = self.tx_engine.send(EngineCommand::ClearHash);
        let mut b = Board::from_fen(&parsed.start_fen).unwrap_or_else(|_| Board::startpos());
        let mut snapshots = Vec::with_capacity(parsed.moves.len() + 1);
        snapshots.push(Position::new(&b, [0.0; 2]));
        for &mv in &parsed.moves {
            b.make_move(mv);
            snapshots.push(Position::new(&b, [0.0; 2]));
        }
        self.start_fen = parsed.start_fen.clone();
        self.board = b;
        self.positions = snapshots;
        self.declared_result = (parsed.result_tag != "*").then_some(parsed.result_tag);
        self.imported_headers = parsed.headers;
        self.move_history = parsed.moves;
        self.san_history = parsed.san_moves;
        self.view_ply = None;
        self.timeout_winner = None;
        self.editor_active = false;
        self.move_anim = None;
        self.status = self.board.game_status();
        self.claimable_draw = self.board.can_claim_draw();
        self.io_fen_input = self.board.to_fen();
        self.opening_name = self.imported_headers.get("Opening").cloned().or_else(|| {
            if self.start_fen == STARTPOS_FEN {
                self.book
                    .identify_opening(&self.board.hash_history)
                    .map(|s| s.to_string())
            } else {
                Some("Imported Position".to_string())
            }
        });
        self.selected_sq = None;
        self.selected_targets.clear();
        self.dragging_from = None;
        self.pending_promo = None;
        self.hint_move = None;
        self.clear_annotations();
        self.reset_clocks();
        let stm_eval = evaluate_static(&self.board, &self.nnue_ref);
        self.eval_white_cp = Self::to_white_pov(stm_eval, self.board.side);
        self.eval_bar_target = Self::cp_to_bar(self.eval_white_cp);
        self.last_depth = 0;
        self.last_seldepth = 0;
        self.last_nodes = 0;
        self.last_nps = 0;
        self.last_best_san.clear();
        self.last_pv_san.clear();
        self.last_search_board_hash = self.board.hash;
        self.scroll_pgn_to_active = true;
        self.set_toast(format!("Imported {} plies", self.move_history.len()));
        if !self.is_game_over() {
            self.maybe_start_engine_turn();
        }
    }

    fn copy_to_clipboard(&mut self, text: &str, ok_msg: &str) {
        match arboard::Clipboard::new().and_then(|mut cb| cb.set_text(text.to_string())) {
            Ok(()) => self.set_toast(ok_msg),
            Err(e) => self.set_error_toast(format!("Clipboard error: {}", e)),
        }
    }
}

impl Drop for RustInHawkApp {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        let _ = self.tx_engine.send(EngineCommand::Shutdown);
    }
}

impl eframe::App for RustInHawkApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if !self.theme_applied {
            self.apply_theme(ctx);
        }
        let pal = self.palette();

        let frame_start = Instant::now();
        self.poll_engine_events();
        self.update_timers_and_repaint(ctx, frame_start);
        self.handle_shortcuts(ctx);

        self.render_header(ctx, &pal);

        let mut last_board_rect = Rect::NOTHING;
        let top_color = if self.flipped {
            Color::White
        } else {
            Color::Black
        };
        let bottom_color = top_color.flip();

        egui::CentralPanel::default()
            .frame(Frame::new().fill(pal.canvas).inner_margin(Margin::same(12)))
            .show(ctx, |ui| {
                let avail = ui.available_size();
                let gutter = 12.0;
                let right_w = (avail.x * 0.42)
                    .clamp(360.0, 520.0)
                    .min((avail.x - 360.0).max(320.0));
                let left_w = (avail.x - right_w - gutter).max(320.0);

                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = gutter;

                    // Left Column: Top Player Strip + Eval Bar + 1:1 Board + Bottom Strip/Toolbar.
                    ui.vertical(|ui| {
                        ui.set_width(left_w);
                        let eval_col_w = if self.show_eval_bar { 32.0 } else { 0.0 };
                        let board_size = (left_w - eval_col_w)
                            .min(avail.y - 110.0)
                            .clamp(280.0, 820.0);
                        let total_row_w = eval_col_w + board_size;
                        let strip_w = total_row_w.min(left_w);
                        let pad_l = ((left_w - total_row_w) * 0.5).max(0.0);

                        ui.horizontal(|ui| {
                            if pad_l > 0.0 {
                                ui.add_space(pad_l);
                            }
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 8.0;
                                self.render_top_player_strip(ui, &pal, top_color, strip_w);
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 8.0;
                                    if self.show_eval_bar {
                                        self.render_eval_bar(ui, ctx, &pal, board_size);
                                    }
                                    last_board_rect = self.render_board(ui, &pal, board_size);
                                });
                                self.render_bottom_player_strip(ui, &pal, bottom_color, strip_w);
                            });
                        });
                    });

                    // Right Column: Live Telemetry Card + 5-Tab Control Center.
                    ui.vertical(|ui| {
                        ui.set_width(right_w);
                        ui.spacing_mut().item_spacing.y = 10.0;
                        self.render_telemetry_card(ui, &pal);
                        self.render_control_center(ctx, ui, &pal);
                    });
                });
            });

        // Finish palette-to-board drag across panels cleanly.
        if let Some(p) = self.palette_drag {
            let released = ctx.input(|i| i.pointer.any_released());
            if let Some(ptr) = ctx.pointer_latest_pos() {
                let sz = (last_board_rect.width() / 8.0).clamp(36.0, 72.0);
                let ghost = Rect::from_center_size(ptr, Vec2::splat(sz * 1.08));
                let fg = ctx.layer_painter(egui::LayerId::new(
                    Order::Tooltip,
                    Id::new("palette_drag_ghost"),
                ));
                draw_piece(&fg, ghost, p, self.piece_style, true);
                if released && last_board_rect.contains(ptr) {
                    if let Some(sq) = self.pos_to_sq(last_board_rect, ptr) {
                        self.editor_board.set_piece(sq, Some(p));
                    }
                }
            }
            if released {
                self.palette_drag = None;
            }
        }

        self.render_modals_and_toast(ctx, &pal);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chess::movegen::find_legal_move_uci;
    use crate::pgn::parse_pgn;

    fn fixture() -> (RustInHawkApp, Receiver<EngineCommand>, Sender<EngineEvent>) {
        let (tx, commands) = mpsc::channel();
        let (events, rx) = mpsc::channel();
        let mut app = RustInHawkApp::with_worker(
            String::new(),
            Arc::new(OpeningBook::embedded_only()),
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicU64::new(0)),
            tx,
            rx,
        );
        app.play_mode = PlayMode::AnalysisTwoPlayer;
        (app, commands, events)
    }

    fn finish(
        id: u64,
        mut board: Board,
        purpose: SearchPurpose,
        uci: &str,
        finished: Instant,
    ) -> EngineEvent {
        let mv = find_legal_move_uci(&mut board, uci).unwrap();
        EngineEvent::Finished {
            id,
            root: Arc::new(board),
            purpose,
            finished,
            from_book: false,
            result: SearchResult {
                best_move: mv,
                ponder_move: None,
                depth: 1,
                score_cp: 0,
                nodes: 12,
                elapsed_ms: 1,
                nps: 12000,
                pv: vec![mv],
            },
        }
    }

    #[test]
    fn turn_clock_increment_history_promotion_and_undo() {
        let (mut a, _, _) = fixture();
        a.ui_search_mode = UiSearchMode::ClockControlled;
        a.time_control = TimeControl::Blitz3_2;
        a.reset_clocks();
        let t = a.turn_started.unwrap();
        let mv = find_legal_move_uci(&mut a.board, "e2e4").unwrap();
        let done = t + Duration::from_millis(3500);
        let seen = done + Duration::from_secs(5);
        a.settle_clock(t + Duration::from_secs(2));
        assert_eq!(a.clocks_ms, [178000., 180000.]);
        a.apply_move_at(mv, done, seen);
        assert_eq!(a.clocks_ms, [178500., 180000.]);
        a.step_to_ply(0);
        a.settle_clock(seen + Duration::from_secs(1));
        assert_eq!(a.clocks_ms[1], 179000.);
        a.step_to_ply(1);
        a.pending_promo = Some(PendingPromotion {
            from: 8,
            to: 0,
            color: Color::Black,
            await_release: false,
        });
        a.settle_clock(seen + Duration::from_secs(2));
        assert_eq!(a.clocks_ms[1], 178000.);
        a.pending_promo = None;
        let mv = find_legal_move_uci(&mut a.board, "e7e5").unwrap();
        let later = seen + Duration::from_secs(3);
        a.apply_move_at(mv, later, later);
        assert_eq!(a.clocks_ms, [178500., 179000.]);
        a.undo_turn();
        assert_eq!(a.clocks_ms, [178500., 180000.]);
        a.undo_turn();
        assert_eq!(a.clocks_ms, [180000.; 2]);
        a.enter_editor_mode();
        let frozen = a.clocks_ms;
        a.settle_clock(seen + Duration::from_secs(999));
        assert_eq!(a.clocks_ms, frozen);
    }

    #[test]
    fn timeout_precedes_move_and_is_directional() {
        let (mut a, _, _) = fixture();
        a.ui_search_mode = UiSearchMode::ClockControlled;
        a.time_control = TimeControl::Bullet1_0;
        for (side, uci, win) in [("w", "a1a2", None), ("b", "h8g8", Some(Color::White))] {
            a.start_new_game(Some(
                Board::from_fen(&format!("7k/8/8/8/8/8/8/KQ6 {side} - - 0 1")).unwrap(),
            ));
            let late = a.turn_started.unwrap() + Duration::from_secs(60);
            let mv = find_legal_move_uci(&mut a.board, uci).unwrap();
            a.apply_move_at(mv, late, late);
            assert_eq!(a.timeout_winner, win);
            assert_eq!(
                a.status == GameStatus::DrawInsufficientMaterial,
                win.is_none()
            );
            assert!(a.is_game_over() && a.move_history.is_empty());
        }
    }

    #[test]
    fn history_keeps_live_turn_and_hint_uses_review_root() {
        let (mut a, cmd, tx) = fixture();
        a.play_mode = PlayMode::HumanWhite;
        a.apply_imported_pgn(parse_pgn("1.e4 e5 2.Nf3 *").unwrap());
        assert!(matches!(
            cmd.recv_timeout(Duration::from_secs(2)).unwrap(),
            EngineCommand::ClearHash
        ));
        let EngineCommand::StartSearch {
            id, board, purpose, ..
        } = cmd.recv_timeout(Duration::from_secs(2)).unwrap()
        else {
            panic!()
        };
        a.step_to_ply(1);
        tx.send(finish(id, board, purpose, "b8c6", Instant::now()))
            .unwrap();
        a.poll_engine_events();
        assert_eq!(a.view_ply, Some(1));
        assert_eq!(a.move_history.len(), 4);
        assert!(a
            .positions
            .iter()
            .all(|p| p.board.history.capacity() == 0 && p.board.hash_history.capacity() == 0));
        a.trigger_play_best();
        assert!(!a.engine_thinking);
        for purpose in [SearchPurpose::Analysis, SearchPurpose::Hint] {
            a.start_search(purpose);
            let EngineCommand::StartSearch { id, board, .. } =
                cmd.recv_timeout(Duration::from_secs(2)).unwrap()
            else {
                panic!()
            };
            assert_eq!(board.hash_history, a.board.hash_history[..2]);
            tx.send(finish(id, board, purpose, "e7e5", Instant::now()))
                .unwrap();
            a.poll_engine_events();
            assert_eq!(a.last_best_san, "e5");
            assert_eq!(a.board.side, Color::White);
        }
    }

    #[test]
    fn imported_outcome_and_tags_survive_export_until_undo() {
        let (mut a, _, _) = fixture();
        a.play_mode = PlayMode::HumanWhite;
        for r in ["1-0", "0-1", "1/2-1/2"] {
            let pgn = format!("[White \"A\"]\n[Black \"B\"]\n[Event \"Final\"]\n[Round \"9\"]\n[Custom \"Tag\"]\n[Result \"*\"]\n1.e4 {r}");
            a.apply_imported_pgn(parse_pgn(&pgn).unwrap());
            assert!(a.is_game_over() && !a.engine_thinking);
            let out = parse_pgn(&a.current_pgn_string()).unwrap();
            assert_eq!(out.result_tag, r);
            for (k, v) in [
                ("White", "A"),
                ("Black", "B"),
                ("Event", "Final"),
                ("Round", "9"),
                ("Custom", "Tag"),
            ] {
                assert_eq!(out.headers[k], v);
            }
            a.undo_turn();
            assert!(!a.is_game_over());
            assert_eq!(parse_pgn(&a.current_pgn_string()).unwrap().result_tag, "*");
        }
    }

    #[test]
    fn config_restarts_only_eligible_search_and_ignores_stale_events() {
        let (mut a, cmd, tx) = fixture();
        a.ui_search_mode = UiSearchMode::ClockControlled;
        a.time_control = TimeControl::Blitz3_2;
        a.clocks_ms = [800., 600.];
        for p in [SearchPurpose::PlayBest, SearchPurpose::EngineMove] {
            let limits = a.build_search_config(p).limits;
            assert_eq!((limits.wtime_ms, limits.btime_ms), (Some(800), Some(600)));
        }
        assert_eq!(
            a.build_search_config(SearchPurpose::Hint)
                .limits
                .movetime_ms,
            Some(200)
        );
        a.ui_search_mode = UiSearchMode::TimedSeconds;
        a.set_play_mode(PlayMode::HumanBlack);
        let EngineCommand::StartSearch {
            id, board, purpose, ..
        } = cmd.recv_timeout(Duration::from_secs(2)).unwrap()
        else {
            panic!()
        };
        let stale = finish(id, board, purpose, "e2e4", Instant::now());
        a.reconfigure(|app| app.tx_engine.send(EngineCommand::SetHash(33)).unwrap());
        assert!(matches!(
            cmd.recv_timeout(Duration::from_secs(2)).unwrap(),
            EngineCommand::SetHash(33)
        ));
        assert!(matches!(
            cmd.recv_timeout(Duration::from_secs(2)).unwrap(),
            EngineCommand::StartSearch {
                purpose: SearchPurpose::EngineMove,
                ..
            }
        ));
        a.set_play_mode(PlayMode::AnalysisTwoPlayer);
        a.start_new_game(None);
        tx.send(stale).unwrap();
        tx.send(EngineEvent::HashAllocated(32)).unwrap();
        a.poll_engine_events();
        assert_eq!(a.allocated_hash_mb, 32);
        assert!(a.move_history.is_empty() && !a.engine_thinking);
        a.start_search(SearchPurpose::Analysis);
        a.apply_loaded_nnue(NnueNet::embedded(), None, "reloaded");
        assert!(a.analysis_active);
    }

    #[test]
    fn game_seed_varies_across_games_without_sleeping() {
        let s1 = next_game_seed();
        let s2 = next_game_seed();
        assert_ne!(s1, s2);

        let (mut a, _, _) = fixture();
        let initial_game_seed = a.game_seed;
        let initial_cfg_seed = a.build_search_config(SearchPurpose::EngineMove).seed;

        a.start_new_game(None);
        assert_ne!(a.game_seed, initial_game_seed);
        let new_game_seed = a.game_seed;
        let new_cfg_seed = a.build_search_config(SearchPurpose::EngineMove).seed;
        assert_ne!(new_cfg_seed, initial_cfg_seed);

        a.apply_imported_pgn(parse_pgn("1. e4 e5 *").unwrap());
        assert_ne!(a.game_seed, new_game_seed);
    }
}
