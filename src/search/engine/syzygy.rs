//! Share lazily opened local Syzygy files. Filter the root only when every
//! candidate can be ranked, accounting for draws by repetition. Interior WDL
//! scores stay below the mate band. Both paths check the remaining I/O budget.
use super::*;
use shakmaty::{CastlingMode, Chess, FromSetup, Position, Role, Setup, Square};
use shakmaty_syzygy::{AmbiguousWdl, Dtz, MaybeRounded, Tablebase, Wdl};

#[derive(Clone)]
pub(super) struct Config {
    tables: Option<Arc<Tablebase<Chess>>>,
    depth: i32,
    limit: u32,
    rule50: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            tables: None,
            depth: 1,
            limit: 5,
            rule50: true,
        }
    }
}

impl Engine {
    pub(crate) fn configure_syzygy(&mut self, name: &str, value: &str) -> Result<String, String> {
        let options = &mut self.syzygy;
        let value = value.trim();
        let message = match name {
            "syzygypath" if value.is_empty() || value.trim_matches('"').eq_ignore_ascii_case("<empty>") => {
                options.tables = None;
                "Syzygy disabled".to_owned()
            }
            "syzygypath" => {
                let mut tables = Tablebase::new();
                let (mut wdl, mut dtz) = (0, 0);
                // Windows split_paths consumes quotes around each individual directory.
                for dir in std::env::split_paths(value).filter(|p| !p.as_os_str().is_empty()) {
                    #[cfg(unix)]
                    let dir = std::path::PathBuf::from(dir.to_string_lossy().trim_matches('"'));
                    for entry in std::fs::read_dir(dir).map_err(|e| e.to_string())? {
                        let path = entry.map_err(|e| e.to_string())?.path();
                        match tables.add_file(&path) {
                            Ok(()) if path.extension().is_some_and(|ext| ext == "rtbw") => wdl += 1,
                            Ok(()) => dtz += 1,
                            Err(e) if e.kind() == std::io::ErrorKind::InvalidInput => continue,
                            Err(e) => return Err(format!("{}: {e}", path.display())),
                        }
                    }
                }
                if wdl + dtz == 0 {
                    return Err("no table files found".into());
                }
                let max = tables.max_pieces();
                options.tables = Some(Arc::new(tables));
                format!("Syzygy registered {wdl} WDL and {dtz} DTZ files, maximum {max} pieces")
            }
            "syzygyprobedepth" => {
                options.depth = value
                    .parse::<i32>()
                    .map_err(|_| "invalid depth")?
                    .clamp(1, 100);
                String::new()
            }
            "syzygyprobelimit" => {
                options.limit = value.parse::<u32>().map_err(|_| "invalid limit")?.min(7);
                String::new()
            }
            "syzygy50moverule" => {
                options.rule50 = value
                    .to_ascii_lowercase()
                    .parse()
                    .map_err(|_| "invalid rule")?;
                String::new()
            }
            _ => return Err("unknown option".into()),
        };
        self.clear_tt();
        Ok(message)
    }

    pub(crate) fn tablebase_root(&self, board: &Board) -> bool {
        board.castling == 0
            && self.syzygy.tables.as_ref().is_some_and(|tables| {
                board.occ_all.count_ones() <= self.syzygy.limit.min(tables.max_pieces() as u32)
            })
    }
}

pub(super) struct Probes {
    tables: Arc<Tablebase<Chess>>,
    limit: u32,
    depth: i32,
    rule50: bool,
    deadline: HardLimitHandle,
    hits: AtomicU64,
}

impl Config {
    pub(super) fn start(&self, deadline: &HardLimitHandle) -> Option<Arc<Probes>> {
        let tables = self.tables.as_ref()?;
        let limit = self.limit.min(tables.max_pieces() as u32);
        (limit >= 3 && deadline.allows_tablebase_io()).then(|| {
            Arc::new(Probes {
                tables: Arc::clone(tables),
                limit,
                depth: self.depth,
                rule50: self.rule50,
                deadline: deadline.clone(),
                hits: AtomicU64::new(0),
            })
        })
    }
}

// Both board representations number a1..h8 identically. Only eligible
// positions reach here, so there are no castling rights to transfer.
fn position(board: &Board) -> Option<Chess> {
    let mut setup = Setup::empty();
    setup.turn = shakmaty::Color::from_white(board.side == Color::White);
    setup.halfmoves = board.halfmove_clock.into();
    setup.ep_square = board.ep_sq.map(|sq| Square::new(sq.into()));
    let mut occupied = board.occ_all;
    while occupied != 0 {
        let sq = pop_lsb(&mut occupied);
        let piece = board.mailbox[sq as usize]?;
        let role = [
            Role::Pawn,
            Role::Knight,
            Role::Bishop,
            Role::Rook,
            Role::Queen,
            Role::King,
        ][piece.kind.index()];
        let color = shakmaty::Color::from_white(piece.color == Color::White);
        setup
            .board
            .set_piece_at(Square::new(sq.into()), shakmaty::Piece { color, role });
    }
    Chess::from_setup(setup, CastlingMode::Standard).ok()
}

fn outcome(wdl: Wdl, rule50: bool) -> i32 {
    match wdl {
        Wdl::BlessedLoss | Wdl::CursedWin if rule50 => 0,
        _ => wdl.signum(),
    }
}

// Ordered from the root player's perspective. The crate orders the seven
// outcomes, including the two rounded DTZ boundaries, from loss to win.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Rank(AmbiguousWdl, i32);

fn dtz_rank(dtz: MaybeRounded<Dtz>, halfmoves: u32, rule50: bool) -> Rank {
    use AmbiguousWdl::*;
    let distance = if halfmoves == 0 {
        0
    } else {
        dtz.ignore_rounding().0.abs()
    };
    let result = if rule50 {
        -AmbiguousWdl::from_dtz_and_halfmoves(dtz, halfmoves)
    } else {
        match dtz.ignore_rounding().0.cmp(&0) {
            std::cmp::Ordering::Less => Win,
            std::cmp::Ordering::Greater => Loss,
            std::cmp::Ordering::Equal => Draw,
        }
    };
    Rank(
        result,
        match result {
            Win => -distance,
            Loss => distance,
            _ => 0,
        },
    )
}

// Stage every result before touching the caller's list. A possible win
// cannot justify throwing away a guaranteed draw. Never break ties by
// distance for ambiguous results, whose exact distances are unknown.
fn filter_ranked(moves: &mut MoveList, mut probe: impl FnMut(Move) -> Option<Rank>) -> bool {
    use AmbiguousWdl::*;
    let mut ranked = Vec::with_capacity(moves.len());
    for &mv in moves.as_slice() {
        let Some(rank) = probe(mv) else { return false };
        ranked.push((mv, rank));
    }
    let Some(best) = ranked.iter().map(|&(_, rank)| rank).max() else {
        return false;
    };
    let original = moves.len();
    moves.clear();
    for (mv, rank) in ranked {
        if rank == best || (best.0 == MaybeWin && matches!(rank.0, CursedWin | Draw | BlessedLoss))
        {
            moves.push(mv);
        }
    }
    moves.len() < original
}

// The opponent can claim a draw by announcing a legal reply that would
// produce the third occurrence. Two complete cycles need at least eight plies.
fn can_claim_by_reply(child: &mut Board) -> bool {
    if child.halfmove_clock < 7 || child.hash_history.len() < 8 {
        return false;
    }
    let mut replies = MoveList::new();
    generate_legal(child, &mut replies);
    replies.as_slice().iter().any(|&reply| {
        child.make_move(reply);
        let claim = child.is_repetition(3);
        child.unmake_move_fast();
        claim
    })
}

impl Probes {
    pub(super) fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    // Rank from the root player's perspective. Mate beats any zeroing
    // move. Prefer short proven wins and long proven losses.
    fn rank(&self, child: &mut Board) -> Option<Rank> {
        let pos = position(child)?;
        if pos.is_checkmate() {
            return Some(Rank(AmbiguousWdl::Win, 1));
        }
        if child.is_repetition(3)
            || child.is_insufficient_material()
            || pos.is_stalemate()
            || (self.rule50 && child.is_fifty_move_rule())
        {
            return Some(Rank(AmbiguousWdl::Draw, 0));
        }
        let dtz = self.tables.probe_dtz(&pos).ok()?;
        self.hits.fetch_add(1, Ordering::Relaxed);
        let rank = dtz_rank(dtz, pos.halfmoves(), self.rule50);
        let draw = Rank(AmbiguousWdl::Draw, 0);
        if rank > draw && can_claim_by_reply(child) {
            return Some(draw);
        }
        Some(rank)
    }

    pub(super) fn filter(&self, board: &mut Board, moves: &mut MoveList) -> bool {
        if board.castling != 0 || board.occ_all.count_ones() > self.limit || moves.is_empty() {
            return false;
        }
        filter_ranked(moves, |mv| {
            if !self.deadline.allows_tablebase_io() {
                return None;
            }
            board.make_move(mv);
            let rank = self.rank(board);
            board.unmake_move_fast();
            rank
        })
    }

    #[inline]
    pub(super) fn score(&self, board: &Board, depth: i32, ply: usize) -> Option<i32> {
        // WDL without DTZ assumes a fresh clock. For nonzero clocks let
        // search handle the rule unless the user requested theoretical WDL.
        if board.occ_all.count_ones() > self.limit
            || depth < self.depth
            || board.castling != 0
            || (self.rule50 && board.halfmove_clock != 0)
        {
            return None;
        }
        self.wdl(board, ply)
    }

    #[inline(never)]
    fn wdl(&self, board: &Board, ply: usize) -> Option<i32> {
        if !self.deadline.allows_tablebase_io() {
            return None;
        }
        let pos = position(board)?;
        if pos.is_checkmate() {
            return None;
        }
        let value = self.tables.probe_wdl_after_zeroing(&pos).ok()?;
        self.hits.fetch_add(1, Ordering::Relaxed);
        // Above all calibrated evaluations but outside the UCI mate band.
        Some(outcome(value, self.rule50) * (MATE_THRESHOLD - 1 - ply as i32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn claim_requires_third_occurrence_and_restores_child() {
        let mut child = Board::from_fen("8/7k/5K2/8/8/8/8/6Q1 w - - 0 1").unwrap();
        for (i, token) in "f6e5 h7h8 e5f6 h8h7 f6e5 h7h8 e5f6".split_whitespace().enumerate() {
            let mv = crate::chess::movegen::find_legal_move_uci(&mut child, token).unwrap();
            child.make_move(mv);
            if i == 2 || i == 6 {
                let before = (child.hash, child.hash_history.clone());
                assert!(!child.is_repetition(3));
                assert_eq!(can_claim_by_reply(&mut child), i == 6);
                assert_eq!(child.hash, before.0);
                assert_eq!(child.hash_history, before.1);
            }
        }
    }

    #[test]
    fn quoted_directories_counts_failure_and_reset() {
        use std::fs;
        let root = std::env::temp_dir().join(format!("rih syzygy {}", std::process::id()));
        let a = root.join("wdl files");
        let b = root.join("dtz files");
        fs::create_dir_all(&a).unwrap();
        fs::create_dir_all(&b).unwrap();
        // Registration checks metadata only. Never probe these fixtures.
        fs::write(a.join("KQvK.rtbw"), [0; 16]).unwrap();
        fs::write(b.join("KQvK.rtbz"), [0; 16]).unwrap();
        fs::write(b.join("bad.rtbw"), [0; 16]).unwrap();
        let mut engine = Engine::with_net(1, NnueNet::embedded());
        let sep = if cfg!(windows) { ';' } else { ':' };
        for paths in [
            format!("{}{}{}", a.display(), sep, b.display()),
            format!("\"{}\"{}\"{}\"", a.display(), sep, b.display()),
        ] {
            let msg = engine.configure_syzygy("syzygypath", &paths).unwrap();
            assert_eq!(msg, "Syzygy registered 1 WDL and 1 DTZ files, maximum 3 pieces");
        }
        let previous = engine.syzygy.tables.clone().unwrap();
        let bad = format!("{}{}{}", a.display(), sep, root.join("missing").display());
        assert!(engine.configure_syzygy("syzygypath", &bad).is_err());
        assert!(Arc::ptr_eq(&previous, engine.syzygy.tables.as_ref().unwrap()));
        engine.configure_syzygy("syzygypath", "<empty>").unwrap();
        assert!(engine.syzygy.tables.is_none());
        fs::remove_dir_all(root).unwrap();
    }

    fn deadline(limits: SearchLimits) -> HardLimitHandle {
        TimeController::default()
            .start_search(
                limits,
                GameContext::from_board(&Board::startpos(), 20),
                Arc::new(AtomicBool::new(false)),
            )
            .hard_handle()
    }

    #[test]
    fn rounded_boundary_and_zeroing() {
        use AmbiguousWdl::*;
        use MaybeRounded::{Precise, Rounded};
        let cases = [
            (-4, Win),
            (-5, MaybeWin),
            (-6, CursedWin),
            (0, Draw),
            (6, BlessedLoss),
            (5, MaybeLoss),
            (4, Loss),
        ];
        let ranks = cases.map(|(n, expected)| {
            let dtz = Rounded(Dtz(n));
            let rank = dtz_rank(dtz, 95, true);
            assert_eq!(rank.0, expected);
            let theoretical = if n < 0 {
                Win
            } else if n > 0 {
                Loss
            } else {
                Draw
            };
            assert_eq!(dtz_rank(dtz, 95, false).0, theoretical);
            assert_eq!(dtz_rank(dtz, 0, true), Rank(theoretical, 0));
            rank
        });
        assert!(ranks.windows(2).all(|pair| pair[0] > pair[1]));
        assert_eq!(dtz_rank(Precise(Dtz(-5)), 95, true).0, Win);
        assert_eq!(dtz_rank(Precise(Dtz(5)), 95, true).0, Loss);
        assert_eq!(dtz_rank(Rounded(Dtz(-101)), 0, true).0, CursedWin);
        assert_eq!(dtz_rank(Rounded(Dtz(-101)), 0, false).0, Win);
        assert_eq!(dtz_rank(Rounded(Dtz(101)), 0, true).0, BlessedLoss);
        assert_eq!(dtz_rank(Rounded(Dtz(101)), 0, false).0, Loss);
    }

    #[test]
    fn transactional_root_filter() {
        use AmbiguousWdl::*;
        let mut moves = MoveList::new();
        generate_legal(&mut Board::startpos(), &mut moves);
        moves.truncate(4);
        let original = moves.clone();
        let mut partial = [Some(Rank(Win, 0)), Some(Rank(Loss, 0)), None].into_iter();
        assert!(!filter_ranked(&mut moves, |_| partial.next().unwrap()));
        assert_eq!(moves.as_slice(), original.as_slice());
        for (outcomes, count) in [
            ([Win, MaybeWin, Draw, Loss], 1),
            ([MaybeWin, Draw, CursedWin, BlessedLoss], 4),
            ([Draw, MaybeWin, MaybeLoss, Loss], 2),
            ([Draw, MaybeLoss, MaybeLoss, Loss], 1),
            ([MaybeLoss, MaybeLoss, Loss, Loss], 2),
        ] {
            let mut moves = original.clone();
            let mut ranks = outcomes.into_iter().map(|w| Rank(w, 0));
            assert_eq!(filter_ranked(&mut moves, |_| ranks.next()), count < 4);
            assert_eq!(moves.as_slice(), &original.as_slice()[..count]);
        }
    }

    #[test]
    fn rule50_outcomes() {
        for wdl in [Wdl::CursedWin, Wdl::BlessedLoss] {
            assert_eq!(outcome(wdl, true), 0);
            assert_eq!(outcome(wdl, false), wdl.signum());
        }
        assert_eq!(outcome(Wdl::Win, true), 1);
        assert_eq!(outcome(Wdl::Loss, true), -1);
    }

    #[test]
    #[ignore = "requires local tables via SYZYGY_DTZ_PATH"]
    fn local_dtz_optimal_moves() {
        let path = std::env::var_os("SYZYGY_DTZ_PATH").expect("set SYZYGY_DTZ_PATH");
        let mut engine = Engine::with_net(1, NnueNet::embedded());
        engine
            .configure_syzygy("syzygypath", path.to_str().unwrap())
            .unwrap();
        let tb = engine
            .syzygy
            .start(&deadline(SearchLimits::infinite()))
            .unwrap();
        let mut board = Board::from_fen("7k/8/8/8/8/8/8/KQ6 w - - 0 1").unwrap();
        let mut moves = MoveList::new();
        generate_legal(&mut board, &mut moves);
        let expected = tb
            .tables
            .best_move(&position(&board).unwrap())
            .unwrap()
            .unwrap()
            .0;
        let uci = expected.to_uci(CastlingMode::Standard).to_string();
        assert!(tb.filter(&mut board, &mut moves));
        assert!(moves.as_slice().iter().any(|m| m.to_uci() == uci));
        assert!(tb.hits() > 0);
        board.halfmove_clock = 99;
        generate_legal(&mut board, &mut moves);
        assert!(!tb.filter(&mut board, &mut moves));
    }

    #[test]
    #[ignore = "requires local tables via SYZYGY_PATH"]
    fn local_wdl_and_limits() {
        let path = std::env::var_os("SYZYGY_PATH").expect("set SYZYGY_PATH");
        let mut engine = Engine::with_net(1, NnueNet::embedded());
        engine
            .configure_syzygy("syzygypath", path.to_str().unwrap())
            .unwrap();
        let tb = engine
            .syzygy
            .start(&deadline(SearchLimits::infinite()))
            .unwrap();
        assert!(engine
            .syzygy
            .start(&deadline(SearchLimits::fixed_time_ms(20)))
            .is_none());
        let b = Board::from_fen("7k/8/8/8/8/2K5/8/2BB4 w - - 0 1").unwrap();
        assert_eq!(tb.score(&b, 1, 4), Some(MATE_THRESHOLD - 5));
        assert_eq!(tb.score(&b, 0, 4), None);
        engine.configure_syzygy("syzygyprobelimit", "0").unwrap();
        assert!(engine
            .syzygy
            .start(&deadline(SearchLimits::infinite()))
            .is_none());
    }
}
