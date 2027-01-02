//! Workbench-only tournament rules and Chess960 interchange.
use crate::{
    chess::{GameStatus, STARTPOS_FEN},
    chess_core::Line,
    pgn::{export_pgn, PgnExportData},
};
use serde_json::{json, Value};
use shakmaty::{
    fen::Fen,
    san::{San, SanPlus},
    uci::UciMove,
    CastlingMode, Chess, Color, EnPassantMode, Position,
};
use shakmaty_syzygy::{AmbiguousWdl, Tablebase};
use std::collections::HashMap;

pub fn frc(l: &Line) -> bool {
    l.headers.get("Variant").is_some_and(|v| {
        matches!(
            v.to_lowercase().as_str(),
            "chess960" | "fischerandom" | "fischerrandom" | "frc" | "dfrc"
        )
    })
}
pub fn start(mut id: usize) -> String {
    let mut rank = [' '; 8];
    rank[(id % 4) * 2 + 1] = 'B';
    id /= 4;
    rank[(id % 4) * 2] = 'B';
    id /= 4;
    let mut files = (0..8).filter(|&f| rank[f] == ' ').collect::<Vec<_>>();
    rank[files.remove(id % 6)] = 'Q';
    id /= 6;
    for a in 0..4 {
        for b in a + 1..5 {
            if id == 0 {
                rank[files.remove(b)] = 'N';
                rank[files.remove(a)] = 'N';
                for (i, p) in files.iter().zip(['R', 'K', 'R']) {
                    rank[*i] = p
                }
                return rank.into_iter().collect();
            }
            id -= 1;
        }
    }
    unreachable!()
}
#[tauri::command]
pub fn random_start(white: usize, black: usize) -> Result<String, String> {
    if white >= 960 || black >= 960 {
        return Err("Use a start index between 0 and 959".into());
    }
    Ok(format!(
        "{}/pppppppp/8/8/8/8/PPPPPPPP/{} w KQkq - 0 1",
        start(black).to_lowercase(),
        start(white)
    ))
}
pub struct Rules {
    pub pos: Chess,
    pub san: Vec<String>,
    pub clocks: Vec<u32>,
    seen: HashMap<Chess, u8>,
    mode: CastlingMode,
}
impl Rules {
    pub fn replay(l: &Line) -> Result<Self, String> {
        let mode = if frc(l) {
            CastlingMode::Chess960
        } else {
            CastlingMode::Standard
        };
        let f = if l.fen.is_empty() {
            STARTPOS_FEN
        } else {
            &l.fen
        };
        let pos: Chess = Fen::from_ascii(f.as_bytes())
            .map_err(|e| e.to_string())?
            .into_position(mode)
            .map_err(|e: shakmaty::PositionError<Chess>| e.to_string())?;
        let mut r = Self {
            clocks: vec![pos.halfmoves()],
            seen: HashMap::from([(pos.clone(), 1)]),
            pos,
            san: vec![],
            mode,
        };
        for u in &l.moves {
            r.play(u)?;
        }
        Ok(r)
    }
    pub fn side(&self) -> usize {
        usize::from(self.pos.turn() == Color::Black)
    }
    pub fn fen(&self) -> String {
        Fen::from_position(&self.pos, EnPassantMode::Always).to_string()
    }
    pub fn play(&mut self, u: &str) -> Result<(), String> {
        let m = self
            .pos
            .legal_moves()
            .into_iter()
            .find(|&m| UciMove::from_move(m, self.mode).to_string() == u)
            .ok_or_else(|| format!("Illegal move {u}"))?;
        self.san
            .push(SanPlus::from_move_and_play_unchecked(&mut self.pos, m).to_string());
        self.clocks.push(self.pos.halfmoves());
        let count = self.seen.entry(self.pos.clone()).or_default();
        *count = count.saturating_add(1);
        Ok(())
    }
    pub fn outcome(&self) -> (&'static str, &'static str) {
        if self.pos.is_checkmate() {
            (["0-1", "1-0"][self.side()], "Checkmate")
        } else if self.pos.is_stalemate() {
            ("1/2-1/2", "Stalemate")
        } else if self.pos.is_insufficient_material() {
            ("1/2-1/2", "Insufficient material")
        } else if self.pos.halfmoves() >= 100 {
            ("1/2-1/2", "Fifty-move rule")
        } else if self.seen.get(&self.pos).is_some_and(|v| *v >= 3) {
            ("1/2-1/2", "Threefold repetition")
        } else {
            ("*", "")
        }
    }
    pub fn probe(&self, table: &Tablebase<Chess>) -> Option<&'static str> {
        if self.pos.board().occupied().count() > 5
            || !self.pos.castles().castling_rights().is_empty()
        {
            return None;
        }
        use AmbiguousWdl::*;
        match table.probe_wdl(&self.pos).ok()? {
            Win => Some(["1-0", "0-1"][self.side()]),
            Loss => Some(["0-1", "1-0"][self.side()]),
            Draw | BlessedLoss | CursedWin => Some("1/2-1/2"),
            MaybeLoss | MaybeWin => None,
        }
    }
    pub fn snapshot(&self, l: &Line) -> Value {
        let (mut res, why) = self.outcome();
        if matches!(l.result.as_str(), "1-0" | "0-1" | "1/2-1/2") {
            res = &l.result
        }
        let mut d = PgnExportData::from_game(
            &l.fen,
            &crate::chess_core::annotate(&self.san, &l.samples),
            "White",
            "Black",
            GameStatus::Ongoing,
            None,
        );
        d.preserve_headers(&l.headers);
        d.result = res.into();
        let fields = l.fen.split_whitespace().collect::<Vec<_>>();
        if fields.get(1) == Some(&"b") {
            d.starting_side = crate::chess::Color::Black
        }
        d.starting_fullmove = fields.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
        let check = self.pos.is_check().then(|| {
            self.pos
                .board()
                .king_of(self.pos.turn())
                .unwrap()
                .to_string()
        });
        json!({"fen":self.fen(),"result":res,"reason":why,"check":check,"legal":self.pos.legal_moves().into_iter().map(|m|UciMove::from_move(m,self.mode).to_string()).collect::<Vec<_>>(),"opening":"Chess960","san":self.san,"pgn":export_pgn(&d),"clocks":self.clocks})
    }
}
pub fn parse960(text: &str) -> Result<Line, String> {
    let mut l = Line::default();
    let mut body = String::new();
    for line in text.lines().map(str::trim) {
        if let Some(tag) = line.strip_prefix('[').and_then(|x| x.strip_suffix(']')) {
            if let Some((k, v)) = tag.split_once(' ') {
                l.headers.insert(k.into(), v.trim_matches('"').into());
            }
        } else {
            body.push_str(line.split(';').next().unwrap_or_default());
            body.push(' ')
        }
    }
    l.fen = l
        .headers
        .get("FEN")
        .cloned()
        .ok_or("Chess960 requires a starting FEN")?;
    let mut r = Rules::replay(&l)?;
    let tokens = regex::Regex::new(r"\{[^}]*\}|\(|\)|[^()\s{}]+").unwrap();
    let mut depth = 0usize;
    for t in tokens.find_iter(&body).map(|t| t.as_str()) {
        if t == "(" {
            depth += 1;
            continue;
        }
        if t == ")" {
            depth = depth.checked_sub(1).ok_or("Unexpected variation")?;
            continue;
        }
        if depth > 0 || t.starts_with(['{', '$']) {
            continue;
        }
        let t = t
            .rsplit('.')
            .next()
            .unwrap_or("")
            .trim_end_matches(['!', '?']);
        if t.is_empty() {
            continue;
        }
        if matches!(t, "1-0" | "0-1" | "1/2-1/2" | "*") {
            l.result = t.into();
            break;
        }
        let m = t
            .parse::<San>()
            .map_err(|e| e.to_string())?
            .to_move(&r.pos)
            .map_err(|e| e.to_string())?;
        let u = UciMove::from_move(m, CastlingMode::Chess960).to_string();
        r.play(&u)?;
        l.moves.push(u);
    }
    if let Some(res) = l.headers.get("Result").filter(|s| s.as_str() != "*") {
        l.result = res.clone()
    }
    Ok(l)
}
#[test]
fn frc_roundtrip() {
    assert_eq!(start(518), "RNBQKBNR");
    assert_eq!(
        (0..960)
            .map(start)
            .collect::<std::collections::HashSet<_>>()
            .len(),
        960
    );
    for i in 0..960 {
        Rules::replay(&Line {
            fen: random_start(i, 959 - i).unwrap(),
            headers: HashMap::from([("Variant".into(), "Chess960".into())]),
            ..Default::default()
        })
        .unwrap();
    }
    let mut l =
        parse960("[Variant \"Chess960\"]\n[FEN \"k7/8/8/8/8/8/8/1K5R w K - 0 1\"]\n\n1. O-O *")
            .unwrap();
    assert_eq!(l.moves, ["b1h1"]);
    l.result = "*".into();
    assert_eq!(
        parse960(l.snapshot().unwrap()["pgn"].as_str().unwrap())
            .unwrap()
            .moves,
        l.moves
    );
}
