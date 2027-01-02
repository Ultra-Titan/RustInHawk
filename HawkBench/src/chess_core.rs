use crate::{chess::*, pgn::*};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
#[derive(Deserialize, Serialize, Clone, Default)]
#[serde(default)]
pub struct Line {
    pub fen: String,
    pub moves: Vec<String>,
    pub headers: HashMap<String, String>,
    pub result: String,
    pub samples: Vec<Value>,
}
impl Line {
    pub fn parse(s: &str) -> Result<Self, String> {
        if s.lines()
            .any(|l| l.trim().starts_with("[Variant ") && l.to_ascii_lowercase().contains("960"))
        {
            return crate::rules::parse960(s);
        }
        let p = import_pgn_or_fen(s.trim())?;
        Ok(Self {
            fen: p.start_fen,
            moves: p.moves.iter().map(|m| m.to_uci()).collect(),
            headers: p.headers,
            result: p.result_tag,
            samples: vec![],
        })
    }
    pub fn start(&self) -> Result<Board, String> {
        if self.fen.is_empty() {
            Ok(Board::startpos())
        } else {
            Board::from_fen(&self.fen)
        }
    }
    pub fn replay(&self) -> Result<(Board, Vec<String>), String> {
        let mut b = self.start()?;
        let mut sans = vec![];
        for u in &self.moves {
            let m = find_legal_move_uci(&mut b, u).ok_or_else(|| format!("Illegal move {u}"))?;
            sans.push(move_to_san(&mut b, m));
            b.make_move(m);
        }
        Ok((b, sans))
    }
    pub fn position(&self) -> String {
        format!(
            "position fen {}{}",
            if self.fen.is_empty() {
                STARTPOS_FEN
            } else {
                &self.fen
            },
            if self.moves.is_empty() {
                String::new()
            } else {
                format!(" moves {}", self.moves.join(" "))
            }
        )
    }
    pub fn snapshot(&self) -> Result<Value, String> {
        if crate::rules::frc(self) {
            return Ok(crate::rules::Rules::replay(self)?.snapshot(self));
        }
        let (mut b, san) = self.replay()?;
        let clocks = std::iter::once(self.start()?.halfmove_clock)
            .chain(b.history.iter().skip(1).map(|v| v.prev_halfmove_clock))
            .chain(std::iter::once(b.halfmove_clock))
            .take(san.len() + 1)
            .collect::<Vec<_>>();
        let mut moves = MoveList::new();
        generate_legal(&mut b, &mut moves);
        let mut res = result(&mut b);
        if matches!(self.result.as_str(), "1-0" | "0-1" | "1/2-1/2") {
            res = &self.result;
        }
        let mut d = PgnExportData::from_game(
            &self.start()?.to_fen(),
            &annotate(&san, &self.samples),
            "White",
            "Black",
            b.game_status(),
            None,
        );
        d.preserve_headers(&self.headers);
        d.result = res.into();
        let reason = if b.is_repetition(3) {
            "Threefold repetition"
        } else if b.halfmove_clock >= 100 {
            "Fifty-move rule"
        } else {
            match b.game_status() {
                GameStatus::Checkmate(_) => "Checkmate",
                GameStatus::Stalemate => "Stalemate",
                GameStatus::DrawInsufficientMaterial => "Insufficient material",
                _ => "",
            }
        };
        let check = b
            .in_check(b.side)
            .then(|| bitboard::sq_to_str(b.king_sq(b.side)));
        let standard = self.fen.is_empty() || self.fen == STARTPOS_FEN;
        let choices = if standard {
            crate::book_eco::continuations(&mut b, &san)
        } else {
            vec![]
        };
        Ok(
            json!({"reason":reason,"clocks":clocks,"choices":choices,"fen":b.to_fen(),"result":res,"check":check,"legal":moves.as_slice().iter().map(|m|m.to_uci()).collect::<Vec<_>>(),"opening":if standard {crate::book_eco::eco(&san)}else{String::new()},"san":san,"pgn":export_pgn(&d)}),
        )
    }
}
pub fn result(b: &mut Board) -> &'static str {
    let status = b.game_status();
    if !status.is_over() && (b.halfmove_clock >= 100 || b.is_repetition(3)) {
        "1/2-1/2"
    } else {
        status.pgn_result()
    }
}
pub fn suite(text: &str) -> Result<Vec<Line>, String> {
    if text.trim().is_empty() {
        return Ok(vec![Line::default()]);
    }
    if text.trim_start().starts_with('[') {
        let s = text.replace('\r', "");
        let mut games = vec![];
        let mut game = String::new();
        let mut body = false;
        for l in s.lines() {
            if l.starts_with('[') && body {
                games.push(Line::parse(&game)?);
                game.clear();
                body = false;
            }
            if !l.starts_with('[') && !l.trim().is_empty() {
                body = true;
            }
            game.push_str(l);
            game.push('\n');
        }
        games.push(Line::parse(&game)?);
        Ok(games)
    } else {
        text.lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
            .map(|l| {
                let fields = l.split_whitespace().take(4).collect::<Vec<_>>().join(" ");
                Line::parse(&format!("{fields} 0 1"))
            })
            .collect()
    }
}
#[test]
fn positions() {
    let l = Line::parse("1. e4 e5 2. Nf3 *").unwrap();
    let s = l.snapshot().unwrap();
    assert_eq!(
        Line::parse(s["pgn"].as_str().unwrap()).unwrap().moves,
        l.moves
    );
    for (f, m) in [
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1"),
        ("7k/8/8/3pP3/8/8/8/K7 w - d6 0 1", "e5d6"),
        ("7k/P7/8/8/8/8/8/K7 w - - 0 1", "a7a8n"),
    ] {
        let mut l = Line::parse(f).unwrap();
        assert_eq!(l.start().unwrap().to_fen(), f);
        l.moves.push(m.into());
        l.replay().unwrap();
    }
    for f in [
        "7k/8/8/8/8/8/8/K7 w - - 0 1",
        "7k/8/8/8/8/8/8/KR6 w - - 100 1",
        "1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 4. Ng1 Ng8 *",
    ] {
        assert_eq!(
            Line::parse(f).unwrap().snapshot().unwrap()["result"],
            "1/2-1/2"
        );
    }
}
#[test]
fn opening_suites() {
    let epd = suite("7k/8/8/8/8/8/8/KR6 w - - bm Rb8+;").unwrap();
    assert_eq!(epd.len(), 1);
    let pgn = suite("[Event \"a\"]\n\n1. e4 *\n\n[Event \"b\"]\n\n1. d4 *").unwrap();
    assert_eq!(pgn.len(), 2);
    assert_eq!(pgn[1].moves, ["d2d4"]);
}

pub fn annotate(san: &[String], samples: &[Value]) -> Vec<String> {
    san.iter()
        .enumerate()
        .map(|(i, m)| {
            let Some(s) = samples.get(i) else {
                return m.clone();
            };
            if s["book"] == true {
                return format!("{m} {{book}}");
            }
            let v = if let Some(mate) = s["mate"].as_i64() {
                format!("M{mate}")
            } else if let Some(cp) = s["cp"].as_i64() {
                format!("{:+.2}", cp as f64 / 100.)
            } else {
                return m.clone();
            };
            format!(
                "{m} {{{v}/{} {:.3}s}}",
                s["depth"].as_u64().unwrap_or_default(),
                s["time"].as_u64().unwrap_or_default() as f64 / 1000.
            )
        })
        .collect()
}
#[test]
fn telemetry_comments() {
    let mut l = Line::parse("1. e4 e5 2. Nf3 *").unwrap();
    l.samples.push(json!({"cp":42,"depth":18,"time":1200}));
    let s = l.snapshot().unwrap();
    assert!(s["pgn"].as_str().unwrap().contains("{+0.42/18 1.200s}"));
    assert_eq!(s["clocks"], json!([0, 0, 0, 1]));
}
