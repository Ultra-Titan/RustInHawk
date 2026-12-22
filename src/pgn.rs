//! SAN move conversion/parsing and PGN import/export with custom FEN support.

use std::collections::HashMap;
use crate::chess::bitboard::*;
use crate::chess::board::{Board, GameStatus, STARTPOS_FEN};
use crate::chess::movegen::{find_legal_move_uci, generate_legal, MoveList};
/// Converts a legal move on `board` (BEFORE `make_move` is called) to Standard Algebraic Notation (SAN),
/// including full file/rank disambiguation, capture `x`, promotion `=Q`, check `+`, and checkmate `#`.
pub fn move_to_san(board: &mut Board, mv: Move) -> String {
    let from = mv.from_sq();
    let to = mv.to_sq();
    let mut san = String::with_capacity(8);
    if mv.flags() == FLAG_KING_CASTLE {
        san.push_str("O-O");
    } else if mv.flags() == FLAG_QUEEN_CASTLE {
        san.push_str("O-O-O");
    } else {
        let piece = board.mailbox[from as usize].expect("move_to_san on empty from square");
        if piece.kind == PieceKind::Pawn {
            if mv.is_capture() {
                san.push((b'a' + sq_file(from)) as char);
                san.push('x');
            }
            san.push_str(&sq_to_str(to));
            if let Some(promo) = mv.promotion_piece() {
                san.push('=');
                san.push(promo.to_san_char());
            }
        } else {
            san.push(piece.kind.to_san_char());
            // Check all legal moves of the same piece kind to the same destination for disambiguation
            let mut legal = MoveList::new();
            generate_legal(board, &mut legal);
            let mut same_dest = Vec::new();
            for &cand in legal.as_slice() {
                if cand != mv && cand.to_sq() == to {
                    if let Some(cp) = board.mailbox[cand.from_sq() as usize] {
                        if cp == piece {
                            same_dest.push(cand.from_sq());
                        }
                    }
                }
            }
            if !same_dest.is_empty() {
                let from_f = sq_file(from);
                let from_r = sq_rank(from);
                let file_conflict = same_dest.iter().any(|&s| sq_file(s) == from_f);
                let rank_conflict = same_dest.iter().any(|&s| sq_rank(s) == from_r);
                if !file_conflict {
                    san.push((b'a' + from_f) as char);
                } else if !rank_conflict {
                    san.push((b'1' + from_r) as char);
                } else {
                    san.push((b'a' + from_f) as char);
                    san.push((b'1' + from_r) as char);
                }
            }
            if mv.is_capture() {
                san.push('x');
            }
            san.push_str(&sq_to_str(to));
        }
    }
    // Append '+' or '#' based on resulting position
    board.make_move(mv);
    if board.in_check(board.side) {
        let mut replies = MoveList::new();
        generate_legal(board, &mut replies);
        if replies.is_empty() {
            san.push('#');
        } else {
            san.push('+');
        }
    }
    board.unmake_move();
    san
}
/// Parses a SAN (or coordinate UCI) move token against `board` and returns the matching legal `Move`.
pub fn san_to_move(board: &mut Board, raw: &str) -> Option<Move> {
    let cleaned = raw
        .trim()
        .trim_end_matches(|c| matches!(c, '+' | '#' | '!' | '?'));
    if cleaned.is_empty() || !cleaned.is_ascii() {
        return None;
    }
    let mut legal = MoveList::new();
    generate_legal(board, &mut legal);
    // Castling (accept both O-O and 0-0)
    if cleaned == "O-O" || cleaned == "0-0" {
        return legal
            .as_slice()
            .iter()
            .copied()
            .find(|m| m.flags() == FLAG_KING_CASTLE);
    }
    if cleaned == "O-O-O" || cleaned == "0-0-0" {
        return legal
            .as_slice()
            .iter()
            .copied()
            .find(|m| m.flags() == FLAG_QUEEN_CASTLE);
    }
    // Parse optional promotion suffix (`=Q` or trailing `Q` after rank 1/8)
    let mut core = cleaned;
    let mut promo_kind: Option<PieceKind> = None;
    if let Some(eq_idx) = core.find('=') {
        let p_str = &core[eq_idx + 1..];
        if !matches!(p_str, "N" | "B" | "R" | "Q") {
            return None;
        }
        promo_kind = PieceKind::from_char(p_str.as_bytes()[0] as char);
        core = &core[..eq_idx];
    } else if core.len() >= 3 {
        let last_ch = core.chars().last().unwrap();
        if matches!(last_ch, 'Q' | 'R' | 'B' | 'N') {
            promo_kind = PieceKind::from_char(last_ch);
            core = &core[..core.len() - 1];
        }
    }
    let bytes = core.as_bytes();
    if bytes.len() < 2 {
        return find_legal_move_uci(board, cleaned);
    }
    // Determine piece kind
    let (piece_kind, rest) = match bytes[0] {
        b'N' => (PieceKind::Knight, &core[1..]),
        b'B' => (PieceKind::Bishop, &core[1..]),
        b'R' => (PieceKind::Rook, &core[1..]),
        b'Q' => (PieceKind::Queen, &core[1..]),
        b'K' => (PieceKind::King, &core[1..]),
        _ => (PieceKind::Pawn, core),
    };
    if rest.len() < 2 {
        return None;
    }
    let (prefix, dest) = rest.split_at(rest.len() - 2);
    let Some(to_sq) = str_to_sq(dest) else {
        return find_legal_move_uci(board, cleaned);
    };
    let capture = prefix.ends_with(['x', ':']);
    let disambig = if capture {
        &prefix[..prefix.len() - 1]
    } else {
        prefix
    };
    let (req_file, req_rank) = match disambig.as_bytes() {
        [] => (None, None),
        [f @ b'a'..=b'h'] => (Some(f - b'a'), None),
        [r @ b'1'..=b'8'] => (None, Some(r - b'1')),
        [f @ b'a'..=b'h', r @ b'1'..=b'8'] => (Some(f - b'a'), Some(r - b'1')),
        _ => return None,
    };
    if piece_kind == PieceKind::Pawn && (req_rank.is_some() || capture != req_file.is_some()) {
        return find_legal_move_uci(board, cleaned);
    }
    let us = board.side;
    let want_piece = Piece::new(us, piece_kind);
    let mut matches = Vec::new();
    for &mv in legal.as_slice() {
        if mv.to_sq() != to_sq || mv.is_capture() != capture {
            continue;
        }
        if board.mailbox[mv.from_sq() as usize] != Some(want_piece) {
            continue;
        }
        if let Some(rf) = req_file {
            if sq_file(mv.from_sq()) != rf {
                continue;
            }
        }
        if let Some(rr) = req_rank {
            if sq_rank(mv.from_sq()) != rr {
                continue;
            }
        }
        if mv.is_promotion() {
            if mv.promotion_piece() != promo_kind {
                continue;
            }
        } else if promo_kind.is_some() {
            continue;
        }
        matches.push(mv);
    }
    if matches.len() == 1 {
        Some(matches[0])
    } else if matches.is_empty() {
        find_legal_move_uci(board, cleaned)
    } else {
        None
    }
}
#[derive(Clone, Debug)]
pub struct ParsedPgn {
    pub headers: HashMap<String, String>,
    pub start_fen: String,
    pub moves: Vec<Move>,
    pub san_moves: Vec<String>,
    pub final_board: Board,
    pub result_tag: String,
}
#[derive(Clone, Debug)]
pub struct PgnExportData {
    pub event: String,
    pub site: String,
    pub date: String,
    pub round: String,
    pub white: String,
    pub black: String,
    pub result: String,
    pub opening: Option<String>,
    pub start_fen: String,
    pub san_moves: Vec<String>,
    pub starting_fullmove: u16,
    pub starting_side: Color,
    pub extra_headers: std::collections::BTreeMap<String, String>,
}
impl PgnExportData {
    pub fn preserve_headers(&mut self, headers: &HashMap<String, String>) {
        for (key, value) in headers {
            match key.as_str() {
                "Event" => self.event.clone_from(value),
                "Site" => self.site.clone_from(value),
                "Date" => self.date.clone_from(value),
                "Round" => self.round.clone_from(value),
                "White" => self.white.clone_from(value),
                "Black" => self.black.clone_from(value),
                "Opening" => self.opening = Some(value.clone()),
                "SetUp" | "FEN" | "Result" => (),
                _ => {
                    self.extra_headers.insert(key.clone(), value.clone());
                }
            }
        }
    }

    pub fn from_game(
        start_fen: &str,
        san_moves: &[String],
        white: &str,
        black: &str,
        status: GameStatus,
        opening: Option<&str>,
    ) -> Self {
        let start_b = Board::from_fen(start_fen).unwrap_or_else(|_| Board::startpos());
        let date = chrono::Local::now().format("%Y.%m.%d").to_string();
        Self {
            event: "RustInHawk Match".to_string(),
            site: "RustInHawk Desktop".to_string(),
            date,
            round: "1".to_string(),
            white: white.to_string(),
            black: black.to_string(),
            result: status.pgn_result().to_string(),
            opening: opening.map(|s| s.to_string()),
            start_fen: start_fen.to_string(),
            san_moves: san_moves.to_vec(),
            starting_fullmove: start_b.fullmove_number,
            starting_side: start_b.side,
            extra_headers: Default::default(),
        }
    }
}
fn escape_pgn_tag(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            _ => out.push(ch),
        }
    }
    out
}
/// Exports a PGN string with Seven Tag Roster, optional `[Opening]`, and `[SetUp]`/`[FEN]`
/// headers when starting from a non-standard position.
pub fn export_pgn(data: &PgnExportData) -> String {
    let mut out = String::with_capacity(512);
    out.push_str(&format!("[Event \"{}\"]\n", escape_pgn_tag(&data.event)));
    out.push_str(&format!("[Site \"{}\"]\n", escape_pgn_tag(&data.site)));
    out.push_str(&format!("[Date \"{}\"]\n", escape_pgn_tag(&data.date)));
    out.push_str(&format!("[Round \"{}\"]\n", escape_pgn_tag(&data.round)));
    out.push_str(&format!("[White \"{}\"]\n", escape_pgn_tag(&data.white)));
    out.push_str(&format!("[Black \"{}\"]\n", escape_pgn_tag(&data.black)));
    out.push_str(&format!("[Result \"{}\"]\n", escape_pgn_tag(&data.result)));
    if let Some(ref op) = data.opening {
        if !op.is_empty() {
            out.push_str(&format!("[Opening \"{}\"]\n", escape_pgn_tag(op)));
        }
    }
    if data.start_fen.trim() != STARTPOS_FEN {
        out.push_str("[SetUp \"1\"]\n");
        out.push_str(&format!(
            "[FEN \"{}\"]\n",
            escape_pgn_tag(data.start_fen.trim())
        ));
    }
    for (key, value) in &data.extra_headers {
        out.push_str(&format!("[{} \"{}\"]\n", key, escape_pgn_tag(value)));
    }
    out.push('\n');
    // Emit movetext wrapped cleanly around ~80 columns
    let mut line_len = 0usize;
    let mut move_num = u32::from(data.starting_fullmove);
    let mut side = data.starting_side;
    for (idx, san) in data.san_moves.iter().enumerate() {
        let token = if side == Color::White {
            format!("{}. {}", move_num, san)
        } else if idx == 0 {
            format!("{}... {}", move_num, san)
        } else {
            san.clone()
        };
        if line_len > 0 && line_len + 1 + token.len() > 80 {
            out.push('\n');
            line_len = 0;
        } else if line_len > 0 {
            out.push(' ');
            line_len += 1;
        }
        out.push_str(&token);
        line_len += token.len();
        if side == Color::Black {
            move_num += 1;
        }
        side = side.flip();
    }
    if line_len > 0 {
        if line_len + 1 + data.result.len() > 80 {
            out.push('\n');
        } else {
            out.push(' ');
        }
    }
    out.push_str(&data.result);
    out.push('\n');
    out
}
/// Strips `{...}` comments, `;...` line comments, nested `(...)` RAV variations, and `$N` NAGs.
fn tokenize_pgn_movetext(body: &str) -> (Vec<String>, Option<String>) {
    let mut cleaned = String::with_capacity(body.len());
    let chars: Vec<char> = body.chars().collect();
    let mut i = 0usize;
    let mut paren_depth = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '{' {
            i += 1;
            while i < chars.len() && chars[i] != '}' {
                i += 1;
            }
            if i < chars.len() {
                i += 1;
            }
            cleaned.push(' ');
        } else if ch == ';' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            cleaned.push(' ');
        } else if ch == '(' {
            paren_depth += 1;
            i += 1;
        } else if ch == ')' {
            paren_depth = paren_depth.saturating_sub(1);
            i += 1;
        } else {
            if paren_depth == 0 {
                cleaned.push(ch);
            }
            i += 1;
        }
    }
    let mut tokens = Vec::new();
    for raw_tok in cleaned.split_whitespace() {
        // Strip numeric annotation glyphs like $1, $14
        if raw_tok.starts_with('$') {
            continue;
        }
        // Handle glued move numbers like "1.e4" or "12...Nf6"
        let tok = if let Some(dot_idx) = raw_tok.rfind('.') {
            let prefix = &raw_tok[..=dot_idx];
            if prefix.chars().all(|c| c.is_ascii_digit() || c == '.') {
                &raw_tok[dot_idx + 1..]
            } else {
                raw_tok
            }
        } else {
            raw_tok
        };
        if tok.is_empty()
            || matches!(tok, "!" | "?" | "!!" | "??" | "!?" | "?!")
            || tok.eq_ignore_ascii_case("e.p.")
        {
            continue;
        }
        if matches!(tok, "1-0" | "0-1" | "1/2-1/2" | "*") {
            return (tokens, Some(tok.to_owned()));
        }
        tokens.push(tok.to_string());
    }
    (tokens, None)
}
fn parse_pgn_header(trimmed: &str) -> Option<(String, String)> {
    if !(trimmed.starts_with('[') && trimmed.ends_with(']')) {
        return None;
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let first_q = inner.find('"')?;
    let last_q = inner.rfind('"')?;
    if last_q <= first_q {
        return None;
    }
    let key = inner[..first_q].trim().to_string();
    if key.is_empty() {
        return None;
    }
    let raw_val = &inner[first_q + 1..last_q];
    let mut val = String::with_capacity(raw_val.len());
    let mut chars = raw_val.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            if let Some(esc) = chars.next() {
                match esc {
                    '\\' => val.push('\\'),
                    '"' => val.push('"'),
                    other => {
                        val.push('\\');
                        val.push(other);
                    }
                }
            } else {
                val.push('\\');
            }
        } else {
            val.push(ch);
        }
    }
    Some((key, val))
}
/// Parses a PGN document (headers and movetext, including `[FEN]`, comments, RAVs, and NAGs).
pub fn parse_pgn(input: &str) -> Result<ParsedPgn, String> {
    let mut headers: HashMap<String, String> = HashMap::new();
    let mut movetext_lines = Vec::new();
    let mut in_movetext = false;
    let mut in_comment = false;
    for line in input.lines() {
        let trimmed = line.trim();
        if !in_movetext {
            if trimmed.is_empty() {
                continue;
            }
            if let Some((key, val)) = parse_pgn_header(trimmed) {
                headers.insert(key, val);
                continue;
            }
            in_movetext = true;
        } else if !in_comment && parse_pgn_header(trimmed).is_some() {
            // Stop at the start of a subsequent game header block.
            break;
        }
        for ch in line.chars() {
            if in_comment {
                if ch == '}' {
                    in_comment = false;
                }
            } else if ch == ';' {
                break;
            } else if ch == '{' {
                in_comment = true;
            }
        }
        movetext_lines.push(line);
    }
    let start_fen = headers
        .get("FEN")
        .cloned()
        .unwrap_or_else(|| STARTPOS_FEN.to_string());
    let mut board = Board::from_fen(&start_fen)?;
    let body = movetext_lines.join("\n");
    let (tokens, result) = tokenize_pgn_movetext(&body);
    let mut moves = Vec::with_capacity(tokens.len());
    let mut san_moves = Vec::with_capacity(tokens.len());
    for (idx, tok) in tokens.iter().enumerate() {
        let mv = san_to_move(&mut board, tok).ok_or_else(|| {
            format!(
                "Illegal or unrecognized SAN move '{}' at ply {}",
                tok,
                idx + 1
            )
        })?;
        let canonical_san = move_to_san(&mut board, mv);
        board.make_move(mv);
        moves.push(mv);
        san_moves.push(canonical_san);
    }
    // A decisive or drawn header takes precedence over conflicting movetext.
    let result_tag = headers
        .get("Result")
        .filter(|s| matches!(s.as_str(), "1-0" | "0-1" | "1/2-1/2"))
        .cloned()
        .or(result)
        .unwrap_or_else(|| "*".to_string());
    Ok(ParsedPgn {
        headers,
        start_fen,
        moves,
        san_moves,
        final_board: board,
        result_tag,
    })
}
/// Detects whether pasted text is a single-line FEN or a PGN game and parses it.
pub fn import_pgn_or_fen(text: &str) -> Result<ParsedPgn, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("Input is empty".into());
    }
    // Single-line FEN heuristic (contains 7 '/' slashes and no '[' PGN tags)
    if !trimmed.contains('[') && trimmed.lines().count() == 1 && trimmed.matches('/').count() == 7 {
        let board = Board::from_fen(trimmed)?;
        return Ok(ParsedPgn {
            headers: HashMap::new(),
            start_fen: board.to_fen(),
            moves: Vec::new(),
            san_moves: Vec::new(),
            final_board: board,
            result_tag: "*".to_string(),
        });
    }
    parse_pgn(trimmed)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_pgn_parse_and_export_roundtrip() {
        let sample = r#"
[Event "World Championship"]
[Site "Reykjavik"]
[Date "1972.07.23"]
[Round "6"]
[White "Fischer, Robert J."]
[Black "Spassky, Boris V."]
[Result "1-0"]
1. c4 {English / QGD transposition} e6 2. Nf3 d5 3. d4 Nf6 4. Nc3 Be7 5. Bg5 O-O
6. e3 h6 7. Bh4 b6 (7... Ne4 8. Bxe7 Qxe7) 8. cxd5 Nxd5 $1 9. Bxe7 Qxe7 10. Nxd5 exd5 1-0
"#;
        let parsed = parse_pgn(sample).unwrap();
        assert_eq!(parsed.moves.len(), 20);
        assert_eq!(parsed.san_moves[0], "c4");
        assert_eq!(parsed.san_moves[14], "cxd5");
        assert_eq!(parsed.san_moves[19], "exd5");
        let export_data = PgnExportData::from_game(
            &parsed.start_fen,
            &parsed.san_moves,
            "Fischer, Robert J.",
            "Spassky, Boris V.",
            GameStatus::Checkmate(Color::White),
            Some("Queen's Gambit Declined · Tartakower"),
        );
        let exported = export_pgn(&export_data);
        assert!(exported.contains("[Opening \"Queen's Gambit Declined · Tartakower\"]"));
        let reparsed = parse_pgn(&exported).unwrap();
        assert_eq!(reparsed.moves, parsed.moves);
        assert_eq!(reparsed.final_board.to_fen(), parsed.final_board.to_fen());
    }
    #[test]
    fn test_pgn_custom_fen_setup_and_san_disambiguation() {
        // Two white rooks on a1 and h1 can both reach d1 -> must disambiguate Rad1 vs Rhd1
        let custom_fen = "4k3/8/8/8/8/8/4K3/R6R w - - 0 1";
        let mut b = Board::from_fen(custom_fen).unwrap();
        let mv = san_to_move(&mut b, "Rad1").unwrap();
        assert_eq!(move_to_san(&mut b, mv), "Rad1");
        let export_data = PgnExportData::from_game(
            custom_fen,
            &["Rad1".to_string()],
            "White",
            "Black",
            GameStatus::Ongoing,
            None,
        );
        let pgn = export_pgn(&export_data);
        assert!(pgn.contains("[SetUp \"1\"]"));
        assert!(pgn.contains(&format!("[FEN \"{}\"]", custom_fen)));
        let parsed = import_pgn_or_fen(&pgn).unwrap();
        assert_eq!(parsed.moves.len(), 1);
        assert_eq!(parsed.moves[0], mv);
    }
    #[test]
    fn test_pgn_san_non_ascii_ambiguous_multigame_and_escaping() {
        let mut start = Board::startpos();
        assert_eq!(san_to_move(&mut start, "éa"), None);

        let mut ambig = Board::from_fen("4k3/8/8/8/8/8/4K3/R6R w - - 0 1").unwrap();
        assert_eq!(san_to_move(&mut ambig, "Rd1"), None);

        let multi = r#"
[Event "Game 1"]
[Result "1-0"]

1. e4 e5 1-0

[Event "Game 2"]
[SetUp "1"]
[FEN "4k3/8/8/8/8/8/4K3/R6R w - - 0 1"]
[Result "*"]

1. Rad1 *
"#;
        let parsed = parse_pgn(multi).unwrap();
        assert_eq!(parsed.start_fen, STARTPOS_FEN);
        assert_eq!(parsed.san_moves, vec!["e4", "e5"]);
        assert_eq!(parsed.headers.get("Event").map(String::as_str), Some("Game 1"));

        let mut export_data = PgnExportData::from_game(
            STARTPOS_FEN,
            &["e4".to_string(), "e5".to_string()],
            "Player \"A\" \\ One",
            "Player \"B\"",
            GameStatus::Ongoing,
            None,
        );
        export_data.event = "Match \"Test\" \\ 1".to_string();
        let exported = export_pgn(&export_data);
        let roundtrip = parse_pgn(&exported).unwrap();
        assert_eq!(
            roundtrip.headers.get("White").map(String::as_str),
            Some("Player \"A\" \\ One")
        );
        assert_eq!(
            roundtrip.headers.get("Black").map(String::as_str),
            Some("Player \"B\"")
        );
        assert_eq!(
            roundtrip.headers.get("Event").map(String::as_str),
            Some("Match \"Test\" \\ 1")
        );
    }

    #[test]
    fn strict_san_and_disambiguation() {
        let mut b = Board::startpos();
        for bad in [
            "N@f3", "Nggf3", "Nabf3", "N11f3", "N1gf3", "Nxf3", "Nf3=", "Nf3=P",
        ] {
            assert!(san_to_move(&mut b, bad).is_none(), "{bad}");
        }
        for (fen, san) in [
            ("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "R1d1"),
            ("k7/8/8/8/7Q/8/8/6K1 w - - 0 1", "Qh4e1"),
            ("4k3/8/8/8/8/8/8/N3K3 w - - 0 1", "Nab3"),
            ("4k3/8/8/8/8/8/8/4K2R w K - 0 1", "0-0"),
        ] {
            assert!(
                san_to_move(&mut Board::from_fen(fen).unwrap(), san).is_some(),
                "{san}"
            );
        }
        let mut b = Board::from_fen("k7/4P3/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert!(san_to_move(&mut b, "e8=Q").is_some());
        for bad in ["e8=Q=R", "e8=QQ", "e8=K", "e8=", "e8==Q"] {
            assert!(san_to_move(&mut b, bad).is_none());
        }
    }

    #[test]
    fn result_precedence_and_large_move_numbers() {
        for r in ["1-0", "0-1", "1/2-1/2", "*"] {
            for head in ["", "[Result \"*\"]\n"] {
                assert_eq!(
                    parse_pgn(&format!("{head}1.e4 (1.d4 0-1) {r}"))
                        .unwrap()
                        .result_tag,
                    r
                );
            }
        }
        assert_eq!(
            parse_pgn("[Result \"1-0\"]\n1.e4 0-1").unwrap().result_tag,
            "1-0"
        );
        let data = PgnExportData::from_game(
            "7k/8/8/8/8/8/8/KQ6 b - - 0 65535",
            &["Kg8".into(), "Ka2".into()],
            "White",
            "Black",
            GameStatus::Ongoing,
            None,
        );
        assert!(export_pgn(&data).contains("65535... Kg8 65536. Ka2"));
    }

    #[test]
    fn skips_spaced_annotations_and_ep_tokens() {
        let pgn = "1. e4 ! c6 ? 2. e5 !? d5 ?! 3. exd6 e.p. !! exd6 ?? 4. Nf3 E.P. 1-0";
        let parsed = parse_pgn(pgn).unwrap();
        assert_eq!(parsed.result_tag, "1-0");
        assert_eq!(
            parsed.san_moves,
            vec!["e4", "c6", "e5", "d5", "exd6", "exd6", "Nf3"]
        );
    }
}
