use crate::{chess::*, chess_core::*, pgn::move_to_san, uci_pool::*};
use serde_json::{json, Value};
use tauri::{AppHandle, Emitter};
fn wp(i: &Value) -> f64 {
    if let Some(w) = i["wdl"].as_array().filter(|w| w.len() == 3) {
        return (w[0].as_f64().unwrap_or(0.) + w[1].as_f64().unwrap_or(0.) / 2.) / 1000.;
    }
    1. / (1. + (-(cp(i) as f64) / 400.).exp())
}
fn classify(loss: f64, best: bool, book: bool, win: bool, sac: bool, gap: f64) -> &'static str {
    if book {
        "Book"
    } else if best && sac && gap > 0.1 {
        "Brilliant"
    } else if best && gap > 0.12 {
        "Great"
    } else if best {
        "Best"
    } else if win {
        "Missed Win"
    } else if loss >= 0.2 {
        "Blunder"
    } else if loss >= 0.1 {
        "Mistake"
    } else if loss >= 0.05 {
        "Inaccuracy"
    } else if loss >= 0.02 {
        "Good"
    } else {
        "Excellent"
    }
}
fn piece(b: &Board, s: u8) -> &'static str {
    ["pawn", "knight", "bishop", "rook", "queen", "king"][b.piece_at(s).unwrap().kind.index()]
}
fn motif(before: &Board, b: &Board, m: Move, best: Move, miss: bool) -> (String, bool) {
    let us = before.side;
    let them = b.side;
    let sq = m.to_sq();
    let king = b.king_sq(them);
    let name = piece(b, sq);
    let to = bitboard::sq_to_str(sq);
    let hanging = |s| b.is_square_attacked(s, them) && !b.is_square_attacked(s, us);
    let offered = hanging(sq) && !m.is_capture() && name != "pawn";
    let note = || {
        if miss {
            return "A forced mate was available. Start with the forcing line below.".into();
        }
        let mut targets = vec![];
        let mut pins = vec![];
        for s in 0..64 {
            if let Some(p) = b.piece_at(s) {
                if p.color == them
                    && b.attackers_to(s, b.occ_all) & (1 << sq) != 0
                    && p.kind != PieceKind::Pawn
                {
                    targets.push(format!("{} on {}", piece(b, s), bitboard::sq_to_str(s)));
                    if matches!(name, "rook" | "bishop" | "queen") {
                        let dx = (s as i32 % 8 - sq as i32 % 8).signum();
                        let dy = (s as i32 / 8 - sq as i32 / 8).signum();
                        let (mut x, mut y) = (s as i32 % 8 + dx, s as i32 / 8 + dy);
                        while (0..8).contains(&x) && (0..8).contains(&y) {
                            let r = (x + 8 * y) as u8;
                            if let Some(q) = b.piece_at(r) {
                                if q.color == them {
                                    pins.push(format!(
                                        "The {name} on {to} creates a {} along {} and {}.",
                                        if p.kind.index() < q.kind.index() {
                                            "pin"
                                        } else {
                                            "skewer threat"
                                        },
                                        bitboard::sq_to_str(s),
                                        bitboard::sq_to_str(r)
                                    ));
                                }
                                break;
                            }
                            x += dx;
                            y += dy;
                        }
                    }
                }
            }
        }
        if targets.len() > 1 {
            return format!("The {name} forks the {} and {}.", targets[0], targets[1]);
        }
        if let Some(pin) = pins.pop() {
            return pin;
        }
        if b.in_check(them)
            && king / 8 == if them == Color::White { 0 } else { 7 }
            && matches!(name, "rook" | "queen")
        {
            return "The check presses the back rank. Count the king's escape squares.".into();
        }
        for s in 0..64 {
            if b.piece_at(s).is_some_and(|p| {
                p.color == us
                    && matches!(
                        p.kind,
                        PieceKind::Knight | PieceKind::Bishop | PieceKind::Rook | PieceKind::Queen
                    )
            }) && hanging(s)
            {
                return format!(
                    "The {} on {} is attacked and undefended. Check the capture first.",
                    piece(b, s),
                    bitboard::sq_to_str(s)
                );
            }
        }
        let danger = |p: &Board| {
            let k = p.king_sq(us);
            (0..64)
                .filter(|&s| {
                    bitboard::attacks().king_attacks(k) & (1 << s) != 0
                        && p.is_square_attacked(s, them)
                })
                .count()
        };
        if danger(b) > danger(before) {
            return "The opponent now controls more squares around your king. Look for checks."
                .into();
        }
        if name == "pawn"
            && !(0u8..64).any(|s| {
                (s % 8).abs_diff(sq % 8) <= 1
                    && (if us == Color::White {
                        s / 8 > sq / 8
                    } else {
                        s / 8 < sq / 8
                    })
                    && b.piece_at(s)
                        .is_some_and(|p| p.color == them && p.kind == PieceKind::Pawn)
            })
        {
            return format!("The passed pawn on {to} can advance without meeting an enemy pawn. Find its blockader.");
        }
        if b.halfmove_clock >= 80 || b.is_repetition(2) {
            return "The draw rules are coming into play. Look for a pawn break before repeating."
                .into();
        }
        let material = |c| {
            before
                .mailbox
                .iter()
                .flatten()
                .filter(|p| p.color == c)
                .map(|p| [1, 3, 3, 5, 9, 0][p.kind.index()])
                .sum::<i32>()
        };
        if !m.is_capture() && best.is_capture() && material(us) > material(them) + 2 {
            return "With extra material, compare the simplifying capture against keeping tension."
                .into();
        }
        if b.fullmove_number < 12
            && [1, 2, 5, 6]
                .iter()
                .filter(|&&s| {
                    b.piece_at(s + if us == Color::White { 0 } else { 56 })
                        .is_some_and(|p| {
                            p.color == us && matches!(p.kind, PieceKind::Knight | PieceKind::Bishop)
                        })
                })
                .count()
                >= 3
        {
            return "At least three minor pieces still sit on their home squares. Consider developing one.".into();
        }
        format!("On {to}, the {name} is attacked by {} enemy pieces. Check the reply before committing.",(b.attackers_to(sq,b.occ_all)&b.occ_color[them.index()]).count_ones())
    };
    (note(), offered)
}
const QUESTIONS: &str = include_str!("coach.txt");
fn comment(hash: u64, san: &str, note: &str, pv: &str) -> String {
    let lead = QUESTIONS
        .lines()
        .nth(hash as usize % QUESTIONS.lines().count())
        .unwrap()
        .replace('@', san);
    format!("{lead} {note} Engine line: {pv}")
}
pub async fn review(
    app: AppHandle,
    mut p: Profile,
    line: Line,
    book: String,
) -> Result<Vec<Value>, String> {
    p.values.insert("MultiPV".into(), "2".into());
    let mut e = Engine::open(&p, None).await?;
    let mut b = line.start()?;
    let mut l = Line {
        fen: line.fen.clone(),
        ..Default::default()
    };
    let mut rows = vec![];
    for (i, u) in line.moves.iter().enumerate() {
        let (best, a, alt) = e.search(&l, "go depth 9", 30000).await?;
        let bm = find_legal_move_uci(&mut b, &best).ok_or("Missing best move")?;
        let m = find_legal_move_uci(&mut b, u).ok_or("Illegal review move")?;
        let san = move_to_san(&mut b, m);
        let before = b.clone();
        b.make_move(m);
        l.moves.push(u.clone());
        let res = result(&mut b);
        let mut post = None;
        let after = if res != "*" {
            if res == "1/2-1/2" {
                0.5
            } else {
                1.
            }
        } else if m == bm {
            wp(&a)
        } else {
            let (_, r, _) = e.search(&l, "go depth 9", 30000).await?;
            let probability = 1. - wp(&r);
            post = Some(r);
            probability
        };
        let loss = (wp(&a) - after).max(0.);
        let gap = if alt["pv"].is_array() {
            wp(&a) - wp(&alt)
        } else {
            0.
        };
        let (note, sac) = motif(
            &before,
            &b,
            m,
            bm,
            m != bm && a["mate"].as_i64().unwrap_or(0) > 0 && after < 0.99,
        );
        let bookmove = crate::book_eco::contains(&book, &before, m)?;
        let class = classify(
            loss,
            m == bm,
            bookmove,
            wp(&a) > 0.9 && after < 0.65,
            sac,
            gap,
        );
        let mut board = before.clone();
        let mut pv = vec![];
        for v in a["pv"].as_array().into_iter().flatten().take(6) {
            if let Some(mv) = find_legal_move_uci(&mut board, v.as_str().unwrap_or("")) {
                pv.push(move_to_san(&mut board, mv));
                board.make_move(mv);
            } else {
                break;
            }
        }
        // Report the played line, even when it diverges from the coach's PV.
        let sample = post.as_ref().unwrap_or(&a);
        let white = if post.is_some() { b.side } else { before.side } == Color::White;
        let mut wdl = sample["wdl"].clone();
        if !white {
            if let Some(values) = wdl.as_array_mut() {
                values.reverse()
            }
        }
        let sign = if white { 1 } else { -1 };
        let score = match res {
            "1-0" => 30000,
            "0-1" => -30000,
            "1/2-1/2" => 0,
            _ => cp(sample) * sign,
        };
        let explanation = match res {
            "1-0" | "0-1" => format!("{san} is checkmate. The king has no escape, and no legal reply can remove the check."),
            "1/2-1/2" => format!("{san} ends the game in a draw."),
            _ => comment(b.hash ^ i as u64, &san, &note, &pv.join(" ")),
        };
        rows.push(json!({
          "class":class,"side":before.side.index(),"score":score,
          "depth":sample["depth"],"nps":sample["nps"],"time":sample["time"],"wdl":wdl,
          "mate":if res=="*"{sample["mate"].as_i64().map(|x|x*sign)}else{None},
          "accuracy":100.*(1.-loss),"best":best,"pv":a["pv"],
          "terminal":res!="*", "note":explanation
        }));
        app.emit("review-progress", i + 1).ok();
    }
    Ok(rows)
}
#[test]
fn coach() {
    assert!(
        QUESTIONS
            .lines()
            .collect::<std::collections::HashSet<_>>()
            .len()
            >= 100
    );
    let mut before = Board::from_fen("r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1").unwrap();
    let mv = find_legal_move_uci(&mut before, "b5c7").unwrap();
    let mut after = before.clone();
    after.make_move(mv);
    let (text, _) = motif(&before, &after, mv, mv, false);
    assert!(text.contains("forks") && text.contains("a8") && text.contains("e8"));
    assert_eq!(classify(0.3, false, false, false, false, 0.), "Blunder");
    assert!(comment(4, "Nc7", "Fork.", "Nc7 Ke7").contains("Fork."));
}
