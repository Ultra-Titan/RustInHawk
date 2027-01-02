use crate::{book::PolyglotBook, chess::Board};
use std::{
    collections::HashMap,
    path::Path,
    sync::{Mutex, OnceLock},
};
struct Openings {
    names: HashMap<String, String>,
    next: HashMap<String, Vec<(String, usize)>>,
}
fn openings() -> &'static Openings {
    static ECO: OnceLock<Openings> = OnceLock::new();
    ECO.get_or_init(|| {
        let mut names = HashMap::new();
        let mut branches: HashMap<String, HashMap<String, usize>> = HashMap::new();
        for [id, name, line] in
            serde_json::from_str::<Vec<[String; 3]>>(include_str!("../ui/assets/eco.json")).unwrap()
        {
            let mut prefix = String::new();
            for san in line.split_whitespace().filter(|s| !s.ends_with('.')) {
                *branches
                    .entry(prefix.clone())
                    .or_default()
                    .entry(san.to_owned())
                    .or_default() += 1;
                if !prefix.is_empty() {
                    prefix.push(' ');
                }
                prefix.push_str(san);
            }
            names.insert(prefix, format!("{id}  {name}"));
        }
        let next = branches
            .into_iter()
            .map(|(key, m)| {
                let mut options = m.into_iter().collect::<Vec<_>>();
                options.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                (key, options)
            })
            .collect();
        Openings { names, next }
    })
}
pub fn continuations(b: &mut Board, moves: &[String]) -> Vec<(String, String, usize)> {
    openings()
        .next
        .get(&moves.join(" "))
        .into_iter()
        .flatten()
        .filter_map(|(san, count)| {
            crate::pgn::san_to_move(b, san).map(|m| (san.clone(), m.to_uci(), *count))
        })
        .collect()
}
#[test]
fn legal_opening_choices() {
    let mut board = Board::startpos();
    let choices = continuations(&mut board, &[]);
    assert!(choices
        .iter()
        .any(|(san, u, n)| san == "e4" && u == "e2e4" && *n > 0));
}
pub fn eco(moves: &[String]) -> String {
    let db = &openings().names;
    (1..=moves.len().min(60))
        .rev()
        .find_map(|n| db.get(&moves[..n].join(" ")))
        .cloned()
        .unwrap_or_default()
}
static CACHE: Mutex<Option<PolyglotBook>> = Mutex::new(None);
pub fn contains(path: &str, b: &Board, m: crate::chess::Move) -> Result<bool, String> {
    if path.is_empty() {
        return Ok(false);
    }
    let mut c = CACHE.lock().unwrap();
    if c.as_ref().is_none_or(|x| x.path() != Path::new(path)) {
        *c = Some(PolyglotBook::open(Path::new(path))?);
    }
    Ok(c.as_ref().unwrap().candidates(b).iter().any(|e| e.mv == m))
}
pub fn probe(path: &str, b: &Board, seed: u64) -> Result<Option<String>, String> {
    if path.is_empty() {
        return Ok(None);
    }

    let mut c = CACHE.lock().unwrap();
    if c.as_ref().is_none_or(|x| x.path() != Path::new(path)) {
        *c = Some(PolyglotBook::open(Path::new(path))?);
    }
    Ok(c.as_ref().unwrap().probe(b, seed).map(|m| m.to_uci()))
}
