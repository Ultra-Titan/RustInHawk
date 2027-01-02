use crate::{book_eco, chess::STARTPOS_FEN, chess_core::*, sprt, uci_pool::*};
use serde::Deserialize;
use serde_json::json;
use std::{collections::HashMap, path::PathBuf, sync::Arc, time::Instant};
use tauri::{AppHandle, Emitter};
use tokio::{io::AsyncWriteExt, task::JoinSet};
#[derive(Deserialize)]
pub struct Config {
    profiles: Vec<Profile>,
    session: u64,
    ponder: bool,
    autosave: bool,
    tables: String,
    random: bool,
    initial: Option<Line>,
    mode: String,
    rounds: usize,
    concurrency: usize,
    repeat: bool,
    suite: String,
    book: String,
    book_depth: usize,
    controls: [crate::clock::Control; 2],
    resign: i64,
    streak: usize,
    draw_after: usize,
    draw: i64,
    draw_n: usize,
    test: sprt::Test,
}
use tokio::sync::watch::Receiver;
type Inbox = Arc<tokio::sync::Mutex<tokio::sync::mpsc::Receiver<String>>>;
struct Session {
    c: Config,
    app: AppHandle,
    paused: Receiver<bool>,
    force: Receiver<u64>,
    inbox: Inbox,
    tb: Option<shakmaty_syzygy::Tablebase<shakmaty::Chess>>,
}
fn tc(t: crate::clock::Control) -> String {
    match t.kind {
        0 => format!("{}+{}", t.base as f64 / 1000., t.inc as f64 / 1000.),
        1 => format!(
            "{}/{}+{}{}",
            t.moves,
            t.base as f64 / 1000.,
            t.inc as f64 / 1000.,
            if t.repeat {
                "".into()
            } else {
                format!(":{}", t.second as f64 / 1000.)
            }
        ),
        2 => format!("1/{}", t.limit as f64 / 1000.),
        3 => format!("Depth {}", t.limit),
        4 => format!("Nodes {}", t.limit),
        _ => "-".into(),
    }
}
async fn launch(p: &Profile, frc: bool, ponder: bool) -> Result<Option<Engine>, String> {
    if p.path.is_empty() {
        return Ok(None);
    }
    let mut profile = p.clone();
    for (key, val) in [
        ("UCI_Chess960", frc),
        ("Ponder", ponder),
        ("UCI_ShowWDL", true),
    ] {
        profile.values.insert(key.into(), val.to_string());
    }
    profile.values.insert("MultiPV".into(), "1".into());
    let e = Engine::open(&profile, None).await?;
    Ok(Some(e))
}
async fn game(
    session: Arc<Session>,
    id: usize,
    pair: [usize; 2],
    mut l: Line,
) -> Result<(usize, [usize; 2], usize, String), String> {
    let Session { c, app, .. } = session.as_ref();
    let (mut paused, mut force) = (session.paused.clone(), session.force.clone());
    let [w, b] = pair;
    let frc = crate::rules::frc(&l);
    let mut r = crate::rules::Rules::replay(&l)?;
    let (a, z) = tokio::try_join!(
        launch(&c.profiles[w], frc, c.ponder),
        launch(&c.profiles[b], frc, c.ponder)
    )?;
    let mut engines = [a, z];
    let mut prediction = [None, None];
    let mut left = c.controls.map(|t| t.base);
    let mut played = [0; 2];
    let mut bad = [0; 2];
    let mut equal = 0;
    let (mut result, reason) = r.outcome();
    let mut reason = reason.to_string();
    l.samples = vec![serde_json::Value::Null; l.moves.len()];
    l.result = "*".into();
    for (k, v) in [
        ("White", c.profiles[w].name.clone()),
        ("Black", c.profiles[b].name.clone()),
        ("Event", c.mode.clone()),
        ("Round", (id + 1).to_string()),
        ("TimeControl", tc(c.controls[0])),
    ] {
        l.headers.insert(k.into(), v);
    }
    if tc(c.controls[1]) != tc(c.controls[0]) {
        l.headers
            .insert("BlackTimeControl".into(), tc(c.controls[1]));
        l.headers
            .insert("WhiteTimeControl".into(), tc(c.controls[0]));
    }
    let publish = |l: &Line, left: [u64; 2], side: usize, done: bool, waiting: bool| {
        let _=app.emit("game",json!({"session":c.session,"id":id,"pair":pair,"line":l,"left":[c.controls[0].timed().then_some(left[0]),c.controls[1].timed().then_some(left[1])],"side":side,"human":engines_human(c,pair[side]),"waiting":waiting,"done":done}));
    };
    while result == "*" {
        let side = r.side();
        let loss = ["0-1", "1-0"][side];
        if *paused.borrow() {
            publish(&l, left, side, false, true)
        }
        paused.wait_for(|x| !*x).await.map_err(|e| e.to_string())?;
        if let Some(v) = session.tb.as_ref().and_then(|tb| r.probe(tb)) {
            result = v;
            reason = "Syzygy adjudication".into();
            break;
        }
        let budget = crate::clock::budget(c.controls, left, played[side], side)?;
        let ply = l.moves.len();
        let book = if !frc && !c.book.is_empty() && ply < c.book_depth {
            book_eco::probe(
                &c.book,
                &l.replay()?.0,
                (id / if c.repeat { 2 } else { 1 }) as u64,
            )?
        } else {
            None
        };
        publish(&l, left, side, false, false);
        let now = Instant::now();
        let mut sample = json!({"side":side});
        let mut next = None;
        let u = if let Some(m) = book {
            sample["book"] = json!(true);
            m
        } else if let Some(engine) = engines[side].as_mut() {
            force.borrow_and_update();
            match engine
                .think(
                    &l,
                    &budget.go,
                    budget.timeout,
                    Some(force.clone()),
                    prediction[side].take(),
                )
                .await
            {
                Ok((m, i, _)) => {
                    sample = i;
                    sample["side"] = json!(side);
                    next = engine.predicted.take();
                    m
                }
                Err(e) => {
                    result = loss;
                    reason = format!("{}: {e}", c.profiles[pair[side]].name);
                    break;
                }
            }
        } else {
            let receive = async {
                let mut input = session.inbox.lock().await;
                while let Some(msg) = input.recv().await {
                    if let Some(s) = msg.strip_prefix(&format!("{ply}:")) {
                        return Some(s.to_owned());
                    }
                }
                None
            };
            match tokio::time::timeout(std::time::Duration::from_millis(budget.timeout), receive)
                .await
            {
                Ok(Some(m)) => m,
                _ => {
                    result = loss;
                    reason = "Time forfeit".into();
                    break;
                }
            }
        };
        let spent = now.elapsed().as_millis() as u64;
        sample["time"] = json!(spent);
        if budget.timed && spent >= left[side] {
            left[side] = 0;
            result = loss;
            reason = "Time forfeit".into();
            break;
        }
        if r.play(&u).is_err() {
            result = loss;
            reason = format!("Illegal move: {}", u.chars().take(32).collect::<String>());
            break;
        }
        if budget.timed {
            left[side] = left[side] - spent + budget.bonus
        }
        played[side] += 1;
        l.moves.push(u);
        let (out, why) = r.outcome();
        result = out;
        reason = why.into();
        if result == "*" && (sample["cp"].is_number() || sample["mate"].is_number()) {
            let v = cp(&sample);
            bad[side] = if c.resign > 0 && v <= -c.resign {
                bad[side] + 1
            } else {
                0
            };
            equal = if ply >= 2 * c.draw_after && v.unsigned_abs() <= c.draw.max(0) as u64 {
                equal + 1
            } else {
                0
            };
            if c.streak > 0 && bad[side] >= c.streak {
                result = loss;
                reason = "Resignation adjudication".into()
            } else if c.draw_n > 0 && equal >= 2 * c.draw_n {
                result = "1/2-1/2";
                reason = "Draw adjudication".into()
            }
        }
        l.samples.push(sample);
        if result == "*" && l.moves.len() >= 1000 {
            result = "1/2-1/2";
            reason = "Ply limit".into()
        }
        if result == "*"
            && c.ponder
            && c.controls[side].timed()
            && l.moves.len()
                >= c.book_depth
                    .min(if c.book.is_empty() { 0 } else { usize::MAX })
        {
            if let (Some(engine), Some(pred)) = (engines[side].as_mut(), next) {
                if engine.has("Ponder") {
                    let mut predicted = l.clone();
                    predicted.moves.push(pred.clone());
                    if crate::rules::Rules::replay(&predicted).is_ok() {
                        let t = crate::clock::budget(c.controls, left, played[side], side)?;
                        engine.send(&predicted.position()).await?;
                        engine.send(&t.go.replacen("go ", "go ponder ", 1)).await?;
                        prediction[side] = Some(pred)
                    }
                }
            }
        }
    }
    l.result = result.into();
    l.headers.insert("Termination".into(), reason);
    l.headers
        .insert("PlyCount".into(), l.moves.len().to_string());
    if !frc && (l.fen.is_empty() || l.fen == STARTPOS_FEN) {
        let eco = book_eco::eco(&r.san);
        if let Some((code, name)) = eco.split_once("  ") {
            l.headers.insert("ECO".into(), code.into());
            l.headers.insert("Opening".into(), name.into());
        }
    }
    let pgn = l.snapshot()?["pgn"].as_str().unwrap().to_string();
    publish(&l, left, r.side(), true, false);
    Ok((
        id,
        pair,
        match result {
            "1-0" => 2,
            "0-1" => 0,
            _ => 1,
        },
        pgn,
    ))
}
fn engines_human(c: &Config, idx: usize) -> bool {
    c.profiles[idx].path.is_empty()
}
pub async fn run(
    rx: tokio::sync::mpsc::Receiver<String>,
    paused: Receiver<bool>,
    force: Receiver<u64>,
    app: AppHandle,
    c: Config,
    path: PathBuf,
) -> Result<(), String> {
    let len = c.profiles.len();
    let t = &c.test;
    if len < 2
        || !c.controls.iter().all(|c| c.valid())
        || c.rounds == 0
        || !(1..=64).contains(&c.concurrency)
        || t.elo0 >= t.elo1
        || t.elo0 < -2000.
        || t.elo1 > 2000.
        || ![t.alpha, t.beta].iter().all(|x| *x > 0. && *x < 0.5)
        || t.enabled && (len != 2 || t.paired && !c.repeat)
    {
        return Err("Check engines, clocks and SPRT settings. SPRT needs two engines and paired tests need repeat.".into());
    }
    let mut suite = if let Some(initial) = c.initial.clone() {
        vec![initial]
    } else {
        suite(&c.suite)?
    };
    if c.random && suite.len() > 1 {
        let mut seed = chrono::Utc::now().timestamp_micros() as u64;
        for n in (1..suite.len()).rev() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            suite.swap(n, seed as usize % (n + 1));
        }
    }
    let tb = if c.tables.is_empty() {
        None
    } else {
        let mut tb = shakmaty_syzygy::Tablebase::new();
        if tb
            .add_directory(&c.tables)
            .map_err(|e| format!("Syzygy: {e}"))?
            == 0
        {
            return Err("No Syzygy files found".into());
        }
        Some(tb)
    };
    if suite.is_empty() {
        return Err("Empty suite".into());
    }
    let mut pairs = vec![];
    for a in 0..len {
        for b in a + 1..len {
            if c.mode == "Round-Robin" || a == 0 && (c.mode == "Gauntlet" || b == 1) {
                pairs.push([a, b]);
            }
        }
    }
    let mut file = if c.autosave {
        Some(
            tokio::fs::File::create(&path)
                .await
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let mut points = vec![0usize; len];
    let mut played = vec![0usize; len];
    let paired = t.paired && c.repeat;
    let mut bins = vec![0u32; if paired { 5 } else { 3 }];
    let mut pending = HashMap::new();
    let times = if c.repeat { 2 } else { 1 };
    let total = c
        .rounds
        .checked_mul(pairs.len() * times)
        .ok_or("Too many games")?;
    if c.profiles.iter().any(|p| p.path.is_empty()) && total != 1 {
        return Err("Human players are available in single games".into());
    }
    let session = Arc::new(Session {
        app: app.clone(),
        c,
        paused,
        force,
        inbox: Arc::new(tokio::sync::Mutex::new(rx)),
        tb,
    });
    let c = &session.c;
    let mut id = 0;
    let mut jobs = JoinSet::new();
    let mut completed = 0;
    loop {
        while jobs.len() < c.concurrency && id < total {
            let round = id / times / pairs.len();
            let mut pair = pairs[id / times % pairs.len()];
            if (if c.repeat { id } else { round }) % 2 == 1 {
                pair.reverse()
            }
            let l = suite[round % suite.len()].clone();
            jobs.spawn(game(session.clone(), id, pair, l));
            id += 1;
        }
        let Some(done) = jobs.join_next().await else {
            break;
        };
        let (g, [w, b], score, pgn) = done.map_err(|e| e.to_string())??;
        if let Some(file) = file.as_mut() {
            file.write_all(format!("{pgn}\n\n").as_bytes())
                .await
                .map_err(|e| e.to_string())?;
            file.flush().await.map_err(|e| e.to_string())?;
        }
        points[w] += score;
        points[b] += 2 - score;
        played[w] += 1;
        played[b] += 1;
        completed += 1;
        let v = if w < b { score } else { 2 - score };
        if paired {
            if let Some(prev) = pending.remove(&(g / 2)) {
                bins[prev + v] += 1
            } else {
                pending.insert(g / 2, v);
            }
        } else {
            bins[v] += 1;
        }
        let stats = sprt::stats(&bins, &c.test);
        app.emit("standing",json!({"session":c.session,"points":points,"played":played,"stats":stats,"file":if c.autosave{Some(&path)}else{None},"games":completed,"total":total})).ok();
        if stats["decision"] != "" {
            break;
        }
    }
    Ok(())
}
