#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
#[path = "../../src/book.rs"]
pub mod book;
mod book_eco;
#[path = "../../src/chess/mod.rs"]
pub mod chess;
mod chess_core;
mod clock;
#[cfg(windows)]
mod job;
#[path = "../../src/pgn.rs"]
pub mod pgn;
mod review_coach;
mod rules;
mod sprt;
mod syzygy_dl;
mod tournament;
mod uci_pool;
use chess_core::Line;
use serde_json::{json, Value};
use std::{collections::HashMap, path::PathBuf, sync::Mutex};
use tauri::{AppHandle, Emitter, Manager, State};
use tokio::sync::mpsc;
use uci_pool::Profile;
#[derive(Default)]
struct Pool {
    paused: tokio::sync::watch::Sender<bool>,
    force: tokio::sync::watch::Sender<u64>,
    jobs: Mutex<HashMap<String, tauri::async_runtime::JoinHandle<()>>>,
    input: Mutex<HashMap<String, mpsc::Sender<String>>>,
    human: Mutex<Option<mpsc::Sender<String>>>,
}
fn dir(a: &AppHandle) -> PathBuf {
    if let Some(path) = std::env::var_os("HAWKBENCH_TEST_DATA") {
        return PathBuf::from(path);
    }
    a.path().app_data_dir().expect("app data unavailable")
}
fn bundled() -> Option<PathBuf> {
    let name = format!("rustinhawk{}", std::env::consts::EXE_SUFFIX);
    let paths = vec![std::env::current_exe().ok()?.with_file_name(&name)];
    #[cfg(debug_assertions)]
    let paths = {
        let mut paths = paths;
        paths.push(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../target/release")
                .join(name),
        );
        paths
    };
    paths.into_iter().find(|p| p.is_file())
}
#[tauri::command]
fn net_info(path: String) -> Option<Value> {
    use std::io::Read;
    let mut f = std::fs::File::open(&path).ok()?;
    let size = f.metadata().ok()?.len();
    let mut buf = [0; 20];
    f.read_exact(&mut buf).ok()?;
    let flags = if &buf[..4] == b"TTNN" && buf[4..8] == 3u32.to_le_bytes() {
        Some(u32::from_le_bytes(buf[12..16].try_into().unwrap()))
    } else {
        None
    };
    Some(
        json!({"name":std::path::Path::new(&path).file_name()?.to_string_lossy(),"size":size,"flags":flags}),
    )
}
#[tauri::command]
fn init(app: AppHandle) -> Value {
    let d = dir(&app);
    let saved: Value = std::fs::read(d.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_slice(&s).ok())
        .unwrap_or(json!({}));
    json!({"engine":bundled(),"saved":saved,"tables":d.join("Syzygy"),"start":chess::STARTPOS_FEN})
}
#[tauri::command]
fn save(app: AppHandle, data: Value) -> Result<(), String> {
    let d = dir(&app);
    let tmp = d.join("config.tmp");
    std::fs::create_dir_all(&d)
        .and_then(|_| std::fs::write(&tmp, data.to_string()))
        .and_then(|_| std::fs::rename(tmp, d.join("config.json")))
        .map_err(|e| e.to_string())
}
#[tauri::command]
async fn parse(text: String) -> Result<Line, String> {
    Line::parse(&text)
}
#[tauri::command]
async fn snapshot(line: Line) -> Result<Value, String> {
    line.snapshot()
}
#[tauri::command]
async fn book_move(path: String, line: Line) -> Result<Option<String>, String> {
    book_eco::probe(
        &path,
        &line.replay()?.0,
        chrono::Utc::now().timestamp_millis() as u64,
    )
}
#[tauri::command]
fn cancel(pool: State<Pool>, key: String) {
    pool.input.lock().unwrap().remove(&key);
    if let Some(j) = pool.jobs.lock().unwrap().remove(&key) {
        j.abort()
    }
}
#[tauri::command]
fn start_engine(
    app: AppHandle,
    pool: State<Pool>,
    profile: Profile,
    id: u64,
    slot: Option<String>,
) {
    let slot = slot.unwrap_or_else(|| "engine".into());
    let (tx, rx) = mpsc::channel(128);
    pool.input.lock().unwrap().insert(slot.clone(), tx);
    let mut jobs = pool.jobs.lock().unwrap();
    if let Some(j) = jobs.remove(&slot) {
        j.abort()
    }
    jobs.insert(
        slot,
        tauri::async_runtime::spawn(async move {
            if let Err(e) = uci_pool::run(app.clone(), id, profile, rx).await {
                app.emit("uci", json!({"id":id,"data":{"error":e}})).ok();
            }
        }),
    );
}
#[tauri::command]
fn send(pool: State<Pool>, text: String, slot: Option<String>) -> Result<(), String> {
    pool.input
        .lock()
        .unwrap()
        .get(slot.as_deref().unwrap_or("engine"))
        .ok_or("Start an engine first")?
        .try_send(text)
        .map_err(|e| e.to_string())
}
#[tauri::command]
async fn review(
    app: AppHandle,
    pool: State<'_, Pool>,
    profile: Profile,
    line: Line,
    book: String,
) -> Result<Vec<Value>, String> {
    // User Mode can leave Review while its dedicated engine is still searching.
    // Use the existing cancellation slot so abort drops the kill-on-drop child.
    let (tx, rx) = tokio::sync::oneshot::channel();
    {
        let mut jobs = pool.jobs.lock().unwrap();
        if let Some(previous) = jobs.remove("review") {
            previous.abort();
        }
        jobs.insert(
            "review".into(),
            tauri::async_runtime::spawn(async move {
                let _ = tx.send(review_coach::review(app, profile, line, book).await);
            }),
        );
    }
    rx.await.map_err(|_| "Review cancelled".to_owned())?
}
#[tauri::command]
fn background(app: AppHandle, pool: State<Pool>, key: String, config: Value) -> Result<(), String> {
    let mut jobs = pool.jobs.lock().unwrap();
    if let Some(old) = jobs.remove(&key) {
        old.abort()
    }
    let d = dir(&app);
    std::fs::create_dir_all(&d).map_err(|e| e.to_string())?;
    if key == "match" {
        pool.paused.send_replace(false);
    }
    let (tx, rx) = mpsc::channel(2);
    let session = config["session"].clone();
    if key == "match" {
        *pool.human.lock().unwrap() = Some(tx)
    }
    let paused = pool.paused.subscribe();
    let force = pool.force.subscribe();
    jobs.insert(
        key.clone(),
        tauri::async_runtime::spawn(async move {
            let r = if key == "tables" {
                syzygy_dl::download(app.clone(), PathBuf::from(config.as_str().unwrap_or("")))
                    .await
                    .map_err(|e| e.to_string())
            } else {
                match serde_json::from_value(config) {
                    Ok(c) => {
                        tournament::run(
                            rx,
                            paused,
                            force,
                            app.clone(),
                            c,
                            d.join(format!(
                                "matches-{}.pgn",
                                chrono::Utc::now().timestamp_millis()
                            )),
                        )
                        .await
                    }
                    Err(e) => Err(e.to_string()),
                }
            };
            app.emit(
                "finished",
                json!({"key":key,"session":session,"error":r.err()}),
            )
            .ok();
        }),
    );
    Ok(())
}
#[tauri::command]
fn budget(
    controls: [clock::Control; 2],
    left: [u64; 2],
    played: u64,
    side: usize,
) -> Result<clock::Budget, String> {
    clock::budget(controls, left, played, side)
}
#[tauri::command]
fn match_control(pool: State<Pool>, action: String) {
    if let Some(m) = action.strip_prefix("play:") {
        if let Some(tx) = pool.human.lock().unwrap().as_ref() {
            let _ = tx.try_send(m.to_string());
        }
        return;
    }
    if action == "force" {
        pool.force.send_modify(|n| *n += 1)
    } else {
        pool.paused.send_replace(action == "pause");
    }
}
#[tauri::command]
async fn probe(profile: Profile) -> Result<Value, String> {
    let e = uci_pool::Engine::open(&profile, None).await?;
    Ok(json!({"name":e.name,"author":e.author,"options":e.options}))
}
#[tauri::command]
async fn benchmark(profile: Profile) -> Result<Value, String> {
    let mut e = uci_pool::Engine::open(&profile, None).await?;
    let (_, info, _) = e.search(&Line::default(), "go depth 12", 90000).await?;
    Ok(info)
}
#[tauri::command]
async fn book_candidates(path: String, line: Line) -> Result<Value, String> {
    let mut b = line.replay()?.0;
    let book = book::PolyglotBook::open(std::path::Path::new(&path))?;
    let rows = book
        .candidates(&b)
        .iter()
        .map(|m| json!({"san":pgn::move_to_san(&mut b,m.mv),"uci":m.mv.to_uci(),"weight":m.weight}))
        .collect::<Vec<_>>();
    Ok(json!({"count":book.entry_count(),"rows":rows}))
}
#[tauri::command]
async fn epd_test(profile: Profile, text: String, limit: u64) -> Result<Vec<Value>, String> {
    let mut engine = uci_pool::Engine::open(&profile, None).await?;
    let mut out = vec![];
    for row in text
        .lines()
        .filter(|s| !s.trim().is_empty() && !s.starts_with('#'))
    {
        let l = chess_core::suite(row)?.pop().ok_or("Empty EPD")?;
        let mut b = l.start()?;
        let (u, info, _) = engine
            .search(
                &l,
                &format!("go movetime {}", limit.clamp(10, 60000)),
                limit.clamp(10, 60000) + 5000,
            )
            .await?;
        let m = chess::find_legal_move_uci(&mut b, &u).ok_or("Engine returned illegal move")?;
        let san = pgn::move_to_san(&mut b, m);
        let expected = row
            .split_once(" bm ")
            .map(|(_, m)| m.split(';').next().unwrap_or(""));
        let pass = expected.map(|exp| {
            exp.split_whitespace()
                .any(|x| x == u || pgn::san_to_move(&mut b, x) == Some(m))
        });
        out.push(json!({"move":san,"pass":pass,"expected":expected,"info":info}))
    }
    Ok(out)
}
#[tauri::command]
fn quit(app: AppHandle) {
    app.exit(0)
}
#[tauri::command]
async fn autosave(app: AppHandle, folder: String, text: String) -> Result<(), String> {
    let path = if folder.is_empty() {
        dir(&app)
    } else {
        PathBuf::from(folder)
    };
    tokio::fs::create_dir_all(&path)
        .await
        .map_err(|e| e.to_string())?;
    use tokio::io::AsyncWriteExt;
    let mut file = tokio::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path.join(format!(
            "game-{}.pgn",
            chrono::Utc::now().timestamp_millis()
        )))
        .await
        .map_err(|e| e.to_string())?;
    file.write_all(text.as_bytes())
        .await
        .map_err(|e| e.to_string())
}
#[tauri::command]
async fn match_pgn(app: AppHandle, file: String) -> Result<String, String> {
    let p = PathBuf::from(file);
    if p.parent() != Some(dir(&app).as_path())
        || !p
            .file_name()
            .is_some_and(|x| x.to_string_lossy().starts_with("matches-"))
        || p.extension().is_none_or(|x| x != "pgn")
    {
        return Err("Unknown tournament file".into());
    }
    tokio::fs::read_to_string(p)
        .await
        .map_err(|e| e.to_string())
}
fn main() {
    tauri::Builder::default()
        .manage(Pool::default())
        .setup(|app| {
            if let Some(main) = app.get_webview_window("main") {
                if let Some(monitor) = main.current_monitor()? {
                    let frame = main.outer_size()?;
                    let area = monitor.work_area().size;
                    if frame.height > area.height || frame.width > area.width {
                        main.maximize()?;
                    }
                }
            }
            Ok(())
        })
        .on_window_event(|w, event| {
            if w.label() == "main" && matches!(event, tauri::WindowEvent::Destroyed) {
                for (_, task) in w.state::<Pool>().jobs.lock().unwrap().drain() {
                    task.abort()
                }
                w.app_handle().exit(0);
            }
        })
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .invoke_handler(tauri::generate_handler![
            rules::random_start,
            book_candidates,
            epd_test,
            budget,
            match_control,
            probe,
            benchmark,
            quit,
            autosave,
            match_pgn,
            init,
            net_info,
            save,
            parse,
            snapshot,
            book_move,
            cancel,
            start_engine,
            send,
            review,
            background
        ])
        .run(tauri::generate_context!())
        .expect("HawkBench launch failed");
}
#[cfg(test)]
#[tokio::test]
async fn bundled_handshake() {
    if let Some(path) = bundled() {
        let p = Profile {
            path: path.display().to_string(),
            ..Default::default()
        };
        let mut e = uci_pool::Engine::open(&p, None).await.unwrap();
        assert!(e.has("Hash"));
        let (mv, _, _) = e
            .search(&Line::default(), "go depth 1", 10000)
            .await
            .unwrap();
        assert_eq!(mv.len(), 4);
    }
}
