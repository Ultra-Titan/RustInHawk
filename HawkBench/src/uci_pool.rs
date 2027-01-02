use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashMap, process::Stdio, time::Duration};
use tauri::{AppHandle, Emitter};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines},
    process::*,
    sync::mpsc,
    time::timeout,
};

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Profile {
    pub path: String,
    pub cwd: String,
    pub args: Vec<String>,
    pub name: String,
    pub values: HashMap<String, String>,
}
pub fn option(s: &str) -> Option<Value> {
    let (name, rest) = s.strip_prefix("option name ")?.split_once(" type ")?;
    let mut w = rest.split_whitespace();
    let kind = w.next()?;
    let mut o = json!({"name":name,"kind":kind,"var":[]});
    let mut key = "";
    let mut value = Vec::new();
    for word in w.chain(["end"]) {
        if matches!(word, "default" | "min" | "max" | "var" | "end") {
            let v = value.join(" ");
            if key == "var" {
                o["var"].as_array_mut()?.push(json!(v))
            } else if !key.is_empty() {
                o[key] = json!(v);
            }
            key = word;
            value.clear();
        } else {
            value.push(word);
        }
    }
    Some(o)
}
pub fn info(s: &str) -> Value {
    if let Some(t) = s.strip_prefix("info string ") {
        return json!({"string":t});
    }
    let mut o = json!({});
    let mut w = s.split_whitespace();
    while let Some(k) = w.next() {
        match k {
            "depth" | "seldepth" | "nps" | "nodes" | "time" | "hashfull" | "tbhits" | "multipv"
            | "mate" | "cp" => o[k] = json!(w.next().and_then(|v| v.parse::<i64>().ok())),
            "wdl" => {
                o[k] = json!(w
                    .by_ref()
                    .take(3)
                    .filter_map(|v| v.parse::<u32>().ok())
                    .collect::<Vec<_>>())
            }
            "pv" => {
                o[k] = json!(w.collect::<Vec<_>>());
                break;
            }
            _ => {}
        }
    }
    o
}
pub fn cp(i: &Value) -> i64 {
    i["cp"].as_i64().unwrap_or_else(|| {
        i["mate"]
            .as_i64()
            .map_or(0, |x| if x > 0 { 30000 - x } else { -30000 - x })
    })
}
pub struct Engine {
    pub author: String,
    _child: Child,
    #[cfg(windows)]
    _job: crate::job::ProcessGroup,
    pub predicted: Option<String>,
    stdin: ChildStdin,
    out: Lines<BufReader<ChildStdout>>,
    pub options: Vec<Value>,
    pub name: String,
    events: Option<(AppHandle, u64)>,
}
impl Engine {
    pub fn has(&self, name: &str) -> bool {
        self.options.iter().any(|o| o["name"] == name)
    }
    pub fn event(&self, v: Value) {
        if let Some((app, id)) = &self.events {
            let _ = app.emit("uci", json!({"id":id,"data":v}));
        }
    }
    pub async fn send(&mut self, s: &str) -> Result<(), String> {
        if s.contains(['\n', '\r']) {
            return Err("One UCI command per line".into());
        }
        self.event(json!({"sent":s}));
        self.stdin
            .write_all(format!("{s}\n").as_bytes())
            .await
            .map_err(|e| e.to_string())
    }
    pub async fn read(&mut self) -> Result<String, String> {
        let s = self
            .out
            .next_line()
            .await
            .map_err(|e| e.to_string())?
            .ok_or("Engine exited")?;
        if self.events.is_some() {
            self.event(json!({"received":s,"info":info(&s)}));
        }
        Ok(s)
    }
    pub async fn open(p: &Profile, events: Option<(AppHandle, u64)>) -> Result<Self, String> {
        timeout(Duration::from_secs(30), async {
            let mut cmd = Command::new(&p.path);
            #[cfg(windows)]
            cmd.creation_flags(0x08000000);
            if std::path::Path::new(&p.path)
                .file_stem()
                .is_some_and(|s| s == "rustinhawk")
            {
                cmd.arg("--uci");
            }
            cmd.args(&p.args);
            if !p.cwd.is_empty() {
                cmd.current_dir(&p.cwd);
            } else if let Some(dir) = std::path::Path::new(&p.path).parent() {
                cmd.current_dir(dir);
            }
            let mut child = cmd
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .spawn()
                .map_err(|e| e.to_string())?;
            let mut e = Self {
                stdin: child.stdin.take().unwrap(),
                out: BufReader::new(child.stdout.take().unwrap()).lines(),
                #[cfg(windows)]
                _job: crate::job::ProcessGroup::attach(&child)?,
                _child: child,
                predicted: None,
                options: vec![],
                name: p.name.clone(),
                author: String::new(),
                events,
            };
            e.send("uci").await?;
            loop {
                let l = e.read().await?;
                if l == "uciok" {
                    break;
                }
                if let Some(o) = option(&l) {
                    e.options.push(o);
                }
                if let Some(v) = l.strip_prefix("id author ") {
                    e.author = v.to_owned();
                }
                if let Some(n) = l.strip_prefix("id name ") {
                    e.name = n.into();
                }
            }
            if p.values.get("UCI_Chess960").is_some_and(|x| x == "true") && !e.has("UCI_Chess960") {
                return Err(format!("{} does not support UCI_Chess960", e.name));
            }
            for (k, v) in &p.values {
                if e.has(k) && k != "OwnBook" {
                    e.send(&format!("setoption name {k} value {v}")).await?;
                }
            }
            if e.has("OwnBook") {
                e.send("setoption name OwnBook value false").await?;
            }
            e.send("ucinewgame").await?;
            e.send("isready").await?;
            while e.read().await? != "readyok" {}
            e.event(json!({"ready":true,"name":e.name,"author":e.author,"options":e.options}));
            Ok(e)
        })
        .await
        .map_err(|_| "UCI handshake timed out")?
    }
    pub async fn search(
        &mut self,
        line: &crate::chess_core::Line,
        go: &str,
        ms: u64,
    ) -> Result<(String, Value, Value), String> {
        self.controlled(line, go, ms, None).await
    }
    pub async fn controlled(
        &mut self,
        line: &crate::chess_core::Line,
        go: &str,
        ms: u64,
        mut force: Option<tokio::sync::watch::Receiver<u64>>,
    ) -> Result<(String, Value, Value), String> {
        self.think(line, go, ms, force.take(), None).await
    }
    pub async fn think(
        &mut self,
        line: &crate::chess_core::Line,
        go: &str,
        ms: u64,
        mut force: Option<tokio::sync::watch::Receiver<u64>>,
        prediction: Option<String>,
    ) -> Result<(String, Value, Value), String> {
        timeout(Duration::from_millis(ms), async {
            let hit=prediction.is_some() && line.moves.last()==prediction.as_ref();
            if hit {self.send("ponderhit").await?}else{
            if prediction.is_some(){self.send("stop").await?;while !self.read().await?.starts_with("bestmove "){}}
            self.send(&line.position()).await?;
            self.send(go).await?;
            }
            let mut a = json!({});
            let mut b = json!({});
            loop {
                let s=if let Some(rx)=force.as_mut(){tokio::select!{s=self.read()=>s?,_=rx.changed()=>{self.send("stop").await?;force=None;continue}}}else{self.read().await?};
                if let Some(v) = s.strip_prefix("bestmove ") {
                    self.predicted=v.split_whitespace().nth(2).map(str::to_owned);
                    return Ok((v.split_whitespace().next().unwrap_or("").to_string(), a, b));
                }
                if s.contains(" score ") {
                    let i = info(&s);
                    match i["multipv"].as_u64().unwrap_or(1) {
                        1 => a = i,
                        2 => b = i,
                        _ => {}
                    }
                }
            }
        })
        .await
        .map_err(|_| "Engine timeout")?
    }
}
pub async fn run(
    app: AppHandle,
    id: u64,
    p: Profile,
    mut rx: mpsc::Receiver<String>,
) -> Result<(), String> {
    let mut engine = Engine::open(&p, Some((app, id))).await?;
    loop {
        tokio::select! {v=rx.recv()=>match v{Some(s)=>engine.send(&s).await?,None=>return Ok(())},s=engine.read()=>{s?;}}
    }
}
#[test]
fn parse_uci() {
    let o = option("option name Style X type combo default Quick play var Quick play var Slow")
        .unwrap();
    assert_eq!(o["var"][0], "Quick play");
    assert_eq!(o["default"], "Quick play");
    let i = info("info depth 8 multipv 2 score cp -47 wdl 10 890 100 hashfull 44 tbhits 5 pv a2a3");
    assert_eq!(
        i,
        json!({"depth":8,"multipv":2,"cp":-47,"wdl":[10,890,100],"hashfull":44,"tbhits":5,"pv":["a2a3"]})
    );
    assert_eq!(info("info string net flags=3")["string"], "net flags=3");
}
