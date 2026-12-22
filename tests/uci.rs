use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

const EXE: &str = env!("CARGO_BIN_EXE_rustinhawk");
const TIMEOUT: Duration = Duration::from_secs(15);

struct Client {
    child: Child,
    output: Receiver<String>,
}

impl Client {
    fn launch() -> Self {
        let mut cmd = Command::new(EXE);
        if cfg!(feature = "gui") {
            cmd.arg("--uci");
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, output) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                if tx.send(line.unwrap()).is_err() {
                    break;
                }
            }
        });
        let mut c = Self { child, output };
        let hello = c.until("uci", "uciok");
        assert!(hello[0].starts_with("id name "), "{hello:?}");
        c
    }

    fn send(&mut self, command: &str) {
        writeln!(self.child.stdin.as_mut().unwrap(), "{command}").unwrap();
    }

    fn until(&mut self, command: &str, prefix: &str) -> Vec<String> {
        self.send(command);
        let deadline = Instant::now() + TIMEOUT;
        let mut lines = Vec::new();
        loop {
            let line = self
                .output
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .unwrap_or_else(|e| panic!("{command}: {e:?} after {lines:?}"));
            let done = line.starts_with(prefix);
            lines.push(line);
            if done {
                return lines;
            }
        }
    }

    fn best(&mut self, command: &str) -> Vec<String> {
        let lines = self.until(command, "bestmove ");
        let best = lines.last().unwrap().split_whitespace().nth(1).unwrap();
        if best != "0000" {
            let pv = lines
                .iter()
                .rev()
                .find_map(|line| line.split_once(" pv "))
                .unwrap()
                .1;
            assert_eq!(pv.split_whitespace().next(), Some(best), "{lines:?}");
        }
        lines
    }

    fn held(&mut self, go: &str, release: &str) {
        let lines = self.until(&format!("{go}\nisready"), "readyok");
        assert!(!lines.iter().any(|s| s.starts_with("bestmove")));
        let deadline = Instant::now() + Duration::from_millis(180);
        loop {
            match self
                .output
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            {
                Ok(s) => assert!(!s.starts_with("bestmove"), "premature {s} for {go}"),
                Err(RecvTimeoutError::Timeout) => break,
                Err(e) => panic!("{e:?}"),
            }
        }
        self.until(release, "bestmove ");
        assert_eq!(self.until("isready", "readyok"), ["readyok"]);
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn publication_and_immediate_cancellation() {
    let mut c = Client::launch();
    c.send("setoption name Strength value 0");
    c.held("go infinite", "stop");
    c.held("go infinite depth 1", "stop");
    c.held("go ponder depth 1", "ponderhit");
    c.held("go ponder", "ponderhit");
    c.send("setoption name Strength value 100\nsetoption name Threads value 4");
    c.held("go infinite depth 3", "stop");
    c.held("go ponder wtime 400 btime 400", "ponderhit");
    c.best("go infinite\nstop");
    c.best("go ponder depth 1\nponderhit");
    for fen in ["7k/5K2/6Q1/8/8/8/8/8", "7k/6Q1/5K2/8/8/8/8/8"] {
        c.send(&format!("position fen {fen} b - - 0 1"));
        c.held("go ponder depth 1", "ponderhit");
        c.held("go infinite", "stop");
    }
}

#[test]
fn restricted_roots_limits_and_final_info() {
    let mut c = Client::launch();
    c.send("setoption\tname   Threads\tvalue 4\nsetoption name OwnBook value true");
    for cmd in [
        "go depth 4 searchmoves a2a3 a2a3",
        "go searchmoves a2a3 movetime 100",
        "go searchmoves a2a3 nodes 1",
    ] {
        let lines = c.best(cmd);
        assert!(lines.last().unwrap().starts_with("bestmove a2a3"));
    }
    for cmd in ["go depth 2 searchmoves", "go searchmoves e2e5 depth 3"] {
        assert_eq!(c.best(cmd).last().unwrap(), "bestmove 0000");
    }
    for n in [1, 100] {
        let lines = c.best(&format!("go nodes {n}"));
        let info = &lines[lines.len() - 2];
        assert!(info.contains(&format!(" nodes {n} ")), "{lines:?}");
        if n == 1 {
            assert!(!info.contains("score") && !info.contains("depth"));
        }
    }
    c.send("setoption name Strength value 20");
    let lines = c.best("go searchmoves a2a3 h2h3 depth 4");
    assert!(matches!(
        lines.last().unwrap().split_whitespace().nth(1),
        Some("a2a3" | "h2h3")
    ));
}

#[test]
fn mate_and_invalid_commands() {
    let mut c = Client::launch();
    for bad in ["e2e4q", "e2e4z"] {
        let out = c.until(
            &format!("position startpos moves {bad}\nisready"),
            "readyok",
        );
        assert!(out[0].contains("Illegal"));
    }
    for n in ["0", "99999999999999999999999999"] {
        let out = c.best(&format!("go mate {n}"));
        assert!(out[0].contains("mate requires"));
    }
    let out = c.best("go mate 2");
    assert!(!out.iter().any(|s| s.contains("score mate")));
    for (fen, n) in [
        ("7k/6pp/5Q2/8/8/8/6R1/6K1", 1),
        ("2r3k1/5ppp/8/8/8/8/3Q1PPP/3R2K1", 2),
    ] {
        let lines = c.best(&format!("position fen {fen} w - - 0 1\ngo mate {n}"));
        let info = &lines[lines.len() - 2];
        assert!(info.contains(&format!("score mate {n} ")), "{lines:?}");
        assert!(
            info.split_once(" pv ")
                .unwrap()
                .1
                .split_whitespace()
                .count()
                <= 2 * n - 1
        );
    }
}
