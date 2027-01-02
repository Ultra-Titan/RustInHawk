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
        let mut child = Command::new(EXE)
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
        assert_eq!(hello[0], "id name RustInHawk 2.0");
        for option in [
            "Hash type spin default 64",
            "Threads type spin default 1",
            "Move Overhead type spin default 20",
            "OwnBook type check default false",
            "EvalFile type string default <embedded>",
        ] {
            let prefix = format!("option name {option}");
            assert!(hello.iter().any(|line| line.starts_with(&prefix)), "{hello:?}");
        }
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
fn invalid_utf8_and_surplus_fen_fields_leave_session_intact() {
    let mut c = Client::launch();
    c.send("position startpos moves e2e4");
    c.child.stdin.as_mut().unwrap().write_all(b"position startpos \xff\n").unwrap();
    let lines = c.until("isready", "readyok");
    assert!(lines[0].starts_with("info string") && lines[0].contains("UTF-8"));
    let lines = c.best("position fen 7k/8/8/8/8/8/8/KQ6 w - - 0 1 b1b2\ngo depth 1 searchmoves e7e5");
    assert!(lines[0].contains("FEN fields"));
    assert!(lines.last().unwrap().starts_with("bestmove e7e5"));
}

fn assert_legal_opening(lines: &[String]) {
    let mv = lines.last().unwrap().split_whitespace().nth(1).unwrap();
    let legal = "a2a3 a2a4 b2b3 b2b4 c2c3 c2c4 d2d3 d2d4 e2e3 e2e4 f2f3 f2f4 g2g3 g2g4 h2h3 h2h4 b1a3 b1c3 g1f3 g1h3";
    assert!(legal.split_whitespace().any(|m| m == mv), "{lines:?}");
}

#[test]
fn clock_margins_and_bad_limits_preserve_legal_roots() {
    let mut c = Client::launch();
    for go in [
        "go wtime -5 btime 1000 winc 100 binc 100",
        "go wtime 1000 btime 1000 movestogo 0",
    ] {
        let lines = c.best(go);
        assert!(!lines.iter().any(|l| l.contains("Invalid or missing")));
        assert_legal_opening(&lines);
    }
    let lines = c.best("go depth invalid searchmoves e2e4");
    assert!(lines.last().unwrap().starts_with("bestmove e2e4"));
    for cmd in [
        "go depth invalid searchmoves e2e5",
        "go depth 8 searchmoves e2e5",
        "position fen 7k/6Q1/5K2/8/8/8/8/8 b - - 0 1\ngo nodes invalid",
    ] {
        assert_eq!(c.best(cmd).last().unwrap(), "bestmove 0000");
    }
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
        assert_legal_opening(&out);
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

#[test]
fn external_layout_four_fixture() {
    use std::io::{Seek, SeekFrom};
    struct Fixture(std::path::PathBuf);
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    // Independent exporter. Do not share the engine serializer or constants.
    let path = std::env::temp_dir().join(format!("ttnn4-{}-fixture.nnue", std::process::id()));
    let mut f = std::fs::File::create_new(&path).unwrap();
    let fixture = Fixture(path);
    f.set_len(46_787_776).unwrap();
    f.write_all(b"TTNN").unwrap();
    for field in [
        3u32, 160, 1, 4, 16, 768, 12288, 1488, 63688, 512, 256, 512, 16, 32, 8, 255, 9, 127, 6, 6,
        16256, 400, 25000,
    ] {
        f.write_all(&field.to_le_bytes()).unwrap();
    }
    for [a, b, c, d] in [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9, 10, 11],
        [8, 9, 10, 11],
        [12, 12, 13, 13],
        [12, 12, 13, 13],
        [14, 14, 15, 15],
        [14, 14, 15, 15],
    ] {
        f.write_all(&[a, b, c, d, d, c, b, a]).unwrap();
    }
    // After e2e4 Black sees Kd1, Pg2/Ph2 and Rh1 defending Ph2.
    let mut put = |offset: u64, value: &[u8]| {
        f.seek(SeekFrom::Start(offset)).unwrap();
        f.write_all(value).unwrap();
    };
    put(160 + (3 * 768 + 5 * 64 + 3) * 1024, &[50]);
    put(12_583_072 + 336 * 4 * 1024, &[50]);
    put(14_106_784 + 256 * 2, &[255]);
    put(14_107_808 + 10312 * 512, &[100]);
    let head = 46_716_064 + 7 * 8964;
    put(head, &[64]);
    put(head + 8256, &[64]);
    put(head + 8896, &128i16.to_le_bytes());
    drop(f);
    let mut client = Client::launch();
    let probe = "ucinewgame\nposition startpos\ngo depth 1 searchmoves e2e4";
    let score = |lines: Vec<String>| {
        lines.iter().find_map(|line| line.split_once("score cp "))
            .unwrap().1.split_whitespace().next().unwrap().parse::<i32>().unwrap()
    };
    let embedded = score(client.best(probe));
    let lines = client.until(
        &format!(
            "setoption name EvalFile value {}\nisready",
            fixture.0.display()
        ),
        "readyok",
    );
    assert!(lines.iter().any(|s| s.contains("Loaded NNUE")), "{lines:?}");
    // Black's paired activation is 100. The raw score is 100 * 128 * 400
    // / 16256 = 314 cp, calibrated to 314 * 65 / 100 = 204 cp.
    let lines = client.best("position startpos\ngo depth 1 searchmoves e2e4");
    assert!(
        lines.iter().any(|s| s.contains("score cp -204 ")),
        "{lines:?}"
    );
    assert_ne!(embedded, -204);
    client.send("setoption name EvalFile value <embedded>");
    assert_eq!(score(client.best(probe)), embedded);
}

#[test]
fn syzygy_options_and_empty_path() {
    let mut client = Client::launch();
    let hello = client.until("uci", "uciok");
    for option in [
        "SyzygyPath type string default <empty>",
        "SyzygyProbeDepth type spin default 1 min 1 max 100",
        "SyzygyProbeLimit type spin default 5 min 0 max 7",
        "Syzygy50MoveRule type check default true",
    ] {
        assert!(hello.contains(&format!("option name {option}")));
    }
    assert_eq!(hits(client.best(KQ_SEARCH)), 0);
}

const KQ_SEARCH: &str = "position fen 7k/8/8/8/8/8/8/KQ6 w - - 0 1\ngo depth 1";

fn hits(lines: Vec<String>) -> u64 {
    lines.iter().rev().find_map(|s| s.split_once(" tbhits "))
        .unwrap().1.split_whitespace().next().unwrap().parse().unwrap()
}

#[test]
#[ignore = "requires local tables via SYZYGY_DTZ_PATH"]
fn local_syzygy_dtz_hits() {
    let path = std::env::var("SYZYGY_DTZ_PATH").expect("set SYZYGY_DTZ_PATH");
    let mut client = Client::launch();
    client.send(&format!("setoption name SyzygyPath value {path}"));
    assert!(hits(client.best(KQ_SEARCH)) > 0);
    let restricted = client.best(&format!("{KQ_SEARCH} searchmoves b1b2"));
    assert!(restricted.last().unwrap().starts_with("bestmove b1b2"));
    let tight = client.best("position fen 7k/8/8/8/8/8/8/KQ6 w - - 0 1\ngo movetime 20 searchmoves b1b2");
    assert!(tight.last().unwrap().starts_with("bestmove b1b2"));
    assert_eq!(hits(tight), 0);
    client.send("setoption name SyzygyPath value <empty>");
    assert_eq!(hits(client.best(KQ_SEARCH)), 0);
}

#[test]
#[ignore = "requires local tables via SYZYGY_PATH"]
fn local_syzygy_wdl_hits() {
    let path = std::env::var("SYZYGY_PATH").expect("set SYZYGY_PATH");
    let mut client = Client::launch();
    client.send(&format!("setoption name SyzygyPath value {path}"));
    client.send("setoption name Syzygy50MoveRule value false");
    let wdl = "position fen 7k/8/8/8/8/2K5/8/2BB4 w - - 0 1\ngo depth 2";
    assert!(hits(client.best(wdl)) > 0);
    client.send("setoption name SyzygyProbeLimit value 0");
    assert_eq!(hits(client.best(wdl)), 0);
}

fn check_dtz_reply(fen_and_moves: &str, expected: &str) {
    let path = std::env::var("SYZYGY_DTZ_PATH").expect("set SYZYGY_DTZ_PATH");
    let mut c = Client::launch();
    c.send(&format!("setoption name SyzygyPath value {path}"));
    let lines = c.best(&format!("position fen {fen_and_moves}\ngo depth 5 searchmoves e5f6 g1g5"));
    assert_eq!(lines.last().unwrap().split_whitespace().nth(1), Some(expected), "{lines:?}");
    assert!(hits(lines) >= 2, "both root moves must be probed");
}

#[test]
#[ignore = "requires local tables via SYZYGY_DTZ_PATH"]
fn local_dtz_avoids_threefold_reply() {
    check_dtz_reply("8/7k/5K2/8/8/8/8/6Q1 w - - 0 1 moves f6e5 h7h8 e5f6 h8h7 f6e5 h7h8", "g1g5");
}

#[test]
#[ignore = "requires local tables via SYZYGY_DTZ_PATH"]
fn local_dtz_without_history() {
    check_dtz_reply("7k/8/8/4K3/8/8/8/6Q1 w - - 6 4", "e5f6");
}

#[test]
#[ignore = "requires local tables via SYZYGY_DTZ_PATH"]
fn local_dtz_twofold_reply_is_not_a_claim() {
    check_dtz_reply("8/7k/5K2/8/8/8/8/6Q1 w - - 0 1 moves f6e5 h7h8", "e5f6");
}

#[test]
fn tournament_limits_and_provisioning() {
    let mut c = Client::launch();
    let lines = c.until("setoption name Hash value 3\nsetoption name Threads value 2\nisready", "readyok");
    assert!(lines.iter().any(|l| l.contains("allocated 2 MiB")));
    assert!(lines.iter().any(|l| l.contains("effective 2")));
    let fallback = c.best("go wtime 1 btime 1000 searchmoves e2e4");
    assert!(fallback[0].contains("nodes 0"));
    assert_eq!(fallback.last().unwrap(), "bestmove e2e4");
    for arg in [
        "depth invalid", "nodes invalid", "depth 0", "nodes 0", "movetime -1",
        "wtime x", "btime", "winc x", "binc x", "movestogo 4294967296",
        "nodes 18446744073709551616", "depth 4294967296",
    ] {
        let lines = c.best(&format!("go {arg}"));
        assert!(lines[0].contains("Invalid or missing"), "{lines:?}");
        assert_legal_opening(&lines);
    }
    let lines = c.until("go ponder nodes 1", "info nodes 1 ");
    assert!(!lines.iter().any(|l| l.starts_with("bestmove")));
    assert!(c.output.recv_timeout(Duration::from_millis(80)).is_err());
    let released = c.until("ponderhit", "bestmove ");
    assert_eq!(released.len(), 1);
    c.held("go ponder mate 1", "stop");
    c.held("go infinite depth 1", "stop");
    for _ in 0..3 {
        let lines = c.until("position startpos\ngo infinite searchmoves e2e4\nstop\nstop\nisready", "readyok");
        assert_eq!(lines.iter().filter(|l| l.starts_with("bestmove e2e4")).count(), 1);
    }
    for (position, mv) in [
        ("7k/5K1b/8/6Q1/8/8/8/7R w - - 0 1", "g5g6"),
        ("1n4k1/8/8/8/8/8/8/1N1Q2K1 w - - 0 1 moves b1c3 b8c6 c3b1 c6b8 b1c3 b8c6", "c3b1"),
    ] {
        let lines = c.best(&format!("position fen {position}\ngo depth 1 searchmoves {mv}"));
        let score = lines.iter().find_map(|l| l.split_once("score cp ")).unwrap().1;
        assert!(score.split_whitespace().next().unwrap().parse::<i32>().unwrap().abs() <= 1);
    }
}
