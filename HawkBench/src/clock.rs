use serde::{Deserialize, Serialize};

#[derive(Deserialize, Clone, Copy)]
pub struct Control {
    pub kind: u8,
    pub base: u64,
    pub inc: u64,
    pub moves: u64,
    pub second: u64,
    pub repeat: bool,
    pub limit: u64,
}
#[derive(Serialize)]
pub struct Budget {
    pub go: String,
    pub bonus: u64,
    pub timeout: u64,
    pub timed: bool,
}
impl Control {
    pub fn timed(self) -> bool {
        self.kind < 2
    }
    fn remaining(self, played: u64) -> Option<u64> {
        if self.kind == 1 && (self.repeat || played < self.moves) {
            Some(self.moves - played % self.moves)
        } else {
            None
        }
    }
    pub fn valid(self) -> bool {
        self.kind <= 5
            && self.base > 0
            && self.moves > 0
            && self.limit > 0
            && self.second > 0
            && [self.base, self.inc, self.second, self.limit]
                .iter()
                .all(|v| *v < 1_000_000_000_000)
    }
}
pub fn budget(
    controls: [Control; 2],
    left: [u64; 2],
    played: u64,
    side: usize,
) -> Result<Budget, String> {
    if side > 1 || controls.iter().any(|c| !c.valid()) {
        return Err("Invalid time control".into());
    }
    let c = controls[side];
    let mtg = c.remaining(played);
    let bonus = c.inc
        + if mtg == Some(1) {
            if c.repeat {
                c.base
            } else {
                c.second
            }
        } else {
            0
        };
    let go = match c.kind {
        0 | 1 => format!(
            "go wtime {} btime {} winc {} binc {}{}",
            left[0],
            left[1],
            controls[0].inc,
            controls[1].inc,
            mtg.map(|n| format!(" movestogo {n}")).unwrap_or_default()
        ),
        2 => format!("go movetime {}", c.limit),
        3 => format!("go depth {}", c.limit),
        4 => format!("go nodes {}", c.limit),
        _ => "go infinite".into(),
    };
    let timeout = match c.kind {
        0 | 1 => left[side].saturating_add(500),
        2 => c.limit + 3000,
        _ => 86400000,
    };
    Ok(Budget {
        go,
        bonus,
        timeout,
        timed: c.timed(),
    })
}
#[test]
fn stages_and_odds() {
    let a = Control {
        kind: 1,
        base: 60000,
        inc: 100,
        second: 5000,
        moves: 10,
        repeat: false,
        limit: 12,
    };
    let b = Control { kind: 3, ..a };
    let t = budget([a, b], [610, 900], 9, 0).unwrap();
    assert!(t.go.ends_with("movestogo 1"));
    assert_eq!(t.bonus, 5100);
    assert_eq!(budget([a, b], [6000; 2], 10, 0).unwrap().bonus, 100);
    assert_eq!(budget([a, b], [6000; 2], 0, 1).unwrap().go, "go depth 12");
    assert_eq!(
        budget([Control { repeat: true, ..a }, b], [6000; 2], 19, 0)
            .unwrap()
            .bonus,
        60100
    );
}

#[test]
fn forty_in_fifteen_and_increment_odds() {
    let period = Control {
        kind: 1,
        base: 900_000,
        inc: 0,
        moves: 40,
        repeat: true,
        second: 900_000,
        limit: 12,
    };
    let blitz = Control {
        kind: 0,
        base: 120_000,
        inc: 1000,
        ..period
    };
    let run = |n, side| budget([period, blitz], [650, 800], n, side).unwrap();
    for n in [0, 40, 80] {
        assert!(run(n, 0).go.ends_with("movestogo 40"));
        assert_eq!(run(n, 0).bonus, 0);
        assert_eq!(run(n, 1).go, "go wtime 650 btime 800 winc 0 binc 1000");
        assert_eq!(run(n, 1).bonus, 1000);
    }
    for n in [39, 79, 119] {
        assert!(run(n, 0).go.ends_with("movestogo 1"));
        assert_eq!(run(n, 0).bonus, 900_000);
    }
}
