use crate::{
    chess::Board, export::export_ttnn_v3, inputs::convert, model::Model, verify::positions,
};
use bullet_lib::{
    lr::{CosineDecayLR, LrScheduler},
    value::loader::{DataLoader, SfBinpackLoader},
};
use sfbinpack::{
    chess::{piece::Piece, r#move::MoveType},
    TrainingDataEntry,
};
use std::{env, fs, path::Path, str::FromStr};

fn option<T: FromStr>(name: &str, default: T) -> T {
    env::var(name).map_or(default, |x| {
        x.parse().unwrap_or_else(|_| panic!("invalid {name}"))
    })
}
fn quiet(e: &TrainingDataEntry, max: u16) -> bool {
    e.ply >= 16
        && e.score != 32002
        && e.score.unsigned_abs() < max
        && !e.pos.is_checked(e.pos.side_to_move())
        && match e.mv.mtype() {
            MoveType::Normal => e.pos.piece_at(e.mv.to()) == Piece::none(),
            MoveType::Castle => true,
            _ => false,
        }
}
struct Schedule {
    warm: usize,
    total: usize,
    initial: f32,
    end: f32,
    from: f32,
    to: f32,
}
impl Schedule {
    fn at(&self, sb: usize) -> (f32, f32) {
        let w =
            self.from + (self.to - self.from) * ((sb - 1) as f32 / (self.total - 1).max(1) as f32);
        let lr = if sb <= self.warm && self.warm > 1 {
            self.initial * (0.1 + 0.9 * (sb - 1) as f32 / (self.warm - 1) as f32)
        } else if self.total == 1 {
            self.initial
        } else {
            let start = self.warm.max(1);
            CosineDecayLR {
                initial_lr: self.initial,
                final_lr: self.end,
                final_superbatch: self.total - start,
            }
            .lr(0, sb - start)
        };
        (lr, w)
    }
}
pub fn run() {
    let paths = env::var("DATA_PATHS")
        .expect("set DATA_PATHS to comma-separated binpacks or use --verify-parity");
    let files: Vec<_> = paths.split(',').map(str::trim).collect();
    for f in &files {
        assert!(
            fs::File::open(f).is_ok_and(|x| x.metadata().is_ok_and(|m| m.is_file() && m.len() > 0)),
            "missing or empty binpack {f}"
        );
    }
    let dir = option("OUT_DIR", String::from("runs"));
    fs::create_dir_all(&dir).unwrap();
    let start = option("START_SB", 1usize);
    let total = option("SUPERBATCHES", 200usize);
    let bps = option("BPS", 6104usize);
    let batch = option("BATCH_SIZE", 16384usize);
    let rate = option("SAVE_RATE", 10usize);
    let threads = option("THREADS", 4usize);
    let buffer = option("BUFFER_MB", 1024usize);
    let max = option("MAX_SCORE", 10000u16);
    let skip = option("SKIP_PROB", 0.25f32);
    let power = option("LOSS_POWER", 2.6f32);
    assert!(
        start > 0
            && start <= total
            && bps > 0
            && batch > 0
            && rate > 0
            && threads > 0
            && buffer > 0
    );
    assert!(
        (0.0..1.).contains(&skip) && max > 0 && max <= 32768 && power.is_finite() && power > 1.
    );
    let schedule = Schedule {
        warm: option("WARMUP_SB", 3),
        total,
        initial: option("INITIAL_LR", 0.001),
        end: option("FINAL_LR", 0.00001),
        from: option("START_WDL", 0.),
        to: option("END_WDL", 0.25),
    };
    assert!([schedule.from, schedule.to]
        .iter()
        .all(|w| (0.0..=1.).contains(w)));
    assert!([schedule.initial, schedule.end]
        .iter()
        .all(|x| x.is_finite() && *x > 0.));
    let probes = if let Ok(path) = env::var("VAL_PATH") {
        fs::read_to_string(path)
            .expect("VAL_PATH expects one FEN per line")
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|f| Board::from_fen(f).unwrap())
            .collect()
    } else {
        positions()
    };
    let monitor: Vec<_> = probes.iter().map(convert).collect();
    assert!(!monitor.is_empty());
    let mut m = Model::new(power);
    m.threads = threads;
    if let Ok(path) = env::var("RESUME") {
        m.opt.load_from_checkpoint(&path).unwrap();
    }
    let loader = SfBinpackLoader::new_concat_multiple(&files, buffer, threads, move |e| {
        quiet(e, max) && rand::random::<f32>() >= skip
    });
    let mut sb = start;
    let mut batch_index = 0;
    let mut loss = 0f64;
    let mut pending = Vec::with_capacity(batch);
    println!(
        "{} files, SB {start}..={total}, {bps} batches x {batch}, power={power}",
        files.len()
    );
    loader.map_batches(0, batch, |mut data| {
        // Preserve partial tails of shuffle buffers for non-divisor batch sizes.
        while !data.is_empty() {
            let (take, rest) = data.split_at(data.len().min(batch - pending.len()));
            pending.extend_from_slice(take);
            data = rest;
            if pending.len() != batch {
                continue;
            }
            let (lr, w) = schedule.at(sb);
            m.feed(&pending, w);
            pending.clear();
            loss += m.step(lr, batch) as f64;
            batch_index += 1;
            if batch_index == bps {
                println!("SB {sb} LR={lr} outcome={w} loss={:.8}", loss / bps as f64);
                if sb % rate == 0 || sb == total {
                    let base = format!("{dir}/ttnn3_sb{sb:04}");
                    let tmp = format!("{base}.partial");
                    assert!(
                        !Path::new(&base).exists() && !Path::new(&format!("{base}.nnue")).exists(),
                        "checkpoint already exists: {base}"
                    );
                    fs::create_dir(&tmp).unwrap();
                    m.opt.write_to_checkpoint(&tmp).unwrap();
                    fs::rename(&tmp, &base).unwrap();
                    m.feed(&monitor, 0.);
                    let cp: Vec<_> = m.predict().iter().map(|x| x * 400.).collect();
                    println!("monitor cp {cp:.2?}");
                    let bytes = export_ttnn_v3(&m).unwrap();
                    fs::write(&tmp, bytes).unwrap();
                    fs::rename(&tmp, format!("{base}.nnue")).unwrap();
                }
                if sb == total {
                    return true;
                }
                batch_index = 0;
                loss = 0.;
                sb += 1;
            }
        }
        false
    });
    assert!(sb == total && batch_index == bps, "loader stopped early");
}
#[test]
fn schedule_endpoints() {
    let s = Schedule {
        warm: 3,
        total: 200,
        initial: 0.001,
        end: 0.00001,
        from: 0.,
        to: 0.25,
    };
    assert_eq!(s.at(1), (s.initial * 0.1, 0.));
    assert_eq!(s.at(3).0, s.initial);
    assert_eq!(s.at(200), (s.end, 0.25));
    assert!(s.at(100).0 < s.initial);
}
