use sfbinpack::{
    chess::{coords::Square, position::Position, r#move::Move},
    CompressedTrainingDataEntryWriter, TrainingDataEntry,
};
use std::{fs, process::Command};
#[test]
fn two_file_training_and_export() {
    let dir = std::env::temp_dir().join(format!(
        "ttnn-stream-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    for (name, side, from, to) in [("first", "w", 12, 28), ("second", "b", 52, 36)] {
        let f = fs::File::create(dir.join(format!("{name}.binpack"))).unwrap();
        let mut writer = CompressedTrainingDataEntryWriter::new(f).unwrap();
        let e = TrainingDataEntry {
            pos: Position::from_fen(&format!(
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR {side} KQkq - 0 10"
            ))
            .unwrap(),
            mv: Move::normal(Square::new(from), Square::new(to)),
            score: 250,
            ply: 18,
            result: 1,
        };
        for _ in 0..2048 {
            writer.write_entry(&e).unwrap();
        }
        writer.flush_and_end();
    }
    let status = Command::new(env!("CARGO_BIN_EXE_ttnn-trainer"))
        .current_dir(&dir)
        .envs([
            ("DATA_PATHS", "first.binpack,second.binpack"),
            ("SKIP_PROB", "0"),
            ("THREADS", "2"),
            ("BUFFER_MB", "1"),
            ("SUPERBATCHES", "1"),
            ("BPS", "4"),
            ("BATCH_SIZE", "32"),
            ("OUT_DIR", "run"),
            ("START_SB", "1"),
            ("MAX_SCORE", "10000"),
        ])
        .env_remove("RESUME")
        .env_remove("VAL_PATH")
        .status()
        .unwrap();
    assert!(status.success());
    let base = dir.join("run/ttnn3_sb0001");
    assert_eq!(
        fs::metadata(base.with_extension("nnue")).unwrap().len(),
        46_787_776
    );
    for file in ["weights.bin", "momentum.bin", "velocity.bin"] {
        assert!(base.join(file).is_file());
    }
    fs::remove_dir_all(dir).unwrap();
}
