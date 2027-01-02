#[path = "../../src/chess/mod.rs"]
pub mod chess;
#[path = "../../src/eval/mod.rs"]
pub mod eval;
mod inputs;
mod model;

mod export;
#[cfg(all(test, feature = "cpu"))]
mod tests;
mod train;
mod verify;
fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("--verify-parity") => verify::parity(),
        None => train::run(),
        _ => panic!("usage: ttnn-trainer [--verify-parity]"),
    }
}
