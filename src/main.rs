//! Headless RustInHawk entry point. Bare startup and `--uci` read the UCI stream.
//! The perft and benchmark commands run locally and exit without starting that loop.
pub mod bench;
pub mod book;
pub mod chess;
pub mod eval;
pub mod pgn;
pub mod search;
pub mod uci;

use std::env;

fn run_cli_mode() -> bool {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("RustInHawk {}\nUsage: rustinhawk [--uci | --perft | --bench | --help]", env!("CARGO_PKG_VERSION"));
        return true;
    }
    if args.iter().any(|a| a == "--uci") {
        uci::run_uci_loop();
        return true;
    }
    if args.iter().any(|a| a == "--perft") {
        bench::run_perft_cli();
        return true;
    }
    if args.iter().any(|a| a == "--bench") || args.get(1).map(|s| s.as_str()) == Some("bench") {
        bench::run_bench_cli();
        return true;
    }
    false
}

fn main() {
    if env::args_os().len() == 1 {
        uci::run_uci_loop();
        return;
    }
    if run_cli_mode() {
        return;
    }
    eprintln!("RustInHawk (headless build). Pass --uci, --perft, --bench, or --help.");
}
