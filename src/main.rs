//! Entry point dispatching `--uci`, `--perft`, `--bench`, or the optional desktop GUI.
#![cfg_attr(all(not(debug_assertions), feature = "gui"), windows_subsystem = "windows")]

pub mod bench;
pub mod book;
pub mod chess;
pub mod eval;
#[cfg(feature = "gui")]
pub mod gui;
pub mod pgn;
pub mod search;
pub mod uci;

use std::env;

fn run_cli_mode() -> bool {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("RustInHawk 1.0.0\nUsage: rustinhawk [--uci | --perft | --bench | --help]");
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

#[cfg(feature = "gui")]
fn main() -> eframe::Result<()> {
    if run_cli_mode() {
        return Ok(());
    }
    let native_options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default()
            .with_title("RustInHawk")
            .with_inner_size([1320.0, 860.0])
            .with_min_inner_size([980.0, 680.0]),
        ..Default::default()
    };
    eframe::run_native(
        "RustInHawk",
        native_options,
        Box::new(|cc| Ok(Box::new(gui::RustInHawkApp::new(cc)))),
    )
}

#[cfg(not(feature = "gui"))]
fn main() {
    if env::args_os().len() == 1 {
        uci::run_uci_loop();
        return;
    }
    if run_cli_mode() {
        return;
    }
    eprintln!(
        "RustInHawk (headless build). Pass --uci, --perft, or --bench (or rebuild with --features gui for the desktop window)."
    );
}
