//! Optional `wgpu`/`eframe` desktop GUI modules (gated behind `--features gui`).

pub mod app;
pub mod audio;
pub mod gpu_eval;
pub mod pieces;
pub mod theme;

pub use app::RustInHawkApp;
