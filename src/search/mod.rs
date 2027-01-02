//! Search interface for UCI and the fixed benchmark.
//! The engine owns sessions and workers. Move ordering combines the staged
//! picker, histories and exchange tests. Workers share the table and stop limits.

pub mod engine;
pub mod heuristics;
pub mod picker;
pub mod see;
pub mod timemgr;
pub mod transposition;

pub use engine::*;
pub use see::{see, see_ge};
pub use transposition::{TranspositionTable, TtHit};
