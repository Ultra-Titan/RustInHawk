//! RustInHawk's TTNN v3 (Layout 4) neural evaluator.
//! The trainer shares the feature indices. Search shares immutable weights
//! between workers and keeps one lazy accumulator stack per worker.
pub mod features;
pub mod nnue;
pub use nnue::{evaluate_static, NnueNet, NnueStack};
