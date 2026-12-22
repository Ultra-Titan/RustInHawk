//! Static evaluation module exposing the embedded `TTNN v2` NNUE evaluator.

pub mod nnue;

pub use nnue::{evaluate_static, NnueNet, NnueStack};
