//! Chess core: bitboards, board state, repetition cuckoo table, and move generation.

pub mod bitboard;
pub mod board;
pub mod cuckoo;
pub mod movegen;

pub use bitboard::{Color, Move, Piece, PieceKind};
pub use board::{Board, GameStatus, ThreatMasks, STARTPOS_FEN};
pub use movegen::{find_legal_move, find_legal_move_uci, generate_legal, perft, MoveList};
