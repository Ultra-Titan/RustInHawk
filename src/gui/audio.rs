//! Procedural WAV synthesizer and non-blocking `rodio` playback worker thread.

use std::f32::consts::PI;
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::Arc;
use std::thread;
const SAMPLE_RATE: u32 = 44_100;
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SoundKind {
    Move,
    Capture,
    Check,
    Castle,
    GameEnd,
    Illegal,
}
struct SoundBank {
    mv: Arc<[u8]>,
    capture: Arc<[u8]>,
    check: Arc<[u8]>,
    castle: Arc<[u8]>,
    game_end: Arc<[u8]>,
    illegal: Arc<[u8]>,
}
impl SoundBank {
    fn synthesize_all() -> Self {
        Self {
            mv: Arc::from(encode_wav_pcm16(&synth_move_tap())),
            capture: Arc::from(encode_wav_pcm16(&synth_capture_snap())),
            check: Arc::from(encode_wav_pcm16(&synth_check_chime())),
            castle: Arc::from(encode_wav_pcm16(&synth_castle_double())),
            game_end: Arc::from(encode_wav_pcm16(&synth_game_end_chord())),
            illegal: Arc::from(encode_wav_pcm16(&synth_illegal_thud())),
        }
    }
    fn get(&self, kind: SoundKind) -> Arc<[u8]> {
        match kind {
            SoundKind::Move => Arc::clone(&self.mv),
            SoundKind::Capture => Arc::clone(&self.capture),
            SoundKind::Check => Arc::clone(&self.check),
            SoundKind::Castle => Arc::clone(&self.castle),
            SoundKind::GameEnd => Arc::clone(&self.game_end),
            SoundKind::Illegal => Arc::clone(&self.illegal),
        }
    }
}
/// Deterministic LCG pseudo-random noise in [-1.0, 1.0] for woody percussive transients.
struct SimpleNoise(u32);
impl SimpleNoise {
    fn new(seed: u32) -> Self {
        Self(seed)
    }
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        let u = ((self.0 >> 8) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}
/// Encodes normalized floating-point mono samples (`-1.0..=1.0`) into a complete
/// in-memory 44.1kHz 16-bit PCM RIFF/WAVE buffer.
fn encode_wav_pcm16(samples: &[f32]) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    // RIFF header
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    // fmt subchunk (PCM = 1, mono = 1, 16-bit)
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    out.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    // data subchunk
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = s.clamp(-0.98, 0.98);
        let q = (clamped * 32767.0) as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}
/// Synthesizes a short wooden piece placement tap into `buf` at `offset`.
fn mix_wood_tap(buf: &mut [f32], offset: usize, gain: f32, pitch_hz: f32, brightness: f32, seed: u32) {
    let len = (SAMPLE_RATE as f32 * 0.085) as usize;
    let mut rng = SimpleNoise::new(seed);
    let mut lp = 0.0f32;
    for i in 0..len {
        let idx = offset + i;
        if idx >= buf.len() {
            break;
        }
        let t = i as f32 / SAMPLE_RATE as f32;
        // Fast percussive click transient (filtered noise)
        let n = rng.next_f32();
        lp = lp * (1.0 - brightness) + n * brightness;
        let click = lp * (-t * 210.0).exp() * 0.55;
        // Damped hardwood body resonance (fundamental + inharmonic woody overtones)
        let f1 = (2.0 * PI * pitch_hz * t).sin() * (-t * 58.0).exp() * 0.65;
        let f2 = (2.0 * PI * (pitch_hz * 2.18) * t).sin() * (-t * 95.0).exp() * 0.32;
        let f3 = (2.0 * PI * (pitch_hz * 3.75) * t).sin() * (-t * 150.0).exp() * 0.14;
        // Smooth 1.2ms attack ramp to prevent speaker pop
        let attack = (t / 0.0012).min(1.0);
        buf[idx] += (click + f1 + f2 + f3) * attack * gain;
    }
}
fn synth_move_tap() -> Vec<f32> {
    let total = (SAMPLE_RATE as f32 * 0.11) as usize;
    let mut buf = vec![0.0f32; total];
    mix_wood_tap(&mut buf, 0, 0.72, 215.0, 0.28, 0x1029_3847);
    buf
}
fn synth_capture_snap() -> Vec<f32> {
    let total = (SAMPLE_RATE as f32 * 0.14) as usize;
    let mut buf = vec![0.0f32; total];
    // Piece contact clack followed immediately by firm placement thump
    mix_wood_tap(&mut buf, 0, 0.58, 360.0, 0.52, 0x55AA_1122);
    let delay = (SAMPLE_RATE as f32 * 0.022) as usize;
    mix_wood_tap(&mut buf, delay, 0.85, 175.0, 0.36, 0x9988_7766);
    buf
}
fn synth_check_chime() -> Vec<f32> {
    let total = (SAMPLE_RATE as f32 * 0.28) as usize;
    let mut buf = vec![0.0f32; total];
    mix_wood_tap(&mut buf, 0, 0.62, 235.0, 0.35, 0x3344_5566);
    // High bell ping layered over the wooden tap.
    let ping_start = (SAMPLE_RATE as f32 * 0.012) as usize;
    for i in ping_start..total {
        let t = (i - ping_start) as f32 / SAMPLE_RATE as f32;
        let env = (t / 0.004).min(1.0) * (-t * 14.5).exp();
        let tone1 = (2.0 * PI * 784.0 * t).sin() * 0.30; // G5
        let tone2 = (2.0 * PI * 1174.66 * t).sin() * 0.18 * (-t * 8.0).exp(); // D6
        let tone3 = (2.0 * PI * 1567.98 * t).sin() * 0.08 * (-t * 16.0).exp(); // G6
        buf[i] += (tone1 + tone2 + tone3) * env;
    }
    buf
}
fn synth_castle_double() -> Vec<f32> {
    let total = (SAMPLE_RATE as f32 * 0.24) as usize;
    let mut buf = vec![0.0f32; total];
    // King tap then Rook tap 95ms later
    mix_wood_tap(&mut buf, 0, 0.68, 200.0, 0.28, 0xCAFE_1111);
    let second = (SAMPLE_RATE as f32 * 0.095) as usize;
    mix_wood_tap(&mut buf, second, 0.72, 245.0, 0.32, 0xCAFE_2222);
    buf
}
fn synth_game_end_chord() -> Vec<f32> {
    let total = (SAMPLE_RATE as f32 * 0.62) as usize;
    let mut buf = vec![0.0f32; total];
    // Arpeggiated C major chord (C5 -> E5 -> G5).
    let notes = [(0.0f32, 523.25f32), (0.075, 659.25), (0.15, 783.99)];
    for &(delay_s, freq) in &notes {
        let start = (SAMPLE_RATE as f32 * delay_s) as usize;
        for i in start..total {
            let t = (i - start) as f32 / SAMPLE_RATE as f32;
            let attack = (t / 0.008).min(1.0);
            let decay = (-t * 5.2).exp();
            let fundamental = (2.0 * PI * freq * t).sin();
            let harmonic = (2.0 * PI * freq * 2.0 * t).sin() * 0.22 * (-t * 9.0).exp();
            buf[i] += (fundamental + harmonic) * attack * decay * 0.26;
        }
    }
    buf
}
fn synth_illegal_thud() -> Vec<f32> {
    let total = (SAMPLE_RATE as f32 * 0.12) as usize;
    let mut buf = vec![0.0f32; total];
    mix_wood_tap(&mut buf, 0, 0.55, 118.0, 0.14, 0xDEAD_BEEF);
    buf
}
/// Non-blocking procedural audio engine backed by `rodio` on a dedicated worker thread.
/// Gracefully degrades to silent no-op if no audio output device is present.
pub struct SoundEngine {
    tx: Sender<Arc<[u8]>>,
    bank: SoundBank,
    muted: Arc<AtomicBool>,
}
impl SoundEngine {
    #[cfg(test)]
    pub(super) fn silent() -> Self {
        Self {
            tx: mpsc::channel().0,
            bank: SoundBank::synthesize_all(),
            muted: Arc::new(AtomicBool::new(true)),
        }
    }
    pub fn new() -> Self {
        let bank = SoundBank::synthesize_all();
        let muted = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel::<Arc<[u8]>>();
        thread::spawn(move || {
            let Ok((_stream, handle)) = rodio::OutputStream::try_default() else {
                // Headless / no audio device: drain channel silently
                while rx.recv().is_ok() {}
                return;
            };
            while let Ok(wav_bytes) = rx.recv() {
                if let Ok(sink) = rodio::Sink::try_new(&handle) {
                    let cursor = Cursor::new(wav_bytes);
                    if let Ok(source) = rodio::Decoder::new_wav(cursor) {
                        sink.append(source);
                        sink.detach();
                    }
                }
            }
        });
        Self { tx, bank, muted }
    }
    pub fn play(&self, kind: SoundKind) {
        if self.muted.load(Ordering::Relaxed) {
            return;
        }
        let _ = self.tx.send(self.bank.get(kind));
    }
    pub fn is_muted(&self) -> bool {
        self.muted.load(Ordering::Relaxed)
    }
    pub fn set_muted(&self, mute: bool) {
        self.muted.store(mute, Ordering::Relaxed);
    }
    pub fn toggle_mute(&self) -> bool {
        let prev = self.muted.fetch_xor(true, Ordering::Relaxed);
        !prev
    }
}
impl Default for SoundEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[test]
fn shared_wav_decodes_without_copy() {
    let bank = SoundBank::synthesize_all();
    let buf = bank.get(SoundKind::Move);
    assert!(Arc::ptr_eq(&buf, &bank.mv));
    let mut decoder = rodio::Decoder::new_wav(Cursor::new(buf)).unwrap();
    assert!(decoder.next().is_some());
}
