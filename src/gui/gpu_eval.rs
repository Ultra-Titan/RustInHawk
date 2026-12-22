//! Optional `wgpu` compute batch evaluator with `rayon` CPU NNUE fallback for the GUI.

use std::sync::{Arc, Mutex};
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use wgpu::util::DeviceExt;
use crate::chess::board::Board;
use crate::eval::nnue::{evaluate_static, NnueNet};

const MG_VALUE: [i32; 6] = [82, 337, 365, 477, 1025, 0];
const EG_VALUE: [i32; 6] = [94, 281, 297, 512, 936, 0];
const PHASE_WEIGHT: [i32; 6] = [0, 1, 1, 2, 4, 0];

const fn flip_visual_table(t: [i32; 64]) -> [i32; 64] {
    let mut out = [0i32; 64];
    let mut r = 0;
    while r < 8 {
        let mut f = 0;
        while f < 8 {
            out[r * 8 + f] = t[(7 - r) * 8 + f];
            f += 1;
        }
        r += 1;
    }
    out
}

const MG_PST: [[i32; 64]; 6] = [
    flip_visual_table([
          0,   0,   0,   0,   0,   0,  0,   0,
         98, 134,  61,  95,  68, 126, 34, -11,
         -6,   7,  26,  31,  65,  56, 25, -20,
        -14,  13,   6,  21,  23,  12, 17, -23,
        -27,  -2,  -5,  12,  17,   6, 10, -25,
        -26,  -4,  -4, -10,   3,   3, 33, -12,
        -35,  -1, -20, -23, -15,  24, 38, -22,
          0,   0,   0,   0,   0,   0,  0,   0,
    ]),
    flip_visual_table([
        -167, -89, -34, -49,  61, -97, -15, -107,
         -73, -41,  72,  36,  23,  62,   7,  -17,
         -47,  60,  37,  65,  84, 129,  73,   44,
          -9,  17,  19,  53,  37,  69,  18,   22,
         -13,   4,  16,  13,  28,  19,  21,   -8,
         -23,  -9,  12,  10,  19,  17,  25,  -16,
         -29, -53, -12,  -3,  -1,  18, -14,  -19,
        -105, -21, -58, -33, -17, -28, -19,  -23,
    ]),
    flip_visual_table([
        -29,   4, -82, -37, -25, -42,   7,  -8,
        -26,  16, -18, -13,  30,  59,  18, -47,
        -16,  37,  43,  40,  35,  50,  37,  -2,
         -4,   5,  19,  50,  37,  37,   7,  -2,
         -6,  13,  13,  26,  34,  12,  10,   4,
          0,  15,  15,  15,  14,  27,  18,  10,
          4,  15,  16,   0,   7,  21,  33,   1,
        -33,  -3, -14, -21, -13, -12, -39, -21,
    ]),
    flip_visual_table([
         32,  42,  32,  51, 63,  9,  31,  43,
         27,  32,  58,  62, 80, 67,  26,  44,
         -5,  19,  26,  36, 17, 45,  61,  16,
        -24, -11,   7,  26, 24, 35,  -8, -20,
        -36, -26, -12,  -1,  9, -7,   6, -23,
        -45, -25, -16, -17,  3,  0,  -5, -33,
        -44, -16, -20,  -9, -1, 11,  -6, -71,
        -19, -13,   1,  17, 16,  7, -37, -26,
    ]),
    flip_visual_table([
        -28,   0,  29,  12,  59,  44,  43,  45,
        -24, -39,  -5,   1, -16,  57,  28,  54,
        -13, -17,   7,   8,  29,  56,  47,  57,
        -27, -27, -16, -16,  -1,  17,  -2,   1,
         -9, -26,  -9, -10,  -2,  -4,   3,  -3,
        -14,   2, -11,  -2,  -5,   2,  14,   5,
        -35,  -8,  11,   2,   8,  15,  -3,   1,
         -1, -18,  -9,  10, -15, -25, -31, -50,
    ]),
    flip_visual_table([
        -65,  23,  16, -15, -56, -34,   2,  13,
         29,  -1, -20,  -7,  -8,  -4, -38, -29,
         -9,  24,   2, -16, -20,   6,  22, -22,
        -17, -20, -12, -27, -30, -25, -14, -36,
        -49,  -1, -27, -39, -46, -44, -33, -51,
        -14, -14, -22, -46, -44, -30, -15, -27,
          1,   7,  -8, -64, -43, -16,   9,   8,
        -15,  36,  12, -54,   8, -28,  24,  14,
    ]),
];

const EG_PST: [[i32; 64]; 6] = [
    flip_visual_table([
          0,   0,   0,   0,   0,   0,   0,   0,
        178, 173, 158, 134, 147, 132, 165, 187,
         94, 100,  85,  67,  56,  53,  82,  84,
         32,  24,  13,   5,  -2,   4,  17,  17,
         13,   9,  -3,  -7,  -7,  -8,   3,  -1,
          4,   7,  -6,   1,   0,  -5,  -1,  -8,
         13,   8,   8,  10,  13,   0,   2,  -7,
          0,   0,   0,   0,   0,   0,   0,   0,
    ]),
    flip_visual_table([
        -58, -38, -13, -28, -31, -27, -63, -99,
        -25,  -8, -25,  -2,  -9, -25, -24, -52,
        -24, -20,  10,   9,  -1,  -9, -19, -41,
        -17,   3,  22,  22,  22,  11,   8, -18,
        -18,  -6,  16,  25,  16,  17,   4, -18,
        -23,  -3,  -1,  15,  10,  -3, -20, -22,
        -42, -20, -10,  -5,  -2, -20, -23, -44,
        -29, -51, -23, -15, -22, -18, -50, -64,
    ]),
    flip_visual_table([
        -14, -21, -11,  -8, -7,  -9, -17, -24,
         -8,  -4,   7, -12, -3, -13,  -4, -14,
          2,  -8,   0,  -1, -2,   6,   0,   4,
         -3,   9,  12,   9, 14,  10,   3,   2,
         -6,   3,  13,  19,  7,  10,  -3,  -9,
        -12,  -3,   8,  10, 13,   3,  -7, -15,
        -14, -18,  -7,  -1,  4,  -9, -15, -27,
        -23,  -9, -23,  -5, -9, -16,  -5, -17,
    ]),
    flip_visual_table([
         13, 10, 18, 15, 12,  12,   8,   5,
         11, 13, 13, 11, -3,   3,   8,   3,
          7,  7,  7,  5,  4,  -3,  -5,  -3,
          4,  3, 13,  1,  2,   1,  -1,   2,
          3,  5,  8,  4, -5,  -6,  -8, -11,
         -4,  0, -5, -1, -7, -12,  -8, -16,
         -6, -6,  0,  2, -9,  -9, -11,  -3,
         -9,  2,  3, -1, -5, -13,   4, -20,
    ]),
    flip_visual_table([
         -9,  22,  22,  27,  27,  19,  10,  20,
        -17,  20,  32,  41,  58,  25,  30,   0,
        -20,   6,   9,  49,  47,  35,  19,   9,
          3,  22,  24,  45,  57,  40,  57,  36,
        -18,  28,  19,  47,  31,  34,  39,  23,
        -16, -27,  15,   6,   9,  17,  10,   5,
        -22, -23, -30, -16, -16, -23, -36, -32,
        -33, -28, -22, -43,  -5, -32, -20, -41,
    ]),
    flip_visual_table([
        -74, -35, -18, -18, -11,  15,   4, -17,
        -12,  17,  14,  17,  17,  38,  23,  11,
         10,  17,  23,  15,  20,  45,  44,  13,
         -8,  22,  24,  27,  26,  33,  26,   3,
        -18,  -4,  21,  24,  27,  23,   9, -11,
        -19,  -3,  11,  21,  23,  16,   7,  -9,
        -27, -11,   4,  13,  14,   4,  -5, -17,
        -53, -34, -21, -11, -28, -14, -24, -43,
    ]),
];
/// Compact GPU-friendly board encoding (28 x u32 = 112 bytes, 16-byte aligned for WGSL storage).
/// `pieces_lo[12]` and `pieces_hi[12]` store the 12 piece bitboards as split low/high 32-bit words
/// because WGSL does not natively support 64-bit integers.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuBoardInput {
    pub pieces_lo: [u32; 12],
    pub pieces_hi: [u32; 12],
    pub side: u32,
    pub castling: u32,
    pub pad0: u32,
    pub pad1: u32,
}
impl GpuBoardInput {
    pub fn from_board(board: &Board) -> Self {
        let mut pieces_lo = [0u32; 12];
        let mut pieces_hi = [0u32; 12];
        for i in 0..12 {
            pieces_lo[i] = (board.pieces[i] & 0xFFFF_FFFF) as u32;
            pieces_hi[i] = (board.pieces[i] >> 32) as u32;
        }
        Self {
            pieces_lo,
            pieces_hi,
            side: board.side.index() as u32,
            castling: board.castling as u32,
            pad0: 0,
            pad1: 0,
        }
    }
}
/// Read-only GPU parameter buffer storing tapered PeSTO material + PST weights (768 + 16 i32).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuEvalWeights {
    mg_table: [i32; 384], // 6 piece kinds * 64 squares (MG_VALUE + MG_PST)
    eg_table: [i32; 384], // 6 piece kinds * 64 squares (EG_VALUE + EG_PST)
    phase_w: [i32; 8],    // padded to 32 bytes
}
impl GpuEvalWeights {
    fn build() -> Self {
        let mut mg_table = [0i32; 384];
        let mut eg_table = [0i32; 384];
        for k in 0..6 {
            for sq in 0..64 {
                mg_table[k * 64 + sq] = MG_VALUE[k] + MG_PST[k][sq];
                eg_table[k * 64 + sq] = EG_VALUE[k] + EG_PST[k][sq];
            }
        }
        let mut phase_w = [0i32; 8];
        for k in 0..6 {
            phase_w[k] = PHASE_WEIGHT[k];
        }
        Self {
            mg_table,
            eg_table,
            phase_w,
        }
    }
}
const WGSL_EVAL_SHADER: &str = r#"
struct BoardInput {
    pieces_lo: array<u32, 12>,
    pieces_hi: array<u32, 12>,
    side: u32,
    castling: u32,
    pad0: u32,
    pad1: u32,
};
struct EvalWeights {
    mg_table: array<i32, 384>,
    eg_table: array<i32, 384>,
    phase_w: array<i32, 8>,
};
@group(0) @binding(0) var<storage, read> boards: array<BoardInput>;
@group(0) @binding(1) var<storage, read> weights: EvalWeights;
@group(0) @binding(2) var<storage, read_write> scores: array<i32>;
fn pop_word_eval(
    word: u32,
    base_sq: u32,
    kind: u32,
    is_white: bool,
    mg_acc: ptr<function, i32>,
    eg_acc: ptr<function, i32>,
    phase_acc: ptr<function, i32>,
    file_mask: ptr<function, u32>,
) {
    var w = word;
    let pw = weights.phase_w[kind];
    let sign: i32 = select(-1, 1, is_white);
    while (w != 0u) {
        let tz = countTrailingZeros(w);
        let sq = base_sq + tz;
        let psq = select(sq ^ 56u, sq, is_white);
        let idx = kind * 64u + psq;
        *mg_acc += sign * weights.mg_table[idx];
        *eg_acc += sign * weights.eg_table[idx];
        *phase_acc += pw;
        *file_mask |= (1u << (sq & 7u));
        w &= (w - 1u);
    }
}
@compute @workgroup_size(64)
fn eval_boards(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&boards)) {
        return;
    }
    let b = boards[idx];
    var mg: i32 = 0;
    var eg: i32 = 0;
    var phase: i32 = 0;
    var wp_files: u32 = 0u;
    var bp_files: u32 = 0u;
    var dummy_files: u32 = 0u;
    // White pieces (0..5)
    for (var k: u32 = 0u; k < 6u; k = k + 1u) {
        if (k == 0u) {
            pop_word_eval(b.pieces_lo[k], 0u, k, true, &mg, &eg, &phase, &wp_files);
            pop_word_eval(b.pieces_hi[k], 32u, k, true, &mg, &eg, &phase, &wp_files);
        } else {
            pop_word_eval(b.pieces_lo[k], 0u, k, true, &mg, &eg, &phase, &dummy_files);
            pop_word_eval(b.pieces_hi[k], 32u, k, true, &mg, &eg, &phase, &dummy_files);
        }
    }
    // Black pieces (6..11)
    for (var k: u32 = 0u; k < 6u; k = k + 1u) {
        let p = k + 6u;
        if (k == 0u) {
            pop_word_eval(b.pieces_lo[p], 0u, k, false, &mg, &eg, &phase, &bp_files);
            pop_word_eval(b.pieces_hi[p], 32u, k, false, &mg, &eg, &phase, &bp_files);
        } else {
            pop_word_eval(b.pieces_lo[p], 0u, k, false, &mg, &eg, &phase, &dummy_files);
            pop_word_eval(b.pieces_hi[p], 32u, k, false, &mg, &eg, &phase, &dummy_files);
        }
    }
    // Bishop pair bonus
    let wb_cnt = countOneBits(b.pieces_lo[2]) + countOneBits(b.pieces_hi[2]);
    let bb_cnt = countOneBits(b.pieces_lo[8]) + countOneBits(b.pieces_hi[8]);
    if (wb_cnt >= 2u) { mg += 32; eg += 52; }
    if (bb_cnt >= 2u) { mg -= 32; eg -= 52; }
    // Open & semi-open file rook bonuses
    var wr_files: u32 = 0u;
    var br_files: u32 = 0u;
    var tmp_mg: i32 = 0;
    var tmp_eg: i32 = 0;
    var tmp_ph: i32 = 0;
    pop_word_eval(b.pieces_lo[3], 0u, 3u, true, &tmp_mg, &tmp_eg, &tmp_ph, &wr_files);
    pop_word_eval(b.pieces_hi[3], 32u, 3u, true, &tmp_mg, &tmp_eg, &tmp_ph, &wr_files);
    pop_word_eval(b.pieces_lo[9], 0u, 3u, false, &tmp_mg, &tmp_eg, &tmp_ph, &br_files);
    pop_word_eval(b.pieces_hi[9], 32u, 3u, false, &tmp_mg, &tmp_eg, &tmp_ph, &br_files);
    for (var f: u32 = 0u; f < 8u; f = f + 1u) {
        let fm = 1u << f;
        if ((wr_files & fm) != 0u && (wp_files & fm) == 0u) {
            if ((bp_files & fm) == 0u) { mg += 24; eg += 12; } else { mg += 12; eg += 6; }
        }
        if ((br_files & fm) != 0u && (bp_files & fm) == 0u) {
            if ((wp_files & fm) == 0u) { mg -= 24; eg -= 12; } else { mg -= 12; eg -= 6; }
        }
    }
    // Isolated pawn structure approximation via file mask
    for (var f: u32 = 0u; f < 8u; f = f + 1u) {
        let fm = 1u << f;
        var adj: u32 = 0u;
        if (f > 0u) { adj |= (1u << (f - 1u)); }
        if (f < 7u) { adj |= (1u << (f + 1u)); }
        if ((wp_files & fm) != 0u && (wp_files & adj) == 0u) { mg -= 14; eg -= 16; }
        if ((bp_files & fm) != 0u && (bp_files & adj) == 0u) { mg += 14; eg += 16; }
    }
    // Taper middlegame and endgame scores
    let mg_phase = min(phase, 24);
    let eg_phase = 24 - mg_phase;
    let white_score = (mg * mg_phase + eg * eg_phase) / 24;
    let stm_score = select(-white_score + 12, white_score + 12, b.side == 0u);
    scores[idx] = clamp(stm_score, -25000, 25000);
}
"#;
struct GpuBackend {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    weights_buffer: wgpu::Buffer,
    adapter_name: String,
}
/// GPU Compute Batch Evaluator (`wgpu` WGSL compute shader) with automatic,
/// silent fallback to multi-core CPU (`rayon`) whenever no DX12/Vulkan GPU is available.
pub struct GpuEvaluator {
    gpu: Option<Mutex<GpuBackend>>,
    fallback_net: Arc<NnueNet>,
    adapter_name: String,
}
impl GpuEvaluator {
    /// Constructs a GPU compute pipeline sharing an existing `wgpu::Device` & `wgpu::Queue`
    /// (e.g., extracted from `eframe::CreationContext::wgpu_render_state` in GUI mode).
    pub fn from_wgpu_device(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        adapter_name: String,
        fallback_net: Arc<NnueNet>,
    ) -> Self {
        match Self::build_backend(device, queue, adapter_name.clone()) {
            Ok(backend) => Self {
                gpu: Some(Mutex::new(backend)),
                fallback_net,
                adapter_name,
            },
            Err(_) => Self::cpu_only(fallback_net),
        }
    }
    /// Initializes a headless `wgpu` DX12/Vulkan compute context (used in CLI/UCI mode or tests).
    /// Silently falls back to multi-core `rayon` CPU evaluation if no GPU adapter is present.
    pub fn new_headless(fallback_net: Arc<NnueNet>) -> Self {
        let init_res = pollster::block_on(async {
            let instance = wgpu::Instance::default();
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                })
                .await?;
            let info = adapter.get_info();
            let (device, queue) = adapter
                .request_device(
                    &wgpu::DeviceDescriptor {
                        label: Some("RustInHawk Compute Device"),
                        required_features: wgpu::Features::empty(),
                        required_limits: wgpu::Limits::default(),
                        memory_hints: wgpu::MemoryHints::Performance,
                    },
                    None,
                )
                .await
                .ok()?;
            Some((Arc::new(device), Arc::new(queue), info.name))
        });
        match init_res {
            Some((device, queue, name)) => Self::from_wgpu_device(device, queue, name, fallback_net),
            None => Self::cpu_only(fallback_net),
        }
    }
    pub fn cpu_only(fallback_net: Arc<NnueNet>) -> Self {
        Self {
            gpu: None,
            fallback_net,
            adapter_name: "CPU Fallback (Rayon SMP)".to_string(),
        }
    }
    fn build_backend(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        adapter_name: String,
    ) -> Result<GpuBackend, String> {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rustinhawk_eval_shader"),
            source: wgpu::ShaderSource::Wgsl(WGSL_EVAL_SHADER.into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rustinhawk_eval_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rustinhawk_eval_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rustinhawk_eval_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("eval_boards"),
            compilation_options: Default::default(),
            cache: None,
        });
        let weights_data = GpuEvalWeights::build();
        let weights_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rustinhawk_eval_weights"),
            contents: bytemuck::bytes_of(&weights_data),
            usage: wgpu::BufferUsages::STORAGE,
        });
        if let Some(err) = pollster::block_on(device.pop_error_scope()) {
            return Err(format!("wgpu validation error: {}", err));
        }
        Ok(GpuBackend {
            device,
            queue,
            pipeline,
            bind_group_layout,
            weights_buffer,
            adapter_name,
        })
    }
    pub fn is_gpu_active(&self) -> bool {
        self.gpu.is_some()
    }
    pub fn backend_label(&self) -> &'static str {
        if self.gpu.is_some() {
            "GPU wgpu + CPU SMP"
        } else {
            "CPU SMP"
        }
    }
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }
    /// Evaluates a batch of candidate board positions in parallel on the GPU compute shader
    /// (with silent multi-core `rayon` CPU fallback). Scores are returned in side-to-move centipawns.
    pub fn evaluate_batch(&self, boards: &[Board]) -> Vec<i32> {
        if boards.is_empty() {
            return Vec::new();
        }
        if let Some(gpu_mutex) = &self.gpu {
            if let Ok(guard) = gpu_mutex.lock() {
                if let Some(scores) = Self::dispatch_gpu(&guard, boards) {
                    return scores;
                }
            }
        }
        self.evaluate_batch_cpu(boards)
    }
    fn evaluate_batch_cpu(&self, boards: &[Board]) -> Vec<i32> {
        let net = &self.fallback_net;
        boards.par_iter().map(|b| evaluate_static(b, net)).collect()
    }
    fn dispatch_gpu(backend: &GpuBackend, boards: &[Board]) -> Option<Vec<i32>> {
        let count = boards.len();
        let inputs: Vec<GpuBoardInput> = boards.iter().map(GpuBoardInput::from_board).collect();
        let output_byte_size = (count * std::mem::size_of::<i32>()) as u64;
        let input_buffer = backend
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rustinhawk_batch_inputs"),
                contents: bytemuck::cast_slice(&inputs),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let output_buffer = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rustinhawk_batch_outputs"),
            size: output_byte_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buffer = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rustinhawk_batch_staging"),
            size: output_byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = backend.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustinhawk_batch_bg"),
            layout: &backend.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: backend.weights_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output_buffer.as_entire_binding(),
                },
            ],
        });
        let mut encoder = backend
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rustinhawk_eval_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rustinhawk_eval_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&backend.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let workgroups = ((count as u32) + 63) / 64;
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output_buffer, 0, &staging_buffer, 0, output_byte_size);
        backend.queue.submit(std::iter::once(encoder.finish()));
        let slice = staging_buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        backend.device.poll(wgpu::Maintain::Wait);
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range();
        let scores: Vec<i32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging_buffer.unmap();
        let _ = &backend.adapter_name;
        Some(scores)
    }
    /// Evaluates child boards for every candidate root move in one parallel GPU/CPU batch
    /// and returns scores from the root side-to-move's perspective (negating opponent child score).
    pub fn score_root_moves(&self, root: &Board, moves: &[crate::chess::bitboard::Move]) -> Vec<i32> {
        let mut children = Vec::with_capacity(moves.len());
        let mut scratch = root.clone();
        for &mv in moves {
            scratch.make_move(mv);
            children.push(scratch.clone());
            scratch.unmake_move();
        }
        let child_scores = self.evaluate_batch(&children);
        child_scores.into_iter().map(|s| -s).collect()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::chess::movegen::{generate_legal, MoveList};
    #[test]
    fn test_batch_evaluator_cpu_and_gpu_smoke() {
        let net = NnueNet::embedded();
        let eval = GpuEvaluator::new_headless(net);
        let mut root = Board::startpos();
        let mut list = MoveList::new();
        generate_legal(&mut root, &mut list);
        let scores = eval.score_root_moves(&root, list.as_slice());
        assert_eq!(scores.len(), 20);
        for s in scores {
            assert!((-1000..=1000).contains(&s), "Unexpected root score {}", s);
        }
    }
}
