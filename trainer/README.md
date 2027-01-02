# ttnn-trainer for RustInHawk 2.0.0

Trains and exports RustInHawk's custom binary NNUE weight format (`TTNN v3`,
Layout 4: 16-bucket PSQ + 1,488 pawn-pair + 63,688 directed-threat inputs,
512 lanes per perspective, pairwise activation, and 8 material-dependent
`512 -> 16 -> 32 -> 1` heads).

Run from this directory in a full RustInHawk checkout. This independent Cargo
project imports the engine's chess and eval modules by path. The engine has no
dependency on Bullet. [Cargo.toml](Cargo.toml) pins `bullet_lib` to
`e37db79ee3ee54be2a2f310004b1b82f3b60c0ca`. Use stable Rust and the
committed lockfile. The default feature is `cpu`.

```sh
cargo test --release --locked
cargo run --release --locked -- --verify-parity
```

[Parity verification](src/verify.rs) builds a fresh model, runs Bullet on 24
positions and reloads its quantized export. It checks both perspectives
against `dump_active_features`, covers all eight material buckets, requires
flags 3 for the test model and checks that each prediction differs by at
most 15 cp after applying the engine's 65% calibration. It prints maximum
and mean absolute error. This needs no dataset and does not evaluate the
playing strength of SB200. The CPU backend
uses separate per-perspective gradient reductions to make fresh-graph CPU
continuation deterministic. Allow several GiB of RAM and at least 1 GiB of
scratch disk for tests. CUDA uses shared weights and parallel accumulation.

## Model and data flow

[inputs.rs](src/inputs.rs) takes Bullet's mover-relative board and emits three
sparse groups per perspective using the [engine's indices](../src/eval/features.rs).
The seventh input selects `min(7, (pieces - 2) / 4)` with integer division.

| Input | Rows × lanes | Training contribution |
| --- | ---: | --- |
| `l0_main` | 13,776 × 512 | 12,288 bucketed piece-square rows followed by 1,488 unordered pawn pairs |
| `l0_fact` | 768 × 512 | The same mirrored piece-square ID modulo 768, shared by every bucket |
| `l0_threat` | 63,688 × 512 | Attacks and defenses between occupied squares, excluding king endpoints |

[model.rs](src/model.rs) adds these projections to a common bias, clips to
[0, 1] and multiplies corresponding lanes of the two halves. Concatenating
the mover's 256 products before the opponent's gives 512 inputs. Each
dense layer selects the same material bucket. The two hidden layers clip
their outputs and the last layer is linear. AdamW applies tensor-specific
bounds and decay. The shared factorizer and biases have zero decay.

## Kaggle T4

Enable a GPU and internet for the first Cargo build. Use a CUDA toolkit with
nvcc on PATH, matching NVRTC and cuBLAS libraries available to the process,
and a compatible driver. Adjust the two dataset mount paths as needed.

```sh
nvidia-smi --query-gpu=name,compute_cap --format=csv
nvcc --version
cargo build --release --locked --no-default-features --features cuda
CUDA_VISIBLE_DEVICES=0 ./target/release/ttnn-trainer --verify-parity
CUDA_VISIBLE_DEVICES=0 \
DATA_PATHS=/kaggle/input/test80-2024-05-may/may.binpack,/kaggle/input/test80-2024-06-jun/jun.binpack \
OUT_DIR=/kaggle/working/stage1 ./target/release/ttnn-trainer
```

T4 reports compute capability 7.5 (sm_75). The pinned Bullet CUDA backend
uses cudarc with CUDA version detection and runtime NVRTC PTX compilation.
The driver JIT targets the visible device. This backend does not read a CUDA architecture environment variable.
The CPU and CUDA features should be used separately.

## Configuration

| Variable | Default | Meaning |
|---|---:|---|
| DATA_PATHS | required | Comma-separated Stockfish-format binpacks, concatenated and cycled |
| OUT_DIR | runs | Use a fresh directory for each stage |
| START_SB / SUPERBATCHES | 1 / 200 | First and last SB inclusive, on the full schedule |
| BATCH_SIZE / BPS | 16384 / 6104 | Positions per batch and batches per SB |
| INITIAL_LR / FINAL_LR | 0.001 / 0.00001 | Cosine endpoints after warmup |
| WARMUP_SB | 3 | Linear 10% to 100% of initial LR, 0 disables |
| START_WDL / END_WDL | 0 / 0.25 | Linear game-result fraction |
| LOSS_POWER | 2.6 | Absolute probability error exponent, must exceed 1 |
| MAX_SCORE / SKIP_PROB | 10000 / 0.25 | Exclusive absolute score limit and random discard fraction |
| THREADS / BUFFER_MB | 4 / 1024 | Loader and feature preparation threads, Bullet shuffle memory parameter |
| VAL_PATH | built-in probes | Optional fixed monitor text file, one FEN per line. Reports float cp at saves |
| SAVE_RATE | 10 | Save every N SB and at the final SB |
| RESUME | unset | Raw checkpoint directory containing weights, momentum and velocity |

SfBinpackLoader delegates selection to our predicate. It skips plies below 16,
score 32002, extremes, positions in check, captures, EP and promotions.
Provide data with surviving records, since Bullet cycles even if all are filtered.
Bullet normalises scores and results to the mover. The trainer computes
`target = w * result + (1 - w) * sigmoid(cp / 400)`, with result 0, 0.5 or 1.
The loss is `abs(sigmoid(output) - target) ^ LOSS_POWER`. At the default
end point, game outcomes contribute 25%. The FEN monitor prints raw
`output * 400` at saves, before integer quantization and engine calibration.
It supplies no labelled loss.

Copy both the raw checkpoint directory and the sibling .nnue to persistent
storage before the session ends. Budget about 530 MB per save. To continue
after SB 110, set `RESUME` to the directory ending in `ttnn3_sb0110`
and `START_SB=111`. Keep `SUPERBATCHES=200` and the original schedule
parameters. [train.rs](src/train.rs) computes both schedules from the global
superbatch number. Existing checkpoint names are protected against overwrite.
For fine-tuning, set START_SB=1, a new OUT_DIR,
and new LR and WDL endpoints. Resume restores AdamW state. Streaming restarts
with a new shuffle and CUDA reductions can vary in their last bits.

## Export

[export.rs](src/export.rs) folds the shared 768-row factorizer into each
of the 16 PSQ buckets before rounding. PSQ, pawn pairs and the bias use
`i16` at scale 255. Threats use `i8` at the same scale. Dense hidden weights
use `i8` at scale 64 and biases use `round(b * 8128 + 32)`. The final
bias uses `round(b * 16256)`. Bullet stores each dense input column as eight
consecutive groups of outputs. Export selects each group in input order
and uses i16 output weights at scale 128. The engine constructs
the header and reloads every 46,787,776-byte file before publication.
Certification uses per-lane top magnitudes (32 PSQ within a single bucket,
120 pawn pairs, 192 directed contacts) plus bias and checks observed integer
accumulators on the built-in probes. Flags 3 indicate mirroring and an
exporter certificate. Flags 1 indicate mirroring alone. Both load through the
same independent engine check, which budgets up to 256 directed contacts.
If needed, the engine validates active rows and falls back to exact i32 sums.
Inactive FT measures the
fraction of lanes never positive on either perspective of the probe suite.
