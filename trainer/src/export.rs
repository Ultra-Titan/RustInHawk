use crate::{
    eval::nnue::*,
    model::{Model, PARAMS},
    verify::positions,
};
const H: usize = NNUE_HIDDEN_SIZE;
fn largest(scratch: &mut Vec<i32>, rows: impl Iterator<Item = i32>, k: usize) -> i32 {
    scratch.clear();
    scratch.extend(rows.map(i32::abs));
    scratch.select_nth_unstable_by(k, |a, b| b.cmp(a));
    scratch[..k].iter().sum()
}

// A non-king attacks at most eight occupied squares (rook/bishop four,
// pawn two). With m captures the ceiling is 208-4m, even promoting
// every pawn. For m<4 at least 8-2m files had no pawn capture from
// or into them and no pawn lost there: those opposing pawns cannot
// pass each other. Subtract another 12 per such file. Both cases <=192.
fn certify(main: &[i16], bias: &[i16], threat: &[i8]) -> bool {
    let split = NNUE_PSQ_FEATURES * H;
    let mut scratch = Vec::with_capacity(NNUE_THREAT_FEATURES);
    let (bound, lane) = (0..H)
        .map(|h| {
            let psq = main[..split]
                .chunks_exact(768 * H)
                .map(|b| {
                    largest(
                        &mut scratch,
                        b[h..].iter().step_by(H).map(|&v| v as i32),
                        32,
                    )
                })
                .max()
                .unwrap();
            let pp = largest(
                &mut scratch,
                main[split + h..].iter().step_by(H).map(|&v| v as i32),
                120,
            );
            let edges = largest(
                &mut scratch,
                threat[h..].iter().step_by(H).map(|&v| v as i32),
                192,
            );
            (psq + pp + edges + (bias[h] as i32).abs(), h)
        })
        .max()
        .unwrap();
    let mut empirical = 0;
    let mut peak = [i32::MIN; H];
    let reference = NnueNet::embedded();
    for b in positions() {
        for ids in dump_active_features(&b, &reference) {
            let mut acc = [0i32; H];
            for (a, &v) in acc.iter_mut().zip(bias) {
                *a = v as i32;
            }
            for i in ids
                .psq
                .into_iter()
                .chain(ids.pp.into_iter().map(|i| NNUE_PSQ_FEATURES + i))
            {
                for (a, &v) in acc.iter_mut().zip(&main[i * H..]) {
                    *a += v as i32;
                }
            }
            for i in ids.threats {
                for (a, &v) in acc.iter_mut().zip(&threat[i * H..]) {
                    *a += v as i32;
                }
            }
            for (p, a) in peak.iter_mut().zip(acc) {
                *p = (*p).max(a);
                empirical = empirical.max(a.abs());
            }
        }
    }
    let ok = bound <= 32767 && empirical <= 32767;
    println!("lane={lane} bound={bound} headroom={} empirical_max={empirical} inactive_FT={:.2}% certified={ok}",32767-bound,100.*peak.iter().filter(|&&x|x<=0).count() as f32/H as f32);
    if !ok {
        eprintln!("WARNING: refusing i16 certification (lane {lane}, bound {bound}, empirical {empirical})");
    }
    ok
}
fn q16(x: f32) -> i16 {
    x.round().clamp(-32767., 32767.) as i16
}
fn q8(x: f32) -> i8 {
    x.round().clamp(-127., 127.) as i8
}
pub fn export_ttnn_v3(model: &Model) -> Result<Vec<u8>, String> {
    let mut tensors = Vec::new();
    for (id, o, i, ..) in PARAMS {
        let w = model
            .opt
            .graph
            .get_weights(id)
            .get_dense_vals()
            .map_err(|e| format!("{e:?}"))?;
        if w.len() != o * i || !w.iter().all(|x| x.is_finite()) {
            return Err(format!("invalid tensor {id}"));
        }
        println!(
            "{id} max_abs={:.6}",
            w.iter().map(|x| x.abs()).fold(0f32, f32::max)
        );
        tensors.push(w);
    }
    let [m, f, t, a, w2, b2, w3, b3, wo, bo] = tensors.as_slice() else {
        unreachable!()
    };
    let main: Vec<_> = m
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            q16((v + if i < NNUE_PSQ_FEATURES * H {
                f[i % (768 * H)]
            } else {
                0.
            }) * 255.)
        })
        .collect();
    let bias: Vec<_> = a.iter().map(|x| q16(x * 255.)).collect();
    let threat: Vec<_> = t.iter().map(|x| q8(x * 255.)).collect();
    let flags = if certify(&main, &bias, &threat) {
        TTNN_FLAGS
    } else {
        TTNN_FLAG_MIRROR
    };
    let mut bytes = header(flags);
    bytes.reserve_exact(TTNN_V3_FILE_SIZE - bytes.len());
    for v in main.iter().chain(&bias) {
        bytes.extend(v.to_le_bytes());
    }
    bytes.extend(threat.iter().map(|&v| v as u8));
    // Bullet's column-major matrix has 8*O rows, one column per input.
    for b in 0..8 {
        for (w, bias, o) in [(w2, b2, L2), (w3, b3, L3)] {
            for col in w.chunks_exact(8 * o) {
                bytes.extend(col[b * o..(b + 1) * o].iter().map(|v| q8(v * 64.) as u8));
            }
            for v in &bias[b * o..(b + 1) * o] {
                bytes.extend(((v * 8128. + 32.).round() as i32).to_le_bytes());
            }
        }
        for v in wo[b..].iter().step_by(8) {
            bytes.extend(q16(v * 128.).to_le_bytes());
        }
        bytes.extend(((bo[b] * OUT_SCALE as f32).round() as i32).to_le_bytes());
    }
    NnueNet::load_from_bytes(&bytes, "export check".into())?;
    Ok(bytes)
}
