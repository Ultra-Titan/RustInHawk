use crate::{
    eval::nnue::NnueNet,
    export::export_ttnn_v3,
    inputs::convert,
    model::{Model, PARAMS},
    verify::{parity, positions},
};

#[test]
fn parity_training_resume_and_refusal() {
    parity();
    let mut m = Model::new(2.6);
    let mut data: Vec<_> = positions().iter().map(convert).collect();
    for d in &mut data {
        d.score = 350;
        d.result = 2;
    }
    m.feed(&data, 0.25);
    // Force actual clipping on both sides, even for rows with zero gradient.
    for id in ["l0_threat", "l2", "l3"] {
        let t = m.opt.graph.get_weights(id);
        let mut w = t.get_dense_vals().unwrap();
        w[..2].copy_from_slice(&[2.5, -2.5]);
        t.dense_mut().load_from_slice(None, &w).unwrap();
    }
    let mut losses = vec![];
    for _ in 0..4 {
        losses.push(m.step(0.001, data.len()));
        for (id, _, _, _, clip, _) in PARAMS {
            let w = m.opt.graph.get_weights(id).get_dense_vals().unwrap();
            assert!(w.iter().all(|v| v.is_finite() && v.abs() <= clip), "{id}");
        }
    }
    println!("losses: {losses:?}");
    assert!(losses[3] < losses[0]);
    let dir = std::env::temp_dir().join(format!(
        "ttnn3-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.to_str().unwrap();
    m.opt.write_to_checkpoint(path).unwrap();
    m.feed(&data, 0.25);
    let next = m.step(0.001, data.len());
    let expected = PARAMS.map(|(id, ..)| m.opt.graph.get_weights(id).get_dense_vals().unwrap());
    drop(m);
    let mut m = Model::new(2.6);
    m.opt.load_from_checkpoint(path).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    m.feed(&data, 0.25);
    assert_eq!(next, m.step(0.001, data.len()));
    for ((id, ..), w) in PARAMS.into_iter().zip(expected) {
        let got = m.opt.graph.get_weights(id).get_dense_vals().unwrap();
        assert!(
            got.iter().zip(w).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{id}"
        );
    }
    let bytes = export_ttnn_v3(&m).unwrap();
    assert_eq!(bytes.len(), 46_787_776);
    let t = m.opt.graph.get_weights("l0_main");
    let mut w = t.get_dense_vals().unwrap();
    for v in w.iter_mut().step_by(512) {
        *v = 200.;
    }
    t.dense_mut().load_from_slice(None, &w).unwrap();
    let bytes = export_ttnn_v3(&m).unwrap();
    assert_eq!(
        NnueNet::load_from_bytes(&bytes, "giant".into())
            .unwrap()
            .flags(),
        1
    );
}
