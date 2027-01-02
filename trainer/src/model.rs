use crate::{chess::bitboard::SplitMix64, inputs::*};
use bullet_lib::{
    acyclib::graph::Graph,
    nn::{
        optimiser::{AdamWOptimiser, AdamWParams, Optimiser},
        BackendMarker, ExecutionContext as Device, InitSettings, NetworkBuilder, Node, Shape,
    },
};
pub type Opt = Optimiser<Device, Graph<Device>, AdamWOptimiser>;
pub struct Model {
    pub opt: Opt,
    output: Node,
    sparse: [Vec<i32>; 7],
    targets: Vec<f32>,
    pub threads: usize,
}
// name, outputs, inputs, initial half-width, clip, decay
pub const PARAMS: [(&str, usize, usize, f32, f32, f32); 10] = [
    ("l0_main", 512, WIDTH[0], 0.012, 1.98, 0.01),
    ("l0_fact", 512, 768, 0.03, 1.98, 0.),
    ("l0_threat", 512, WIDTH[2], 0.01, 127. / 255., 0.01),
    ("l0_bias", 512, 1, 0., f32::MAX, 0.),
    ("l2", 128, 512, 0.075, 127. / 64., 0.01),
    ("b2", 128, 1, 0.04, f32::MAX, 0.),
    ("l3", 256, 16, 0.4, 127. / 64., 0.01),
    ("b3", 256, 1, 0.04, f32::MAX, 0.),
    ("out", 8, 32, 0.4, 16., 0.005),
    ("bo", 8, 1, 0.1, f32::MAX, 0.),
];
impl Model {
    pub fn new(power: f32) -> Self {
        let b = NetworkBuilder::<BackendMarker>::default();
        let [main, fact, threat, bias, w2, b2, w3, b3, wo, bo] = PARAMS
            .map(|(name, o, i, ..)| b.new_weights(name, Shape::new(o, i), InitSettings::Zeroed));
        let [us, them] = [0, 3].map(|base| {
            // Reduce each POV separately before combining its gradients. Bullet topologically
            // sorts independent branches using a HashSet. CPU copies isolate the two
            // sums, so a freshly built graph resumes bit-exactly in either order.
            // CUDA uses shared buffers directly (parallel atomic sums).
            #[cfg(feature = "cpu")]
            let [main, bias, fact, threat] = [main, bias, fact, threat].map(|w| w.copy());
            let [x, y, z] = [0, 1, 2]
                .map(|i| b.new_sparse_input(IDS[base + i], Shape::new(WIDTH[i], 1), NNZ[i]));
            (main.matmul(x) + bias + fact.matmul(y) + threat.matmul(z))
                .crelu()
                .pairwise_mul()
        });
        let k = b.new_sparse_input("bucket", Shape::new(8, 1), 1);
        let target = b.new_dense_input("target", Shape::new(1, 1));
        let y = (w2.matmul(us.concat(them)) + b2).select(k).crelu();
        let z = (w3.matmul(y) + b3).select(k).crelu();
        let out = (wo.matmul(z) + bo).select(k);
        let output = out.node();
        out.sigmoid().power_error(target, power);
        let mut opt = Opt::new(b.build(Device::default()), AdamWParams::default()).unwrap();
        let mut rng = SplitMix64::new(20261222);
        for (name, o, i, amp, clip, decay) in PARAMS {
            opt.set_params_for_weight(
                name,
                AdamWParams {
                    decay,
                    min_weight: -clip,
                    max_weight: clip,
                    ..Default::default()
                },
            );
            let values: Vec<_> = (0..o * i)
                .map(|_| {
                    if name == "l0_bias" {
                        0.08
                    } else {
                        (rng.next_u64() as i32 as f32 / i32::MAX as f32) * amp
                    }
                })
                .collect();
            opt.graph
                .get_weights(name)
                .dense_mut()
                .load_from_slice(None, &values)
                .unwrap();
        }
        Self {
            opt,
            output,
            sparse: Default::default(),
            targets: Vec::new(),
            threads: 1,
        }
    }
    pub fn feed(&mut self, data: &[ChessBoard], w: f32) {
        let n = data.len();
        let strides = [NNZ[0], NNZ[1], NNZ[2], NNZ[0], NNZ[1], NNZ[2], 1];
        let x = &mut self.sparse;
        for (buf, stride) in x.iter_mut().zip(strides) {
            buf.resize(n * stride, -1);
        }
        self.targets.resize(n, 0.);
        let chunk = n.div_ceil(self.threads);
        std::thread::scope(|scope| {
            let mut rest = x.each_mut().map(Vec::as_mut_slice);
            for (items, targets) in data.chunks(chunk).zip(self.targets.chunks_mut(chunk)) {
                let mut rows = std::array::from_fn::<_, 7, _>(|g| {
                    let (part, next) =
                        std::mem::take(&mut rest[g]).split_at_mut(items.len() * strides[g]);
                    rest[g] = next;
                    part
                });
                let mut prepare = move || {
                    for (i, &b) in items.iter().enumerate() {
                        let mut counts = [0; 7];
                        extract(b, |g, id| {
                            assert!(
                                counts[g] < strides[g]
                                    && id < if g == 6 { 8 } else { WIDTH[g % 3] }
                            );
                            rows[g][i * strides[g] + counts[g]] = id as i32;
                            counts[g] += 1;
                        });
                        for g in 0..6 {
                            rows[g][i * strides[g] + counts[g]..(i + 1) * strides[g]].fill(-1);
                        }
                        let score = 1. / (1. + (-(b.score as f32) / 400.).exp());
                        targets[i] = w * (b.result as f32 / 2.) + (1. - w) * score;
                    }
                };
                if items.len() == n {
                    prepare();
                } else {
                    scope.spawn(prepare);
                }
            }
        });
        for (i, id) in IDS.iter().enumerate() {
            // SAFETY: checked width and stride above, with -1 padding for inactive entries.
            unsafe {
                self.opt
                    .graph
                    .get_input(id)
                    .sparse_mut()
                    .load_from_slice(strides[i], Some(n), &x[i])
                    .unwrap();
            }
        }
        self.opt
            .graph
            .get_input("target")
            .dense_mut()
            .load_from_slice(Some(n), &self.targets)
            .unwrap();
    }
    pub fn predict(&mut self) -> Vec<f32> {
        self.opt.graph.forward().unwrap();
        self.opt
            .graph
            .get_node_values(self.output)
            .get_dense_vals()
            .unwrap()
    }
    pub fn step(&mut self, lr: f32, n: usize) -> f32 {
        let g = &mut self.opt.graph;
        g.zero_grads().unwrap();
        let loss = g.forward().unwrap() / n as f32;
        assert!(loss.is_finite());
        g.backward().unwrap();
        self.opt.update(1. / n as f32, lr).unwrap();
        loss
    }
}
