use serde::Deserialize;
use serde_json::{json, Value};
#[derive(Clone, Deserialize)]
pub struct Test {
    pub enabled: bool,
    pub paired: bool,
    pub elo0: f64,
    pub elo1: f64,
    pub alpha: f64,
    pub beta: f64,
}
// Constrained multinomial likelihood at a logistic Elo hypothesis.
// Solve sum p_i (x_i-m)/(1+lambda*(x_i-m))=0 by bisection.
fn likelihood(n: &[u32], elo: f64) -> f64 {
    let m = 1. / (1. + 10f64.powf(-elo / 400.));
    let d = |i: usize| i as f64 / (n.len() - 1) as f64 - m;
    let (mut l, mut r) = (-1. / (1. - m), 1. / m);
    for _ in 0..60 {
        let x = (l + r) / 2.;
        let f = n
            .iter()
            .enumerate()
            .map(|(i, &v)| (v as f64 + 1e-6) * d(i) / (1. + x * d(i)))
            .sum::<f64>();
        if f > 0. {
            l = x
        } else {
            r = x
        }
    }
    n.iter()
        .enumerate()
        .filter(|(_, v)| **v > 0)
        .map(|(i, &v)| -(v as f64) * (1. + (l + r) / 2. * d(i)).ln())
        .sum()
}
pub fn stats(n: &[u32], s: &Test) -> Value {
    let total = n.iter().sum::<u32>() as f64;
    let score = |i: usize| i as f64 / (n.len() - 1) as f64;
    let p = if total == 0. {
        0.5
    } else {
        n.iter()
            .enumerate()
            .map(|(i, &v)| v as f64 * score(i))
            .sum::<f64>()
            / total
    };
    let se = (n
        .iter()
        .enumerate()
        .map(|(i, &v)| v as f64 * (score(i) - p).powi(2))
        .sum::<f64>()
        / (total * (total - 1.)).max(1.))
    .sqrt();
    let logistic = |p: f64| {
        let q = p.clamp(1e-6, 0.999999);
        400. * (q / (1. - q)).log10()
    };
    let z = (p - 0.5) / se.max(1e-12);
    let t = 1. / (1. + 0.2316419 * z.abs());
    let tail = (-z * z / 2.).exp() / std::f64::consts::TAU.sqrt()
        * t
        * (0.31938153
            + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    let llr = likelihood(n, s.elo1) - likelihood(n, s.elo0);
    let lo = (s.beta / (1. - s.alpha)).ln();
    let hi = ((1. - s.beta) / s.alpha).ln();
    let decisive = if s.enabled && llr >= hi {
        "H1"
    } else if s.enabled && llr <= lo {
        "H0"
    } else {
        ""
    };
    json!({"counts":n,"llr":llr,"lo":lo,"hi":hi,"decision":decisive,"elo":if p>0.&&p<1.{Some(logistic(p))}else{None},"error":if se>0.{Some((logistic(p+1.96*se)-logistic(p-1.96*se))/2.)}else{None},"los":if se==0.{None}else{Some(if z<0.{tail}else{1.-tail})}})
}
#[test]
fn symmetry() {
    let t = Test {
        enabled: true,
        paired: true,
        elo0: -10.,
        elo1: 10.,
        alpha: 0.05,
        beta: 0.05,
    };
    for n in [&[10, 20, 10][..], &[3, 4, 7, 4, 3]] {
        let x = stats(n, &t);
        assert_eq!(x["elo"], 0.);
        assert!(x["llr"].as_f64().unwrap().abs() < 1e-8);
        assert!((x["los"].as_f64().unwrap() - 0.5).abs() < 1e-6);
    }
    let x = stats(&[100, 0, 900], &t);
    assert_eq!(x["decision"], "H1");
    assert!((x["elo"].as_f64().unwrap() - 381.697).abs() < 0.01);
}
