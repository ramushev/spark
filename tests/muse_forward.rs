//! Muse Glimmer (`muse-glimmer`) on a tiny synthetic GGUF: the forward against a plain f64 reference written from
//! llama.cpp `src/models/muse-glimmer.cpp` (whole sequence, no cache), and every way of feeding the same tokens
//! (chunks, single tokens, after a rewind) against each other. `SPARK_MUSE_MODEL` adds a real file.
use spark::{
    gguf::Gguf,
    model::{Model, State},
    muse::forward::MuseModel,
    tokenizer::Tokenizer,
};
use std::collections::HashMap;

const LAYERS: usize = 4;
const EMBD: usize = 32;
const FF: usize = 48;
const HEADS: usize = 4;
const KV: usize = 2;
const HD: usize = 8;
const VOCAB: usize = 40;
const WINDOW: usize = 5;
const EPS: f64 = 1e-5;
const BASE: f64 = 500000.0;
const SCALE: f64 = 0.75;
const CAP: f64 = 2.0;

type Weights = HashMap<String, Vec<f32>>;

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

/// Writes the model and returns its weights.
fn build(path: &std::path::Path) -> Weights {
    let (mut kv, mut n_kv) = (vec![], 0u64);
    let mut key = |k: &str, ty: u32, v: &[u8]| {
        put_str(&mut kv, k);
        kv.extend(ty.to_le_bytes());
        kv.extend(v);
        n_kv += 1;
    };
    let mut arch = vec![];
    put_str(&mut arch, "muse-glimmer");
    key("general.architecture", 8, &arch);
    for (k, v) in [
        ("block_count", LAYERS),
        ("context_length", 128),
        ("embedding_length", EMBD),
        ("feed_forward_length", FF),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV),
        ("attention.key_length", HD),
        ("attention.value_length", HD),
        ("attention.sliding_window", WINDOW),
    ] {
        key(&format!("muse-glimmer.{k}"), 4, &(v as u32).to_le_bytes());
    }
    for (k, v) in [
        ("attention.layer_norm_rms_epsilon", EPS),
        ("rope.freq_base", BASE),
        ("logit_scale", SCALE),
        ("final_logit_softcapping", CAP),
    ] {
        key(&format!("muse-glimmer.{k}"), 6, &(v as f32).to_le_bytes());
    }
    let mut pattern = 7u32.to_le_bytes().to_vec();
    pattern.extend((LAYERS as u64).to_le_bytes());
    pattern.extend([1u8, 1, 1, 0]);
    key("muse-glimmer.attention.sliding_window_pattern", 9, &pattern);

    let mut shapes: Vec<(String, Vec<usize>)> = vec![
        ("token_embd".into(), vec![EMBD, VOCAB]),
        ("output_norm".into(), vec![EMBD]),
        ("output".into(), vec![EMBD, VOCAB]),
    ];
    for il in 0..LAYERS {
        for (n, d) in [
            ("attn_norm", vec![EMBD]),
            ("attn_q", vec![EMBD, HEADS * HD]),
            ("attn_k", vec![EMBD, KV * HD]),
            ("attn_v", vec![EMBD, KV * HD]),
            ("attn_gate", vec![EMBD, HEADS * HD]),
            ("attn_q_norm", vec![HD]),
            ("attn_k_norm", vec![HD]),
            ("attn_output", vec![HEADS * HD, EMBD]),
            ("post_attention_norm", vec![EMBD]),
            ("ffn_norm", vec![EMBD]),
            ("ffn_gate", vec![EMBD, FF]),
            ("ffn_up", vec![EMBD, FF]),
            ("ffn_down", vec![FF, EMBD]),
            ("post_ffw_norm", vec![EMBD]),
        ] {
            shapes.push((format!("blk.{il}.{n}"), d));
        }
    }
    let (mut info, mut data, mut weights) = (vec![], Vec::<u8>::new(), Weights::new());
    let mut seed = 7u32;
    for (name, dims) in &shapes {
        let norm = dims.len() == 1;
        let w: Vec<f32> = (0..dims.iter().product())
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let u = (seed >> 8) as f32 / (1 << 23) as f32 - 1.0;
                if norm { 1.0 + 0.5 * u } else { 0.4 * u }
            })
            .collect();
        data.resize(data.len().next_multiple_of(32), 0);
        put_str(&mut info, &format!("{name}.weight"));
        info.extend((dims.len() as u32).to_le_bytes());
        for &d in dims {
            info.extend((d as u64).to_le_bytes());
        }
        info.extend(0u32.to_le_bytes()); // F32
        info.extend((data.len() as u64).to_le_bytes());
        data.extend(w.iter().flat_map(|x| x.to_le_bytes()));
        weights.insert(name.clone(), w);
    }
    let mut file = b"GGUF".to_vec();
    file.extend(3u32.to_le_bytes());
    file.extend((shapes.len() as u64).to_le_bytes());
    file.extend(n_kv.to_le_bytes());
    file.extend(kv);
    file.extend(info);
    file.resize(file.len().next_multiple_of(32), 0);
    file.extend(data);
    std::fs::write(path, file).unwrap();
    weights
}

fn norm(x: &[f64], w: Option<&[f32]>, eps: f64) -> Vec<f64> {
    let s = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + eps).sqrt();
    (0..x.len())
        .map(|i| x[i] / s * w.map_or(1.0, |w| w[i] as f64))
        .collect()
}

fn mul(w: &[f32], x: &[f64]) -> Vec<f64> {
    w.chunks_exact(x.len())
        .map(|r| r.iter().zip(x).map(|(a, b)| *a as f64 * b).sum())
        .collect()
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// The logits after every token of `toks`.
fn reference(w: &Weights, toks: &[u32]) -> Vec<Vec<f64>> {
    let mut xs: Vec<Vec<f64>> = toks
        .iter()
        .map(|&t| {
            let row = &w["token_embd"][t as usize * EMBD..][..EMBD];
            let row: Vec<f64> = row.iter().map(|&v| v as f64).collect();
            norm(&row, None, EPS)
        })
        .collect();
    for il in 0..LAYERS {
        let t = |n: &str| &w[&format!("blk.{il}.{n}")][..];
        let sliding = il != 3;
        let hs: Vec<Vec<f64>> = xs
            .iter()
            .map(|x| norm(x, Some(t("attn_norm")), EPS))
            .collect();
        // [position][head]: projected, normed and, in a sliding layer, rotated.
        let heads = |proj: &str, nrm: &str| -> Vec<Vec<Vec<f64>>> {
            let one = |pos: usize, h: &[f64]| {
                let mut h = norm(h, Some(t(nrm)), EPS);
                for i in (0..HD).step_by(2).filter(|_| sliding) {
                    let (s, c) = (pos as f64 / BASE.powf(i as f64 / HD as f64)).sin_cos();
                    (h[i], h[i + 1]) = (h[i] * c - h[i + 1] * s, h[i] * s + h[i + 1] * c);
                }
                h
            };
            hs.iter()
                .enumerate()
                .map(|(p, h)| {
                    mul(t(proj), h)
                        .chunks_exact(HD)
                        .map(|h| one(p, h))
                        .collect()
                })
                .collect()
        };
        let (q, k) = (
            heads("attn_q", "attn_q_norm"),
            heads("attn_k", "attn_k_norm"),
        );
        let v: Vec<Vec<f64>> = hs.iter().map(|h| mul(t("attn_v"), h)).collect();
        for p in 0..xs.len() {
            let mut out: Vec<f64> = vec![];
            let seen: Vec<usize> = (0..=p).filter(|s| !sliding || p - s < WINDOW).collect();
            for (h, qh) in q[p].iter().enumerate() {
                let g = h * KV / HEADS;
                let score = |s: usize| {
                    let dot: f64 = qh.iter().zip(&k[s][g]).map(|(a, b)| a * b).sum();
                    (dot / (HD as f64).sqrt()).exp()
                };
                let e: Vec<f64> = seen.iter().map(|&s| score(s)).collect();
                let z: f64 = e.iter().sum();
                for i in 0..HD {
                    let mix = seen.iter().zip(&e).map(|(&s, e)| e / z * v[s][g * HD + i]);
                    out.push(mix.sum());
                }
            }
            for (o, g) in out.iter_mut().zip(mul(t("attn_gate"), &hs[p])) {
                *o *= sigmoid(g);
            }
            let a = mul(t("attn_output"), &out);
            let a = norm(&a, Some(t("post_attention_norm")), 1e-8);
            let x: Vec<f64> = xs[p].iter().zip(a).map(|(x, a)| x + a).collect();
            let h = norm(&x, Some(t("ffn_norm")), EPS);
            let act: Vec<f64> = mul(t("ffn_gate"), &h)
                .iter()
                .zip(mul(t("ffn_up"), &h))
                .map(|(g, u)| g * sigmoid(*g) * u)
                .collect();
            let f = norm(&mul(t("ffn_down"), &act), Some(t("post_ffw_norm")), 1e-8);
            xs[p] = x.iter().zip(f).map(|(x, f)| x + f).collect();
        }
    }
    xs.iter()
        .map(|x| {
            mul(&w["output"], &norm(x, Some(&w["output_norm"]), EPS))
                .iter()
                .map(|l| CAP * (l * SCALE / CAP).tanh())
                .collect()
        })
        .collect()
}

#[track_caller]
fn close(got: &[f32], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let worst = got
        .iter()
        .zip(want)
        .map(|(a, b)| (*a as f64 - b).abs())
        .fold(0.0, f64::max);
    // K and V are kept as f16.
    assert!(worst < 5e-3, "{what}: off by {worst}");
}

#[test]
fn forward_matches_the_reference_however_it_is_fed() {
    let dir = std::env::temp_dir().join(format!("spark_muse_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.gguf");
    let w = build(&path);
    let toks: Vec<u32> = (0..60)
        .map(|i| (i * 17 + i * i / 5) % VOCAB as u32)
        .collect();
    let want = reference(&w, &toks);
    let g = Gguf::open(&path).unwrap();
    let mut m = MuseModel::new(&g).unwrap();
    assert_eq!(m.cfg.swa, [true, true, true, false]);

    // Longer than four windows, so the sliding layers drop old rows on the way.
    for (i, &t) in toks.iter().enumerate() {
        close(&m.step(t), &want[i], &format!("step {i}"));
    }
    for chunk in [2, 7, 60] {
        m.reset();
        let got = m.prefill_by(&toks, chunk);
        close(&got, &want[59], &format!("chunks of {chunk}"));
    }
    // Another continuation of a cached prompt: near its end, and before the rows that are left.
    for (keep, cached) in [(56, 56), (20, 0)] {
        m.reset();
        m.prefill_by(&toks, 7);
        let mut other = toks[..keep].to_vec();
        // A token that differs from the cached one, so the shared prefix ends at `keep`.
        other.extend([(toks[keep] + 1) % VOCAB as u32, 1, 4]);
        assert_eq!(m.reuse(&other), cached);
        let got = m.prefill_by(&other[cached..], 7);
        let want = reference(&w, &other);
        close(&got, want.last().unwrap(), &format!("rewind to {keep}"));
        assert_eq!(m.toks, other);
    }
    // The same prompt again still has a token to feed.
    let again = m.toks.clone();
    assert_eq!(m.reuse(&again), again.len() - 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The main engine's view of the file, which the GPU runs: gate rows beside the query rows, RoPE pairs in its order,
/// the norms around each block, the logit scale and cap.
#[test]
fn the_main_engine_reads_the_same_model() {
    let dir = std::env::temp_dir().join(format!("spark_muse_main_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.gguf");
    let w = build(&path);
    let toks: Vec<u32> = (0..30).map(|i| (i * 13 + 5) % VOCAB as u32).collect();
    let want = reference(&w, &toks);
    let g = Gguf::open(&path).unwrap();
    let mut m = Model::load(&g).unwrap();
    assert!(m.cfg.sandwich && m.cfg.q_gate);
    assert_eq!(m.cfg.swa, [true, true, true, false]);
    assert_eq!(m.cfg.rope_layer, m.cfg.swa);
    let cfg = m.cfg.clone();
    m.w.repack_all(&cfg).unwrap();
    let mut st = State::new(&cfg);
    for (i, &t) in toks.iter().enumerate() {
        close(&m.step(&mut st, t), &want[i], &format!("step {i}"));
    }
    let mut st = State::new(&cfg);
    let got = m.prefill(&mut st, &toks, &mut |_| ());
    close(&got, &want[29], "prefill");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn real_model_continues_a_fact() {
    let Ok(path) = std::env::var("SPARK_MUSE_MODEL") else {
        eprintln!("SPARK_MUSE_MODEL is not set, skipping");
        return;
    };
    let g = Gguf::open(std::path::Path::new(&path)).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut m = MuseModel::new(&g).unwrap();
    let ids = tok
        .encode_special("The capital of France is", true)
        .unwrap();
    let next = spark::ops::argmax(&m.prefill(&ids)) as u32;
    assert_eq!(tok.decode(&[next]).unwrap().trim(), "Paris");
}
