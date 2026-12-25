//! Muse Glimmer on the main GPU engine: a synthetic Q8_0 model with random weights, whole on the card and split
//! between VRAM and RAM (`dense_split`), against the CPU forward. Skips without a GPU backend.
mod common;
use spark::{
    gguf::Gguf,
    gpu_model::GpuModel,
    model::Model,
    muse::{Lm, forward::MuseModel, gpu::MuseGpu},
    weights::Weights,
};

const LAYERS: usize = 8;
const EMBD: usize = 512;
const FF: usize = 8192;
const HEADS: usize = 4;
const KV: usize = 2;
const HD: usize = 128;
const VOCAB: usize = 256;
const WINDOW: usize = 24;

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

/// `layers` layers with an FFN of `ff`. `f32_gate`: the attention gates are F32 while the queries are Q8_0.
fn build(path: &std::path::Path, layers: usize, ff: usize, f32_gate: bool) {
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
        ("block_count", layers),
        ("context_length", 512),
        ("embedding_length", EMBD),
        ("feed_forward_length", ff),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV),
        ("attention.key_length", HD),
        ("attention.sliding_window", WINDOW),
    ] {
        key(&format!("muse-glimmer.{k}"), 4, &(v as u32).to_le_bytes());
    }
    for (k, v) in [
        ("attention.layer_norm_rms_epsilon", 1e-5f32),
        ("rope.freq_base", 500000.0),
        ("logit_scale", 0.75),
        ("final_logit_softcapping", 20.0),
    ] {
        key(&format!("muse-glimmer.{k}"), 6, &v.to_le_bytes());
    }

    let mut seed = 1u64;
    let mut rnd = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 40) as u8
    };
    let (mut infos, mut data, mut n) = (vec![], Vec::<u8>::new(), 0u64);
    let mut tensor = |name: &str, cols: usize, rows: usize, ty: u32| {
        data.resize(data.len().next_multiple_of(32), 0);
        put_str(&mut infos, name);
        let dims: &[usize] = if rows == 0 { &[cols] } else { &[cols, rows] };
        infos.extend((dims.len() as u32).to_le_bytes());
        dims.iter()
            .for_each(|&d| infos.extend((d as u64).to_le_bytes()));
        infos.extend(ty.to_le_bytes());
        infos.extend((data.len() as u64).to_le_bytes());
        n += 1;
        // Values within 1.7 / sqrt(cols), so that a product with a normed row is about 1.
        let d = 1.7 / (cols as f32).sqrt() / 127.0;
        if rows == 0 {
            // Norm weights around 1, all different: a wrong order of the heads' values shows.
            (0..cols).for_each(|_| data.extend((0.5 + rnd() as f32 / 256.0).to_le_bytes()));
        } else if ty == 0 {
            (0..rows * cols).for_each(|_| data.extend((rnd() as i8 as f32 * d).to_le_bytes()));
        } else {
            for _ in 0..rows * cols / 32 {
                data.extend(half::f16::from_f32(d).to_le_bytes());
                (0..32).for_each(|_| data.push((rnd() as i8).max(-127) as u8));
            }
        }
    };
    const Q8: u32 = 8;
    tensor("token_embd.weight", EMBD, VOCAB, Q8);
    tensor("output.weight", EMBD, VOCAB, Q8);
    tensor("output_norm.weight", EMBD, 0, 0);
    let (qw, kw) = (HEADS * HD, KV * HD);
    for il in 0..layers {
        let mut t = |s: &str, c, r, ty| tensor(&format!("blk.{il}.{s}.weight"), c, r, ty);
        for s in [
            "attn_norm",
            "post_attention_norm",
            "ffn_norm",
            "post_ffw_norm",
        ] {
            t(s, EMBD, 0, 0);
        }
        t("attn_q_norm", HD, 0, 0);
        t("attn_k_norm", HD, 0, 0);
        t("attn_q", EMBD, qw, Q8);
        t("attn_gate", EMBD, qw, if f32_gate { 0 } else { Q8 });
        t("attn_k", EMBD, kw, Q8);
        t("attn_v", EMBD, kw, Q8);
        t("attn_output", qw, EMBD, Q8);
        t("ffn_gate", EMBD, ff, Q8);
        t("ffn_up", EMBD, ff, Q8);
        t("ffn_down", ff, EMBD, Q8);
    }
    let mut file = b"GGUF".to_vec();
    file.extend(3u32.to_le_bytes());
    file.extend(n.to_le_bytes());
    file.extend(n_kv.to_le_bytes());
    file.extend(kv);
    file.extend(infos);
    file.resize(file.len().next_multiple_of(32), 0);
    file.extend(data);
    std::fs::write(path, file).unwrap();
}

/// A temporary folder, removed also when the test fails.
struct Dir(std::path::PathBuf);
impl Dir {
    fn new(name: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("spark_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// |got - want| / |want|. The CPU and the GPU quantize activations differently, so the bits differ; unrelated logits
/// are off by more than 1.
#[track_caller]
fn close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|x| x * x).sum::<f32>().sqrt();
    let off = norm(&mut got.iter().zip(want).map(|(a, b)| a - b)) / norm(&mut want.iter().copied());
    eprintln!("{what}: off by {off:.4}");
    assert!(off < 0.15, "{what}: off by {off}");
}

/// Queries and gates of different types become one Q8_0 matrix whose rows are the file's.
#[test]
fn a_gate_of_another_type_is_packed_too() {
    let dir = Dir::new("muse_mixed");
    let path = dir.0.join("mixed.gguf");
    build(&path, 2, 256, true);
    let g = Gguf::open(&path).unwrap();
    let w = Weights::new(&g).unwrap();
    let c = spark::config::ModelConfig::from_gguf(&g).unwrap();
    let t = w.repacked(&c, 0, "attn_q.weight").unwrap().unwrap();
    let t = t.view();
    assert_eq!(
        (t.ty, t.rows),
        (spark::quant::GgmlType::Q8_0, 2 * HEADS * HD)
    );
    let packed = t.to_f32();
    let (q, gate) = (
        w.layer(0, "attn_q.weight").unwrap().to_f32(),
        w.layer(0, "attn_gate.weight").unwrap().to_f32(),
    );
    let row = |m: &[f32], r: usize| m[r * EMBD..(r + 1) * EMBD].to_vec();
    let same = |a: Vec<f32>, b: Vec<f32>| a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-3);
    for h in 0..HEADS {
        let at = 2 * h * HD;
        // The first pair of a head: neighbours in the file, half a head apart here.
        assert!(same(row(&packed, at), row(&q, h * HD)));
        assert!(same(row(&packed, at + HD / 2), row(&q, h * HD + 1)));
        assert!(same(row(&packed, at + 1), row(&q, h * HD + 2)));
        assert!(same(row(&packed, at + HD + 3), row(&gate, h * HD + 3)));
    }
}

#[test]
fn gpu_matches_the_cpu_whole_and_split() {
    if common::backends().is_empty() {
        return eprintln!("SKIP: no GPU backend");
    }
    let _gpu = common::gpu_lock();
    let dir = Dir::new("muse_gpu");
    let path = dir.0.join("model.gguf");
    build(&path, LAYERS, FF, false);
    let g = Gguf::open(&path).unwrap();
    // Past the sliding window, in a prompt chunk and a rest, then single tokens.
    let toks: Vec<u32> = (0..90)
        .map(|i| (i * 37 + i * i / 3) % VOCAB as u32)
        .collect();
    let (prompt, reply) = toks.split_at(80);
    let mut cpu = MuseModel::new(&g).unwrap();
    let mut want = vec![cpu.prefill(prompt)];
    want.extend(reply.iter().map(|&t| cpu.step(t)));
    let mut other = toks[..50].to_vec();
    other.extend([(toks[50] + 1) % VOCAB as u32, 3, 9]);
    cpu.reset();
    let want_other = cpu.prefill(&other);

    let m = Model::load(&g).unwrap();
    // The FFNs take about 102 MiB. A budget under that forces the split; it also holds 64 MB of slack.
    for budget in [None, Some("96")] {
        for (bk, gpu) in common::backends() {
            // SAFETY: the GPU tests of this file run one at a time (`gpu_lock`), and no other reads the variable.
            if let Some(b) = budget {
                unsafe { std::env::set_var("SPARK_DENSE_GPU_MB", b) };
            }
            let gm = GpuModel::load(&m, gpu, 512, 32, 256 << 20, 0);
            unsafe { std::env::remove_var("SPARK_DENSE_GPU_MB") };
            let what = format!("{bk}, {}", if budget.is_some() { "split" } else { "whole" });
            let mut lm = MuseGpu::new(Box::new(gm.unwrap()), 512);
            close(
                &lm.prefill(prompt).unwrap(),
                &want[0],
                &format!("{what}: prompt"),
            );
            for (i, &t) in reply.iter().enumerate() {
                close(
                    &lm.step(t).unwrap(),
                    &want[i + 1],
                    &format!("{what}: token {i}"),
                );
            }
            // Another continuation goes on from the shared tokens.
            assert_eq!(lm.reuse(&other).unwrap(), 50);
            let got = lm.prefill(&other[50..]).unwrap();
            close(&got, &want_other, &format!("{what}: rewind"));
            // Token by token from the start.
            lm.reset().unwrap();
            let mut got = vec![];
            for &t in prompt {
                got = lm.step(t).unwrap();
            }
            close(&got, &want[0], &format!("{what}: steps"));
        }
    }
}
