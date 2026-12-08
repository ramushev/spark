//! The dense FFN split between VRAM and RAM (`dense_split`). The CPU tests need no model or GPU; the GPU tests load
//! the dense GGUF in `SPARK_DENSE_MODEL` (a Qwen3.5 2B or 9B is enough) and skip without it.
mod common;
use spark::{
    cpu_moe,
    dense_split::{self, DenseCpu},
    gguf::Gguf,
    gpu_model::GpuModel,
    model::Model,
    ops,
    quant::GgmlType,
    tokenizer::Tokenizer,
    weights::Tensor,
};

/// Deterministic values in -1..1.
fn vals(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32 * 0.754_877_7 + seed).fract() - 0.5) * 2.0)
        .collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Q8_0 blocks of `v` (a multiple of 32 values): an f16 scale, then 32 int8 values. Returns the bytes and the values
/// they hold.
fn q8_0(v: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let (mut b, mut back) = (vec![], vec![]);
    for blk in v.chunks_exact(32) {
        let amax = blk.iter().fold(0f32, |a, &x| a.max(x.abs()));
        let d = half::f16::from_f32(amax / 127.0);
        let df = d.to_f32();
        b.extend_from_slice(&d.to_le_bytes());
        for &x in blk {
            let q = if df > 0.0 {
                (x / df).round().clamp(-127.0, 127.0) as i8
            } else {
                0
            };
            b.push(q as u8);
            back.push(q as f32 * df);
        }
    }
    (b, back)
}

/// down · (silu(gate h) ⊙ up h) over inner rows `r0..r1`, in f32 from row-major weights.
fn ffn_ref(
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    h: &[f32],
    ne: usize,
    nf: usize,
    r0: usize,
    r1: usize,
) -> Vec<f32> {
    let dot = |w: &[f32], x: &[f32]| w.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
    let a: Vec<f32> = (r0..r1)
        .map(|r| ops::silu(dot(&gate[r * ne..(r + 1) * ne], h)) * dot(&up[r * ne..(r + 1) * ne], h))
        .collect();
    (0..ne)
        .map(|o| dot(&down[o * nf + r0..o * nf + r1], &a))
        .collect()
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den).sqrt()
}

/// The CPU part over rows cut.. matches the f32 reference for those rows, for F32 and Q8_0 weights and for one and
/// several inputs (a verify batch reads each row once for all of them); the GPU rows plus the CPU rows give the FFN.
#[test]
fn cpu_part_matches_reference() {
    let (ne, nf, cut) = (256, 1024, 512);
    let (gate, up, down) = (vals(nf * ne, 0.1), vals(nf * ne, 0.3), vals(ne * nf, 0.7));
    let hs: Vec<Vec<f32>> = (0..5).map(|j| vals(ne, 0.05 * j as f32)).collect();
    for ty in [GgmlType::F32, GgmlType::Q8_0] {
        let (gb, ub, db, gv, uv, dv) = if ty == GgmlType::F32 {
            (
                f32_bytes(&gate),
                f32_bytes(&up),
                f32_bytes(&down),
                gate.clone(),
                up.clone(),
                down.clone(),
            )
        } else {
            let (g, u, d) = (q8_0(&gate), q8_0(&up), q8_0(&down));
            (g.0, u.0, d.0, g.1, u.1, d.1)
        };
        let t = |data: &'static [u8], rows: usize, cols: usize| Tensor {
            ty,
            cols,
            rows,
            data,
            scale: 1.0,
        };
        let (gb, ub, db): (&'static [u8], &'static [u8], &'static [u8]) = (
            Box::leak(gb.into_boxed_slice()),
            Box::leak(ub.into_boxed_slice()),
            Box::leak(db.into_boxed_slice()),
        );
        let (gt, ut, dt) = (t(gb, nf, ne), t(ub, nf, ne), t(db, ne, nf));
        let part = DenseCpu {
            cut,
            n_ff: nf,
            n_embd: ne,
            down: dense_split::cols(&dt, cut, nf).into_boxed_slice(),
            down_ty: ty,
            down_scale: 1.0,
        };
        let got = cpu_moe::dense_part(&gt, &ut, &part, &hs);
        // The integer path quantizes the activations to 8 bits (Q8_K), against f32 here: 0.2-2.5% on these inputs,
        // whose outputs cancel heavily. F32 weights take the float dot.
        let tol = if ty == GgmlType::F32 { 1e-4 } else { 5e-2 };
        for (j, h) in hs.iter().enumerate() {
            // The same integer kernels one matrix at a time (`matvec`): the part's slicing and SwiGLU, to the bit.
            let (gr, ur) = (
                dense_split::rows(&gt, cut, nf),
                dense_split::rows(&ut, cut, nf),
            );
            let (mut gy, mut uy, mut y) =
                (vec![0f32; nf - cut], vec![0f32; nf - cut], vec![0f32; ne]);
            cpu_moe::matvec(&gr, h, &mut gy);
            cpu_moe::matvec(&ur, h, &mut uy);
            let a: Vec<f32> = gy.iter().zip(&uy).map(|(g, u)| ops::silu(*g) * u).collect();
            cpu_moe::matvec(&part.down(), &a, &mut y);
            assert!(
                rel(&got[j], &y) < 1e-5,
                "{}: input {j}: {} against matvec",
                ty.name(),
                rel(&got[j], &y)
            );
            let want = ffn_ref(&gv, &uv, &dv, h, ne, nf, cut, nf);
            let e = rel(&got[j], &want);
            eprintln!("{}: input {j}: rel err {e:.2e}", ty.name());
            assert!(e < tol, "{}: input {j}: rel err {e}", ty.name());
            let whole = ffn_ref(&gv, &uv, &dv, h, ne, nf, 0, nf);
            let left = ffn_ref(&gv, &uv, &dv, h, ne, nf, 0, cut);
            let sum: Vec<f32> = left.iter().zip(&got[j]).map(|(a, b)| a + b).collect();
            assert!(
                rel(&sum, &whole) < tol,
                "{}: the two parts do not add up",
                ty.name()
            );
        }
        // One input alone gives what it gets in the batch, up to the order of the float sums.
        let one = cpu_moe::dense_part(&gt, &ut, &part, &hs[2..3]);
        assert!(
            rel(&one[0], &got[2]) < 1e-5,
            "{}: batch vs alone",
            ty.name()
        );
    }
}

/// Decode and prefill with the FFN forced into a split (`SPARK_DENSE_GPU_MB` at half its size) match the same model
/// with the FFN all in VRAM, on every backend. Needs `SPARK_DENSE_MODEL`.
#[test]
fn split_matches_whole() {
    let _gpu = common::gpu_lock();
    let Some(p) = std::env::var_os("SPARK_DENSE_MODEL").map(std::path::PathBuf::from) else {
        return eprintln!("SKIP: SPARK_DENSE_MODEL not set");
    };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    assert!(!m.cfg.is_moe(), "SPARK_DENSE_MODEL is an MoE model");
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok
        .encode(
            "Rust is a multi-paradigm, general-purpose programming language that emphasizes performance, type \
             safety, and concurrency. It enforces memory safety without a garbage collector. The capital of France is",
        )
        .unwrap();
    let ffn: usize = (0..m.cfg.n_layer)
        .flat_map(|il| {
            ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"].map(move |s| (il, s))
        })
        .map(|(il, s)| m.w.layer(il, s).unwrap().data.len())
        .sum();
    let half_mb = (ffn / 2) >> 20;
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f32, |x, (p, q)| x.max((p - q).abs()));
    let range = |a: &[f32]| {
        a.iter().fold(f32::MIN, |x, &y| x.max(y)) - a.iter().fold(f32::MAX, |x, &y| x.min(y))
    };
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let run = |gpu, split: bool| {
            if split {
                unsafe { std::env::set_var("SPARK_DENSE_GPU_MB", half_mb.to_string()) };
            }
            let gm = GpuModel::load(&m, gpu, 512, 32, 512 << 20, 0);
            unsafe { std::env::remove_var("SPARK_DENSE_GPU_MB") };
            let mut gm = gm.unwrap();
            let dec: Vec<Vec<f32>> = ids.iter().map(|&t| gm.step(t).unwrap()).collect();
            gm.reset().unwrap();
            let pre = gm.prefill(&ids).unwrap();
            (dec, pre)
        };
        let (dec_w, pre_w) = run(gpu, false);
        let second = common::backends()
            .into_iter()
            .find(|(b, _)| *b == bk)
            .unwrap()
            .1;
        let (dec_s, pre_s) = run(second, true);
        for (i, (w, s)) in dec_w.iter().zip(&dec_s).enumerate() {
            let (d, r) = (diff(s, w), range(w));
            eprintln!(
                "decode pos {i}: argmax {} vs {}, max |dlogit| {d:.4} (range {r:.2})",
                ops::argmax(s),
                ops::argmax(w)
            );
            let (sa, wa) = (ops::argmax(s), ops::argmax(w));
            assert!(
                sa == wa || w[sa] >= w[wa] - 2.0 * d,
                "pos {i}: argmax {sa} vs {wa}"
            );
            // The CPU part sums its rows with 8-bit activations in another order than the GPU's kernels.
            assert!(d <= 0.05 * r, "decode pos {i}: {d} vs range {r}");
        }
        let (d, r) = (diff(&pre_s, &pre_w), range(&pre_w));
        eprintln!(
            "prefill: argmax {} vs {}, max |dlogit| {d:.4} (range {r:.2})",
            ops::argmax(&pre_s),
            ops::argmax(&pre_w)
        );
        // The staged CPU part runs through the same GEMMs as the GPU part: only the summation order changes.
        assert!(d <= 0.02 * r, "prefill: {d} vs range {r}");
    }
}
