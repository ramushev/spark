mod common;
use spark::{
    config::{LayerKind, ModelConfig},
    gguf::Gguf,
    weights::{Tensor, Weights},
};

fn w_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

#[test]
fn parses_synthetic_file() {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend(1u64.to_le_bytes()); // tensors
    b.extend(2u64.to_le_bytes()); // kv
    w_str(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    w_str(&mut b, "qwen35moe");
    w_str(&mut b, "qwen35moe.block_count");
    b.extend(4u32.to_le_bytes());
    b.extend(41u32.to_le_bytes());
    w_str(&mut b, "t");
    b.extend(2u32.to_le_bytes());
    b.extend(4u64.to_le_bytes());
    b.extend(2u64.to_le_bytes());
    b.extend(0u32.to_le_bytes()); // F32
    b.extend(0u64.to_le_bytes()); // offset
    while b.len() % 32 != 0 {
        b.push(0);
    }
    for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0] {
        b.extend(v.to_le_bytes());
    }
    let p = std::env::temp_dir().join(format!("spark-{}-syn.gguf", std::process::id()));
    std::fs::write(&p, &b).unwrap();
    let g = Gguf::open(&p).unwrap();
    std::fs::remove_file(&p).ok();
    // Cut 4 bytes off the tensor data: a clean error, not a panic in `bytes`. A new path, since `g` maps the file.
    let cut = p.with_extension("cut.gguf");
    std::fs::write(&cut, &b[..b.len() - 4]).unwrap();
    let e = Gguf::open(&cut).err().unwrap();
    std::fs::remove_file(&cut).ok();
    assert!(format!("{e}").contains("GGUF truncated (tensor t "), "{e}");
    assert_eq!(
        g.get("general.architecture").unwrap().as_str(),
        Some("qwen35moe")
    );
    assert_eq!(g.get("qwen35moe.block_count").unwrap().as_u64(), Some(41));
    let t = &g.tensors["t"];
    assert_eq!(t.dims, vec![4, 2]);
    let bytes = g.bytes(t);
    assert_eq!(bytes.len(), 32);
    assert_eq!(f32::from_le_bytes(bytes[28..32].try_into().unwrap()), 8.0);
}

#[test]
fn real_file_config() {
    let Some(p) = common::model_path().filter(|p| common::is_default_model(p)) else {
        return;
    };
    let g = Gguf::open(&p).unwrap();
    let c = ModelConfig::from_gguf(&g).unwrap();
    assert_eq!(c.arch, "qwen35moe");
    assert_eq!(
        (
            c.n_layer,
            c.n_nextn,
            c.n_embd,
            c.n_head,
            c.n_head_kv,
            c.head_dim
        ),
        (40, 1, 2048, 16, 2, 256)
    );
    assert_eq!(
        (c.n_expert, c.n_expert_used, c.n_ff_exp, c.n_ff_shexp),
        (256, 8, 512, 512)
    );
    assert_eq!(
        (
            c.ssm_d_inner,
            c.ssm_d_state,
            c.ssm_n_group,
            c.ssm_dt_rank,
            c.ssm_conv
        ),
        (4096, 128, 16, 32, 4)
    );
    assert_eq!((c.n_rot, c.n_vocab), (64, 248320));
    assert_eq!(
        &c.layers[..4],
        &[
            LayerKind::Delta,
            LayerKind::Delta,
            LayerKind::Delta,
            LayerKind::Attn
        ]
    );
    assert!(c.q_gate && !c.k_interleave);
    // IQ3_XXS: 98 bytes per 256 elements; [512, 2048, 256].
    assert_eq!(
        g.bytes(&g.tensors["blk.0.ffn_down_exps.weight"]).len(),
        2048 * 256 * 2 * 98
    );
}

/// Arch-table fields of whichever model SPARK_MODEL names; canonical tensor names resolve through the aliases.
#[test]
fn arch_table_fields() {
    let Some(p) = common::model_path() else {
        return;
    };
    let g = Gguf::open(&p).unwrap();
    let c = ModelConfig::from_gguf(&g).unwrap();
    let attn = c.layers.iter().filter(|&&k| k == LayerKind::Attn).count();
    assert_eq!(c.layers.len(), c.n_layer);
    match c.arch.as_str() {
        "qwen3" | "qwen3moe" => {
            assert!(attn == c.n_layer && !c.q_gate && !c.k_interleave && c.ssm_dv() == 0)
        }
        "qwen3next" => assert!(attn == c.n_layer / 4 && c.q_gate && c.k_interleave),
        _ => assert!(attn == c.n_layer / 4 && c.q_gate && !c.k_interleave),
    }
    let w = Weights::new(&g).unwrap();
    w.layer(0, "post_attention_norm.weight").unwrap();
    w.layer(c.n_layer - 1, "post_attention_norm.weight")
        .unwrap();
}

/// qwen3next fuses beta and alpha in `ssm_ba`: per key head group, r = nv / nk beta rows, then r alpha rows.
#[test]
fn qwen3next_ssm_ba_split() {
    let Some(p) = common::model_path() else {
        return;
    };
    let g = Gguf::open(&p).unwrap();
    let c = ModelConfig::from_gguf(&g).unwrap();
    if c.arch != "qwen3next" {
        return;
    }
    let w = Weights::new(&g).unwrap();
    let (ba, b, a) = (
        w.layer(0, "ssm_ba.weight").unwrap(),
        w.layer(0, "ssm_beta.weight").unwrap(),
        w.layer(0, "ssm_alpha.weight").unwrap(),
    );
    assert_eq!(
        (b.rows, a.rows, b.cols, a.cols),
        (c.ssm_dt_rank, c.ssm_dt_rank, ba.cols, ba.cols)
    );
    let row = |t: &Tensor, i: usize| {
        let mut v = vec![0f32; t.cols];
        t.row(i, &mut v);
        v
    };
    let r = c.ssm_dt_rank / c.ssm_n_group;
    for grp in 0..c.ssm_n_group {
        for j in 0..r {
            assert_eq!(
                row(&b, grp * r + j),
                row(&ba, grp * 2 * r + j),
                "beta group {grp} row {j}"
            );
            assert_eq!(
                row(&a, grp * r + j),
                row(&ba, grp * 2 * r + r + j),
                "alpha group {grp} row {j}"
            );
        }
    }
}

/// Minimal qwen3next file: u32 metadata (plus the rms epsilon) and F32 tensors.
fn qwen3next_syn(tag: &str, kv: &[(&str, u32)], tensors: &[(&str, [u64; 2])]) -> Gguf {
    let tensors: Vec<_> = tensors
        .iter()
        .map(|(n, d)| (*n, *d, 0, vec![0; (d[0] * d[1] * 4) as usize]))
        .collect();
    qwen3next_raw(tag, kv, &tensors)
}

fn qwen3next_raw(
    tag: &str,
    kv: &[(&str, u32)],
    tensors: &[(&str, [u64; 2], u32, Vec<u8>)],
) -> Gguf {
    let mut b = Vec::new();
    w_str(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    w_str(&mut b, "qwen3next");
    w_str(&mut b, "qwen3next.attention.layer_norm_rms_epsilon");
    b.extend(6u32.to_le_bytes());
    b.extend(1e-6f32.to_le_bytes());
    for (k, v) in kv {
        w_str(&mut b, &format!("qwen3next.{k}"));
        b.extend(4u32.to_le_bytes());
        b.extend(v.to_le_bytes());
    }
    let path = write_tensor_fixture(tag, &b, kv.len() + 2, tensors);
    let g = Gguf::open(&path).unwrap();
    std::fs::remove_file(path).ok();
    g
}

fn write_tensor_fixture(
    tag: &str,
    metadata: &[u8],
    metadata_count: usize,
    tensors: &[(&str, [u64; 2], u32, Vec<u8>)],
) -> std::path::PathBuf {
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((metadata_count as u64).to_le_bytes());
    b.extend(metadata);
    let mut off = 0u64;
    for (name, dims, ty, data) in tensors {
        w_str(&mut b, name);
        b.extend(2u32.to_le_bytes());
        for d in dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(ty.to_le_bytes());
        b.extend(off.to_le_bytes());
        off += (data.len() as u64).next_multiple_of(32);
    }
    while b.len() % 32 != 0 {
        b.push(0);
    }
    for (_, _, _, data) in tensors {
        b.extend(data);
        while b.len() % 32 != 0 {
            b.push(0);
        }
    }
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT_FILE: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("spark-{}-{id}-{tag}.gguf", std::process::id()));
    std::fs::write(&p, &b).unwrap();
    p
}

/// Legacy Qwen3-Next must use whole quantized rows in the modern forward, with Q/K/V and Z
/// grouped correctly even when key and value head dimensions differ. No requantization is allowed.
#[test]
fn qwen3next_legacy_ssm_in() {
    use spark::quant::GgmlType;
    let qkv_rows: Vec<usize> = [
        vec![0, 1, 16, 17, 2, 3, 18, 19],
        (4..10).collect(),
        (20..26).collect(),
    ]
    .concat();
    let gate_rows: Vec<usize> = (10..16).chain(26..32).collect();
    for (ty, id, cols) in [(GgmlType::F32, 0, 8), (GgmlType::Q3K, 11, 256)] {
        let kv = [
            ("block_count", 4),
            ("embedding_length", cols as u32),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("ssm.inner_size", 12),
            ("ssm.state_size", 2),
            ("ssm.group_count", 2),
            ("ssm.time_step_rank", 4),
            ("ssm.conv_kernel", 4),
        ];
        let rb = ty.row_bytes(cols);
        let bytes: Vec<u8> = (0..32)
            .flat_map(|row| {
                if ty == GgmlType::F32 {
                    (0..cols as usize)
                        .flat_map(|col| (row as f32 + col as f32 / 16.0).to_le_bytes())
                        .collect::<Vec<_>>()
                } else {
                    (0..rb).map(|col| ((row * 37 + col) % 251) as u8).collect()
                }
            })
            .collect();
        let g = qwen3next_raw(
            "legacy-in",
            &kv,
            &[
                (
                    "token_embd.weight",
                    [cols, 16],
                    0,
                    vec![0; cols as usize * 16 * 4],
                ),
                ("blk.0.ssm_in.weight", [cols, 32], id, bytes.clone()),
                (
                    "blk.0.ssm_in.scale",
                    [1, 1],
                    0,
                    0.5f32.to_le_bytes().to_vec(),
                ),
            ],
        );
        let mut w = Weights::new(&g).unwrap();
        // Dropping/replacing adapters must not discard the loader's row copies.
        w.clear_baked();
        for (suffix, rows) in [
            ("attn_qkv.weight", &qkv_rows),
            ("attn_gate.weight", &gate_rows),
        ] {
            let t = w.layer(0, suffix).unwrap();
            assert_eq!(
                (t.cols, t.rows, t.ty, t.scale),
                (cols as usize, rows.len(), ty, 0.5)
            );
            let expected: Vec<u8> = rows
                .iter()
                .flat_map(|&r| bytes[r * rb..(r + 1) * rb].iter().copied())
                .collect();
            assert_eq!(t.data, expected, "{suffix}: raw quantized rows changed");
            if ty == GgmlType::F32 {
                let x: Vec<f32> = (0..cols).map(|i| i as f32 / 8.0).collect();
                let mut got = vec![0.0; rows.len()];
                t.matvec(&x, &mut got);
                for (i, &r) in rows.iter().enumerate() {
                    let expected: f32 = x
                        .iter()
                        .enumerate()
                        .map(|(col, x)| 0.5 * (r as f32 + col as f32 / 16.0) * x)
                        .sum();
                    assert_eq!(got[i], expected, "{suffix} projection row {i}");
                }
            }
        }
        let name = "blk.0.attn_qkv.weight";
        let original = w.get(name).unwrap().data.to_vec();
        let adapter = spark::model::Lora {
            scale: 1.0,
            alpha: 1.0,
            entries: std::collections::HashMap::from([(
                name.to_string(),
                spark::model::LoraEntry {
                    rank: 1,
                    in_dim: cols as usize,
                    out_dim: qkv_rows.len(),
                    n_expert: 1,
                    a: vec![vec![0.0; cols as usize]],
                    b: vec![vec![0.0; qkv_rows.len()]],
                },
            )]),
        };
        w.bake_lora(&[adapter]).unwrap();
        assert_eq!(w.get(name).unwrap().ty, GgmlType::F32);
        w.clear_baked();
        assert_eq!(
            w.get(name).unwrap().data,
            original,
            "adapter unload lost the reordered base weights"
        );
    }
}

#[test]
fn qwen3next_legacy_ssm_in_validation_and_precedence() {
    let kv = [
        ("block_count", 4),
        ("embedding_length", 8),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("ssm.inner_size", 12),
        ("ssm.state_size", 2),
        ("ssm.group_count", 2),
        ("ssm.time_step_rank", 4),
        ("ssm.conv_kernel", 4),
    ];
    let emb = ("token_embd.weight", [8, 16]);
    for dims in [[8, 31], [4, 32]] {
        let g = qwen3next_syn("legacy-bad", &kv, &[emb, ("blk.0.ssm_in.weight", dims)]);
        let err = Weights::new(&g).err().unwrap();
        assert!(err.to_string().contains("blk.0.ssm_in"), "{err}");
    }
    // Canonical tensors take precedence; a stale legacy tensor must not change an already supported file.
    let g = qwen3next_syn(
        "legacy-precedence",
        &kv,
        &[
            emb,
            ("blk.0.ssm_in.weight", [8, 1]),
            ("blk.0.attn_qkv.weight", [8, 20]),
            ("blk.0.attn_gate.weight", [8, 12]),
        ],
    );
    let w = Weights::new(&g).unwrap();
    for name in ["blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"] {
        assert_eq!(
            w.get(name).unwrap().data.as_ptr(),
            g.bytes(&g.tensors[name]).as_ptr()
        );
    }
}

/// Malformed DeltaNet metadata or a mis-sized `ssm_ba` is an error, not a divide by zero or an out of bounds kernel read.
#[test]
fn rejects_bad_ssm_dims() {
    let kv = |groups: u32| {
        [
            ("block_count", 4),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("ssm.inner_size", 8),
            ("ssm.state_size", 4),
            ("ssm.group_count", groups),
            ("ssm.time_step_rank", 4),
            ("ssm.conv_kernel", 4),
        ]
    };
    let emb = ("token_embd.weight", [8, 16]);
    for groups in [0, 3, 8] {
        let g = qwen3next_syn("ssm", &kv(groups), &[emb]);
        assert!(ModelConfig::from_gguf(&g).is_err(), "group_count {groups}");
    }
    let ok = qwen3next_syn("ssm-ok", &kv(2), &[emb, ("blk.0.ssm_ba.weight", [8, 8])]);
    Weights::new(&ok).unwrap();
    let bad = qwen3next_syn("ssm-ba", &kv(2), &[emb, ("blk.0.ssm_ba.weight", [8, 6])]);
    assert!(Weights::new(&bad).is_err());
}

/// One shard: `split.count` (u16) = 2 and one 4-float F32 tensor `name` holding `v`.
fn shard(name: &str, v: f32) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    w_str(&mut b, "split.count");
    b.extend(2u32.to_le_bytes());
    b.extend(2u16.to_le_bytes());
    w_str(&mut b, name);
    b.extend(1u32.to_le_bytes());
    b.extend(4u64.to_le_bytes());
    b.extend(0u32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    while b.len() % 32 != 0 {
        b.push(0);
    }
    for _ in 0..4 {
        b.extend(v.to_le_bytes());
    }
    b
}

#[test]
fn opens_split_model() {
    let d = std::env::temp_dir().join(format!("spark-{}-split", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let (p1, p2) = (
        d.join("m-00001-of-00002.gguf"),
        d.join("m-00002-of-00002.gguf"),
    );
    std::fs::write(&p1, shard("a", 1.5)).unwrap();
    std::fs::write(&p2, shard("b", 2.5)).unwrap();
    let g = Gguf::open(&p1).unwrap();
    let e = Gguf::open(&p2).err().unwrap();
    std::fs::remove_file(&p1).ok();
    std::fs::remove_file(&p2).ok();
    std::fs::remove_dir(&d).ok();
    assert!(format!("{e}").contains("open its first shard"), "{e}");
    for (n, v) in [("a", 1.5f32), ("b", 2.5)] {
        assert_eq!(
            f32::from_le_bytes(g.bytes(&g.tensors[n])[12..16].try_into().unwrap()),
            v,
            "{n}"
        );
    }
}

#[test]
fn qwen4exp_config() {
    let p = std::path::Path::new(
        "/mnt/ollama/qwen4exp/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
    );
    if !p.exists() {
        return;
    }
    let g = Gguf::open(p).unwrap();
    assert_eq!(g.tensors.len(), 1224); // both shards; shard 2 is the PLE table
    assert!(g.tensors.contains_key("per_layer_token_embd.weight"));
    let c = ModelConfig::from_gguf(&g).unwrap();
    assert_eq!(
        (
            c.n_layer,
            c.n_embd,
            c.n_head,
            c.n_head_kv,
            c.head_dim,
            c.n_rot
        ),
        (48, 2560, 24, 2, 256, 64)
    );
    assert_eq!(
        (c.n_expert, c.n_expert_used, c.n_ff_exp, c.n_ff_shexp),
        (512, 10, 640, 640)
    );
    assert_eq!(
        (c.ssm_d_inner, c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank),
        (6144, 128, 16, 48)
    );
    assert_eq!((c.hc_n, c.hc_rank, c.n_embd_ple), (4, 320, 160));
    assert!(
        c.layers
            .iter()
            .enumerate()
            .all(|(i, &k)| (k == LayerKind::Attn) == (i % 4 == 3))
    );
    assert!(!c.k_interleave);
}

#[test]
fn malformed_metadata_must_not_panic() {
    let mut fixtures = Vec::new();
    let mut zero_alignment = Vec::new();
    zero_alignment.extend(b"GGUF");
    zero_alignment.extend(3u32.to_le_bytes());
    zero_alignment.extend(0u64.to_le_bytes());
    zero_alignment.extend(1u64.to_le_bytes());
    w_str(&mut zero_alignment, "general.alignment");
    zero_alignment.extend(4u32.to_le_bytes());
    zero_alignment.extend(0u32.to_le_bytes());
    fixtures.push(("zero-alignment", zero_alignment));

    let mut giant_key = Vec::new();
    giant_key.extend(b"GGUF");
    giant_key.extend(3u32.to_le_bytes());
    giant_key.extend(0u64.to_le_bytes());
    giant_key.extend(1u64.to_le_bytes());
    giant_key.extend(u64::MAX.to_le_bytes());
    fixtures.push(("oversized-key", giant_key));

    let mut giant_array = Vec::new();
    giant_array.extend(b"GGUF");
    giant_array.extend(3u32.to_le_bytes());
    giant_array.extend(0u64.to_le_bytes());
    giant_array.extend(1u64.to_le_bytes());
    w_str(&mut giant_array, "array");
    giant_array.extend(9u32.to_le_bytes());
    giant_array.extend(0u32.to_le_bytes());
    giant_array.extend(u64::MAX.to_le_bytes());
    fixtures.push(("oversized-array", giant_array));

    let mut failures = Vec::new();
    for (label, bytes) in fixtures {
        let path = std::env::temp_dir().join(format!("spark-{}-{label}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let outcome = std::panic::catch_unwind(|| Gguf::open(&path));
        std::fs::remove_file(&path).ok();
        match outcome {
            Err(_) => failures.push(format!("parser panicked on {label}")),
            Ok(Ok(_)) => failures.push(format!("parser accepted malformed {label}")),
            Ok(Err(_)) => {}
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

/// Minimal Flint file: the config arrays (sliding-window and RoPE patterns) and the sink tensor that marks it.
fn kv_u32(b: &mut Vec<u8>, k: &str, v: u32) {
    w_str(b, k);
    b.extend(4u32.to_le_bytes());
    b.extend(v.to_le_bytes());
}
fn kv_f32(b: &mut Vec<u8>, k: &str, v: f32) {
    w_str(b, k);
    b.extend(6u32.to_le_bytes());
    b.extend(v.to_le_bytes());
}
fn kv_bools(b: &mut Vec<u8>, k: &str, v: &[bool]) {
    w_str(b, k);
    b.extend(9u32.to_le_bytes());
    b.extend(7u32.to_le_bytes());
    b.extend((v.len() as u64).to_le_bytes());
    for x in v {
        b.push(*x as u8);
    }
}
fn flint_syn() -> Gguf {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend(2u64.to_le_bytes()); // tensors
    b.extend(18u64.to_le_bytes()); // kv
    w_str(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    w_str(&mut b, "flint");
    kv_u32(&mut b, "flint.block_count", 4);
    kv_u32(&mut b, "flint.embedding_length", 8);
    kv_u32(&mut b, "flint.attention.head_count", 2);
    kv_u32(&mut b, "flint.attention.head_count_kv", 1);
    kv_u32(&mut b, "flint.attention.key_length", 4);
    kv_u32(&mut b, "flint.feed_forward_length", 16);
    kv_u32(&mut b, "flint.expert_count", 4);
    kv_u32(&mut b, "flint.expert_used_count", 2);
    kv_u32(&mut b, "flint.expert_feed_forward_length", 4);
    kv_u32(&mut b, "flint.expert_shared_feed_forward_length", 8);
    kv_u32(&mut b, "flint.leading_dense_block_count", 1);
    kv_u32(&mut b, "flint.expert_gating_func", 2);
    kv_u32(&mut b, "flint.attention.sliding_window", 4);
    kv_f32(&mut b, "flint.attention.layer_norm_rms_epsilon", 1e-6);
    kv_f32(&mut b, "flint.expert_weights_scale", 1.0);
    kv_bools(
        &mut b,
        "flint.attention.sliding_window_pattern",
        &[false, true, true, false],
    );
    kv_bools(
        &mut b,
        "flint.attention.rope_pattern",
        &[false, true, true, false],
    );
    let mut off = 0u64;
    for (name, dims) in [
        ("token_embd.weight", [8u64, 16]),
        ("blk.0.attn_sinks.weight", [2, 1]),
    ] {
        w_str(&mut b, name);
        b.extend(2u32.to_le_bytes());
        for d in dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(0u32.to_le_bytes()); // F32
        b.extend(off.to_le_bytes());
        off += (dims[0] * dims[1] * 4).next_multiple_of(32);
    }
    while b.len() % 32 != 0 {
        b.push(0);
    }
    b.resize(b.len() + off as usize, 0);
    let p = std::env::temp_dir().join(format!("spark-{}-flint.gguf", std::process::id()));
    std::fs::write(&p, &b).unwrap();
    let g = Gguf::open(&p).unwrap();
    std::fs::remove_file(&p).ok();
    g
}

/// Minimal qwen4exp file (one attention layer, metadata and F32 tensors); `ty` overrides the ggml type of a tensor.
fn qwen4_syn(tag: &str, tensors: &[(&str, [u64; 2], u32)]) -> Gguf {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend(10u64.to_le_bytes()); // kv
    w_str(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    w_str(&mut b, "qwen4exp");
    kv_u32(&mut b, "qwen4exp.hyper_connection.low_rank", 3);
    kv_u32(&mut b, "qwen4exp.block_count", 1);
    kv_u32(&mut b, "qwen4exp.embedding_length", 8);
    kv_u32(&mut b, "qwen4exp.attention.head_count", 2);
    kv_u32(&mut b, "qwen4exp.attention.head_count_kv", 1);
    kv_u32(&mut b, "qwen4exp.attention.key_length", 4);
    kv_u32(&mut b, "qwen4exp.full_attention_interval", 1);
    kv_u32(&mut b, "qwen4exp.hyper_connection.count", 2);
    kv_f32(&mut b, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    let mut off = 0u64;
    for (name, dims, ty) in tensors {
        w_str(&mut b, name);
        b.extend(2u32.to_le_bytes());
        for d in dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(ty.to_le_bytes());
        b.extend(off.to_le_bytes());
        off += (dims[0] * dims[1] * 4).next_multiple_of(32);
    }
    while b.len() % 32 != 0 {
        b.push(0);
    }
    // Ascending F32 values across tensors, so a row's contents say where it came from.
    let mut v = 0.0f32;
    for (_, dims, _) in tensors {
        for _ in 0..dims[0] * dims[1] {
            b.extend(v.to_le_bytes());
            v += 1.0;
        }
        while b.len() % 32 != 0 {
            b.push(0);
        }
    }
    let p = std::env::temp_dir().join(format!("spark-{}-{tag}.gguf", std::process::id()));
    std::fs::write(&p, &b).unwrap();
    let g = Gguf::open(&p).unwrap();
    std::fs::remove_file(&p).ok();
    g
}

/// `hc_attn_down_inject` splits into `hc_attn_down` (the first low_rank rows) and `hc_attn_inject` (the last hc_n rows).
#[test]
fn qwen4_down_inject_splits() {
    let g = qwen4_syn(
        "qwen4-di",
        &[
            ("blk.0.hc_attn_down_inject.weight", [4, 5], 0),
            ("blk.0.hc_ffn_down_inject.weight", [4, 5], 0),
            ("token_embd.weight", [8, 16], 0),
        ],
    );
    let w = Weights::new(&g).unwrap();
    // The attn tensor holds values 0..20, the ffn tensor 20..40; inject is the last hc_n = 2 rows of each.
    for (p, base) in [("attn", 0), ("ffn", 20)] {
        let (down, inject) = (
            w.get(&format!("blk.0.hc_{p}_down.weight")).unwrap(),
            w.get(&format!("blk.0.hc_{p}_inject.weight")).unwrap(),
        );
        assert_eq!(
            (down.rows, down.cols, inject.rows, inject.cols),
            (3, 4, 2, 4),
            "{p}"
        );
        assert_eq!(
            down.to_f32(),
            (base..base + 12).map(|i| i as f32).collect::<Vec<_>>(),
            "{p}"
        );
        assert_eq!(
            inject.to_f32(),
            (base + 12..base + 20).map(|i| i as f32).collect::<Vec<_>>(),
            "{p}"
        );
    }
}

/// Exercise the public adapter replacement path with a real rank-one adapter file.
fn check_fused_adapter(mut model: spark::model::Model<'_>, name: &str) {
    let base = model.w.get(name).unwrap();
    let original = base.data.to_vec();
    let (cols, rows, ty, scale) = (base.cols, base.rows, base.ty, base.scale);
    let a = format!("{name}.lora_a");
    let b = format!("{name}.lora_b");
    let adapter = |factors: &[f32]| {
        write_tensor_fixture(
            name,
            &[],
            0,
            &[
                (&a, [cols as u64, 1], 0, 1f32.to_le_bytes().repeat(cols)),
                (
                    &b,
                    [1, rows as u64],
                    0,
                    factors.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ),
            ],
        )
    };
    let factors: Vec<_> = (0..rows)
        .map(|r| if r % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let first = adapter(&vec![1.0; rows]);
    let second = adapter(&factors);
    // For x = all ones, each rank-one delta adds scale * cols * B[row].
    let x = vec![1.0; cols];
    let project = |t: Tensor<'_>| {
        let mut out = vec![0.0; rows];
        t.matvec(&x, &mut out);
        out
    };
    let baseline = project(base);
    let first_spec = (first.to_str().unwrap().to_owned(), 1.0);
    let second_spec = (second.to_str().unwrap().to_owned(), 2.0);
    for (specs, first_scale, second_scale) in [
        (vec![first_spec.clone()], 1.0, 0.0),
        (vec![second_spec.clone()], 0.0, 2.0),
        (vec![first_spec, second_spec], 1.0, 2.0),
    ] {
        model.apply_lora(&specs).unwrap();
        let want: Vec<_> = baseline
            .iter()
            .zip(&factors)
            .map(|(&y, &b)| y + (first_scale + second_scale * b) * cols as f32)
            .collect();
        assert_eq!(project(model.w.get(name).unwrap()), want);
    }
    let adapted = project(model.w.get(name).unwrap());
    assert!(
        model
            .apply_lora(&[(first.to_str().unwrap().to_owned(), f32::NAN)])
            .is_err()
    );
    assert_eq!(project(model.w.get(name).unwrap()), adapted);
    model.apply_lora(&[]).unwrap();
    let restored = model.w.get(name).unwrap();
    assert_eq!(
        (restored.cols, restored.rows, restored.ty, restored.scale),
        (cols, rows, ty, scale)
    );
    assert_eq!(restored.data, original);
    assert_eq!(project(restored), baseline);
    std::fs::remove_file(first).unwrap();
    std::fs::remove_file(second).unwrap();
}

fn fused_qwen3next(tag: &str, cols: u64, ty: u32, packed: Vec<u8>) -> Gguf {
    let kv = [
        ("block_count", 4),
        ("embedding_length", cols as u32),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("ssm.inner_size", 12),
        ("ssm.state_size", 2),
        ("ssm.group_count", 2),
        ("ssm.time_step_rank", 4),
        ("ssm.conv_kernel", 4),
    ];
    qwen3next_raw(
        tag,
        &kv,
        &[
            (
                "token_embd.weight",
                [cols, 16],
                0,
                vec![0; cols as usize * 16 * 4],
            ),
            (
                "output_norm.weight",
                [cols, 1],
                0,
                vec![0; cols as usize * 4],
            ),
            ("blk.0.attn_qkv_gate.weight", [cols, 32], ty, packed),
        ],
    )
}

#[test]
fn qwen3next_fused_projection_survives_adapter_replacement() {
    let packed = (0..8 * 32).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let g = fused_qwen3next("fused-qkv-lora", 8, 0, packed);
    check_fused_adapter(
        spark::model::Model::load(&g).unwrap(),
        "blk.0.attn_qkv.weight",
    );
}

#[test]
fn repacked_projection_survives_adapter_replacement() {
    let mut block = [0u8; 28];
    block[26..].copy_from_slice(&0x3c00u16.to_le_bytes()); // F16 scale of 1.
    let g = fused_qwen3next("repacked-qkv-lora", 128, 143, block.repeat(32));
    let mut model = spark::model::Model::load(&g).unwrap();
    assert!(model.w.repack_ptq1_0() > 0);
    assert_eq!(model.w.repack_ptq1_0(), 0);
    let name = "blk.0.attn_qkv.weight";
    assert_eq!(model.w.get(name).unwrap().ty, spark::quant::GgmlType::PTQ1R);
    check_fused_adapter(model, name);
}

#[test]
fn qwen4_fused_projection_survives_adapter_replacement() {
    let g = qwen4_syn(
        "fused-hc-lora",
        &[
            ("token_embd.weight", [8, 16], 0),
            ("output_norm.weight", [8, 1], 0),
            ("blk.0.hc_attn_down_inject.weight", [4, 5], 0),
        ],
    );
    check_fused_adapter(
        spark::model::Model::load(&g).unwrap(),
        "blk.0.hc_attn_down.weight",
    );
}

/// A file with no fused tensor at all still loads (the split loop skips only an absent tensor).
#[test]
fn qwen4_without_down_inject_loads() {
    let g = qwen4_syn("qwen4-nodi", &[("token_embd.weight", [8, 16], 0)]);
    let w = Weights::new(&g).unwrap();
    assert!(w.get("blk.0.hc_attn_down.weight").is_err());
}

/// A fused tensor with an unknown ggml type is an error from the load, not a silently skipped layer.
#[test]
fn qwen4_down_inject_bad_type_fails_load() {
    let g = qwen4_syn(
        "qwen4-badty",
        &[
            ("blk.0.hc_attn_down_inject.weight", [4, 5], 9999),
            ("token_embd.weight", [8, 16], 0),
        ],
    );
    let e = Weights::new(&g)
        .err()
        .expect("unknown ggml type on hc_attn_down_inject must fail the load");
    assert!(
        format!("{e}").contains("blk.0.hc_attn_down_inject.weight"),
        "{e}"
    );
}

#[test]
fn flint_config() {
    let c = ModelConfig::from_gguf(&flint_syn()).unwrap();
    assert_eq!(c.arch, "flint");
    assert_eq!(
        (
            c.n_layer,
            c.n_embd,
            c.n_head,
            c.n_head_kv,
            c.head_dim,
            c.n_vocab
        ),
        (4, 8, 2, 1, 4, 16)
    );
    assert_eq!(
        (
            c.n_dense,
            c.n_expert,
            c.n_expert_used,
            c.n_ff,
            c.n_ff_exp,
            c.n_ff_shexp
        ),
        (1, 4, 2, 16, 4, 8)
    );
    assert_eq!(
        (c.n_swa, c.swa.clone()),
        (4, vec![false, true, true, false])
    );
    assert_eq!(c.rope_layer, vec![false, true, true, false]);
    assert!(c.attn_sinks && c.router_sigmoid && !c.q_gate && !c.k_interleave);
    assert!(!c.is_moe_layer(0) && c.is_moe_layer(1) && c.is_moe());
}
