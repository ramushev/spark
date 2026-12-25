//! Named tensor views over the mmapped GGUF, page cache advice for them, and a reference parallel matvec.

use crate::config::ModelConfig;
use crate::gguf::Gguf;
use crate::quant::{GgmlType, dequant_row};
use anyhow::Context;
use rayon::prelude::*;
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    pub ty: GgmlType,
    /// Elements per row (GGUF dims[0]).
    pub cols: usize,
    /// Product of the remaining dims; for 3-D expert tensors this is out_rows * n_expert.
    pub rows: usize,
    pub data: &'a [u8],
    /// Optional per-tensor post-dequant multiplier (e.g. NVFP4 `<stem>.scale` F32 scalar, else `1.0`).
    pub scale: f32,
}

impl<'a> Tensor<'a> {
    pub fn row_bytes(&self) -> usize {
        self.ty.row_bytes(self.cols as u64)
    }

    pub fn row(&self, r: usize, out: &mut [f32]) {
        let rb = self.row_bytes();
        self.row_of(&self.data[r * rb..(r + 1) * rb], out);
    }

    /// A row of this tensor from `bytes`, its bytes read elsewhere (`DirectRows`).
    pub fn row_of(&self, bytes: &[u8], out: &mut [f32]) {
        dequant_row(self.ty, bytes, out);
        if self.scale != 1.0 {
            for v in out.iter_mut() {
                *v *= self.scale;
            }
        }
    }

    /// y[r] = row_r · x for all rows.
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        self.matvec_with(x, y, |w, x| w.iter().zip(x).map(|(a, b)| a * b).sum());
    }

    fn matvec_with(&self, x: &[f32], y: &mut [f32], dot: fn(&[f32], &[f32]) -> f32) {
        assert_eq!((x.len(), y.len()), (self.cols, self.rows));
        y.par_chunks_mut(16).enumerate().for_each_init(
            || vec![0f32; self.cols],
            |buf, (ci, ys)| {
                for (k, yv) in ys.iter_mut().enumerate() {
                    self.row(ci * 16 + k, buf);
                    *yv = dot(buf, x);
                }
            },
        );
    }

    /// out[t][r] = row_r · x[t] for all rows and tokens. `x` is `n_tokens * cols`, `out` is `n_tokens * rows`.
    pub fn matmul(&self, x: &[f32], n_tokens: usize, out: &mut [f32]) {
        assert_eq!(
            (x.len(), out.len()),
            (n_tokens * self.cols, n_tokens * self.rows)
        );
        if n_tokens <= 1 {
            if n_tokens == 1 {
                self.matvec_with(x, out, dot);
            }
            return;
        }
        // Row-outer: each weight row is decoded once, whatever n_tokens is. Blocks of rows that fit the L2 cache stay
        // there while every token passes over them.
        let block = (1 << 16) / self.cols.max(1) + 1;
        let mut by_row = vec![0f32; out.len()];
        by_row
            .par_chunks_mut(block * n_tokens)
            .enumerate()
            .for_each_init(
                || vec![0f32; block * self.cols],
                |buf, (b, ys)| {
                    let nr = ys.len() / n_tokens;
                    for (r, w) in buf.chunks_exact_mut(self.cols).take(nr).enumerate() {
                        self.row(b * block + r, w);
                    }
                    for (t, xt) in x.chunks_exact(self.cols).enumerate() {
                        for (r, w) in buf.chunks_exact(self.cols).take(nr).enumerate() {
                            ys[r * n_tokens + t] = dot(w, xt);
                        }
                    }
                },
            );
        out.par_chunks_mut(self.rows)
            .enumerate()
            .for_each(|(t, ys)| {
                for (r, yv) in ys.iter_mut().enumerate() {
                    *yv = by_row[r * n_tokens + t];
                }
            });
    }

    /// Rows belonging to expert `e` of an [cols, out, n_expert] tensor.
    pub fn expert(&self, e: usize, n_expert: usize) -> Tensor<'a> {
        let rows = self.rows / n_expert;
        let rb = self.row_bytes();
        Tensor {
            rows,
            data: &self.data[e * rows * rb..(e + 1) * rows * rb],
            ..*self
        }
    }

    pub fn to_f32(&self) -> Vec<f32> {
        let mut v = vec![0f32; self.rows * self.cols];
        for (r, out) in v.chunks_exact_mut(self.cols).enumerate() {
            self.row(r, out);
        }
        v
    }
}

/// A tensor whose backing bytes belong to the loader or an adapter.
pub struct OwnedTensor {
    ty: GgmlType,
    cols: usize,
    rows: usize,
    scale: f32,
    data: Box<[u8]>,
}

impl OwnedTensor {
    pub fn view(&self) -> Tensor<'_> {
        Tensor {
            ty: self.ty,
            cols: self.cols,
            rows: self.rows,
            scale: self.scale,
            data: &self.data,
        }
    }
}

/// The given rows, `n` of them, as one tensor: whole quantized rows where they all have one type and scale. Rows of
/// different types (a file may quantize the gate unlike the queries) become Q8_0, or F32 where 32 does not divide them.
fn gather<'t>(rows: impl Iterator<Item = (&'t Tensor<'t>, usize)>, n: usize) -> OwnedTensor {
    let rows: Vec<_> = rows.collect();
    assert_eq!(rows.len(), n);
    let t0 = rows[0].0;
    let cols = t0.cols;
    let same = rows
        .iter()
        .all(|(t, _)| t.ty == t0.ty && t.scale == t0.scale);
    let ty = match (same, cols % 32) {
        (true, _) => t0.ty,
        (false, 0) => GgmlType::Q8_0,
        _ => GgmlType::F32,
    };
    let rb = ty.row_bytes(cols as u64);
    let mut data = vec![0u8; n * rb];
    data.par_chunks_mut(rb)
        .zip(&rows)
        .for_each_init(Vec::new, |buf, (o, &(t, r))| {
            if same {
                o.copy_from_slice(&t.data[r * rb..(r + 1) * rb]);
                return;
            }
            buf.resize(cols, 0f32);
            t.row(r, buf);
            if ty == GgmlType::F32 {
                for (o, v) in o.chunks_exact_mut(4).zip(buf.iter()) {
                    o.copy_from_slice(&v.to_le_bytes());
                }
                return;
            }
            // Q8_0: an f16 scale, then 32 int8 values a block.
            for (o, v) in o.chunks_exact_mut(34).zip(buf.chunks_exact(32)) {
                let d = half::f16::from_f32(v.iter().fold(0f32, |a, x| a.max(x.abs())) / 127.0);
                o[..2].copy_from_slice(&d.to_le_bytes());
                let inv = if d.to_f32() > 0.0 {
                    1.0 / d.to_f32()
                } else {
                    0.0
                };
                for (o, x) in o[2..].iter_mut().zip(v) {
                    *o = (x * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                }
            }
        });
    OwnedTensor {
        ty,
        cols,
        rows: n,
        scale: if same { t0.scale } else { 1.0 },
        data: data.into_boxed_slice(),
    }
}

pub struct Weights<'a> {
    pub g: &'a Gguf,
    pub aux_g: Option<&'a Gguf>,
    aliases: &'static [(&'static str, &'static str)],
    phys_layer: Vec<usize>,
    /// Split projections and renamed draft tensors borrowed directly from the GGUF.
    mapped: HashMap<String, Tensor<'a>>,
    /// Reordered or repacked base tensors. These take precedence over mapped views.
    owned: HashMap<String, OwnedTensor>,
    /// Adapter overlays take precedence over both kinds of base tensor.
    baked: HashMap<String, OwnedTensor>,
}

impl<'a> Weights<'a> {
    pub fn new(g: &'a Gguf) -> anyhow::Result<Weights<'a>> {
        Self::new_with_aux(g, None)
    }

    pub fn new_with_aux(g: &'a Gguf, aux_g: Option<&'a Gguf>) -> anyhow::Result<Weights<'a>> {
        let c = ModelConfig::from_gguf(g)?;
        let mut w = Weights {
            g,
            aux_g,
            aliases: c.aliases,
            phys_layer: c.phys_layer.clone(),
            mapped: HashMap::new(),
            owned: HashMap::new(),
            baked: HashMap::new(),
        };
        // llama.cpp src/models/qwen3next.cpp: per key head group, r = nv / nk beta rows, then r alpha rows.
        for il in 0..c.n_layer {
            let p = c.phys_layer.get(il).copied().unwrap_or(il);
            if p != il {
                continue;
            }
            if let Ok(qkvg) = w.file_tensor(&format!("blk.{il}.attn_qkv_gate.weight")) {
                let channels = c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state;
                let rb = qkvg.row_bytes();
                anyhow::ensure!(
                    qkvg.rows == channels + c.ssm_d_inner,
                    "blk.{il}.attn_qkv_gate: {} rows, expected {}",
                    qkvg.rows,
                    channels + c.ssm_d_inner
                );
                let split_at = channels * rb;
                w.mapped.insert(
                    format!("blk.{il}.attn_qkv.weight"),
                    Tensor {
                        rows: channels,
                        data: &qkvg.data[..split_at],
                        ..qkvg
                    },
                );
                w.mapped.insert(
                    format!("blk.{il}.attn_gate.weight"),
                    Tensor {
                        rows: c.ssm_d_inner,
                        data: &qkvg.data[split_at..],
                        ..qkvg
                    },
                );
            }
            // Legacy Qwen3-Next GGUF: ssm_in stores [q, k, v, z] per key-head group, rather than
            // [all q, all k, all v] and [all z]. Reorder whole quantized rows once, without dequantizing
            // or changing the CPU/GPU forward. In particular this is NOT a contiguous QKV/Z split.
            if c.arch == "qwen3next"
                && c.layers[il] == crate::config::LayerKind::Delta
                && g.tensors.contains_key(&format!("blk.{il}.ssm_in.weight"))
                && (w.layer(il, "attn_qkv.weight").is_err()
                    || w.layer(il, "attn_gate.weight").is_err())
            {
                let t = w.file_tensor(&format!("blk.{il}.ssm_in.weight"))?;
                let (nk, dk, inner) = (c.ssm_n_group, c.ssm_d_state, c.ssm_d_inner);
                let channels = 2 * nk * dk + inner;
                let rb = t.row_bytes();
                anyhow::ensure!(
                    t.cols == c.n_embd
                        && t.rows == channels + inner
                        && t.cols % t.ty.block_elems() == 0
                        && t.data.len() == t.rows * rb,
                    "blk.{il}.ssm_in: {}x{}, expected {}x{} with complete quantized rows",
                    t.rows,
                    t.cols,
                    channels + inner,
                    c.n_embd
                );
                let vg = inner / nk;
                let stride = 2 * dk + 2 * vg;
                let mut qkv = Vec::with_capacity(channels * rb);
                let mut gate = Vec::with_capacity(inner * rb);
                for (offset, rows) in [(0, dk), (dk, dk), (2 * dk, vg)] {
                    for group in 0..nk {
                        let start = (group * stride + offset) * rb;
                        qkv.extend_from_slice(&t.data[start..start + rows * rb]);
                    }
                }
                for group in 0..nk {
                    let start = (group * stride + 2 * dk + vg) * rb;
                    gate.extend_from_slice(&t.data[start..start + vg * rb]);
                }
                for (suffix, rows, bytes) in [
                    ("attn_qkv.weight", channels, qkv),
                    ("attn_gate.weight", inner, gate),
                ] {
                    if w.layer(il, suffix).is_err() {
                        w.owned.insert(
                            format!("blk.{il}.{suffix}"),
                            OwnedTensor {
                                ty: t.ty,
                                cols: t.cols,
                                rows,
                                scale: t.scale,
                                data: bytes.into_boxed_slice(),
                            },
                        );
                    }
                }
            }
            if let Ok(ba) = w.file_tensor(&format!("blk.{il}.ssm_beta_alpha.weight")) {
                let (nv, rb) = (c.ssm_dt_rank, ba.row_bytes());
                anyhow::ensure!(
                    nv > 0 && ba.rows == 2 * nv,
                    "blk.{il}.ssm_beta_alpha: {} rows for {nv}",
                    ba.rows
                );
                let split_at = nv * rb;
                let half = Tensor { rows: nv, ..ba };
                w.mapped.insert(
                    format!("blk.{il}.ssm_beta.weight"),
                    Tensor {
                        data: &ba.data[..split_at],
                        ..half
                    },
                );
                w.mapped.insert(
                    format!("blk.{il}.ssm_alpha.weight"),
                    Tensor {
                        data: &ba.data[split_at..],
                        ..half
                    },
                );
            }
            let Ok(ba) = w.file_tensor(&format!("blk.{il}.ssm_ba.weight")) else {
                continue;
            };
            let (nk, nv, rb) = (c.ssm_n_group, c.ssm_dt_rank, ba.row_bytes());
            anyhow::ensure!(
                nk > 0
                    && nv > 0
                    && nv % nk == 0
                    && ba.rows == 2 * nv
                    && ba.data.len() == ba.rows * rb,
                "blk.{il}.ssm_ba: {} rows, {} bytes for group_count {nk}, time_step_rank {nv}",
                ba.rows,
                ba.data.len()
            );
            let r = nv / nk;
            let (mut b, mut a) = (
                Vec::with_capacity(ba.data.len() / 2),
                Vec::with_capacity(ba.data.len() / 2),
            );
            for grp in ba.data.chunks_exact(2 * r * rb) {
                b.extend_from_slice(&grp[..r * rb]);
                a.extend_from_slice(&grp[r * rb..]);
            }
            for (suffix, bytes) in [("ssm_beta.weight", b), ("ssm_alpha.weight", a)] {
                w.owned.insert(
                    format!("blk.{il}.{suffix}"),
                    OwnedTensor {
                        ty: ba.ty,
                        cols: ba.cols,
                        rows: ba.rows / 2,
                        scale: ba.scale,
                        data: bytes.into_boxed_slice(),
                    },
                );
            }
        }
        // Qwen4 (qwen4exp) converters merge the hyper-connection down and inject matmuls: hc_rank hc_down rows, then
        // hc_n hc_inject rows (llama.cpp src/models/qwen4exp.cpp `create_merged`). The nextn block has them too.
        for il in 0..c.n_layer + c.n_nextn {
            for m in ["attn", "ffn"] {
                // Only an absent tensor is skipped (other architectures); a type or shape error stops the load.
                let di = match w.lookup_layer(il, &format!("hc_{m}_down_inject.weight"), |name| {
                    w.file_tensor(name)
                }) {
                    Ok(t) => t,
                    Err(e) if e.to_string().starts_with("missing tensor ") => continue,
                    Err(e) => return Err(e),
                };
                anyhow::ensure!(
                    c.hc_n > 0 && di.rows == c.hc_rank + c.hc_n,
                    "blk.{il}.hc_{m}_down_inject: {} rows, expected {}",
                    di.rows,
                    c.hc_rank + c.hc_n
                );
                let split_at = c.hc_rank * di.row_bytes();
                w.mapped.insert(
                    format!("blk.{il}.hc_{m}_down.weight"),
                    Tensor {
                        rows: c.hc_rank,
                        data: &di.data[..split_at],
                        ..di
                    },
                );
                w.mapped.insert(
                    format!("blk.{il}.hc_{m}_inject.weight"),
                    Tensor {
                        rows: c.hc_n,
                        data: &di.data[split_at..],
                        ..di
                    },
                );
            }
        }
        // Standalone llama.cpp DFlash / DFlash2 GGUF (`general.architecture = "dflash"` with unprefixed tensors).
        if let Some(ag) = aux_g.filter(|ag| {
            !ag.tensors.contains_key("dflash.fc.weight")
                && ag.meta.get("general.architecture").and_then(|v| v.as_str()) == Some("dflash")
        }) {
            for (name, t) in &ag.tensors {
                let Ok(ty) = GgmlType::from_u32(t.ty) else {
                    continue;
                };
                let dst = match name.as_str() {
                    "fc.weight" => "dflash.fc.weight".to_string(),
                    "enc.output_norm.weight" => "dflash.hidden_norm.weight".to_string(),
                    "output_norm.weight" => "dflash.norm.weight".to_string(),
                    "selector_hidden.weight" => "dflash.selector.hidden_proj.weight".to_string(),
                    "selector_predecessor.weight" => {
                        "dflash.selector.pred_codebook.weight".to_string()
                    }
                    "selector_successor.weight" => {
                        "dflash.selector.succ_codebook.weight".to_string()
                    }
                    _ if name.starts_with("blk.") => {
                        if let Some(s) = name.strip_suffix("_base") {
                            format!("dflash.{}_base.weight", s.replace(".ffn_conv", ".mlp_conv"))
                        } else if let Some(rest) = name.strip_prefix("blk.") {
                            format!("dflash.blk.{}", rest.replace(".ffn_conv", ".mlp_conv"))
                        } else {
                            continue;
                        }
                    }
                    _ => continue,
                };
                let Some(&cols) = t.dims.first() else {
                    continue;
                };
                w.mapped.insert(
                    dst,
                    Tensor {
                        ty,
                        cols: cols as usize,
                        rows: t.dims[1..].iter().product::<u64>() as usize,
                        data: ag.bytes(t),
                        scale: 1.0,
                    },
                );
            }
        }
        // Standalone EAGLE3 draft GGUF: remap layer-0 draft weights onto blk.{n_layer}.* so they never shadow layer 0.
        if let Some(ag) = aux_g.filter(|ag| {
            ag.tensors.contains_key("fc.weight")
                && ag.meta.get("general.architecture").and_then(|v| v.as_str()) != Some("dflash")
        }) {
            let nl = c.n_layer;
            for (name, t) in &ag.tensors {
                if matches!(name.as_str(), "d2t" | "t2d" | "token_embd.weight") {
                    continue;
                }
                let Ok(ty) = GgmlType::from_u32(t.ty) else {
                    continue;
                };
                let dst = match name.as_str() {
                    "fc.weight" => format!("blk.{nl}.eagle3.fc.weight"),
                    "output.weight" => format!("blk.{nl}.eagle3.output.weight"),
                    "output_norm.weight" => format!("blk.{nl}.nextn.shared_head_norm.weight"),
                    "blk.0.attn_norm.weight" => format!("blk.{nl}.nextn.enorm.weight"),
                    "blk.0.attn_norm_2.weight" => format!("blk.{nl}.nextn.hnorm.weight"),
                    "blk.0.ffn_norm.weight" => format!("blk.{nl}.post_attention_norm.weight"),
                    _ if name.starts_with("blk.0.") => {
                        format!("blk.{nl}.{}", &name["blk.0.".len()..])
                    }
                    _ => continue,
                };
                w.mapped.insert(
                    dst,
                    Tensor {
                        ty,
                        cols: t.dims[0] as usize,
                        rows: t.dims[1..].iter().product::<u64>() as usize,
                        data: ag.bytes(t),
                        scale: 1.0,
                    },
                );
            }
        }
        Ok(w)
    }

    pub(crate) fn owned_bytes(&self) -> usize {
        self.owned
            .values()
            .chain(self.baked.values())
            .map(|t| t.data.len())
            .sum()
    }

    pub fn is_baked(&self, name: &str) -> bool {
        self.baked.contains_key(name)
    }

    /// The effective tensor borrows this loader, including when an adapter owns its bytes.
    ///
    /// ```compile_fail,E0502
    /// use spark::weights::Weights;
    /// fn remove_adapter(w: &mut Weights<'_>) {
    ///     let projection = w.get("blk.0.attn_qkv.weight").unwrap();
    ///     w.clear_baked();
    ///     let _values = projection.to_f32();
    /// }
    /// ```
    pub fn get(&self, name: &str) -> anyhow::Result<Tensor<'_>> {
        if let Some(t) = self.baked.get(name) {
            return Ok(t.view());
        }
        self.base_tensor(name)
    }

    fn base_tensor(&self, name: &str) -> anyhow::Result<Tensor<'_>> {
        if let Some(t) = self.owned.get(name) {
            return Ok(t.view());
        }
        if let Some(t) = self.mapped.get(name) {
            return Ok(*t);
        }
        self.file_tensor(name)
    }

    /// File-backed storage alone has the GGUF lifetime and can be used to construct split views.
    fn file_tensor(&self, name: &str) -> anyhow::Result<Tensor<'a>> {
        let find_t = |g: &'a Gguf| -> Option<(&'a crate::gguf::TensorInfo, &'a Gguf)> {
            if let Some(t) = g.tensors.get(name) {
                return Some((t, g));
            }
            if let Some(t) = self
                .aliases
                .iter()
                .find_map(|&(c, a)| g.tensors.get(&format!("{}{a}", name.strip_suffix(c)?)))
            {
                return Some((t, g));
            }
            None
        };
        let (t, owner_g) = find_t(self.g)
            .or_else(|| self.aux_g.and_then(find_t))
            .with_context(|| format!("missing tensor {name}"))?;
        let ty = GgmlType::from_u32(t.ty).with_context(|| format!("tensor {name}"))?;
        let scale = t
            .name
            .strip_suffix(".weight")
            .and_then(|stem| owner_g.tensors.get(&format!("{stem}.scale")))
            .and_then(|st| {
                if st.ty == 0 && owner_g.bytes(st).len() == 4 {
                    Some(f32::from_le_bytes(owner_g.bytes(st).try_into().unwrap()))
                } else {
                    None
                }
            })
            .unwrap_or(1.0);
        Ok(Tensor {
            ty,
            cols: t.dims[0] as usize,
            rows: t.dims[1..].iter().product::<u64>() as usize,
            data: owner_g.bytes(t),
            scale,
        })
    }

    /// Muse Glimmer's attention tensors as the main engine reads them, or None where the file's tensor serves as it is.
    /// `attn_q` gets each head's gate rows after its query rows (`Arch::q_gate`). In the layers with RoPE, whose pairs
    /// are neighbours (2i, 2i + 1) in the file, the rows of a query or key head and its norm go to the order
    /// (i, i + n / 2) that the kernels rotate; dot products of queries and keys do not see the order. Built on each
    /// call, so that a GPU load keeps no copy in RAM.
    pub fn repacked(
        &self,
        c: &ModelConfig,
        il: usize,
        suffix: &str,
    ) -> anyhow::Result<Option<OwnedTensor>> {
        if !c.sandwich {
            return Ok(None);
        }
        let hd = c.head_dim;
        let rope = c.rope_layer[il];
        // Where row i of a head comes from.
        let from = |i: usize| match (rope, i < hd / 2) {
            (false, _) => i,
            (true, true) => 2 * i,
            (true, false) => 2 * (i - hd / 2) + 1,
        };
        let file = |s: &str| self.file_tensor(&format!("blk.{il}.{s}"));
        match suffix {
            "attn_q_norm.weight" | "attn_k_norm.weight" if rope => {
                let t = file(suffix)?;
                let v = t.to_f32();
                anyhow::ensure!(v.len() == hd, "blk.{il}.{suffix}: {} values", v.len());
                let data: Vec<u8> = (0..hd).flat_map(|i| v[from(i)].to_le_bytes()).collect();
                Ok(Some(OwnedTensor {
                    ty: GgmlType::F32,
                    cols: hd,
                    rows: 1,
                    scale: 1.0,
                    data: data.into_boxed_slice(),
                }))
            }
            "attn_k.weight" if rope => {
                let t = file(suffix)?;
                anyhow::ensure!(
                    t.rows == c.n_head_kv * hd,
                    "blk.{il}.{suffix}: {} rows",
                    t.rows
                );
                let rows = (0..t.rows).map(|r| (&t, r / hd * hd + from(r % hd)));
                Ok(Some(gather(rows, t.rows)))
            }
            "attn_q.weight" => {
                let (q, g) = (file(suffix)?, file("attn_gate.weight")?);
                let n = c.n_head * hd;
                anyhow::ensure!(
                    (q.rows, g.rows, g.cols) == (n, n, q.cols),
                    "blk.{il}: attn_q {}x{}, attn_gate {}x{}, expected {n} rows each",
                    q.rows,
                    q.cols,
                    g.rows,
                    g.cols
                );
                let (q, g) = (&q, &g);
                let rows = (0..c.n_head).flat_map(|h| {
                    (0..hd)
                        .map(move |i| (q, h * hd + from(i)))
                        .chain((0..hd).map(move |i| (g, h * hd + i)))
                });
                Ok(Some(gather(rows, 2 * n)))
            }
            _ => Ok(None),
        }
    }

    /// Keeps every `repacked` tensor in RAM, for the CPU reference of `Model` (tests).
    pub fn repack_all(&mut self, c: &ModelConfig) -> anyhow::Result<()> {
        for il in 0..c.n_layer {
            for s in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
            ] {
                if let Some(t) = self.repacked(c, il, s)? {
                    self.owned.insert(format!("blk.{il}.{s}"), t);
                }
            }
        }
        Ok(())
    }

    pub fn layer(&self, il: usize, suffix: &str) -> anyhow::Result<Tensor<'_>> {
        self.lookup_layer(il, suffix, |name| self.get(name))
    }

    fn lookup_layer<T>(
        &self,
        il: usize,
        suffix: &str,
        get: impl Fn(&str) -> anyhow::Result<T>,
    ) -> anyhow::Result<T> {
        let p = self.phys_layer.get(il).copied().unwrap_or(il);
        if p != il
            && let Ok(t) = get(&format!("blk.{il}.{suffix}"))
        {
            return Ok(t);
        }
        get(&format!("blk.{p}.{suffix}"))
    }

    /// Every PTQ1_0 tensor but the token embedding (a row lookup, never a matvec) as a PTQ1_0R heap copy for the CPU
    /// integer kernels, which unpack its 2-bit codes with a shift and a mask instead of base-3 arithmetic. The copy is
    /// 34/28 of the file's bytes, read in place of them; the file's pages stay in the page cache, where the kernel can
    /// drop them. Returns the bytes copied.
    pub fn repack_ptq1_0(&mut self) -> usize {
        let mut names: Vec<String> = self
            .g
            .tensors
            .keys()
            .chain(self.mapped.keys())
            .chain(self.owned.keys())
            .cloned()
            .collect();
        names.sort();
        names.dedup();
        let mut total = 0;
        for name in names {
            if name == "token_embd.weight" || self.is_baked(&name) {
                continue;
            }
            let Ok(t) = self.get(&name) else { continue };
            if t.ty != GgmlType::PTQ1_0 || t.data.len() % 28 != 0 {
                continue;
            }
            let mut bytes = vec![0u8; t.data.len() / 28 * 34].into_boxed_slice();
            const CHUNK: usize = 28 * 512;
            bytes
                .par_chunks_mut(CHUNK / 28 * 34)
                .zip(t.data.par_chunks(CHUNK))
                .for_each(|(d, s)| crate::quant::repack_ptq1_0(s, d));
            total += bytes.len();
            let repacked = OwnedTensor {
                ty: GgmlType::PTQ1R,
                cols: t.cols,
                rows: t.rows,
                scale: t.scale,
                data: bytes,
            };
            self.owned.insert(name, repacked);
        }
        total
    }

    /// Drop the active LoRA overlays. All base projections remain available.
    pub fn clear_baked(&mut self) {
        self.baked.clear();
    }

    pub(crate) fn replace_baked(&mut self, loras: &[crate::model::Lora]) -> anyhow::Result<()> {
        self.bake_adapters(loras, true)
    }

    /// Add these adapters on top of any already baked weights.
    pub fn bake_lora(&mut self, loras: &[crate::model::Lora]) -> anyhow::Result<()> {
        self.bake_adapters(loras, false)
    }

    fn bake_adapters(&mut self, loras: &[crate::model::Lora], replace: bool) -> anyhow::Result<()> {
        let mut todo = vec![];
        for lora in loras {
            for (name, entry) in &lora.entries {
                if name.ends_with("ffn_down_exps.weight") {
                    continue;
                }
                if entry.n_expert != 1 {
                    crate::say!(
                        "lora: target {name} has {} experts, expected 1; skipping",
                        entry.n_expert
                    );
                    continue;
                }
                let base = match self.base_tensor(name) {
                    Ok(t) => t,
                    Err(_) => {
                        crate::say!("lora: target {name} not found, skipping");
                        continue;
                    }
                };
                if base.cols != entry.in_dim || base.rows != entry.out_dim {
                    crate::say!(
                        "lora: target {name} is {}x{}, adapter is {}x{}; skipping",
                        base.rows,
                        base.cols,
                        entry.out_dim,
                        entry.in_dim
                    );
                    continue;
                }
                todo.push((lora, name, entry));
            }
        }
        // Each target becomes an F32 copy: a dense model with every projection targeted needs 4 bytes a weight
        // (about 100 GB for 27B), which swapped for minutes with no message. Refuse that up front.
        let mut targets: Vec<_> = todo
            .iter()
            .map(|(_, name, e)| (name, e.in_dim * e.out_dim))
            .collect();
        targets.sort_unstable();
        targets.dedup();
        let need: u64 = targets
            .iter()
            .map(|(_, elements)| (*elements as u64) * 4)
            .sum();
        if need > 0
            && let Some(free) = crate::memory::available_ram()
        {
            let reclaim = if replace {
                self.baked.values().map(|t| t.data.len() as u64).sum()
            } else {
                0
            };
            let avail = free.saturating_add(reclaim);
            anyhow::ensure!(
                need < avail,
                "lora: the adapter targets {} tensors, which take {} MB of host RAM as F32 once \
                applied, and only {} MB is available; use an adapter with fewer targets (for example only attn_output and ffn_down)",
                targets.len(),
                need >> 20,
                avail >> 20
            );
        }
        // All targets were resolved against the base. Release old overlays only after validation,
        // before allocating replacements, so changing adapters does not require two full sets in RAM.
        if replace {
            self.clear_baked();
        }
        if !targets.is_empty() {
            crate::say!(
                "lora: applying to {} tensors ({} MB as F32)",
                targets.len(),
                need >> 20
            );
        }
        for (lora, name, entry) in todo {
            let base = self.get(name)?;
            let mut w = base.to_f32();
            let (a, b) = (&entry.a[0], &entry.b[0]);
            let (rank, in_dim) = (entry.rank, entry.in_dim);
            let mult = if lora.alpha > 0.0 {
                lora.scale * lora.alpha / rank as f32
            } else {
                lora.scale
            };
            // Row o of W += sum over r of (m * B[o][r]) * row r of A: contiguous rows, one output row per task.
            w.par_chunks_mut(in_dim).enumerate().for_each(|(o, row)| {
                for r in 0..rank {
                    let c = mult * b[o * rank + r];
                    for (wv, av) in row.iter_mut().zip(&a[r * in_dim..(r + 1) * in_dim]) {
                        *wv += c * av;
                    }
                }
            });
            let baked = OwnedTensor {
                ty: GgmlType::F32,
                cols: base.cols,
                rows: base.rows,
                scale: 1.0,
                data: w.iter().flat_map(|f| f.to_le_bytes()).collect(),
            };
            self.baked.insert(name.clone(), baked);
        }
        Ok(())
    }

    /// Unsupported quant types in draft-only layers disable MTP. Other unsupported types fail the load.
    pub fn validate(&self, n_layer: usize) -> anyhow::Result<bool> {
        let mut nextn = true;
        let iter = self
            .g
            .tensors
            .values()
            .chain(self.aux_g.into_iter().flat_map(|ag| ag.tensors.values()));
        for t in iter {
            if matches!(t.name.as_str(), "d2t" | "t2d") {
                continue;
            }
            if let Err(e) = GgmlType::from_u32(t.ty) {
                let il = t
                    .name
                    .strip_prefix("blk.")
                    .and_then(|r| r.split('.').next())
                    .and_then(|i| i.parse::<usize>().ok());
                if il.is_some_and(|il| il >= n_layer) {
                    nextn = false;
                    continue;
                }
                return Err(e).with_context(|| format!("tensor {}", t.name));
            }
        }
        Ok(nextn)
    }
}

#[cfg(target_os = "linux")]
fn madvise(p: usize, n: usize, advice: i32) {
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    unsafe { madvise(p as *mut _, n, advice) };
}
#[cfg(not(target_os = "linux"))]
fn madvise(_: usize, _: usize, _: i32) {}

/// Windows counts the file pages a process has touched as its memory, so a model on the card looked loaded twice in
/// Task Manager. Emptying the working set after the upload leaves the pages in the file cache; the ones the CPU still
/// reads come back on use. The RAM cap on the working set (`memory::cap_working_set`) is set again afterwards.
pub fn trim_working_set() {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
            fn SetProcessWorkingSetSize(p: isize, min: usize, max: usize) -> i32;
        }
        unsafe { SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX) };
        let (margin, max_ram) = crate::memory::limits();
        crate::memory::cap_working_set(crate::memory::ram_cap(margin, max_ram));
    }
}

/// Starts reading mapped bytes p..p + n into the page cache without waiting (MADV_WILLNEED).
pub fn will_need(p: usize, n: usize) {
    // One call reads at most one readahead window and silently skips the rest of its range (16 MB steps on a 4 MB
    // window read 25% of a file). The window is read_ahead_kb, 128 KB unless the system or the file system raised it.
    let (mut a, end) = (p & !4095, p + n);
    while a < end {
        let l = (end - a).min(128 << 10);
        madvise(a, l, 3);
        a += l;
    }
}

/// Bytes of the GGUF files this process has mapped now.
static MAPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the mapped model files fit in RAM with 4 GiB to spare, or the RAM reserve (`--ram-margin`) when that is
/// larger (`memory::file_fits`): then their pages stay in the page cache (`cold` is a no-op) and `preload` reads them.
/// RAM is the total, or less what other programs hold when that is known (read once: a 22 GB file on a 30 GB desktop
/// with 20 GB available thrashed the page cache when it was preloaded). `SPARK_PRELOAD=0`/`1` overrides.
pub fn fits_ram() -> bool {
    match std::env::var("SPARK_PRELOAD").ok().as_deref() {
        Some("0") => false,
        Some(_) => true,
        None => {
            static RAM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
            let ram = *RAM.get_or_init(|| {
                crate::memory::total_ram()
                    .map(|t| crate::memory::available_ram().map_or(t, |a| a.min(t)))
            });
            let (margin, max_ram) = crate::memory::limits();
            ram.is_some_and(|t| {
                let mapped = MAPPED.load(std::sync::atomic::Ordering::Relaxed);
                crate::memory::file_fits(mapped, t, margin, max_ram)
            })
        }
    }
}

/// Whether `path` is on a network file system (SMB, NFS, 9p, Ceph, Gluster or a FUSE mount), from
/// `/proc/self/mountinfo`. `preload` asks for the whole file at once: a server on the network then gets every read
/// together, and they take the link from all other programs. So such a file is read when its pages are
/// touched. `SPARK_PRELOAD=1` reads it ahead all the same.
pub fn net_fs(path: &std::path::Path) -> bool {
    if std::env::var_os("SPARK_PRELOAD").is_some() {
        return false;
    }
    let (Ok(p), Ok(mounts)) = (
        path.canonicalize(),
        std::fs::read_to_string("/proc/self/mountinfo"),
    ) else {
        return false;
    };
    net_fs_in(&p, &mounts)
}

/// `net_fs` for the text of a mountinfo file.
fn net_fs_in(p: &std::path::Path, mounts: &str) -> bool {
    fs_type_in(p, mounts).is_some_and(|t| {
        [
            "cifs",
            "smb3",
            "smbfs",
            "nfs",
            "nfs4",
            "9p",
            "ceph",
            "glusterfs",
        ]
        .contains(&t)
            || t.starts_with("fuse.")
    })
}

/// The mountinfo line of `p`'s mount: the longest mount point that is a prefix of `p` decides.
// ponytail: a mount point with a space is written with \040 and does not match, so the mount above it decides.
fn mount_line<'m>(p: &std::path::Path, mounts: &'m str) -> Option<&'m str> {
    mounts
        .lines()
        .filter_map(|l| Some((l.split_once(" - ")?.0.split(' ').nth(4)?, l)))
        .filter(|(m, _)| p.starts_with(m))
        .max_by_key(|(m, _)| m.len())
        .map(|(_, l)| l)
}

/// The file system type of `p` in the text of a mountinfo file.
fn fs_type_in<'m>(p: &std::path::Path, mounts: &'m str) -> Option<&'m str> {
    mount_line(p, mounts)?
        .split_once(" - ")?
        .1
        .split(' ')
        .next()
}

/// `p` is on a btrfs mount with `compress` or `compress-force` (the CachyOS default). A model that does not fit in RAM
/// re-reads expert pages from the drive, and each re-read decompresses: on a 7900 XTX + 9800X3D the CPU worker took
/// 11.6-12.3 ms a token instead of 5.4 on XFS, decode 48-78 tok/s instead of 76-86.
fn btrfs_compressed_in(p: &std::path::Path, mounts: &str) -> bool {
    mount_line(p, mounts)
        .and_then(|l| l.split_once(" - "))
        .is_some_and(|(_, b)| {
            let mut f = b.split(' ');
            f.next() == Some("btrfs")
                && f.nth(1)
                    .is_some_and(|o| o.split(',').any(|o| o.starts_with("compress")))
        })
}

/// The file has `chattr +m` (no compression) or `+C` (no copy-on-write, which btrfs never compresses) set.
#[cfg(target_os = "linux")]
fn uncompressed_file(p: &std::path::Path) -> bool {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn ioctl(fd: i32, req: u64, ...) -> i32;
    }
    const FS_IOC_GETFLAGS: u64 = 0x8008_6601;
    const FS_NOCOMP_FL: u32 = 0x400;
    const FS_NOCOW_FL: u32 = 0x80_0000;
    let Ok(f) = std::fs::File::open(p) else {
        return false;
    };
    let mut flags = 0u64; // the kernel writes an int; a long-sized buffer is safe either way
    unsafe {
        ioctl(f.as_raw_fd(), FS_IOC_GETFLAGS, &mut flags) == 0
            && flags as u32 & (FS_NOCOMP_FL | FS_NOCOW_FL) != 0
    }
}
#[cfg(not(target_os = "linux"))]
fn uncompressed_file(_: &std::path::Path) -> bool {
    false
}

/// Says once when a model that does not fit in RAM is on a compressed btrfs mount (`btrfs_compressed_in`).
pub fn warn_compressed_fs(path: &std::path::Path) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if fits_ram() || ONCE.is_completed() {
        return;
    }
    let (Ok(p), Ok(m)) = (
        path.canonicalize(),
        std::fs::read_to_string("/proc/self/mountinfo"),
    ) else {
        return;
    };
    if btrfs_compressed_in(&p, &m) && !uncompressed_file(&p) {
        ONCE.call_once(|| crate::say!("note: {} is on a btrfs mount with compression and the model does not fit in RAM, so \
            every page read again from the drive is decompressed first (about 2x the CPU expert time). Copy it into a \
            folder with `chattr +m` (no compression) or `chattr +C` (no copy-on-write), or onto another file system.", path.display()));
    }
}

/// Rows of a mapped table read from its file with `pread` and `O_DIRECT`, past the page cache and the file system's
/// own readahead. On ZFS a page fault in the mapped Flash-Next n-gram table starts ZFS's prefetch (up to 64 MB by
/// default), which no madvise reaches: a few scattered rows a token then read about 40 times the bytes they need
///. `SPARK_DIRECT_ROWS=1` reads this way on any file system, `0` never; by default on ZFS when the model
/// does not fit in RAM (when it fits, the preload keeps the table in the page cache).
pub struct DirectRows {
    #[cfg(target_os = "linux")]
    f: std::fs::File,
    #[cfg(target_os = "linux")]
    at: u64,
    #[cfg(target_os = "linux")]
    row: usize,
}

impl DirectRows {
    /// For the table at byte `at` of `path`, `row` bytes a row.
    #[cfg(target_os = "linux")]
    pub fn open(path: &std::path::Path, at: u64, row: usize) -> Option<DirectRows> {
        let on = match std::env::var("SPARK_DIRECT_ROWS").ok().as_deref() {
            Some("0") => false,
            Some(_) => true,
            None => {
                !fits_ram()
                    && path
                        .canonicalize()
                        .ok()
                        .zip(std::fs::read_to_string("/proc/self/mountinfo").ok())
                        .is_some_and(|(p, m)| fs_type_in(&p, &m) == Some("zfs"))
            }
        };
        if !on {
            return None;
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::OpenOptionsExt;
            // O_DIRECT differs between architectures.
            const O_DIRECT: i32 = if cfg!(any(target_arch = "aarch64", target_arch = "arm")) {
                0o200000
            } else if cfg!(any(target_arch = "powerpc", target_arch = "powerpc64")) {
                0o400000
            } else {
                0o40000
            };
            match std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(O_DIRECT)
                .open(path)
            {
                Ok(f) => {
                    crate::say!(
                        "reading rows of {} with O_DIRECT (SPARK_DIRECT_ROWS=0 maps them)",
                        path.display()
                    );
                    return Some(DirectRows { f, at, row });
                }
                Err(e) => crate::say!(
                    "O_DIRECT open of {}: {e}; its rows are read through the map",
                    path.display()
                ),
            }
        }
        None
    }

    /// Direct row reads are only supported on Linux.
    #[cfg(not(target_os = "linux"))]
    pub fn open(_path: &std::path::Path, _at: u64, _row: usize) -> Option<DirectRows> {
        None
    }

    /// The bytes of row `r`, read into `buf` (whole 4 KiB pages, as O_DIRECT needs).
    pub fn read<'b>(&self, r: usize, buf: &'b mut Vec<u8>) -> std::io::Result<&'b [u8]> {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::FileExt;
            const P: u64 = 4096;
            let o = self.at + (r * self.row) as u64;
            let a = o & !(P - 1);
            let (len, start) = (
                (((o + self.row as u64) + P - 1) & !(P - 1)) - a,
                (o - a) as usize,
            );
            buf.resize(len as usize + P as usize, 0);
            let s = buf.as_ptr().align_offset(P as usize);
            let w = &mut buf[s..s + len as usize];
            let mut n = 0;
            // The last page of the file reads short; the row is in it.
            while n < start + self.row {
                let k = self.f.read_at(&mut w[n..], a + n as u64)?;
                if k == 0 {
                    return Err(std::io::ErrorKind::UnexpectedEof.into());
                }
                n += k;
            }
            Ok(&buf[s + start..s + start + self.row])
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (r, buf);
            Err(std::io::ErrorKind::Unsupported.into())
        }
    }
}

#[test]
fn net_fs_reads_mountinfo() {
    let m = "22 1 8:2 / / rw,relatime shared:1 - ext4 /dev/sda2 rw\n\
             40 22 0:35 / /mnt/nas rw,relatime shared:20 - cifs //nas/models rw,vers=3.1.1\n\
             41 40 8:17 / /mnt/nas/local rw - xfs /dev/sdb1 rw\n\
             42 22 0:40 / /home/u/remote rw,nosuid - fuse.sshfs u@host:/ rw\n\
             43 22 8:33 / /mnt/win rw - fuseblk /dev/sdc1 rw\n";
    let on = |p: &str| net_fs_in(std::path::Path::new(p), m);
    assert!(on("/mnt/nas/a.gguf") && on("/home/u/remote/a.gguf"));
    assert!(
        !on("/mnt/nas/local/a.gguf")
            && !on("/mnt/nasty/a.gguf")
            && !on("/home/u/a.gguf")
            && !on("/mnt/win/a.gguf")
    );
}

#[test]
fn btrfs_compression_reads_super_options() {
    let m = "22 1 0:30 /@ / rw,noatime - btrfs /dev/nvme0n1p2 rw,compress=zstd:1,ssd,subvol=/@\n\
             23 22 0:31 /@m /mnt/m rw - btrfs /dev/nvme1n1p1 rw,ssd,subvol=/@m\n\
             24 22 0:32 / /mnt/x rw - xfs /dev/sdb1 rw,compress\n\
             25 22 0:33 /@f /mnt/f rw - btrfs /dev/sdc1 rw,compress-force=zstd\n";
    let on = |p: &str| btrfs_compressed_in(std::path::Path::new(p), m);
    assert!(on("/home/u/a.gguf") && on("/mnt/f/a.gguf"));
    assert!(!on("/mnt/m/a.gguf") && !on("/mnt/x/a.gguf"));
}

#[cfg(target_os = "linux")]
#[test]
fn direct_rows_read_what_the_file_holds() {
    let path = std::env::temp_dir().join(format!("spark-direct-{}", std::process::id()));
    let bytes: Vec<u8> = (0..19_017u32).map(|i| (i * 7 % 251) as u8).collect();
    std::fs::write(&path, &bytes).unwrap();
    // SAFETY: tests that read this variable run in no other thread of this binary.
    unsafe { std::env::set_var("SPARK_DIRECT_ROWS", "1") };
    // A table at an odd offset with rows that cross pages; the last row ends 4 bytes before EOF.
    let (at, row) = (13u64, 1000usize);
    let d = DirectRows::open(&path, at, row);
    unsafe { std::env::remove_var("SPARK_DIRECT_ROWS") };
    // tmpfs has no O_DIRECT before Linux 6.6; then there is nothing to check.
    if let Some(d) = d {
        let mut buf = Vec::new();
        for r in [0, 3, 4, 18] {
            let o = at as usize + r * row;
            assert_eq!(d.read(r, &mut buf).unwrap(), &bytes[o..o + row], "row {r}");
        }
    }
    std::fs::remove_file(&path).ok();
}

/// Counts a newly mapped model file; with `read`, when the files fit in RAM (`fits_ram`), a background thread starts
/// reading it into the page cache, so experts that run on the CPU do not wait for the drive on their first use
///.
pub fn preload(b: &[u8], read: bool) {
    MAPPED.fetch_add(b.len() as u64, std::sync::atomic::Ordering::Relaxed);
    let (p, n) = (b.as_ptr() as usize, b.len());
    // The thread holds no borrow: MADV_WILLNEED on a range unmapped in the meantime fails without a fault.
    if read && fits_ram() {
        PRELOADING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::thread::spawn(move || {
            // One reader per CPU, taking 2 MB pieces in file order. A page cache page lands on the NUMA node of the
            // thread that reads it, so on a two-socket host the model spreads over both nodes instead of filling the
            // first. Not measured on two nodes; `numactl --interleave=all` is the sure way (docs/HARDWARE.md#deepseek-l40s).
            let next = std::sync::atomic::AtomicUsize::new(0);
            let k = std::thread::available_parallelism().map_or(1, |k| k.get());
            std::thread::scope(|s| {
                for _ in 0..k {
                    s.spawn(|| {
                        loop {
                            let a = next.fetch_add(2 << 20, std::sync::atomic::Ordering::Relaxed);
                            if a >= n {
                                break;
                            }
                            will_need(p + a, (2 << 20).min(n - a));
                        }
                    });
                }
            });
            PRELOADING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        });
    }
}

/// Takes the bytes of an unmapped model file off the count.
pub fn unmapped(n: usize) {
    MAPPED.fetch_sub(n as u64, std::sync::atomic::Ordering::Relaxed);
}

/// `preload` threads still queueing reads.
static PRELOADING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether every read `preload` asked for is queued: from then on a readahead request for a part of the model adds
/// nothing. False until then, and always when the model does not fit in RAM.
pub fn preloaded() -> bool {
    static FITS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    PRELOADING.load(std::sync::atomic::Ordering::Relaxed) == 0 && *FITS.get_or_init(fits_ram)
}

/// Drops the whole pages of `b` (MADV_DONTNEED): bytes now on the GPU, whose host copy competes with the experts that
/// missed VRAM for page cache. Expert files exceed the page cache, so pages read once at load would otherwise outlive
/// the experts a prompt reads from it. `SPARK_COLD_KEEP` only marks them reclaimable (MADV_COLD) instead. Nothing is
/// dropped when the model fits in RAM (`fits_ram`).
pub fn cold(b: &[u8]) {
    if fits_ram() {
        return;
    }
    let (a, e) = (
        (b.as_ptr() as usize + 4095) & !4095,
        (b.as_ptr() as usize + b.len()) & !4095,
    );
    if e > a {
        madvise(
            a,
            e - a,
            if std::env::var_os("SPARK_COLD_KEEP").is_some() {
                20
            } else {
                4
            },
        );
    }
}

/// `cold` for weights a VRAM copy now serves: MADV_PAGEOUT drops the pages from the page cache too, so a model
/// larger than RAM keeps room there for the experts it still reads from the host. SPARK_NO_PAGEOUT turns it off.
pub fn drop_cached(b: &[u8]) {
    if fits_ram() || std::env::var_os("SPARK_NO_PAGEOUT").is_some() {
        return cold(b);
    }
    let (a, e) = (
        (b.as_ptr() as usize + 4095) & !4095,
        (b.as_ptr() as usize + b.len()) & !4095,
    );
    if e > a {
        madvise(a, e - a, 21);
    }
}

/// Reads ranges of mapped weights into the page cache from a background thread (`will_need`), in the order sent, so
/// a cold read keeps many drive reads in flight instead of one page fault at a time. Dropping it joins the thread.
pub struct Prefetch {
    tx: Option<std::sync::mpsc::Sender<Vec<(usize, usize)>>>,
    th: Option<std::thread::JoinHandle<()>>,
}

impl Prefetch {
    pub fn start() -> Prefetch {
        let (tx, rx) = std::sync::mpsc::channel::<Vec<(usize, usize)>>();
        let th = std::thread::spawn(move || {
            for rs in rx {
                for (p, n) in rs {
                    will_need(p, n);
                }
            }
        });
        Prefetch {
            tx: Some(tx),
            th: Some(th),
        }
    }
    /// (address, bytes) ranges of mapped weights.
    pub fn send(&self, rs: Vec<(usize, usize)>) {
        let _ = self.tx.as_ref().unwrap().send(rs);
    }
}

impl Drop for Prefetch {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(t) = self.th.take() {
            let _ = t.join();
        }
    }
}

/// Dot product with 16 independent partial sums, so the compiler vectorizes it (a single running f32 sum cannot
/// be). 32 and 64 sums measured slower.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
    let tail: f32 = ca
        .remainder()
        .iter()
        .zip(cb.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..16 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

#[cfg(target_os = "linux")]
#[test]
fn nocow_file_counts_as_uncompressed() {
    let d = std::env::temp_dir().join(format!("spark-nocow-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let f = d.join("m");
    std::fs::write(&f, b"").unwrap();
    let plain = uncompressed_file(&f);
    // Only btrfs (and a few others) take +C; elsewhere there is nothing to check.
    let set = std::process::Command::new("chattr")
        .arg("+C")
        .arg(&f)
        .status()
        .is_ok_and(|s| s.success());
    let after = uncompressed_file(&f);
    std::fs::remove_dir_all(&d).ok();
    assert!(!plain);
    if set {
        assert!(after)
    }
}
