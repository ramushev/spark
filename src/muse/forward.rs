//! Muse Glimmer forward, mirroring llama.cpp `src/models/muse-glimmer.cpp`. A chunk of consecutive tokens runs layer
//! by layer; decode is a chunk of one. Matvecs go to the GPU for the matrices that fit there, attention scores too
//! for a prompt chunk; one token's attention runs on the CPU.
use super::MuseConfig;
use crate::deepseek::mat::{
    Mat, attn_rows, matvec_many, matvec_rows, matvec_rows_sets, swiglu_chunk, vec_f32,
};
use crate::deepseek::ops::{rms_norm, rms_norm_w};
use crate::gguf::Gguf;
use crate::kolibri::forward::head_group;
use crate::ops::{sigmoid, silu};
use anyhow::{Result, ensure};
use half::f16;
use half::slice::HalfFloatSliceExt;
use rayon::prelude::*;

/// Epsilon of the norms after attention and after the FFN; the others use the file's.
const POST_EPS: f32 = 1e-8;

struct Layer<'a> {
    attn_norm: Vec<f32>,
    /// Q, K, V and the output gate: they all read the normed input.
    qkvg: [Mat<'a>; 4],
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    out: Mat<'a>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Mat<'a>,
    up: Mat<'a>,
    down: Mat<'a>,
    post_ffw_norm: Vec<f32>,
}

pub struct MuseModel<'a> {
    pub cfg: MuseConfig,
    tok_embd: Mat<'a>,
    out_norm: Vec<f32>,
    out_w: Mat<'a>,
    layers: Vec<Layer<'a>>,
    /// f16 K and V rows per layer and K/V head.
    k: Vec<Vec<Vec<f16>>>,
    v: Vec<Vec<Vec<f16>>>,
    /// Position of the first row the sliding-window layers still hold.
    first: usize,
    /// The tokens in the cache.
    pub toks: Vec<u32>,
}

/// (cos, sin) of each pair's angle at `pos`.
fn rope_tab(pos: usize, n: usize, base: f32) -> Vec<(f32, f32)> {
    (0..n / 2)
        .map(|i| {
            let t = pos as f32 * base.powf(-2.0 * i as f32 / n as f32);
            (t.cos(), t.sin())
        })
        .collect()
}

/// Llama's RoPE of one head: dimension 2i pairs with 2i + 1 (`LLAMA_ROPE_TYPE_NORM`).
fn rope(x: &mut [f32], tab: &[(f32, f32)]) {
    for (p, &(c, s)) in x.chunks_exact_mut(2).zip(tab) {
        let (a, b) = (p[0], p[1]);
        p[0] = a * c - b * s;
        p[1] = a * s + b * c;
    }
}

impl<'a> MuseModel<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        let cfg = MuseConfig::from_gguf(g)?;
        let (n, qw, kw) = (
            cfg.n_embd,
            cfg.n_head * cfg.head_dim,
            cfg.n_head_kv * cfg.head_dim,
        );
        let mat = |name: &str, cols: usize, rows: usize| -> Result<Mat<'a>> {
            let m = Mat::load(g, name)?;
            ensure!(
                (m.cols, m.rows) == (cols, rows),
                "{name} is {} x {}, expected {cols} x {rows}",
                m.cols,
                m.rows
            );
            Ok(m)
        };
        let vec = |name: &str, len: usize| -> Result<Vec<f32>> {
            let v = vec_f32(g, name)?;
            ensure!(
                v.len() == len,
                "{name} has {} values, expected {len}",
                v.len()
            );
            Ok(v)
        };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let m = |s: &str, c, r| mat(&format!("blk.{il}.{s}.weight"), c, r);
            let v = |s: &str, l| vec(&format!("blk.{il}.{s}.weight"), l);
            layers.push(Layer {
                attn_norm: v("attn_norm", n)?,
                qkvg: [
                    m("attn_q", n, qw)?,
                    m("attn_k", n, kw)?,
                    m("attn_v", n, kw)?,
                    m("attn_gate", n, qw)?,
                ],
                q_norm: v("attn_q_norm", cfg.head_dim)?,
                k_norm: v("attn_k_norm", cfg.head_dim)?,
                out: m("attn_output", qw, n)?,
                post_attn_norm: v("post_attention_norm", n)?,
                ffn_norm: v("ffn_norm", n)?,
                gate: m("ffn_gate", n, cfg.n_ff)?,
                up: m("ffn_up", n, cfg.n_ff)?,
                down: m("ffn_down", cfg.n_ff, n)?,
                post_ffw_norm: v("post_ffw_norm", n)?,
            });
        }
        let rows = vec![vec![vec![]; cfg.n_head_kv]; cfg.n_layer];
        Ok(MuseModel {
            tok_embd: Mat::load_host(g, "token_embd.weight")?,
            out_norm: vec("output_norm.weight", n)?,
            out_w: mat("output.weight", n, cfg.n_vocab)?,
            layers,
            k: rows.clone(),
            v: rows,
            first: 0,
            toks: vec![],
            cfg,
        })
    }

    pub fn reset(&mut self) {
        for h in self.k.iter_mut().chain(&mut self.v).flatten() {
            h.clear();
        }
        self.first = 0;
        self.toks.clear();
    }

    /// Keeps the first `n` cached tokens. False, and nothing changes, when the window of the next token starts
    /// before the rows the sliding layers still hold.
    pub fn truncate(&mut self, n: usize) -> bool {
        if n >= self.toks.len() {
            return n == self.toks.len();
        }
        if self.first > (n + 1).saturating_sub(self.cfg.n_swa) {
            return false;
        }
        for il in 0..self.cfg.n_layer {
            let first = if self.cfg.swa[il] { self.first } else { 0 };
            for h in self.k[il].iter_mut().chain(&mut self.v[il]) {
                h.truncate((n - first) * self.cfg.head_dim);
            }
        }
        self.toks.truncate(n);
        true
    }

    /// Makes the cache a proper prefix of `ids`, the longest there is, and returns its length.
    pub fn reuse(&mut self, ids: &[u32]) -> usize {
        let same = self
            .toks
            .iter()
            .zip(ids)
            .take_while(|(a, b)| a == b)
            .count()
            .min(ids.len().saturating_sub(1));
        if self.truncate(same) {
            return same;
        }
        self.reset();
        0
    }

    /// Drops rows no window reaches. Two windows stay, so that a next turn can go back past a reply (`truncate`).
    fn prune(&mut self) {
        let (keep, hd) = (2 * self.cfg.n_swa, self.cfg.head_dim);
        if self.toks.len() - self.first <= 2 * keep {
            return;
        }
        let first = self.toks.len() - keep;
        let n = (first - self.first) * hd;
        for il in (0..self.cfg.n_layer).filter(|&il| self.cfg.swa[il]) {
            for h in self.k[il].iter_mut().chain(&mut self.v[il]) {
                h.drain(..n);
            }
        }
        self.first = first;
    }

    /// `f(row, out)` on every `n_embd` wide row of `x`.
    fn rows(&self, x: &[f32], f: impl Fn(&[f32], &mut [f32]) + Sync) -> Vec<f32> {
        let n = self.cfg.n_embd;
        let mut o = vec![0f32; x.len()];
        o.par_chunks_mut(n)
            .zip(x.par_chunks(n))
            .for_each(|(o, x)| f(x, o));
        o
    }

    /// Attention output, before its norm, of the `nt` tokens from position `p0`; `h`: a normed row a token.
    fn attention(&mut self, il: usize, h: &[f32], p0: usize, nt: usize) -> Vec<f32> {
        let (cfg, l) = (&self.cfg, &self.layers[il]);
        let (nh, nkv, hd, swa) = (cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.swa[il]);
        let (qw, kw) = (nh * hd, nkv * hd);
        let mut q = if nt == 1 {
            matvec_many(&l.qkvg, h, 0)
        } else {
            matvec_rows_sets(&l.qkvg.map(|m| (m, 0)), h, nt)
        };
        let gate = q.split_off(nt * (qw + 2 * kw));
        let v = q.split_off(nt * (qw + kw));
        let mut k = q.split_off(nt * qw);

        let norm_heads = |x: &mut [f32], per_tok: usize, w: &[f32]| {
            x.par_chunks_mut(per_tok).enumerate().for_each(|(t, x)| {
                let tab = if swa {
                    rope_tab(p0 + t, hd, cfg.rope_base)
                } else {
                    vec![]
                };
                let mut y = vec![0f32; hd];
                for x in x.chunks_exact_mut(hd) {
                    rms_norm_w(x, w, cfg.eps, &mut y);
                    if swa {
                        rope(&mut y, &tab);
                    }
                    x.copy_from_slice(&y);
                }
            });
        };
        norm_heads(&mut q, qw, &l.q_norm);
        norm_heads(&mut k, kw, &l.k_norm);
        for (rows, store) in [(&k, &mut self.k[il]), (&v, &mut self.v[il])] {
            for (i, r) in rows.chunks_exact(hd).enumerate() {
                store[i % nkv].extend(r.iter().map(|&x| f16::from_f32(x)));
            }
        }

        let (ks, vs) = (&self.k[il], &self.v[il]);
        let first = if swa { self.first } else { 0 };
        let from = |pos: usize| {
            if swa {
                (pos + 1).saturating_sub(cfg.n_swa)
            } else {
                0
            }
        };
        // A prompt chunk goes to the GPU, with the K/V heads of a position side by side.
        let on_gpu = (nt > 4 && l.qkvg[0].gpu.is_some())
            .then(|| {
                let lo = from(p0);
                let side_by_side = |hs: &[Vec<f16>]| -> Vec<u16> {
                    let mut o = Vec::with_capacity((p0 + nt - lo) * kw);
                    for r in lo - first..p0 + nt - first {
                        for h in hs {
                            o.extend_from_slice(h[r * hd..(r + 1) * hd].reinterpret_cast());
                        }
                    }
                    o
                };
                attn_rows(
                    &q,
                    &side_by_side(ks),
                    &side_by_side(vs),
                    p0 - lo,
                    nt,
                    nh,
                    nkv,
                    hd,
                    if swa { cfg.n_swa } else { 0 },
                )
            })
            .flatten();
        let mut att = on_gpu.unwrap_or_else(|| {
            let (per, scale) = (nh / nkv, 1.0 / (hd as f32).sqrt());
            let mut att = vec![0f32; nt * qw];
            // A task takes up to three query heads of one K/V head, as many as `head_group` reads the keys once for.
            let mut tasks = vec![];
            for (i, o) in att.chunks_mut(per * hd).enumerate() {
                for (j, o) in o.chunks_mut(3 * hd).enumerate() {
                    tasks.push((i, (i * per + 3 * j) * hd, o));
                }
            }
            tasks.into_par_iter().for_each(|(i, at, o)| {
                let (pos, g) = (p0 + i / nkv, i % nkv);
                let r = (from(pos) - first) * hd..(pos + 1 - first) * hd;
                head_group(
                    &q[at..at + o.len()],
                    &ks[g][r.clone()],
                    &vs[g][r],
                    hd,
                    scale,
                    o,
                );
            });
            att
        });
        att.par_iter_mut()
            .with_min_len(4096)
            .zip(&gate)
            .for_each(|(a, &g)| *a *= sigmoid(g));
        matvec_rows(&l.out, &att.chunks_exact(qw).collect::<Vec<_>>())
    }

    /// SwiGLU FFN of `nt` normed rows, before its norm.
    fn ffn(&self, il: usize, h: &[f32], nt: usize) -> Vec<f32> {
        let l = &self.layers[il];
        // On the GPU a chunk is one expert that every token picks with weight 1: no round trip of the wide rows.
        if nt > 4
            && [l.gate, l.up, l.down].iter().all(|m| m.gpu.is_some())
            && let Some(y) = swiglu_chunk(
                &[l.gate],
                &[l.up],
                &[l.down],
                &[(0..nt).map(|t| (t, 0, 1.0)).collect()],
                h,
                1,
                0.0,
            )
        {
            return y;
        }
        let nff = self.cfg.n_ff;
        let mut a = if nt == 1 {
            matvec_many(&[l.gate, l.up], h, 0)
        } else {
            matvec_rows_sets(&[(l.gate, 0), (l.up, 0)], h, nt)
        };
        let u = a.split_off(nt * nff);
        a.par_iter_mut()
            .with_min_len(4096)
            .zip(&u)
            .for_each(|(a, u)| *a = silu(*a) * u);
        matvec_rows(&l.down, &a.chunks_exact(nff).collect::<Vec<_>>())
    }

    /// Feeds consecutive tokens; the logits of the last one when `want`.
    fn forward(&mut self, toks: &[u32], want: bool) -> Vec<f32> {
        let (n, nt, p0, eps) = (self.cfg.n_embd, toks.len(), self.toks.len(), self.cfg.eps);
        let mut x = vec![0f32; nt * n];
        x.par_chunks_mut(n).zip(toks).for_each(|(o, &t)| {
            let mut e = vec![0f32; n];
            self.tok_embd.row_into(t as usize, &mut e);
            rms_norm(&e, eps, o);
        });
        // The residual plus the normed output of a block.
        let add = |m: &Self, x: &[f32], y: &[f32], w: &[f32]| {
            let mut o = m.rows(y, |y, o| rms_norm_w(y, w, POST_EPS, o));
            o.iter_mut().zip(x).for_each(|(o, x)| *o += x);
            o
        };
        for il in 0..self.cfg.n_layer {
            let h = self.rows(&x, |x, o| rms_norm_w(x, &self.layers[il].attn_norm, eps, o));
            let a = self.attention(il, &h, p0, nt);
            x = add(self, &x, &a, &self.layers[il].post_attn_norm);
            let h = self.rows(&x, |x, o| rms_norm_w(x, &self.layers[il].ffn_norm, eps, o));
            let f = self.ffn(il, &h, nt);
            x = add(self, &x, &f, &self.layers[il].post_ffw_norm);
        }
        self.toks.extend_from_slice(toks);
        self.prune();
        if !want {
            return vec![];
        }
        let mut h = vec![0f32; n];
        rms_norm_w(&x[(nt - 1) * n..], &self.out_norm, eps, &mut h);
        let mut logits = vec![0f32; self.cfg.n_vocab];
        self.out_w.matvec(&h, &mut logits);
        let (scale, cap) = (self.cfg.logit_scale, self.cfg.softcap);
        for l in &mut logits {
            *l *= scale;
            if cap > 0.0 {
                *l = cap * (*l / cap).tanh();
            }
        }
        logits
    }

    pub fn step(&mut self, tok: u32) -> Vec<f32> {
        self.forward(&[tok], true)
    }

    /// Feeds prompt tokens in chunks of `SPARK_DS_CHUNK` (default 256); the logits of the last one.
    pub fn prefill(&mut self, toks: &[u32]) -> Vec<f32> {
        let chunk = std::env::var("SPARK_DS_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256);
        self.prefill_by(toks, chunk)
    }

    /// `prefill` with an explicit chunk size.
    pub fn prefill_by(&mut self, toks: &[u32], chunk: usize) -> Vec<f32> {
        let (mut logits, mut left) = (vec![], toks.len());
        for c in toks.chunks(chunk.max(1)) {
            left -= c.len();
            logits = self.forward(c, left == 0);
            crate::term::prefilled(c.len());
        }
        logits
    }
}

#[test]
fn rope_turns_neighbouring_pairs() {
    let mut x = [1.0, 0.0, 1.0, 0.0];
    rope(&mut x, &rope_tab(1, 4, 10000.0));
    let want = [1f32.cos(), 1f32.sin(), 0.01f32.cos(), 0.01f32.sin()];
    assert!(
        x.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6),
        "{x:?}"
    );
}
