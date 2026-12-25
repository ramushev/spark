//! Muse Glimmer (`muse-glimmer`): a dense decoder with sandwich norms, a sigmoid gate on the attention output, and
//! three sliding-window layers with RoPE for every full-attention layer without it. Text only.
//! Mirrors llama.cpp `src/models/muse-glimmer.cpp`.
pub mod chat;
pub mod forward;
pub mod gpu;

use crate::gguf::{Gguf, Value};
use anyhow::{Context, ensure};

pub const ARCH: &str = "muse-glimmer";

/// Epsilon of the norms after attention and after the FFN; the others use the file's.
pub const POST_EPS: f32 = 1e-8;

/// A Muse model that holds one sequence: `forward::MuseModel` on the CPU, `gpu::MuseGpu` on the main GPU engine.
pub trait Lm {
    /// Prompt plus reply limit.
    fn n_ctx(&self) -> usize;
    /// The tokens in the K/V cache.
    fn cached(&self) -> &[u32];
    fn reset(&mut self) -> anyhow::Result<()>;
    /// Makes the cache a proper prefix of `ids` and returns its length.
    fn reuse(&mut self, ids: &[u32]) -> anyhow::Result<usize>;
    /// Feeds tokens; the logits after the last one.
    fn prefill(&mut self, ids: &[u32]) -> anyhow::Result<Vec<f32>>;
    fn step(&mut self, id: u32) -> anyhow::Result<Vec<f32>>;
}

/// How many cached tokens `ids` starts with, short of all of `ids`: its last token is fed again for the logits.
fn shared_prefix(cached: &[u32], ids: &[u32]) -> usize {
    let same = cached.iter().zip(ids).take_while(|(a, b)| a == b).count();
    same.min(ids.len().saturating_sub(1))
}

#[derive(Debug, Clone)]
pub struct MuseConfig {
    pub n_layer: usize,
    /// Prompt plus reply limit: `--ctx`, else the trained context.
    pub n_ctx: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_vocab: usize,
    /// Always 0: `spark bench` reports the expert cache of the models that have one.
    pub n_expert: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub n_swa: usize,
    /// Sliding-window layers. Only these rotate their queries and keys.
    pub swa: Vec<bool>,
    pub logit_scale: f32,
    /// The logits become `softcap * tanh(logits / softcap)`; 0 is off.
    pub softcap: f32,
}

impl MuseConfig {
    pub fn from_gguf(g: &Gguf) -> anyhow::Result<Self> {
        let k = |s: &str| format!("{ARCH}.{s}");
        let u = |s: &str| -> anyhow::Result<usize> {
            Ok(g.get(&k(s))?.as_u64().with_context(|| k(s))? as usize)
        };
        let f = |s: &str| -> anyhow::Result<f32> { g.get(&k(s))?.as_f32().with_context(|| k(s)) };
        let opt_f = |s: &str| g.meta.get(&k(s)).and_then(Value::as_f32);

        let n_layer = u("block_count")?;
        let (n_embd, n_head, n_head_kv) = (
            u("embedding_length")?,
            u("attention.head_count")?,
            u("attention.head_count_kv")?,
        );
        ensure!(
            n_layer > 0 && n_embd > 0 && n_head > 0 && n_head_kv > 0 && n_head % n_head_kv == 0,
            "{ARCH}: bad shape: {n_layer} layers, width {n_embd}, {n_head} heads, {n_head_kv} K/V heads"
        );
        let head_dim = match g.meta.get(&k("attention.key_length")) {
            Some(v) => v.as_u64().context("attention.key_length")? as usize,
            None => n_embd / n_head,
        };
        ensure!(
            head_dim > 0 && head_dim % 2 == 0,
            "{ARCH}: bad head size {head_dim}"
        );
        if let Some(v) = g.meta.get(&k("attention.value_length")) {
            ensure!(
                v.as_u64() == Some(head_dim as u64),
                "{ARCH}: key and value heads of different sizes"
            );
        }
        let n_swa = u("attention.sliding_window")?;
        ensure!(n_swa > 0, "{ARCH}: attention.sliding_window is 0");
        // A flag a layer, or a period whose last layer has full attention (4 when absent, as llama.cpp).
        let period = |p: usize| (0..n_layer).map(|il| p == 0 || il % p + 1 < p).collect();
        let swa: Vec<bool> = match g.meta.get(&k("attention.sliding_window_pattern")) {
            None => period(4),
            Some(Value::Arr(a)) => {
                ensure!(
                    a.len() >= n_layer,
                    "{ARCH}: sliding_window_pattern has {} entries for {n_layer} layers",
                    a.len()
                );
                a[..n_layer]
                    .iter()
                    .map(|v| match v {
                        Value::Bool(b) => *b,
                        v => v.as_u64().unwrap_or(0) != 0,
                    })
                    .collect()
            }
            Some(v) => period(v.as_u64().context("sliding_window_pattern")? as usize),
        };
        let emb = g
            .tensors
            .get("token_embd.weight")
            .context("missing tensor token_embd.weight")?;
        Ok(MuseConfig {
            n_layer,
            n_ctx: crate::ctx_limit(u("context_length")?),
            n_embd,
            n_ff: u("feed_forward_length")?,
            n_head,
            n_head_kv,
            head_dim,
            n_vocab: emb.dims[1] as usize,
            n_expert: 0,
            eps: f("attention.layer_norm_rms_epsilon")?,
            rope_base: opt_f("rope.freq_base_swa")
                .or(opt_f("rope.freq_base"))
                .unwrap_or(10000.0),
            n_swa,
            swa,
            logit_scale: f("logit_scale")?,
            softcap: opt_f("final_logit_softcapping").unwrap_or(0.0),
        })
    }
}
