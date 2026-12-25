//! Muse Glimmer on the main GPU engine (`GpuModel`): attention and the K/V cache on the card, and a model larger than
//! VRAM split between VRAM and RAM (`dense_split`). `MuseModel` is the CPU forward.
use super::Lm;
use crate::gpu_model::GpuModel;
use std::sync::Mutex;

/// Backend, card, and VRAM in use and in total, for the server's side panel. The model itself belongs to the chat
/// closure of `serve`.
pub type Stats = (&'static str, String, Option<(u64, u64)>);
static STATS: Mutex<Option<Stats>> = Mutex::new(None);

/// The card of the loaded Muse model as of its last prompt; None without one.
pub fn stats() -> Option<Stats> {
    STATS.lock().unwrap().clone()
}

pub struct MuseGpu<'a> {
    g: Box<GpuModel<'a>>,
    toks: Vec<u32>,
    n_ctx: usize,
}

impl<'a> MuseGpu<'a> {
    /// `n_ctx`: the trained context, which a larger `--ctx` does not go past.
    pub fn new(g: Box<GpuModel<'a>>, n_ctx: usize) -> Self {
        let n_ctx = g.ctx().min(n_ctx);
        let m = MuseGpu {
            g,
            toks: vec![],
            n_ctx,
        };
        m.note();
        m
    }

    fn note(&self) {
        let b = &self.g.gpu;
        let vram = b.mem_info().ok().map(|(f, t)| ((t - f) as u64, t as u64));
        *STATS.lock().unwrap() = Some((b.name(), b.device(), vram));
    }
}

impl Drop for MuseGpu<'_> {
    fn drop(&mut self) {
        *STATS.lock().unwrap() = None;
    }
}

impl Lm for MuseGpu<'_> {
    fn n_ctx(&self) -> usize {
        self.n_ctx
    }
    fn cached(&self) -> &[u32] {
        &self.toks
    }
    fn reset(&mut self) -> anyhow::Result<()> {
        self.toks.clear();
        self.g.reset()
    }
    fn reuse(&mut self, ids: &[u32]) -> anyhow::Result<usize> {
        let same = super::shared_prefix(&self.toks, ids);
        self.g.rewind(same)?;
        self.toks.truncate(same);
        Ok(same)
    }
    fn prefill(&mut self, ids: &[u32]) -> anyhow::Result<Vec<f32>> {
        let logits = self.g.prefill(ids);
        self.done(ids, logits)
    }
    fn step(&mut self, id: u32) -> anyhow::Result<Vec<f32>> {
        let logits = self.g.step(id);
        self.done(&[id], logits)
    }
}

impl MuseGpu<'_> {
    /// Notes the tokens fed. After an error nobody knows how many rows were written, so the next prompt starts over.
    fn done(&mut self, ids: &[u32], logits: anyhow::Result<Vec<f32>>) -> anyhow::Result<Vec<f32>> {
        match &logits {
            Ok(_) => self.toks.extend_from_slice(ids),
            Err(_) => {
                self.toks.clear();
                let _ = self.g.reset();
            }
        }
        if ids.len() > 1 {
            self.note();
        }
        logits
    }
}
