pub mod calibrate;
pub mod host_attn;
pub mod memory;
pub mod term;

/// Platform spelling of the application's data and cache directory.
pub const APP_DIR_NAME: &str = if cfg!(windows) { "Spark" } else { "spark" };

/// `--ctx` when it was given on the command line, else 0. The models outside the main engine (Inkling 2, Hy4, GLM,
/// DeepSeek, Gemma 4) read it through [`ctx_limit`].
pub static CTX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Prompt plus reply limit of a model outside the main engine: `--ctx`, else the trained context from the GGUF.
pub fn ctx_limit(trained: usize) -> usize {
    match CTX.load(std::sync::atomic::Ordering::Relaxed) {
        0 => trained,
        n => n,
    }
}
pub mod backend;
pub mod chat;
pub mod config;
pub mod cpu_moe;
pub mod cpu_worker;
pub mod cuda;
pub mod deepseek;
pub mod dense_split;
pub mod expert_cache;
pub mod expert_map;
pub mod gemma4;
pub mod gguf;
pub mod gigachat4;
pub mod glm;
pub mod gpu_model;
pub mod grammar;
mod hardware;
pub mod hf;
pub mod hip;
pub mod hy4;
pub mod inkling2;
pub mod kolibri;
pub mod kv_turbo;
pub mod mcp;
pub mod model;
pub mod muse;
pub mod ngram;
pub mod ops;
pub mod pi;
pub mod quant;
mod ram_residency;
pub mod raon;
pub mod request_log;
pub mod serve;
pub mod tls;
pub mod tokenizer;
pub mod vision;
pub mod vulkan;
pub mod weights;
