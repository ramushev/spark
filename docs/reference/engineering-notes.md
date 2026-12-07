# Engineering notes

[Overview](../../README.md) · [Development guide](../DEVELOPMENT.md)

Notes for people working on Spark's code: the developer tools, reference fixtures, the vision implementation and
the roadmap. Run commands from the repository root.

```sh
cargo test --locked
```

Tests that need a GPU or model weights return early when those are missing; a skipped test does not establish GPU
coverage. New measurements, generated reports and logs belong under `target/`.

- [Development tools](#development-tools)
- [DeepSeek reference fixtures](#deepseek-reference) · [HIP probes](#hip-microbenchmarks)
- [Vision implementation](#vision-implementation) · [Roadmap](#roadmap)
- [Benchmark method](../BENCHMARKS.md#benchmark-workflow)

## Development tools

`tools/testing/prompts/design.txt` is a fixed prompt corpus for the parity tests, not a design document.
`make_prompts.py` reads it to rebuild the same twenty parity prompts; its text is preserved byte for byte.

The table uses paths relative to `tools/`. Run commands from the repository root unless a tool's
usage says otherwise. Build output, new measurements and logs belong in `target/`.

| Group | Tools and purpose | Prerequisites |
|---|---|---|
| `benchmarks/` | `bench_compare.py` and its example config: repeat baseline/candidate runs and retain raw results; `loadtest.py`: concurrent API throughput | Spark builds and models, or a running API server |
| `benchmarks/` | `bench_2x3060.sh`, `bench_v100.sh`, `knob_matrix_v100.sh`: hardware-specific sweeps; `baseline.sh`, `mtp_bench.sh`: llama.cpp comparison runs | Matching hardware, models, and the external tools named in each script; Bash 4.3+ for the knob matrix |
| `benchmarks/` | `ds_cpu_bench.rs`, `host_attn_bench.rs`, `pin_bench.rs`: focused expert, attention and transfer benchmarks; `hip/`: ROCm kernel probes | Rust; CUDA for `pin_bench`, ROCm for `hip/` |
| `benchmarks/prompts/` | Prose, code, structured and natural-text benchmark inputs | Used by comparison scripts and model tests |
| `diagnostics/` | `gguf_dump.rs`: inspect model metadata; `tok_ids.rs`: inspect tokenizer output; `ds_run.rs`: CPU reference inference and tracing | Rust and a GGUF model |
| `testing/` | `parity.py`: teacher-forced parity; `greedy24.py`: end-to-end greedy comparison; `selfparity.py`: llama.cpp batch/decode agreement | Spark, a model, and llama-server |
| `testing/` | `consistency.py`: attribute cross-backend differences; `kld_compare.py`: compare log-probability files | Existing result files; NumPy for `kld_compare.py` |
| `testing/` | `test_bench_compare.py`, `test_kld_compare.py`, `test_web_dashboard.cjs`: regression tests for the benchmark runner, file comparison and web UI | Python; NumPy for KLD tests; Node.js for web tests |
| `testing/` | `gen_chat_fixtures.py`, `gen_token_fixtures.py`, `gen_fixtures.py`, `gen_tq_fixtures.cpp`: regenerate independent test expectations; `make_prompts.py`: rebuild `prompts.json` from fixed inputs | llama.cpp tools, GGUF Python package/NumPy, or external reference C++ headers as noted in each generator |
| `testing/deepseek_ref/`, `testing/glm_ref/` | Reference prompts, token/template expectations and numerical results; DeepSeek reference generators and trace comparisons | Committed fixtures are read by Rust tests; regeneration needs the corresponding external reference tools |
| `codegen/` | `gen_spirv.sh`: compile Vulkan shaders; `gen_tables.py`, `gen_tq_lut.py`: extract Rust quantization tables | `glslc`, or the reference headers specified in the scripts |
| `models/` | `convert_eagle3_to_gguf.py`: offline EAGLE3 conversion, including PyTorch `.bin`; `requant_mtp_q4_0.py`: Q8_0-to-Q4_0 requantization and optional MTP-only extraction | NumPy; PyTorch for `.bin` checkpoints |
| `profiling/` | `ncu_gemv.sh` and `ncu_summary.py`: capture and summarize CUDA kernel traffic and timings | NVIDIA Nsight Compute, a CUDA-capable GPU, Spark and a model |

`tools/benchmarks/bench_v100.sh` appends new runs to `target/v100-results.md` and
`target/v100-bench.jsonl` by default. Its third argument selects another report path.
Promote reviewed measurements into [Benchmarks](../BENCHMARKS.md#benchmark-workflow).

Rust utilities remain Cargo example targets, for example:

```sh
cargo run --release --example gguf_dump -- model.gguf
python3 tools/benchmarks/bench_compare.py --help
python3 -I tools/testing/test_bench_compare.py
python3 -I tools/testing/test_kld_compare.py
node --test tools/testing/test_web_dashboard.cjs
```

<a id="deepseek-reference"></a>

## DeepSeek reference fixtures

Greedy output from llama.cpp b12116 (CUDA build, `--cpu-moe -ngl 99 -c 4096`, IQ2_XXS GGUF) on an RTX 3060 12 GB,
30 GB RAM. `run_ref.sh` starts `llama-server`, sends the prompts in `prompts.txt` to `/completion` with
`temperature 0, top_k 1, n_predict 64, n_probs 5`, and writes `ref_N.json` (text, token ids, top-5 logprobs, timings).

Prompts are sent raw, with no chat template. Speed on this box is cold-cache and I/O bound: prompt 0.5-0.9 tok/s,
decode 0.3-1.5 tok/s. Generated logs and new reference runs go under `target/deepseek-ref/`;
the committed reference outputs remain the historical comparison data.

Run `tools/testing/deepseek_ref/run_ref.sh` or `tools/testing/deepseek_ref/run_long_ref.sh` from the repository root.
Set `LLAMA_BIN_DIR` to the folder containing `llama-server` and `SPARK_MODEL` to the GGUF before running
`run_ref.sh` or `run_long_ref.sh`. `SPARK_REF_OUT` overrides the output directory, and
`SPARK_GPU_LOCK` optionally selects the shared GPU lock file.


## HIP microbenchmarks

Device-side probes behind the decisions in [the HIP backend notes](backend-notes.md#hip). Build and run with the ROCm compiler; they need no model and
no Spark binary:

```sh
hipcc --offload-arch=gfx1201 -O3 tools/benchmarks/hip/wmma_rate.cpp -o target/wmma_rate
./target/wmma_rate
hipcc --offload-arch=gfx1201 -O3 tools/benchmarks/hip/wmma_rescale.cpp -o target/wmma_rescale
./target/wmma_rescale
```

- `deltanet.cpp`: the gated delta-rule scan (`deltanet_seq`) alone, at the 35B model's shape, with the variants that
  were tried against it: fewer, fatter lanes, two accumulators a dot sum, the loop's address math hoisted into
  pointer increments, and two ablations (the per-token `expf`, the two warp reductions). All of them are neutral or
  slower; the reads are free (a variant that re-reads token 0 every step is as fast), and the reductions plus the
  exp are the only parts with headroom — which is the chunked WY form's job, not a rearrangement of the scan. The
  file's header carries the numbers.
- `wmma_rate.cpp`: the matrix-core instruction rate of the two operand types, operands in registers, so the numbers
  are the instruction rate and not memory bandwidth. On RX 9070 XT (gfx1201): f16 57 TMAC/s, int8 137 TMAC/s.
- `wmma_rescale.cpp`: the inner-loop shape of the prefill GEMM (`gemm_q`: 2x2 tiles of 16x16, four 16-deep k-steps per
  BK = 64, fragments from shared memory), as f16 and as int8 with the epilogue the integer weight formats need. The
  int8 instruction is twice as fast on its own (0.35x the time) but the per-16-weight rescale takes it to 6.6x the f16
  time even written SoA with 8 rows contiguous per lane, which is why the HIP backend keeps the f16 matrix-core path.


<a id="vision-implementation"></a>

## Vision implementation and validation

### Layout

```
src/vision/mod.rs        VisionSpec, mmproj discovery/validation, registry
src/vision/mmproj.rs     CLIP GGUF metadata + tensor access
src/vision/image.rs      decode, data URL/HTTP fetch, smart resize, normalize
src/vision/projector.rs  VisionProjector struct + Qwen3VL encoder
src/vision/prompt.rs     image spans, placeholder expansion, token embeddings/positions
```

Dependencies: `image` (png/jpeg/webp) and `base64`. Reuse `ureq` for remote URLs. Both are already in
the local cargo cache.

### Projector interface

```rust
pub struct PreprocessedImage { pub width: usize, pub height: usize, pub rgb: Vec<f32> } // interleaved RGB

pub struct VisionProjector {
    pub cfg: ClipConfig,
    pub model: ClipModel,
}

impl VisionProjector {
    pub fn preprocess(&self, image: &image::RgbImage) -> anyhow::Result<PreprocessedImage>;
    pub fn count_tokens(&self, width: usize, height: usize) -> anyhow::Result<(usize, usize)>;
    pub fn encode(&self, img: &PreprocessedImage) -> anyhow::Result<Vec<Vec<f32>>>; // merged_tokens x projection_dim
    pub fn image_token_count(&self, img: &PreprocessedImage) -> anyhow::Result<usize>;
    pub fn positions(&self, start: usize, width: usize, height: usize) -> Vec<[i32; 4]>;
}
```

`count_tokens` returns the number of merged image tokens (`nx * ny / merge^2`) and the token grid
(`nx/merge`, `ny/merge`).

### Qwen3-VL projector

The mmproj metadata is `clip.projector_type=qwen3vl_merger`, `clip.vision.image_size=768`,
`patch_size=16`, `spatial_merge_size=2`, `image_mean/std=[0.5; 3]`, `use_gelu=true`. The tensor set is
`v.patch_embd.weight`, `v.patch_embd.weight.1`, `v.patch_embd.bias`, `v.position_embd.weight`,
`v.blk.N.{ln1,ln2,attn_qkv,attn_out,ffn_up,ffn_down}.{weight,bias}`, `v.post_ln.{weight,bias}`,
`mm.0.{weight,bias}`, `mm.2.{weight,bias}`.

Pipeline:

1. Smart resize: preserve aspect ratio, align to `patch_size * merge = 32`, keep pixel count in
   `[8*32*32, 4096*32*32]`; bilinear resize with align-corners like `mtmd_image.cpp`.
2. Normalize RGB to `(v/255 - mean) / std`, keep interleaved RGB `[w][h][c]`.
3. Patch conv 16x16 stride 16, two convs summed; add patch bias. Tensor `v.patch_embd.weight` is
   `[16,16,3,1024]` and `.1` the same, row order `(kx, ky, c)`.
4. Resize `v.position_embd.weight` from 48x48 to `(nx, ny)` with bilinear + antialias
   (`ggml_interpolate` defaults), add to patches.
5. LayerNorm (not RMS) pre-LN if present; 24/27 blocks: LayerNorm -> fused QKV -> M-RoPE (vision,
   2-D: first 16 pairs y, next 16 x) -> softmax attention -> output projection + bias -> residual;
   LayerNorm -> FFN up/GELU/down -> residual. NORMAL LayerNorm and exact tanh GELU.
6. Post LayerNorm. Rearrange patches into 2x2 merged blocks: within a block the 4 patch features are
   `(h1=0,w1=0), (h1=0,w1=1), (h1=1,w1=0), (h1=1,w1=1)`, i.e. row-major. Blocks are ordered
   `(h2, w2)` row-major.
7. `mm.0` (4*n_embd -> 4*n_embd) + GELU + `mm.2` (4*n_embd -> projection_dim). Deepstack features are
   concatenated when metadata enables them.

Positions for the text model come from `mtmd_image_tokens_get_decoder_pos`: image tokens start at the
placeholder position `p0`; `t = p0`, `x = p0 + i % nx`, `y = p0 + i / nx`, `z = 0`; text resumes at
`p0 + max(nx, ny)`.

### Text-model integration

- `ModelConfig.mrope_sections` parses `{arch}.rope.dimension_sections`.
- `State.rope_pos` is the M-RoPE position of the next token; `State.pos` remains the KV row. Image tokens
  advance the KV row by one but the RoPE position by `max(nx, ny)`.
- `Model::step_embed` feeds a precomputed embedding at explicit positions; text-only `step` is unchanged.
- `generate --image` and `chat --image` load the projector, encode the images, expand `<image>`, and feed the
  prompt through `feed_prompt`.
- `serve` parses OpenAI `image_url` blocks and Anthropic `image` blocks (base64 or URL); `Msg` carries the
  image URLs and the template renders one `<image>` placeholder per image. An `http(s)` image is fetched only
  from public addresses: the host's addresses are checked when each connection is made, so also for every
  redirect, and loopback, private, link-local, 100.64.0.0/10 and reserved addresses are refused, also when
  written as IPv4-mapped, NAT64 or 6to4 IPv6 addresses; `SPARK_ALLOW_PRIVATE_IMAGE_URLS=1` turns the address
  check off for a trusted local setup. With `HTTP(S)_PROXY`/`ALL_PROXY` set, image downloads go through the
  proxy like the server's other downloads (`NO_PROXY` applies): the proxy's own address is allowed, the image
  host is checked before connecting but resolved again by the proxy, so a DNS answer that changes in between is
  not caught, and redirects are not followed. The chat page has an attach button, drag/paste, previews and sends
  `image_url` blocks with the message.
- GPU image prompts: prefill on the CPU, copy the CPU state into the GPU's KV/recurrent buffers
  (`GpuModel::load_state`), then decode on the GPU. The CPU prefill does the full M-RoPE; the GPU only needs
  the text RoPE offset (`GpuModel::rope_offset`), so no CUDA/Vulkan M-RoPE kernel is needed.
- `tests/gpu_model.rs::gpu_image_prefill_matches_cpu` checks the CPU prefill logits against the GPU on
  CUDA and Vulkan, the KV-row/RoPE-offset split, and that decoding names the image color. It runs on the
  default model (whose sibling `mmproj-F16.gguf` is found by `find_sibling`) or `SPARK_MODEL`.
- Gemma 4 `generate --image` builds `<|image>` + soft tokens + `<image|>`, feeds the projector rows
  through `Gemma4Model::step_embed_opt` (no sqrt(n_embd) scaling, matching embedding batches) and
  decodes greedily.
- `tests/vision.rs::gemma4v_*` compare the encoder with `llama-mtmd-debug -p encode -n 96` for white and
  red images, and check the 40-token preprocessing floor (64x64 -> 336x336 -> 7x7 tokens).
- `tests/vision.rs::gemma4uv_*` do the same for the unified projector (96x96 -> 2x2 tokens; sum and
  edge values match llama.cpp, and 64x64 still grows to 336x336/49 tokens).
- Dense Gemma 4 text layers (no expert router) are supported, so the 0.8B unified GGUF can be loaded
  and driven with the uv projector; the 0.8B community checkpoint is a toy model, so the numeric
  projector check is the meaningful parity test.
- Gemma 4 `chat`/`serve` encode each image once, expand the message's `<image>` markers, reuse the KV
  prefix while the rendered conversation extends it, and decode greedily. `serve` is API-only (no web
  chat page) and rejects tools (the text template supports them, but the server does not parse calls yet);
  it needs `--model` because the `--models-dir` picker goes through `ModelConfig`.
- Still to do: a GPU-native image prefill (chunked, with per-row M-RoPE) for long prompts.

### Validation

- Golden embeddings from `llama-mtmd-debug -m <text> --mmproj <mmproj> -p encode --image <file>`.
- First target: `qwen3.5-2b` + `qwen3.5-2b-mmproj.gguf` (24 blocks, 1024 hidden, F32 patch/position,
  BF16 block weights).
- Second: `Qwen3.6-35B-A3B` mmproj-F16 (27 blocks, 1152 hidden).
- Gemma 4: `gemma-4-26B-A4B` mmproj-F16 (`gemma4v`) and `gemma-4-unified-0.8B-tiny` mmproj-f16
  (`gemma4uv`, 48x48 conv patch, 3840-wide embedder, 2048 projection) with its Q2_K text GGUF.
- Unit tests: smart resize, bilinear/antialias resize, normalization, patch merge order, M-RoPE vision
  pairs, position mapping.


## Roadmap

> **Note:** everything in this roadmap is planned, but new things such as new architectures and new models have
> higher priority than the roadmap. When a new model comes out, we support it first and then come back here.

The roadmap is not only the owner's decision: it actively takes ideas from the community. Open an issue or comment
on one to suggest an item or to move one up.

Every change keeps single-user greedy output unchanged by default and must match llama.cpp in `tools/testing/parity.py`
before it ships.

### Serving

- **vLLM-style serving for MoE models on a lot of RAM and little VRAM.** vLLM and SGLang expect the whole model in
  VRAM; nobody serves many users well from a machine with a big RAM pool and a small card. We want to be the first:
  continuous batching where the experts of a batch step are read once for all requests, a resident expert set that
  follows what the batch uses, and the misses split between CPU threads and PCIe staging. Single-request speed must
  not drop.
- **Automatic shared prefix caching.** Requests that start with the same tokens (a system prompt, a tool list, a long
  document) reuse one KV prefix instead of each reading it again.
- **Tensor parallelism and multi-node serving.** Split one model across GPUs by tensor, not only by layer, and run a
  model across more than one machine.

### Performance

- **Prefill on low-end hardware.** On a small card with the experts in RAM, prefill is the slowest part and the main
  thing users feel. Layer-major prefill (each expert goes to the card once per prompt, not once per chunk), faster CPU
  expert kernels and better overlap of PCIe copies with compute.
- **Inkling 2.** Large optimization pass on prefill, decode and VRAM use.
- **Vulkan on par with CUDA.** Vulkan is still clearly slower than CUDA on the same card. The two backends should be
  close to equal for every supported model.
- **Cold start from disk.** When a model is larger than both VRAM and RAM, the first prompt is limited by page-cache
  and disk reads. Read ahead in the order the forward needs, and keep the hot experts in memory.

### Backends

- **Apple Silicon (Metal).** A Metal backend for M-series Macs with unified memory.

### Features

- **Better MCP support** in the chat page and the server.
- **Embedding and rerank pipelines** with OpenAI-compatible endpoints.
- **Non-LLM modalities** beyond the current image input.

### Model formats

- **More than GGUF.** Today the main models load only from GGUF. Load Hugging Face Safetensors directly, and the
  common quantized formats: FP8, AWQ, GPTQ and EXL2.
