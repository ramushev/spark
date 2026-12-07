# Backend requirements and device reports

[Overview](../../README.md) · [Hardware guide](../HARDWARE.md)

Start with the requirements and measured coverage. A result on one card does not validate its whole series.

- [GPU requirements and validation](#gpu-support)
- [AMD Vulkan troubleshooting](#amd-vulkan)
- [Experimental HIP backend](#hip) · [HIP requirements](#hip-requirements)
- [DeepSeek on two L40S GPUs](#deepseek-l40s) (unvalidated setup)

<a id="gpu-support"></a>

## GPU requirements and validation

Spark CUDA measurements on Windows cover the RTX 4070 Ti SUPER (Ada, 16 GB). See the [dense comparison](benchmark-records.md#pc-performance) and [three MoE tiers](benchmark-records.md#three-tiers).

### Compiles, not run

| GPU class | Arch | Backend | What is checked |
| --- | --- | --- | --- |
| Turing | sm_75 | CUDA | `cargo test` compiles the whole source with NVRTC for sm_75, with and without `MMA_FMA` (`nvrtc_compiles_full_source_for_sm75`). |
| Volta | sm_70 | CUDA | Same with an NVRTC 12.x (`nvrtc_compiles_full_source_for_sm70`); skipped on CUDA 13. |

### Not supported

| GPU | Why |
| --- | --- |
| Intel Arc | Vulkan driver has no `shaderFloat64`. |
| NVIDIA Pascal and older (CUDA) | No tensor cores. Use `--backend vulkan`; not tested. |
| GPUs without Vulkan 1.3 and subgroup size 32 or 64 | The Vulkan backend needs both. |

### Architecture tiers (CUDA)

| Arch | Matrix multiply | Int8 GEMM | Async copy | Shared memory per block |
| --- | --- | --- | --- | --- |
| sm_80 and newer | `mma.m16n8k16` | yes | `cp.async` | 100 KB or more |
| sm_75 | `mma.m16n8k8` (two steps per k16); cards without tensor cores (TU116/TU117: the GTX 16 series, MX450/MX550, T400-T2000, CMP 30HX) take `MMA_FMA` with native `__dp4a` int8 prefill GEMM (IQ2_XS and IQ2_S included) and `fma.rn.f16x2` prefill attention. `SPARK_GEMM_FMA=1` selects that path on any sm_75 card, `SPARK_NO_DP4A=1` keeps f16 GEMMs, `SPARK_GEMM_TC=1` keeps `m16n8k8` | `__dp4a` on TU11x (`MMA_FMA`), no on tensor-core sm_75 | register copy | 64 KB |
| sm_70 | `mma.m8n8k4` (`GEMM_TC`), or CUDA-core FMA with `SPARK_GEMM_FMA=1` | no | register copy | 96 KB opt-in |

<a id="gpu-add-your-gpu"></a>

### Add your GPU

Open an issue or PR with the following details:

1. The first lines of output (`cuda device ...` or `vulkan: ...`), which name the GPU, driver and capabilities.
2. `spark bench --model <gguf> --gpu --pp 512,4096 --tg 128 --reps 3` and the model file name.
3. `cargo test --release` result (or the failing test names), and `spark check --backend vulkan --model <gguf>` for
   Vulkan.
4. Anything that failed: the exact error text.


<a id="amd-vulkan"></a>

## AMD Vulkan troubleshooting

AMD GPUs can use Vulkan (`--backend vulkan`) or the experimental HIP path described below.
Needs a Vulkan 1.3 driver and subgroup size 32 or a fixed subgroup size 64. The wave64 path has been tested on
Radeon VII (Vega 20) with RADV Mesa 26.0.8. It runs the same int8 kernels as wave32: each 64-lane subgroup is split
into two logical 32-lane warps. The optimized batched-prefill path can differ from token-by-token inference at near
ties; `--chunk 0` uses token-by-token prefill when closer agreement with the CPU reference matters more than prompt
processing speed.

### First line of the output

Every run on Vulkan starts with a line like:

```
vulkan: AMD Radeon RX 9070 XT (radv Mesa 26.2.5), device-coherent memory yes, cooperative matrix f16 yes int8 no, conditional rendering yes
```

- `device-coherent memory` must be `yes` for models whose experts do not all fit in VRAM (see below).
- `cooperative matrix` speeds up prefill. `int8 no` is normal on RDNA. Without it, prefill attention uses a
  shared-memory tiled fallback; the `_dp` GEMM kernels still run without tensor cores.
- `conditional rendering` lets decode recover when the CPU expert worker is slow. With `no`, a slow worker is an error.

### Known issues

**Slow decode with experts on the CPU, and "GPU waits for the CPU expert worker that timed out and resumed: N".**
While the CPU computes the experts that are not in VRAM, the GPU polls a small mailbox buffer for the answer. On AMD the
GPU caches that buffer unless it comes from device-coherent memory (`VK_AMD_device_coherent_memory`), and then it misses
the answer and waits until it gives up. RADV hides the extension on RDNA4 (RX 9000) unless the driconf option
`radv_device_coherent_memory` is set. Spark sets it before it opens Vulkan (unless you set it yourself) and prints a
warning when an AMD GPU still has no device-coherent memory. If the first line says `device-coherent memory no`, send
the output of `vulkaninfo | grep -i coherent`. A few resumed waits on a busy CPU are normal; hundreds are not.

**The GPU resets during a long prefill.** amdgpu resets a submission that runs for more than 10 s. Prefill submits
each layer separately, and attention within a chunk is split into smaller submits once its query-key work passes a
budget (`SPARK_VK_ATTN_BUDGET`, query-key pairs per slice, 0 turns slicing off). The default is 268435456 with
cooperative matrices and 33554432 without them (RDNA2 and older: the startup line says `prefill attention: tiled`),
where a pair costs about 8 times more. If it still happens, set a smaller budget (halve it) or try a smaller `--chunk`.

**"the forward pass produced NaN or infinite logits".** Seen once on Qwen3-Next 80B with a 15K prompt. Rerun with
`SPARK_NAN_TRACE=1`, which prints per-layer magnitudes and the first layer with a non-finite value, and attach the
output.

**A model split over two cards (`--device 0,1`) is slower than expected.** Each card waits while the other works, and
amdgpu clocks it down in those gaps. `echo high > /sys/class/drm/cardN/device/power_dpm_force_performance_level` (as
root, for each card; `auto` restores the default) keeps the clocks up: 44 to 57 tok/s decode in one two-card report.
The per-device times that `generate` prints on a split show whether a card is slow.

**Load fails for lack of VRAM.** The desktop on the same card takes memory, and the driver's free-memory estimate can
be more than it will allocate. Lower `--ctx`, use `--kv q8`, or a smaller `--chunk`.

### Switches for testing

Environment variables for diagnosis and comparisons:

- `SPARK_VK_NO_COOP`: no cooperative matrices.
- `SPARK_VK_ATTN_BUDGET=N`: query-key pairs of prefill attention per submit (default 268435456 with cooperative matrices, 33554432 without; 0 disables slicing).
- `SPARK_VK_DP_OLD`: use the old per-query prefill attention fallback instead of the tiled one (A/B and rollback).
- `SPARK_VK_NO_COND`: no conditional rendering.
- `SPARK_VK_DP4=0` or `1`: whether the GEMM of quantized weights uses int8 dot products when the card has no int8 cooperative matrices. By default it does when the driver says the card has them in hardware, and always on RADV. A card without them (Vega 10, gfx900) on another driver takes the float GEMM, as llama.cpp does: the AMD proprietary driver emulates them so slowly that the float GEMM is about 11x faster (Windows, prompt 30 vs 340 tok/s). On RADV a gfx900 card keeps the int8 GEMM it had before 1.4.2, because with the float GEMM a Vega 64 hung in long agentic runs; whether the float GEMM was the cause is not confirmed on a Vega yet. The float GEMM packs the prompt activations to f16 and now clamps them to ±65504 instead of overflowing to inf; on an RTX 3060 with this path forced, Qwen3.6-35B-A3B Q5_K_M on a 10.5k-token tool-call prompt has no traced activation above 521 (`SPARK_NAN_TRACE=0`), far below the f16 limit, and its greedy output matches CUDA and the int8 GEMM.
- `SPARK_VK_NO_TQ`: no separate transfer queue for expert uploads.
- `SPARK_VK_SMEM_LIMIT=49152`: treat the device as allowing this much workgroup shared memory. The AMD proprietary driver reports 32768 on an RX 9070 XT although the card has 64 KB; Spark raises that to 49152 itself with this driver (RDNA3/4 and GCN such as Vega; no kernel needs more). For any other card that reports too little, set it by hand. Do not set it above what the card really has.
- `radv_device_coherent_memory=false`: undo the RADV option Spark sets.

If one of these makes a problem go away, say which one in the report.

### What to send in an issue

- GPU model, OS, driver and version (Mesa version on Linux).
- The output of `vulkaninfo --summary`.
- The full output of the failing command, including the first `vulkan:` line.
- If decode is slow: `spark bench --model <file> --gpu --backend vulkan --pp 1024 --tg 128` with the same model.


<a id="hip"></a>

## Experimental HIP backend

`--backend hip` runs the same `src/cuda/kernels.cu` on an AMD card through HIP, without `hipcc`, ROCm headers or a C++
build step: the kernels are compiled at run time by hiprtc and launched through the HIP runtime, both loaded by name
(`libamdhip64.so`, `libhiprtc.so`), the way `src/cuda` loads NVRTC. `cargo build --release` is the whole build.

**Status: experimental.** Brought up on an RX 9070 XT (gfx1201, ROCm 7.2.3). With `--fixed-experts --mtp 0`
(deterministic placement, no speculative verify) the greedy output is **bit-identical to the Vulkan backend** on the
four local models tried (Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B, Qwen3.5-9B dense, Qwen3.8-27B dense) for the decode
path, and on the batched prefill path 4 of 5 long prose prompts (64-79 tokens) agree token for token on the 35B
(head_dim 128), 2 of 2 on the dense 9B and 1 of 2 on the dense 27B: the fifth 35B prompt flips at a near-tie after
ten tokens, because the matrix cores sum a 16-deep dot product in a different order than Vulkan does (all 5 agree
with the P·V product left on the CUDA cores), and the 27B flips on its first token with either attention path — at
head_dim 256 it takes 16-key tiles where Vulkan goes deeper, so its softmax and P·V sum over more steps. With the
calibrated MTP drafts on (3 on this machine, 1 on Vulkan) the two backends verify different batch shapes, so 1 of
those 7 probes flips too. HIP's prefill attention is pinned to a CPU f32 reference to 2e-4 by
`hip::tests::attn_prefill_matches_cpu`. Pipeline coverage varies by model forward; the Inkling 2 sections below describe the later pinned-ring
and side-stream work.

### What runs

Everything the Vulkan backend runs, through the same kernels:

| | HIP | Vulkan (same machine, same model) |
|---|---|---|
| Prefill, pp 1024 / 4096, calibrated | 1104 / 2993 tok/s | 1097 / 2325 tok/s |
| Decode, tg 48, calibrated | 209 / 219 tok/s | 199 / 163 tok/s |
| Qwen3.8-27B dense, pp 1024, prefill / decode | 784 / 39.1 tok/s | 508 / 35.3 tok/s |

Qwen3.6-35B-A3B UD-Q4_K_XL (first rows) and Qwen3.8-27B UD-IQ3_S, `--ctx 4096 --vram-margin 256`, one process each,
`calibrate` run for each backend (chunk 4096; HIP picks `--mtp 3`, Vulkan `--mtp 1`). Each cell is pp / the decode that
follows it, so the second value is throughput at that depth. The pp 1024 row runs first in the process, before expert
placement has settled, so it understates both backends (1577-2072 tok/s was measured for HIP there when it was not the
first row); pp 4096 is the honest short-prompt number and is 1.29x Vulkan's. Decode is within a few percent in either
direction — the spread over repeated runs is larger than the difference, because each backend finds its own expert
placement and that moves the MTP draft acceptance. A dense model's prefill is 1.5x ahead and its decode 11% ahead.

`serve` works too, checked on Qwen3.5-9B: `GET /v1/models`, non-streaming and streaming (`stream: true`) chat
completions, and the prompt cache across turns (`prompt_tokens_details.cached_tokens` on a follow-up request).

### Long prompts

Prefill degrades with prompt depth on both backends (attention is the only depth-dependent term), and the prefill
attention now runs both of its products on the card's matrix cores (below). Its per-position cost is now below
Vulkan's, which is where the depth-dependent deficit used to be.

Qwen3.6-35B-A3B UD-Q4_K_XL, `--mtp 0 --reps 1 --vram-margin 256`, KV `f16`, `--fixed-experts` (two runs where a
range is given, one process each):

| pp | HIP | Vulkan | HIP, everything on the CUDA cores (`SPARK_HIP_WMMA=0`) |
|---|---|---|---|
| 8192 | 2647-2666 tok/s | 2148-2152 tok/s | 1303-1308 tok/s |
| 32768 | 2026-2029 tok/s | 1661 tok/s | 776-794 tok/s |
| 131072 | 872 tok/s | 731 tok/s | (not run) |
| decode at 8k / 32k / 128k | 68-73 / 64 / 48 tok/s | 71-72 / 68 / 44 tok/s | 74 / 64-65 / - |

Fitting the per-token cost against depth gives a slope of 4.7 ns per position over 8k -> 32k (6.3 over 8k -> 128k)
for HIP against 5.6 (7.3) for Vulkan and 20-21 for HIP with the attention on the CUDA cores: **3.4x on prefill at
depth** (pp 32k 794 -> 2029 tok/s, pp 8k 1308 -> 2647, same placement in the same build), the score product worth 2x
of it (pp 32k 794 -> 1677) and the P·V product the rest (1677 -> 2029). HIP is now ahead of Vulkan at every depth
tried — 1.23x at 8k, 1.22x at 32k, 1.19x at 128k — and at parity or ahead on decode; the earlier numbers in this file
(pp 32k 720 tok/s, pp 128k 173, gen 80.8, slope 33 ns) were taken on the CUDA cores and are the ones to compare
against. `--chunk 0`-style token-by-token prefill is still not the answer, but a shorter `--ctx` and `--kv q8` both
buy expert slots back.

Two caveats on the numbers: `--fixed-experts` only means "same residents, no re-placement during the run", so the
spread between two runs of the same build was up to 10% before the P·V port (1502 vs 1677 at 32k) — expert placement
and host page-cache state, not the kernel — and has been under 1% since (2029 vs 2026), which is itself a sign of how
much of the prefill used to wait on the CPU-side copies; and a prompt's depth cost is the fit over the two depths,
not either point. A 128k prompt costs more VRAM in
the KV cache than a 16 GB card has left over for experts, so the run above streams most of them from host memory.

### How it works

- `src/hip/compat.h` is prepended to `kernels.cu`: it supplies the CUDA intrinsics the source uses (`__shfl_*_sync`,
  `__ballot_sync`, `__dp4a`, `__byte_perm`, `__vsub4`, `__vadd4`, `__nanosleep`, `__trap`, the f16 conversions) with
  their AMD equivalents, and sets `__CUDA_ARCH__` to the pre-Volta level so the source takes its portable paths:
  per-lane shared loads instead of `ldmatrix`, plain copies instead of `cp.async`, and the CUDA-core multiplicands
  instead of `mma.sync`.
- The kernels compile as **wave32** (lane = `threadIdx.x & 31`), which is the default wavefront size on RDNA and the
  assumption the CUDA source already makes about a warp. The backend refuses a device that reports a 64-wide wave.
- **Matrix cores**: the prefill GEMM (`gemm_q` in `kernels.cu`) takes an AMD branch under `GEMM_WMMA`: `D[16x16] +=
  A * B^T` through `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12` (the gfx11 form on RDNA3). Both operands are rows
  of 16 halves, which is exactly how the kernel stages X (positions) and W (output rows) in shared memory — no
  transpose, and the same tile loop and epilogue shape as the CUDA path. A warp owns 32x32 outputs (2x2 tiles) in the
  big-tile kernel and 16x16 in the small-tile one; a lane supplies 8 halves of its own row of each operand (gfx12
  splits the k dimension across the two half-waves) and holds 8 results, column `lane & 15`, rows `8*(lane>>4) + i`.
  `SPARK_HIP_WMMA=0` falls back to the CUDA-core multiplications: 737 -> 1684 tok/s prefill at pp 1024 on the RX 9070
  XT, and 5 of 6 prompts bit-identical between the two.
- **Matrix-core prefill attention** (`attn_prefill_t`): the same WMMA computes both products. Q·Kᵀ is one 16-query
  x 16-key instruction against the 16-half `qs`/`ks` rows; P·V takes A = P from a half staging tile (the `ps` tile the
  Volta path already had, unused on HIP until now, written from the softmax registers as half pairs) and B = Vᵀ read
  down a column of the `vs` tile (`spark_ld_wmma_t`, one half a key apart, since that operand's rows are head
  dimensions).
  Both results land in AMD's layout — 8 a lane, rows `8*(lane>>4) + i`, column `lane & 15` — rather than the m16n8k16
  layout the softmax, the causal mask and the epilogue are written for, so each 16x16 result tile is staged in f32
  and read back as `s[ng][2h + e] == S[warp*16 + g + 8h][ng*8 + 2t + e]` (scores) or `o[d][2r + e]` (P·V). One warp
  staging tile serves both stages (`FA_BQ` x (`FA_BKL` + 8) floats, 6-10 KiB added to the block's dynamic shared
  memory), and it is why head_dim 256 prefill takes 16 keys a step (`FA_BK_FOR`, as on Turing's 64 KB blocks): 32
  keys would need 78 KiB of a block's 64. `SPARK_HIP_WMMA=0` runs the same numerics on the CUDA cores; the
  CPU-reference test covers both.
- The CUDA-core P·V path (`ldsm4t` + `mma16816`) is still there for `SPARK_HIP_WMMA=0` and for CUDA, and it is
  worth knowing how it is shaped: on HIP it reads the two halves of a transposed register as *adjacent* keys, which is
  what the `ldmatrix.trans` fragments mean. An emulation that read them two rows apart (every even key counted twice,
  every odd one never) shipped with the first HIP commit: it moved no token on the short prompts the parity checks
  used, and on the batched prefill it made every long prompt disagree with Vulkan. `hip::tests::
  attn_prefill_matches_cpu` pins it now.
- `src/cuda/kernels.cu` keeps one source for both backends: the few places that cannot be shared are behind
  `#if SPARK_HIP` (f16 conversions, the per-lane fragment loads, `mma884`, the KV f16x2 math, the L2 prefetch hint),
  so the CUDA build's preprocessed source is unchanged.
- The code object is cached in `$XDG_CACHE_HOME/spark/<hash>.amdgcn`, keyed by the source, the `gfx` target
  and the hiprtc version.
- `calibrate --backend hip` measures chunk, MTP drafts and the short-prompt threshold on this machine and writes
  `spark-<model>-hip.json`; later runs read it, as they do for the other backends.
- Large `htod`s go through a 64 MB pinned ring (the DMA reads it while the host fills the next region), so expert
  streaming does not stop the CPU side; small copies are queued asynchronously on the same stream, and `memset` is
  stream-ordered (the null-stream `hipMemset` could land after a copy queued for the same buffer).

<a id="hip-requirements"></a>

### Requirements

- A ROCm runtime with hiprtc: `libamdhip64.so` and `libhiprtc.so` on the loader path, in `/opt/rocm/lib`, or named by
  `SPARK_HIP` and `SPARK_HIPRTC`. The card must be RDNA (wave32, gfx10+); head_dim 256 prefill attention uses a
  16-key tile because a 32-key tile needs 72 KiB of shared memory and a block may use 64 KiB.
- The device's `gfx` target is read from the driver's device properties; `SPARK_HIP_ARCH=gfx1201` overrides it.

### Switches

- `SPARK_HIP_SYNC=1` waits after every launch, so a hardware exception names the kernel that raised it.
- `SPARK_HIP_TRACE=1` names every launch before it goes out (grid, block, shared memory).
- `SPARK_HIP_GRAPH=0` runs the forward every time instead of capturing it (capture is on by default, +5% decode).
- `SPARK_NO_GRAPH=1` turns capture off for both GPU backends.
- `SPARK_HIP_WMMA=0` uses the CUDA-core multiplications in the prefill GEMM and in both products of the prefill
  attention instead of the matrix cores.
- `SPARK_DS_FAST_KERNELS=0` runs Inkling 2 on the older attention and controller kernels (see "Faster Inkling 2
  kernels" below); `1` forces the faster ones under `--fixed-experts` too.

### Why the prefill GEMM does not use int8 matrix cores

The CUDA backend runs integer weight types as int8 `mma.sync` because NVIDIA's int8 tensor cores are 2-4x its f16 ones
and its layout puts each lane's 4 results over 2 rows and 2 columns, so the per-16-weight scale and min the K-quants
carry cost 2 multiplications a result. On RDNA4 both premises fail:

- `v_wmma_i32_16x16x16_iu8` is only **2x** `v_wmma_f32_16x16x16_f16` (137 vs 57 TMAC/s on gfx1201,
  `tools/benchmarks/hip/wmma_rate.cpp`).
- AMD's WMMA layout gives a lane 8 results in 8 *different rows*, so the scale of each result is different and the
  rescale costs ~8 scalar operations per result — per 16-key group, not once per GEMM.

Measured in the kernel's own inner-loop shape (`tools/benchmarks/hip/wmma_rescale.cpp`): int8 without its epilogue runs in 0.35x
the time of f16, with a vector-friendly rescale 6.6x *slower*, with the layout the source uses 13-16x slower. The
integer path cannot pay for itself here, so `GEMM_TC` stays 0 on HIP and the prefill GEMM dequantizes to f16 in shared
memory and runs on the f16 matrix cores, which is what puts it ahead of the Vulkan backend.

That verdict is about GGUF K-quants dequantized on the fly, and there is a known way out of it: **repack the weights**.
Another HIP engine runs int8 matrix cores for prompt experts on gfx12 (fused prefill, on by default for its own IQ3_S,
IQ3_XXS and Q2_0 packs) and measures a 4K prompt 1,612 -> 1,353 ms (+19.1%, 8-8.5% at 16K/32K), because a pack can be
laid out for the fragment (A = 16 weight rows, so a lane's eight results share one token's activation scale) instead
of the per-16-weight K-quant rescale that kills it here. Doing that in this engine would mean a repack pass and our own
pack format — a project, not a kernel — but it is the shape of the evidence that would reopen `GEMM_TC`.

### What is left, measured

Profiled on the same 35B prefill (`rocprofv3 --kernel-trace`, pp 4096): 54% of the kernel time is the quantized
prefill GEMM (already on the matrix cores), 12% the gated delta-rule scan `deltanet_seq`, 10% the prefill attention
(ported), and nothing else above 3%. Of a decode step's wall time, ~90% is not GPU at all — `moe_combine` spends most
of its time waiting on the CPU expert worker, which is an expert-tier question, not a kernel one.

`deltanet_seq` is the one kernel left worth a look, and it has now been measured properly rather than guessed at
(`tools/benchmarks/hip/deltanet.cpp`, which times the scan alone at the 35B's shape):

- its per-token latency (~1750 cycles) is **not** memory: a variant that re-reads token 0's q/k/v every step, so the
  reads stay in L1, runs just as fast (1.00x), even though the scan as written re-reads them from 128 blocks.
- no rearrangement of the scan wins: 32 floats a lane instead of 16 (half the blocks, one wave on 60 CUs) is 0.81x,
  hoisting the loop's `tok * stride` address math into pointer increments is 0.93x, splitting the dot-product
  accumulators is 0.96x, combinations worse.
- the parts with headroom are the two dependent warp-reduction rounds (1.33x if both are removed, wrong results) and
  the per-token `expf(g)` for the decay (1.12x). Both are properties of the *sequential* recurrence: they only go
  away with the chunked WY/UT-transform form (a small triangular inverse plus a few matmuls over a chunk), which
  wants f32 for the state and therefore does not get tensor cores.

Since the whole kernel is 12% of prefill, that rewrite's ceiling is ~4% of prefill. Left alone deliberately, and
another engine that implemented it (chunked scans on the gfx11 matrix cores in `gdn_tc.cuh` and the gfx12 ones in
`gdn_wmma12.inc`, both MIT), measured exactly that: its recurrence is 1.6x faster on an RDNA3 iGPU for a **1.4-2.1%**
gain in whole-prompt time (its own published notes). There it is off by default because the rounding differs from the
token-by-token FP32 scan, and on CUDA it is 0.73-0.87x, i.e. slower.

### Next

1. A side stream for `beside`, so expert uploads overlap with compute in prefill (the run-to-run spread collapsing
   from 10% to 1% with the faster attention says the copies now wait on the CPU less than they used to).
2. Decode on an MoE model: the expert residency policy, not a kernel. That is where the multi-x is.

### Inkling 2 decode

Inkling 2 Mini UD-Q4_K_XL, 9070 XT, X470 (PCIe 3.0) with dual-channel DDR4 (36 GB/s read), `bench --pp 512 --tg 64`.
The core layers (6..18, run three times) and the prelude keep all 128 experts in VRAM as slabs. What does not fit runs
as hybrid layers: the host routes, the GPU runs the cached experts and the CPU the rest. These are the coda, layers
20-23 of which are Q8_0 at 8.5 MB an expert.

| | 18 slabs (desktop holds 3.3 GB) | 22 slabs (desktop idle) |
|---|---|---|
| before | 34.5 tok/s | 48.2 tok/s |
| after | 39.5 tok/s | 51.8 tok/s |

A token at 18 slabs: 13.5 ms of kernels, then ~9 ms of CPU experts (32 of the coda's 48, 260 MB at 29 GB/s, near the
DRAM limit). What changed, largest first:

- Copying a missed expert up for one use cost 2.5 ms and the CPU 0.25 ms. The share controller balanced the two sides'
  times, but a layer has about six misses, so it settled on one copy in most layers and a sync in every one. `plan`
  now picks the split from the measured cost of one expert on each side (`stage_count`): here, no copies.
- The VRAM cache froze with what prefill touched first. `Dev::admit` gives a slot to an expert used more often than
  the coldest resident one. The coda routes are skewed (100 experts out of 768 take 60-67% of the uses), and layers
  18-19 went from about 9 to 15 of their 16 uses on the GPU. Q8_0 layers cannot take NVFP4 slots, and no VRAM is left.
- The core passes run as one graph in the hybrid step (`core_graph`): 0.8 ms.

#### The expert pool

Since then, every layer keeps only its most used experts in VRAM (`inkling2/forward/pool.rs`), and a decode token
never comes back to the host:

- `ink_route` routes on the device, and `ink_slots` looks each expert up in the layer's slot table. An expert that
  is not in VRAM goes to the CPU worker (`worker.rs`) through the mailbox of `cpu_worker`, with the routing and
  the activation. `ink_ffn_sum_mb` waits for the worker's sum only in a layer run that missed. The token is one
  graph.
- After each token the routing counts (decayed per token) decide the placement. Up to 4 missed experts go into free
  slots and 2 into the slots of less used ones. The long counts are saved as
  `~/.cache/spark/inkling2-profile-*.f32` when the model goes, and they place the next load.
- A prompt chunk runs from the same slots. The chunk's other experts are copied into 32 staging slots a pool, in
  rounds, before the GEMMs run.

| 12 GB weight budget, desktop holds 3 GB | pp 512 | pp 4096 | decode |
|---|---|---|---|
| slabs and hybrid layers (above) | 443 tok/s | 438 tok/s | 39.8 / 38.9 tok/s |
| pool, no profile yet | 329 | 378 | 49.7 / 55.7 |
| pool, profile of one earlier run | 436 | 426 | 60.5 / 58.9 |

Decode after the prompt of each column. At this budget the pool holds 68% of each layout's experts and keeps 98% of
a token's expert uses in VRAM; the CPU worker takes 1.8 ms a token. Greedy text is no longer bit-identical to
Vulkan: the placement decides which experts round on the CPU. `--fixed-experts` keeps the slabs and is.
`SPARK_INK_SLABS=1` keeps the slabs and pools only the layers they leave out.

#### Prompt chunks of 2048 rows

A prompt chunk copies each layer run's missing experts into the staging slots, and a chunk of 256 rows already
touches most of a layer's 128 experts, so the copies repeated every 256 tokens. Prompt chunks now have 2048 rows
(`SPARK_DS_PF_TOKENS`); the scratch costs about 0.55 GB of VRAM per 1024 rows, and the chunk halves when it does
not fit. 9.5 GB weight budget, desktop at 2.2 GB, `bench --pp 512,4096 --tg 32`:

| rows | pp 512 | pp 4096 | decode | peak VRAM, card |
|---|---|---|---|---|
| 256 | 265 tok/s | 278 tok/s | 49.5 tok/s | 13.47 GB |
| 2048 | 387 | 767 | 48.9 | 14.61 GB |
| 4096 | 393 | 891 | 48.8 | 15.48 GB |

At 2048 rows a core layer run still misses 40-45 of the ~125 experts it uses (6-7% of the uses); most of those
serve 9 or more rows.

The missed experts are copied on a second stream (`Backend::htod_side`) into two halves of the staging slots: the
residents run while the first two rounds copy in, then each round runs while the next one fills the other half.
pp 4096 went from 775 to 834 tok/s (same routing profile, greedy text unchanged); with the copies left out it would
be 1105. What is left is the host's copy into the pinned ring (one thread, about 10 GB/s; more threads did not help)
and the routing read at each layer, before which no copy can start.

`SPARK_INK_PIN=1` page-locks the pooled experts in the mapped file (`hipHostRegister`, read-only; 15.8 GB in
1.8 s), so the staging copies and the pool's swaps between tokens are DMAs from the file's pages: pp 4096 855 tok/s,
decode 51-53. It keeps that much RAM locked while the model is loaded, so it is not the default. 64 or 96 staging
slots instead of 32 were slower (838, 823): each one is a pool slot less.

Left: `ink_mix` runs 120 times a token at 12 µs in one workgroup (about 1 ms, but a faster reduction order breaks the
bit parity with Vulkan), and a first run without a profile.

#### Faster Inkling 2 kernels

By default HIP runs Inkling 2 on the kernels that the CUDA backend uses only with two cards (`InkFlags`): the
key-parallel prompt attention `ink_attn_prefill_128_kp16`, the tiled loop controllers for prompt chunks and the
128-key decode attention `ink_attn_128`. They sum in another order than the older kernels, so greedy text can differ
from the older kernels and from Vulkan at a near tie. `--fixed-experts` keeps the older kernels, and its output stays
bit-identical to Vulkan. `SPARK_DS_FAST_KERNELS` switches them as on CUDA.

The prompt attention was 54% of the kernel time of a 4096-token prompt. With the faster set, `bench --pp 512,4096
--tg 64`, alternating runs with a browser open on the desktop:

| | pp 4096 | decode |
|---|---|---|
| older kernels | 701, 908, 1001 tok/s | 51-62 tok/s |
| faster kernels | 1531, 1648, 1686 tok/s | 52-66 tok/s |

### Credits

The compatibility shim follows the structure and several implementations of a `hip_compat/intrinsics.hpp` shim (MIT)
that runs CUDA-shaped kernels on the same wave32 targets; see [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).

The two matrix-core ports in this backend were written independently and turned out to match work already in that engine, in
a different design:

- **Prompt attention on the matrix cores**: their `src/kernels/cuda/qsa_prompt_attn.cu` has the same instruction for
  gfx11 and gfx12 with the fragment layout noted here (`A` lane l holds `A[l % 16][(l / 16) * 8 + i]`, gfx11
  `D[2i + l / 16][l % 16]`), default on gfx12 Linux but tied to an int8 KV cache and to keeping q and p as FP16
  hi+lo parts; it is 7.2-7.5x their portable kernel and +31% prompt throughput at 8.8K tokens. This backend's version
  works on an f16 KV cache and reuses the CUDA-era m16n8k16 softmax by staging the scores, at ~2x the prefill
  attention and +22-35% prefill at depth.
- **A chunked gated delta-rule scan** (`gdn_chunk.cu`, `gdn_tc.cuh`, `gdn_wmma12.inc`): the rewrite this backend
  measured and declined, with their own numbers agreeing with the estimate (see "What is left, measured").


<a id="deepseek-l40s"></a>

## DeepSeek on two L40S GPUs: unvalidated setup

**Not yet measured on L40S.** This two-GPU configuration has not been validated on an L40S host. The settings follow from the code and
from the synthetic 2-layer test (`tests/deepseek_synthetic.rs`, run on one RTX 3060 listed twice). Measure on the
real host before you trust any number, and add the numbers to docs/BENCHMARKS.md with their conditions.

### Recommended command

Set `SPARK_API_KEY` in the server's environment before starting it.

```sh
M=/models/DeepSeek-V4.1-Flash.gguf          # the first shard of a split GGUF also works
spark serve --api-key --model $M --gpu --device 0,1 --threads <physical cores> --addr 0.0.0.0:8080
```

For a quick check, run `spark bench --model $M --gpu --device 0,1 --pp 512,4096 --tg 128` and add
`SPARK_DS_PROF=1` to see the per-token split.

Optional environment, all unset by default:

```sh
SPARK_DS_ROOM_GB=8          # plain weights per GPU before the next one takes over (see below)
SPARK_DS_GPU_FRACTION=0.9   # share of free VRAM for weights + expert cache
SPARK_DS_CHUNK=512          # prefill chunk in tokens
```

### What each knob does

- DeepSeek enables its own GPU path by default (`SPARK_DS_GPU=1`) for non-expert matrices, attention
  and the expert cache. `SPARK_DS_GPU=0` selects the CPU reference. `--gpu` is explicit in the example for clarity.
- `--device 0,1` (`SPARK_DS_DEVICES`): the GPUs to use. When the flag is absent, DeepSeek already uses every CUDA
  device. Pass it to be explicit.
- `--threads N`: the rayon pool. The CPU computes the experts that miss VRAM, and this work is memory-bound. One
  thread per physical core is the default. On a two-socket host, also try one socket's cores with `numactl`.
- `SPARK_DS_ROOM_GB`: how many GB of plain (non-expert) weights GPU 0 takes before layers move on to GPU 1. Each
  layer's matrices stay together on one GPU, and its attention (the f16 key rows and `mla_attn`) runs on that GPU,
  so no data crosses between the cards inside a layer. Without this knob, GPU 0 takes all the plain weights its room
  allows (free VRAM less the expert cache and 768 MB). To balance the two cards, set it to about half of the
  plain-weight total.
- `SPARK_DS_GPU_EXPERTS` (GB) or `SPARK_DS_GPU_FRACTION`: the weight budget (plain weights plus expert cache).
  The absolute value is split between the GPUs in proportion to their free VRAM. The default fraction is 0.8 on a
  card with less than 8 GB free and 0.95 on a larger one. On a 48 GB L40S, lower it if the KV rows or prefill scratch
  run out of memory on a long context.
- `SPARK_DS_CPU_SHARE`: the share of VRAM misses that the CPU computes (0 to 1). Unset, it adapts per layer.
- `SPARK_DS_CHUNK`: prefill tokens per layer-major chunk (default 512). Larger chunks mean fewer weight passes
  and more scratch memory.
- `SPARK_DS_CTX` or `--ctx`: prompt plus reply limit (default: the trained context).
- `SPARK_DS_CPU_ATTN=1`: attention on the CPU with f32 keys. This is for checking only.
- `SPARK_DS_PROF=1`: per-token timings and `gpu-round-trips` (host-device synchronizations per token).

### Notes

- The page cache holds the whole GGUF with 1 TB of RAM, so experts that miss VRAM are read from RAM, not from disk.
- A decode step syncs with the GPU a few times per layer: once for the attention inputs, once for wq_b, attention
  and the output projections chained on the GPU, once for the FFN mix and router, and once for the experts. On the
  synthetic 2-layer model (RTX 3060), `SPARK_DS_PROF=1` reports 11 syncs per decoded token with GPU attention on one
  GPU and 14 with the layers split over two device entries. The real model has many more layers, so the count per
  token grows with the layer count. Each sync also waits for the GPU to finish, so fewer is better on any host.

### CPU tuning for a many-core host with 1 TB RAM

The routed experts that miss VRAM run on the CPU, so on this host the CPU sets much of the decode speed and most of
the prefill speed when the expert cache is small. Time the CPU expert kernels on the serving host before you pick
settings:

```sh
cargo run --release --example ds_cpu_bench -- IQ2_XXS,Q4_K <threads> 8
```

It needs no model file and no GPU. It runs random weights at DeepSeek-V4.1-Flash shapes (n_embd 4096, expert FFN 2048,
6 experts a token, 48 experts in the pool) and prints three numbers for each quant type: the one-thread dot rate, the
decode expert step (6 experts on one token), and the prefill step (48 experts with 8 tokens each). Run it once with
the physical core count and once with the logical count.

#### Advice that is not measured

- **NUMA.** At load, `weights::preload` reads the whole GGUF into the page cache with one reader thread per CPU,
  each taking the next 2 MB of the file. Under the default memory policy a page lands on the node of the thread that
  reads it, so the pages should spread over both sockets instead of filling the first node (where most expert reads
  by the other socket's threads would cross the socket link). This is not tested on two nodes: the scheduler decides
  where the reader threads run. On the one-node development machine an 8 GB file (NVMe, evicted first) loaded in
  1.85-1.94 s with the parallel readers against 1.88-2.92 s with one, so it costs nothing there.
  `numactl --interleave=all` remains the reliable way to spread the pages. Try `numactl --interleave=all spark serve ...` against
  `numactl --cpunodebind=0 --membind=0 ... --threads <cores of node 0>`. Choose the second only if the model fits in
  the RAM of one node. Drop the page cache (`echo 3 > /proc/sys/vm/drop_caches`) between the two runs so the second
  run reads the file again under its own policy.
- **`SPARK_DS_CHUNK`.** A larger prefill chunk gives each routed expert more tokens. The 4-token CPU kernels then
  read each weight row once for four tokens. With 384 experts and 6 used, a chunk of 512 gives each expert about 8
  tokens. A chunk of 2048 gives about 32 tokens, if the scratch memory fits.
- **`SPARK_DS_CPU_SHARE`.** Leave it unset. The engine adapts it per layer from the measured CPU and GPU times.
  Set it only to test a fixed split.
