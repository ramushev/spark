# Model compatibility and file notes

[Overview](../../README.md) · [Models guide](../MODELS.md)

Use the table below to look up the architecture in a GGUF. Individual entries record implementation details, compatible optional files and the scope of any measured results.

[Architectures](#architectures) · [Qwen4](#qwen4) · [GGUF types](#gguf-types) · [LoRA](#lora) · [Vision](#vision)

<a id="model-compatibility"></a>

## Architecture compatibility and quantization

Which GGUF files Spark runs and how each family runs. See [benchmark reports](../BENCHMARKS.md) for Spark measurements and [runtime options](runtime-options.md#usage) for flags.

Historical checks and timings below describe the configurations stated in each entry.

### Architectures

The engine picks the code path from `general.architecture` in the file.

| Model family | `general.architecture` | How it runs |
|---|---|---|
| Qwen3 | `qwen3`, `qwen3moe` | GPU forward with `--gpu` (CUDA or Vulkan), CPU reference without it |
| Qwen3-Next | `qwen3next` | same |
| Qwen3.5 / Qwen3.6, [Ternary Bonsai 2](#ternary-bonsai-2-2b-and-9b-ptq1_0) | `qwen35`, `qwen35moe` | same |
| Qwen3.8-Flash-Next, [Qwen4-35B-A3B](#qwen4-35b-a3b-ud-q5_k_m-395-gb) | `qwen4exp` | same |
| SenseNova-Loop | `sensenova_loop` | same |
| Recursive Flint | `flint` | same |
| [Gemma 4](#gemma-4-26b-a4b-ud-q4_k_xl-17-gb) | `gemma4` | own forward, matvecs and expert cache on the card, attention on the CPU |
| [DeepSeek-V4.1-Flash](#deepseek-v41-flash-iq2_xxs-249-gb) | `deepseek41` | own forward, matvecs and expert cache on the CUDA card, greedy only |
| [GLM-5.3-Flash](#glm-53-flash-ud-q2_k_xl-119-gb) | `glm5-next` | own forward, matvecs and expert cache on the CUDA card, greedy only |
| [Hy4-flash](#hy4-flash-iq2_siq2_xxs-85-gb) | `hy_v4_flash` | own forward, matvecs and expert cache on CUDA or Vulkan, greedy only |
| [Kolibri 1.1](#kolibri-11-q4_k_m-434-gb) | `kolibri1` | own forward, matvecs, expert cache and attention on CUDA or Vulkan, greedy only |
| [GigaChat 4](#gigachat-4-37b-a4b-q4_k_m-23-gb) | `gigachat4` | own forward, matvecs, attention and expert cache on the card, MTP drafts, greedy only |
| [Inkling 2 Mini](#inkling-2-mini-iq4_nl-176-gb) | `inkling2_loop`, `inkling2` | own forward, matvecs and expert cache on CUDA or Vulkan |
| Raon-1 mini | `raon1` | own forward (4-stream Raon-mHC, 18 RDA + 7 gated NoPE MLA, SiTU-GLU MoE, effort steering), matvecs on CUDA or Vulkan |
| Muse Glimmer | `muse-glimmer` | GPU forward of the main engine when a GPU opens (no `--gpu` needed), its FFN [split between VRAM and RAM](runtime-options.md#dense-split) when it does not fit; CPU without one; its own chat format, one request at a time; text only, no DFlash drafts |

The models with their own forward open the GPU by themselves (no `--gpu` flag) and load from the chat page of one
server like the others. `spark calibrate` measures their prefill chunk too (DeepSeek calibration currently exposes no chunk search);
they read it from the same calibration file at load time. Image input is in [vision and image input](#vision).

### Qwen models

Qwen3-Next accepts both separate `attn_qkv` / `attn_gate` projections and older GGUFs with a packed
`ssm_in.weight`. The loader reorders the older file's quantized rows once, preserving their bytes and using
the same CPU/GPU forward afterward. For the Next 80B Q3_K_S file in the capacity study this needs about **371 MiB of additional
host RAM** for the projection copies, plus the existing beta/alpha copies (about 2 MiB). This fixes
`missing tensor blk.0.attn_qkv.weight`; context/KV settings cannot fix that layout mismatch.
See [compatibility validation](benchmark-records.md#legacy-next) for the measured scope.

Greedy "The capital of France is" with `--gpu` (CUDA / Vulkan, second run) on an RTX 3060 12 GB with a Ryzen 5 7600X
and 32 GB RAM:

| Model | Types | Decode |
|---|---|---|
| Qwen3.5-2B (fine-tune) Q4_K_M | Q4_K, Q6_K, ... | 208 / 208 tok/s |
| Qwen3-4B-Instruct-2507 Q4_K_M (dense) | Q4_K, Q6_K | 104 / 110 tok/s |
| Qwen3.5-9B Q5_K_S | Q5_K, Q6_K, Q8_0 | 51 / 53 tok/s |
| Qwen3-30B-A3B-Instruct-2507 UD-Q2_K_XL | Q2_K to Q6_K | 114 / 123 tok/s |
| Qwen3.8-27B UD-IQ3_XXS (dense, 10.8 GB on GPU) | IQ1_S to IQ4_XS, Q2_K to Q8_0 | 20.6 / 20.5 tok/s |
| Qwen3.6-35B-A3B UD-IQ4_XS (57% of experts fit in VRAM) | IQ3_S, IQ4_XS, Q6_K, Q8_0 | 94 / 96 tok/s |
| Qwen3-Next-80B-A3B-Instruct UD-IQ1_S (most experts on the CPU) | IQ1_S to IQ4_NL, Q4_K to Q8_0, BF16 | 92 / 90 tok/s |
| Qwen3.8-Flash-Next GSQ-RCO IQ2_XS (64 GB in two files, pass the `-00001-of-00002` one; 18% of experts fit in VRAM, and with 32 GB RAM the rest are partly read from disk) | Q2_0, IQ1_M to IQ4_XS, Q6_K, Q8_0, F16, BF16 | 22 / 20 tok/s |

<a id="qwen4"></a>

### Qwen4-35B-A3B (UD-Q5_K_M, 39.5 GB)

`chat`, `generate`, `serve`, `score`, `bench` and `check` run Qwen4-35B-A3B (architecture `qwen4exp`, the same code
path as Qwen3.8-Flash-Next): 40 layers plus the MTP layer, three Gated DeltaNet layers then one full-attention layer, 256 experts a layer
with 8 routed, hyper-connections (the residual is several streams, mixed before and after every block), a per-layer
n-gram embedding table, sparse attention that picks the keys a row reads once the context is long, and an MTP layer
(`--mtp N` drafts N tokens a step, off by default). Pass the `-00001-of-00002` file; the second shard holds the 14.3 GiB
n-gram table, which stays in RAM.

```bash
spark chat --gpu --model Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf
spark serve --no-auth --gpu --model Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf --parallel 4 --ctx 16384
```

The file does not fit in 12 GB of VRAM: the most used experts stay on the card and the rest run on the CPU at the same
time. `serve --parallel N` keeps the n-gram and sparse-attention state per slot. Splitting the layers over two GPUs is
in the code and tested only as a fake 20/20 split on one card (`qwen4_slots_match_single`); no two-GPU numbers yet.

The file differs from a Qwen3.8-Flash-Next file in three places:

| | in the file | in the engine |
|---|---|---|
| hyper-connection weights | `hc_attn_down_inject`, `hc_ffn_down_inject`: one matrix with the `down` rows, then `hc_n` inject rows | split into `down` and `inject` at load (`weights.rs`), MTP layer included; a fused tensor of the wrong type or row count stops the load |
| pre-tokenizer | `qwen4`: the Qwen3.5 pattern, and a pre-token that is itself in the vocabulary is one token (`ignore_merges`) | `tokenizer.rs`; `tests/qwen4_tokenizer.rs` compares it with the official `tokenizer-compat/tokenizer.json` on sample texts and on the text of every vocabulary entry (`SPARK_QWEN4_TOKENIZER`) |
| chat template | `<think>{reasoning}</think>{answer}` with no newlines, a `tool` role, and a `Reasoning effort is set to ...` system line before the conversation | `Template::Qwen4` in `chat.rs`; the tests' expected prompts are jinja2 renders of the GGUF's template (`tools/testing/qwen4_ref/render_template.py`) |

Spark recognizes the template used by the bundled Qwen4 fixtures. Some GGUF conversions express the same template with different Jinja variable names and may select the wrong formatter.

Notes on the template:

- A request's `reasoning_effort` goes to the system line. The template has `xhigh`, `high`, `low` and `off`; the
  OpenAI names are taken as the nearest of them (`max` as `xhigh`, `medium` as `high`, `minimal` as `low`, `none` as
  `off`), and any other value is ignored. `off` turns thinking off. Without a level, thinking on renders `high` and
  thinking off (`--think false`, `enable_thinking: false`) renders `off`.
- The template itself raises an error for an unknown level and for a level that contradicts `enable_thinking`. The
  engine answers such a request: thinking is off when either of the two says so.
- Tool results keep the order of the request. The template sorts them by `tool_call_id` when every id resolves; the
  engine's messages carry no ids.
- The first token of the `gpu_forward_matches_cpu_reference` prompt is a near-tie on the UD-Q4_K_XL file (the CPU
  scores two tokens 0.0004 apart, and HIP and Vulkan on an RX 9070 XT pick different ones), so the test accepts a GPU
  choice that the CPU scores within twice the GPU's largest logit error of its own.

### GGUF types

Supported GGUF types: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_0, TQ1_0, TQ2_0, PTQ1_0, Q2_K-Q6_K, IQ1_S, IQ1_M,
IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, NVFP4, and the trellis types TQ2_T, TQK6 and TQK7 of agentionai's
llama.cpp fork.

Q1_0, PQ2_0, Q8_1, Q8_K and MXFP4 are also supported on the CPU. They use the shared integer path with
`--fast-cpu` and are rejected by GPU loaders. PTQ1_0 can be repacked into an internal CPU layout at load time;
`SPARK_PTQ1_REPACK=0` keeps its original layout. See [CPU flags](runtime-options.md#flags).

The Gyro files of agentionai load too. Their names say TQ1_0 and TQ2_0, but the experts are stored in the trellis
types and read inputs rotated by a Hadamard transform (`prism.hadamard.*`). `Gyro-S-TQ1_0` (TQK6, TQK7) is tested on
CPU, CUDA and Vulkan. `Gyro-M-TQ2_0` (TQ2_T) has the same layout and only supported types, but was not run here.
On the RTX 3060 (30 GB RAM, `--gpu`, 6 threads, about 6 GB of experts in VRAM, 88% hit rate), `bench --pp 512 --tg 128`
of `Qwen3.8-Flash-Next-Gyro-S-TQ1_0` gives 28.7 tok/s decode and 174 tok/s prefill (median of 5 runs). Most of a
decode token is the CPU's experts (11 to 16 ms a token of worker time, the 58 GB file does not fit in the page
cache) and the expert GEMVs on the GPU; the trellis codebook is read from shared memory as f16 pairs.
Two decode changes for the CPU experts, each measured in alternated runs against the one before (19 GB free RAM, page
cache mostly empty at the start of each run, 89% hit rate): the worker's rayon threads spin for up to 2 ms while it
waits for a layer's request, instead of sleeping, so a miss starts without wake-up latency (32.0 -> 33.0 tok/s, worker
time 9.6 -> 8.7 ms a token, median of 6 pairs, all won); and the route that raises the request runs right after the
router, so the shared expert and the rotation overlap the worker (33.6 -> 33.9 tok/s, median of 6 pairs, all won).
What a miss costs: about 89% of the worker's requests find their experts in the page cache and take about 0.26 ms
(median); the other 11% read about 1 MB from disk and take about 1 ms, the read alone about 0.7 ms (about 1.4 GB/s from
this DRAM-less PCIe 3 NVMe drive). A warm expert costs about 0.14 ms on 6 threads, and the TQK dot scales only 4.4x
from 1 to 12 threads, so neither part has much left on this machine. Pinning the threads, 8 to 12 threads, other row
chunk sizes (8 to 64) gave no gain, and 12 spinning threads lost.
Prefill of 512 tokens (one chunk) stages about 9.4 GB of missed experts (about 9400 experts of 1 MB) to the card beside
the 5700 resident ones. From a cold page cache that takes 6.3 to 6.6 s (77 to 81 tok/s): the drive delivers about
1.45 GB/s of the 1.6 to 1.8 GB/s it reads at 128 KB to 4 MB (direct reads), so it is close to the disk floor
of about 5.2 s. With the experts in the page cache it takes 1.3 s (about 390 tok/s): 345 ms of mixers and 940 ms of MoE,
most of that the single-thread copy into the pinned ring (about 14 GB/s, three trips over the memory bus).
Loading the model reads the 6 GB of resident experts and used to push the previous prompt's experts out of the page
cache, so the first prompt of every new process was read from disk again. The hottest two thirds of the resident
experts now leave the page cache once uploaded (MADV_PAGEOUT; `SPARK_NO_PAGEOUT=1` turns it off); the coldest third
stays, since the cache moves those off the card and decode then misses on them. Second process after a cold one
(`bench --gpu --pp 512 --tg 128 --reps 2`, page cache dropped before the first): first prefill 94 -> 334 tok/s
(medians of 6 alternated pairs, all won), decode 34.2 -> 34.2 tok/s. The first process after a dropped cache is
unchanged in prefill (77 to 81 tok/s) and its decode is 32.4 to 32.7 against 33.3 to 33.5 tok/s (3 pairs).
Tried without gain: MADV_COLD in place of DONTNEED for staged experts (warm prefill 1.31 -> 1.39 s); MADV_COLD for
resident experts (no change, the pages stayed cached); paging out all resident experts (decode 34.0 -> 32.5 tok/s, 5
pairs); a parallel copy into the pinned ring (648 -> 560 ms of copy, 1.31 -> 1.29 s, one run); the CPU taking a fixed
share of the missed experts with the fewest tokens (0.3: warm 1.23 to 1.33 s, cold unchanged; 0.5: warm 1.6 to 1.7 s,
the CPU bound; 0.15: unstable).
A pinned host-RAM tier for the staged experts was tried and reverted (`cuMemHostAlloc`, first come first kept, the
kept experts' mapped pages paged out, the CPU and staged reads redirected to the tier). Same prompt on every rep
(`bench --gpu --pp 512 --tg 32 --reps 3`, 2 pairs): with 8 GB the best rep was 470 to 473 tok/s against 384 to 388, the
median 303 against 281 to 291, decode 31.9 to 32.4 against 32.0 to 33.4. With 8 different prompts of 778 to 1282
tokens through `serve` (2 rounds), only 37 to 50% of the staged bytes came from the 8 GB tier, and prefill fell from
163 to 320 tok/s to 106 to 237 (8 GB) and 108 to 270 (4 GB); decode was unchanged. The tier takes its RAM from the
page cache of a model that already does not fit, so the misses are read from disk more often.
Gyro-L (TQP5 to TQP7) is not supported yet.

### Ternary Bonsai 2 (2B and 9B, PTQ1_0)

PrismML's Ternary Bonsai 2 files (`Ternary-Bonsai-2-2B-PTQ1_0.gguf`, 429 MB, and `Ternary-Bonsai-2-9B-PTQ1_0.gguf`,
2.0 GB) are Qwen3.5 dense models (`qwen35`) with every weight in PTQ1_0: blocks of 128 trits (five a byte) and one
f16 scale, 1.75 bits a weight. The inputs of the projections are rotated by a dense Hadamard transform
(`prism.hadamard.*` with `dense`), and the input of the DeltaNet output projection is first put back into the head
order of the file. The Q2_0 files of the same models load too. They run with `--gpu` on CUDA and Vulkan, and on the
CPU without it.

```bash
spark chat --model Ternary-Bonsai-2-9B-PTQ1_0.gguf --gpu
```

### Gemma 4 (26B-A4B UD-Q4_K_XL, 17 GB)

`chat`, `generate` and `serve` detect the `gemma4` architecture and run its own forward: the matrix products and the
routed experts that fit run on the card, attention and the experts that do not fit run on the CPU. The weights take
90% of the free VRAM (`SPARK_DS_GPU_FRACTION`; `SPARK_DS_GPU_EXPERTS=<GB>` sets an absolute budget). `--kv`,
`--chunk`, `--parallel` and `--cache-ram` have no effect on it. The prompt goes through the layers in chunks of 256
tokens (`SPARK_G4_CHUNK`; 1 is token by token). `SPARK_G4_PROF=1` prints the prefill and decode times.

Reference machine (RTX 3060 12 GB), a 595-token prompt and 64 reply tokens, warm page cache:

| | 1.3.0 | now |
|---|---|---|
| Prefill | about 30 tok/s | 109-114 tok/s |
| Decode | 45-49 ms/token (20-22 tok/s) | 34 ms/token (29 tok/s) |

The 1.3.0 prefill is the wall time less the load and the decode; it had no timer of its own. Decode still pays a
host round trip for each group of matrix products of each layer, and no llama.cpp run was made on this machine; the
a user report has llama.cpp well ahead on an RTX 4070 SUPER.

### Kolibri 1.1 (Q4_K_M, 43.4 GB)

`chat`, `generate`, `serve`, `score` and `bench` detect the `kolibri1` architecture
([Aleph-Alpha/Kolibri-1.1-GGUF](https://huggingface.co/Aleph-Alpha/Kolibri-1.1-GGUF)) and run its own forward: 50
layers, 384 experts a layer with 6 routed and one shared, a sliding window of 513 positions on four layers of every
five, and on every fifth layer an attention over the 2048 keys that an indexer picks (K and V rounded to NVFP4).

```bash
spark chat --model Kolibri-1.1-Q4_K_M.gguf
spark serve --no-auth --model Kolibri-1.1-Q4_K_M.gguf
```

The matrix products, both kinds of attention and the routed experts that fit run on the card (CUDA when an NVIDIA
card and driver are present, Vulkan otherwise; `--backend vulkan` or `--backend cuda` picks one); the other experts
run on the CPU at the same time. A prompt goes through the layers in chunks of 1024 tokens (`SPARK_DS_CHUNK`), and a
layer's experts on the card take one round trip for the whole chunk. `SPARK_KOL_CPU_ATTN=1` keeps the attention of a
chunk on the CPU. The chat template is ChatML with the model's "Reasoning effort" system section (`--think`).

Caveats: the file is larger than the RAM and VRAM of the reference machine together, so the experts that are not on
the card are read from the drive through the page cache, and the first request after a start is slower. The Vulkan
path was run on the RTX 3060 only (no AMD or Intel card); its kernel for the attention over picked keys needs about
35 KB of workgroup shared memory, and on a card with a smaller limit those layers' attention runs on the CPU.
Decoding is greedy, and the model's thinking arrives inside `content`.

### GigaChat 4 (37B-A4B Q4_K_M, 23 GB)

`chat`, `generate`, `serve`, `score`, `bench` and `check` detect the `gigachat4` architecture
([ai-sage/GigaChat4-37B-A4B](https://huggingface.co/ai-sage/GigaChat4-37B-A4B)) and run its own forward: 32 layers,
three Gated DeltaNet layers then one MLA layer (one latent K/V head) whose lightning indexer picks 2048 keys once the
context is longer than that; every norm is a gated RMS norm; a dense FFN in the first layer, then 192 experts a layer
with 8 routed by a sigmoid and one shared, all with clamped SwiGLU; soft-capped logits. The MTP layer of the file drafts one
token a step with `--mtp 1` (off by default).

```bash
spark chat --model GigaChat4-37B-A4B-Q4_K_M.gguf
spark serve --no-auth --model GigaChat4-37B-A4B-Q4_K_M.gguf
```

The matrix products and the routed experts that fit run on the card; the other experts run on the CPU at the same
time. In this file the experts' gate and up matrices are Q4_K and the down matrix is Q4_K in 16 layers and Q6_K in 15;
the CPU runs a prompt's Q4_K and Q6_K experts 8 rows at a time (`SPARK_Q4K_X8=0` turns both off). On the RTX 3060
desktop, `bench --gpu --pp 512 --tg 4 --reps 3` with `SPARK_DS_CPU_SHARE=0.7` gave 200.5 to 263.3 tok/s of prefill
(4 runs, median 257.1) before the Q6_K kernel and 260.9 to 265.5 (median 262.5) with it, runs alternated, 12 to 14 GB
of the 22 GB file in the page cache; the CPU experts there wait mostly on the drive. `ds_cpu_bench Q6_K 12 24` went
from 82.9 to 84.3 ms to 55.0 to 58.9 ms (3 runs each). On the card, a prompt's experts run as one tile-list GEMM a matrix
(int8 `gemmi_*` for experts with more than 32 positions, `gemmis_*` for the rest). `gemmis_q6_k` (only that
kernel; every other one compiles to the same SASS as before) runs a loop form (`gemmi_qs`) that gets 64 registers
instead of 48: `gemm_expert_throughput` (ignored test in `tests/kernels.rs`, `SPARK_BENCH_LAYER=1` and `4`, RTX 3060 at
1972 to 1987 MHz, 3 alternated rounds) gave the Q6_K down matrix 3.21 -> 2.02 to 2.03 ms with 8 positions an expert,
3.55 to 3.60 -> 2.50 to 2.53 ms with 21 and 3.78 to 3.82 -> 2.66 to 2.69 ms with 32. The Q4_K matrices stay on the old
form (the new one made them 3 to 5% slower) and measured the same as before (1.36 to 1.71 ms at 8 and 21 positions, within 0.03 ms), and
64 positions an expert (`gemmi_*`) did not change. In `bench --pp 512` under nsys (4 prefills) `gemmis_q6_k`
took 168 ms instead of 246 (with the loop form on every type then), but prefill stayed at 467 to 510 tok/s
against 487 to 513 (5 alternated runs each): the experts on the CPU (about 3500 of 11700 expert calls a prompt miss
the card) set the FFN time, about 650 ms of a 1020 ms prefill (`SPARK_DS_PROF=1`). A prompt chunk now balances the
CPU's share of the misses in each layer apart (the middle layers have almost no misses, the last 13 most of them) and
gives the CPU the misses with the fewest tokens: `bench --gpu --pp 512 --tg 32 --reps 3`, 5 alternated pairs, prefill
422.6 to 532.3 tok/s (median 525.6) before and 509.8 to 572.9 (median 569.2) after, decode median 45.0 and 45.7
tok/s; the FFN took 530 to 546 ms of a prefill instead of 650 to 724. A prompt chunk also asks the drive for its
experts' whole matrices (one madvise read only the first 256 KB of each): from a cold page cache the first 512-token
prefill took 12.3 to 13.4 s instead of 18.8 to 19.7 (5 runs each); warm it changed nothing measurable.
The CPU experts of a prefill take about twice as long as alone because they share the memory bus with the staged
experts' copies. Measured with temporary timers, `bench --gpu --pp 512 --tg 4 --reps 3`, `SPARK_DS_CPU_SHARE=0.5`,
warm page cache, one run per setting:
- Run at the same time, the CPU experts (1090 experts, 6692 tokens) took 225 to 266 ms of a prefill. The GPU side took
  410 to 423 ms: 4.87 GB of staged experts copied into the pinned ring in 263 to 278 ms on one thread, then about
  100 ms of GEMMs and readback.
- Run one after the other, the CPU experts took 112 to 132 ms, and the GPU side took 340 to 344 ms (copy 210 to 214 ms).
  A thread that only spins, or a thread that sleeps in a loop, beside the CPU experts left them at 118 to 121 ms. So a
  busy core (like the CUDA wait loop) is not the cause.
- With the copies skipped (wrong output, timing only), the CPU experts took about 183 ms.

The CPU experts alone read about 5 GB in 115 ms (about 44 GB/s), so the bus is near its limit. Each staged byte is read
from the page cache, written to the ring and read again by the DMA. Moving work between the two sides does not help:
fixed shares 0.5 to 0.8 all gave 524 to 555 tok/s, with the GPU side 296 to 423 ms and the CPU 246 to 324 ms.
These tries did not help (prefill within noise, 3-run medians):
- Non-temporal AVX2 stores for the ring copy (copy 264 against 275 ms).
- A ring of 4, 8 or 16 MB instead of 64.
- No wait for the main stream before a copy.
- The copy split over the rayon pool in 256 or 512 KB pieces: the CPU experts went to 186 to 200 ms, but the copy
  went to 282 to 294 ms (prefill 540 to 544 against 531 tok/s).
- `RAYON_NUM_THREADS=6` or `11`: slower.
- Pinning the mapped file with `cuMemHostRegister`, so the DMA reads it directly: read-only registration gives
  `CUDA_ERROR_NOT_SUPPORTED`. Other flags often give `CUDA_ERROR_INVALID_VALUE` and cost about 130 ms a prefill to
  register (120 to 150 tok/s).
- A pinned host-RAM tier for staged experts (`cuMemHostAlloc`, not write-combined; the first staged experts copied
  in, their mapped pages paged out, and the CPU experts, staged copies and VRAM cache uploads read from the tier).
  The bound first: `tools/benchmarks/pin_bench.rs` sends 5 GB of this file to the card in 4 MB pieces while 11 threads read
  5 GB of it; through the ring it took 334 to 335 ms, from a pinned copy 203 to 204 ms (3 runs), so at most about
  130 ms of a 920 ms prefill at a 100% hit rate. Measured, `bench --gpu --pp 512 --tg 32 --reps 3`: without the tier
  prefill 538 to 543 tok/s and decode 44.4 to 45.9; with 6 GB 123 to 137 tok/s and decode 22.8 to 24.7 (3 pairs);
  with 3 GB 134 tok/s and decode 25.0. The model (23 GB) does not fit the 20 GB of available RAM, and the pinned
  memory comes out of the page cache, so more of the experts are read from disk. Reverted.

A DeltaNet layer of a prompt runs on the card in one call (projections, convolution, recurrence, gated norm,
output). The MLA attention runs on the card over a latent K/V cache kept in VRAM (tensor-core kernel for a prompt,
the key and value up-projections fused with it), and so do the indexer scores; `SPARK_GIGA_CPU_ATTN=1` runs the
attention and the indexer on the CPU instead. A prompt goes through the layers in chunks of 1024 tokens
(`SPARK_DS_CHUNK`). The chat template is the GGUF's (`<|role_sep|>` / `<|message_sep|>`
turns); thinking is on by default, `--think false` (or `"think": false` / `"reasoning_effort": "none"` in a request)
gives an empty think block.

`serve` runs one untimed 512-token prefill when it loads the model (`warm-up: ... s` in the log), so the first
request does not read its experts off the drive. On the RTX 3060 / 30 GB RAM desktop, where the 22 GB file does not
stay in the page cache next to other programs, the first 483-token request 30 s after start (page cache emptied
before each start) prefilled at 33 tok/s without it (3 runs: 32.9 to 33.0) and at 180 to 231 tok/s with it (5 runs);
the requests after it ran at 320 to 520 tok/s either way, including after 2 minutes idle. The warm-up takes 10 to 17 s
from a cold page cache, and a request that arrives during it waits for it. `SPARK_WARMUP=0` skips it.

Caveats: only CUDA was run (RTX 3060); the Vulkan path is untested. Decoding is greedy, and the model's thinking
arrives as `reasoning_content`. MTP drafts need the GPU and no grammar; at a near
tie the greedy output with `--mtp 1` can differ from a run without it. The indexer scores every earlier key, so its
cost grows with the context.

### DeepSeek-V4.1-Flash (IQ2_XXS, 249 GB)

`chat`, `generate` and `serve` detect the `deepseek41` architecture and run it on the CPU reference forward, with the
matvecs and a 9 GB expert cache on the CUDA card (no `--gpu` flag needed). Pass the first shard; the others are found
next to it.

```sh
M=DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf
spark chat     --model $M [--think]
spark generate --model $M --prompt "The capital of France is" -n 64
spark serve    --no-auth --model $M --addr 127.0.0.1:8080
```

Decode varies run to run with the page cache, because the experts that miss VRAM are read from the GGUF.
`SPARK_DS_GPU_EXPERTS=<GB>` sets the VRAM weight budget. Current defaults use 80% of free VRAM below
8 GB free and 95% on a larger card. Current prefill runs layer-major chunks (`SPARK_DS_CHUNK`, default 512).
Calibration does not currently search this chunk setting. Prompt plus reply is limited only by the model's trained context from the GGUF (1,048,576; `SPARK_DS_CTX` lowers it; checked against llama.cpp only up to a 1425-token prompt), decoding is greedy only, and sampling is not supported. Tool calls work in `serve`: the prompt matches the model template (jinja2 render, three cases byte for byte) and the reply's `<｜DSML｜ calls>` block is parsed, but this path has not been run against the model itself.

### GLM-5.3-Flash (UD-Q2_K_XL, 119 GB)

`chat`, `generate` and `serve` detect the `glm5-next` architecture (Kimi-delta attention, sparse MLA attention, four-stream
hyper-connections, sigmoid MoE) and run the CPU reference forward, with the dense matvecs and an expert cache on the
CUDA card (`SPARK_DS_GPU_EXPERTS=<GB>` sets the budget, which also counts the non-expert weights; unset, it is 90% of
free VRAM, about 10 GB on a 12 GB card). Pass the first shard.

```sh
M=GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00004.gguf
spark chat     --model $M
spark generate --model $M --prompt "The capital of France is" -n 64
spark serve    --no-auth --model $M --addr 127.0.0.1:8080
```

Greedy output equals llama.cpp b12119 (`--cpu-moe`) for 32 tokens on 3 fixed prompts on the CPU path; with the GPU matvecs
prompts 1 and 2 still match for 32 tokens and prompt 3 flips at the first token, a near-tie (logprob -2.65 against -2.73). Fed llama.cpp's own 64 tokens per prompt (teacher-forced), the GPU path picks the same top-1 on 188 of 192 steps; the four misses are llama.cpp near-ties (margins 0.03-0.53 logprob). Tokenizer ids
match llama.cpp on 29 test strings and the chat template matches `/apply-template` on 2 conversations.
On an RTX 3060 12 GB with 30 GB RAM decode took about 0.4-0.7 s per token with warm page cache (about 55% VRAM expert-cache
hits on a short text); after the 2026-11-12 batching and prompt-preload changes, `bench --pp 1 --tg 24` measured 2.3-2.6 tok/s
warm, 32-token runs fell to 1.5-1.8 tok/s as the page cache turned over, and a 128-token prompt with hot-expert preload
decoded at 1.6 tok/s. A paired run on 2026-11-13 (64 greedy tokens through `serve`, llama.cpp, ours, ours, llama.cpp; short prompt and `tools/benchmarks/prompts/bench-natural.txt`, 429 tokens) gave 1.35 tok/s decode against 0.62 on the long prompt and 1.57 against 0.57 on the short one, load until ready in 5 s against 66-73 s, and a first token after 84-93 s against 73-76 s on the long prompt; on the short prompt the first token came after 17-19 s with a warm page cache against 6-8 s. Everything moves with the page cache. A fresh teacher-forced check on 3 prompts x 32 tokens matched llama.cpp's top token on 96 of 96 steps (top-5 overlap 91.9%, mean |dlogprob| 0.230).
Caveats: prefill runs 512-token chunks layer by layer so each routed expert is read once per chunk (a 380-word, about 550-token prompt prefilled in 209 s with 512-token chunks against 325 s with 128, identical logprobs; short prompts cost more per token because the experts stream from SSD once per chunk, `SPARK_GLM_CHUNK` sets the size); prompt plus reply is limited only by the model's trained context from the GGUF (1,048,576; `SPARK_GLM_CTX` lowers it, and the KV cache grows with the text, so RAM is the real bound; the k-pool sparse-attention indexer takes over past 2048 rows and was checked against llama.cpp up to 3.6k tokens: same top-5 sets, same first token); the NextN/MTP layer is unused; decoding is greedy only; tool calls work in `serve` (the prompt matches llama.cpp's template byte for byte, checked on one tool call and one tool-result round trip); the reasoning
text comes back in `content` before `</think>`.

### Hy4-flash (IQ2_S/IQ2_XXS, 85 GB)

`chat`, `generate`, `serve` and `bench` detect the `hy_v4_flash` architecture (four-stream hyper-connections, gated MLA
attention with sinks, sliding-window and sparse layers, latent MoE, Engram) and run the forward in `src/hy4/`, with
the matvecs and an expert cache on the GPU (no `--gpu` flag needed). Pass the first shard.

```sh
M=Hy4-flash-AD-IQ2_S-IQ2_XXS-00001-of-00002.gguf
spark chat     --model $M
spark generate --model $M --prompt "The capital of France is" -n 64
spark serve    --no-auth --model $M --addr 127.0.0.1:8080
```

The GPU is CUDA when an NVIDIA card and driver are present and Vulkan otherwise (AMD, Intel); `--backend vulkan` or
`--backend cuda` picks one, `--device 0,1` spreads the expert cache over several cards, and `SPARK_DS_GPU=0` runs
everything on the CPU. Experts that are not in VRAM are split between the CPU (straight from the mapped file) and the
GPU (during decoding, uploaded into the VRAM cache in place of the least recently used expert), and the split
follows the measured time of each side. `--fixed-experts` (or `SPARK_DS_CPU_SHARE=0`) sends every expert to the GPU,
which is slower here but gives the same text on every run.
The prompt runs layer by layer in chunks of `SPARK_DS_CHUNK` tokens (default 1024), so a routed expert is read once
for all the tokens of a chunk that picked it. When the files fit in RAM with 4 GiB to spare they are read into the
page cache in the background from the start (`SPARK_PRELOAD=0` turns that off).

On an RTX 3060 12 GB with 30 GB RAM and a Ryzen 5 7600X, `bench --pp 16,128,512 --tg 32 --reps 2` measured, with a
warm page cache:

| Backend | Prefill 16 / 128 / 512 tokens (tok/s) | Decode (tok/s) |
|---|---|---|
| CUDA | 3.0 / 8.7 / 18.1 | 4.3 / 5.1 / 4.5 |
| Vulkan (same card) | 1.3 / 8.5 / 13.5 | 2.0 / 3.6 / 3.7 |
| CPU only (`SPARK_DS_GPU=0`) | 2.5 / 3.0 / 4.1 | 2.4 / 2.2 / 1.7 |

A 20,000-token prompt of text that does not repeat (this repository's documentation followed by Rust source,
`bench --prompt-file F --pp 20000 --tg 64 --reps 1`, one run each) prefilled at 11.6 tok/s on CUDA and 10.6 tok/s on
Vulkan, and the 64 tokens after it decoded at 3.3 and 1.9 tok/s.

A token reads about 1.3 GB of expert weights and the model is larger than this box's RAM, so the numbers move with
the page cache; the expert cache policy knobs (`SPARK_DS_LFU`, `SPARK_DS_NOEVICT`) changed nothing measurable. A
CPU-only build of the llama.cpp pull request that adds the model (#32517) decoded at 0.28 tok/s on the same box (one
run, not side by side). Not measured: an AMD or Intel card (the Vulkan path was run on the RTX 3060 only), more than
one card, and a machine whose RAM holds the whole model.

Checked against that llama.cpp build with tensor dumps: the first greedy token matches, and the last layer's output
differs from llama.cpp's by 14-20%, no more than this engine's integer and f32 paths differ from each other (19%). With
this IQ2 quant that is enough for greedy text to leave llama.cpp's at flat positions. The k-pool indexer of the sparse layers, which takes over past 2048 tokens, was checked
on a 2619-token prompt for layers 0 and 1: its tensors are within 0.2% and at least 508 of the 511 kept groups are the
same at every position (the disputed groups score within 0.1% of the cut).
Caveats: decoding is greedy only, and prompt plus reply is limited to 32,768 tokens (`MAX_CTX` in
`src/hy4/forward.rs`; every layer keeps the key rows of all positions). The GPU and CPU kernels round differently, so
with the adaptive split and with chunked prefill the greedy text can differ from run to run at near-ties; chunked and
token-by-token prefill give the same logits within 1e-3 on the CPU path. `tests/hy4_forward.rs` runs when
`SPARK_HY4_MODEL` points at the first shard.

### Inkling 2 Mini (IQ4_NL, 17.6 GB)

`chat`, `generate`, `serve` and `bench` detect the `inkling2_loop` and `inkling2` architectures (Thinking Machines Inkling 2: 24
layers of which layers 6-17 run three times with message controllers between the passes, so a token is 48 layer runs;
sliding-window attention with a relative bias and sinks, full attention on every sixth layer; 128 experts, 8 used) and
run the forward in `src/inkling2/`, with the matvecs and an expert cache on the GPU (no `--gpu` flag needed).

```sh
M=Inkling-2-Mini-IQ4_NL.gguf
spark chat     --model $M
spark generate --model $M --prompt "The capital of France is" -n 64
spark serve    --no-auth --model $M --addr 127.0.0.1:8080
```

Unsloth's quants load as well: the files in the `Mainline_Support` folder of `unsloth/Inkling-2-Mini-GGUF`
(architecture `inkling2_loop`), whose experts are NVFP4 with a per-expert `ffn_gate_up_exps.scale` and
`ffn_down_exps.scale`. If a file is named `.gguf_file`, rename it to `.gguf` so the chat page lists it. The files at
the top of that repo use the architecture name `inkling2` and the tensor layout of llama.cpp PR #32695 (one array
entry per layer run, the message queries in `loop_res_query` and `loop_kv_res_query`); they load as well.

The backend, device and expert options are those of Hy4-flash above: CUDA when an NVIDIA card and driver are present
and Vulkan otherwise, `--backend vulkan` or `--backend cuda` to pick one, `SPARK_DS_GPU=0` for the CPU only, and
`--fixed-experts` for the same text on every run. The prompt runs layer by layer in chunks of `SPARK_DS_CHUNK` tokens
(default 512). The weights take `SPARK_DS_GPU_FRACTION` of the free VRAM (default 0.9, and 0.6 on a card with less than 8 GB
free; a pair such as `0.6,0.9` sets both); the experts that do not fit run on the CPU.

`SPARK_DS_DEVICE=0` runs a decoded token on the host.

Checked against llama.cpp c622f62 (CPU, temperature 0) by feeding its greedy tokens through this forward: every top
token is the same on a short prompt (24 of 24) and at most one differs on a prompt of several hundred tokens (48
tokens, a near tie), on the CPU, CUDA and Vulkan paths. `tests/inkling2_forward.rs` runs these when
`SPARK_INKLING2_MODEL` points at the file. With unsloth's `Inkling-2-Mini-UD-Q4_K_M.gguf` (NVFP4 experts), the
32-token greedy text of llama.cpp c622f62 (CUDA, `-ngl 18`) was compared on three prompts: the CPU path matched on two
and CUDA on two (Vulkan, run on the first prompt only, gave the CUDA text). Each difference starts at a token where llama.cpp's own top two
log-probabilities are 0.01 and 0.16 apart.
Caveats: image input through `--mmproj` was not checked on this machine (no projector file here), and prompt plus reply is
limited to `--ctx` (default: the context the model was trained on). The GPU and CPU kernels round differently, so with
the adaptive split and with chunked prefill the greedy text can differ from run to run at near-ties; chunked and
token-by-token prefill give the same logits within 1e-3 on the CPU path.


<a id="lora"></a>

## LoRA adapters

`--lora` applies a GGUF LoRA adapter when the model loads. The base GGUF is not changed and nothing is requantized,
so one base model can run with or without an adapter, or with a different strength, from the same file.

The main use is abliteration: an adapter that removes the refusal direction makes any supported base model
uncensored without a separate abliterated download. Other LoRA adapters work too, within the limits below.

### Usage

```
spark generate --model MODEL.gguf --lora ADAPTER.gguf --prompt "..." -n 50
spark chat     --model MODEL.gguf --lora ADAPTER.gguf:0.8
spark serve    --no-auth --model MODEL.gguf --lora ADAPTER.gguf:1.0 --ctx 32768
```

- `--lora PATH` or `--lora PATH:SCALE`. The scale is 1.0 when it is left out. Windows paths with a drive letter
  (`C:\adapters\a.gguf`) work with and without a scale.
- Repeat the flag for several adapters; they add up.
- It works on the CPU and on the GPU (CUDA and Vulkan), in `generate`, `chat`, `serve`, `bench`, `perplexity` and
  `score`.
- `calibrate` accepts the flag but ignores it: calibration always measures the base model.

### Adapter format

A GGUF adapter as written by llama.cpp's `convert_lora_to_gguf.py`: for each target tensor `NAME` it holds
`NAME.lora_a` and `NAME.lora_b`, and optionally `adapter.lora.alpha` in the metadata. The applied weight is

```
W' = W + m * B * A      m = scale * alpha / rank, or scale when the adapter has no alpha
```

The adapter must be made for the same base model: a target with a different shape is skipped with a warning.

### What is applied

- **Routed expert down projections** (`blk.N.ffn_down_exps.weight`): stay quantized. The correction
  `m * B * (A * activation)` is added for each selected expert while the model runs, on the CPU and on the GPU. An
  adapter with one expert slice is applied to every expert.
- **Every other target** (`attn_output`, `ssm_out`, `ple_value`, `ffn_down_shexp`, ...): on the GPU and the CPU
  reference, the tensor is dequantized to F32 once at load, the adapter is added, and the forward reads the result.
  With `--fast-cpu` the tensor stays quantized instead, and `m * B * (A * x)` is added to each of its products
  while the model runs: the same weights, with the integer kernels and no F32 copy.

These messages on stderr mean a target was left out:

```
lora: target NAME not found, skipping
lora: target NAME is RxC, adapter is RxC; skipping
lora: target NAME has N experts, expected 1; skipping
```

The last one is for per-expert tensors other than `ffn_down_exps` (the expert gate and up projections), which are
not supported.

### Cost and limits

- With `--fast-cpu` an adapter costs almost nothing: Ternary Bonsai 2B with a rank-1 adapter on 48 tensors decodes
  8.7 tok/s against 8.5 without it on an i5-8365U, where baking it into F32 copies gave about 1 tok/s. The rest
  of this list is about the GPU and the CPU reference.
- Prompts are processed token by token instead of in batched chunks, so prefill is slower with an adapter.
- Recorded GPU graphs are off while an adapter is loaded, and the expert correction is computed on the host for each
  token, so decode is slower too. MTP drafts still work.
- Each dequantized target (not on `--fast-cpu`) is held as F32 in host RAM and counts toward `--max-ram`. The load prints how many tensors
  and MB that is, and stops with an error when it does not fit in the available RAM (an adapter for every projection
  of a dense 27B model takes about 100 GB); an adapter with fewer targets, such as only `attn_output` and `ffn_down`,
  takes less.
- Only models that run through the Qwen-family forward take adapters (`qwen3`, `qwen3moe`, `qwen3next`, `qwen35`,
  `qwen35moe`, `qwen4exp`). `deepseek41`, `glm5-next` and `gemma4` do not apply `--lora`.
- Output is not compared against llama.cpp with the same adapter; the LoRA arithmetic itself is plain F32.


<a id="vision"></a>

## Vision and image input

Status: Qwen3-VL image input works on the CPU path and on the GPU path. The projector, image
preprocessing, prompt expansion and M-RoPE text integration run against `qwen3.5-2b` +
`qwen3.5-2b-mmproj.gguf`; `generate`/`chat --image` and `serve` image requests (OpenAI `image_url` and
Anthropic image blocks) work with or without `--gpu`. Without `--mmproj` the first `mmproj*.gguf` next to
the model is used; `--mmproj none` loads no projector, and `serve` then answers an image request with a `400` that
names `--mmproj`. Qwen3.8 Flash-Next (`qwen4exp`, with PLE and QSA
layers) takes images too, on the CPU and the GPU: an image row gets the PLE input of its placeholder token and
the QSA indexer turns it by its M-RoPE positions. Checked with unsloth's UD-IQ2_XS and `mmproj-F16.gguf`
(the same `qwen3vl_merger` graph as Qwen3.6, `projection_dim` 2560).

Gemma 4 (`gemma4v`) image input works through `generate --image`, `chat --image` and `serve` (OpenAI
`image_url`/Anthropic `image` blocks); `chat`/`serve` use the model's `tokenizer.chat_template` (system
turn, `<|think|>` when `--think`, empty `<|channel>thought<channel|>` when not). Its encoder (`2*x-1` patches, x/y
position tables, RMS ViT with split NEOX RoPE, 3x3 average pooling, `v.std_bias`/`v.std_scale` and
`mm.input_projection`) matches `llama-mtmd-debug -p encode` on the 26B-A4B mmproj. Gemma 4 text uses
normal RoPE, so image tokens take sequential positions and the prompt inserts `<|image>` (BOI), the
soft tokens and `<image|>` (EOI). The `gemma4uv` unified embedder (big 48x48 conv patch, three
LayerNorms, x/y position tables, unweighted RMS norm, `mm.input_projection`) is verified against
`llama-mtmd-debug -p encode` with the 0.8B unified mmproj. GLM-4V and DeepSeek-OCR have no matching text
forward in this repo and stay rejected.

With `--gpu` the encoders (Qwen3-VL, Gemma 4, Inkling 2) run their matmuls and attention on the GPU (CUDA or
Vulkan) through a second backend on the same device; patch convolution, norms, RoPE and activations stay on the CPU.
Each weight is uploaded for its one use in an image, so the encoder holds little VRAM. An operation that fails on the
GPU (out of VRAM, say) is reported once and stays on the CPU for the rest of the run; `SPARK_VISION_CPU=1` keeps
the whole encoder on the CPU. The GPU encoder rounds differently, so its embeddings differ slightly from the CPU ones
(`tests/vision_gpu.rs`, lowest token cosine on the Qwen3.6 mmproj: 0.99988 with CUDA, 0.99976 with Vulkan). A
1024x768 image with the Qwen3.6-35B-A3B mmproj-BF16 on the RTX 3060 encodes in 4.1 to 4.5 s with CUDA and 3.8 to
4.7 s with Vulkan, against 24 s on the CPU (12 threads; 28.5 s before the patch convolution stopped dequantizing its
weight for every patch). The Inkling 2 mmproj-F16 takes 2.7 s against 9.4 s.

GPU image prompts prefill on the CPU (`vision::feed_prompt` with `Model::step_embed`), upload the KV and
recurrent state into `GpuModel::load_state`, and decode on the GPU. The GPU's RoPE position is decoupled
from the KV row through `GpuModel::rope_offset`/`rope_buf`, so text after an image resumes at the
projector's `next_position` while the cache row stays contiguous. Gemma 4 uses normal RoPE and is
wired through `generate`, `chat` and `serve`; `generate` is raw completion, so a chat-tuned Gemma 4
needs the template in `--prompt` (or use `chat`), while `chat`/`serve` apply it. GLM-4V/DeepSeek-OCR need a matching text forward before
their projectors can be used.

The goal is image input for the Qwen family first (`qwen35`, `qwen35moe`, `qwen4exp`, `qwen3next`,
`qwen3`, `qwen3moe`) with a shared `clip` loader and projector registry. The registry also carries Gemma 4
(`gemma4v`, `gemma4uv`). DeepSeek V4.1-Flash and GLM-5.3 are text-only upstream; their multimodal
variants use different text architectures, so there is no matching projector to wire. Audio projectors are
out of scope.

<a id="model-selection"></a>

## Files used in the memory comparison

These files identify the inputs to the recorded offloading experiment. The study measured speed and memory placement for each configuration. Choose a new model using its architecture, intended task and available memory. [Model selection](../MODELS.md#model-selection) · [Study conditions and results](benchmark-records.md#three-tiers)

| Study label | File used | Size |
|---|---|---|
| High, part 1 | [Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/resolve/main/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf?download=true) | 55.1 GB |
| High, part 2 | [Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00002-of-00002.gguf](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/resolve/main/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00002-of-00002.gguf?download=true) | 28.8 GB |
| Medium | [Qwen3-Next-80B-A3B-Instruct-abliterated.Q3_K_S.gguf](https://huggingface.co/mradermacher/Qwen3-Next-80B-A3B-Instruct-abliterated-GGUF/resolve/main/Qwen3-Next-80B-A3B-Instruct-abliterated.Q3_K_S.gguf?download=true) | 34.5 GB |
| Fast | [Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-IQ2_M.gguf](https://huggingface.co/HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive/resolve/main/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-IQ2_M.gguf?download=true) | 11.7 GB |
