# Recorded benchmarks

[Overview](../../README.md) · [Benchmarks guide](../BENCHMARKS.md)

Compare Spark measurements within their documented hardware, file, configuration and timing boundaries. New measurements and reports belong under `target/`.

| Start here | Evidence |
|---|---|
| [RTX 4070 Ti SUPER dense comparison](#pc-performance) | Same-model llama.cpp comparison, drafting and validation limits |
| [Fast / Medium / High](#three-tiers) | Three MoE files on 16 GB VRAM + 32 GB RAM |
| [IQ3_M drafting validation](#q3-validation) | Repeated timings, exact output checks and excluded short continuations |
| [Legacy Qwen3-Next](#legacy-next) | Packed GGUF loader compatibility and controls |
| [Compare builds](../BENCHMARKS.md#benchmark-workflow) | Before/after runner and quality gates |
| [Archive notes](#archive-notes) | How to read the older records and their reproduction limits |

<a id="pc-performance"></a>

## Spark on RTX 4070 Ti SUPER: dense model

The three MoE configurations are measured separately in the
[2026-12-03 Fast / Medium / High comparison](#three-tiers).
The dense-model comparison below retains its original configuration and interpretation.

Measured 2026-12-02 on Windows with an RTX 4070 Ti SUPER, 16 GB VRAM, a 285 W power limit, Ryzen 7 7700 and 32 GB RAM. Spark builds and runs CUDA inference on this PC. Existing MTP drafting improves its short-task decode speed substantially. The largest measured gap against llama.cpp is prompt processing.

These are development measurements of the available **dense** `Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ3_M.gguf`, not MoE results. Its GGUF architecture is `qwen35`, with 64 layers and one MTP layer. The same 12,789,303,424-byte file was used in both engines. The original hashes, source manifest and commands were recorded in the removed raw archive.

### Same model comparison

Throughput in tokens per second; 8,192-token context capacity, f16 KV, greedy generation, 128 output tokens and one engine at a time. These rows use Spark's repeated river-town prose. Both tokenizers produced identical prompt token IDs at 512 and 4,096 tokens, as checked during the original experiment.

| Engine and setting | 512-token prefill | Decode after 512 | 4K prefill | Decode after 4K |
|---|---:|---:|---:|---:|
| Spark, drafting off | 891.3 | 40.8 | 990.8 | 40.0 |
| Spark, `--mtp 1` | 936.8 | 71.0 | 964.8 | 71.7 |
| Spark, `--mtp 2` | 938.6 | 75.7 | 963.9 | 79.5 |
| llama.cpp, drafting off, ubatch 512 | 1,631.7 | 42.6 | 1,826.2 | 41.9 |
| llama.cpp, MTP 2, ubatch 512 | 1,525.1 | 88.5 | 1,736.5 | 87.1 |

At 4K, matching this llama.cpp configuration requires roughly **1.84x Spark's plain prefill rate**, versus about **1.05x its plain decode rate** or **1.10x its two-draft decode rate**. These differences identify where to investigate; they do not isolate a kernel cause.

Spark used chunk 4,096. Its rows are mean/min/max records over three in-process repetitions; the first repetition is included. The first baseline's 512-token prefill ranged from 735.8 to 970.0, so its low mean includes a cold first-use effect. Its 4K prefill ranged from 990.1 to 991.9. llama.cpp rows average three requests after a separately retained warm-up at each length. Every llama.cpp request reported zero cached tokens and all 128 output tokens. A ubatch-4,096 control reached 1,799.5 prefill and 42.0 decode after 4K.

The installed comparator is Ollama's bundled llama-server, `0.8.0-dev`, commit `39febd2ad`, with its CUDA 13 backend explicitly loaded. This is a comparison against that build, not an upstream-latest claim. llama.cpp times 127 forward steps for its 128 output tokens; Spark's benchmark performs 128 steps. Sub-percent differences are not meaningful here. Arms ran sequentially, without randomized or alternating order.

The first llama.cpp attempt fell back to CPU and was rejected. That CPU fallback was excluded from the GPU results. The first valid GPU warm-up was also much slower than subsequent requests; it is excluded. Spark's first NVRTC compilation took approximately 93 seconds, separately from inference timing.

### Drafting on actual short tasks

Each task generated 128 tokens from a manually framed chat prompt. These are **one run per setting and task**, with a fresh model load; they establish useful candidates, not stable task-wide speed estimates. The cap can truncate an answer: these checks test output preservation, not task correctness or complete JSON validity. The original fixtures, outputs and acceptance logs are no longer included.

| Task | Drafting off | One draft | Two drafts | Output versus drafting off |
|---|---:|---:|---:|---|
| Winter electricity-grid explanation | 40.87 | 64.57 | 57.44 | Byte-identical in both draft modes |
| Python LRU cache implementation | 40.85 | 69.06 | 70.00 | Byte-identical in both draft modes |
| Structured project JSON | 40.55 | 73.59 | 72.91 | Byte-identical in both draft modes |

One draft improved measured decode by 58–81% across these three checks. Two drafts won the repeated-prose benchmark but lost to one draft on the prose task: acceptance fell from 72.0% to 53.2%. Use **`--mtp 1` as the next chat/coding tuning candidate for this file**, and compare it with two drafts on longer representative tasks before saving a calibration. Runtime defaults and calibration files were not changed.

Teacher-forced top-token agreement with llama.cpp was 125/128 after the 512-token prompt and 128/128 after 4K: **253/256 overall**. This used the original llama.cpp continuations and Spark's default numerics. It covers two repetitive prompts, not a PPL/KLD evaluation or broad quality qualification.

### Settings that did not improve the baseline

| Spark setting, drafting off | 4K prefill | Decode after 4K |
|---|---:|---:|
| Default 256-thread GEMV blocks, chunk 4,096 | 990.8 | 40.0 |
| 128-thread dense GEMV blocks | 989.0 | 39.8 |
| 512-thread dense GEMV blocks | 982.9 | 38.9 |
| Chunk 1,024 | 981.0 | 39.9 |

Keep the existing launch shape and chunk for this workload. Tuning arms explicitly used eight CPU threads, while the initial baseline used automatic selection; this fully GPU-resident dense model had no CPU expert work. A background file hash overlapped the 512-thread experiment, so it is not suitable for a close comparison. The original sweep records are no longer included.

### Reproduction

The original run-specific scripts and raw results are no longer included. For a new experiment,
use [the maintained benchmark workflow](../BENCHMARKS.md#benchmark-workflow) with the model and settings above.


<a id="three-tiers"></a>

## Spark Fast / Medium / High comparison

Read the [archive notes](#archive-notes) before reproducing these results.

These measurements compare the three model files in Spark's reference recommendation on the same Windows
RTX 4070 Ti SUPER PC (16,376 MiB VRAM, Ryzen 7 7700, about 32 GB system RAM). The names describe intended
memory layouts and workloads. This experiment measures speed and loading behavior, not relative answer quality.

### Results

All six controlled invocations succeeded on CUDA; binary hash and model file size/mtime checks were unchanged
at completion. Means over three repetitions, in tokens per second:

| Tier | Prefill 512 | Decode after 512 | Prefill 4,096 | Decode after 4,096 |
|---|---:|---:|---:|---:|
| Fast / Low | 3,546.9 | 220.0 | 4,555.8 | 214.5 |
| Medium | 517.7 | 60.4 | 654.2 | 64.0 |
| High | 204.5 | 22.7 | 32.3 | 16.7 |

Ranges across the three repetitions (min–max, not confidence intervals):

| Tier | Prefill 512 | Decode after 512 | Prefill 4,096 | Decode after 4,096 |
|---|---:|---:|---:|---:|
| Fast / Low | 1,423.4–4,618.0 | 216.5–222.1 | 4,545.8–4,561.3 | 212.4–215.9 |
| Medium | 27.9–768.8 | 48.8–66.2 | 301.6–833.1 | 62.4–64.8 |
| High | 14.9–368.7 | 17.8–25.1 | 29.4–37.6 | 14.5–18.0 |

Fast generates about **3.35×** as fast as Medium after 4K; Medium generates about **3.83×** as fast as High.
High processes the 4K input about **20.3× more slowly** than Medium in this fixed chunk-512 configuration.
The short-context High result therefore should not be used to predict its long-input latency.

#### Placement and model-switch samples

| Tier | GPU-resident experts | Fraction of experts | Short-sample decode | Sample process wall time |
|---|---:|---:|---:|---:|
| Fast / Low | 10,240 / 10,240 | 100% | 218.60 tok/s | 19.09 s |
| Medium | 10,080 / 24,576 | 41.0% | 35.03 tok/s | 42.25 s |
| High | 4,944 / 24,576 | 20.1% | 14.57 tok/s | 64.33 s |

Each sample generated 128 tokens from a 54/55-token prompt. The wall times include loading and setup, and
the page cache was not cleared. They must not be interpreted as just generation time or API time-to-first-token.
The slower Medium/High samples versus the repeated benchmark demonstrate why the previous warm, short
Medium result around 66 tok/s is not a model-switch latency guarantee. These are different prompts as well
as different cache states, so they do not isolate a cache-only causal effect.

Fast's measured plan holds every expert in VRAM, matching the intended Fast layout. Medium and High use
CPU expert offloading. High's 83.86 GB file exceeds this PC's combined GPU and system memory before runtime
overhead. During its long-input pass, three systemwide disk-read samples ranged from **246 to 359 MB/s**,
while total CPU utilization was **5.9–10.0%**. This is consistent with I/O wait contributing to the slow
prefill; it is not proof that all disk reads came from Spark or a per-process bottleneck breakdown.

The original per-tier records, telemetry, output samples and discarded attempt are no longer included.
Samples were capped and were not graded for correctness or completeness.

### Models and execution

| Tier | Model | Download size |
|---|---|---:|
| Fast / Low | Qwen3.6-35B-A3B Uncensored HauhauCS Aggressive IQ2_M | 11.66 GB |
| Medium | Qwen3-Next-80B-A3B Instruct Abliterated Q3_K_S | 34.55 GB |
| High | Qwen3.8-Flash-Next GSQ-RCO Abliterated IQ3_S, both shards | 83.86 GB |

Models are the files under `%LOCALAPPDATA%/spark/models/{Fast,Medium,High}`. All runs use the separately built
`target/qwen3next-build/release/spark.exe`, including the legacy Qwen3-Next loader fix. No engine code, GPU
power limits, runtime defaults, calibration files or routing profiles were changed for this experiment.
The already-running Spark server was left running without a loaded GPU model (about 937 MiB GPU use before
the test); benchmark processes run one at a time.

Common explicit options: CUDA device 0, 8,192-token context capacity, f16 KV, chunk 512, eight CPU workers,
512 MiB VRAM margin, 4,096 MiB conversation-state RAM cache budget, short-prompt threshold 32, MTP 0,
speculation off, and fixed experts. Fixed placement ignores saved routing profiles and adaptation, so these
are controlled settings rather than measurements of each model's best calibrated configuration.

An initial pass was stopped after discovering that High had a saved short-prompt threshold of 513. Its
artifacts were excluded. The retained comparison uses
`--short 32` explicitly for all three, under `target/three-tiers-20261203-controlled`.

### Method and interpretation

Each tier first generates up to 128 tokens on the same short ChatML prompt, with an empty think block to
request a direct answer. The actual prompt/output token counts and native timings are retained. This is
one model-switch sample per tier, in Fast → Medium → High order. It is not a controlled cold-disk test:
the OS page cache is not cleared. Its wall time includes model loading, GPU setup and generation, plus up
to roughly one second of process polling. It is not API time-to-first-token.

Each tier then runs one fresh benchmark process with three state resets at 512 prompt tokens and three at
4,096 prompt tokens, requesting 128 generated tokens each time. The first repetition is included. Input is
the same checked-in 54,572-byte mixed operational prose / Rust / Python fixture, rather than a repeated
paragraph. Each model tokenizes the fixture itself, so equal token depths can cover slightly different text
prefixes. The native benchmark truncates/repeats to the requested depth; this fixture is long enough for 4K.
Generated continuations can end before the requested limit; the native rate uses the actual output count,
but its JSON stores only the requested count. Rates are means with min/max over three repetitions.

The sample generation before the benchmark is excluded from benchmark averages. It primes some caches but
does not remove a fresh process's first-use work, and loading the intervening models can evict cached data.
Fast → Medium → High order is not randomized. This is an initial tier comparison, not a statistical ranking
over tasks, a quality assessment, or a steady-state-only benchmark.

The report records GPU placement plans, native expert counters, and lightweight Windows working-set/private
memory samples. Process working set includes mapped pages; it does not account for all standby file cache.
Private bytes measure committed memory, not physical host RAM consumption. GPU telemetry includes other
desktop use. These memory counters do not identify physical SSD reads or establish complete per-expert RAM
residency. A separate three-second systemwide physical-disk and CPU counter snapshot was collected while
High's long-input test was running; it is not per-process I/O attribution.
File sizes, mtimes and the first 8 MiB SHA-256 of each shard are recorded;
whole-model content hashes are not computed. Binary and fixture hashes are complete SHA-256 values.

### Reproduction

Use [the maintained benchmark workflow](../BENCHMARKS.md#benchmark-workflow) with the common settings above,
the three model files, and a sufficiently long mixed-text fixture. The original tier runner and
fixture are no longer included, so a new run is a new experiment rather than an exact replay.


<a id="q3-validation"></a>

## Spark IQ3_M drafting validation

Read the [archive notes](#archive-notes) before reproducing these results.

On the existing RTX 4070 Ti SUPER, MTP drafting improved full-length decode on all five valid prompt/style cases. After a 4K prompt, prose rose from 39.9 to 70.4 tok/s with one draft, and code from 39.9 to 72.6 with two drafts. These are gains from existing settings; no inference implementation or defaults changed.

Measured 2026-12-02: Windows x86_64, RTX 4070 Ti SUPER 16 GB, unchanged 285 W power limit, Ryzen 7 7700, eight explicitly selected CPU threads. CUDA, 8,192-token context capacity, f16 KV, chunk 4,096, short threshold 32, greedy, seed 1, lookup speculation off, fixed experts. This is a dense `qwen35` model; CPU expert offloading is not exercised.

### Model and build

Existing file: `Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ3_M.gguf` (12,789,303,424 bytes). `IQ3_M` is the existing filename label; its mixed tensor formats include IQ3_S and higher-precision tensors. The file was not converted or requantized. Its full SHA-256 matches the earlier [PC audit](#pc-performance).

- Model SHA-256: `3cc4a8a9e1903c12e1b5c25df8921e7989a425a4998d2bc7ab9a9f303cebb2fa`.
- Spark binary SHA-256: `99545ef03158a9f4c70070d9b8e6a17d32b615c53c13c0022751b3afa4a7fe0d` (unchanged at completion).
- Spark version 1.4.5, the same release binary as the earlier PC audit. The original arguments, hardware probes, per-invocation telemetry and source hashes are no longer included.

### Decode results

Median tok/s across three measured process invocations; parentheses give the observed min–max. Each process benchmarks 512 then 4,096 prompt tokens, one native repetition each. Nine separate warm-up processes are excluded. The five rows below all produced the full 128-token continuation in exact-prompt follow-up checks.

| Text style | Prompt tokens | MTP off | One draft | Two drafts | Best gain vs off |
|---|---:|---:|---:|---:|---:|
| prose | 512 | 40.7 (40.5–40.7) | 71.9 (70.1–71.9) | 68.2 (68.1–68.2) | +76.7% |
| prose | 4,096 | 39.9 (39.7–39.9) | 70.4 (70.2–70.4) | 69.5 (69.3–69.6) | +76.4% |
| coding | 512 | 40.7 (40.7–40.7) | 69.8 (69.6–69.8) | 72.4 (72.4–72.4) | +77.9% |
| coding | 4,096 | 39.9 (39.8–39.9) | 69.3 (69.3–69.4) | 72.6 (72.5–72.6) | +82.0% |
| structured | 512 | 40.7 (40.5–40.7) | 64.0 (64.0–64.1) | 59.0 (59.0–59.0) | +57.2% |

One draft is the stronger tested prose setting and the stronger structured setting at 512 tokens. Two drafts wins code by a smaller margin. These findings support testing `--mtp 1` as a balanced starting point, then measuring `--mtp 2` on the actual workload. No calibration file or default was saved.

### Prompt processing

Median prefill tok/s from the same measured invocations. MTP adds prompt work and did not improve prefill here.

| Text style | Prompt tokens | MTP off | One draft | Two drafts |
|---|---:|---:|---:|---:|
| prose | 512 | 948.8 | 943.1 | 938.0 |
| prose | 4,096 | 980.1 | 965.1 | 964.6 |
| coding | 512 | 949.9 | 940.4 | 939.4 |
| coding | 4,096 | 981.1 | 963.2 | 965.3 |
| structured | 512 | 951.4 | 939.1 | 937.8 |

### Output and continuation checks

For every exact benchmark prefix, a tokenizer-only Rust helper reproduced the native benchmark’s token repetition/truncation, decoded it to text, and asserted that re-encoding preserved every token ID. Fresh `generate` runs then confirmed actual continuation lengths and compared stdout bytes across draft settings. All 18 checks matched plain output; 15 generated 128 tokens and the three structured-4K checks generated one token. The original exact-prefix check records are no longer included.

Three separately framed chat tasks each generated 256 tokens under all three settings. Both draft modes were byte-identical to plain output for every task. These are single-run task checks, not the repeated benchmark above:

| Short task | MTP off tok/s | One draft | Two drafts | Generated per setting | Output |
|---|---:|---:|---:|---:|---|
| prose | 40.85 | 64.91 | 60.01 | 256 | byte-identical |
| coding | 40.86 | 69.22 | 70.71 | 256 | byte-identical |
| structured | 40.85 | 71.89 | 73.69 | 256 | byte-identical |

These checks establish output preservation on the tested continuations. They do not establish semantic task correctness, complete JSON validity after truncation, or broad model quality. PPL/KLD was not run.

### Excluded and incomplete attempts

- The first structured fixture immediately produced EOS at 4K, giving 0.0 decode tok/s. The runner correctly stopped. That entire first attempt was excluded from the results above.
- The replacement structured corpus is a deterministic unfinished list of 128 JSON objects. Its 4K prefix still produces just one continuation token, verified for MTP 0, 1 and 2. Its native medians were 35.0 / 32.1 / 24.1 tok/s, but these are startup/short-continuation measurements, so all nine corresponding timed rates are excluded from the full-length comparison.

### Method and limits

- Three draft settings, three text styles, two prompt depths, three measured repeats: 54 timed rate records. Nine structured-4K records are excluded, leaving 45 full-length timing records.
- Each measured cycle rotates draft-setting order by task and cycle (a three-arm Latin ordering). The original detailed schedule is no longer included. One engine runs at a time. Fixtures, settings, model and binary are fixed.
- Each invocation starts a fresh engine process. Separate warm-ups prime filesystem/kernel caches but do not remove every new process’s first-use graph work from native timers. Native throughput excludes model load; recorded process wall times include it. The 4K row follows the 512 row in each process.
- Prose and code fixtures are repeated/truncated to the requested token depth. Structured text is a generated JSON corpus. These are synthetic context workloads; the separate chat-task checks are short. No long real-document corpus, prefix-cache reuse, concurrency, API time-to-first-token or cold-disk performance was measured.
- Three repeats provide limited variability coverage. Min/max ranges are not confidence intervals. The exact-prompt checks are follow-up validations, not extra repetitions pooled into the medians.
- No power, clock, runtime-default, calibration or weight changes were made. No kernel profile was obtained in this run.

### Reproduction

The original matrix runner, exact-prefix helpers, fixtures and raw archive are no longer included.
Use [the maintained benchmark workflow](../BENCHMARKS.md#benchmark-workflow) for new measurements, and verify
actual continuation lengths before comparing drafting settings.


<a id="legacy-next"></a>

## Spark legacy Qwen3-Next compatibility validation

Read the [archive notes](#archive-notes) before reproducing these results.

The model used in the Medium benchmark stores its DeltaNet input projections as `blk.*.ssm_in.weight`, in per-key-head
`[q, k, v, z]` order. The earlier Spark loader only understood separate QKV/gate projections and the newer
contiguous `attn_qkv_gate` layout. This produced `missing tensor blk.0.attn_qkv.weight` before inference.
The GPU-load wrapper's VRAM advice was incidental to this tensor-layout error.

The model's original packed layout and modern projection layout are described in
[llama.cpp's Qwen3-Next implementation](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen3next.cpp).
The loader now gathers whole quantized rows into canonical QKV and gate tensors at load time. It preserves
their quantization and per-tensor scale, then uses the existing forward and GPU kernels. Canonical projections
take precedence when both layouts exist. Copied rows are owned by the model, released on unload, and restored
when a baked adapter is removed. The existing grouped beta/alpha split also now uses owned storage.

For Q3_K_S, the 36 packed input projections total **389,283,840 bytes (371.25 MiB)** of additional host copies.
The beta/alpha copies already required by this file total **2,027,520 bytes (1.93 MiB)**. GPU projection sizes
are the same as the corresponding separate-projection file. The one-time CPU copies add loading work; the
forward has no extra row reorder or dequantization step. Additional host memory can still matter on machines
close to their RAM limit.

### Validation

On macOS arm64, `cargo test --locked` reports the three already documented baseline failures:
`cpu_moe::tests::x8_tiles_match_dots`, `cuda::tests::kernel_names`, and `cuda::tests::kernel_names_tu11x_dp4a`.
With only those three excluded, **492 tests passed, 14 were ignored, and none failed**. GPU/model-dependent
tests that return early on this host do not establish GPU coverage.

The new synthetic tests exercise nontrivial head grouping with unequal key and value head widths, F32
projection results, exact Q3_K row bytes, scale preservation, malformed shapes, canonical precedence, and
baking/removing an adapter on a synthesized projection.

### Target PC method

The target is Windows, RTX 4070 Ti SUPER (16,376 MiB VRAM), Ryzen 7 7700, 32 GB RAM, driver 621.40.
The actual model is Spark's moved file:
`%LOCALAPPDATA%/spark/models/Medium/Huihui-Qwen3-Next-80B-A3B-Instruct-abliterated.Q3_K_S.gguf`
(34,547,444,384 bytes). The original executable reproduces the missing-tensor error on this file.

The existing `spark.exe` was running, so the candidate was built separately:

```sh
cargo build --release --locked --bin spark --target-dir target/qwen3next-build --config 'build.build-dir="target"'
```

The old executable cannot benchmark the packed file. To compare the same weights, `validate.py` creates a
projection-only canonical first shard, and hard-links the unchanged user model as its second shard. The
original executable reads these pre-reordered projections; the candidate reads the original packed file and
reorders them itself. Both use the same expert weights. This is a Spark validation fixture, not a general
model converter. It does not modify the user model.

Greedy output is compared on prose, Python and JSON prompts, each capped at 64 tokens. This checks output
preservation, not task completeness or broad model quality. The speed experiment uses CUDA, one GPU/request,
4,096-token context capacity, f16 KV, chunk 512, eight CPU workers, 512 MiB VRAM margin, drafting off and fixed
experts. It uses the repeated prose fixture at 512 prompt tokens and 64 decode steps. Each native invocation
averages two in-process repetitions, including first-use graph work. One invocation per arm is discarded as
warm-up, followed by ABBA and BAAB ordering (four measured invocations per arm).

This is a short compatibility experiment. It does not establish long-context, concurrent, adaptive-cache,
cold-disk, CPU-only, Vulkan or HIP performance, and it is not a speed comparison against llama.cpp.

### Target PC results

The patched executable successfully loads the original moved model on CUDA. All three 64-token greedy
outputs are byte-identical to the control. Both arms allocate the same GPU plan: 1,440 MiB for weights,
state and scratch, 13,097 MiB for expert slots, and 10,160 of 24,576 experts resident. All short benchmark
invocations report the same routing miss count (35,970), with no swaps.

Initial experiment: median native mean across four measured invocations per arm; parentheses give the
range of those invocation means. Rates are tokens/second.

| Path | Prefill | Decode |
|---|---:|---:|
| Original executable, canonical projection fixture | 486.35 (472.7–490.1) | 64.40 (62.8–64.8) |
| Patched executable, original legacy GGUF | 466.90 (405.6–490.2) | 63.65 (55.6–64.4) |
| Candidate median change | −4.0% | −1.2% |

The candidate has one conspicuously slow invocation: first prefill 26.6 tok/s versus its other repetition's
784.7 tok/s, included in the table above. The cause of this outlier was not isolated. The original
path also has a large gap between its first and later repetition. These data alone cannot establish zero
performance degradation.

The follow-up `repeated.py` uses the same settings, one discarded invocation per arm, then ABBA with eight
native repetitions per invocation. First-use work is still included, but contributes less to the average.
It keeps the original experiment intact and writes separate `repeated-*` records.

Follow-up results: median native mean across **two measured invocations per arm**; parentheses give their
range. These are small samples, not confidence intervals.

| Path | Prefill | Decode |
|---|---:|---:|
| Original executable, canonical projection fixture | 718.55 (714.0–723.1) | 66.15 (66.1–66.2) |
| Patched executable, original legacy GGUF | 709.35 (691.9–726.8) | 66.30 (66.3–66.3) |
| Candidate median change | −1.3% | +0.2% |

The longer repetition test shows comparable throughput with overlapping prefill ranges and no decode loss
in this sample. It does not prove zero overhead for every workload. The support change adds no per-token
reorder and preserves the quantized projection bytes; its explicit cost is the one-time load work and host
copies. Both short and longer experiments are summarized above, including the outlier. The temporary canonical
projection fixture and its hard link were removed after testing; the user model remains unchanged.

The original comparison records, source manifests and run-specific validation helpers are no longer
included. The results above preserve both experiments and their limits. Use the maintained comparison
workflow below for a new run; reproducing the compatibility control also requires a canonical-projection
fixture made from the same model weights.


<a id="archive-notes"></a>

## Archive notes and reproduction limits

The older records were written during development and later edited to use Spark identifiers and generic paths.
Recorded timings, token IDs and numerical results describe the inputs at measurement time; hashes of text that was
edited afterwards are not checksums. The raw performance and parity archives are not included, so use the retained
tables within their stated scope and limitations.

Current runtime configuration uses `SPARK_*`, benchmark records use `spark.bench.v1`, and metrics use `spark_*`.
Labels for other engines identify the comparison software only; they are not measurements of the current Spark source.
Command strings in older records use the tool paths of their time: the scripts now live under `tools/benchmarks/`,
`tools/testing/`, `tools/codegen/`, `tools/models/` and `tools/profiling/`.
Generate new raw reports under `target/` using the maintained tools.
