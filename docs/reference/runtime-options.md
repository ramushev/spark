# Runtime options and serving reference

[Overview](../../README.md) · [Usage guide](../USAGE.md)

Use this guide for terminal and browser chat, API requests, caching, calibration and hosting.

- [Terminal](#terminal) · [Chat and Monitor](#chat-page) · [Logs](#request-logs) · [Flags](#flags)
- [Server API](#server-api) · [Prompt caching](#prompt-caching) · [Multiple GPUs](#several-gpus) · [Dense models larger than VRAM](#dense-split) · [Page cache](#page-cache)
- [Calibration](#calibration) · [Deployment and hosting](#deployment)

<a id="usage"></a>

## Using Spark

Everything here applies to `spark chat`, `generate`, `bench` and `serve` unless noted. See the
[README](../../README.md) for install and a quick start, and [deployment](#deployment) for running a server for other people.

## Terminal

`spark interface` is a short set of questions in the terminal: the model (a numbered list of the last 10
models picked here, the last one first, then the models folder and the Hugging Face and llama.cpp caches; its last
row takes a path to one file, or to a folder whose models it then lists), the mode (chat in the terminal,
chat page in the browser, API server, speed test), GPU or CPU, which GPUs (every NVIDIA card by default; for other
cards type their numbers, such as 0,1), the context length and, for a server, the address.
Enter takes the default in brackets. It prints the command the answers make and runs it, so the command can be
copied for the next time. `--models-dir DIR` lists another folder.

On a terminal the engine's notes on stderr are dim, `warning` and `error` are coloured, and the terminal chats show
the prompt in colour and the reasoning dim. Output that goes to a pipe or a file has no escape codes; `NO_COLOR=1`
turns them off on a terminal too. A failed command prints one `error: ...` line and exits with status 1.

Spark is built and updated from this source tree with `cargo build --release --locked`.

## Chat page

`spark` with no arguments starts the server on http://127.0.0.1:8080 and opens Monitor. The Chat section keeps chats in
the browser, downloads models from Hugging Face (Models settings; `HF_TOKEN` for gated repos), switches between the
models in the models folder (`%LOCALAPPDATA%\Spark\models` on Windows, `~/.local/share/spark/models`
elsewhere, or `serve --models-dir`) and the GGUF files that the Hugging Face cache (`~/.cache/huggingface/hub`,
`HF_HUB_CACHE`, `HF_HOME`; `hf download` and llama.cpp `-hf`) and llama.cpp's cache (`~/.cache/llama.cpp`, `LLAMA_CACHE`)
already hold, loads a `.gguf` file from any other folder by its full path (Models settings;
`POST /api/load` with `"path"`, admin key only; the path is one the server sees, so in a container it is a path inside
the container). Chat’s right sidebar identifies the model behind the latest reply, then shows decode speed, first-token latency,
elapsed time, a token receipt with the finish reason, and context headroom. Expand **Sampling values** to see the
temperature, top p, top k, seed and reply limit sent with that request. Older replies show unavailable fields when
they predate recording. Status appears once at the top in mint green; errors remain red.
System information, hardware details and server totals are available in Monitor.

Messages can be edited, resent, deleted, regenerated, or continued. Use **Instructions** for the current chat
and **Export chat** to save the conversation as Markdown or JSON. The **Chat history** menu backs up all
conversations or imports a JSON backup into this browser.

**Settings → Chat** holds the default instructions, reply limit, thinking effort, presets, and advanced
sampling. Changes apply to the next reply. **Settings → Tools** lists MCP servers, browser tool selections,
permissions, and limits. **Settings → Access** shows the access mode, client endpoint, and browser key.

**Settings → Models → Runtime settings** controls the server's context window, RAM reserve, VRAM reserve, KV cache,
chat cache, MTP drafts, and prefill chunk. Under the reserves the page says how much RAM and VRAM that leaves Spark
(see [Memory reserve](#memory-reserve)). Use **Apply & reload** to submit edits to the loaded model, or **Apply & load** to
start an installed model with those edits. Settings apply server-wide until restart. Switching models leaves
pending edits in the browser. **Calibrate** uses pending runtime settings and replaces prefill and MTP values
with its measurements. Server load options are sent as `options` to `POST /api/load`.

The left rail selects Monitor, Chat, Logs, or Settings. The context column holds chat history or the Settings
categories. On small windows, it opens from the navigation button or when you select Chat or Settings.
Lagoon is the shared palette; model changes and old saved theme preferences do not change it. Open the page with
`#selftest` at the end of the address to run its built-in checks.

Server details stay docked on the right in Chat. On narrow windows they become a scrollable
strip below the main area, keeping the conversation and composer visible.
The details panel shows the current browser's Next reply limit, updating as Max tokens changes or a preset
is applied. Requests already generating retain their original limit; Continue and Regenerate use the current setting.
This is the requested ceiling for the next reply, subject to available context; it does not resize
the model's context window. Change the context size in Models and apply and reload to resize that window.

The chat composer's **Think** menu offers **Off**, **Low**, **High** and **Extra high**. It shares the thinking
effort in **Settings → Chat**, so changes in either place apply to the next request. New presets save this setting.
Qwen4 uses these
effort levels; other models use the levels they support or only the thinking on/off switch. Effort influences
reasoning without imposing a thinking-token limit. Existing Think preferences carry over as Off or High.

### Monitor and expert activity

Monitor opens by default at `/` and presents system telemetry, expert activity, and generation rates together.
`/monitor`, `/dashboard`, and the older Monitor subsection links open that same page. Chat opens at
`/chat` and Logs at `/logs`. Shared settings open at `/settings`, with category
links such as `/settings/replies` and `/settings/connections`. Reloading a deep link returns to that destination.
Switching sections keeps an ongoing reply and the chat draft intact. Chart interaction inspects telemetry in place;
only navigation links change the destination. Open Logs to inspect individual requests.
Decode uses a rolling
60-second chart, sampled about once per second, with throughput over the last two seconds. Its scale starts at
zero and rounds up with at least 15% headroom. Idle zeroes stay visible; missing observations break the line.
One measurement is a dot rather than a line stretched across the chart. Sampling continues in Chat while the
page is open; a reload starts a new decode history. Prefill shows completed prompt averages at their request
times in the same 60-second range, since live prefill progress is not currently reported.
Chat’s sidebar uses usage and timing data saved with replies in that conversation. When those measurements
are unavailable, it still shows the loaded model’s context capacity and the chat’s message count. Token usage
and reply speed remain unavailable until measured; requests from other clients do not replace the selected
chat’s measurements. During generation, the sidebar shows the current reply’s running average decode speed
from that request’s accepted-token counter, including reasoning and held tool calls. The stream reports progress
about every 200 ms while tokens are generated; it does not count network chunks as tokens. Final usage and timing
replace the live values when the reply completes.
Output covers all clients connected to this server, including other computers, streaming and non-streaming
API requests, reasoning and held tool calls. Short replies completed between polls still appear in the chart.
The server keeps a cumulative accepted-token counter, so finishing or overlapping requests does not reset
throughput. Interrupted output is included. The activity label shows Reading, Generating, or counts
for both stages when requests overlap. Loading model, Ready and Unloaded describe the other server states.
VRAM usage is the last snapshot taken after loading or completing a request.

The dashboard's expert map shows one actual expert in one layer per square. It shows every layer in a compact
matrix, with squares that expand to fill
the available row width and 1-pixel gaps. Expert IDs run left to right. Each layer uses the fewest rows that fit
with a minimum square size of 4 pixels; experts are divided evenly across those rows, and each row fills the width.
Resizing the dashboard adjusts the grid automatically. The axis reports the number of rows per layer when
wrapping is needed; draft layers have a `D·` prefix. Larger maps scroll with the
dashboard. Each layer uses one Canvas 2D surface rather than one HTML element per expert. Updates redraw only
changed squares; resizing redraws the layer at the display's pixel density. There are no hover tooltips.
Use Tab to focus a layer, then the arrow keys to inspect experts. Home and End jump to the first and last
expert; Escape clears inspection. The selected expert's layer, ID and state appear below the legend:

- **Gray:** outside VRAM, with partial or unconfirmed RAM residency. This does not necessarily mean an SSD read.
- **Green:** currently cached in VRAM, including experts that also have a RAM copy.
- **Blue/violet:** outside VRAM, with every page of the expert's gate, up and down weights confirmed in RAM.
- **Yellow:** recently routed during generation; this can include an expert computed on the CPU.

Routing is sampled at most every 250 ms per layer. Yellow covers the last 1.5 seconds and clears when generation
ends; it does not mean that every yellow expert is executing simultaneously. Residency reflects cache placement,
including adaptive swaps. The counts cover all reported layers, including a loaded MoE draft layer where present.
The summary shows total experts, cached in VRAM, confirmed in RAM outside VRAM, and recently routed.
The RAM count shows `–` when all experts outside VRAM have unconfirmed residency.
Residency does not measure actual disk reads.

RAM residency is checked in the background at most once every two seconds while the expert map is requested, without reading,
prefetching or pinning the weights. Linux and macOS use `mincore`; Windows uses `QueryWorkingSetEx` to confirm
the process working set, so pages in the Windows standby/file cache may remain unconfirmed. Linux files not owned
by the current user, missing tensors, heap overrides, unsupported platforms and failed queries are unconfirmed.
An expert is confirmed only when all pages of all three weight matrices are resident. The RAM count excludes
experts already in VRAM; keyboard inspection shows both copies independently. The RAM count includes confirmed experts only
and may undercount when some states are unknown. `–` means none of the experts outside VRAM have confirmed RAM telemetry.

The stats map retains `cached` and layer `resident` for VRAM compatibility, and adds `cached_ram`, `ram_unknown`,
`ram_method` (`page_cache`, `working_set`, or null), `ram_sample_ms`, and one layer `ram` string. Its characters are
`1` (confirmed), `0` (not fully resident), or `?` (unconfirmed), in expert ID order. RAM is a periodic snapshot;
the operating system can evict pages between queries.

Per-expert telemetry currently covers the main inference engine's MoE models on GPU and the CPU reference path.
Specialized model forwards display an explicit unavailable message. Dense models report that they have no routed
experts. Expert activity is requested with `GET /api/stats?experts=1`; ordinary stats omit the map. The map is admin-only
when API keys are configured, and `--no-webui` disables both Chat and Dashboard assets. Closing the observing views
lets the sampling subscription expire after four seconds. No additional service or network assets are needed.

### Request logs

Open **Logs** to follow queued and active requests or inspect completed, failed, and interrupted requests.
The page captures Chat and API generation requests to `POST /v1/chat/completions` and `POST /v1/messages`,
including non-streaming replies. Select a request to see the submitted body, any reasoning text the model
emits, its response, and tool calls. Requests rejected before Spark reads and authorizes them do not appear.

Spark saves the latest 100 finished requests per listening address, along with active requests, under
`request-logs` next to the default models folder. Finished output survives a restart. A request still active
when the server stops is marked interrupted on restart. Each request body is capped at 256 KiB and each output
field at 128 KiB. Spark omits authorization headers and recognized inline media payloads. The log can still contain
private prompts and responses.

`GET /api/logs` returns request summaries and `GET /api/logs/{id}` returns the selected request. In local mode,
anyone who can connect directly from the local network can read saved prompts and replies. In key mode, both
endpoints require the admin key. `--no-webui` disables request capture and log access. [Access modes](#access-modes)

### Tools (MCP)

The chat page can call the tools of Model Context Protocol servers. List the servers in a JSON file, in the format
other MCP clients use, and pass it with `--mcp <file>` (or `SPARK_MCP`; the default is `mcp.json` in the
`spark` folder that holds the default models folder):

    {"mcpServers": {
      "files": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/home/me/notes"]},
      "docs":  {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ..."}}
    }}

- Servers start when the page first asks for them. The Tools dialog shows each server, its tools and why a
  server did not start; untick a server or a tool to keep it from the model. The `tools` switch beside `think`
  turns tools on for the replies.
- Each call waits for your answer unless "run tools without asking" is on. The same dialog sets how many tool rounds one
  reply may take and how long a tool result may be.
- Only tools with text results. Resources, prompts, sampling and OAuth sign-in are not supported.
- Servers come from the file. In key mode, listing, reloading, and calling tools require the admin key. In local mode,
  these actions are available over direct local connections. For loopback connections, use `localhost`, `127.0.0.1` or
  `[::1]`. Anyone with local access can call the configured tools in that mode. [Access modes](#access-modes)
- Tool definitions are part of the prompt. Many tools cost context and prefill time; switch off what a chat does not
  need.
- The model needs a chat template with tool calls (the Qwen families have one).
- API clients are not affected: `/v1/chat/completions` and `/v1/messages` take the client's own `tools` as before.
- `SPARK_MCP_TIMEOUT` (seconds, default 120) is how long one answer from a server may take.
- On Windows a command starts through `cmd /c` (for the `npx`/`uvx` shims); this path is not tested yet.

## Flags

- `--backend NAME` GPU backend: `cuda`, `vulkan` or `hip` (AMD cards through ROCm, one device per run, see [HIP backend](backend-notes.md#hip)). Without it CUDA is used when it loads, else Vulkan.
- `--fast-cpu` (without `--gpu`) runs the CPU path with integer kernels instead of the F32 reference: activations
  are quantized to 8 bits (Q8_K) and dotted with the quantized weights directly, AVX2 where the machine has it.
  Compatible formats can share a Q8_K dot using integer codes and a scale and offset per weight group. Q1_0,
  PQ2_0, Q8_1, Q8_K, MXFP4 and TQ2_0 use the shared CPU path by default. Set `SPARK_CPU_SHARED_INT=1` to select it for
  the Q and IQ variants that also have dedicated kernels. The newly supported Q1_0, PQ2_0, Q8_1, Q8_K and MXFP4 formats are CPU-only.
  Formats without an integer kernel use a vectorized F32 dot. Batched prefill reuses unpacked
  weights across tokens without storing an expanded copy of the model. Logits can differ slightly from the reference, so greedy
  text can differ at a near tie. It is the mode to use on a machine without a usable GPU, including laptops whose
  integrated GPU is slower than their cores (on an i5-8365U with UHD 620, Qwen3.5 2B IQ4_XS decodes 7.6 tok/s on
  `--fast-cpu` and 2.5 tok/s on Vulkan). The prompt is prefilled 32 tokens at a time per layer, with the same
  result as feeding it token by token; Ternary Bonsai 2B Q2_0 on that CPU: prefill about 15 tok/s, decode about
  7.5 tok/s (`SPARK_CPU_PREFILL_CHUNK` sets the chunk). PTQ1_0 weights (Ternary Bonsai from PrismML) are copied at
  load to a 2-bit layout whose codes unpack with a shift and a mask, read in tiles of 8 rows when decoding and of 2 rows
  by 4 tokens when prefilling: Ternary Bonsai 2.5 27B on that CPU decodes 1.7 tok/s instead of 0.7 and prefills 2.5
  tok/s instead of 1.8. The copy is 34/28 of the file's size in RAM (6.3 GB for the 27B); `SPARK_PTQ1_REPACK=0` keeps
  the file's layout. Models with hyper-connections or sparse attention
  (`qwen4exp`, `sensenova_loop`) prefill token by token. A `--lora` adapter stays a run-time correction on this path, see
  [LoRA adapters](model-notes.md#lora). Applies to the Qwen-family forward; DeepSeek, GLM, Hy4, Inkling 2, Kolibri and Gemma 4 ignore it.
- `--ctx` KV cache size in tokens (default 4096). For Inkling 2, Hy4, GLM, DeepSeek, Kolibri and Gemma 4 it is the prompt plus reply limit instead, and the default is the context the model was trained on; their caches grow with the text.
- `--mtp [N]` speculative decoding with the model's draft head. Sampling keeps its distribution; batched verification can change greedy output at near ties. Needs a GGUF with an MTP head (for example the Qwen3.6-35B-A3B MTP files).
  Qwen3.8-Flash-Next (`qwen4exp`) takes its head from a companion file: `--mtp-model mtp-...-shared-Q8_0.gguf`.
  GigaChat 4 (`gigachat4`) drafts one token a step with the MTP block of its own file (`--mtp 1`, greedy decode on
  a GPU, not with a grammar). It is off by default; at a near tie the greedy output can differ from a run without it.
  Drafts only pay when most experts are in VRAM: on the 12 GB reference machine with the IQ2_XS file (CPU experts
  on most tokens) `--mtp 1` decodes slower than no drafts. With a `--device 0,1` split the head runs on the
  last device (EAGLE3 heads excepted: those decode without drafts on a split).
- `--draft-model PATH` speculative decoding with a separate draft model (needs `--gpu` and one stream, so not with
  `--parallel`). The target checks every drafted token, so a draft never decides a token; sampling keeps its
  distribution. As with `--mtp`, the batched check rounds differently from one-token decoding, so greedy output can
  differ from a run without drafts at a near tie. Two kinds of file work:
  - a DFlash or DFlash2 draft: a small block-diffusion model trained for one target model. It reads hidden states
    of the target and predicts a whole block of tokens in one pass; the target then checks the block in one
    batched pass and keeps the tokens that match. `--mtp N` caps the drafted tokens per step (default: the
    draft's block size minus one). The draft must be made for this target: its embedding width, its target
    layers and its tensor shapes are checked at load, and a file that does not fit is refused. When the target
    GGUF has its own MTP head, the DFlash draft is used instead of that head.
  - an ordinary smaller model with the same vocabulary as the target (default `--mtp 4`).

  `PATH` is a `.gguf` file, a Hugging Face `.safetensors` file with its `config.json` next to it, or a
  directory holding either. Safetensors DFlash checkpoints are converted once and written next to the source as
  `model-dflash-q4_0.gguf` (`SPARK_DFLASH_Q8=1` writes and reads `model-dflash-q8_0.gguf`;
  `SPARK_DFLASH_RECONVERT=1` converts again). `SPARK_DFLASH_BLOCK=N` fixes the block size instead of adapting
  it to how many drafts are accepted.
- `--spec-type LIST` drafts from text that is already in the context, with no draft model: a comma-separated
  list of `suffix`, `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache`. It pays on
  output that repeats the prompt (code edits, quoting, structured data). It combines with `--mtp`,
  `--mtp-model` and `--draft-model`: the lookup drafts when it finds a match (next to a DFlash draft, only on a
  long match) and the model drafts otherwise.
- Inkling 2 drafts with `--draft-model PATH` (a DSpark draft file) and with `--spec-type`; it has no MTP head, so
  `--mtp` and `--mtp-model` are ignored with a warning. Drafts need the GPU path, and one pass checks at most 16
  rows. In a layer whose experts are not all in VRAM the rows of a check share few experts, so on a card that does
  not hold the whole model a draft model gains little. RTX 3060 12 GB, `Inkling-2-Mini-IQ4_NL.gguf` (17.6 GB, 15
  of 24 expert layers in VRAM on CUDA, 16 on Vulkan), `bench --pp 512 --tg 128`, two runs of each: CUDA 31.1 and
  35.2 tok/s without drafts, 48.5 and 52.4 with `--spec-type ngram-simple` (the bench text repeats, so nearly
  every draft is accepted), 35.1 and 35.6 with the DSpark file (285 of 294 drafts accepted); Vulkan 22.8 and 27.0
  without drafts, 51.1 and 56.2 with the lookup, 29.2 and 30.4 with the DSpark file. The batched check rounds
  differently from one-token decoding, so greedy output can differ at a near tie.
- `--chunk`, `--threads` prefill chunk size and CPU expert threads. On a GPU `--threads` defaults to the physical
  core count (SMT siblings only add contention; on the 6-core/12-thread reference machine 6 beats 12 by ~20%).
  Without `--chunk`, a GPU load that runs VRAM out with the default (4096) or calibrated chunk halves it down to
  512 and loads again, saying which chunk it took; a `--chunk` given on the command line is kept and fails as before.
  [Calibration](#calibration) measures chunk, draft count and short-prompt threshold for the current model,
  backend and device order. Explicit flags override the saved settings. The load log reports where each value came from.
- `--preset FILE` (any command) reads flags from a file, one `name = value` line each, with the flag names
  (`-` or `_`), so the settings of a setup live in one file:

  ```toml
  # local-32k.toml
  model = "/models/model.gguf"
  ctx = 32768
  kv = "q8"
  fixed_experts = true
  device = [0, 1]
  ```

  `spark serve --no-auth --preset local-32k.toml` runs it, and a flag on the command line wins over the file
  (`--ctx 8192`). A key that only another command takes is skipped (one file serves `serve`, `chat` and
  `calibrate`); a key that is no flag at all is an error. A flag can be set to `true` but not turned off from the
  file. `spark calibrate --preset local-32k.toml` measures that setup and writes the tuned `chunk`, `mtp`
  and `short` into the file (a line it had is replaced in place, comments stay), where later runs read them as
  flags; the calibration file is written as before for runs without a preset.
- `SPARK_AVX512=1` uses the AVX-512 kernels for experts that run on the CPU, in a build for a CPU that has
  AVX-512 VNNI and VBMI (a `target-cpu=native` build on such a machine; the release binaries do not have them). Their
  results differ from the default kernels in the last bits, so greedy output can change at a near tie.
- `SPARK_TQ_F32=1` runs the CPU experts of trellis files (Gyro TQ2_T, TQK6, TQK7) with the f32 kernel. By default
  they use an int16 codebook against int8 activations, as the reference implementation does. On a Ryzen 5 7600X with the
  RTX 3060 at `--vram-margin 4096` (about 8 GB free) and `--fixed-experts`, Gyro-S decodes at 12.3-12.6 tok/s with the
  integer kernel against 8.3-8.7 with the f32 one. The two do not give the same bits, so greedy output differs.
- `--vram-margin` MB of VRAM left free (Settings: **VRAM reserve**, 512 by default). One value applies to every
  device; `512,256` gives one per device in `--device` order, and `0:512,1:256` gives one per GPU index. On a GPU that
  drives no display, `--vram-margin 256` keeps more experts resident (+1-2% prefill); 128 runs out of memory.
- `--ram-margin` MB of RAM left free for the system and other programs (Settings: **RAM reserve**, 512 by default),
  and `--max-ram` an absolute cap in MB that replaces it (0, the default, uses the reserve). See
  [Memory reserve](#memory-reserve).
- `--kv q8` halves the KV cache (345 instead of 650 MB at 32K) at about 6% slower 32K decode and 14% slower 32K prefill.
  `--kv q4` and `--kv q2` store it in 4-bit and 2-bit form (about 28% and 19% of the f16 size) for very long
  contexts. Attention then reads rounded keys and values, so the output can differ from f16; q2 differs most.
  The head size must be a multiple of 32, and `--llama-numerics` needs the f16 cache. `calibrate` takes the
  same `--kv` value as the runs that will use it.
- `--kv turbo4` (CUDA) uses TurboQuant: each 128-value K/V block is signed-Walsh rotated, quantized with
  4-bit Lloyd-Max centroids, and stored in about 28% of the f16 cache size. Q is rotated by the same transform
  when the K cache is TurboQuant, and the attention output is de-rotated when the V cache is TurboQuant.
  `--kv turbo4-3`, `turbo4-2`, `turbo3`, `turbo2` and `turbo3-2` select narrower K/V centroids.
- `--k TYPE` and `--v TYPE` set the two cache formats independently (CUDA). Either half may be `f16`, `q8`,
  `q4`, `q2`, `turbo4`, `turbo3` or `turbo2`; for example `--k f16 --v q4` or `--k turbo4 --v turbo3`.
  A mixed layout allocates each half with its own word width. The Vulkan backend only supports symmetric
  legacy formats. Text can differ from f16 because attention reads rounded keys and values.
- `calibrate --mtp-model PATH` / `--draft-model PATH` measures with a single model and that draft file loaded.
  `calibrate --model DIR` processes a model directory recursively. See [calibration](#calibration) for search settings.
- `--thinking-budget N` (`chat` and `serve`) ends the thinking block after `N` tokens by inserting `</think>`,
  so the model goes on to the answer (0, the default, is no limit). A request overrides it with
  `thinking_budget` or `chat_template_kwargs.thinking_budget` (Anthropic: `thinking.budget_tokens`).
- `--short N` prompts shorter than `N` tokens skip the batched prefill and go token by token (default: from
  `spark calibrate`, else 32).
- `--allowed-hosts ai-server.lan` (or `SPARK_ALLOWED_HOSTS`) allows a LAN name when `serve` is bound to `0.0.0.0`.
- `--no-webui` (`serve`) serves only the API: `/` answers `404` instead of the chat page.
- `--cors-origin http://127.0.0.1:9999` (`serve`, comma-separated, or `*` for any origin) lets a web UI served from
  another origin call the server from a browser. The responses carry `Access-Control-Allow-Origin` (the request's
  origin when it is listed, or `*`), `Access-Control-Allow-Methods`, `Access-Control-Allow-Headers` (`Authorization`,
  `Content-Type`, `x-api-key` and what the preflight asks for) and `Vary: Origin`, and a preflight `OPTIONS` is
  answered `204` before the key check. Cross-origin clients need key mode and a valid key on their data requests.
- `--auto-unload 600` (`serve`) frees the model after 600 seconds without a chat request: the VRAM and the memory of
  the process go back to the system, so an idle home server does not hold the GPU. The next chat request loads the
  model again with the same options and is answered after the load; the model stays in `/v1/models` meanwhile, and
  `/health` answers `200 {"status": "ok", "unloaded": true}`. Only chat requests count as use and load the model:
  the chat page, the model list, `/health` and the stats do not. The file stays in the page cache (`buff/cache`,
  which the system takes back when it needs the memory), so the load after an unload is faster than the first one.
  The saved conversation (prompt cache) goes with the model: the first request after a load prefills its whole
  prompt. To free the model on demand instead, choose **Unload** next to it in **Settings → Models**
  (`POST /api/unload`, admin key only); it comes back the same way, with the next chat request or **Load**.
- `--alias prism` (`serve`) is the model name in `/v1/models` and in the replies, whatever file is loaded (default: the
  file name), so clients set up for `prism` keep working when another model is loaded. Calibration and the expert
  profile stay per file.
- Models with separate forwards have different sampling, API and concurrency limits. Check
  [architecture compatibility](model-notes.md#model-compatibility) and [Server API](#server-api) before enabling a feature.
- `--ple FILE` (or `SPARK_PLE`) is for Qwen3.8 Flash-Next: the GGUF with the n-gram table
  (`per_layer_token_embd.weight`), for a model file without it (a `-noPLE` file) or to take the table from another
  file. Without `--ple`, a model file with no table takes the one `.gguf` next to it whose name has `PLE` in it and
  that holds the table; if there are none or several, the load stops and asks for `--ple`.
- `--lora PATH:SCALE` applies a LoRA adapter at runtime, see [LoRA adapters](model-notes.md#lora).
- `--mcp FILE` (`serve` only, or `SPARK_MCP`) lists the MCP servers whose tools the chat page may call, see
  [Tools (MCP)](#tools-mcp).

## Server API

`serve` speaks the OpenAI chat completions API (`POST /v1/chat/completions`, streamed or not, `GET /v1/models`).

- `GET /v1/models` lists the loaded model first, then every other model the chat page offers (the models folder, the
  Hugging Face and llama.cpp caches), each by its file name without `.gguf`. A chat request whose `model` is one of
  these names makes the server load that model in place of the loaded one, and is answered after the load; so a
  server started without `--model` serves whichever model the client picks. The replies in progress end first. A
  `model` that no listed file has is answered by the loaded model. If the load fails, the request gets `503` with
  the reason and the next chat request loads the model that was there before. With API keys only the admin key sees
  the other models and switches; a customer key sees and gets the loaded model.
- A streamed reply sends its response head when the model takes the request, before the prompt runs. While the prompt
  runs, and while the text of a tool call is held back, the stream sends the SSE comment `: keep-alive` every 15 s, so
  a client that stops after some minutes without a byte keeps reading. If the prompt fails after the head, the stream
  ends early.
  A model with its own forward (Inkling 2, Kolibri, Gemma 4, DeepSeek, GLM, Hy4) answers one request at a time; a
  streamed chat that waits behind another gets its head after 10 s in the queue and then the same comment every 15 s,
  so a client with a time limit for the head (OpenCode) waits for its turn. A refusal after that head is one
  `data: {"error": ...}` line.
- It runs one request at a time; `--parallel N` (GPU) decodes up to N together (4 requests: 164 tok/s in total on the
  RTX 3060, 41 each; see [deployment and hosting](#deployment)). From 4 requests decoding at once (16 for a model with experts;
  `SPARK_BATCH_MIN` sets the count), a model without MTP, LoRA, Hadamard rotation or hyper-connections (CUDA and
  Vulkan) runs them in one batched forward, and the prompts of requests that arrive together are prefilled together. For a MoE
  model each expert is read once for all requests of the step, and the CPU runs the experts that are not in VRAM.
  Slot state that does not fit in VRAM is kept in RAM, and `--parallel` is lowered to the slots that fit. For a model
  without experts each slot's KV cache starts at 512 tokens and doubles when a request needs more, up to `--ctx`, so
  short requests do not each hold a full context (Qwen3-4B Q4_K_M on the RTX 3060 at the default `--ctx 4096`: all 64
  slots fit and 64 clients get 1725 tok/s in total, against 12 slots and 528 tok/s before); a request whose cache
  cannot grow for lack of VRAM fails alone. That forward
  rounds differently from the single-request one, so greedy output under load can differ at near-ties from the same
  request run alone. An image request (`--mmproj`) takes a slot too: its prompt runs a token at a time between the
  other slots' steps, and its reply decodes beside the batched forward, one token a step. With `--gpu` the image encoder runs on the GPU too
  (`SPARK_VISION_CPU=1` keeps it on the CPU; see [vision and image input](model-notes.md#vision)).
- A prompt longer than the context gets `400` with the message `prompt is too long: N tokens, the limit is M (the
  request exceeds the available context size; raise --ctx)`. Agents that compact a conversation when it overflows
  (Pi, and others that look for the Anthropic or llama.cpp server words) start their compaction on it.
- `GET /props` answers like llama-server's (`default_generation_settings.n_ctx`, `n_ctx_train`, `model_alias`,
  `total_slots`), for clients with a llama.cpp provider that read the context size there.
- `temperature`, `top_k`, `top_p`, `min_p` and `seed` are honored; decoding is greedy when they are left out.
  `min_p` (0 to 1, `--min-p`, default 0 = off) drops the tokens whose probability is below `min_p` times the
  best token's, as in llama.cpp.
- `logit_bias` is added to the logits before the token is picked, greedy or sampled, on every model (also the
  models with their own forward). Both forms work: the OpenAI object `{"15339": -100}` and llama.cpp's list
  `[[15339, -100], ["hello", 5], ["hello", false]]`. A text applies to each of its tokens. The bias is -100 to 100;
  -100 and `false` ban the token. A token id that is not in the vocabulary is a `400`.
- `grammar` (llama.cpp's GBNF, as a string) limits the reply to the text the grammar allows, for example
  `root ::= "yes" | "no"` or llama.cpp's `grammars/json.gbnf`. The reply ends only once the grammar is complete.
  Thinking is off for the request unless `chat_template_kwargs.enable_thinking` turns it on, because the grammar
  holds for the thinking text too. A grammar that does not parse is a `400` with the reason. With a grammar or a
  bias the GPU drafts (`--mtp`, `--spec-type`) are off for that request. When the grammar refuses the token the
  model picked, the whole vocabulary is checked against it (10 to 200 ms for a 150K vocabulary, more for grammars
  that let free text through). `/v1/messages` takes neither field.
- `response_format` (OpenAI) makes the reply JSON through the same grammar check: `{"type": "json_object"}` takes
  any JSON object, and `{"type": "json_schema", "json_schema": {"schema": {...}}}` (or llama.cpp's
  `{"type": "json_object", "schema": {...}}`) takes JSON that fits the schema. The schema may use `type` (one or a
  list), `properties` and `required` (the properties come in the schema's order, the ones that are not required may
  be left out), `items`, `enum`, `const`, `anyOf`/`oneOf`, `allOf` of one schema and local `$ref`s (`#/$defs/...`).
  Lengths, counts, `pattern`, `format` and number bounds are not checked. `{"type": "text"}` is the default.
  A request with both `grammar` and `response_format` is a `400`.
- `presence_penalty` and `frequency_penalty` (OpenAI, -2 to 2) and `dry_multiplier`, `dry_base`, `dry_allowed_length`
  (the DRY sampler, llama.cpp server names) act against repetition loops. They count only the tokens of the reply,
  not the prompt, and do not apply inside a tool call. `--presence-penalty`, `--frequency-penalty`,
  `--dry-multiplier`, `--dry-base` and `--dry-allowed-length` set the values for requests that leave them out. All
  are off by default, and they need a temperature above 0: greedy decoding does not use the sampler.
- `repeat_penalty` and `penalty_last_n` (llama.cpp server names; `--repeat-penalty`, `--penalty-last-n`) follow the
  same rules. A repeat penalty above 1 (1.1 is usual; 1 is off, the default) lowers every token among the last
  `penalty_last_n` tokens of the reply (default 64; 0 turns it off, -1 takes the whole reply). As in llama.cpp the
  same window holds for the presence and frequency penalties.
- `serve --force-sampling` ignores the sampling fields of requests (`temperature`, `top_k`, `top_p`, `min_p`, the
  penalties and DRY), so the server's flags hold for clients that send their own values and cannot be told not to.
- `max_tokens` (or `max_completion_tokens`) and `stop` (up to 16 strings) work as in the OpenAI API; `n` must be 1.
  Without `max_tokens` (and without `--max-tokens` on the server) a reply runs until the model stops or the context
  is full.
- A request whose last message has role `assistant` (and no tool calls) continues that message: the reply holds only
  the new text. The chat page's continue button uses this.
- Thinking is on by default (`--think false` turns it off). A request overrides it with `chat_template_kwargs.enable_thinking`
  (Anthropic: `thinking: {"type": "enabled"}` or `{"type": "disabled"}`), or turns it off with
  `reasoning_effort: "none"` (for every model; the other levels act only on models whose template has them).
  Inkling 2 has no setting without thinking: at effort 0 (`--think false`, `enable_thinking: false` or
  `reasoning_effort: "none"`) the model itself still writes a short thinking block, in llama.cpp too. So with thinking
  off the engine makes the reply start with the answer. A request that declares tools keeps the short thinking block,
  because the tool calls get worse without it. A `reasoning_effort` in the request has priority over `enable_thinking`.
  Qwen4 reads the level too (`xhigh`, `high`, `low`, `off`, and the OpenAI names as the nearest of them; see
  [MODELS.md](model-notes.md#qwen4-35b-a3b-ud-q5_k_m-395-gb)). Its thinking is off when either the level or
  `enable_thinking` says so.
- The reasoning comes apart from the answer: as `reasoning_content` on `/v1/chat/completions` (also in a reply that
  ends in tool calls), and as a `thinking` block before the `text` block on `/v1/messages`. Streamed, that block's
  pieces are `thinking_delta`s, and it stops after an empty `signature_delta` (a local model has no signature).
- `tools` and `tool_choice` work as in the OpenAI API: calls come back as `tool_calls` with `finish_reason:
  "tool_calls"`. `tool_choice: "required"` does not force a call. A streamed chat on `/v1/chat/completions` sends each
  call's name as soon as the model writes it, and for a model with `<function=..>` calls (Qwen3.5, Qwen3.6, Qwen3
  Coder) a string argument as it is written, so a client can show a long file write while it runs. Other call formats
  send a call's arguments when the call is complete. This is the main engine; the Messages API and the separate
  forwards (Inkling 2, DeepSeek, GLM and the others) still send calls at the end.
- Each reply carries `usage` and llama-server's `timings` block (`prompt_n`, `prompt_ms`, `prompt_per_second`,
  `predicted_n`, `predicted_ms`, `predicted_per_second`, `cache_n`), in the body or in the last chunk of a stream, on
  every model, so llama-swap shows the prefill and decode speed.
- The server adds each answered chat to `usage.json` next to the default models folder
  (`~/.local/share/spark/usage.json` on Linux). `spark stats` prints the totals over all runs, by model
  and by API key name (`open` without `--api-keys`): requests, prompt, cached and reply tokens, prefill and decode
  speed, and the first and last day. Delete the file to start again. `--usage-log` still writes one line per request.
- The prompt follows the model's own chat template, rendered like llama.cpp's `--jinja`.
- `POST /tokenize` and `POST /detokenize` work as in llama.cpp's server: `{"content": "text", "add_special": false,
  "with_pieces": false}` gives `{"tokens": [...]}` (with pieces each entry is `{"id", "piece"}`, and a piece that is
  not whole UTF-8 is its list of bytes), and `{"tokens": [...]}` gives `{"content": "text"}`. `add_special` puts the
  BOS token in front when the model asks for one.
- Each status line on stderr starts with the local time (`[23:41:07]`). While a prompt runs or a reply is
  generated, a line about every 2 s gives the speed: `prefill: X tok/s, N tok` (the prompt tokens so far over their
  time), then `decode: X tok/s, N tok` (over the last 2 s). The terminal chat prints only the prefill line, so the
  reply text is not broken up. Nothing is printed while the server is idle.

`POST /v1/messages` speaks the Anthropic Messages API (text, `tool_use` and `tool_result` blocks, streamed or not, the
key in `x-api-key`, and `POST /v1/messages/count_tokens`), so Claude Code can use the server:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=secret ANTHROPIC_MODEL=local ANTHROPIC_SMALL_FAST_MODEL=local claude
```

OpenCode and other agents use the OpenAI address.

## Prompt caching

- When a request repeats the previous request's messages and adds new ones, only the new part is prefilled
  (`usage.prompt_tokens_details.cached_tokens`).
- Qwen3.6's template leaves the think block out of replies before the last user message, so each new user message would
  change the earlier turns and force a full prefill. Spark keeps those blocks by default;
  `--preserve-thinking false` (or `chat_template_kwargs.preserve_thinking` in a request) follows the template.
- A request with another history (an agent's side request for a title or a summary) parks the conversation's state in
  host memory (`--cache-ram`, 4096 MB by default), and the next request that continues it takes it back.
- With customer keys, each key reuses only its own cached conversations; see [deployment and hosting](#deployment).
- `serve --slot-save-path DIR` turns on llama-server's slot endpoints (admin key only, main engine on the GPU):
  `POST /slots/0?action=save` with `{"filename": "a.bin"}` writes slot 0's cached prompt to `DIR/a.bin`
  (`n_saved`, `n_written`, `timings.save_ms`), `?action=restore` with the same body reads it back (`n_restored`,
  `n_read`, `timings.restore_ms`), and `?action=erase` drops it (`n_erased`). The next request whose prompt starts
  with the restored tokens prefills only the rest, even after a restart. The file holds the KV cache in the
  server's `--kv` type and is only read by the same model, `--kv` and device split. A file name is letters, digits,
  `-`, `_` and `.`, with no folder. Under `--parallel` the slot ids are 0 to N-1, and a slot that is answering a
  request is refused. Without the flag, and for the models outside the main engine, the endpoints answer 501.

## Several GPUs

`--device 0,1` splits the layers over the cards in proportion to their free VRAM, so more experts stay resident. The
cards run one after the other, so one request gets more memory, not twice the speed of one card. Supported MTP heads
run on the last device; EAGLE3 heads decode without drafts on a split. The HIP backend runs one device, so `--device 0,1` is refused with `--backend hip`.

An index is the same card on both backends. NVIDIA cards are counted as CUDA counts them (by default the fastest card
first, which is not the order of `nvidia-smi`), on Vulkan too; the other Vulkan devices follow, dedicated cards before
integrated ones. The load prints the card of every index (`cuda device 1: ...` or `vulkan device 1: ...`).

The split by free VRAM does not know which card is faster or which sits on a slow PCIe link (x1 riser, x4 slot).
`--split 30,70` (or `SPARK_SPLIT=30,70`) sets the share of the layers per card by hand, in `--device` order; the load
prints each card's layers and its measured host-to-VRAM copy rate. `spark calibrate` does not measure or write
a split: it times the chunk, drafts and short-prompt threshold with the split the run will use, and `--split` is
accepted for symmetry but ignored with a note. To compare card orders, calibrate `--device 1,0` too: each order has
its own file (`spark-<model>-dev0-1.json`, `-dev1-0.json`), and a run uses the file of the order it is given.
AMD cards clock down in the gaps while the other card works; `echo high >
/sys/class/drm/cardN/device/power_dpm_force_performance_level` (as root, per card) took a two-card split from 44 to 57
tok/s in one report.

### Inkling 2 on several GPUs

Inkling 2 is the model this work targets, and `--device 0,1` is opt-in: the default is always one card, even on a
machine with two. With two cards the 24 expert layers are placed as whole slabs (the load line says how many and
where), a layer's FFN runs on the card that holds it, and the attention and tail stay on GPU 0.

`SPARK_DS_FAST_KERNELS` selects the kernels:

- `auto` (default): the tiled controllers, the 128-key decode attention (`ink_attn_128`, with `--kv q4`
  `ink_attn_128_q4`) and the 16-query prefill (`kp16`, f16 cache) only when the run has more than one device. One card
  keeps the `main` kernels, so the greedy output does not change.
- `1`: force them on one card (the one-card kernel numbers in the PR).
- `0`: force the old kernels on two cards (the A/B).

Per-kernel overrides: `SPARK_CTRL_TILE=0` (per-token controllers), `SPARK_DS_ATTN_OLD=1` (scalar decode and
one-query-a-warp prefill), `SPARK_DS_ATTN_KP4=1` (four-query prefill).

The two-card plan uses these knobs:

| variable | default | effect |
|---|---|---|
| `SPARK_DS_FAST_KERNELS` | `auto` | as above; one card keeps the old kernels unless forced |
| `SPARK_DS_PLAIN_FIRST` | unset; `chat`/`serve`/`bench` set `1` | keep the plain weights on GPU 0, where the decode state lives |
| `SPARK_DS_PF_TOKENS` | 2048 one card, 512 two | tokens of one prompt chunk (at most 2048) |
| `SPARK_DS_KV_TOKENS` | `--ctx` | KV rows GPU 0 must still be able to take before it gives up a slab |
| `SPARK_DS_PROF` | unset | print `inkling2: preloaded N/24 ...` and the per-chunk profile |
| `SPARK_DS_NO_AFFINITY` | unset | pick the GPU per expert instead of per stacked tensor |
| `SPARK_DS_NO_SEG_GRAPH` | unset | do not capture the segmented decode graph |
| `SPARK_CTRL_TILE` | follows `FAST_KERNELS` | `0` forces the per-token controllers |
| `SPARK_DS_ATTN_OLD` | off | `1` keeps the scalar decode and one-query-a-warp prefill |
| `SPARK_DS_ATTN_KP4` | off | `1` selects the four-query 128-key prefill for the A/B |

`SPARK_INKLING2_MODEL` (path to the GGUF) only selects the model for `tests/inkling2_forward.rs`.

<a id="dense-split"></a>

## Dense models larger than VRAM

When the FFN weights of a dense model do not fit in the VRAM that the rest of the model, the KV cache and the scratch
buffers leave, `--gpu` splits every layer's FFN between the card and the CPU instead of stopping the load. Every
layer keeps about the same leading share of its FFN inner rows in VRAM. The CPU worker computes the rest from RAM while the
GPU computes its share, and the two are added into the layer's output. The load prints the split:

    dense FFN split: A of B MB on the GPU (C of D inner rows a layer), E MB in RAM for the CPU, F MB of VRAM to stage it in prefill, G MB of allocation overhead

The load measures free VRAM before each layer and gives the layer the largest share at which it and the layers after
it still fit, counting the VRAM the driver's allocations took past the weights themselves (G). The share therefore
can end a little smaller in the last layers (`C1 to C2 of D inner rows`). When the FFN should fit whole but runs
short partway through the load, the layers left are split (`N of M layers whole`).

- Decode reads the RAM share once a token at the speed of system memory, beside the GPU's share. A small RAM share
  stays mostly hidden behind the GPU's work; a large one sets the pace.
- Prefill copies each layer's RAM share into a VRAM staging buffer and runs it on the card, so a long prompt stays
  close to its all-GPU speed. The copies cost about the same for every prefill chunk, so a larger `--chunk` spreads
  them over more tokens.
- An MTP draft checks its tokens in one pass over the weights, the RAM share included.
- `SPARK_KV_HOST=N` moves the KV cache of layers N and up to RAM. Each GB it frees in VRAM keeps another GB of weights
  on the card. KV in RAM costs only as much as the context holds, weights in RAM cost the same on every token.
- The split needs one GPU, `--parallel 1`, no `--lora`, no rotated (`prism.hadamard`) file, and FFN weights of a type
  with blocks of at most 256 values (not F16 or the trellis types). Otherwise a model that does not fit stops the load
  as before. Models with routed experts use the expert cache instead.
- `SPARK_DENSE_SPLIT=0` turns the split off. `SPARK_DENSE_GPU_MB=N` gives the FFN weights and the staging buffer N MB
  of VRAM instead of what the load leaves free; below the FFN's size it forces a split. `tests/dense_split.rs`
  compares a forced split with the whole FFN in VRAM on the dense GGUF in `SPARK_DENSE_MODEL`.
- Muse Glimmer splits the same way, without `--gpu`. `tests/muse_gpu.rs` compares it whole and split with the CPU
  forward on a small model it makes itself.

Speed on real hardware has not been recorded yet.

## Memory reserve

The RAM reserve (`--ram-margin`, **Settings → Models → Runtime settings → RAM reserve**) and the VRAM reserve
(`--vram-margin`, **VRAM reserve**) are memory Spark leaves free for the system and other programs. Both are in MB,
512 by default, and take effect on the next load (**Apply & reload**). The page sends them to `POST /api/load` as
`ram_margin` and `vram_margin`, and `GET /api/models` reports them in `options` with `max_ram`.

- **RAM.** Spark's cap is the total RAM less the reserve, or `--max-ram` when that is given. A RAM reserve set on the
  page clears a `--max-ram` from the command line (the cap would otherwise override it); `max_ram` in the load
  options sets the cap. The cap bounds memory Spark owns: a model whose baked tensors and LoRA factors do not fit is
  refused, and the chat cache (`--cache-ram`) shrinks to what is left. The model file is read into RAM ahead of use
  only when it leaves the reserve free (at least 4 GiB, see [Page cache](#page-cache)). On Windows the file pages that
  the CPU experts read count as Spark's memory (its working set), so Spark also holds its working set under the cap:
  pages past it move to the standby list, where they stay cached and count as available to other programs. On Linux
  and macOS those pages are page cache, which the kernel gives to other programs on its own. The load log names the
  cap (`RAM cap ... MB`).
- **VRAM.** The reserve is what each GPU keeps free after the weights and the expert slots are placed, for every
  model family: the main engine places experts until only the reserve is free, and the models with their own forward
  (DeepSeek, GLM, Gemma 4, Hy4, Kolibri, GigaChat 4, Inkling 2, Raon) cap their weight budget so that it stays free.
  A per-device reserve (`512,256`) can be given on the command line only; the page then shows *Per-device*.

A larger reserve keeps more memory free at the cost of speed: fewer experts fit in VRAM, and a model larger than RAM
reads more of itself from the drive.

## Page cache

Experts that do not fit in VRAM are read from the GGUF through the page cache. A file system that keeps file data out
of the page cache (ZFS with `primarycache=metadata`) makes every run read them from disk again; load the model from a
file system that caches data, or from a tmpfs copy. On btrfs with `compress` (the CachyOS default) every expert page
read again from the drive is decompressed first: for a model larger than RAM that about doubled the CPU expert time
per token against XFS on the same drive model. The load prints a note in that case; copy the model into a
folder marked `chattr +m` (no compression) or `chattr +C` (no copy-on-write, never compressed) before copying the
file in, or onto another file system.
`SPARK_HUGEPAGE=1` asks for huge pages on the model map. It made decode slower on a model larger than RAM (about 69-78
against 115 tok/s, many more major faults in the same report), so leave it off there.

When the model files fit in RAM with 4 GiB to spare (or the RAM reserve, when that is larger), they are read into
the page cache in the background from the start and nothing is dropped, so experts that run on the CPU do not wait for the drive on their first use.
`SPARK_PRELOAD=1` forces that, `SPARK_PRELOAD=0` turns it off. On Linux the RAM is the cgroup's memory limit when
that is lower than the machine's RAM (a container or a systemd unit with `MemoryMax`), since the page cache counts
toward the limit. A limit set outside the container's own cgroup namespace is not visible: Docker inside an LXC
container sees no limit and the host's RAM, so give the Docker container its own `--memory` (or set
`SPARK_PRELOAD=0` and, on ZFS, `SPARK_DIRECT_ROWS=1`).
A model that does not fit is not read ahead, so its first prompt waits for the drive. `serve` runs one untimed
512-token prefill at load for that reason, for every model with routed experts (`warm-up: ... s` in the log;
`SPARK_WARMUP=0` skips it; see [MODELS.md](model-notes.md#gigachat-4-37b-a4b-q4_k_m-23-gb)). For
`Qwen3.8-Flash-Next-Gyro-S-TQ1_0` (58 GB) on the RTX 3060 / 30 GB RAM desktop, with the page cache emptied before
each start, the first 482-token request prefilled at 121 to 128 tok/s without it (3 runs, median 125) and at 132 to
203 tok/s with it (3 runs, median 202); the warm-up took 6.5 s.
A file on a network file system (SMB, NFS, a FUSE mount) is not read ahead, because that asks the server for the whole
file at once: its pages are read when they are used (`SPARK_PRELOAD=1` reads it ahead all the same).

On ZFS a page fault in a mapped file starts ZFS's own prefetch, which madvise does not reach. For the Qwen3.8
Flash-Next n-gram table, 16 scattered rows a token, that reads many times the bytes the rows need. So when the model
does not fit in RAM and the table is on ZFS, its rows are read with `O_DIRECT` instead of through the map;
`SPARK_DIRECT_ROWS=1` does that on any file system, `SPARK_DIRECT_ROWS=0` never.

Otherwise bytes copied to VRAM are dropped from the page cache (`MADV_DONTNEED`), so on a model close to the machine's
RAM the experts that missed VRAM keep their pages; `SPARK_COLD_KEEP=1` only marks them reclaimable instead. `serve` learns
the placement from the reply (16 swaps every 16 tokens after the prompt); `SPARK_ADAPT_EVERY` and
`SPARK_ADAPT_SWAPS` override that. A prompt moves at most 10% of the expert slots there and leaves the counts decode
learned, so each turn starts from the last reply's hot set (`SPARK_PREFILL_PROTECT=0` lets the prompt place freely);
`SPARK_RESET_COUNTS=1` turns that on for other commands.


## Calibration

`spark calibrate` measures the settings that make a model fastest on **this** machine and writes them to
`~/.cache/spark/spark-<model>[-backend][-dev…].json`. Later runs read that file unless a flag overrides the
value. One calibration per model, backend and device combination is enough; re-run after changing GPU, driver, quant,
KV format or a draft file.

Every architecture the binary supports is measured, including Inkling 2, Hy4, Kolibri, GLM, DeepSeek and Gemma 4, which the
old command skipped because they run on their own code path. Measurement is delegated to the existing `bench`
command (as a child process, reading its `spark.bench.v1` JSON), so there is a single timing implementation to trust.

### Quick start

```sh
M=path/to/model.gguf

# See the derived knob space and workload matrix, without loading weights:
spark calibrate --model $M --dry-run

# A normal calibration: 24 samples, prompt depths 128/512/2048:
spark calibrate --model $M

# A smaller, explicit search with two real corpora:
spark calibrate --model $M --chunk-values 512,1024,2048,4096 \
    --task prose --task coding --pp 128,512,2048 --tg 128 --samples 32 \
    --out ./calib-reports

# Every model in a folder, one after another:
spark calibrate --model ~/models
```

The command prints the workload matrix and knob space, then the baseline and the winner, then the path of the JSON
file. `--out DIR` additionally writes a full trace of every sample as `spark-<model>-calib-report.json`.

### What is optimized

Two signals are measured per workload: **prefill throughput** (prompt tokens / prefill time) and **decode throughput**
(generated tokens / greedy decode time). Both are divided by their own baseline and combined with a geometric mean:

```
score = sqrt((prefill / baseline_prefill) · (decode / baseline_decode))
```

An arithmetic mean would let a huge gain in one signal hide a regression in the other. Ratios are clamped to
`[1e-3, 1e3]` so a failed measurement cannot produce infinities. Several workloads are combined with a geometric mean,
so every prompt depth counts equally. Time to first token is *not* a separate signal: for greedy decoding the first
token's logits come out of the prefill, so TTFT would just reweight prefill.

The baseline is what a user gets today **without** a calibration file: the engine's own chunk — 4096 for the main
engine, 256 (Gemma 4), 512 (GLM), 1024 (Hy4 and Kolibri) and 256 (Inkling 2 calibration search) for the
architectures with their own forward. DeepSeek calibration currently exposes no chunk dimension,
even though its runtime supports `SPARK_DS_CHUNK` (default 512). Inkling 2 device prefill uses
`SPARK_DS_PF_TOKENS` separately (up to 2048); its calibration search remains capped at 256. Where the
knobs apply, the baseline also uses short-prompt threshold 32, the physical core count and no drafts. The reported
score is relative to that, not to the first point of the search space.

Context length and KV format are deliberately not searched. They are memory choices the user makes; a noisy speed
win must not silently double someone's KV cache. `--ctx` and `--kv` only set the conditions of the measurement.

### Workloads and tasks

`--pp` lists prompt depths (default `128,512,2048`); `--tg` sets decoded tokens (default 64). All depths of one task
are measured in a single child process.

- `prose` (default): the built-in repeated paragraph, a stable machine-level baseline.
- `coding`: a built-in code snippet; real punctuation and identifiers change routing and draft acceptance.
- `user:PATH`: your own prompt file, for RAG documents, long system prompts, etc.

Repeat `--task` to mix corpora:

```sh
spark calibrate --model $M --task prose --task user:prompts.txt --pp 256,2048
```

### Search strategy

The search is deterministic for a given `--seed` and bounded by `--samples`:

1. **Baseline** — current defaults, measured on the full workload matrix (not counted in the budget). It is also a
   trial in the search, entered at score 1.02: a candidate must be more than 2% better than today's defaults to win,
   so run-to-run noise does not pick the winner. If no candidate beats it, the file is written with the baseline's own
   settings (score 1.02). A failed baseline warns and scores against a neutral `1x` reference; such a
   run writes a file only when a point beats that reference.
2. **Coarse sweep** — up to `min(samples/3, 8)` points from a low-discrepancy (radical-inverse) sequence over the
   joint knob space. Their scores only pick starting points; they are never compared with full-matrix scores and
   cannot win.
3. **Multi-start coordinate descent** — each start is re-measured on the full matrix, then each knob is tried at
   every other value and the best move kept. The walk stops after two rounds without improvement. `stop_reason` is
   reset for every start, so all of them get a full descent.
4. **Final polish** — one more pass over the cheap knobs from the overall winner.

A candidate that fails (OOM, timeout, missing JSON fields) is recorded with its error and never wins; it still counts
against the budget. Every stage, including the final polish, draws from `--samples`; the baseline alone is outside the
budget. `--reps N` repetitions happen inside one sample and do not consume extra samples. `--timeout SECS` caps each
sample. `--minutes M` (default 30, 0 = none) caps the whole search: no sample starts after it, and the best point so
far is written with stop reason `time`. After the baseline, calibrate prints how long it took and the time the whole
budget would take; each sample prints a progress line. `--warmup N` adds an extra discarded run per sample; it is off by default because it loads the model a second
time.

#### Knobs

| knob | values | applies to |
| --- | --- | --- |
| `chunk` | `--chunk-values`, default `256,512,1024,2048,4096` | main engine and Gemma 4, GLM, Hy4, Kolibri, Inkling 2 (capped at 256); DeepSeek has no chunk knob |
| `mtp` | `0,1,2,4` | main-engine models with a draft head, otherwise `0` only |
| `short` | 32 plus one threshold just above each `--pp` depth (default `32,129,513,2049`) | main engine only |

Each `short` threshold flips exactly one prompt depth into the short-prompt path: a prompt uses token-at-a-time
prefill when it is shorter than the threshold. The old fixed `16/32/64/128` list was below every default workload
depth, so no candidate changed anything and the value written was noise.

Inkling 2, Hy4, Kolibri, GLM and Gemma 4 read their chunk from the environment at prefill time, so `bench_sample` sets
`SPARK_DS_CHUNK`, `SPARK_GLM_CHUNK` and `SPARK_G4_CHUNK` to the candidate value. Their engines apply a calibrated
chunk the same way at load time. In `serve`, those variables are restored before a different model is loaded, so a
model without a calibration never inherits the previous model's chunk. DeepSeek calibration exposes no chunk search and records no chunk, MTP count or short threshold;
tune its runtime `SPARK_DS_CHUNK` separately. The main engine reads `chunk`, `mtp`
and `short` from the file in the usual way.

Multi-GPU runs (pass `--device 0,1`) keep the engine's free-VRAM layer split; calibration does not measure or write a
layer split, and `--split` is ignored with a note.

### Flags

| flag | default | meaning |
| --- | --- | --- |
| `--samples N` | 24 | hard cap on benchmark samples |
| `--reps N` | 2 | repetitions per point (their mean is used) |
| `--warmup N` | 0 | extra discarded run before each sample |
| `--pp A,B,C` | `128,512,2048` | prompt depths |
| `--tg N` | 64 | decoded tokens |
| `--chunk-values A,B` | `256,…,4096` | prefill chunks to search |
| `--task LABEL` | `prose` | corpus (repeatable) |
| `--seed N` | 1 | deterministic search seed |
| `--timeout SECS` | 0 (none) | per-sample time limit |
| `--minutes M` | 30 | time limit of the search (0 = none) |
| `--dry-run` | off | print the plan, take no measurements |
| `--out DIR` | — | also write the full sample trace |
| `--mtp-model` / `--draft-model` | — | measure with that draft file loaded |
| `--ctx`, `--kv` | 4096, f16 | conditions of the measurement, not searched |

`--model` also accepts a folder: every `.gguf` in it and its subfolders is calibrated with the same flags; a model
that fails is reported and the rest go on. `--mtp-model` and `--draft-model` need a single model file.

### The `spec` subcommand

`calibrate spec` sweeps speculative settings **per task**: which spec type and how many drafts are best for coding
versus prose on this model.

```sh
spark calibrate spec \
    --model "/path/to/model.gguf" \
    --draft-model "/path/to/compatible-draft.gguf" \
    --tasks prose,coding --spec-types ngram-simple,ngram-mod,ngram-cache \
    --draft-max 4,8,16 --ngram-n 3,6,12 --samples 16
```

Knobs: `spec_type` (`none`, `suffix`, `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache`),
`draft_max` (drafts verified per step), `ngram_n` (lookup key length), `mtp` (MTP count, main engine only). The search
stores indices into those lists; the JSON report and the child `bench` command both receive the actual values. The
baseline is today's spec defaults (`none`, 16 drafts, n-gram 12, mtp 0).

The result is written under `spec` in the same calibration file, keyed by task, with decode rate and draft acceptance
percentage of the winner. A spec sweep **only adds that section**: engine knobs measured by a previous `calibrate`
run are left untouched.

### The calibration file

The file keeps the v1 keys the engines read (`chunk`, `mtp`, `short`, `ctx`, `gpu`, `bytes`, `measured`, `aux`), so
older binaries still read it. A stale v1 `split` is deliberately dropped: v2 does not measure a layer split and
nothing writes that key. v2 adds:

```json
{
  "schema": 2,
  "arch": "qwen35moe",
  "chunk": 2048, "mtp": 2, "short": 32,
  "ctx": 4096,
  "measured": {"prefill_tok_s": 1057.0, "decode_tok_s": 26.7},
  "best": {"chunk": 2048, "mtp": 2, "short": 32},
  "search": {"samples_used": 24, "score": 1.234, "stop_reason": "budget",
             "elapsed_ms": 123456, "seed": 1},
  "workloads": [{"pp": 128, "tg": 128, "task": "prose"}],
  "spec": {"prose": {"spec_type": "ngram-mod", "draft_max": 8, "ngram_n": 6,
                     "acceptance_pct": 72.5}}
}
```

`ctx` records the context the measurement ran at; it is never a recommendation applied to later runs. There is no
`kv` or `threads` key from v2 — those remain the user's choice. `--out DIR` writes a separate
`spark-<model>-calib-report.json` with all trials, their knob points, measurements, errors and timings, useful for
auditing a surprising result or comparing two seeds.

The filename encodes the backend that **actually opened** and the device order (`-vulkan`, `-dev0-1`), so a CUDA
to Vulkan fallback writes the file the runs will look for, and calibrations for different setups do not overwrite
each other. As before, `XDG_CACHE_HOME` moves the folder, and a file measured on another GPU or another file of the
same name (different size) is ignored with a warning.


<a id="deployment"></a>

## Deployment and hosting

Run `spark serve` as a network service with keys, a reverse proxy, monitoring and a persistent cache.
For current concurrency behavior and model-specific limits, see [Server API](#server-api).
Keep applicable third-party licenses and notices, and check the model's own license. See [Spark license](../../LICENSE.md).

### Access modes

Pass exactly one access flag on the command line. Spark exits before listening if the flag is missing, both flags
are present, or `--api-key` has no usable key.

- **Local access** uses `spark serve --no-auth`. Chat, Logs, Monitor, tools, and the API are available to direct
  connections from the same computer or a private network. Spark listens on `127.0.0.1:8080` by default. For
  trusted LAN access, bind to the server's LAN address, for example `spark serve --no-auth --addr 192.168.1.20:8080`.
  Clear `SPARK_API_KEY` before using this mode.
- **Key access** uses `spark serve --api-key KEY`. To keep the key out of the command line, set
  `SPARK_API_KEY` and run `spark serve --api-key`. Use key access behind a reverse proxy or tunnel. It requires
  authorization even on loopback and the LAN. A proxy that strips forwarding headers can look like a direct local
  connection. In the browser, enter the admin key in **Settings → Access**.

Add a customer key file with `--api-keys` in key mode. Customer keys can call the generation API. The admin
key is required to read server-wide Logs or Monitor data and to manage models or tools. The browser can load
the interface to enter a key, and load balancers can still call `/health`.

### Quick start

On a Linux machine with an NVIDIA driver (or a Vulkan 1.3 driver):

```sh
# 1. The binary: build it from this checkout (.cargo/config.toml builds for the local CPU).
cargo build --release --locked
sudo install -m 755 target/release/spark /usr/local/bin/spark

# 2. A service user, a model, and the calibration for this machine (once per model and machine). It runs as the
#    service user, with the --ctx and --kv of the server, because it is kept in that user's ~/.cache/spark.
sudo useradd --system --create-home --home-dir /var/lib/spark spark
sudo usermod -aG video,render spark      # GPU device access on most distributions
M=/srv/models/model.gguf
sudo -u spark spark calibrate --model $M --ctx 32768 --kv q8

# 3. Keys: one admin key, and a file of customer keys.
openssl rand -hex 24                            # run once per key
sudo mkdir -p /etc/spark
sudo tee /etc/spark/keys.txt >/dev/null <<'EOF'
# name     key
acme       3f9c0d6e5b...
beta-corp  a81e44f2c7...
EOF
sudo chown spark /etc/spark/keys.txt && sudo chmod 600 /etc/spark/keys.txt

# 4. Run it on the loopback address; the reverse proxy below is the only thing that faces the network.
#    Set SPARK_API_KEY in this shell first. The systemd example below reads it from a file.
sudo -u spark env SPARK_API_KEY="$SPARK_API_KEY" spark serve --api-key --model $M --gpu --ctx 32768 --addr 127.0.0.1:8080 \
    --api-keys /etc/spark/keys.txt --usage-log /var/lib/spark/usage.jsonl --max-tokens 4096 --parallel 4 --kv q8 \
    --max-per-key 4
```

Clients then use the OpenAI address `https://api.example.com/v1` with their key, or the Anthropic address
`https://api.example.com` (`POST /v1/messages`). The request fields Spark honors (sampling, `stop`, tools,
thinking) are listed under [Server API](#server-api); the usage of a streamed reply comes in its last
chunk.

### Keys

- **Admin key** (`--api-key KEY`, or `--api-key` with the key in `SPARK_API_KEY`). It authorizes the
  chat APIs, Logs, Monitor, tools, loading another model (`/api/load`, from the models folder
  or by the path of any GGUF file the server can read; or a chat request whose `model` is another name of
  `GET /v1/models`) and downloading models (`/api/download`). Keep it for
  yourself.
- **Customer keys** (`--api-keys FILE`). One `name key` pair a line, `#` starts a comment (so a key cannot contain
  `#`). Keys must be at least 16 characters, names and keys must not repeat, and the admin key must not be among
  them. A customer key authorizes `POST /v1/chat/completions`,
  `POST /v1/messages`, `POST /v1/messages/count_tokens` and `GET /v1/models`. It sees
  only the loaded model in `/v1/models`, and the `model` of its requests never loads another one, unless the server
  runs with `--keys-load-models`: then every key sees all models and can switch the loaded one. The name goes into the
  usage log.
- **Changing the key file.** The server reads the file again when it changes, and the next request uses the new
  keys; replies being generated go on. A file that cannot be read or does not parse keeps the old keys (the server
  log says why). A file with no keys removes all customer keys. Write a new file and rename it over the old one
  so the server reads the complete file.

  ```sh
  sudo sh -c 'cp /etc/spark/keys.txt /etc/spark/keys.new && echo "gamma $(openssl rand -hex 24)" >> /etc/spark/keys.new \
      && chown spark /etc/spark/keys.new && chmod 600 /etc/spark/keys.new && mv /etc/spark/keys.new /etc/spark/keys.txt'
  ```

  A removed key gets `401` from its next request on. A key that stays keeps its cached conversations, even when its
  line moves. To cut off a customer who used up a prepaid budget, sum the usage log per key and remove the key.

When the server is reached through a LAN name while bound to `0.0.0.0` (for example `http://ai-server.lan:8080`),
add that name to the Host check: `--allowed-hosts ai-server.lan,ai-server.local` or
`SPARK_ALLOWED_HOSTS=ai-server.lan,ai-server.local`. Names match exactly and ignore case and the port; loopback
names and the bound address stay allowed. Without keys this check still stops DNS rebinding.

Clients send the key as `Authorization: Bearer <key>` (OpenAI; `Bearer` as written) or `x-api-key: <key>`
(Anthropic).

**Privacy between keys.** Spark keeps recent conversation states in GPU and host memory (`--cache-ram`) so that a
request that continues a conversation prefills only the new part. Each key only reuses states that its own requests
made, so one customer cannot tell from `cached_tokens` or from the response time what another customer sent. All
requests under one key count as one user: if a customer serves many end users through one key, the customer's end
users can learn this about each other. The usage log holds only counts and times. The separate request history
can contain prompts and replies across keys and requires the admin key when keys are configured.

### Reverse proxy and TLS

Spark speaks plain HTTP. Put a reverse proxy in front of it for TLS, and bind Spark to `127.0.0.1`. When keys are
set, Spark accepts any `Host` header, so the proxy can pass the public name through.

Streaming replies (`"stream": true`) must reach the client as they are written. Turn off response buffering
and allow enough read time for queued requests, prompt processing and generation. The main engine sends
the response head when the model takes the request and sends SSE keep-alives every 15 seconds during
prefill or held tool output. Separate model forwards can send the head after 10 seconds in the queue.
See [streaming behavior](#server-api) for the model-specific details.

**Caddy** (gets and renews the certificate itself):

```
api.example.com {
    reverse_proxy 127.0.0.1:8080 {
        flush_interval -1
        transport http {
            read_timeout 15m
        }
    }
}
```

**nginx:**

```nginx
server {
    listen 443 ssl;
    server_name api.example.com;
    ssl_certificate     /etc/letsencrypt/live/api.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/api.example.com/privkey.pem;

    client_max_body_size 8m;        # Spark refuses bodies over 8 MiB
    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_http_version 1.1;
        proxy_buffering off;        # stream tokens as they come
        proxy_read_timeout 900s;    # a long reply, or a long wait in the queue
        proxy_send_timeout 900s;
    }
}
```

To keep the chat page and the admin routes off the public address, serve only `/v1/` and `/health` there:

```nginx
    location /v1/    { proxy_pass http://127.0.0.1:8080; proxy_http_version 1.1; proxy_buffering off; proxy_read_timeout 900s; }
    location /health { proxy_pass http://127.0.0.1:8080; }
    location /       { return 404; }
```

Then reach the chat page through an SSH tunnel: `ssh -L 8080:127.0.0.1:8080 server`, and open
http://127.0.0.1:8080 with the admin key.

Spark caps the requests each key has open itself (`--max-per-key`, see [Limits per request](#hosting-limits-per-request)).
A cap on requests per minute belongs in the proxy:

```nginx
# in http { }
limit_req_zone  $http_authorization zone=perkey_rate:10m rate=60r/m;

# in the location that passes /v1/ to Spark
limit_req  zone=perkey_rate burst=20 nodelay;
limit_req_status  429;
```

Anthropic clients send the key as `x-api-key`, so key the zone on `$http_x_api_key` too if you serve them.

### systemd

`/etc/spark/env` (mode 600):

```
SPARK_API_KEY=<admin key>
```

`/etc/systemd/system/spark.service`:

```ini
[Unit]
Description=Spark inference server
After=network-online.target
Wants=network-online.target

[Service]
User=spark
EnvironmentFile=/etc/spark/env
ExecStart=/usr/local/bin/spark serve --api-key --model /srv/models/model.gguf --gpu --ctx 32768 \
    --addr 127.0.0.1:8080 --api-keys /etc/spark/keys.txt --usage-log /var/lib/spark/usage.jsonl --max-tokens 4096 \
    --parallel 4 --kv q8 --max-per-key 4
StateDirectory=spark
Restart=on-failure
RestartSec=5
# Accepted requests (queued ones too) finish before the server stops; that needs more than the default 90 s.
TimeoutStopSec=300

[Install]
WantedBy=multi-user.target
```

When the GPU device is lost (a driver reset, a GPU hang), no later request can succeed, so `serve` exits with
status 1 and `Restart=on-failure` starts it again.

With the user, keys and calibration of the quick start:

```sh
sudo systemctl daemon-reload && sudo systemctl enable --now spark
journalctl -u spark -f
```

Run `calibrate` as the service user, because the calibration file and the CUDA kernel cache live in that user's
`~/.cache/spark`. The first start after an update compiles the CUDA kernels (about 15 s); `/health` answers
`503` until the model has loaded.

In a container that folder is lost when the container exits, and the next one starts uncalibrated with only the
`not calibrated on this machine` line to say so. Set `XDG_CACHE_HOME` to a mounted path (the folder is then
`$XDG_CACHE_HOME/spark`) for both `calibrate` and `serve`, for example `-v /srv/spark-cache:/cache -e
XDG_CACHE_HOME=/cache`.

**Stopping and restarting.** On `SIGTERM` (`systemctl stop` or `restart`) the server answers new requests, `/health`
included, with `503` and `Retry-After: 5`, lets the requests it already accepted finish (the queued ones too), saves
the routing profile it learned, so that the next start places the experts as well, and then exits.
`TimeoutStopSec` must cover a full queue, or keep `--max-waiting` low. A load balancer
sends the new requests to the other servers meanwhile, so restarting one server at a time cuts no reply. `systemd`
sends `SIGKILL` after `TimeoutStopSec`; Ctrl+C still stops at once. On Windows there is no such drain.

### Docker

The repository has a `Dockerfile` for the server. The image holds the binary, NVRTC for the CUDA kernels and the
Vulkan loader; the GPU driver comes from the host (for NVIDIA cards through the NVIDIA Container Toolkit).

```sh
docker build -t spark .
# Export SPARK_API_KEY with the admin key before starting the container.
docker run -d --name spark --gpus all -p 127.0.0.1:8080:8080 \
  -e SPARK_API_KEY -v /srv/models:/models -v /srv/spark-cache:/cache spark \
  serve --api-key --gpu --addr 0.0.0.0:8080 --models-dir /models
```

- Pass the server command and access flag after the image name. The example starts without a loaded model, so
  `/health` answers `503` until one loads. Open http://127.0.0.1:8080, enter the key, and select a model in
  `/models`. To load a model at startup, add `--model /models/model.gguf`.
- `/models` is the folder of GGUF files. `/cache` keeps the calibration, the compiled CUDA kernels and the expert
  placement; without that mount every new container compiles the kernels again and runs uncalibrated.
- Calibrate once per model and machine, with the same mounts:
  `docker run --rm --gpus all -v /srv/models:/models -v /srv/spark-cache:/cache spark calibrate --model /models/model.gguf`.
- The example publishes the port on the loopback address only. For shared access, keep `--api-key` and publish the
  port on the appropriate interface.
- For a Vulkan card (AMD, Intel) pass the render device in place of `--gpus all`: `--device /dev/dri`, and add
  `--backend vulkan` to the command. This path has not been run on an AMD or Intel card yet.

### Health checks

`GET /health` needs no key and is answered at once, also while a reply is generated or a model loads.
In local mode it is available only to direct local connections.

- `200 {"status": "ok", "waiting": N, "slots": S}` once a model is loaded. `waiting` counts the requests being read,
  generated or queued besides this one; `slots` is how many are generated at once (`--parallel`). A load balancer
  can send the next request to the server with the lowest `waiting / slots`.
- `200 {"status": "ok", "unloaded": true, "waiting": N}` when `--auto-unload` has freed the model: the next chat
  request loads it again, so the server stays in rotation. During that load `/health` answers `503 loading`, as for
  any load.
- `503 {"status": "loading"}` or `503 {"status": "no model"}` otherwise.
- `503` with an `error` body (no `status`) when `--max-waiting` connections are open, or while the server stops. A
  load balancer then treats a full server as down, which sends the next requests elsewhere.

Point the load balancer or your monitoring at it.

`GET /metrics` gives the same numbers and more in Prometheus text format: `spark_up`, `spark_uptime_seconds`, `spark_slots`,
`spark_busy`, `spark_waiting`, `spark_requests_total`, `spark_prompt_tokens_total`,
`spark_cached_prompt_tokens_total`, `spark_completion_tokens_total`, `spark_vram_used_bytes` /
`spark_vram_total_bytes` and, for MoE models, `spark_expert_hits_total` / `spark_expert_misses_total`
(these two restart at each model load). Like `/api/stats`, it requires the admin key in key mode and is answered
while a reply is generated:

```yaml
scrape_configs:
  - job_name: spark
    authorization:
      credentials: sk-admin-...   # the --api-key value
    static_configs:
      - targets: ["127.0.0.1:8080"]
```

### Usage log and billing

With `--usage-log FILE`, every chat request that reaches the model adds one JSON line:

```json
{"at":1793917331,"key":"acme","model":"local","prompt_tokens":1200,"cached_tokens":1100,"system_tokens":300,"completion_tokens":250,"prefill_ms":95.1,"decode_ms":2210.4,"finish":"stop"}
```

- `at`: Unix time in seconds when the request started.
- `key`: the key's name from the key file (`admin` for the admin key, empty on a server without keys).
- `prompt_tokens`: all prompt tokens. `cached_tokens` of them came from the conversation cache and were not prefilled
  again; many providers bill them at a lower price.
- `prefill_ms`: from when the model takes the request until its prompt is read (the wait in the queue, or for a
  slot under `--parallel`, is not included); `decode_ms`: the reply after that.
- `completion_tokens`: reply tokens. `finish` is `stop`, `length` (hit `max_tokens` or the context) or `tool_calls`.
- `finish` is `cut` when the client closed the connection before the end. `completion_tokens` then counts the
  tokens decoded so far: a stream has sent nearly all of them, a reply without `stream` has sent none. `error` is a
  request that failed on the server; it got a `500` or a stream that stopped.

Requests refused before the model (bad key, bad JSON, a prompt that fills the context, `503`, `429`) and requests
whose client left while they waited in the queue are not logged. A client that leaves once its prefill has started
is logged as `cut`, with all its prompt tokens. Tokens per key and day, without failed requests:

```sh
jq -r 'select(.finish != "error") | [(.at | strftime("%Y-%m-%d")), .key, .prompt_tokens - .cached_tokens, .cached_tokens, .completion_tokens] | @tsv' usage.jsonl \
  | awk '{k=$1" "$2; p[k]+=$3; c[k]+=$4; o[k]+=$5} END {for (k in p) print k, p[k], c[k], o[k]}' | sort
```

The file only grows; rotate it with logrotate (`copytruncate`, since Spark keeps it open).

<a id="hosting-limits-per-request"></a>

### Limits per request

- `--ctx` is the context length for prompt plus reply (4096 by default). Requests whose prompt fills it get `400`.
  KV memory grows with it: about 650 MB at 32K for the 35B model, half that with `--kv q8`.
- `--max-tokens` caps the reply length a request may ask for, and is the length when it asks for none. Without it a
  request may decode until the context is full, which holds the server for minutes.
- Bodies over 8 MiB are refused, with a `Content-Length` or chunked. A body takes memory as its bytes arrive, not
  as its `Content-Length` claims. A connection that sends nothing for 30 s is closed, and a whole request (headers
  and body) must arrive within 120 s, so a client that sends a byte now and then cannot hold a place. nginx buffers
  the request by default, so a slow client still holds nginx, not a Spark place.
- A missing or wrong key (`401`), a malformed request (`400`), `GET /v1/models` and the chat page are answered as
  soon as they are read, without a place in the queue, so a scan for keys does not delay paying customers.
- A client that disconnects stops its reply within a few tokens, so the next request in the queue starts. One that
  leaves while its request waits in the queue costs no prefill: the request is dropped when its turn comes (with
  `--parallel`, within a quarter second).
- With `--parallel N`, `--ctx` is per slot: each slot can grow toward that limit. Dense-model slots start small and grow as needed; budget for the maximum.
- `--max-per-key N` caps the requests one customer key may have open at once (generated or queued; a request counts once it is read); more get
  `429 Too Many Requests` with `Retry-After: 1` and the OpenAI error type `rate_limit_error`, which the OpenAI and
  Anthropic SDKs retry. The admin key is not counted. Set it below `--max-waiting`, so that one customer cannot fill
  the whole queue and leave the others with `503`.

<a id="hosting-several-gpus"></a>

### Several GPUs

**One server per GPU, more users.** Set `SPARK_API_KEY` in each server's environment. Start one server per card
on its own port and balance between them.

```sh
spark serve --api-key --model $M --gpu --device 0 --addr 127.0.0.1:8081 --threads 6 ...
spark serve --api-key --model $M --gpu --device 1 --addr 127.0.0.1:8082 --threads 6 ...
```

```nginx
# max_fails=0: a busy 503 must not mark the server down for 10 s (with both busy, nginx would answer 502).
upstream spark { least_conn; server 127.0.0.1:8081 max_fails=0; server 127.0.0.1:8082 max_fails=0; }
# In the location block: a 503 (busy or stopping) is sent before any work, so another server may take the request.
proxy_next_upstream error http_503 non_idempotent;
```

Give each server half of the CPU cores (`--threads`), because each one computes the experts that do not fit in its
VRAM on the CPU. Conversation caches are per server, so a conversation that moves to the other server is prefilled
again; hashing on the key (`hash $http_authorization consistent;` instead of `least_conn`) keeps each customer on one
server.

**One server over several GPUs, a bigger model.** `--device 0,1` splits the layers over the cards, so more experts
fit in VRAM. `--parallel` works here too: each card holds the KV cache of its own layers for every slot. The cards
take their layers in turn for each step, so they do not compute at the same time, and the gain over `--parallel 1`
comes from the batching, as on one card. A split server does not park conversations in host memory: each slot only
keeps its last conversation. For many users on cards that each fit the model, one server per card is faster.

### Checklist

- [ ] Spark listens on `127.0.0.1` only; the firewall opens 443 (and 80 for the certificate), not 8080.
- [ ] An admin key, and customer keys in a file with mode 600.
- [ ] The proxy streams without buffering and has a long read timeout.
- [ ] `--max-tokens` and `--ctx` fit your price list and your GPU memory (times `--parallel`).
- [ ] `--parallel` measured for your model, context length and expected concurrent users.
- [ ] `--max-waiting` set (no limit by default) and `--max-per-key` below it, so one customer cannot fill the queue.
- [ ] `--usage-log` is on and rotated.
- [ ] `/health` (or `/metrics`) is monitored, and systemd restarts the server on failure.
- [ ] `spark calibrate` ran on this machine as the service user.
