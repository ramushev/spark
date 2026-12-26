# Changelog

## Unreleased

- `spark pi` runs the pi coding agent in a sandbox, connected to a running Spark server or to one it starts for
  the session. `/model` in pi lists the models Spark has, and Spark loads the one you pick. pibox is now part of this repository (`crates/pibox`) and still builds as a command of its own.
  The sandbox is the one built into Windows (AppContainer), macOS (Seatbelt) or Linux (Landlock and seccomp), with nothing
  to install; `--sandbox docker` uses a container.
  [Coding agent](docs/USAGE.md#coding-agent)
- `spark serve --keys-load-models` lets the keys of `--api-keys` list the server's other models and load one by naming
  it in a chat. `/v1/models` marks the loaded model with `loaded`.
- A `--no-auth` server accepts `host.docker.internal`, the name containers use for this machine, as a local host name.
- Muse Glimmer (`muse-glimmer`) runs with `chat`, `generate`, `serve`, `score` and `bench`: text, tool calls and the
  reasoning levels low, medium, high and xhigh. It runs on the main GPU engine, and a file larger than VRAM is split
  between VRAM and RAM as the other dense models are. Its image projector and DFlash drafter are not supported yet.
- **RAM reserve** in Settings next to the VRAM reserve (`--ram-margin`, also `ram_margin` and `max_ram` in the
  `/api/load` options). The reserve now also decides whether the model file is read into RAM ahead of use, holds
  Spark's working set under the RAM cap on Windows, and the VRAM reserve applies to every model family.
  [Memory reserve](docs/reference/runtime-options.md#memory-reserve)
- Dense models larger than VRAM load with `--gpu`: each layer's FFN is split between VRAM and RAM, and the CPU
  computes its share while the GPU computes the rest. `SPARK_DENSE_SPLIT=0` turns it off.
  [Dense models larger than VRAM](docs/reference/runtime-options.md#dense-split)
- New chat composer. Enter during a reply queues the message instead of stopping the reply; Esc or the stop button
  stops it. Each chat keeps its own unsent draft, and the **Think** control is now the **Reasoning** menu.

## 1.0.0

First public release.

- Inference for GGUF dense and mixture-of-experts models on CUDA (NVRTC), Vulkan, HIP and CPU, with an adaptive
  GPU expert cache and CPU workers for experts that do not fit in VRAM.
- Browser interface: **Monitor** (live speed, prefill telemetry, expert activity), **Chat** and **Logs**.
- OpenAI chat completions, Anthropic Messages and llama.cpp-style `/props`, `/tokenize` and `/slots` endpoints,
  with API-key access modes. See [docs/API.md](docs/API.md).
- `spark bench`, `spark calibrate`, `spark perplexity` and `spark interface` commands.
