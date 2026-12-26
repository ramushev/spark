<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/spark-lockup-dark.svg">
    <img src="assets/spark-lockup-light.svg" alt="Spark" width="480">
  </picture>
</h1>

Spark is a Rust inference engine that runs GGUF language models on your machine. You can chat in the browser or
terminal, or connect an application through the local HTTP API. For mixture-of-experts (MoE) models, Spark can share
work between CPU and GPU to run models larger than GPU memory.

[Quick start](#quick-start) · [Command line](#command-line) · [HTTP API](#http-api) · [Compatibility](#compatibility) · [Memory and performance](#memory-and-performance)

## Quick start

You need a current stable Rust toolchain and a native C/C++ compiler. On Windows, install Visual Studio Build Tools with the
**Desktop development with C++** workload. On macOS, install the Xcode Command Line Tools. [Install Rust](https://rustup.rs/)

Build and launch Spark from the directory containing `Cargo.toml`.

```sh
cargo run --release --locked -- serve --no-auth --open
```

Spark opens **Monitor** at <http://127.0.0.1:8080>. Leave the terminal running and open **Settings → Models**.

- **Use a local file.** Enter the full path to a compatible GGUF and choose **Load**. For a split model, keep all shards together and select the first.
- **Download from Hugging Face.** Enter a model repository (`owner/repository`), choose **Show files**, select a GGUF, then choose **Download**. When it appears under **Models on this computer**, choose **Load**. For a first chat, pick an instruction-tuned model with room left for context. [Find a model for your VRAM and RAM](docs/MODELS.md#model-selection)

Open **Chat** and send a message. **Monitor** shows live decode speed and prefill telemetry. Open **Logs** to inspect
what Chat and API clients sent, along with the model's reasoning and response. [Request logging](docs/reference/runtime-options.md#request-logs)

Spark requires an access mode at startup. Use `--no-auth` for direct local connections. Use `--api-key KEY`
for a shared server, reverse proxy, or tunnel. In key mode, Chat, Logs, Monitor, and the API require a key.
[Access modes](docs/reference/runtime-options.md#access-modes)

## Command line

For a build without launching the server, use Cargo's release profile.

```sh
cargo build --release --locked
```

The executable is `./target/release/spark` on Linux and macOS or `.\target\release\spark.exe` on Windows.
Use that path in place of `spark` below, or install the command from this checkout with `cargo install --path . --locked`.

Press Ctrl+C in the server terminal to stop Spark before trying one of these commands. Replace `model.gguf` with the path to your file.

```sh
# Chat in the terminal.
spark chat --model "model.gguf"

# Serve browser chat and API requests under a stable model name.
spark serve --no-auth --model "model.gguf" --alias local
```

For models on the main engine, these commands use the CPU by default. Add `--gpu` to request GPU
acceleration, or run `spark interface` for guided model and device selection. Use `spark <command> --help` for flags.

## Coding agent

`spark pi` runs the [pi](https://github.com/earendil-works/pi) coding agent in a sandbox that can change only your
folder, connected to Spark. The sandbox is the one built into Windows, macOS or Linux, so there is nothing to install;
the first run downloads pi (about 60 MB).

```sh
spark pi --gpu .                                         # the current folder
spark pi --url http://192.168.0.10:8080 ~/Projects/app   # with Spark on another computer
```

There is nothing to configure: `/model` in pi lists the models Spark has, and Spark loads the one you pick. If no
server is running, `spark pi` starts one for your models folder and stops it when pi exits.

[Coding agent guide](docs/USAGE.md#coding-agent)

## HTTP API

The browser and API share one server. The request below uses the `local` alias from the `spark serve`
example. If you loaded a model in the browser, run `curl http://127.0.0.1:8080/v1/models` and replace
`local` with the first returned `id`. Send the request from a second terminal using a POSIX shell.

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local",
    "messages": [{"role": "user", "content": "Explain how a rainbow forms in two sentences."}],
    "max_tokens": 128
  }'
```

The answer is in `choices[0].message.content`. OpenAI-compatible clients use the base URL
`http://127.0.0.1:8080/v1`. Models using the main engine also support Anthropic Messages at
`POST /v1/messages`. Both endpoints support streaming. [API reference](docs/API.md) · [API fields and examples](docs/USAGE.md#server-api) · [API keys and deployment](docs/USAGE.md#deployment)

## Compatibility

Spark supports dense and MoE models, including **Qwen4-35B-A3B** GGUFs. Before downloading a file, check
its architecture and quantization. Some architectures need GPU acceleration or serve one request at a
time. Features such as image input, LoRA adapters and speculative decoding also vary by model and
backend. [Model compatibility](docs/MODELS.md#model-compatibility) · [Qwen4 support](docs/MODELS.md#qwen4) · [Hardware support and driver requirements](docs/HARDWARE.md#gpu-support)

## Memory and performance

An MoE model routes each token to a subset of its experts. Spark's adaptive GPU cache favors the experts
the model selects most often. During generation, CPU workers evaluate selected experts that are absent
from VRAM. Spark memory-maps the GGUF, so the OS can serve weights from system RAM or read them from
disk. When the working set exceeds RAM, disk reads can slow down long prompts in particular. For MoE
models on the main engine, the **Expert activity** panel in **Monitor** shows which experts are in VRAM and which were
recently selected.

A dense model whose weights do not fit in VRAM runs the same way: each layer keeps part of its FFN on the GPU, and the
CPU computes the rest from RAM at the same time. Speed then depends mostly on how much of the model is in RAM.
[Dense models larger than VRAM](docs/reference/runtime-options.md#dense-split)

Use `spark bench` to measure prompt processing and generation speed separately on your machine.
`spark calibrate` tests settings for the selected model and device. [Benchmark results and methodology](docs/BENCHMARKS.md)

## Development

Run `cargo test --locked` from the repository root. GPU and model checks require the corresponding
hardware and weights and may skip when those are unavailable. When reporting a compatibility issue,
include the exact GGUF filename, Spark version, OS, GPU and driver, command and error output.
[Development tools](docs/DEVELOPMENT.md#development-tools) · [Benchmark workflow](docs/BENCHMARKS.md#benchmark-workflow)

## License

Spark's own code is released under the [Spark Personal Use License 1.0](LICENSE.md): you may use, study and modify it for
personal, non-commercial use. Commercial use, including paid or hosted services and use for an employer or organization,
is not permitted. This is a source-available license, not an open-source one.

Spark contains portions of code from [RustingStrata](https://github.com/RustingStudio/RustingStrata) by Vasyl Trefilov.
Those portions remain under the RustingStrata License 1.0, whose full text is in
[licenses/RustingStrata-LICENSE.md](licenses/RustingStrata-LICENSE.md). Uses RustingStrata by Vasyl Trefilov. Spark was
also inspired by [Strata](https://github.com/Niko1221/Strata) and its derivative
[Basalt](https://github.com/jesdga95/basalt). Spark is not affiliated with or endorsed by their authors. Code adapted
from other projects and bundled assets are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
