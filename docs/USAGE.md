# Using Spark

[Overview](../README.md) · [Models](MODELS.md) · [Hardware](HARDWARE.md) · [Benchmarks](BENCHMARKS.md) · [Runtime options](reference/runtime-options.md)

<a id="usage"></a>

## Browser chat

Run `spark serve --no-auth --open` to start the local server and open **Monitor** at <http://127.0.0.1:8080>. In **Settings → Models**, load a compatible GGUF from disk or download it from a Hugging Face repository. Select **Chat** and send a message. To use an existing file outside the models folder, enter its full path on the machine running Spark.

Chat keeps conversations in the browser. You can edit a message, regenerate a reply, continue a reply that reached its token limit, or export a conversation. The sidebar shows the model, time to first token and generation speed for the selected reply. Monitor shows requests across the server. [Chat and settings](reference/runtime-options.md#chat-page) · [Reading the expert map](reference/runtime-options.md#monitor-and-expert-activity)

## Terminal

Replace `model.gguf` with your model path. For a split GGUF, use its first shard.

```sh
spark chat --model "model.gguf"
spark generate --model "model.gguf" --prompt "The first sign of spring was" -n 32
```

`chat` formats messages for a conversation. `generate` continues a raw prompt. Run `spark interface` if you want help choosing a file, execution mode or device. On the main engine, add `--gpu` for GPU acceleration or `--fast-cpu` for quantized CPU inference. [Backend selection](HARDWARE.md#gpu-support)

## Coding agent

`spark pi [OPTIONS] [DIR] [PI ARGUMENTS]` runs [pi](https://github.com/earendil-works/pi) in a sandbox. It can change `DIR` (default: the current folder) and a home folder of its own; the rest of your files stay out of reach. The network is open.

```sh
spark pi                                       # the running server, or a new one for your models folder
spark pi --gpu --ctx 65536 .                   # engine flags for a new server
spark pi --model "model.gguf" --gpu .          # a new server with this model loaded
spark pi --url http://192.168.0.10:8080 .      # a server on another computer
spark pi . "fix the failing test"              # everything after DIR goes to pi
spark pi --shell . npm test                    # a command in the same sandbox
```

**Sandbox.** By default it is the one the system has built in, and nothing has to be installed: an AppContainer on Windows 10 and later, Seatbelt on macOS, Landlock with seccomp on Linux 6.2 and later (WSL included). The first run downloads pi and checks it against the SHA-256 in Spark's source; `SPARK_PI_DIR` names an unpacked pi release to use instead. Every start tries the sandbox out first, and pi does not start if it fails to block what it should.

- The agent uses the programs installed on this computer, from the system's folders and those on `PATH`, and cannot change them. It gets none of your environment variables except those in the config file's `sandbox.env`.
- Its home folder is `~/.local/share/pibox/home-native`. Temporary files belong in its `tmp` (`TMPDIR`, `TEMP`), not in `/tmp`.
- It cannot use Unix sockets of services, so the `docker` command does not work in it.
- On Windows the agent runs PowerShell instead of Bash, because Git Bash does not run in an AppContainer. The project must be on an NTFS disk. pi and other Bun programs in it run with a small patch (`BUN_OPTIONS`), because the sandbox may not look at `C:\` itself. Spark adds an entry for the sandbox to the permissions of the project folder, of the folders on `PATH` that you own and of its own program file; the entries stay and give access to nothing else. A program in the sandbox cannot reach servers on this computer other than Spark's `/v1/`.

`--sandbox docker` runs pi in a Docker container instead, with Bash, compilers and packages of its own. That separates it more from this computer, and suits code you do not trust.

**Models.** `/model` in pi lists the models Spark offers, as the dashboard does. Spark loads the one you pick when you send the next message, so that reply starts after the load. A server has one model loaded at a time: picking another replaces it for everyone who uses that server. The list follows the server while pi is open, so a GGUF you add to the models folder appears the next time you open `/model`. pi starts with the loaded model; if none is loaded, it starts with its own default (`Ctrl+S` in `/model` sets it).

**Server.** Spark's options go before `DIR`. `--url` names a server, and `--model` or `--models-dir` start a new one. Without them, `spark pi` uses the first Spark server that answers at `http://127.0.0.1:8080` or at an address in pibox's config file, and starts one if there is none. A server it starts takes the engine flags, has a context of 32768 tokens unless you pass `--ctx`, and stops when pi exits. For a server of your own, set a `--ctx` of that size too: the default of 4096 is too small for an agent. Pass a server's key with `--api-key` or `SPARK_API_KEY`.

The config file, `~/.config/pibox/config.json`, is optional. `spark pi` takes the sandbox settings from it, but not its model lists; packages, toolchains and `runArgs` apply to `--sandbox docker` only. [Sandbox settings](../crates/pibox/README.md#sandbox-settings)

**What the agent can reach.** A server that `spark pi` starts gives pi a key that covers only the chat API and the model list. With `--url` or a local server, pi has the access you give it: under `--no-auth`, or with an admin key, the agent can also change the server's settings and call its [MCP tools](reference/runtime-options.md#tools-mcp), which run outside the sandbox. (The built-in sandbox on Windows passes only `/v1/` of a server on this computer.) For such a server, use a key from its `--api-keys` file, and add `--keys-load-models` so that pi can switch models. [What the container does not protect](../crates/pibox/README.md#what-it-does-not-protect)

**Docker on Linux.** A container cannot reach a server that listens only on `127.0.0.1`. A server that `spark pi` starts handles this by listening on Docker's bridge address. Start a server of your own with `--addr` set to that address, usually `172.17.0.1:8080`, and pass it as `--url`.

## Server API

Start a server with a stable model ID for clients. If the browser server already occupies the default port, stop it first or use its loaded model ID from `GET /v1/models`.

```sh
spark serve --no-auth --model "model.gguf" --alias local
```

From a second terminal in a POSIX shell, send a chat request.

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Explain how tides work."}],"max_tokens":128}'
```

The full reference, including errors, authentication and unsupported endpoints, is [the API page](API.md).

| Endpoint | Use |
| --- | --- |
| `GET /v1/models` | Discover model IDs. The loaded model is listed first. |
| `POST /v1/chat/completions` | Send OpenAI-compatible chat messages. Set `stream` to `true` for server-sent events. |
| `POST /v1/messages` | Send Anthropic Messages requests to a model using the main engine. |
| `GET /health` | Check readiness. The server reports a successful status when a model is loaded. |

Qwen4 supports the browser's **Reasoning** menu and the chat API's `reasoning_effort` field. Reasoning controls, image input, tool calls and parallel requests depend on the model's implementation. [Qwen4 support](MODELS.md#qwen4) · [Request fields, streaming and limits](reference/runtime-options.md#server-api) · [Browser MCP tools](reference/runtime-options.md#tools-mcp)

## Flags and presets

Use `spark <command> --help` for the flags accepted by that command. To reuse a model path and load settings, save a preset and pass it with `--preset`. A flag on the command line overrides the corresponding value in the file. Load options such as context length apply when Spark loads the model. Reply options such as the output token limit apply to a request. [Preset syntax and engine flags](reference/runtime-options.md#flags)

## Calibration

On a supported GPU backend, `spark calibrate --model "model.gguf" --dry-run` previews the proposed search. Remove `--dry-run` to measure the settings on your device. Recalibrate after changing the model, backend or relevant load settings. Model calibration and prompt caching serve different purposes. Calibration chooses execution settings, while prompt caching reuses prior conversation state. [Calibration options](reference/runtime-options.md#calibration) · [Prompt caching](reference/runtime-options.md#prompt-caching)

## Deployment

The server listens on loopback by default. For a shared service, choose an explicit bind address, pass `--api-key`, and terminate TLS at a reverse proxy. You can supply the admin key as the flag's value or set `SPARK_API_KEY` in the server environment. For separate client credentials, add `--api-keys`. When deploying in a container, give the process access to the directory holding the GGUF files.

[Keys and permissions](reference/runtime-options.md#keys) · [Reverse proxy and TLS](reference/runtime-options.md#reverse-proxy-and-tls) · [Service setup](reference/runtime-options.md#systemd) · [Docker](reference/runtime-options.md#docker) · [Health checks](reference/runtime-options.md#health-checks)
