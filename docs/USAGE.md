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

`spark pi [OPTIONS] [DIR] [PI ARGUMENTS]` runs [pi](https://github.com/earendil-works/pi) in a Docker container. `DIR` (default: the current folder) is mounted read-write; the rest of your files stay out of reach. The network is open.

```sh
spark pi                                       # a running local server, else the config file's providers
spark pi --model "model.gguf" --gpu .          # a server for this session
spark pi --url http://192.168.0.10:8080 .      # a server on another computer
spark pi . "fix the failing test"              # everything after DIR goes to pi
spark pi --shell . npm test                    # a command in the same container
```

Spark's options go before `DIR`. The model comes from the first of these that applies:

1. `--model FILE` starts a private server with the engine flags you give (`--gpu`, `--ctx`, `--kv` and so on) and stops it when pi exits. Without `--ctx`, the context is 32768 tokens, or the model's trained context if that is shorter.
2. `--url URL` uses that Spark server. Pass its key with `--api-key` or `SPARK_API_KEY`.
3. A Spark server at `http://127.0.0.1:8080` with a model loaded.
4. The `providers` in pibox's config file, `~/.config/pibox/config.json`.

The config file also holds the sandbox settings, such as extra packages, and its providers stay available through `/model` in pi. [Config file and sandbox](../crates/pibox/README.md#models-the-config-file)

**What the agent can reach.** A private server gives pi a key that covers only the chat API and the model list. With `--url` or a local server, pi has the access you give it: under `--no-auth`, or with an admin key, the agent can also load models and call the server's [MCP tools](reference/runtime-options.md#tools-mcp), which run outside the container. For such a server, use a key from its `--api-keys` file. [What the container does not protect](../crates/pibox/README.md#what-it-does-not-protect)

**Linux.** A container cannot reach a server that listens only on `127.0.0.1`. `--model` handles this by listening on Docker's bridge address. Start a server of your own with `--addr` set to that address, usually `172.17.0.1:8080`, and pass it as `--url`.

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
