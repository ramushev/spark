# Spark HTTP API

[Overview](../README.md) · [Using Spark](USAGE.md) · [Runtime options](reference/runtime-options.md)

`spark serve` exposes an OpenAI-compatible and an Anthropic-compatible API next to the browser interface, on the
same port. This page is the short reference. The long form, with every sampling field and deployment detail, is
[Server API in the runtime options](reference/runtime-options.md#server-api).

```sh
spark serve --no-auth --model "model.gguf" --alias local
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Say hi."}],"max_tokens":32}'
```

## Stable endpoints

These follow the OpenAI, Anthropic and llama.cpp server conventions, so existing clients work unchanged.

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI chat completions. `stream: true` returns server-sent events. Supports tools, `response_format`, `grammar` (GBNF), `logit_bias`, `seed`, sampling and penalty fields, and `reasoning_effort`. |
| `POST /v1/messages` | Anthropic Messages, streamed or not, including `tool_use` and `thinking` blocks. Main engine only. |
| `POST /v1/messages/count_tokens` | Prompt token count after the chat template, with tools included. |
| `GET /v1/models` | Model IDs. The loaded model is first; a chat request that names another listed model loads it. |
| `POST /tokenize`, `POST /detokenize` | Tokenizer access, as in llama.cpp's server. |
| `GET /props` | llama-server-style properties (`n_ctx`, `n_ctx_train`, `model_alias`, `total_slots`). |
| `POST /slots/{id}?action=save\|restore\|erase` | Save, restore or erase a slot's cache. Needs `--slot-save-path`. |
| `GET /health` | `200` when a model is loaded, `503` while loading or when none is. Needs no key, so load balancers can poll it. |
| `GET /metrics` | Prometheus text format. |

Replies include `usage` and a llama-server-style `timings` block (`prompt_per_second`, `predicted_per_second`,
`cache_n`), so clients can show prefill and decode speed.

## Not provided

Spark does not implement `POST /v1/completions`, `POST /v1/embeddings`, `POST /v1/responses`, audio endpoints or
image generation. `n` must be 1. `/v1/messages` takes neither `grammar` nor `logit_bias`.

## Authentication

Spark refuses to start without an access mode.

- `--no-auth` accepts direct connections from the local machine and private network addresses. Requests that carry
  proxy headers, or a `Host` or `Origin` that does not match the server, are refused. Binding to anything other than
  loopback prints a warning.
- `--api-key KEY` (or `SPARK_API_KEY`) requires a key on every request, sent as `Authorization: Bearer KEY` or as
  `x-api-key: KEY`. `--api-keys FILE` adds separate customer keys. Customer keys can use the chat, messages, models,
  tokenize and detokenize endpoints and `GET /props`; everything else needs the admin key.
- Browsers can call the API from another origin only for origins listed in `--cors-origin`.

## Errors

Errors use the OpenAI shape with a matching HTTP status:

```json
{"error": {"message": "no model loaded", "type": "server_error"}}
```

| Status | Meaning |
| --- | --- |
| `400` | Invalid request, including a prompt longer than the context (the message states the limit). |
| `401` / `403` | Missing or wrong key, a route that needs the admin key, or a request refused as non-local. |
| `415` | A `POST` without `Content-Type: application/json`. |
| `503` | No model loaded, loading, busy past `--max-waiting`, or stopping. Safe to retry or send to another server. |

Streamed replies send `: keep-alive` comments every 15 seconds while the prompt runs, so clients with idle timeouts
stay connected. A refusal after the stream head arrives as one `data: {"error": ...}` line.

## Interface endpoints (unstable)

The browser pages use these routes. They can change between versions and are not a compatibility promise, but they
are handy for scripts that monitor a server.

| Endpoint | Purpose |
| --- | --- |
| `GET /api/stats` | Live speed, memory and expert statistics shown on **Monitor**. |
| `GET /api/logs`, `GET /api/logs/{id}` | The saved request log shown on **Logs**. Contains prompts and replies. |
| `GET /api/models`, `POST /api/load` | List models and load one by name or full path. |
| `POST /api/unload` | Free the loaded model now, as `--auto-unload` does when idle. Answers `202` at once; `/health` and `/api/stats` report `unloaded` once the replies in progress end. The next chat request loads it again. Admin key only. |
| `POST /api/hf/files`, `POST /api/download`, `GET /api/download`, `POST /api/download/cancel` | Browse and download GGUF files from Hugging Face. |
| `GET /api/mcp`, `POST /api/mcp/reload`, `POST /api/mcp/call` | Tools from the MCP servers in the owner's `mcp.json`. |

## Environment variables

`SPARK_*` variables documented in [Runtime options](reference/runtime-options.md#flags) are supported. The source also
reads a number of other `SPARK_*` variables for debugging and tracing (for example `SPARK_DS_TRACE` and
`SPARK_G4_DUMP`). Those are internal, undocumented and may change without notice.
