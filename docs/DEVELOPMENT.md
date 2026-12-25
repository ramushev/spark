# Developing Spark

[Overview](../README.md) · [Models](MODELS.md) · [Benchmarks](BENCHMARKS.md) · [Engineering notes](reference/engineering-notes.md)

## Build and test

Run these commands from the repository root with a stable Rust toolchain.

```sh
cargo build --release --locked
cargo test --locked --workspace
```

Tests with bundled fixtures cover parsing, tokenization and chat formatting. Other tests depend on a model file, a device, or an external reference tool and can return early when their prerequisites are absent. When reporting a result, record the tested backend and model files alongside the test count.

## Development tools

| Task | Where to start |
| --- | --- |
| Inspect a GGUF | Use `spark info --model "model.gguf"` for the configuration and tensor types. [Additional diagnostics](../tools/diagnostics) |
| Check tokenizer or output agreement | Choose a fixture or reference run for the architecture being changed. [Test tools](../tools/testing) |
| Compare throughput | Keep both builds, use the same workload, and retain the commands and raw results under `target/`. [Benchmark workflow](BENCHMARKS.md#benchmark-workflow) |
| Verify browser changes | Run `node --test tools/testing/test_web_dashboard.cjs`. |
| Work on the `spark pi` sandbox | `crates/pibox` is a crate of its own, also usable without Spark. Run `cargo test --locked -p pibox` and `cargo test --locked --test pi`; neither needs Docker. [Rules for its code](../crates/pibox/AGENTS.md) |
| Work on a backend | Check its driver requirements and existing coverage before interpreting a result. [Backend guide](HARDWARE.md) |

### Qwen4 checks

The bundled Qwen4 fixtures cover chat rendering, reasoning effort and tokenizer behavior. Run the focused checks using `cargo test --locked qwen4`. For the full tokenizer comparison, set `SPARK_QWEN4` to the model's first GGUF shard and `SPARK_QWEN4_TOKENIZER` to its reference `tokenizer-compat/tokenizer.json`, then run `cargo test --locked --test qwen4_tokenizer -- --nocapture`. GPU parity and real multi-device behavior require separate runs with the corresponding weights and devices. [Tokenizer tests](../tests/qwen4_tokenizer.rs) · [Qwen4 compatibility](MODELS.md#qwen4)

## Engineering priorities

These items describe candidate changes to Spark.

| Priority | Why it matters to Spark | Suggested action |
| --- | --- | --- |
| First · parallel request correctness | Spark's text-prefill paths can resume in the wrong request slot after another request decodes. Its greedy verifier also omits the KV cache growth check used by other paths. These affect existing concurrent serving. | Restore the active slot and check KV cache growth in the greedy verifier. Verify that concurrent replies agree with isolated runs on a supported GPU. |
| First · Qwen4 compatibility | Spark recognizes one literal Jinja expression in a Qwen4 template. Equivalent converted templates can select the wrong formatter. The loader also misses fused projections in a standalone MTP companion when the base GGUF reports no draft layers. | Recognize equivalent templates and load fused companion projections. Cover both changes with fixtures. Keep Spark's separation of original weights and LoRA overlays when adapting the loader. |
| Next · model selection and monitoring | Spark identifies files by their stem in the client API and saves downloads by basename. Different files can share a name. Device-memory and expert-hit totals also read the first partition of a split model. | Improve file discovery, model identity, and aggregate statistics in the model picker and Monitor. Preserve existing client IDs where unambiguous. |
| Next · API and tool compatibility | Models that emit reasoning need reliable grammar handling. MCP clients need to negotiate sessions and handle streaming and tool-list pagination. | Cover structured replies and MCP pagination with tests. Use the existing browser controls for request-level reasoning settings. |
| Benchmark before adoption · performance | Evaluate batched CPU prefill for `qwen4exp`, which currently runs token by token. New backend kernels, pinned-memory staging and DFlash2 formats change different paths and have different prerequisites. | Evaluate the CPU change independently with output comparisons and prompt/decode timings. Evaluate the remaining changes on their intended models and backends. |

## Roadmap

Planned work includes serving concurrency, reducing prompt latency when weights spill to RAM or disk, additional execution backends and wider model-format support. The model guide describes shipped functionality. [Detailed roadmap](reference/engineering-notes.md#roadmap) · [Architecture support](MODELS.md#model-compatibility)
