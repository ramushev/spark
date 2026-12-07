# Models and GGUF compatibility

[Overview](../README.md) · [Usage](USAGE.md) · [Hardware](HARDWARE.md) · [Benchmarks](BENCHMARKS.md)

Spark loads dense and mixture-of-experts (MoE) language models from GGUF files. It chooses an implementation from the file's `general.architecture` metadata. The architecture, tensor types and available backend determine which operations can run.

<a id="model-selection"></a>

## Choose and load a model

1. **Match the task.** For browser or terminal chat, choose an instruction-tuned GGUF with a supported chat template. For images, also check that Spark implements the model's vision projector.
2. **Check the file.** Look up the architecture and supported tensor types before downloading. A quantization name describes how weights are stored. Two GGUFs for the same architecture can use different combinations of tensor types. [Architecture table](reference/model-notes.md#architectures) · [GGUF types](reference/model-notes.md#gguf-types)
3. **Budget for the conversation.** Weights share memory with the context cache and temporary buffers. A longer context, simultaneous requests, a draft model or a vision projector can all increase the requirement. MoE expert offloading can accommodate weights larger than GPU memory. Repeated reads from disk can make the first reply or a long prompt slow.
4. **Load the file.** In **Settings → Models**, enter its full path or download it from a Hugging Face repository. For a split GGUF, keep all shards of the chosen quantization in the same directory and select the first one.

Replace `model.gguf` with the path to your file. For a model on the main engine, `info` prints its configuration and tensor types. For an architecture with a dedicated implementation, use `chat` to load it.

```sh
spark info --model "model.gguf"
spark chat --model "model.gguf"
```

<a id="model-compatibility"></a>

## Architecture support

The main engine supports CPU inference and optional GPU acceleration. Some architectures have their own implementation and can require a GPU, use greedy decoding, or handle one request at a time. Check the entry for your model when you need parallel requests, drafting or a particular API. [Architecture and feature reference](reference/model-notes.md#architectures)

### Qwen4

**Spark supports Qwen4-35B-A3B GGUFs** through the `qwen4exp` architecture, including the `qwen4` tokenizer, fused hyper-connection weights and Qwen4 chat formatting. Use the same `chat`, `generate` and `serve` commands as for other compatible files. The browser's **Think** menu and the chat API's `reasoning_effort` field select the reasoning level.

The documented configuration supports single-request inference and parallel serving. Chat-template variants, optional draft files and device splits have their own compatibility limits. [Qwen4 file and template details](reference/model-notes.md#qwen4)

<a id="gguf-types"></a>

## Quantization and optional features

| Feature | What to check |
| --- | --- |
| Quantized weights | Check the tensor types against the intended backend. Some types have CPU implementations only. [Supported GGUF types](reference/model-notes.md#gguf-types) |
| Speculative decoding | An in-model head or external draft must match the target model and execution path. Measure the change on representative prompts. [Drafting options](reference/runtime-options.md#flags) |
| Context cache | The KV cache holds state for previous tokens. Supported cache formats depend on the backend. Lower precision can reduce memory use and change output. [Cache options](reference/runtime-options.md#flags) |

<a id="lora"></a>

### LoRA adapters

Use `--lora adapter.gguf` with a supported architecture and an adapter made for that base model. Spark reports incompatible tensor shapes when loading. [Adapter format, scaling and limits](reference/model-notes.md#lora)

<a id="vision"></a>

### Image input

A vision-capable model needs a compatible projector in the model or in a companion GGUF. Use `--mmproj` to choose the companion explicitly. Verify the model and projector together before using image requests. [Vision compatibility](reference/model-notes.md#vision)
