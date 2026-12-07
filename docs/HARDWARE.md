# Hardware and backends

[Overview](../README.md) · [Models](MODELS.md) · [Usage](USAGE.md) · [Benchmarks](BENCHMARKS.md)

Start with the backend supported by your model and the drivers available on your machine. A device can have enough memory for a GGUF and still lack a feature its kernels require.

<a id="gpu-support"></a>

## Choose a backend

| Backend | How to select it on the main engine | What it requires |
| --- | --- | --- |
| CPU | Omit `--gpu`. Add `--fast-cpu` for quantized CPU kernels. | A model with a CPU implementation and enough available system memory for its working set. |
| CUDA | `--gpu --backend cuda` | A compatible driver and the NVRTC runtime compiler. Spark compiles and caches kernels on first use. |
| Vulkan | `--gpu --backend vulkan` | A Vulkan 1.3 driver exposing the shader, storage and subgroup features Spark uses. |
| HIP | `--gpu --backend hip` | The HIP runtime and hipRTC. This experimental backend supports one device per run. |

Launching `spark` without arguments tries GPU acceleration and can fall back to the CPU for supported models. An explicit `--gpu` on a subcommand requests GPU execution. Some architectures select a device through their own implementation. [Architecture support](MODELS.md#model-compatibility)

## Check your setup

Try a short chat on the intended backend and read the startup output for the device and any load error. For the main engine, the following command requests GPU acceleration without pinning a backend.

```sh
spark chat --model "model.gguf" --gpu
```

| Symptom | What to inspect |
| --- | --- |
| The backend fails to open | Check the exact driver or runtime error and the backend requirements. For Vulkan, `spark check --backend vulkan --model "model.gguf"` can check pipeline limits before loading weights. |
| The model fails to load | Start with the architecture, quantization and shard names. A missing tensor or unsupported tensor type points to the file or loader. |
| Memory runs out during a request | Reduce the context length or parallel requests, then retest. Model weights, the KV cache and scratch buffers share the budget. |
| The model fits but replies are slow | Measure prompt processing and generation separately. For a supported MoE model, **Monitor → Expert activity** shows expert residency. [Benchmark procedure](BENCHMARKS.md) |

<a id="gpu-add-your-gpu"></a>

## Report a device result

Include the Spark revision, OS and driver, backend and device, model filename and quantization, exact command, and observed output. For a performance report, include the prompt length, generation length, and whether the run was cold or warmed up.

<a id="hip"></a>
<a id="deepseek-l40s"></a>

## Device and driver reports

Recorded tests identify the exact device, driver and workload. Check the validation status before using a configuration on another system. [Device coverage](reference/backend-notes.md#gpu-support) · [Vulkan troubleshooting](reference/backend-notes.md#amd-vulkan) · [HIP requirements](reference/backend-notes.md#hip-requirements) · [Unvalidated multi-device case study](reference/backend-notes.md#deepseek-l40s)
