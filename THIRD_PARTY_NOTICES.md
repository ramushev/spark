# Third-party notices

Spark's own code is released under the [Spark Personal Use License 1.0](LICENSE.md). Third-party material keeps its own
license, and nothing in Spark's license narrows it. Spark contains, adapts, or was built against the work of the
projects below. Their copyright notices are reproduced here as their licenses require.

Uses RustingStrata by Vasyl Trefilov.

Spark is not affiliated with, sponsored by or endorsed by the authors of Strata, Basalt or RustingStrata.

| Project | Where it appears in Spark | License |
| --- | --- | --- |
| [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) | Quantization dequantization and dot-product routines (`src/quant/`, `src/cpu_moe.rs`, `src/cuda/kernels.cu`, `src/vulkan/shaders/deq.glsl`); generated quantization tables (`src/quant/tables.rs`, via `tools/codegen/gen_tables.py`); test fixtures generated from its output (`tests/fixtures/`, `tools/testing/`) | MIT |
| [llama.cpp fork by agentionai](https://github.com/agentionai/llama.cpp) | Ternary quantization lookup table (`src/quant/tq_lut.rs`, via `tools/codegen/gen_tq_lut.py`) | MIT |
| [Strata](https://github.com/Niko1221/Strata) | The original inspiration for Spark's approach to running large mixture-of-experts models on consumer hardware; the HIP compatibility layer (`src/hip/compat.h`) adapts portable intrinsic implementations from its HIP compatibility shim | MIT |
| [Basalt](https://github.com/jesdga95/basalt) | A derivative of Strata; acknowledged as part of Spark's lineage | MIT |
| [RustingStrata](https://github.com/RustingStudio/RustingStrata) | Spark uses code from RustingStrata. Those portions remain under the RustingStrata License 1.0, including its attribution terms. See [Changes to RustingStrata code](#changes-from-rustingstrata) | RustingStrata License 1.0, Copyright (c) 2026 Vasyl Trefilov ([text](https://github.com/RustingStudio/RustingStrata/blob/main/LICENSE.md)) |
| pibox | The container sandbox behind `spark pi` (`crates/pibox/`; its license is kept in `crates/pibox/LICENSE`) | MIT |
| [KaTeX](https://github.com/KaTeX/KaTeX) | Math rendering in the chat page (`src/web/katex/`, served unmodified; its license is also kept in `src/web/katex/LICENSE`) | MIT |
| [Qwen](https://github.com/QwenLM) chat templates | Jinja chat templates used as test fixtures (`tests/fixtures/chat/`, `tools/testing/qwen4_ref/`) | Apache-2.0 ([text](https://www.apache.org/licenses/LICENSE-2.0)) |

## RustingStrata

Spark uses code from RustingStrata by Vasyl Trefilov (RustingStrata License 1.0, Copyright (c) 2026 Vasyl Trefilov).
Those portions remain under that license. Spark did not create RustingStrata and is not affiliated with or
endorsed by its author. The full license text is in
[licenses/RustingStrata-LICENSE.md](licenses/RustingStrata-LICENSE.md) (also at
<https://github.com/RustingStudio/RustingStrata/blob/main/LICENSE.md>); keep it with every distributed copy of Spark.

Uses RustingStrata by Vasyl Trefilov.

<a id="changes-from-rustingstrata"></a>

### Changes to RustingStrata code

Significant modifications Spark makes to the code it uses from RustingStrata:

- The project, command and binary are renamed to Spark, and the runtime environment variable prefix `STRATA_` is
  changed to `SPARK_`.
- Portions that come from RustingStrata keep the RustingStrata License 1.0. Spark's own original code is under the
  [Spark Personal Use License 1.0](LICENSE.md).

## MIT-licensed components

The following copyright notices apply to the MIT-licensed components listed above. Each is covered by the
same permission notice, given once at the end.

- llama.cpp / ggml: Copyright (c) 2023-2026 The ggml authors
- llama.cpp fork by agentionai: Copyright (c) The ggml authors and the contributors to that fork
- Strata: Copyright (c) 2026 Niko1221 and the Strata contributors
- KaTeX: Copyright (c) 2013-2020 Khan Academy and other contributors

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Rust dependencies

Spark's Rust dependencies (see `Cargo.lock`) are downloaded at build time and keep their own licenses, which are
permissive (MIT, Apache-2.0, BSD and similar). Anyone redistributing a compiled binary should include those
notices too; `cargo install cargo-about` can generate them from `Cargo.lock`.
