# Measuring inference performance

[Overview](../README.md) · [Usage](USAGE.md) · [Hardware](HARDWARE.md) · [Recorded benchmarks](reference/benchmark-records.md)

## Measure a workload

Run `spark bench` with the same GGUF, backend and load settings you use for inference. Use a text file representative of your workload. The command below requests two prompt lengths, up to 64 generated tokens at each length, and three repetitions. On the main engine, add `--gpu` if you use GPU acceleration.

```sh
spark bench --model "model.gguf" --prompt-file "prompt.txt" --pp 128,512 --tg 64 --reps 3
```

| Measurement | What it tells you |
| --- | --- |
| Prompt processing (prefill), tokens/s | How quickly Spark reads an input of a given length. |
| Generation (decode), tokens/s | How quickly tokens are produced after that prompt. Context depth can affect this rate. |
| Time to first token | How long a client waits for its first output. Measure a server request for this figure. |

For machine-readable native results, append `--json-out result.json`. Keep the input text long enough for the requested depths. The benchmark repeats or truncates it to reach each length. An end-of-sequence token can shorten the generated output.

<a id="benchmark-workflow"></a>

## Compare builds or settings

1. **Keep both binaries.** Build the baseline with `cargo build --release --locked` and save the executable. Build the candidate from the revision you wish to compare.
2. **Configure the runner.** Copy the example to `target/bench-compare.json`. Set the `model`, the two `arms[].binary` paths, `expected_backend` and `args` to match your run. Select representative prompts under `cases`. Relative paths resolve from the repository root. [Example configuration](../tools/benchmarks/bench_compare.example.json)
3. **Preview, then measure.** Run the following commands from the repository root with Python 3.9 or newer. The preview prints the planned runs. The measurement requires a new output directory.

```sh
python3 tools/benchmarks/bench_compare.py --config target/bench-compare.json --out target/perf/comparison-01 --dry-run
python3 tools/benchmarks/bench_compare.py --config target/bench-compare.json --out target/perf/comparison-01
```

Keep the file and its shards, prompt, context, sampling, cache format, device selection and calibration consistent between builds. When comparing a setting, vary that setting alone. The runner alternates the binaries after warm-up and retains results for each case. Inspect the per-run spread as well as the median. For changes to inference arithmetic or expert placement, compare outputs on the same prompts as well as throughput.

### Read the results

`report.md` summarizes each case with median prefill and decode rates, minimum and maximum, sample count and percentage change. `results.json` retains the build and workload metadata, individual measurements and process wall times. Numbered JSON and log files capture each invocation, including warm-ups.

The runner starts a new process for each invocation. File hashing and warm-ups can populate the operating system's page cache. Each fresh process can still pay first-use costs. Native throughput excludes model loading, while process wall time includes it. To measure cold start, cached conversations or simultaneous clients, measure those server workloads directly. [Runner and configuration fields](../tools/benchmarks/bench_compare.py)

## Reading recorded results

Recorded rates apply to the named build, weights, device, workload and timing method. When reporting a new measurement, include those details and distinguish warm runs from first use. Some archived runs retain only their summaries.

[Spark measurements](reference/benchmark-records.md#pc-performance) · [Memory and offloading comparison](reference/benchmark-records.md#three-tiers) · [Archive conventions](reference/benchmark-records.md#archive-notes)
