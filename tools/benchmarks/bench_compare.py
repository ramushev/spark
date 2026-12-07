#!/usr/bin/env python3
"""Repeat Spark's native benchmark in ABBA blocks; preserve commands and raw results."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
RESERVED = {"--model", "--pp", "--tg", "--reps", "--json-out", "--prompt-file"}
CREDENTIAL = re.compile(r"(?:^|_)(?:API_KEY|TOKEN|SECRET|PASSWORD|PASS|ACCESS_KEY)(?:$|_)", re.I)


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve(value):
    p = Path(value).expanduser()
    return (ROOT / p).resolve() if not p.is_absolute() else p.resolve()


def load_config(path):
    c = json.loads(path.read_text(encoding="utf-8"))
    if len(c.get("arms", [])) != 2:
        raise ValueError("exactly two arms (baseline first) are required")
    if c.get("expected_backend") not in ("cuda", "vulkan", "hip", "cpu"):
        raise ValueError("expected_backend must explicitly name cuda, vulkan, hip or cpu")
    c["model"] = str(resolve(c["model"]))
    for arm in c["arms"]:
        arm["binary"] = str(resolve(arm["binary"]))
        for key, value in arm.get("env", {}).items():
            if CREDENTIAL.search(key):
                raise ValueError("benchmark environment must not contain credentials")
            if value is not None and not isinstance(value, str):
                raise ValueError("environment values must be strings or null (to unset)")
    names = [a["name"] for a in c["arms"]]
    if len(set(names)) != 2:
        raise ValueError("arm names must differ")
    cases = c.get("cases", [])
    if not cases or len({x["name"] for x in cases}) != len(cases):
        raise ValueError("provide cases with unique names")
    for item in [*c["arms"], *cases]:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", item["name"]):
            raise ValueError("arm and case names may contain letters, digits, _ and -")
    for args in [c.get("args", []), *(a.get("args", []) for a in c["arms"])]:
        if not isinstance(args, list) or not all(isinstance(x, str) for x in args):
            raise ValueError("args must be an array of strings")
        if any(x.split("=", 1)[0] in RESERVED for x in args):
            raise ValueError("model, pp, tg, reps, prompt-file and json-out belong to the runner")
    for case in cases:
        if not isinstance(case["pp"], int) or isinstance(case["pp"], bool) or case["pp"] < 1:
            raise ValueError("case pp must be a positive integer")
        case["prompt"] = str(resolve(case["prompt"]))
    return c


def schedule(blocks):
    # Reverse successive blocks to balance order and slow thermal drift.
    return [arm for b in range(blocks) for arm in ([0, 1, 1, 0] if b % 2 == 0 else [1, 0, 0, 1])]


def command(c, arm, case, dest, tg, reps):
    return [arm["binary"], "bench", "--model", c["model"], *c.get("args", []),
            *arm.get("args", []), "--prompt-file", case["prompt"], "--pp", str(case["pp"]),
            "--tg", str(tg), "--reps", str(reps), "--json-out", str(dest)]


def validate_record(record, case, tg, reps, backend, model=None):
    if record.get("schema") != "spark.bench.v1":
        raise ValueError("unexpected native benchmark schema")
    if backend and record.get("backend") != backend:
        raise ValueError(f"expected {backend}, engine actually used {record.get('backend')}")
    if record.get("tg") != tg or record.get("reps") != reps:
        raise ValueError("native benchmark changed tg/reps")
    if model is not None and resolve(record.get("model", {}).get("path", "")) != Path(model):
        raise ValueError("native benchmark reported a different model")
    rows = record.get("results", [])
    if len(rows) != 1 or rows[0].get("pp") != case["pp"]:
        raise ValueError("missing or unexpected prompt length")
    for key in ("prefill_tok_s", "decode_tok_s"):
        for stat in ("mean", "min", "max"):
            v = rows[0][key][stat]
            if not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise ValueError(f"invalid {key}.{stat}: {v}")
    return record


def summarize(c, samples):
    result = []
    for case in c["cases"]:
        row = {"case": case["name"], "pp": case["pp"], "arms": {}}
        for arm in c["arms"]:
            records = [s["record"] for s in samples if s["arm"] == arm["name"]
                       and s["case"] == case["name"] and not s["warmup"]]
            if not records:
                continue
            metrics = {}
            for key in ("prefill_tok_s", "decode_tok_s"):
                values = [r["results"][0][key]["mean"] for r in records]
                metrics[key] = {"median": statistics.median(values), "min": min(values),
                                "max": max(values), "samples": values}
            metrics["invocations"] = len(records)
            row["arms"][arm["name"]] = metrics
        if len(row["arms"]) == 2:
            a, b = [row["arms"][arm["name"]] for arm in c["arms"]]
            row["change_pct"] = {k: 100 * (b[k]["median"] / a[k]["median"] - 1)
                                 for k in ("prefill_tok_s", "decode_tok_s")}
        result.append(row)
    return result


def report(c, rows, complete):
    lines = ["# Spark benchmark comparison", "", f"Status: {'complete' if complete else 'INCOMPLETE — do not claim a speedup'}.", "",
             "Medians and ranges below are across process invocations; each value is the native bench's in-process mean.",
             "Warm-up invocations are excluded. Model load is outside native timings; first-use graph/kernel work may remain inside them.",
             "These are speed measurements, not output-identity or PPL/KLD checks.", "",
             "| Case | Arm | Prefill tok/s (range) | Decode tok/s (range) | Invocations |", "|---|---|---:|---:|---:|"]
    for row in rows:
        for name, arm in row["arms"].items():
            p, d = arm["prefill_tok_s"], arm["decode_tok_s"]
            lines.append(f"| {row['case']} | {name} | {p['median']:.1f} ({p['min']:.1f}–{p['max']:.1f}) | "
                         f"{d['median']:.1f} ({d['min']:.1f}–{d['max']:.1f}) | {arm['invocations']} |")
        if complete and "change_pct" in row:
            change = row["change_pct"]
            lines.append(f"| {row['case']} | candidate change | {change['prefill_tok_s']:+.1f}% | {change['decode_tok_s']:+.1f}% | |")
    lines += ["", "A 20 → 25 tok/s change is +25%; 20 → 30 is +50%. Small changes within the observed spread need more repeats.",
              "The native record stores requested output length, not actual generated token count. Inspect logs for early stopping.", ""]
    return "\n".join(lines)


def probe(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=15, cwd=ROOT)
        return {"command": args, "exit_code": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"command": args, "unavailable": str(e)}


def model_files(model):
    p = Path(model)
    match = re.fullmatch(r"(.*)-\d{5}-of-(\d{5})\.gguf", p.name)
    if match:
        return [p.with_name(f"{match[1]}-{i:05d}-of-{match[2]}.gguf") for i in range(1, int(match[2]) + 1)]
    return [p]


def run(args):
    c = load_config(args.config)
    plan = [{"case": case["name"], "arm": c["arms"][i]["name"], "warmup": warm}
            for case in c["cases"]
            for i, warm in [(0, True), (1, True)] + [(i, False) for i in schedule(args.blocks)]]
    for n, item in enumerate(plan):
        arm = next(a for a in c["arms"] if a["name"] == item["arm"])
        case = next(x for x in c["cases"] if x["name"] == item["case"])
        dest = args.out / f"{n:03d}-{item['case']}-{item['arm']}.json"
        item["command"] = command(c, arm, case, dest, args.tg, args.reps)
    if args.dry_run:
        print(json.dumps({"config": c, "plan": plan}, indent=2))
        return 0
    # Validate before creating an output directory or running any process.
    files = model_files(c["model"]) + [Path(a["binary"]) for a in c["arms"]] + [Path(x["prompt"]) for x in c["cases"]]
    for path in files:
        if not path.is_file():
            raise ValueError(f"file not found: {path}")
    if any(not Path(x["prompt"]).read_text(encoding="utf-8").strip() for x in c["cases"]):
        raise ValueError("prompt files must not be empty")
    args.out.mkdir(parents=True, exist_ok=False)
    print("Hashing model shards, binaries and fixtures before warm-up…", flush=True)
    metadata = {"schema": "spark.compare.v1", "config": c, "platform": platform.platform(),
                "python": sys.version, "tg": args.tg, "reps": args.reps, "blocks": args.blocks,
                "files": [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in dict.fromkeys(files)],
                "source": probe(["git", "rev-parse", "HEAD"]), "dirty": probe(["git", "status", "--short"]),
                "gpu": probe(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,power.limit,temperature.gpu", "--format=csv"]),
                "environment": {k: v for k, v in os.environ.items() if (k.startswith("SPARK_") or k in ("RAYON_NUM_THREADS", "CUDA_VISIBLE_DEVICES", "XDG_CACHE_HOME", "LOCALAPPDATA"))
                                and not CREDENTIAL.search(k)},
                "samples": [], "complete": False}
    error = None
    try:
        for number, item in enumerate(plan):
            arm = next(a for a in c["arms"] if a["name"] == item["arm"])
            case = next(x for x in c["cases"] if x["name"] == item["case"])
            stem = args.out / f"{number:03d}-{item['case']}-{item['arm']}"
            cmd = command(c, arm, case, stem.with_suffix(".json"), args.tg, args.reps)
            env = dict(os.environ)
            for key, value in arm.get("env", {}).items():
                if value is None:
                    env.pop(key, None)
                else:
                    env[key] = value
            print(f"{number + 1}/{len(plan)} {item['case']} {item['arm']} {'warm-up' if item['warmup'] else 'measured'}", flush=True)
            start = time.monotonic()
            sample = {**item, "command": cmd, "result_file": str(stem.with_suffix('.json'))}
            metadata["samples"].append(sample)
            with stem.with_suffix(".log").open("wb") as log:
                p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
            sample.update(exit_code=p.returncode, process_wall_s=time.monotonic() - start,
                          gpu_after=probe(["nvidia-smi", "--query-gpu=index,power.draw,power.limit,temperature.gpu", "--format=csv"]))
            if p.returncode:
                raise ValueError(f"benchmark failed; inspect {stem.with_suffix('.log')}")
            sample["record"] = validate_record(json.loads(stem.with_suffix(".json").read_text(encoding="utf-8")), case, args.tg, args.reps, c["expected_backend"], c["model"])
            (args.out / "results.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        for arm in c["arms"]:
            binary = arm["binary"]
            original = next(f["sha256"] for f in metadata["files"] if f["path"] == binary)
            if sha256(Path(binary)) != original:
                raise ValueError(f"binary changed during measurement: {binary}")
        metadata["complete"] = True
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired, KeyboardInterrupt) as e:
        error = str(e) or type(e).__name__
        metadata["error"] = error
    # Failed samples have no record; they remain in the raw manifest but never become measurements.
    rows = summarize(c, [s for s in metadata["samples"] if "record" in s])
    metadata["summary"] = rows
    (args.out / "results.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (args.out / "report.md").write_text(report(c, rows, metadata["complete"]), encoding="utf-8")
    print(f"Report: {args.out / 'report.md'}")
    if error:
        print(error, file=sys.stderr)
    return 1 if error else 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="new directory; existing results are never overwritten")
    p.add_argument("--blocks", type=positive, default=3, help="ABBA/BAAB blocks: default gives six measured invocations per arm per case")
    p.add_argument("--reps", type=positive, default=1, help="native in-process repetitions, including the first")
    p.add_argument("--tg", type=positive, default=256)
    p.add_argument("--timeout", type=positive, default=1800, help="seconds per invocation")
    p.add_argument("--dry-run", action="store_true", help="print commands without needing model/GPU or creating files")
    args = p.parse_args()
    args.out = args.out.resolve()
    try:
        return run(args)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
