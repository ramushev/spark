"""CPU-only orchestration checks; no model, CUDA or external Python packages."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("bench_compare", Path(__file__).resolve().parents[1] / "benchmarks/bench_compare.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def record(rate=20.0, backend="cuda"):
    return {"schema": "spark.bench.v1", "tg": 256, "reps": 1, "backend": backend,
            "results": [{"pp": 512, "prefill_tok_s": {"mean": 100, "min": 100, "max": 100},
                         "decode_tok_s": {"mean": rate, "min": rate, "max": rate}}]}


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name in ("model.gguf", "baseline", "candidate", "prompt.txt"):
            (self.root / name).write_text("fixture", encoding="utf-8")
        self.config = {"model": str(self.root / "model.gguf"), "expected_backend": "cuda", "args": [],
                       "arms": [{"name": name, "binary": str(self.root / name)} for name in ("baseline", "candidate")],
                       "cases": [{"name": "prose", "pp": 512, "prompt": str(self.root / "prompt.txt")}]}
        self.path = self.root / "config.json"
        self.path.write_text(json.dumps(self.config))
        self.args = types.SimpleNamespace(config=self.path, out=self.root / "out", blocks=3,
                                          reps=1, tg=256, timeout=20, dry_run=False)

    def test_order_balances_each_block(self):
        self.assertEqual(bench.schedule(2), [0, 1, 1, 0, 1, 0, 0, 1])
        self.assertEqual(bench.schedule(3).count(0), 6)
        self.assertEqual(bench.schedule(3).count(1), 6)

    def test_fallback_and_invalid_measurements_rejected(self):
        for bad in (record(backend="cpu"), record(float("nan")), record(0), record(-2)):
            with self.subTest(record=bad), self.assertRaises(ValueError):
                bench.validate_record(bad, {"pp": 512}, 256, 1, "cuda")
        bad = record()
        bad["results"][0]["pp"] = 4096
        with self.assertRaises(ValueError):
            bench.validate_record(bad, {"pp": 512}, 256, 1, "cuda")

    def test_warmups_do_not_change_reported_gain(self):
        samples = [{"arm": name, "case": "prose", "warmup": warm, "record": record(rate)}
                   for name, warm, rate in [("baseline", True, 1000), ("candidate", True, 1),
                                            ("baseline", False, 20), ("candidate", False, 25)]]
        rows = bench.summarize(self.config, samples)
        self.assertEqual(rows[0]["change_pct"]["decode_tok_s"], 25)
        self.assertEqual(rows[0]["arms"]["baseline"]["invocations"], 1)

    def test_shards_are_all_hashed(self):
        paths = bench.model_files("/models/model-00001-of-00003.gguf")
        self.assertEqual([p.name for p in paths], [f"model-{i:05d}-of-00003.gguf" for i in (1, 2, 3)])

    def test_reserved_args_rejected(self):
        for value in ("--pp", "--pp=32", "--json-out=stale.json"):
            config = copy.deepcopy(self.config)
            config["arms"][1]["args"] = [value]
            self.path.write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                bench.load_config(self.path)

    def fake_run(self, cmd, **kwargs):
        rate = 20 if Path(cmd[0]).name == "baseline" else 25
        dest = Path(cmd[cmd.index("--json-out") + 1])
        data = record(rate)
        data["model"] = {"path": cmd[cmd.index("--model") + 1]}
        dest.write_text(json.dumps(data))
        kwargs["stdout"].write(b"fake engine result\n")
        return subprocess.CompletedProcess(cmd, 0)

    def test_runner_keeps_raw_results_and_refuses_overwrite(self):
        with patch.object(bench.platform, "platform", return_value="test-host"), patch.object(bench, "probe", return_value={}), patch.object(bench.subprocess, "run", side_effect=self.fake_run):
            self.assertEqual(bench.run(self.args), 0)
            data = json.loads((self.args.out / "results.json").read_text())
            self.assertTrue(data["complete"])
            self.assertEqual(len(data["samples"]), 14)  # two warmups plus six measurements per arm
            self.assertEqual(data["summary"][0]["change_pct"]["decode_tok_s"], 25)
            self.assertEqual(len(list(self.args.out.glob("*.log"))), 14)
            with self.assertRaises(FileExistsError):
                bench.run(self.args)

    def test_failure_is_retained_without_claiming_success(self):
        with patch.object(bench.platform, "platform", return_value="test-host"), patch.object(bench, "probe", return_value={}), patch.object(bench.subprocess, "run", return_value=subprocess.CompletedProcess([], 7)):
            self.assertEqual(bench.run(self.args), 1)
        data = json.loads((self.args.out / "results.json").read_text())
        self.assertFalse(data["complete"])
        self.assertEqual(data["samples"][0]["exit_code"], 7)
        self.assertIn("INCOMPLETE", (self.args.out / "report.md").read_text())

    def test_token_count_tuning_is_retained_but_credentials_rejected(self):
        self.config["arms"][0]["env"] = {"SPARK_DS_KV_TOKENS": "8192"}
        self.path.write_text(json.dumps(self.config))
        self.assertEqual(bench.load_config(self.path)["arms"][0]["env"]["SPARK_DS_KV_TOKENS"], "8192")
        self.config["arms"][0]["env"] = {"SPARK_API_KEY": "unused"}
        self.path.write_text(json.dumps(self.config))
        with self.assertRaises(ValueError):
            bench.load_config(self.path)


if __name__ == "__main__":
    unittest.main()
