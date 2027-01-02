"""Tests for benchmark.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import benchmark  # noqa: E402


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


BASELINE = {"mode": "fp32", "available": True, "peak_memory_mb": 1000.0, "weights_memory_mb": 800.0, "tokens_per_sec": 10.0}
QUANTIZED = {"mode": "4bit", "available": True, "peak_memory_mb": 400.0, "weights_memory_mb": 250.0, "tokens_per_sec": 12.0}
UNAVAILABLE = {"mode": "4bit", "available": False, "error": "4-bit NF4 requires an NVIDIA GPU with CUDA", "exit_code": 3}


class DeltaTests(unittest.TestCase):
    def test_reduction_and_speed_change(self):
        change = benchmark.deltas(BASELINE, QUANTIZED)
        self.assertAlmostEqual(change["peak_memory_change_pct"], -60.0)
        self.assertAlmostEqual(change["weights_memory_change_pct"], -68.75)
        self.assertAlmostEqual(change["throughput_change_pct"], 20.0)

    def test_missing_candidate_yields_none_not_zero(self):
        change = benchmark.deltas(BASELINE, UNAVAILABLE)
        self.assertIsNone(change["peak_memory_change_pct"])
        self.assertIsNone(change["throughput_change_pct"])

    def test_zero_baseline_does_not_divide(self):
        change = benchmark.deltas({**BASELINE, "tokens_per_sec": 0.0}, QUANTIZED)
        self.assertIsNone(change["throughput_change_pct"])


class AggregateTests(unittest.TestCase):
    def test_median_run_and_spread(self):
        runs = [
            {**BASELINE, "tokens_per_sec": 9.0, "peak_memory_mb": 990.0},
            {**BASELINE, "tokens_per_sec": 11.0, "peak_memory_mb": 1000.0},
            {**BASELINE, "tokens_per_sec": 10.0, "peak_memory_mb": 995.0},
        ]
        record = benchmark.aggregate_runs(runs)
        self.assertEqual(record["repeats"], 3)
        self.assertAlmostEqual(record["tokens_per_sec"], 10.0)
        self.assertAlmostEqual(record["tokens_per_sec_min"], 9.0)
        self.assertAlmostEqual(record["tokens_per_sec_max"], 11.0)
        self.assertAlmostEqual(record["peak_memory_mb"], 995.0)

    def test_unavailable_runs_stay_unavailable(self):
        record = benchmark.aggregate_runs([UNAVAILABLE, dict(UNAVAILABLE)])
        self.assertFalse(record["available"])
        self.assertEqual(record["repeats"], 2)

    def test_single_run_has_no_spread_cell(self):
        record = benchmark.aggregate_runs([BASELINE])
        self.assertEqual(benchmark._throughput_cell(record), "10.00")


class RenderingTests(unittest.TestCase):
    def test_table_marks_unavailable_configurations(self):
        table = benchmark.render_table([BASELINE, UNAVAILABLE], BASELINE)
        self.assertIn("baseline", table)
        self.assertIn("unavailable", table)
        self.assertIn("CUDA", table)

    def test_markdown_records_hardware_and_the_caveat(self):
        environment = {
            "timestamp_utc": "2026-01-01T00:00:00Z",
            "platform": "test-platform",
            "python": "3.10.0",
            "cpu": "test-cpu",
            "cpu_count": 2,
            "ram_total_mb": 2048.0,
            "packages": {"torch": "2.0.0", "transformers": "4.40.0", "bitsandbytes": None, "accelerate": None},
            "gpu": {"available": False, "reason": "no CUDA"},
        }
        markdown = benchmark.render_markdown(
            [BASELINE, UNAVAILABLE], environment, BASELINE, "python benchmark.py", "tiny", 8
        )
        self.assertIn("test-cpu", markdown)
        self.assertIn("unavailable", markdown)
        self.assertIn("does not measure accuracy", markdown)
        self.assertIn("python benchmark.py", markdown)

    def test_baseline_choice_follows_the_gpu(self):
        self.assertEqual(benchmark.baseline_mode_for({"gpu": {"available": True}}), "fp16")
        self.assertEqual(benchmark.baseline_mode_for({"gpu": {"available": False}}), "fp32")


@unittest.skipUnless(torch_available(), "torch is not installed")
class EndToEndTests(unittest.TestCase):
    def test_benchmark_runs_and_writes_both_artifacts(self):
        from tests.helpers import build_tiny_model

        with tempfile.TemporaryDirectory() as scratch:
            model_dir = build_tiny_model(Path(scratch) / "tiny")
            output_dir = Path(scratch) / "out"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "benchmark.py"),
                    "--model",
                    str(model_dir),
                    "--modes",
                    "fp32",
                    "--tokens",
                    "3",
                    "--warmup-tokens",
                    "1",
                    "--output-dir",
                    str(output_dir),
                ],
                capture_output=True,
                text=True,
                cwd=str(ROOT),
            )
            self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
            payload = json.loads((output_dir / "benchmark_results.json").read_text())
            self.assertEqual(payload["baseline_mode"], "fp32")
            measured = [record for record in payload["results"] if record["available"]]
            self.assertEqual(len(measured), 1)
            self.assertGreater(measured[0]["tokens_per_sec"], 0.0)
            markdown = (output_dir / "benchmark_results.md").read_text()
            self.assertIn("Architect Quantizer benchmark results", markdown)


if __name__ == "__main__":
    unittest.main()
