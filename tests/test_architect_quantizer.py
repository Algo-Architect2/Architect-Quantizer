"""Tests for architect_quantizer.

The pure tests run without torch. The integration tests build a two-layer model
locally, so they need no network and no GPU; the 4-bit tests are skipped on a
machine that has a GPU, where that mode would actually run.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import architect_quantizer as aq  # noqa: E402


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


class PureHelperTests(unittest.TestCase):
    def test_modes_are_the_documented_set(self):
        self.assertEqual(set(aq.MODES), {"4bit", "fp16", "bf16", "fp32"})

    def test_peak_rss_is_a_positive_number(self):
        value = aq.peak_rss_mb()
        self.assertIsNotNone(value)
        self.assertGreater(value, 1.0)

    def test_current_rss_is_a_positive_number(self):
        value = aq.current_rss_mb()
        self.assertIsNotNone(value)
        self.assertGreater(value, 1.0)

    def test_torch_dtype_rejects_quantized_mode(self):
        if not torch_available():
            self.skipTest("torch is not installed")
        with self.assertRaises(ValueError):
            aq.torch_dtype_for("4bit")

    def test_dtype_keyword_prefers_current_name(self):
        keys = aq._dtype_kwarg_candidates()
        self.assertEqual(len(keys), 2)
        self.assertIn("dtype", keys)
        self.assertIn("torch_dtype", keys)

    def test_report_never_claims_a_saving(self):
        result = {
            "model": "tiny",
            "mode": "fp32",
            "device": "cpu",
            "dtype": "float32",
            "parameter_count": 1000,
            "load_seconds": 0.1,
            "weights_memory_mb": 1.0,
            "weights_memory_metric": "test",
            "bits_per_weight": 32.0,
            "peak_memory_mb": 2.0,
            "memory_metric": "test",
            "generated_tokens": 4,
            "elapsed_seconds": 1.0,
            "tokens_per_sec": 4.0,
            "greedy": True,
            "sample_output": "hello world",
        }
        report = aq.format_report(result)
        self.assertIn("4.00 tokens/sec", report)
        self.assertNotIn("65%", report)
        self.assertNotIn("%", report.split("Sample output")[0].replace("tokens/sec", ""))

    def test_report_marks_missing_memory_as_unavailable(self):
        result = {
            "model": "tiny",
            "mode": "fp32",
            "device": "cpu",
            "dtype": "float32",
            "parameter_count": 1000,
            "load_seconds": 0.1,
            "weights_memory_mb": None,
            "weights_memory_metric": "test",
            "bits_per_weight": None,
            "peak_memory_mb": None,
            "memory_metric": "test",
            "generated_tokens": 0,
            "elapsed_seconds": 0.0,
            "tokens_per_sec": 0.0,
            "greedy": True,
            "sample_output": "",
        }
        self.assertIn("unavailable on this platform", aq.format_report(result))


class QuantizationConfigTests(unittest.TestCase):
    def test_4bit_config_refuses_cpu_with_an_explanation(self):
        if cuda_available():
            self.skipTest("this machine has a GPU, so 4-bit is expected to work")
        with self.assertRaises(aq.UnsupportedConfig) as caught:
            aq.build_quantization_config()
        self.assertIn("CUDA", str(caught.exception))

    def test_4bit_config_asks_for_nf4_double_quantization(self):
        if not cuda_available():
            self.skipTest("needs CUDA")
        config = aq.build_quantization_config()
        self.assertTrue(config.load_in_4bit)
        self.assertEqual(config.bnb_4bit_quant_type, "nf4")
        self.assertTrue(config.bnb_4bit_use_double_quant)

    def test_unknown_mode_is_rejected(self):
        if not torch_available():
            self.skipTest("torch is not installed")
        with self.assertRaises(ValueError):
            aq.load_model("unused", "int2")


@unittest.skipUnless(torch_available(), "torch is not installed")
class TinyModelIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.helpers import build_tiny_model

        cls._directory = tempfile.TemporaryDirectory()
        cls.model_dir = str(build_tiny_model(Path(cls._directory.name) / "tiny"))

    @classmethod
    def tearDownClass(cls):
        cls._directory.cleanup()

    def test_run_measures_a_real_model(self):
        result = aq.run(self.model_dir, mode="fp32", prompt="hello world", max_new_tokens=4, warmup_tokens=1)
        self.assertTrue(result["available"])
        self.assertEqual(result["mode"], "fp32")
        self.assertGreater(result["parameter_count"], 0)
        self.assertGreaterEqual(result["generated_tokens"], 1)
        self.assertLessEqual(result["generated_tokens"], 4)
        self.assertGreater(result["elapsed_seconds"], 0.0)
        self.assertGreater(result["tokens_per_sec"], 0.0)
        self.assertIsNotNone(result["peak_memory_mb"])
        self.assertIsInstance(result["sample_output"], str)
        if cuda_available():
            self.assertGreater(result["bits_per_weight"], 4.0)
        else:
            # The CPU footprint metric includes the tokenizer and allocator
            # overhead, so no per-weight figure is derived from it.
            self.assertIsNone(result["bits_per_weight"])

    def test_json_round_trip(self):
        result = aq.run(self.model_dir, mode="fp32", prompt="hello", max_new_tokens=2, warmup_tokens=1)
        payload = json.dumps(result)
        self.assertEqual(json.loads(payload)["mode"], "fp32")

    def test_cli_writes_a_record_and_reports_unavailable_without_cuda(self):
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch) / "result.json"
            exit_code = aq.main(["--model", self.model_dir, "--mode", "fp32", "--tokens", "2", "--json-out", str(out)])
            self.assertEqual(exit_code, 0)
            record = json.loads(out.read_text())
            self.assertTrue(record["available"])

            if not cuda_available():
                quantized_out = Path(scratch) / "4bit.json"
                exit_code = aq.main(
                    ["--model", self.model_dir, "--mode", "4bit", "--tokens", "2", "--json-out", str(quantized_out)]
                )
                self.assertEqual(exit_code, aq.UNSUPPORTED_EXIT_CODE)
                record = json.loads(quantized_out.read_text())
                self.assertFalse(record["available"])
                self.assertIn("CUDA", record["error"])


if __name__ == "__main__":
    unittest.main()
