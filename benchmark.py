"""Reproducible memory and speed benchmark for Architect Quantizer.

Every configuration runs in its own subprocess, so the peak memory of one run
cannot hide inside the allocator of the next. A configuration this machine
cannot run is reported as unavailable with the reason, never as a zero, and
the script exits non-zero only when something actually failed.

    python benchmark.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --tokens 64

Writes benchmark_results.json and benchmark_results.md next to this file.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

BASELINE_MODES = ("fp16", "bf16", "fp32")
QUANTIZED_MODES = ("4bit",)
UNSUPPORTED_EXIT_CODE = 3


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------


def _cpu_model() -> Optional[str]:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _total_ram_mb() -> Optional[float]:
    try:
        with open("/proc/meminfo", "r", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError):
        pass
    return None


def _package_versions() -> Dict[str, Optional[str]]:
    from importlib import metadata

    versions: Dict[str, Optional[str]] = {}
    for name in ("torch", "transformers", "bitsandbytes", "accelerate"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


_GPU_PROBE = """
import json
import torch
if not torch.cuda.is_available():
    print(json.dumps({"available": False, "reason": "torch.cuda.is_available() is False"}))
else:
    devices = [
        {
            "index": index,
            "name": torch.cuda.get_device_name(index),
            "total_memory_mb": torch.cuda.get_device_properties(index).total_memory / (1024.0 ** 2),
        }
        for index in range(torch.cuda.device_count())
    ]
    print(json.dumps({"available": True, "devices": devices, "cuda": torch.version.cuda}))
"""


def _gpu_info(python: str) -> Dict[str, Any]:
    """Ask a throwaway interpreter about the GPU, so this process never holds torch."""
    try:
        completed = subprocess.run([python, "-c", _GPU_PROBE], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError) as error:
        return {"available": False, "reason": f"could not run the torch probe: {error}"}
    if completed.returncode != 0:
        reason = (completed.stderr.strip() or "the torch probe failed").splitlines()[-1]
        return {"available": False, "reason": reason[:300]}
    try:
        return json.loads(completed.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"available": False, "reason": "unreadable torch probe output"}


def collect_environment(python: str) -> Dict[str, Any]:
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram_total_mb": _total_ram_mb(),
        "packages": _package_versions(),
        "gpu": _gpu_info(python),
    }


def baseline_mode_for(environment: Dict[str, Any]) -> str:
    """fp16 when there is a GPU to hold it, fp32 otherwise."""
    return "fp16" if environment.get("gpu", {}).get("available") else "fp32"


# --------------------------------------------------------------------------
# Running one configuration
# --------------------------------------------------------------------------


def run_config(
    python: str,
    script: Path,
    model: str,
    mode: str,
    tokens: int,
    warmup_tokens: int,
    prompt: Optional[str],
    workdir: Path,
    result_dir: Path,
) -> Dict[str, Any]:
    """Run one configuration in its own process and return its result record."""
    result_path = result_dir / f"{mode}.json"
    result_path.unlink(missing_ok=True)
    command = [
        python,
        str(script),
        "--model",
        model,
        "--mode",
        mode,
        "--tokens",
        str(tokens),
        "--warmup-tokens",
        str(warmup_tokens),
        "--json-out",
        str(result_path),
    ]
    if prompt:
        command += ["--prompt", prompt]

    completed = subprocess.run(command, capture_output=True, text=True, cwd=str(workdir))
    record: Dict[str, Any] = {"mode": mode, "available": False}
    if result_path.exists():
        record = json.loads(result_path.read_text(encoding="utf-8"))
    record["exit_code"] = completed.returncode
    record.setdefault("mode", mode)
    record.setdefault("available", False)
    if completed.returncode not in (0, UNSUPPORTED_EXIT_CODE) and not record.get("error"):
        record["error"] = (completed.stderr.strip() or f"exited with {completed.returncode}")[-800:]
    if completed.returncode == UNSUPPORTED_EXIT_CODE and not record.get("error"):
        record["error"] = completed.stderr.strip()[-800:]
    return record


def aggregate_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collapse repeated runs of one mode into a single record.

    Throughput is the median run, because a single generate() call on a shared
    machine varies by several percent. Memory comes from that same median run
    and the spread of throughput is kept so the reader can see the noise.
    """
    if not runs:
        raise ValueError("no runs to aggregate")
    available = [record for record in runs if record.get("available")]
    if not available:
        record = dict(runs[0])
        record["repeats"] = len(runs)
        return record
    available.sort(key=lambda record: record["tokens_per_sec"])
    record = dict(available[len(available) // 2])
    record["repeats"] = len(runs)
    record["tokens_per_sec_min"] = available[0]["tokens_per_sec"]
    record["tokens_per_sec_max"] = available[-1]["tokens_per_sec"]
    return record


# --------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------


def _percent_change(baseline: Optional[float], candidate: Optional[float]) -> Optional[float]:
    if baseline is None or candidate is None or baseline == 0:
        return None
    return (candidate / baseline - 1.0) * 100.0


def deltas(baseline: Dict[str, Any], candidate: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Change from baseline to candidate, as percentages. Negative memory change is a saving."""
    if not baseline.get("available") or not candidate.get("available"):
        return {
            "peak_memory_change_pct": None,
            "weights_memory_change_pct": None,
            "throughput_change_pct": None,
        }
    return {
        "peak_memory_change_pct": _percent_change(baseline.get("peak_memory_mb"), candidate.get("peak_memory_mb")),
        "weights_memory_change_pct": _percent_change(
            baseline.get("weights_memory_mb"), candidate.get("weights_memory_mb")
        ),
        "throughput_change_pct": _percent_change(baseline.get("tokens_per_sec"), candidate.get("tokens_per_sec")),
    }


def _fmt(value: Optional[float], suffix: str = "", digits: int = 1) -> str:
    return f"{value:.{digits}f}{suffix}" if isinstance(value, (int, float)) else "n/a"


def _signed(value: Optional[float], suffix: str = "%") -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"{value:+.1f}{suffix}"


def _throughput_cell(record: Dict[str, Any]) -> str:
    median = record.get("tokens_per_sec")
    if median is None:
        return "n/a"
    low, high = record.get("tokens_per_sec_min"), record.get("tokens_per_sec_max")
    if record.get("repeats", 1) > 1 and low is not None and high is not None:
        return f"{median:.2f} ({low:.1f}-{high:.1f})"
    return f"{median:.2f}"


def render_table(records: List[Dict[str, Any]], baseline: Optional[Dict[str, Any]]) -> str:
    header = ("Mode", "Device", "Weights MB", "Peak MB", "tok/s", "vs baseline")
    rows = [header]
    for record in records:
        mode = str(record.get("mode", "?"))
        if record.get("available"):
            change = deltas(baseline, record) if baseline else {}
            if baseline is record or change.get("throughput_change_pct") is None and record is baseline:
                comparison = "baseline"
            else:
                comparison = (
                    f"{_signed(change.get('peak_memory_change_pct'))} mem, "
                    f"{_signed(change.get('throughput_change_pct'))} speed"
                )
            rows.append(
                (
                    mode,
                    str(record.get("device", "?")),
                    _fmt(record.get("weights_memory_mb")),
                    _fmt(record.get("peak_memory_mb")),
                    _throughput_cell(record),
                    comparison,
                )
            )
        else:
            reason = str(record.get("error", "unavailable")).split("\n")[0]
            rows.append((mode, "-", "-", "-", "-", f"unavailable: {reason[:60]}"))

    widths = [max(len(str(row[i])) for row in rows) for i in range(len(header))]
    lines = []
    for position, row in enumerate(rows):
        lines.append("  ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row)))
        if position == 0:
            lines.append("  ".join("-" * width for width in widths))
    return "\n".join(lines)


def render_markdown(
    records: List[Dict[str, Any]],
    environment: Dict[str, Any],
    baseline: Optional[Dict[str, Any]],
    command: str,
    model: str,
    tokens: int,
) -> str:
    gpu = environment.get("gpu", {})
    if gpu.get("available"):
        gpu_line = ", ".join(f"{device['name']} ({device['total_memory_mb']:.0f} MB)" for device in gpu["devices"])
        gpu_line += f"; CUDA {gpu.get('cuda')}"
    else:
        gpu_line = f"none ({gpu.get('reason', 'unknown')})"

    lines = [
        "# Architect Quantizer benchmark results",
        "",
        f"Run {environment['timestamp_utc']} on {environment['platform']}.",
        "",
        "| | |",
        "| :--- | :--- |",
        f"| Model | `{model}` |",
        f"| Tokens generated per run | {tokens} |",
        f"| CPU | {environment.get('cpu')} ({environment.get('cpu_count')} threads) |",
        f"| RAM | {_fmt(environment.get('ram_total_mb'), ' MB', 0)} |",
        f"| GPU | {gpu_line} |",
        "| Packages | "
        + ", ".join(f"{name} {version or 'not installed'}" for name, version in environment["packages"].items())
        + " |",
        "",
        "| Mode | Device | Weights MB | Peak MB | tok/s | vs baseline |",
        "| :--- | :--- | ---: | ---: | ---: | :--- |",
    ]
    for record in records:
        mode = str(record.get("mode", "?"))
        if record.get("available"):
            change = deltas(baseline, record) if baseline else {}
            comparison = "baseline" if record is baseline else (
                f"{_signed(change.get('peak_memory_change_pct'))} peak memory, "
                f"{_signed(change.get('throughput_change_pct'))} speed"
            )
            lines.append(
                f"| {mode} | {record.get('device', '?')} | {_fmt(record.get('weights_memory_mb'))} | "
                f"{_fmt(record.get('peak_memory_mb'))} | {_throughput_cell(record)} | "
                f"{comparison} |"
            )
        else:
            reason = str(record.get("error", "unavailable")).replace("|", "/").split("\n")[0]
            lines.append(f"| {mode} | - | - | - | - | unavailable: {reason} |")

    lines += [
        "",
        "## Reproduce",
        "",
        "```bash",
        command,
        "```",
        "",
        "## What these numbers are",
        "",
        "- Each configuration runs in its own fresh process, after a warm-up generation.",
        "- With more than one repeat per configuration, throughput is the median run and the range",
        "  shows the slowest and fastest; memory comes from the median run. A single run is not",
        "  enough to read a small speed difference.",
        "- Throughput is generated tokens divided by the wall time of the whole `generate()` call,",
        "  so it includes prefill and time to first token. It is not a steady-state decode rate.",
        "- CUDA memory is `torch.cuda.max_memory_allocated` summed over GPUs: weights plus",
        "  activations plus the KV cache, as the allocator sees them.",
        "- CPU memory is the process RSS delta against the reading taken before the model loaded,",
        "  so it includes the tokenizer and a fixed couple of hundred MB of allocator overhead.",
        "  That overhead shrinks the relative difference between two CPU configurations, and a CPU",
        "  number cannot be compared with a CUDA number.",
        "- These are measurements of this machine on this date. They are not a claim about other",
        "  hardware, and they are not a claim about model quality: quantization changes the weights",
        "  and this benchmark does not measure accuracy.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark Architect Quantizer configurations in isolated processes.")
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0", help="Hugging Face model id or local path")
    parser.add_argument(
        "--modes",
        default="auto",
        help="comma separated modes, or 'auto' for a baseline plus 4bit",
    )
    parser.add_argument("--tokens", type=int, default=64, help="new tokens per timed run")
    parser.add_argument("--warmup-tokens", type=int, default=5, help="new tokens per untimed warm-up run")
    parser.add_argument("--prompt", default=None, help="override the prompt used for timing")
    parser.add_argument("--output-dir", default=None, help="where to write benchmark_results.json/.md")
    parser.add_argument("--python", default=sys.executable, help="interpreter used for the subprocess runs")
    parser.add_argument("--repeat", type=int, default=1, help="runs per configuration; throughput is reported as the median")
    parser.add_argument("--strict", action="store_true", help="exit non-zero if any configuration is unavailable")
    return parser


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(__file__).resolve().parent
    script = root / "architect_quantizer.py"
    output_dir = Path(args.output_dir).resolve() if args.output_dir else root

    environment = collect_environment(args.python)
    baseline_mode = baseline_mode_for(environment)
    if args.modes.strip() == "auto":
        modes = [baseline_mode]
        modes += [mode for mode in QUANTIZED_MODES if mode not in modes]
    else:
        modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
        unknown = [mode for mode in modes if mode not in BASELINE_MODES + QUANTIZED_MODES]
        if unknown:
            print(f"unknown mode(s): {', '.join(unknown)}; choose from {', '.join(BASELINE_MODES + QUANTIZED_MODES)}", file=sys.stderr)
            return 2

    print(f"model    : {args.model}")
    print(f"modes    : {', '.join(modes)}")
    print(f"baseline : {baseline_mode}")
    print(f"gpu      : {environment['gpu']}")
    print()

    records: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as scratch:
        result_dir = Path(scratch)
        for mode in modes:
            runs = []
            for attempt in range(max(1, args.repeat)):
                print(f"[*] running mode={mode} ({attempt + 1}/{max(1, args.repeat)}) ...", file=sys.stderr, flush=True)
                runs.append(
                    run_config(
                        python=args.python,
                        script=script,
                        model=args.model,
                        mode=mode,
                        tokens=args.tokens,
                        warmup_tokens=args.warmup_tokens,
                        prompt=args.prompt,
                        workdir=root,
                        result_dir=result_dir,
                    )
                )
            records.append(aggregate_runs(runs))

    baseline = next((record for record in records if record.get("mode") == baseline_mode and record.get("available")), None)
    if baseline is None:
        baseline = next((record for record in records if record.get("available")), None)

    for record in records:
        if record is baseline:
            continue
        record["deltas"] = deltas(baseline, record) if baseline else {}

    print(render_table(records, baseline))
    print()

    command = (
        f"{args.python} benchmark.py --model {args.model} --tokens {args.tokens} "
        f"--modes {','.join(modes)} --repeat {max(1, args.repeat)}"
    )
    payload = {
        "environment": environment,
        "model": args.model,
        "tokens": args.tokens,
        "baseline_mode": baseline_mode,
        "command": command,
        "results": records,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "benchmark_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (output_dir / "benchmark_results.md").write_text(
        render_markdown(records, environment, baseline, command, args.model, args.tokens), encoding="utf-8"
    )
    print(f"wrote {output_dir / 'benchmark_results.json'}")
    print(f"wrote {output_dir / 'benchmark_results.md'}")

    measured = [record for record in records if record.get("available")]
    failed = [record for record in records if record.get("exit_code") not in (0, UNSUPPORTED_EXIT_CODE)]
    unavailable = [record for record in records if not record.get("available")]
    if not measured or failed:
        return 1
    if args.strict and unavailable:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
