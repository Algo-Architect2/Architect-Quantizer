"""Architect Quantizer: load a Hugging Face causal LM in 4-bit NF4 and measure it.

The quantization is bitsandbytes' NF4 implementation, reached through
transformers' BitsAndBytesConfig. This module is the thin CLI around it, plus
measurement that reports only what it observed on the machine it ran on:
model weight footprint, peak memory during generation, and generation
throughput.

A configuration the machine cannot run is reported as unavailable, with the
reason, never as a zero.

4-bit NF4 needs an NVIDIA GPU with CUDA. Without one the supported modes are
fp32, fp16 and bf16, and none of those is quantized.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from typing import Any, Dict, Optional

DEFAULT_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DEFAULT_PROMPT = "Explain the importance of efficient AI infrastructure in two sentences."
MODES = ("4bit", "fp16", "bf16", "fp32")
UNSUPPORTED_EXIT_CODE = 3


class UnsupportedConfig(RuntimeError):
    """The requested mode cannot run on this machine."""


def _torch():
    """Import torch lazily so pure helpers and --help work without it."""
    import torch

    return torch


# --------------------------------------------------------------------------
# Memory measurement
# --------------------------------------------------------------------------


def peak_rss_mb() -> Optional[float]:
    """Peak resident set size of this process in MB, or None if unavailable."""
    try:
        import resource
    except ImportError:  # pragma: no cover - not reachable on Linux/macOS
        return None
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024.0 ** 2 if sys.platform == "darwin" else 1024.0
    return usage / divisor


def current_rss_mb() -> Optional[float]:
    """Current resident set size of this process in MB, or None if unavailable."""
    try:
        with open("/proc/self/statm", "r", encoding="ascii") as handle:
            resident_pages = int(handle.read().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 ** 2)
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def _cuda_memory_mb(torch, peak: bool) -> Optional[float]:
    """Allocated (or peak allocated) memory summed over every visible GPU."""
    if not torch.cuda.is_available():
        return None
    total = 0.0
    for index in range(torch.cuda.device_count()):
        if peak:
            total += torch.cuda.max_memory_allocated(index)
        else:
            total += torch.cuda.memory_allocated(index)
    return total / (1024.0 ** 2)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def detect_device() -> str:
    torch = _torch()
    return "cuda" if torch.cuda.is_available() else "cpu"


def torch_dtype_for(mode: str):
    torch = _torch()
    mapping = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    if mode not in mapping:
        raise ValueError(f"{mode!r} is not a floating point mode; choose from {sorted(mapping)}")
    return mapping[mode]


def _dtype_kwarg_candidates():
    """transformers renamed torch_dtype to dtype in 4.56; accept whichever is present."""
    try:
        import transformers

        parts = transformers.__version__.split(".")
        version = (int(parts[0]), int(parts[1]))
    except (ImportError, ValueError, IndexError):  # pragma: no cover - defensive
        version = (5, 0)
    if version >= (4, 56):
        return ("dtype", "torch_dtype")
    return ("torch_dtype", "dtype")


def build_quantization_config():
    """The NF4 double-quantization configuration, or an error explaining why not."""
    torch = _torch()
    if not torch.cuda.is_available():
        raise UnsupportedConfig(
            "4-bit NF4 requires an NVIDIA GPU with CUDA; this machine reports "
            f"torch.cuda.is_available() == False (torch {torch.__version__}). "
            "Run with --mode fp16, bf16 or fp32 to measure an unquantized model instead."
        )
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )


def load_model(model_id: str, mode: str, device: Optional[str] = None):
    """Load a model and its tokenizer in the requested mode."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
    torch = _torch()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or detect_device()

    if mode == "4bit":
        quant_config = build_quantization_config()
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=quant_config,
            device_map="auto",
        )
    else:
        dtype = torch_dtype_for(mode)
        last_error: Optional[Exception] = None
        model = None
        for key in _dtype_kwarg_candidates():
            try:
                model = AutoModelForCausalLM.from_pretrained(model_id, **{key: dtype})
            except TypeError as error:  # kwarg not accepted by this transformers
                last_error = error
                continue
            if next(model.parameters()).dtype == dtype:
                break
            # The kwarg was accepted but ignored; retry with the other spelling.
            del model
            model = None
            last_error = RuntimeError(f"{key}= was accepted but the model did not load as {dtype}")
        if model is None:
            raise RuntimeError(f"could not load {model_id} as {dtype}: {last_error}")
        model.to(device)
        model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------


def measure(
    model,
    tokenizer,
    prompt: str = DEFAULT_PROMPT,
    max_new_tokens: int = 60,
    warmup_tokens: int = 5,
    greedy: bool = True,
    seed: Optional[int] = None,
    rss_baseline_mb: Optional[float] = None,
) -> Dict[str, Any]:
    """Time generation and record peak memory for an already-loaded model.

    Throughput is generated tokens divided by wall time for the whole generate
    call, so it includes prefill and time to first token. Memory on CUDA is
    torch's own allocator counter, summed over GPUs. On CPU it is the process
    RSS delta against rss_baseline_mb, which is measured before the model loads.
    """
    torch = _torch()
    device = next(model.parameters()).device
    encoded = {key: value.to(device) for key, value in tokenizer(prompt, return_tensors="pt").items()}
    prompt_tokens = int(encoded["input_ids"].shape[-1])
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    with torch.no_grad():
        model.generate(**encoded, max_new_tokens=warmup_tokens, do_sample=False, pad_token_id=pad_id)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    if seed is not None:
        torch.manual_seed(seed)
    generate_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": not greedy,
        "pad_token_id": pad_id,
    }
    if not greedy:
        generate_kwargs["temperature"] = 0.7

    started = time.perf_counter()
    with torch.no_grad():
        output = model.generate(**encoded, **generate_kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    if torch.cuda.is_available():
        peak_mb = _cuda_memory_mb(torch, peak=True)
        memory_metric = "cuda.max_memory_allocated (sum over GPUs)"
    else:
        peak_mb = peak_rss_mb()
        memory_metric = "process peak RSS"
        if peak_mb is not None and rss_baseline_mb is not None:
            peak_mb = peak_mb - rss_baseline_mb
            memory_metric = "process peak RSS delta vs. before model load"

    generated_tokens = int(output.shape[-1]) - prompt_tokens
    return {
        "elapsed_seconds": elapsed,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "tokens_per_sec": (generated_tokens / elapsed) if elapsed > 0 else 0.0,
        "peak_memory_mb": peak_mb,
        "memory_metric": memory_metric,
        "greedy": greedy,
        "sample_output": tokenizer.decode(output[0], skip_special_tokens=True),
    }


def run(
    model_id: str = DEFAULT_MODEL,
    mode: str = "4bit",
    prompt: str = DEFAULT_PROMPT,
    max_new_tokens: int = 60,
    warmup_tokens: int = 5,
    greedy: bool = True,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Load, measure, and return a JSON-serializable record for one configuration."""
    torch = _torch()
    import transformers

    rss_before = current_rss_mb()
    load_started = time.perf_counter()
    model, tokenizer = load_model(model_id, mode)
    load_seconds = time.perf_counter() - load_started

    parameter_count = int(sum(p.numel() for p in model.parameters()))
    weights_mb = _cuda_memory_mb(torch, peak=False)
    memory_metric_weights = "cuda.memory_allocated after load (sum over GPUs)"
    if weights_mb is None:
        rss_after = current_rss_mb()
        if rss_before is not None and rss_after is not None:
            weights_mb = rss_after - rss_before
        memory_metric_weights = "process RSS delta from load"

    metrics = measure(
        model,
        tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        warmup_tokens=warmup_tokens,
        greedy=greedy,
        seed=seed,
        rss_baseline_mb=rss_before,
    )

    # Footprint per parameter is only meaningful when the allocator counter sees
    # the weights and nothing else. On CPU the RSS delta also carries the
    # tokenizer and a couple of hundred MB of allocator overhead, so it is left
    # empty rather than reported as a number that is quietly wrong.
    bits_per_weight = None
    if weights_mb and parameter_count and memory_metric_weights.startswith("cuda"):
        bits_per_weight = weights_mb * 1024 * 1024 * 8 / parameter_count

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    result = {
        "available": True,
        "model": model_id,
        "mode": mode,
        "device": str(next(model.parameters()).device),
        "dtype": str(next(model.parameters()).dtype).replace("torch.", ""),
        "parameter_count": parameter_count,
        "load_seconds": load_seconds,
        "weights_memory_mb": weights_mb,
        "weights_memory_metric": memory_metric_weights,
        "bits_per_weight": bits_per_weight,
        "gpu": gpu,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "platform": platform.platform(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    result.update(metrics)
    return result


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Architect Quantizer: load a Hugging Face causal LM in 4-bit NF4 "
            "and measure its memory footprint and generation speed."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model id or local path")
    parser.add_argument("--mode", choices=MODES, default="4bit", help="4bit needs CUDA; the rest run anywhere")
    parser.add_argument("--tokens", type=int, default=60, help="new tokens to generate while timing")
    parser.add_argument("--warmup-tokens", type=int, default=5, help="new tokens in the untimed warm-up run")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="prompt used for the timed run")
    parser.add_argument("--seed", type=int, default=None, help="torch seed; greedy decoding is already deterministic")
    parser.add_argument("--sample", action="store_true", help="sample instead of greedy decoding (not reproducible)")
    parser.add_argument("--json-out", default=None, help="write the full result record to this path")
    return parser


def format_report(result: Dict[str, Any]) -> str:
    lines = [
        "=" * 62,
        "   ARCHITECT QUANTIZER :: MEASUREMENT REPORT",
        "=" * 62,
        f"Model            : {result['model']}",
        f"Mode             : {result['mode']}",
        f"Device / dtype   : {result['device']} / {result['dtype']}",
        f"Parameters       : {result['parameter_count']:,}",
        f"Load time        : {result['load_seconds']:.2f} s",
    ]
    if result["weights_memory_mb"] is not None:
        lines.append(f"Weights          : {result['weights_memory_mb']:.1f} MB  ({result['weights_memory_metric']})")
    if result.get("bits_per_weight"):
        lines.append(f"Bits per weight  : {result['bits_per_weight']:.2f} (measured footprint / parameter count)")
    if result["peak_memory_mb"] is not None:
        lines.append(f"Peak memory      : {result['peak_memory_mb']:.1f} MB  ({result['memory_metric']})")
    else:
        lines.append("Peak memory      : unavailable on this platform")
    lines += [
        f"Generation       : {result['generated_tokens']} tokens in {result['elapsed_seconds']:.2f} s "
        f"= {result['tokens_per_sec']:.2f} tokens/sec",
        f"Decoding         : {'greedy' if result['greedy'] else 'sampled (temperature 0.7)'}",
        "-" * 62,
        f"Sample output:\n{result['sample_output']}",
        "=" * 62,
        "Throughput is generated tokens over the whole generate() call, so it includes",
        "prefill. One run on one machine; compare configurations measured the same way.",
    ]
    return "\n".join(lines)


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run(
            model_id=args.model,
            mode=args.mode,
            prompt=args.prompt,
            max_new_tokens=args.tokens,
            warmup_tokens=args.warmup_tokens,
            greedy=not args.sample,
            seed=args.seed,
        )
    except UnsupportedConfig as error:
        message = f"[unavailable] mode={args.mode} model={args.model}: {error}"
        print(message, file=sys.stderr)
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as handle:
                json.dump({"available": False, "mode": args.mode, "model": args.model, "error": str(error)}, handle, indent=2)
        return UNSUPPORTED_EXIT_CODE

    print(format_report(result))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
