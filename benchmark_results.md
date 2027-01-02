# Architect Quantizer benchmark results

Run 2026-12-31T19:52:24Z on Linux-7.3.4-x86_64-with-glibc2.35.

| | |
| :--- | :--- |
| Model | `HuggingFaceTB/SmolLM2-135M` |
| Tokens generated per run | 64 |
| CPU | AMD EPYC 9654 96-Core Processor (1 threads) |
| RAM | 1993 MB |
| GPU | none (torch.cuda.is_available() is False) |
| Packages | torch 2.14.1+cpu, transformers 5.20.2, bitsandbytes not installed, accelerate not installed |

| Mode | Device | Weights MB | Peak MB | tok/s | vs baseline |
| :--- | :--- | ---: | ---: | ---: | :--- |
| fp32 | cpu | 682.0 | 902.0 | 18.83 (18.8-19.1) | baseline |
| fp16 | cpu | 424.7 | 644.9 | 35.00 (34.7-35.3) | -28.5% peak memory, +85.8% speed |
| 4bit | - | - | - | - | unavailable: 4-bit NF4 requires an NVIDIA GPU with CUDA; this machine reports torch.cuda.is_available() == False (torch 2.14.1+cpu). Run with --mode fp16, bf16 or fp32 to measure an unquantized model instead. |

## Reproduce

```bash
/usr/bin/python3 benchmark.py --model HuggingFaceTB/SmolLM2-135M --tokens 64 --modes fp32,fp16,4bit --repeat 3
```

## What these numbers are

- Each configuration runs in its own fresh process, after a warm-up generation.
- With more than one repeat per configuration, throughput is the median run and the range
  shows the slowest and fastest; memory comes from the median run. A single run is not
  enough to read a small speed difference.
- Throughput is generated tokens divided by the wall time of the whole `generate()` call,
  so it includes prefill and time to first token. It is not a steady-state decode rate.
- CUDA memory is `torch.cuda.max_memory_allocated` summed over GPUs: weights plus
  activations plus the KV cache, as the allocator sees them.
- CPU memory is the process RSS delta against the reading taken before the model loaded,
  so it includes the tokenizer and a fixed couple of hundred MB of allocator overhead.
  That overhead shrinks the relative difference between two CPU configurations, and a CPU
  number cannot be compared with a CUDA number.
- These are measurements of this machine on this date. They are not a claim about other
  hardware, and they are not a claim about model quality: quantization changes the weights
  and this benchmark does not measure accuracy.
