# Architect Quantizer

Loads a Hugging Face causal language model in 4-bit NF4 and measures what that
actually costs and buys on the machine it runs on: weight footprint, peak memory
during generation, and generation throughput.

Built by [@Algo_Architect2](https://github.com/Algo-Architect2).

## What this is, and what it is not

The quantization is [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)'s
NF4 implementation, configured through transformers' `BitsAndBytesConfig`. This
repository is the small CLI around it plus a measurement harness. It does not
implement quantization, and the memory savings are not this project's invention.

What it does add:

- One command to load any Hugging Face causal LM in 4-bit NF4 with double quantization.
- Measurement of what actually happened: weight footprint, peak memory during
  generation and tokens per second, in the terms the machine reports.
- A benchmark that runs a baseline and the quantized model in separate processes and
  reports the difference instead of asserting it.
- An honest failure: when the hardware cannot run a configuration it says so and exits
  with a distinct code, rather than printing a zero.

## About the 65% figure

An earlier version of this README, and the repository description, said quantization
"cuts LLM VRAM usage by 65% and boosts inference speed", with a table of Llama-3 8B
numbers: 16.0 GB to 5.5 GB, 22 to 58 tokens/sec, $120 to $25 per month.

None of those numbers were measured by this repository. The script loaded one model in
one configuration and never loaded an fp16 baseline, so it had nothing to compare
against, and on CPU it printed `0.00 MB` for VRAM. The table is gone.

What can be said without a GPU is arithmetic on the weight format. 8B parameters at
fp16 is 16.0 GB of weights. NF4 with double quantization spends about 4.13 bits per
parameter: 4 bits for the value, one FP8 absmax per 64 values, and a second-level
constant on top. That is about 4.1 GB of weights, roughly 74% less on weights alone.
Total VRAM also holds the KV cache and activations, which quantization does not
shrink, so the end-to-end reduction is smaller than the weight ratio. That is exactly
why it has to be measured rather than estimated.

The speed claim is the weaker one. 4-bit weights move less data per token, which can
help when decoding is memory-bound, but the gain depends on batch size, sequence
length, kernel support and whether the GPU is compute- or bandwidth-bound. A 2.6x
speedup is not a general property of 4-bit quantization, and this repository never
showed one.

Run `benchmark.py` on your GPU and the numbers it prints are yours to publish.

## Measured results

The run committed here is from a CPU-only machine, because that is the machine this
version was prepared on. [benchmark_results.md](benchmark_results.md) holds the full
record: hardware, package versions, and the exact command.

| Mode | Device | Weights | Peak memory | Throughput |
| :--- | :--- | ---: | ---: | ---: |
| fp32 | cpu | 682 MB | 902 MB | 18.83 tok/s (18.8-19.1) |
| fp16 | cpu | 425 MB | 645 MB | 35.00 tok/s (34.7-35.3) |
| 4bit | - | - | - | unavailable: needs CUDA |

SmolLM2-135M, 64 new tokens per run, three repeats per configuration, median
throughput with the observed range in brackets. The 4-bit row is empty because
bitsandbytes 4-bit needs an NVIDIA GPU and this machine has none. These CPU numbers
say nothing about GPU 4-bit performance; they show the harness measures and reports
instead of asserting.

The result that has held across machines is memory: fp16 used 28.5% less peak memory
than fp32, on this 1 vCPU machine and on the 2-thread machine an earlier run used,
same weights and same command both times.

Speed is not a result in that sense. The same code on the same model gave about +19%
fp16 over fp32 on the 2-thread machine and about +86% on this 1 vCPU one, so the figure
describes the box it ran on, not the model format. Neither number is a headline and
neither is a claim about 4-bit loading, which this machine cannot run at all; 4-bit
loading has no general speed benefit to publish here. Repeat runs before reading a
speed difference: on the 2-thread machine the difference moved between +16% and +27%
across four runs, on this one between +82% and +86%.

## Install

```bash
git clone https://github.com/Algo-Architect2/Architect-Quantizer.git
cd Architect-Quantizer
pip install -r requirements.txt
```

4-bit NF4 needs an NVIDIA GPU with CUDA. On CPU the script runs fp16, bf16 or fp32 and
tells you that 4-bit is unavailable.

## Use

One configuration:

```bash
python architect_quantizer.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --mode 4bit --tokens 64
```

Baseline against quantized, each in its own process:

```bash
python benchmark.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --tokens 64 --repeat 3
```

On a CUDA machine that measures fp16 as the baseline and 4bit as the comparison, and
writes `benchmark_results.json` and `benchmark_results.md`. On CPU the baseline is
fp32 and the 4-bit row comes back unavailable with the reason.

Each configuration runs in its own process, so one run's peak memory cannot hide in
another's allocator. Throughput is the median of `--repeat` runs, and the range is
printed so you can see the noise before reading a difference.

## Tests

```bash
python -m unittest discover -s tests -t .
```

The tests build a two-layer model locally, so they need no download and no GPU. The
4-bit tests are skipped unless CUDA is present. CI runs the same command on CPU.

## What is not measured

- **Accuracy.** Quantization changes the weights. This repository does not measure
  perplexity or task quality, so it cannot tell you whether a quantized model is still
  good enough for your work.
- **GPU behaviour.** No 4-bit measurement is published here yet.
- **Generality.** One machine, one model size, medians of three runs.

## Requirements

- Python 3.9+
- torch, transformers, accelerate
- bitsandbytes and an NVIDIA GPU with CUDA, for 4-bit only

## License

MIT License with Commons Clause: free for personal, academic and open-source use.
Commercial resale or hosted SaaS redistribution requires explicit permission from
`@Algo_Architect2`. See [LICENSE](LICENSE).

## Support

If this saves you money on inference hardware and you want to back the project:

- **Giveth Grants / Crypto Donations:** [Support on Giveth](https://giveth.io)
- **Direct Web3 Tipping (USDT / USDC / ETH - Polygon, Arbitrum, Base):**

  ```text
  0x892e37dCb892B1f03d0eF558A4a3C1b81c9BFe91
  ```

- **GitHub Sponsors:** the **Sponsor** button at the top of this repository.
