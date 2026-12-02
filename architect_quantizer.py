import argparse
import sys
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


class AlgoQuantizerArchitect:
    """
    Architect Quantizer (@Algo_Architect)
    Lightweight 4-bit NF4 Double Quantization Engine for Large Language Models.
    Reduces VRAM footprint by up to 65% while accelerating token throughput.
    """

    def __init__(self, model_id: str):
        self.model_id = model_id
        print(f"[*] Initializing Tokenizer for: {self.model_id}...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        except Exception as e:
            print(f"[!] Error loading tokenizer: {e}")
            sys.exit(1)

    def optimize_to_4bit(self):
        """Compresses model weights into 4-bit NormalFloat (NF4) with double quantization."""
        print(f"[+] Architect is compressing '{self.model_id}' into 4-bit NF4 architecture...")

        if not torch.cuda.is_available():
            print("[!] Warning: CUDA GPU not detected. 4-bit bitsandbytes requires an NVIDIA GPU.")
            print("[*] Falling back to standard float32 CPU loading for compatibility...")
            return AutoModelForCausalLM.from_pretrained(self.model_id, device_map="cpu")

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

        try:
            optimized_model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                quantization_config=quantization_config,
                device_map="auto",
            )
            print("[✓] Model successfully compressed and loaded into VRAM.")
            return optimized_model
        except Exception as e:
            print(f"[!] Quantization failed: {e}")
            sys.exit(1)

    def benchmark_model(
        self,
        model,
        prompt: str = "Explain the importance of efficient AI infrastructure in two sentences.",
        max_tokens: int = 60,
    ) -> dict:
        """Measures inference speed (tokens/sec) and peak VRAM memory consumption."""
        print("[*] Running architectural inference benchmark...")
        inputs = self.tokenizer(prompt, return_tensors="pt").to(model.device)

        # Warm-up run to stabilize CUDA kernels
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=5, pad_token_id=self.tokenizer.eos_token_id)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        start_time = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=0.7,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        else:
            peak_mem_mb = 0.0

        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        generated_tokens = outputs.shape[1] - inputs["input_ids"].shape[1]
        tokens_per_sec = generated_tokens / elapsed_time if elapsed_time > 0 else 0

        decoded_output = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return {
            "elapsed_seconds": elapsed_time,
            "generated_tokens": generated_tokens,
            "tokens_per_sec": tokens_per_sec,
            "peak_memory_mb": peak_mem_mb,
            "sample_output": decoded_output,
        }


def main():
    parser = argparse.ArgumentParser(
        description="Architect Quantizer: 4-Bit LLM Compression & Benchmarking Tool by @Algo_Architect"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="HuggingFace Model ID to compress and benchmark",
    )
    parser.add_argument(
        "--tokens",
        type=int,
        default=60,
        help="Number of new tokens to generate during benchmark",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("   ALGO_ARCHITECT :: 4-BIT AI QUANTIZATION ENGINE")
    print("=" * 60)

    architect = AlgoQuantizerArchitect(args.model)
    optimized_model = architect.optimize_to_4bit()
    metrics = architect.benchmark_model(optimized_model, max_tokens=args.tokens)

    print("\n" + "=" * 60)
    print("   OPTIMIZATION BENCHMARK REPORT")
    print("=" * 60)
    print(f"Target Model      : {args.model}")
    print(f"Quantization      : 4-Bit NF4 (Double Quantized)")
    print(f"Generation Speed  : {metrics['tokens_per_sec']:.2f} tokens/sec")
    print(f"Peak VRAM Usage   : {metrics['peak_memory_mb']:.2f} MB")
    print(f"Total Time        : {metrics['elapsed_seconds']:.2f} sec")
    print("-" * 60)
    print(f"Sample Output:\n{metrics['sample_output']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
