"""Measure FP32 single-request CUDA decode throughput."""

import argparse
import gc
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import torch
from transformers import AutoConfig

from engine.core.model_runner import ModelRunner

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
REFERENCE_TOKENS_PER_SECOND = 132.9
PROMPT_TOKENS = 1024
DECODE_STEPS = 256


def _run_decode(
    runner: ModelRunner, prompt: list[int], decode_steps: int,
) -> tuple[float, list[int], float]:
    prefill_start = perf_counter()
    next_token = runner.run_prefill([prompt], max_new_tokens=1)[0]
    torch.cuda.synchronize()
    prefill_seconds = perf_counter() - prefill_start
    start = perf_counter()
    generated: list[int] = []
    for _ in range(decode_steps):
        next_token = runner.run_decode([[next_token]])[0][0]
        generated.append(next_token)
    torch.cuda.synchronize()
    return decode_steps / (perf_counter() - start), generated, prefill_seconds


def _benchmark_mode(
    model: str,
    prompt: list[int],
    prompt_tokens: int,
    decode_steps: int,
    warmups: int,
    runs: int,
    use_cuda_graphs: bool,
) -> tuple[list[float], list[int], list[float]]:
    runner = ModelRunner.from_pretrained(
        model,
        device="cuda",
        use_cuda_graphs=use_cuda_graphs,
        max_kv_tokens=prompt_tokens + decode_steps + 1,
    )
    with torch.inference_mode():
        for _ in range(warmups):
            _run_decode(runner, prompt, decode_steps)
        measured = [_run_decode(runner, prompt, decode_steps) for _ in range(runs)]
    rates = [rate for rate, _, _ in measured]
    first_output = measured[0][1]
    prefill_times = [prefill_seconds for _, _, prefill_seconds in measured]
    del runner
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    return rates, first_output, prefill_times


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--prompt-tokens", type=int, default=PROMPT_TOKENS)
    parser.add_argument("--decode-steps", type=int, default=DECODE_STEPS)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--mode", choices=("graph", "eager", "both"), default="both")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA benchmark requires a CUDA-enabled PyTorch runtime")
    if args.prompt_tokens < 1 or args.decode_steps < 1 or args.warmups < 1 or args.runs < 1:
        raise ValueError("prompt length, decode steps, warmups, and runs must be positive")

    generator = Random(0)
    config = AutoConfig.from_pretrained(args.model)
    prompt = [generator.randrange(config.vocab_size) for _ in range(args.prompt_tokens)]

    results: dict[str, list[float]] = {}
    prefill_seconds: dict[str, list[float]] = {}
    outputs: dict[str, list[int]] = {}
    if args.mode in ("eager", "both"):
        results["eager"], outputs["eager"], prefill_seconds["eager"] = _benchmark_mode(
            args.model, prompt, args.prompt_tokens, args.decode_steps,
            args.warmups, args.runs, False,
        )
    if args.mode in ("graph", "both"):
        results["graph"], outputs["graph"], prefill_seconds["graph"] = _benchmark_mode(
            args.model, prompt, args.prompt_tokens, args.decode_steps,
            args.warmups, args.runs, True,
        )
    if len(outputs) == 2 and outputs["eager"] != outputs["graph"]:
        raise RuntimeError("CUDA graph and eager CUDA decode produced different token IDs")

    result = {
        "engine": "mini_engine",
        "model": args.model,
        "device": torch.cuda.get_device_name(),
        "dtype": "float32",
        "batch_size": 1,
        "prompt_tokens": args.prompt_tokens,
        "decode_steps": args.decode_steps,
        "warmups": args.warmups,
        "runs": args.runs,
        "decode_tokens_per_second": results,
        "median_decode_tokens_per_second": {
            mode: median(rates) for mode, rates in results.items()
        },
        "graph_speedup": median(results["graph"]) / median(results["eager"])
        if "graph" in results and "eager" in results else None,
        "prefill_seconds": prefill_seconds,
        "median_prefill_seconds": {
            mode: median(times) for mode, times in prefill_seconds.items()
        },
        "vllm_reference_tokens_per_second": REFERENCE_TOKENS_PER_SECOND,
        "reference_percentage": {
            mode: median(rates) / REFERENCE_TOKENS_PER_SECOND * 100
            for mode, rates in results.items()
        },
        "eager_graph_tokens_match": outputs.get("eager") == outputs.get("graph")
        if len(outputs) == 2 else None,
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    print(json.dumps(result, indent=2))
    if args.output is not None:
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
