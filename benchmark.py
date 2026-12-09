"""Quick offline throughput and latency benchmark."""

import argparse
import sys
from random import Random
from statistics import fmean
from time import perf_counter

import torch
from tqdm import tqdm

from .engine.engine import Engine
from .engine.model_runner import ModelRunner

try:
    import resource
except ImportError:
    resource = None

MODEL_PATH = "Qwen/Qwen2.5-3B"
NUM_REQUESTS = 4
NUM_THREADS = 4
INPUT_LENGTHS = (64, 128)
OUTPUT_LENGTHS = (32, 64)

def main(
    model_path: str = MODEL_PATH, *, speculate: bool = True, requests: int = NUM_REQUESTS,
    threads: int = NUM_THREADS, input_lengths: tuple[int, int] = INPUT_LENGTHS,
    output_lengths: tuple[int, int] = OUTPUT_LENGTHS,
) -> None:
    
    torch.set_num_threads(threads)
    runner = ModelRunner.from_pretrained(model_path)
    engine = Engine(runner, speculate=speculate)

    # Exercise prefill and decode before starting the timer.
    engine.submit("warmup", [1, 2, 3, 4], 4, ignore_eos=True)
    while engine.busy():
        engine.tick()

    # Seed the workload so repeated runs on the same model use the same tokens.
    random = Random(0)
    prompts = [
        [random.randrange(runner.vocab_size) for _ in range(random.randint(*input_lengths))]
        for _ in range(requests)
    ]
    limits = [random.randint(*output_lengths) for _ in prompts]
    target_tokens = sum(limits)

    first_token_at: dict[str, float] = {}
    tpots: list[float] = []
    
    with tqdm(total=target_tokens, desc="Generating", unit="tok", disable=None) as progress:
        # Submit the full batch together and ignore EOS to keep the work fixed.
        start = perf_counter()
        batch = [
            engine.submit(str(index), prompt, limit, ignore_eos=True)
            for index, (prompt, limit) in enumerate(zip(prompts, limits, strict=True))
        ]

        # Requests that emit tokens on the same tick share an observation time.
        while engine.busy():
            updated = engine.tick()
            now = perf_counter()
            for request in updated:
                first = first_token_at.setdefault(request.id, now)
                output_tokens = len(request.generated_ids)
                if request.finish_reason is not None and output_tokens > 1:
                    tpots.append((now - first) / (output_tokens - 1))

            if not progress.disable:
                generated = sum(len(request.generated_ids) for request in batch)
                progress.update(generated - progress.n)
                
        elapsed = perf_counter() - start

    # Check the output budget before reporting request latency and batch throughput.
    total = sum(len(request.generated_ids) for request in batch)
    assert total == target_tokens
    
    ttft = fmean(first - start for first in first_token_at.values())
    tpot = f"{fmean(tpots) * 1000:.1f} ms" if tpots else "n/a"
    print(f"Total: {total} tokens in {elapsed:.2f} s ({total / elapsed:.2f} tok/s)")
    print(f"Mean TTFT: {ttft * 1000:.1f} ms")
    print(f"Mean TPOT: {tpot}")

    # Peak RSS covers the whole process, including weight loading and warmup.
    if resource is None:
        print("Peak process RSS: unavailable")
    else:
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_per_gib = 1024**3 if sys.platform == "darwin" else 1024**2
        print(f"Peak process RSS (includes loading and warmup): {peak_rss / rss_per_gib:.2f} GiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default=MODEL_PATH)
    parser.add_argument("--no-speculate", action="store_true")
    parser.add_argument("--long", action="store_true", help="16 requests, 256–1024 tokens, 8 threads")
    args = parser.parse_args()
    
    if args.long:
        main(args.model, speculate=not args.no_speculate, requests=16, threads=8,
             input_lengths=(128, 256), output_lengths=(128, 256))
    else:
        main(args.model, speculate=not args.no_speculate)
