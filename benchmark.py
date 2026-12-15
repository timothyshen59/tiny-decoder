"""Benchmark offline throughput and latency."""

import argparse
import sys
from dataclasses import dataclass, field
from random import Random
from statistics import fmean
from time import perf_counter

import torch
from tqdm import tqdm

from engine.core.engine import Engine
from engine.core.model_runner import ModelRunner

try:
    import resource
except ImportError:
    resource = None

MODEL_PATH = "Qwen/Qwen2.5-3B"

@dataclass
class Benchmark:
    engine: Engine
    start: float = 0.0
    elapsed: float = 0.0
    first_token_at: dict[str, float] = field(default_factory=dict)
    tpot_samples: list[float] = field(default_factory=list)

    def warmup(self) -> None:
        self.engine.submit("warmup", [1, 2, 3, 4], 4, ignore_eos=True)
        while self.engine.busy():
            self.engine.tick()

    def record(self, updated: list, now: float) -> None:
        for req in updated:
            first = self.first_token_at.setdefault(req.id, now)
            out_count = len(req.generated_ids)
            if req.finish_reason is not None and out_count > 1:
                self.tpot_samples.append((now - first) / (out_count - 1))

    def report(self, batch: list, target_tokens: int) -> None:
        total_tokens = sum(len(req.generated_ids) for req in batch)
        assert total_tokens == target_tokens

        mean_ttft = fmean(t - self.start for t in self.first_token_at.values())
        mean_tpot = f"{fmean(self.tpot_samples) * 1000:.1f} ms" if self.tpot_samples else "n/a"

        print(f"Total: {total_tokens} tokens in {self.elapsed:.2f} s ({total_tokens / self.elapsed:.2f} tok/s)")
        print(f"Mean TTFT: {mean_ttft * 1000:.1f} ms")
        print(f"Mean TPOT: {mean_tpot}")

        if resource is None:
            print("Peak process RSS: unavailable")
            return

        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_per_gib = 1024**3 if sys.platform == "darwin" else 1024**2
        print(f"Peak process RSS (includes loading and warmup): {peak_rss / rss_per_gib:.2f} GiB")


def main(
    model_path: str = MODEL_PATH,
    *,
    requests: int = 4,
    threads: int = 4,
    input_lengths: tuple[int, int] = (64, 128),
    output_lengths: tuple[int, int] = (32, 64),
) -> None:
    torch.set_num_threads(threads)
    runner = ModelRunner.from_pretrained(model_path)
    bench = Benchmark(Engine(runner))
    bench.warmup()

    rng = Random(0)
    prompts = [
        [rng.randrange(runner.vocab_size) for _ in range(rng.randint(*input_lengths))]
        for _ in range(requests)
    ]
    limits = [rng.randint(*output_lengths) for _ in prompts]
    target_tokens = sum(limits)

    with tqdm(total=target_tokens, desc="Generating", unit="tok") as progress:
        bench.start = perf_counter()
        batch = [
            bench.engine.submit(str(i), prompt, limit, ignore_eos=True)
            for i, (prompt, limit) in enumerate(zip(prompts, limits, strict=True))
        ]
        while bench.engine.busy():
            updated = bench.engine.tick()
            bench.record(updated, perf_counter())
            generated = sum(len(req.generated_ids) for req in batch)
            progress.update(generated - progress.n)
        bench.elapsed = perf_counter() - bench.start

    bench.report(batch, target_tokens)


def cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default=MODEL_PATH)
    parser.add_argument("--long", action="store_true", help="16 requests with 8 CPU threads")
    args = parser.parse_args()

    if args.long:
        main(args.model, requests=16, threads=8, input_lengths=(128, 256), output_lengths=(128, 256))
    else:
        main(args.model)


if __name__ == "__main__":
    cli()
