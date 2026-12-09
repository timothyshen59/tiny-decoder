# CPU LLM inference engine

`test_engine` runs decoder-only language models on CPU. It separates request scheduling, model execution, and KV-cache storage so you can benchmark each change.

## Key features

- Offline batching with FP32 prefill and INT8 decode. Apple Silicon uses a native Arm NEON matmul kernel.
- PyTorch scaled dot-product attention (SDPA) over a preallocated, contiguous KV cache.
- N-gram speculative decoding with greedy verification and cache rollback when the model rejects a draft.
- Prefix reuse across batches that share a cached prompt prefix. The engine keeps one snapshot of up to 256 tokens.
- Terminal streaming with end-of-sequence (EOS) and token-limit stopping.

## Quick start

Run the commands from the directory that contains `test_engine/`. The setup was tested with Python 3.12 on Apple Silicon macOS. Install the Xcode Command Line Tools so the engine can compile the NEON kernel with `clang`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r test_engine/requirements.txt
```

Run the streaming demo with one quoted prompt. It uses SmolLM2-135M and stops at EOS or 128 new tokens. [SmolLM2-135M checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)

```bash
python -m test_engine.demo "In a quiet village by the sea, a young inventor"
```

## Benchmark

The default benchmark runs Qwen2.5-3B. Pass a Hugging Face model ID or a local checkpoint directory to select another model.

```bash
python -m test_engine.benchmark
python -m test_engine.benchmark Qwen/Qwen2.5-1.5B
python -m test_engine.benchmark ./models/Qwen2.5-7B
```

The quick workload uses four CPU threads and four requests. Each request has 64–128 input tokens and 32–64 output tokens. The `--long` preset uses eight threads, 16 requests, and 128–256 input and output tokens per request. Add `--no-speculate` to run greedy INT8 decode without speculation.

### Download models

The demo and benchmark download checkpoints from Hugging Face on first use. To save a Qwen checkpoint under `./models/`, run the command for that model.

```bash
hf download Qwen/Qwen2.5-1.5B --local-dir ./models/Qwen2.5-1.5B \
  --include "*.safetensors" --include "*.json"

hf download Qwen/Qwen2.5-3B --local-dir ./models/Qwen2.5-3B \
  --include "*.safetensors" --include "*.json"

hf download Qwen/Qwen2.5-7B --local-dir ./models/Qwen2.5-7B \
  --include "*.safetensors" --include "*.json"
```

### Results

Quick workload on an Apple M1 Max with 64 GB of unified memory. The CPU has eight performance cores and two efficiency cores. Each row is one run with speculation enabled. The benchmark samples synthetic prompts and ignores EOS to reach each output limit.

| Model | Checkpoint | Output tokens | Aggregate tok/s | Mean TTFT (ms) | Mean TPOT (ms) | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM-135M | [Download](https://huggingface.co/HuggingFaceTB/SmolLM-135M) | 238 | 240.81 | 189.2 | 13.3 | 1.51 |
| Qwen2.5-1.5B | [Download](https://huggingface.co/Qwen/Qwen2.5-1.5B) | 156 | 72.61 | 1,034.3 | 26.7 | 10.89 |
| Qwen2.5-3B | [Download](https://huggingface.co/Qwen/Qwen2.5-3B) | 156 | 28.68 | 2,099.6 | 84.8 | 20.29 |
| Qwen2.5-7B | [Download](https://huggingface.co/Qwen/Qwen2.5-7B) | 183 | 16.13 | 4,473.1 | 136.1 | 38.10 |

Qwen2.5-1.5B is the closest official Qwen2.5 checkpoint to 1B. [Qwen2.5 model lineup](https://huggingface.co/collections/Qwen/qwen25)

The token counts vary because the benchmark samples from each model's vocabulary. TTFT is time to first token. TPOT is time per output token after the first. Aggregate throughput includes prefill and decode. Peak process RSS includes model loading and warmup, which occur before the throughput timer starts.

In a separate run with eight CPU threads, Qwen2.5-3B reached **58.85 output tok/s** across 16 requests with 256–512 input and output tokens each. Use the explicit token ranges to reproduce that workload.

```bash
python - <<'PY'
from test_engine.benchmark import main

main(requests=16, threads=8, input_lengths=(256, 512), output_lengths=(256, 512))
PY
```
