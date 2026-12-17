# Tiny-Decoder

`engine` runs decoder-only language models on CPU, with CUDA execution as an experimental backend.

## What it does

- `LLM.generate()` batches prompts and uses greedy decoding.
- Prefill packs uncached prompt suffixes into one model pass. Decode reads key and value states from a fixed-size paged cache.
- Prefill uses FP32 weights. Decode uses INT8 linear layers.
- Pass `speculative_tokens` to `LLM` to enable linear n-gram draft verification. The default is ordinary greedy decoding.
- `LLM.stream()` yields decoded text for one prompt. Generation stops at EOS or the token limit.
- CUDA uses FP32 weights, Triton paged-attention kernels, and captured decode graphs. Select it with
  `LLM("path/to/model", device="cuda")`; CPU remains the default.

## Quick start

Run the commands from the checkout root. On Apple Silicon macOS, install the Xcode Command Line Tools so the engine can compile its native kernels.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Run the streaming demo with one quoted prompt. It uses SmolLM2-135M and stops at EOS or 128 new tokens. [SmolLM2-135M checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)

```bash
python demo.py "In a quiet village by the sea, a young inventor"
```

Pass `speculative_tokens=3` to `LLM(...)` to enable linear n-gram draft verification.

## Benchmark

The default benchmark runs Qwen2.5-3B. Pass a Hugging Face model ID or a local checkpoint directory to select another model.

```bash
python benchmark.py
python benchmark.py Qwen/Qwen2.5-1.5B
python benchmark.py ./models/Qwen2.5-7B
```

| Preset | Input / Output token ranges (per request) | Requests | Threads |
| --- | --- | ---: | ---: |
| Short | 64–128 / 32–64 | 4 | 4 |
| Long (`--long`) | 128–256 / 128–256 | 16 | 8 |

The benchmark runs greedy INT8 decode without speculation, one token per active request per tick.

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

Short benchmark results with speculative decoding disabled. The benchmark samples synthetic prompts and ignores EOS to reach each output limit. Aggregate throughput includes prefill and decode.

| Model | Checkpoint | Output tokens | Aggregate tok/s | Mean TTFT (ms) | Mean TPOT (ms) | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B | [Download](https://huggingface.co/Qwen/Qwen2.5-1.5B) | 156 | 52.99 | 916.7 | 46.5 | 11.99 |
| Qwen2.5-3B | [Download](https://huggingface.co/Qwen/Qwen2.5-3B) | 156 | 28.94 | 1,851.2 | 81.2 | 20.53 |
| Llama 3.2 3B | [Download](https://huggingface.co/meta-llama/Llama-3.2-3B) | 194 | 29.53 | 1,883.7 | 81.5 | 22.38 |
| Qwen2.5-7B | [Download](https://huggingface.co/Qwen/Qwen2.5-7B) | 183 | 12.08 | 6,687.1 | 164.4 | 45.11 |

* Apple M1 Max, 64 GB unified memory, 4 CPU threads. Short benchmark. 
