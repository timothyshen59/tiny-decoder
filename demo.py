"""Stream a single prompt in the terminal."""

import argparse

import torch
from transformers import AutoTokenizer, TextStreamer

from .engine.engine import Engine
from .engine.model_runner import ModelRunner

MODEL_PATH = "HuggingFaceTB/SmolLM2-135M"
MAX_NEW_TOKENS = 128


def main(prompt: str) -> None:
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    engine = Engine(ModelRunner.from_pretrained(MODEL_PATH))
    streamer = TextStreamer(tokenizer, skip_special_tokens=True)
    engine.submit("demo", tokenizer.encode(prompt), max_new_tokens=MAX_NEW_TOKENS)

    print(prompt, end="", flush=True)
    printed = 0
    while engine.busy():
        for request in engine.tick():
            streamer.put(torch.tensor(request.generated_ids[printed:]))
            printed = len(request.generated_ids)
    streamer.end()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    main(parser.parse_args().prompt)
