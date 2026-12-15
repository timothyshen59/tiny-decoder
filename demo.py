"""Stream one generated response in the terminal."""

import argparse

import torch

from engine import LLM, SamplingParams

MODEL_PATH = "HuggingFaceTB/SmolLM2-135M"
MAX_NEW_TOKENS = 128


def main(prompt: str) -> None:
    torch.set_num_threads(4)
    print(prompt, end="", flush=True)
    llm = LLM(MODEL_PATH)
    sampling_params = SamplingParams(max_new_tokens=MAX_NEW_TOKENS)
    for text in llm.stream(prompt, sampling_params):
        print(text, end="", flush=True)
    print()


def cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    main(parser.parse_args().prompt)


if __name__ == "__main__":
    cli()
