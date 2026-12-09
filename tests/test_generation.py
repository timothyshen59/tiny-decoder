"""Check prefix reuse and EOS stopping through the real model runner."""

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from test_engine.engine import speculation
from test_engine.engine.engine import Engine
from test_engine.engine.model_runner import ModelRunner
from test_engine.kernels.neon import load_int8_matmul
from test_engine.layers.attention import ATTENTION_IMPLEMENTATION, register_attention


@pytest.fixture
def runner() -> ModelRunner:
    register_attention()
    config = Qwen2Config(
        vocab_size=96, hidden_size=64, intermediate_size=128,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
    )
    config._attn_implementation = ATTENTION_IMPLEMENTATION
    torch.manual_seed(0)
    return ModelRunner(Qwen2ForCausalLM(config).eval(), load_int8_matmul())


def test_prefix_hit_skips_prefill_tokens_and_preserves_output(runner: ModelRunner) -> None:
    engine = Engine(runner)
    prompts = [[5, 9, 4, 18, 2], [5, 9, 4, 19]]
    cold = [engine.submit(str(row), prompt, 2 + row) for row, prompt in enumerate(prompts)]
    while engine.busy():
        engine.tick()

    engine.submit("prime", [22, 7], 1)
    engine.tick()
    engine.submit("shared-prefix", [5, 9, 4, 90], 1)
    engine.tick()

    widths = []

    def record_width(_model, _args, kwargs):
        widths.append(kwargs["input_ids"].size(1))

    handle = runner.model.register_forward_pre_hook(record_width, with_kwargs=True)
    warm = [engine.submit(str(row), prompt, 2 + row) for row, prompt in enumerate(prompts)]
    while engine.busy():
        engine.tick()
    handle.remove()

    assert widths[0] == 2
    assert [request.generated_ids for request in warm] == [
        request.generated_ids for request in cold
    ]


def test_eos_inside_verified_draft_finishes_only_that_row(
    runner: ModelRunner, monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = Engine(runner, speculate=False)
    prompts = [[5, 9, 4, 18], [6, 4]]
    baseline = [engine.submit(str(row), prompt, 9) for row, prompt in enumerate(prompts)]
    while engine.busy():
        engine.tick()

    expected = [request.generated_ids for request in baseline]
    eos = expected[0][2]
    assert eos not in expected[0][:2]
    runner.eos_token_ids = (eos,)
    engine.speculate = True
    stopped = engine.submit("stop", prompts[0], 9)
    continued = engine.submit("continue", prompts[1], 9, ignore_eos=True)

    def draft(tokens: list[int], limit: int) -> list[int]:
        row = 0 if tokens is stopped.generated_ids else 1
        return expected[row][len(tokens):len(tokens) + limit]

    monkeypatch.setattr(speculation, "repeat_draft", draft)
    engine.tick()
    engine.tick()
    assert stopped.generated_ids == expected[0][:3]
    assert stopped.finish_reason == "eos"
    assert len(continued.generated_ids) > len(stopped.generated_ids)
    while engine.busy():
        engine.tick()
    assert continued.generated_ids == expected[1]
    assert continued.finish_reason == "length"
