"""Check prefix reuse and EOS stopping through the real model runner."""

from copy import deepcopy

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from engine.core.engine import Engine
from engine.core.model_runner import ModelRunner
from engine.kernels.neon import load_int8_matmul
from engine.layers.attention import ATTENTION_IMPLEMENTATION, register_attention
from engine.speculative import draft as speculation_draft
from engine.speculative.decoder import SpeculativeDecoder


def _model() -> Qwen2ForCausalLM:
    register_attention()
    config = Qwen2Config(
        vocab_size=96, hidden_size=64, intermediate_size=128,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
    )
    config._attn_implementation = ATTENTION_IMPLEMENTATION
    torch.manual_seed(0)
    return Qwen2ForCausalLM(config).eval()


@pytest.fixture
def runner() -> ModelRunner:
    return ModelRunner(_model(), load_int8_matmul(), block_size=3)


def test_prefix_hit_skips_prefill_tokens_and_preserves_output(runner: ModelRunner) -> None:
    engine = Engine(runner)
    prompts = [[5, 9, 4, 18, 2], [5, 9, 4, 19], [22, 7]]
    cold = [engine.submit(str(row), prompt, 2 + row) for row, prompt in enumerate(prompts)]
    while engine.busy():
        engine.tick()

    widths = []
    packed_prefill = []

    def record_forward_inputs(_model, _args, kwargs):
        if not widths:
            packed_prefill.extend([
                kwargs["input_ids"].tolist(),
                kwargs["position_ids"].tolist(),
                kwargs["logits_to_keep"].tolist(),
            ])
        widths.append(kwargs["input_ids"].size(1))

    handle = runner.model.register_forward_pre_hook(record_forward_inputs, with_kwargs=True)
    warm = [engine.submit(str(row), prompt, 2 + row) for row, prompt in enumerate(prompts)]
    while engine.busy():
        engine.tick()
    handle.remove()

    assert packed_prefill == [[[18, 2, 19, 22, 7]], [[3, 4, 3, 0, 1]], [1, 2, 4]]
    assert widths == [5, 1, 1, 1]
    assert [request.generated_ids for request in warm] == [
        request.generated_ids for request in cold
    ]


def test_packed_prefill_matches_reference_with_mixed_attention() -> None:
    config = Qwen2Config(
        vocab_size=96, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        use_sliding_window=True, sliding_window=3, max_window_layers=1,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    reference = Qwen2ForCausalLM(config).eval()
    runner = ModelRunner(deepcopy(reference), load_int8_matmul(), block_size=2)
    prompts = [[5, 9, 4, 18, 2, 7], [6, 4, 11, 3]]
    with torch.inference_mode():
        expected = [
            reference(torch.tensor([prompt])).logits[0, -1].argmax().item() for prompt in prompts
        ]
        assert runner.run_prefill(prompts, 2) == expected


def test_eos_inside_verified_draft_finishes_only_that_row(
    runner: ModelRunner, monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = Engine(runner)
    prompts = [[5, 9, 4, 18], [6, 4]]
    baseline = [engine.submit(str(row), prompt, 9) for row, prompt in enumerate(prompts)]
    while engine.busy():
        engine.tick()

    expected = [request.generated_ids for request in baseline]
    eos = expected[0][2]
    assert eos not in expected[0][:2]
    runner.eos_token_ids = (eos,)
    engine = SpeculativeDecoder(runner, 7)
    stopped = engine.submit("stop", prompts[0], 9)
    continued = engine.submit("continue", prompts[1], 9, ignore_eos=True)

    def draft(tokens: list[int], limit: int) -> list[int]:
        row = 0 if tokens is stopped.generated_ids else 1
        return expected[row][len(tokens):len(tokens) + limit]

    monkeypatch.setattr(speculation_draft, "repeat_draft", draft)
    engine.tick()
    engine.tick()
    assert stopped.generated_ids == expected[0][:3]
    assert stopped.finish_reason == "eos"
    assert len(continued.generated_ids) > len(stopped.generated_ids)
    while engine.busy():
        engine.tick()
    assert continued.generated_ids == expected[1]
    assert continued.finish_reason == "length"
