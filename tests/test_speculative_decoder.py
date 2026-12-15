"""Check greedy verification across rollback and batch compaction."""

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from engine.core.engine import Engine
from engine.core.model_runner import ModelRunner
from engine.kernels.neon import load_int8_matmul
from engine.layers.attention import ATTENTION_IMPLEMENTATION, register_attention
from engine.speculative import draft as speculation_draft
from engine.speculative.decoder import SpeculativeDecoder


@pytest.mark.parametrize("reject", [False, True])
def test_speculation_preserves_greedy_output(monkeypatch: pytest.MonkeyPatch, reject: bool) -> None:
    register_attention()
    config = Qwen2Config(
        vocab_size=96, hidden_size=64, intermediate_size=128,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
    )
    config._attn_implementation = ATTENTION_IMPLEMENTATION
    torch.manual_seed(0)
    runner = ModelRunner(Qwen2ForCausalLM(config).eval(), load_int8_matmul(), block_size=2)

    baseline = Engine(runner)
    expected = [
        baseline.submit("long-prompt", [5, 9, 4, 18], 11),
        baseline.submit("short-prompt", [6, 4], 13),
    ]
    while baseline.busy():
        baseline.tick()

    engine = SpeculativeDecoder(runner, 7)
    requests = [
        engine.submit(request.id, request.prompt_ids, request.max_new_tokens)
        for request in expected
    ]

    def draft(tokens: list[int], limit: int) -> list[int]:
        request = expected[0 if tokens is requests[0].generated_ids else 1]
        start = len(tokens)
        proposal = request.generated_ids[start:start + limit]
        if reject and request is expected[1] and len(proposal) > 1:
            proposal[1] = (proposal[1] + 1) % config.vocab_size
        return proposal

    monkeypatch.setattr(speculation_draft, "repeat_draft", draft)
    engine.tick()
    engine.tick()
    assert len(requests[1].generated_ids) == (3 if reject else 9)
    while engine.busy():
        engine.tick()

    assert [request.generated_ids for request in requests] == [
        request.generated_ids for request in expected
    ]
