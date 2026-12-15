"""Check attention capability and decoder shape validation."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from engine.attention.sliding_window import attention_window
from engine.utils.compatibility import _validate_general_compatibility


@pytest.fixture
def model():
    config = SimpleNamespace(
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_size=16,
    )
    return SimpleNamespace(
        config=config,
        model=SimpleNamespace(layers=[nn.Identity(), nn.Identity()]),
        named_parameters=lambda: [("weight", torch.ones(1))],
    )


def test_accepts_full_and_sliding_layers(model):
    _validate_general_compatibility(model)
    assert [attention_window(model.config, i) for i in range(2)] == [3, 0]


@pytest.mark.parametrize(("field", "value", "message"), [
    ("sliding_window", 0, "positive integer sliding_window"),
    ("layer_types", ["linear_attention", "full_attention"], "unsupported attention layer type"),
    ("num_key_value_heads", 3, "query/KV head counts"),
    ("attn_logit_softcapping", 50.0, "softcapping"),
])
def test_reports_unsupported_model_capabilities(model, field, value, message):
    setattr(model.config, field, value)
    with pytest.raises(ValueError, match=message):
        _validate_general_compatibility(model)
