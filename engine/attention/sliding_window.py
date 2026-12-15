"""Resolve the causal window for each decoder attention layer."""

from typing import Any


def attention_window(config: Any, layer_idx: int) -> int:
    layer_types = getattr(config, "layer_types", None)
    if layer_types:
        layer_type = layer_types[layer_idx]
        if layer_type == "full_attention":
            return 0
        if layer_type != "sliding_attention":
            raise ValueError(f"unsupported attention layer type: {layer_type}")

    window = getattr(config, "sliding_window", None)
    if window is None and not layer_types:
        return 0
    if type(window) is not int or not 0 < window <= 2**31 - 1:
        raise ValueError("sliding attention requires a positive integer sliding_window")
    return window
