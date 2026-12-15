from typing import Any

import torch

from ..attention.sliding_window import attention_window


def _find_decoder_layers(model: Any) -> Any:
    for attr_path in (("model", "layers"), ("language_model", "layers"), ("model", "language_model", "layers")):
        obj = model
        for part in attr_path:
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None and len(obj) > 0:
            return obj
    raise ValueError("could not locate a non-empty decoder layers list on model")


def _resolve_head_dim(config: Any) -> int:
    if getattr(config, "head_dim", None) is not None:
        return int(config.head_dim)
    if config.hidden_size % config.num_attention_heads != 0:
        raise ValueError("hidden_size is not divisible by num_attention_heads")
    return config.hidden_size // config.num_attention_heads


def _validate_general_compatibility(model: Any) -> None:
    config = getattr(model, "config", None)
    if config is None:
        raise ValueError("model is missing config")

    if getattr(config, "quantization_config", None) is not None:
        raise ValueError("pre-quantized checkpoints are not supported by INT8 weight packer")

    if getattr(config, "attn_logit_softcapping", None) is not None:
        raise ValueError("paged attention does not support attention logit softcapping")

    num_q_heads = getattr(config, "num_attention_heads", None)
    num_kv_heads = getattr(config, "num_key_value_heads", num_q_heads)
    if not num_q_heads or not num_kv_heads or num_q_heads % num_kv_heads != 0:
        raise ValueError("invalid or non-divisible query/KV head counts")

    _resolve_head_dim(config)
    layers = _find_decoder_layers(model)
    layer_types = getattr(config, "layer_types", None)
    if layer_types and len(layer_types) != len(layers):
        raise ValueError("layer_types must match the decoder layer count")
    for layer_idx in range(len(layers)):
        attention_window(config, layer_idx)

    for name, param in model.named_parameters():
        if param.dtype != torch.float32:
            raise ValueError(f"parameter {name} has dtype {param.dtype}; expected torch.float32")
        if not torch.isfinite(param).all():
            raise ValueError(f"parameter {name} contains NaN or Inf values")
