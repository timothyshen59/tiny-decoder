"""CPU SDPA for contiguous KV caches."""

from torch.nn.functional import scaled_dot_product_attention
from transformers import AttentionInterface, AttentionMaskInterface
from transformers.masking_utils import sdpa_mask

ATTENTION_IMPLEMENTATION = "test_engine_cpu_sdpa"


def _cpu_attention(module, query, key, value, attention_mask, *, scaling, **kwargs):
    causal = attention_mask is None and query.size(2) > 1
    output = scaled_dot_product_attention(
        query, key, value, attn_mask=attention_mask, is_causal=causal,
        scale=scaling, enable_gqa=True,
    )
    return output.transpose(1, 2).contiguous(), None


def register_attention() -> None:
    AttentionInterface.register(ATTENTION_IMPLEMENTATION, _cpu_attention)
    AttentionMaskInterface.register(ATTENTION_IMPLEMENTATION, sdpa_mask)
