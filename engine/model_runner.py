"""Execute batched Transformers prefill and decode on CPU."""

from typing import Any

import torch
from torch.nn.functional import pad
from transformers import AutoModelForCausalLM

from test_engine.kernels.neon import Matmul, load_int8_matmul
from test_engine.layers.attention import ATTENTION_IMPLEMENTATION, register_attention
from test_engine.layers.linear import install_decode_linears

from .kv_cache import KVCache
from .prefix_cache import MAX_PREFIX_TOKENS, Prefix


class ModelRunner:
    def __init__(self, model: Any, matmul: Matmul) -> None:
        self.model = model
        self.num_layers = len(model.model.layers)
        self.vocab_size: int = model.config.vocab_size
        eos = model.generation_config.eos_token_id
        self.eos_token_ids = (eos,) if isinstance(eos, int) else tuple(eos or ())
        layer_types = getattr(model.config, "layer_types", None) or ()
        self._can_cache_prefix = "sliding_attention" not in layer_types
        self._linears = install_decode_linears(model, matmul)
        self._cache: KVCache | None = None
        self._prefix: Prefix | None = None

    @classmethod
    def from_pretrained(cls, model_path: str) -> "ModelRunner":
        register_attention()
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.float32, attn_implementation=ATTENTION_IMPLEMENTATION,
        ).eval()
        if model.config.model_type not in ("llama", "qwen2", "qwen3"):
            raise ValueError("INT8 decode supports Llama, Qwen2, and Qwen3 model layouts")
        return cls(model, load_int8_matmul())

    def run_prefill(self, prompts: list[list[int]], max_new_tokens: int) -> list[int]:
        prefix = self._prefix
        prefix_length = prefix.match(prompts) if prefix is not None else 0
        width = max(map(len, prompts)) - prefix_length
        capacity = prefix_length + width + max_new_tokens - 1
        input_ids = torch.zeros((len(prompts), width), dtype=torch.long)
        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for row, prompt in enumerate(prompts):
            suffix = prompt[prefix_length:]
            input_ids[row, -len(suffix):] = torch.tensor(suffix)
            mask[row, -len(suffix):] = True

        attention_mask = pad(mask, (prefix_length, 0), value=True) if prefix_length else mask
        cache = KVCache(self.num_layers, capacity, attention_mask)
        if prefix is not None and prefix_length:
            cache.seed_prefix(prefix.layers, prefix_length, len(prompts))
        self._cache = cache
        positions = mask.long().cumsum(dim=1).sub_(1).clamp_min_(0).add_(prefix_length)
        for linear in self._linears:
            linear.decode = False
        generated = self._forward(input_ids, positions, 1, cache)[:, -1]
        for linear in self._linears:
            linear.decode = True

        if self._can_cache_prefix and prefix_length == 0:
            first_prompt = prompts[0]
            length = min(MAX_PREFIX_TOKENS, len(first_prompt) - 1)
            if length:
                start = width - len(first_prompt)
                self._prefix = Prefix(first_prompt[:length], cache.snapshot_prefix(start, length))
        return generated.tolist()

    def run_decode(self, tokens: list[list[int]]) -> list[list[int]]:
        cache = self._cache
        assert cache is not None
        input_ids = torch.tensor(tokens)
        width = input_ids.size(1)
        positions = cache.prepare_decode(width)
        return self._forward(input_ids, positions, width, cache).tolist()

    def rollback(self, rejected: int) -> None:
        assert self._cache is not None
        self._cache.rollback(rejected)

    def keep_rows(self, rows: list[int]) -> None:
        if not rows:
            self._cache = None
            return

        assert self._cache is not None
        self._cache.keep_rows(rows)

    def _forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, logits_to_keep: int, cache: KVCache,
    ) -> torch.Tensor:
        output = self.model(
            input_ids=input_ids, position_ids=positions, attention_mask=cache.attention_mask,
            past_key_values=cache, use_cache=True, logits_to_keep=logits_to_keep,
        )
        return output.logits.argmax(dim=-1)
