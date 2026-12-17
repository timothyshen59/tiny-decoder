"""Run packed prefill and paged decode on the selected device."""

from typing import Any

import torch
from transformers import AutoModelForCausalLM

from ..attention.paged_attention import (
    ATTENTION_IMPLEMENTATION,
    active_cache,
    register_paged_attention,
)
from ..backends.base import ExecutionBackend
from ..backends.factory import create_backend
from ..kernels.neon import Matmul
from ..utils.compatibility import (
    _find_decoder_layers,
    _resolve_head_dim,
    _validate_general_compatibility,
)
from .kv_cache import KVCache

DEFAULT_BLOCK_SIZE = 16
DEFAULT_KV_TOKENS = 8192


class ModelRunner:
    def __init__(
        self,
        model: Any,
        matmul: Matmul | None = None,
        *,
        device: torch.device | str = "cpu",
        use_cuda_graphs: bool = True,
        backend: ExecutionBackend | None = None,
        max_kv_tokens: int = DEFAULT_KV_TOKENS,
        block_size: int = DEFAULT_BLOCK_SIZE,
    ) -> None:
        if max_kv_tokens < 1 or block_size < 1:
            raise ValueError("KV capacity and block size must be positive")

        self.model = model
        self._backend = backend or create_backend(
            device, matmul=matmul, use_cuda_graphs=use_cuda_graphs,
        )
        self.device = self._backend.device
        config = model.config
        register_paged_attention()
        config._attn_implementation = ATTENTION_IMPLEMENTATION

        layers = _find_decoder_layers(model)
        self.num_layers = len(layers)
        self.vocab_size: int = config.vocab_size

        eos_token_id = model.generation_config.eos_token_id
        if isinstance(eos_token_id, int):
            self.eos_token_ids = (eos_token_id,)
        else:
            self.eos_token_ids = tuple(eos_token_id or ())

        num_kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
        head_dim = _resolve_head_dim(config)
        num_blocks = (max_kv_tokens + block_size - 1) // block_size

        self._cache = KVCache(
            num_layers=self.num_layers,
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            device=self.device,
        )
        self._linears = self._backend.prepare_model(model, layers)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        *,
        device: torch.device | str = "cpu",
        use_cuda_graphs: bool = True,
        max_kv_tokens: int = DEFAULT_KV_TOKENS,
        block_size: int = DEFAULT_BLOCK_SIZE,
    ) -> "ModelRunner":
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)
        model.eval()
        _validate_general_compatibility(model)
        backend = create_backend(device, use_cuda_graphs=use_cuda_graphs)

        with torch.inference_mode():
            runner = cls(
                model,
                backend=backend,
                max_kv_tokens=max_kv_tokens,
                block_size=block_size,
            )

        return runner

    def run_prefill(self, prompts: list[list[int]], max_new_tokens: int) -> list[int]:
        if max_new_tokens < 1:
            raise ValueError("prefill requires a positive token budget")
        if not prompts:
            raise ValueError("prefill requires nonempty prompts")

        cached_lengths = self._cache.start_prefill(prompts)
        for linear in self._linears:
            linear.decode = False

        try:
            packed_token_ids: list[int] = []
            packed_positions: list[int] = []
            last_token_indices: list[int] = []
            prompt_lengths: list[int] = []

            prompt_rows = zip(prompts, cached_lengths, strict=True)
            for prompt, cached_length in prompt_rows:
                prompt_length = len(prompt)
                prompt_lengths.append(prompt_length)

                uncached_token_ids = prompt[cached_length:prompt_length]
                uncached_positions = range(cached_length, prompt_length)
                packed_token_ids.extend(uncached_token_ids)
                packed_positions.extend(uncached_positions)

                # Each request needs logits at the end of its own suffix.
                last_token_indices.append(len(packed_token_ids) - 1)

            input_ids = torch.tensor([packed_token_ids], dtype=torch.long, device=self.device)
            position_ids = torch.tensor([packed_positions], dtype=torch.long, device=self.device)
            logits_to_keep = torch.tensor(last_token_indices, dtype=torch.long, device=self.device)
            generated = self.predict_next_tokens(input_ids, position_ids, logits_to_keep)
        except Exception:
            self._cache.abort_step()
            raise
        finally:
            for linear in self._linears:
                linear.decode = True

        self._cache.finish_step(prompt_lengths, prompts=prompts)
        return generated[0].tolist()

    def run_decode(self, tokens: list[list[int]]) -> list[list[int]]:
        input_ids = torch.tensor(tokens, device=self.device)
        tokens_per_request = input_ids.size(1)
        assert tokens_per_request > 0

        position_ids = self._cache.start_decode(tokens_per_request)
        try:
            generated = self._backend.run_decode(
                input_ids, position_ids, self._cache, self.predict_next_tokens,
            )
        except Exception:
            self._cache.abort_step()
            raise

        new_lengths = [length + tokens_per_request for length in self._cache.lengths]
        self._cache.finish_step(new_lengths)
        return generated.tolist()

    def rollback(self, rejected: int) -> None:
        self._cache.rollback(rejected)

    def keep_rows(self, rows: list[int]) -> None:
        self._cache.keep_rows(rows)

    def predict_next_tokens(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        logits_to_keep: int | torch.Tensor,
    ) -> torch.Tensor:
        cache_context = active_cache.set(self._cache)
        try:
            model_output = self.model(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=None,
                past_key_values=self._cache,
                use_cache=True,
                logits_to_keep=logits_to_keep,
            )
            next_token_ids = model_output.logits.argmax(dim=-1)
            return next_token_ids
        finally:
            active_cache.reset(cache_context)
