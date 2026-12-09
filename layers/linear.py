"""FP32 prefill and INT8 decode projections."""

from typing import Any

import torch
from torch import nn

from test_engine.kernels.neon import Matmul


class DecodeLinear(nn.Module):
    packed: torch.Tensor
    scale: torch.Tensor

    def __init__(self, linear: nn.Linear, matmul: Matmul) -> None:
        super().__init__()
        self.linear = linear
        self.matmul = matmul
        weight = linear.weight.detach()
        scale = weight.abs().amax(dim=1).clamp_min(1e-8) / 127
        packed = (weight / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        self.register_buffer("scale", scale)
        self.register_buffer("packed", packed.contiguous())
        self.decode = False

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if not self.decode:
            return self.linear(hidden)

        rows = hidden.reshape(-1, hidden.size(-1))
        output = self.matmul(rows, self.packed, self.scale)
        if self.linear.bias is not None:
            output.add_(self.linear.bias)
            
        return output.reshape(*hidden.shape[:-1], output.size(-1))


class _FusedMLP(nn.Module):
    def __init__(self, mlp: Any, matmul: Matmul) -> None:
        super().__init__()
        gate, up = mlp.gate_proj, mlp.up_proj
        weight = torch.cat((gate.weight.detach(), up.weight.detach()))
        fused = nn.Linear(weight.size(1), weight.size(0), bias=False, device="meta")
        fused.weight = nn.Parameter(weight, requires_grad=False)
        if gate.bias is not None:
            fused.bias = nn.Parameter(torch.cat((gate.bias, up.bias)), requires_grad=False)
        self.gate_up = DecodeLinear(fused, matmul)
        self.down = DecodeLinear(mlp.down_proj, matmul)
        self.activation = mlp.act_fn

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(hidden).chunk(2, dim=-1)
        return self.down(self.activation(gate) * up)


def install_decode_linears(model: Any, matmul: Matmul) -> list[DecodeLinear]:
    head = DecodeLinear(model.lm_head, matmul)
    model.lm_head = head
    linears = [head]
    for layer in model.model.layers:
        mlp = _FusedMLP(layer.mlp, matmul)
        layer.mlp = mlp
        linears.extend((mlp.gate_up, mlp.down))
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            linear = DecodeLinear(getattr(layer.self_attn, name), matmul)
            setattr(layer.self_attn, name, linear)
            linears.append(linear)
            
    return linears
