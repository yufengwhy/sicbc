#!/usr/bin/env python3
"""Parameter-efficient components for ESM-C affinity-model ablations."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class AblationRankingHead(nn.Module):
    """Fuse layer/residue views and emit ranking plus optional activity scores.

    The input is a flattened ``[batch, layers * views * d_model]`` tensor.
    Layer weights and view gates are intentionally small so the 84-sequence
    dataset does not have to fit another large model on top of ESM-C.
    """

    def __init__(
        self,
        d_model: int,
        n_layers: int,
        n_views: int = 4,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        activity_head: bool = False,
    ):
        super().__init__()
        if n_layers < 1 or n_views < 1:
            raise ValueError("n_layers and n_views must be positive")
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_views = n_views
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        self.view_bias = nn.Parameter(torch.zeros(n_views))
        self.view_norm = nn.LayerNorm(d_model)
        self.view_gate = nn.Linear(d_model, 1, bias=False)
        if hidden_dim <= 0:
            self.trunk = nn.LayerNorm(d_model)
            trunk_dim = d_model
        else:
            self.trunk = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Dropout(dropout),
                nn.Linear(d_model, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            trunk_dim = hidden_dim
        self.rank_output = nn.Linear(trunk_dim, 1)
        self.activity_output = nn.Linear(trunk_dim, 1) if activity_head else None

    def _fused_features(self, flat_views: torch.Tensor) -> torch.Tensor:
        expected = self.n_layers * self.n_views * self.d_model
        if flat_views.ndim != 2 or flat_views.shape[1] != expected:
            raise ValueError(
                f"Expected [batch,{expected}] flattened views, got "
                f"{tuple(flat_views.shape)}"
            )
        views = flat_views.float().reshape(
            flat_views.shape[0],
            self.n_layers,
            self.n_views,
            self.d_model,
        )
        layer_weights = self.layer_logits.softmax(dim=0)
        views = (views * layer_weights.view(1, -1, 1, 1)).sum(dim=1)
        present = views.abs().sum(dim=-1) > 0
        normalized = self.view_norm(views)
        gate_logits = self.view_gate(normalized).squeeze(-1) + self.view_bias
        gate_logits = gate_logits.masked_fill(~present, -1e4)
        gates = gate_logits.softmax(dim=-1)
        return (normalized * gates.unsqueeze(-1)).sum(dim=1)

    def features(self, flat_views: torch.Tensor) -> torch.Tensor:
        return self.trunk(self._fused_features(flat_views))

    def forward(self, flat_views: torch.Tensor) -> torch.Tensor:
        return self.rank_output(self.features(flat_views)).squeeze(-1)

    def predict_activity(self, flat_views: torch.Tensor) -> torch.Tensor:
        if self.activity_output is None:
            raise RuntimeError("This head was created without an activity output")
        return self.activity_output(self.features(flat_views)).squeeze(-1)

    def rank_and_activity(
        self,
        flat_views: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return both heads from the same fused representation/dropout draw."""
        if self.activity_output is None:
            raise RuntimeError("This head was created without an activity output")
        features = self.features(flat_views)
        return (
            self.rank_output(features).squeeze(-1),
            self.activity_output(features).squeeze(-1),
        )


class LoRALinear(nn.Module):
    """Frozen linear layer plus a trainable low-rank update."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float,
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        self.lora_a.to(device=base.weight.device, dtype=base.weight.dtype)
        self.lora_b.to(device=base.weight.device, dtype=base.weight.dtype)
        self.dropout = nn.Dropout(dropout)
        self.scaling = float(alpha) / rank
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.base(inputs) + self.lora_b(self.lora_a(self.dropout(inputs))) * self.scaling


LORA_TARGETS = (
    "attn.layernorm_qkv.1",
    "attn.out_proj",
    "ffn.1",
    "ffn.3",
)


def _replace_submodule(root: nn.Module, path: str, replacement: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], replacement)


def configure_lora(
    encoder: nn.Module,
    last_layers: int,
    rank: int,
    alpha: float,
    dropout: float,
) -> tuple[int, list[nn.Parameter], list[str]]:
    """Freeze ESM-C and inject LoRA into the last transformer blocks."""
    blocks = encoder.transformer.blocks
    if not 1 <= last_layers <= len(blocks):
        raise ValueError(
            f"last_layers must be in [1,{len(blocks)}], got {last_layers}"
        )
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    start = len(blocks) - last_layers
    injected: list[str] = []
    for block_index in range(start, len(blocks)):
        block = blocks[block_index]
        for target in LORA_TARGETS:
            module = block.get_submodule(target)
            if not isinstance(module, nn.Linear):
                raise TypeError(
                    f"Expected nn.Linear at block {block_index} {target}, "
                    f"found {type(module).__name__}"
                )
            _replace_submodule(
                block,
                target,
                LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout),
            )
            injected.append(f"transformer.blocks.{block_index}.{target}")
    for parameter in encoder.transformer.norm.parameters():
        parameter.requires_grad = True
    trainable = [parameter for parameter in encoder.parameters() if parameter.requires_grad]
    return start, trainable, injected
