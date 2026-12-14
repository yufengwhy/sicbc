#!/usr/bin/env python3
"""Utilities for loading local ESM-C checkpoints."""

from __future__ import annotations

import glob
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn


ESMC_SPECS = {
    "esmc_300m": {"d_model": 960, "n_heads": 15, "n_layers": 30},
    "esmc_600m": {"d_model": 1152, "n_heads": 18, "n_layers": 36},
}


class ESMCTokenizer:
    """Minimal official ESM-C residue tokenizer for local HF checkpoints."""

    _vocab = {
        "<cls>": 0,
        "<pad>": 1,
        "<eos>": 2,
        "<unk>": 3,
        "L": 4,
        "A": 5,
        "G": 6,
        "V": 7,
        "S": 8,
        "E": 9,
        "R": 10,
        "T": 11,
        "I": 12,
        "D": 13,
        "P": 14,
        "K": 15,
        "Q": 16,
        "N": 17,
        "F": 18,
        "Y": 19,
        "M": 20,
        "H": 21,
        "W": 22,
        "C": 23,
        "X": 24,
        "B": 25,
        "U": 26,
        "Z": 27,
        "O": 28,
        ".": 29,
        "-": 30,
        "|": 31,
        "<mask>": 32,
    }
    pad_token_id = 1

    def encode(self, sequence: str) -> list[int]:
        unknown = self._vocab["<unk>"]
        return [
            self._vocab["<cls>"],
            *(self._vocab.get(residue, unknown) for residue in sequence),
            self._vocab["<eos>"],
        ]


@dataclass
class ESMCOutput:
    sequence_logits: torch.Tensor
    embeddings: torch.Tensor
    hidden_states: torch.Tensor


class LocalHFESMC(nn.Module):
    """Native ESM-C layers with the lightweight interface used by the ranker."""

    def __init__(self, d_model: int, n_heads: int, n_layers: int):
        super().__init__()
        from esm.layers.regression_head import RegressionHead
        from esm.layers.transformer_stack import TransformerStack

        self.tokenizer = ESMCTokenizer()
        self.embed = nn.Embedding(64, d_model)
        self.transformer = TransformerStack(
            d_model,
            n_heads,
            None,
            n_layers,
            n_layers_geom=0,
            use_flash_attn=False,
        )
        self.sequence_head = RegressionHead(d_model, 64)

    def _tokenize(self, sequences: list[str]) -> torch.Tensor:
        encoded = [self.tokenizer.encode(sequence) for sequence in sequences]
        max_length = max(map(len, encoded))
        tokens = torch.full(
            (len(encoded), max_length),
            self.tokenizer.pad_token_id,
            dtype=torch.long,
        )
        for row, ids in enumerate(encoded):
            tokens[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        return tokens

    def forward(self, sequence_tokens: torch.Tensor) -> ESMCOutput:
        sequence_id = sequence_tokens != self.tokenizer.pad_token_id
        hidden = self.embed(sequence_tokens)
        transformer_output = self.transformer(
            hidden,
            sequence_id=sequence_id,
        )
        if len(transformer_output) == 3:
            hidden, _, hidden_states = transformer_output
        elif len(transformer_output) == 4:
            hidden, _, hidden_states, _ = transformer_output
        else:
            raise RuntimeError(
                "Unexpected ESM TransformerStack output length: "
                f"{len(transformer_output)}"
            )
        return ESMCOutput(
            sequence_logits=self.sequence_head(hidden),
            embeddings=hidden,
            hidden_states=torch.stack(hidden_states, dim=0),
        )


def _remap_hf_key(key: str) -> str | None:
    """Map Biohub HF ESM-C parameter names to native ESM names."""
    mapped = re.sub(r"^esmc\.", "", key)
    if mapped.endswith("_extra_state"):
        return None
    mapped = re.sub(r"^lm_head\.", "sequence_head.", mapped)
    mapped = mapped.replace(
        "attn.layernorm_qkv.layer_norm_weight",
        "attn.layernorm_qkv.0.weight",
    )
    mapped = mapped.replace(
        "attn.layernorm_qkv.layer_norm_bias",
        "attn.layernorm_qkv.0.bias",
    )
    mapped = re.sub(
        r"attn\.layernorm_qkv\.weight$",
        "attn.layernorm_qkv.1.weight",
        mapped,
    )
    mapped = mapped.replace("ffn.layer_norm_weight", "ffn.0.weight")
    mapped = mapped.replace("ffn.layer_norm_bias", "ffn.0.bias")
    mapped = mapped.replace("ffn.fc1_weight", "ffn.1.weight")
    mapped = mapped.replace("ffn.fc2_weight", "ffn.3.weight")
    return mapped


def _load_hf_directory(model_name: str, checkpoint: Path) -> LocalHFESMC:
    from safetensors.torch import load_file

    if model_name not in ESMC_SPECS:
        raise ValueError(f"Unsupported ESM-C model name: {model_name}")
    shards = sorted(glob.glob(str(checkpoint / "*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found under: {checkpoint}")
    spec = ESMC_SPECS[model_name]
    with torch.device("cpu"):
        model = LocalHFESMC(**spec)
    state_dict = {}
    for shard in shards:
        for key, value in load_file(shard).items():
            mapped = _remap_hf_key(key)
            if mapped is not None:
                state_dict[mapped] = value
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "HF-to-native ESM-C key mismatch: "
            f"{len(missing)} missing {missing[:5]}, "
            f"{len(unexpected)} unexpected {unexpected[:5]}"
        )
    return model.eval()


def load_esmc_model(
    model_name: str,
    checkpoint: str | Path | None = None,
    device: str | torch.device = "cpu",
    dtype: str = "auto",
    use_flash_attn: bool = True,
):
    """Load ESM-C from the registry, a native .pth, or an HF directory."""
    device = torch.device(device)
    if checkpoint is None:
        from esm.models.esmc import ESMC

        model = ESMC.from_pretrained(model_name, device=device)
    else:
        if model_name not in ESMC_SPECS:
            raise ValueError(f"Unsupported ESM-C model name: {model_name}")
        checkpoint_path = Path(checkpoint)
        if checkpoint_path.is_dir():
            model = _load_hf_directory(model_name, checkpoint_path).to(device)
        else:
            from esm.models.esmc import ESMC
            from esm.tokenization import get_esmc_model_tokenizers

            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"ESM-C checkpoint not found: {checkpoint_path}"
                )
            spec = ESMC_SPECS[model_name]
            with torch.device("cpu"):
                model = ESMC(
                    **spec,
                    tokenizer=get_esmc_model_tokenizers(),
                    use_flash_attn=use_flash_attn,
                ).eval()
            try:
                state_dict = torch.load(
                    checkpoint_path,
                    map_location="cpu",
                    mmap=True,
                )
            except TypeError:
                state_dict = torch.load(checkpoint_path, map_location="cpu")
            model.load_state_dict(state_dict)
            model = model.to(device)

    if dtype == "auto":
        dtype = "bf16" if device.type == "cuda" else "fp32"
    if dtype == "bf16":
        model = model.to(torch.bfloat16)
    elif dtype == "fp16":
        model = model.to(torch.float16)
    elif dtype != "fp32":
        raise ValueError(f"Unsupported dtype: {dtype}")
    return model
