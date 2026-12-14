"""Model and pooling functions from the KD79 Seed 7 scoring pipeline."""
import sys
from pathlib import Path
import torch
import torch.nn as nn


class RankingHead(nn.Module):
    def __init__(
        self,
        d_model: int,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_dim <= 0:
            self.net = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, 1),
            )
        else:
            self.net = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Dropout(dropout),
                nn.Linear(d_model, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs.float()).squeeze(-1)


def load_model(
    source_root: Path,
    esmc_checkpoint: Path,
    model_checkpoint: Path,
    device: torch.device,
    model_dtype: str,
):
    sys.path.insert(0, str(source_root))
    from esmc_loader import load_esmc_model

    payload = torch.load(
        model_checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    if payload.get("pool_region") != "variable":
        raise ValueError("Checkpoint must use variable pooling")
    if int(payload.get("unfreeze_last_layers", 0)) != 2:
        raise ValueError("Expected a last-two-layer checkpoint")
    encoder = load_esmc_model(
        str(payload.get("model", "esmc_600m")),
        checkpoint=esmc_checkpoint,
        device=device,
        dtype=model_dtype,
        use_flash_attn=False,
    ).eval()
    parameters = dict(encoder.named_parameters())
    with torch.no_grad():
        for name, value in payload["encoder_trainable_state_dict"].items():
            parameter = parameters[name]
            parameter.copy_(
                value.to(
                    device=parameter.device,
                    dtype=parameter.dtype,
                )
            )

    head_state = payload["head_state_dict"]
    d_model = int(head_state["net.0.weight"].numel())
    hidden_dim = (
        int(head_state["net.2.weight"].shape[0])
        if "net.2.weight" in head_state
        and head_state["net.2.weight"].ndim == 2
        else 0
    )
    head = RankingHead(
        d_model,
        int(payload.get("head_hidden_dim", hidden_dim)),
        float(payload.get("dropout", 0.1)),
    ).to(device)
    head.load_state_dict(head_state)
    head.eval()
    for module in (encoder, head):
        for parameter in module.parameters():
            parameter.requires_grad = False
    calibration_std = max(
        float(payload.get("score_calibration_std", 1.0)),
        1e-6,
    )
    return encoder, head, calibration_std, payload


def score_raw(
    encoder,
    head,
    sequences: list[str],
    positions_one_based: list[int],
    device: torch.device,
) -> torch.Tensor:
    tokens = encoder._tokenize(sequences).to(device)
    sequence_mask = tokens != encoder.tokenizer.pad_token_id
    chain_id = torch.ones_like(tokens, dtype=torch.int64)
    hidden = encoder.embed(tokens)
    for block in encoder.transformer.blocks:
        hidden = block(hidden, sequence_mask, None, None, chain_id)
    hidden = encoder.transformer.norm(hidden)
    indices = torch.tensor(
        positions_one_based,
        device=device,
        dtype=torch.long,
    )
    pooled = hidden.index_select(1, indices).mean(dim=1)
    return head(pooled).flatten().float()
