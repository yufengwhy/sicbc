#!/usr/bin/env python3
"""Train a small pairwise ranking head on top of ESM-C embeddings."""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from tqdm import tqdm
except ModuleNotFoundError:
    def tqdm(iterable, **_kwargs):
        """Keep training functional when the optional progress-bar package is absent."""
        return iterable

from esmc_loader import load_esmc_model


class SequenceRecord:
    def __init__(self, sid: str, sequence: str, target: float):
        self.id = sid
        self.sequence = sequence.upper().replace(" ", "")
        self.target = target


class PairDataset(Dataset):
    def __init__(self, pairs: list[tuple[int, int, float]]):
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[int, int, float]:
        return self.pairs[idx]


class RankingHead(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        if hidden_dim <= 0:
            self.net = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        else:
            self.net = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Dropout(dropout),
                nn.Linear(d_model, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float()).squeeze(-1)


def load_records(
    path: Path,
    id_col: str,
    sequence_col: str,
    target_col: str,
    lower_is_better: bool,
    target_transform: str,
) -> list[SequenceRecord]:
    rows: list[SequenceRecord] = []
    with path.open() as f:
        reader = csv.DictReader(f)
        required = {sequence_col, target_col}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {sorted(missing)}")
        for i, row in enumerate(reader):
            raw_target = row.get(target_col, "").strip()
            seq = row.get(sequence_col, "").strip()
            if not raw_target or not seq:
                continue
            value = float(raw_target)
            if target_transform == "neglog10":
                if value <= 0:
                    raise ValueError("neglog10 target transform requires positive values")
                value = -math.log10(value)
            elif lower_is_better:
                value = -value
            sid = row.get(id_col, "").strip() if id_col in (reader.fieldnames or []) else ""
            rows.append(SequenceRecord(sid or f"seq_{i}", seq, value))
    if len(rows) < 3:
        raise ValueError("Need at least 3 labeled sequences for pairwise ranking")
    return rows


def make_pairs(records: list[SequenceRecord], min_delta: float, max_pairs: int | None, seed: int):
    pairs: list[tuple[int, int, float]] = []
    for i, j in itertools.combinations(range(len(records)), 2):
        diff = records[i].target - records[j].target
        if abs(diff) < min_delta:
            continue
        y = 1.0 if diff > 0 else -1.0
        pairs.append((i, j, y))
    rng = random.Random(seed)
    rng.shuffle(pairs)
    if max_pairs is not None and len(pairs) > max_pairs:
        pairs = pairs[:max_pairs]
    if not pairs:
        raise ValueError("No train pairs left after applying --min-delta")
    return pairs


def split_records(records: list[SequenceRecord], test_size: int, seed: int):
    idxs = list(range(len(records)))
    random.Random(seed).shuffle(idxs)
    test_size = min(max(test_size, 1), len(records) - 2)
    test = [records[i] for i in idxs[:test_size]]
    train = [records[i] for i in idxs[test_size:]]
    return train, test


def set_trainable_layers(model: nn.Module, unfreeze_last_layers: int) -> None:
    for p in model.parameters():
        p.requires_grad = False
    if unfreeze_last_layers <= 0:
        model.eval()
        return
    blocks = getattr(model.transformer, "blocks")
    n_blocks = len(blocks)
    start = max(0, n_blocks - unfreeze_last_layers)
    for block in blocks[start:]:
        for p in block.parameters():
            p.requires_grad = True
    model.train()


def mean_pool_embeddings(model, sequences: list[str], device: torch.device) -> torch.Tensor:
    tokens = model._tokenize(sequences).to(device)
    output = model.forward(sequence_tokens=tokens)
    emb = output.embeddings
    if emb is None:
        raise RuntimeError("ESM-C did not return embeddings")
    pad_id = model.tokenizer.pad_token_id
    mask = tokens != pad_id
    if tokens.shape[1] > 2:
        mask[:, 0] = False
        lengths = mask.sum(dim=1)
        last_idx = lengths.clamp(max=tokens.shape[1] - 1)
        mask[torch.arange(tokens.shape[0], device=device), last_idx] = False
    denom = mask.sum(dim=1).clamp_min(1).unsqueeze(-1)
    return (emb * mask.unsqueeze(-1)).sum(dim=1) / denom


def precompute_embeddings(model, records: list[SequenceRecord], batch_size: int, device: torch.device):
    chunks: list[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for start in tqdm(range(0, len(records), batch_size), desc="Embedding train sequences"):
            batch = records[start : start + batch_size]
            emb = mean_pool_embeddings(model, [r.sequence for r in batch], device)
            chunks.append(emb.float().cpu())
    return torch.cat(chunks, dim=0)


def corr_metrics(y_true: list[float], y_pred: list[float]) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        from scipy.stats import kendalltau, spearmanr

        out["spearman"] = float(spearmanr(y_true, y_pred).statistic)
        out["kendall"] = float(kendalltau(y_true, y_pred).statistic)
    except Exception:
        out["spearman"] = float("nan")
        out["kendall"] = float("nan")
    return out


def pairwise_accuracy(y_true: list[float], y_pred: list[float]) -> float:
    ok = 0
    total = 0
    for i, j in itertools.combinations(range(len(y_true)), 2):
        true_diff = y_true[i] - y_true[j]
        pred_diff = y_pred[i] - y_pred[j]
        if true_diff == 0:
            continue
        total += 1
        ok += int(true_diff * pred_diff > 0)
    return ok / total if total else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pairwise ranking fine-tuning for ESM-C sequence scores")
    parser.add_argument("--input", type=Path, required=True, help="CSV with id, sequence and affinity columns")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="esmc_600m", choices=["esmc_300m", "esmc_600m"])
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "esmc_600m_2024_12_v0.pth",
    )
    parser.add_argument("--id-col", default="id")
    parser.add_argument("--sequence-col", default="sequence")
    parser.add_argument("--target-col", default="affinity")
    parser.add_argument("--lower-is-better", action="store_true", help="Use for raw Kd/IC50 values")
    parser.add_argument("--target-transform", choices=["none", "neglog10"], default="none")
    parser.add_argument("--test-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--embed-batch-size", type=int, default=8)
    parser.add_argument("--head-hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--unfreeze-last-layers",
        type=int,
        default=0,
        help="0 trains only the ranking head; try 2 or 4 for small-data fine-tuning",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    records = load_records(
        args.input,
        args.id_col,
        args.sequence_col,
        args.target_col,
        args.lower_is_better,
        args.target_transform,
    )
    train_records, test_records = split_records(records, args.test_size, args.seed)
    train_pairs = make_pairs(train_records, args.min_delta, args.max_pairs, args.seed)

    encoder_dtype = "fp32" if args.unfreeze_last_layers > 0 else "auto"
    model = load_esmc_model(args.model, checkpoint=args.checkpoint, device=device, dtype=encoder_dtype)
    set_trainable_layers(model, args.unfreeze_last_layers)
    head = RankingHead(model.embed.embedding_dim, args.head_hidden_dim, args.dropout).to(device)

    param_groups = [{"params": head.parameters(), "lr": args.head_lr}]
    encoder_params = [p for p in model.parameters() if p.requires_grad]
    if encoder_params:
        param_groups.append({"params": encoder_params, "lr": args.encoder_lr})
    optim = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    print(f"Loaded {len(records)} labeled sequences")
    print(f"Train sequences: {len(train_records)}; test sequences: {len(test_records)}")
    print(f"Train pairs: {len(train_pairs)}; unfreeze_last_layers={args.unfreeze_last_layers}")

    frozen_encoder = args.unfreeze_last_layers <= 0
    train_emb = None
    if frozen_encoder:
        train_emb = precompute_embeddings(model, train_records, args.embed_batch_size, device).to(device)

    loader = DataLoader(PairDataset(train_pairs), batch_size=args.batch_size, shuffle=True)
    for epoch in range(1, args.epochs + 1):
        head.train()
        total_loss = 0.0
        n_items = 0
        for i, j, y in loader:
            y = y.to(device).float()
            if frozen_encoder:
                assert train_emb is not None
                emb_i = train_emb[i.to(device)]
                emb_j = train_emb[j.to(device)]
            else:
                seq_i = [train_records[int(x)].sequence for x in i]
                seq_j = [train_records[int(x)].sequence for x in j]
                emb_i = mean_pool_embeddings(model, seq_i, device)
                emb_j = mean_pool_embeddings(model, seq_j, device)
            score_i = head(emb_i)
            score_j = head(emb_j)
            loss = F.softplus(-y * (score_i - score_j)).mean()

            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            if encoder_params:
                torch.nn.utils.clip_grad_norm_(encoder_params, 1.0)
            optim.step()

            total_loss += float(loss.item()) * len(y)
            n_items += len(y)
        print(f"epoch={epoch:03d} loss={total_loss / max(1, n_items):.5f}")

    head.eval()
    model.eval()
    y_true = [r.target for r in test_records]
    with torch.no_grad():
        test_emb = precompute_embeddings(model, test_records, args.embed_batch_size, device).to(device)
        y_pred = head(test_emb).detach().cpu().tolist()

    metrics = corr_metrics(y_true, y_pred)
    metrics["pairwise_accuracy"] = pairwise_accuracy(y_true, y_pred)
    print(
        "test metrics: "
        + ", ".join(f"{k}={v:.4f}" if v == v else f"{k}=nan" for k, v in metrics.items())
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": args.model,
            "checkpoint": str(args.checkpoint),
            "head_state_dict": head.state_dict(),
            "unfreeze_last_layers": args.unfreeze_last_layers,
            "metrics": metrics,
        },
        args.output_dir / "pairwise_ranker.pt",
    )
    rows = [
        {"id": r.id, "target": f"{r.target:.8g}", "pred_score": f"{p:.8g}", "sequence": r.sequence}
        for r, p in sorted(zip(test_records, y_pred), key=lambda x: x[1], reverse=True)
    ]
    with (args.output_dir / "test_predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "target", "pred_score", "sequence"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote model and test predictions -> {args.output_dir}")


if __name__ == "__main__":
    main()
