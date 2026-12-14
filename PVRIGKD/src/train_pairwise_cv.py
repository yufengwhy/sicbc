#!/usr/bin/env python3
"""Five-fold OOF pairwise ranking with strict assay groups and sequence clustering."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
except ModuleNotFoundError:
    # Fold/pair dry-runs only need pandas/numpy. Keep them usable on data-prep
    # machines without the multi-GB torch/ESM-C environment.
    torch = None
    F = None
    DataLoader = None
    WeightedRandomSampler = None

    class Dataset:  # type: ignore[no-redef]
        pass

try:
    from scipy.stats import kendalltau, spearmanr
except ModuleNotFoundError:
    kendalltau = None
    spearmanr = None

load_esmc_model = None
RankingHead = None
mean_pool_embeddings = None

# Residue indices (0-based) to pool over per sequence. None => standard mean pooling.
REGION_BY_SEQUENCE: dict[str, set[int]] | None = None
CDR_BY_SEQUENCE: dict[str, set[int]] = {}
MODEL_VARIANT = "m0"
ACTIVITY_BY_INDEX: list[float] = []
PUBLICATION_PATTERN = re.compile(r"\b(?:WO|EP|CN)\d+[A-Z]\d?\b", re.IGNORECASE)


def source_documents(group: pd.DataFrame) -> set[str]:
    """Extract actual publication identifiers, falling back to family labels."""
    documents: set[str] = set()
    if "数据来源" in group.columns:
        for value in group["数据来源"].astype(str):
            documents.update(match.upper() for match in PUBLICATION_PATTERN.findall(value))
    if not documents and "patent_family" in group.columns:
        documents.update(group["patent_family"].astype(str))
    return documents


def load_region_masks(
    mode: str,
    cdr_mask_file: Path,
    records: pd.DataFrame,
) -> dict[str, set[int]] | None:
    """Build the residue-index pooling mask per sequence for the chosen region mode."""
    if mode == "mean":
        return None
    if not cdr_mask_file.exists():
        raise FileNotFoundError(
            f"CDR mask file not found: {cdr_mask_file}. Run annotate_cdr.py first."
        )
    raw = json.loads(cdr_mask_file.read_text())
    cdr_region: dict[str, set[int]] = {}
    for sequence, info in raw.items():
        cdr_region[sequence] = set(int(i) for i in info.get("cdr", []))
    global CDR_BY_SEQUENCE
    CDR_BY_SEQUENCE = cdr_region

    if mode == "cdr":
        return cdr_region

    # Positions that vary within each comparison group (equal-length groups only),
    # relative to a fixed group reference (not pair-specific), so each sequence
    # keeps a single, comparison-independent score. Humanization challenge groups
    # are split by lineage because their parent scaffolds have different lengths
    # and "variable position" is only meaningful within one scaffold.
    variable_region: dict[str, set[int]] = {}
    grouping = ["pool_group_id" if "pool_group_id" in records.columns else "comparison_group_id"]
    if {"eval_set", "lineage"}.issubset(records.columns):
        records = records.copy()
        records["_variable_subgroup"] = np.where(
            records["eval_set"].eq("humanization_challenge"),
            records["lineage"].astype(str),
            "standard",
        )
        grouping.append("_variable_subgroup")
    for _group_key, group in records.groupby(grouping):
        sequences = list(dict.fromkeys(group["sequence"].astype(str)))
        if len(sequences) < 2:
            continue
        length = len(sequences[0])
        if any(len(s) != length for s in sequences):
            continue
        for position in range(length):
            if len({s[position] for s in sequences}) > 1:
                for s in sequences:
                    variable_region.setdefault(s, set()).add(position)

    if mode == "variable":
        return variable_region

    if mode == "cdr_plus_variable":
        region: dict[str, set[int]] = {s: set(v) for s, v in cdr_region.items()}
        for s, positions in variable_region.items():
            region.setdefault(s, set()).update(positions)
        return region

    raise ValueError(f"Unknown pool-region mode: {mode}")


def build_token_pool_mask(
    tokens: torch.Tensor,
    encoder,
    sequences: list[str],
    device: torch.device,
) -> torch.Tensor:
    """Token-level boolean pooling mask honoring the optional CDR/variable region."""
    valid = valid_residue_token_mask(tokens, encoder)

    if REGION_BY_SEQUENCE is None:
        return valid

    return region_token_mask(
        valid,
        sequences,
        REGION_BY_SEQUENCE,
        fallback_to_valid=True,
    )


def valid_residue_token_mask(tokens: torch.Tensor, encoder) -> torch.Tensor:
    """Mask amino-acid tokens while excluding BOS, EOS, and padding."""
    pad_id = encoder.tokenizer.pad_token_id
    valid = tokens != pad_id
    valid[:, 0] = False  # drop BOS
    lengths = (tokens != pad_id).sum(dim=1)
    # ``lengths`` is the first padding position in a mixed-length batch;
    # the actual EOS token is immediately before it.
    eos_indices = (lengths - 1).clamp(min=0, max=tokens.shape[1] - 1)
    valid[torch.arange(tokens.shape[0], device=tokens.device), eos_indices] = False
    return valid


def region_token_mask(
    valid: torch.Tensor,
    sequences: list[str],
    region_by_sequence: dict[str, set[int]],
    fallback_to_valid: bool,
) -> torch.Tensor:
    """Convert residue-index regions to token masks with optional mean fallback."""
    mask = torch.zeros_like(valid)
    for row, sequence in enumerate(sequences):
        region = region_by_sequence.get(sequence)
        if not region:
            if fallback_to_valid:
                mask[row] = valid[row]
            continue
        for residue_index in region:
            token_position = residue_index + 1  # shift for BOS
            if token_position < valid.shape[1] and bool(valid[row, token_position]):
                mask[row, token_position] = True
        if not bool(mask[row].any()):
            if fallback_to_valid:
                mask[row] = valid[row]
    return mask


def masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool token states; empty regions become an all-zero missing view."""
    denominator = mask.sum(dim=1).unsqueeze(-1)
    pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / denominator.clamp_min(1)
    return torch.where(denominator > 0, pooled, torch.zeros_like(pooled))


def multi_view_embeddings(
    hidden_layers: list[torch.Tensor],
    tokens: torch.Tensor,
    encoder,
    sequences: list[str],
) -> torch.Tensor:
    """Flatten global/CDR/variable/BOS views for each selected ESM-C layer."""
    valid = valid_residue_token_mask(tokens, encoder)
    cdr_mask = region_token_mask(
        valid,
        sequences,
        CDR_BY_SEQUENCE,
        fallback_to_valid=False,
    )
    variable_mask = region_token_mask(
        valid,
        sequences,
        REGION_BY_SEQUENCE or {},
        fallback_to_valid=False,
    )
    flattened_layers = []
    for hidden in hidden_layers:
        views = [
            masked_mean(hidden, valid),
            masked_mean(hidden, cdr_mask),
            masked_mean(hidden, variable_mask),
            hidden[:, 0],
        ]
        flattened_layers.append(torch.cat(views, dim=-1))
    return torch.cat(flattened_layers, dim=-1)


def pool_embeddings(encoder, sequences: list[str], device: torch.device) -> torch.Tensor:
    """Frozen mean/region pooling over ESM-C residue embeddings."""
    tokens = encoder._tokenize(sequences).to(device)
    output = encoder.forward(sequence_tokens=tokens)
    emb = output.embeddings
    if emb is None:
        raise RuntimeError("ESM-C did not return embeddings")
    pool_mask = build_token_pool_mask(tokens, encoder, sequences, device)
    denom = pool_mask.sum(dim=1).clamp_min(1).unsqueeze(-1)
    return (emb * pool_mask.unsqueeze(-1)).sum(dim=1) / denom


# Pair: (left_idx, right_idx, soft_p, comparison_group_id)
# soft_p = sigmoid((activity_left - activity_right) / tau) ∈ (0, 1):
# probability that left is stronger. The historical ``pKD`` column is retained
# as a backward-compatible numeric activity-label alias.
PairRecord = tuple[int, int, float, str]
ListwiseGroupRecord = tuple[list[int], list[float], str, str]


class IndexedPairDataset(Dataset):
    def __init__(self, pairs: list[PairRecord]):
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[int, int, float]:
        i, j, soft_p, _ = self.pairs[index]
        return i, j, soft_p


def soft_pair_probability(
    delta_activity: float,
    tau: float,
    function: str = "sigmoid",
    scale: float = 2.5,
) -> float:
    """Return P(left stronger) for the selected activity-difference mapping.

    Convex mappings reproduce the prior function-sweep definitions:
    r = min(|delta_activity| / scale, 1), p = 0.5 + sign(delta) * 0.5*g(r).
    """
    if function == "sigmoid":
        if tau <= 0:
            raise ValueError("pair tau must be positive")
        return float(1.0 / (1.0 + math.exp(-delta_activity / tau)))
    if scale <= 0:
        raise ValueError("soft-label scale must be positive")

    r = min(abs(delta_activity) / scale, 1.0)
    if function == "linear":
        transformed = r
    elif function.startswith("power_"):
        power = float(function.removeprefix("power_").replace("_", "."))
        transformed = r**power
    elif function == "cosine_convex":
        transformed = 1.0 - math.cos(0.5 * math.pi * r)
    elif function.startswith("exp_beta_"):
        beta = float(function.removeprefix("exp_beta_").replace("_", "."))
        transformed = math.expm1(beta * r) / math.expm1(beta)
    else:
        raise ValueError(f"Unknown soft-label function: {function}")

    signed = math.copysign(transformed, delta_activity) if delta_activity else 0.0
    return float(0.5 + 0.5 * signed)


def pairwise_soft_loss(delta: torch.Tensor, soft_p: torch.Tensor) -> torch.Tensor:
    """Soft logistic ranking loss with soft target p = P(left > right)."""
    # p * softplus(-Δ) + (1-p) * softplus(+Δ)
    return soft_p * F.softplus(-delta) + (1.0 - soft_p) * F.softplus(delta)


def within_identity_threshold(a: str, b: str, threshold: float) -> bool:
    """Return whether normalized Levenshtein identity is at least threshold."""
    max_len = max(len(a), len(b))
    max_distance = math.floor((1.0 - threshold) * max_len + 1e-9)
    if abs(len(a) - len(b)) > max_distance:
        return False
    if max_distance == 0:
        return a == b

    inf = max_distance + 1
    previous = {j: j for j in range(0, min(len(b), max_distance) + 1)}
    for i, aa in enumerate(a, 1):
        start = max(0, i - max_distance)
        end = min(len(b), i + max_distance)
        current: dict[int, int] = {}
        for j in range(start, end + 1):
            if j == 0:
                current[j] = i
                continue
            deletion = previous.get(j, inf) + 1
            insertion = current.get(j - 1, inf) + 1
            substitution = previous.get(j - 1, inf) + (aa != b[j - 1])
            current[j] = min(deletion, insertion, substitution)
        if min(current.values(), default=inf) > max_distance:
            return False
        previous = current
    return previous.get(len(b), inf) <= max_distance


def cluster_sequences(sequence_by_id: dict[str, str], threshold: float) -> dict[str, str]:
    ids = sorted(sequence_by_id)
    parent = list(range(len(ids)))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = root(left), root(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for i, left_id in enumerate(ids):
        for j in range(i):
            right_id = ids[j]
            if within_identity_threshold(sequence_by_id[left_id], sequence_by_id[right_id], threshold):
                union(i, j)

    root_to_cluster: dict[int, str] = {}
    assignment: dict[str, str] = {}
    for i, sequence_id in enumerate(ids):
        cluster_root = root(i)
        cluster_id = root_to_cluster.setdefault(cluster_root, f"cluster_{len(root_to_cluster):03d}")
        assignment[sequence_id] = cluster_id
    return assignment


def assign_clusters_to_folds(
    records: pd.DataFrame,
    cluster_by_sequence: dict[str, str],
    n_folds: int,
    seed: int,
) -> dict[str, int]:
    cluster_sequences_map: dict[str, set[str]] = defaultdict(set)
    cluster_family_counts: dict[str, Counter[str]] = defaultdict(Counter)
    sequence_families = (
        records.groupby("sequence_id")["patent_family"].apply(lambda values: set(values)).to_dict()
    )
    for sequence_id, cluster_id in cluster_by_sequence.items():
        cluster_sequences_map[cluster_id].add(sequence_id)
        for family in sequence_families.get(sequence_id, set()):
            cluster_family_counts[cluster_id][family] += 1

    family_totals: Counter[str] = Counter()
    for sequence_id, families in sequence_families.items():
        for family in families:
            family_totals[family] += 1
    target_total = len(cluster_by_sequence) / n_folds
    family_targets = {family: count / n_folds for family, count in family_totals.items()}

    fold_sizes = [0] * n_folds
    fold_family_counts = [Counter() for _ in range(n_folds)]
    cluster_to_fold: dict[str, int] = {}
    rng = random.Random(seed)
    clusters = list(cluster_sequences_map)
    rng.shuffle(clusters)
    clusters.sort(
        key=lambda cluster: (
            len(cluster_sequences_map[cluster]),
            sum(cluster_family_counts[cluster].values()),
        ),
        reverse=True,
    )
    for cluster in clusters:
        size = len(cluster_sequences_map[cluster])
        candidates = []
        for fold in range(n_folds):
            total_cost = ((fold_sizes[fold] + size) / max(target_total, 1.0)) ** 2
            family_cost = 0.0
            for family, count in cluster_family_counts[cluster].items():
                target = max(family_targets[family], 1.0)
                family_cost += ((fold_family_counts[fold][family] + count) / target) ** 2
            candidates.append((total_cost + family_cost, fold_sizes[fold], fold))
        _, _, chosen = min(candidates)
        cluster_to_fold[cluster] = chosen
        fold_sizes[chosen] += size
        fold_family_counts[chosen].update(cluster_family_counts[cluster])

    return {
        sequence_id: cluster_to_fold[cluster_id]
        for sequence_id, cluster_id in cluster_by_sequence.items()
    }


def build_pairs(
    records: pd.DataFrame,
    allowed_sequences: set[str],
    sequence_index: dict[str, int],
    pair_tau: float,
    soft_label_function: str = "sigmoid",
    soft_label_scale: float = 2.5,
    allowed_eval_sets: set[str] | None = None,
    include_transitive_pairs: bool = True,
    min_delta: float = 0.0,
    patent_local_pairs: bool = False,
) -> list[PairRecord]:
    """Build soft-weighted within-group pairs and optional fold-local transitive pairs.

    Direct pairs: every distinct-sequence pair in a comparison group gets
    soft_p = sigmoid((activity_i - activity_j) / pair_tau). No hard |Δ| filter unless
    ``min_delta > 0`` (legacy / ablation).

    Bridge edges for graph closure still require a nonzero signed difference.
    """
    pairs: list[PairRecord] = []
    seen: set[tuple[int, int, str]] = set()
    subset = records[records["sequence_id"].isin(allowed_sequences)]
    if allowed_eval_sets is not None and "eval_set" in subset.columns:
        subset = subset[subset["eval_set"].isin(allowed_eval_sets)]
    if "metric" not in subset.columns:
        subset = subset.assign(metric="KD")
    if patent_local_pairs and "patent_family" not in subset.columns:
        raise ValueError("--patent-local-pairs requires a patent_family column")

    adjacency_by_scope: dict[
        tuple[str, str], dict[str, set[tuple[str, str]]]
    ] = defaultdict(
        lambda: defaultdict(set)
    )
    direct_by_scope: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)

    grouping: str | list[str] = "comparison_group_id"
    if patent_local_pairs:
        grouping = ["patent_family", "comparison_group_id"]
    for group_key, group in subset.groupby(grouping):
        if patent_local_pairs:
            patent_family, group_id = group_key
            scope_key = (str(patent_family), str(group["metric"].iloc[0]))
            pair_group_id = (
                f"patent_group::{patent_family}::{group_id}"
            )
        else:
            group_id = group_key
            scope_key = ("", str(group["metric"].iloc[0]))
            pair_group_id = str(group_id)
        metrics = set(group["metric"].astype(str))
        if len(metrics) != 1:
            raise ValueError(
                f"Comparison group {group_id!r} mixes affinity metrics: {sorted(metrics)}"
            )
        metric = next(iter(metrics))
        scope_key = (scope_key[0], metric)
        documents = source_documents(group)
        rows = list(group.itertuples(index=False))
        for left, right in itertools.combinations(rows, 2):
            if left.sequence_id == right.sequence_id:
                continue
            delta = float(left.pKD) - float(right.pKD)
            if abs(delta) < min_delta:
                continue
            i = sequence_index[left.sequence_id]
            j = sequence_index[right.sequence_id]
            soft_p = soft_pair_probability(
                delta,
                pair_tau,
                soft_label_function,
                soft_label_scale,
            )
            key = (min(i, j), max(i, j), pair_group_id)
            if key in seen:
                continue
            seen.add(key)
            pairs.append((i, j, soft_p, pair_group_id))

            if delta == 0:
                continue
            better = str(left.sequence_id if delta > 0 else right.sequence_id)
            worse = str(right.sequence_id if delta > 0 else left.sequence_id)
            for document in documents:
                adjacency_by_scope[scope_key][better].add((worse, document))
            direct_by_scope[scope_key].add((better, worse))

    if not include_transitive_pairs:
        return pairs

    for (patent_family, metric), adjacency in adjacency_by_scope.items():
        direct = direct_by_scope[(patent_family, metric)]
        scope_rows = subset[subset["metric"].astype(str) == metric]
        if patent_local_pairs:
            scope_rows = scope_rows[
                scope_rows["patent_family"].astype(str) == patent_family
            ]
        nodes = set(scope_rows["sequence_id"])
        reachable: set[tuple[str, str]] = set()
        cross_document_reachable: set[tuple[str, str]] = set()
        for source in nodes:
            pending = [
                (target, frozenset((document,)))
                for target, document in adjacency.get(str(source), set())
            ]
            visited: set[tuple[str, frozenset[str]]] = set()
            while pending:
                target, documents = pending.pop()
                state = (target, documents)
                if target == source or state in visited:
                    continue
                visited.add(state)
                reachable.add((str(source), target))
                if len(documents) >= 2:
                    cross_document_reachable.add((str(source), target))
                pending.extend(
                    (next_target, documents | frozenset((next_document,)))
                    for next_target, next_document in adjacency.get(target, set())
                )

        directly_compared = {
            frozenset((better, worse)) for better, worse in direct
        }
        inferred = sorted(
            (better, worse)
            for better, worse in cross_document_reachable
            if (worse, better) not in reachable
            and frozenset((better, worse)) not in directly_compared
        )
        group_id = (
            f"bridge_graph::{patent_family}::{metric}"
            if patent_local_pairs
            else f"bridge_graph::{metric}"
        )
        for better, worse in inferred:
            i = sequence_index[better]
            j = sequence_index[worse]
            key = (min(i, j), max(i, j), group_id)
            if key in seen:
                continue
            seen.add(key)
            # Bridge: hard direction better > worse ⇒ soft_p = 1 for (better, worse).
            pairs.append((i, j, 1.0, group_id))
    return pairs


def build_listwise_groups(
    records: pd.DataFrame,
    allowed_sequences: set[str],
    sequence_index: dict[str, int],
    allowed_eval_sets: set[str] | None = None,
) -> list[ListwiseGroupRecord]:
    """Build patent-local comparison lists without crossing assay contexts."""
    subset = records[records["sequence_id"].isin(allowed_sequences)].copy()
    if allowed_eval_sets is not None and "eval_set" in subset.columns:
        subset = subset[subset["eval_set"].isin(allowed_eval_sets)]
    required = {"patent_family", "comparison_group_id", "sequence_id", "pKD"}
    missing = required - set(subset.columns)
    if missing:
        raise ValueError(f"Listwise loss requires columns: {sorted(missing)}")

    groups: list[ListwiseGroupRecord] = []
    for (patent, group_id), group in subset.groupby(
        ["patent_family", "comparison_group_id"],
        sort=True,
    ):
        activities = (
            group.groupby("sequence_id", sort=True)["pKD"].mean().astype(float)
        )
        if len(activities) < 2:
            continue
        groups.append(
            (
                [sequence_index[str(sequence_id)] for sequence_id in activities.index],
                activities.tolist(),
                str(patent),
                str(group_id),
            )
        )
    return groups


def build_stratified_reports(
    context_oof: pd.DataFrame,
    min_delta: float,
    output_dir: Path,
) -> dict[str, object]:
    """Write standard / challenge and within-lineage reports from OOF scores."""
    report: dict[str, object] = {"min_activity_delta": min_delta}
    if "eval_set" not in context_oof.columns:
        report["note"] = "eval_set column missing; stratified reports skipped"
        return report

    for label, mask in (
        ("all", pd.Series(True, index=context_oof.index)),
        ("standard", context_oof["eval_set"] == "standard"),
        ("humanization_challenge", context_oof["eval_set"] == "humanization_challenge"),
    ):
        subset = context_oof.loc[mask].copy()
        if subset.empty:
            report[label] = {"n_records": 0}
            continue
        group_metrics, patent_metrics, overall = build_metrics(subset, min_delta)
        group_metrics.to_csv(output_dir / f"comparison_group_metrics_{label}.csv", index=False)
        patent_metrics.to_csv(output_dir / f"patent_metrics_{label}.csv", index=False)
        calibrated_group, calibrated_patent, calibrated_overall = build_metrics(
            subset.assign(fold=0),
            min_delta,
        )
        calibrated_group.to_csv(
            output_dir / f"calibrated_oof_comparison_group_metrics_{label}.csv",
            index=False,
        )
        calibrated_patent.to_csv(
            output_dir / f"calibrated_oof_patent_metrics_{label}.csv",
            index=False,
        )
        report[label] = {
            **overall,
            "calibrated_oof_macro_patent_spearman": calibrated_overall[
                "macro_patent_fold_local_spearman"
            ],
            "calibrated_oof_macro_patent_kendall": calibrated_overall[
                "macro_patent_fold_local_kendall"
            ],
            "n_records": int(len(subset)),
            "n_sequences": int(subset["sequence_id"].nunique()),
            "interpretation": (
                "cross-lineage generalization on F020 Table-36"
                if label == "humanization_challenge"
                else "standard comparable-context ranking"
                if label == "standard"
                else "pooled"
            ),
        }

    # Within-lineage ranking on the challenge set uses OOF scores that were produced
    # without challenge training pairs, so same-lineage ranking still reflects
    # cross-lineage-trained scores applied inside one lineage.
    lineage_rows: list[dict[str, object]] = []
    challenge = context_oof[context_oof["eval_set"] == "humanization_challenge"].copy()
    if not challenge.empty and "lineage" in challenge.columns:
        for (lineage, group_id, fold), group in challenge.groupby(
            ["lineage", "comparison_group_id", "fold"]
        ):
            spearman, kendall = correlation(group["pKD"].tolist(), group["oof_score"].tolist())
            correct, total = group_pair_accuracy(group, min_delta)
            lineage_rows.append(
                {
                    "lineage": lineage,
                    "comparison_group_id": group_id,
                    "fold": int(fold),
                    "n_sequences": int(group["sequence_id"].nunique()),
                    "spearman": spearman,
                    "kendall": kendall,
                    "pairwise_accuracy": correct / total if total else float("nan"),
                    "correct_pairs": correct,
                    "total_pairs": total,
                    "metric_type": "challenge_oof_within_lineage_ranking",
                }
            )
        lineage_df = pd.DataFrame(lineage_rows)
        lineage_df.to_csv(output_dir / "challenge_within_lineage_oof_metrics.csv", index=False)
        if not lineage_df.empty:
            finite_s = lineage_df["spearman"].dropna()
            total_correct = int(lineage_df["correct_pairs"].sum())
            total_pairs = int(lineage_df["total_pairs"].sum())
            report["challenge_within_lineage_oof"] = {
                "macro_lineage_spearman": float(finite_s.mean()) if len(finite_s) else float("nan"),
                "pooled_pairwise_accuracy": (
                    total_correct / total_pairs if total_pairs else float("nan")
                ),
                "n_lineage_groups": int(len(lineage_df)),
                "total_pairs": total_pairs,
                "note": (
                    "Scores come from models trained without challenge pairs; "
                    "this ranks variants inside a held-out lineage (cross-lineage-trained)."
                ),
            }
    return report


def train_head_epochs(
    embeddings: torch.Tensor,
    train_pairs: list[PairRecord],
    device: torch.device,
    args: argparse.Namespace,
    seed: int,
    n_epochs: int,
) -> RankingHead:
    torch.manual_seed(seed)
    head = RankingHead(args.d_model, args.head_hidden_dim, args.dropout).to(device)
    if not train_pairs:
        return head
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.head_lr, weight_decay=args.weight_decay)
    loader = balanced_pair_loader(
        train_pairs,
        args.batch_size,
        seed,
        args.source_balance_mode,
        args.source_max_weight_cap,
    )
    for _ in range(n_epochs):
        head.train()
        for left, right, soft_p in loader:
            left = left.to(device)
            right = right.to(device)
            soft_p = soft_p.to(device).float()
            delta = head(embeddings[left]) - head(embeddings[right])
            loss = pairwise_soft_loss(delta, soft_p).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
    return head


def evaluate_within_lineage_interpolation(
    embeddings: torch.Tensor,
    records: pd.DataFrame,
    sequence_index: dict[str, int],
    device: torch.device,
    args: argparse.Namespace,
    output_dir: Path,
) -> dict[str, object]:
    """Leave-one-out within each F020 Table-36 lineage: pure same-lineage interpolation."""
    if "eval_set" not in records.columns or "lineage" not in records.columns:
        return {"skipped": True, "reason": "missing eval_set/lineage columns"}

    challenge = records[records["eval_set"] == "humanization_challenge"].copy()
    if challenge.empty:
        return {"skipped": True, "reason": "no challenge records"}

    score_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    n_epochs = min(max(args.max_epochs, 1), 20)

    for (lineage, group_id), group in challenge.groupby(["lineage", "comparison_group_id"]):
        sequence_ids = sorted(set(group["sequence_id"]))
        if len(sequence_ids) < 3:
            continue
        loo_scores: dict[str, float] = {}
        for held_out in sequence_ids:
            train_ids = set(sequence_ids) - {held_out}
            train_pairs = build_pairs(
                group,
                train_ids,
                sequence_index,
                args.pair_tau,
                args.soft_label_function,
                args.soft_label_scale,
                include_transitive_pairs=False,
                min_delta=0.0,
            )
            if len(train_pairs) < 1:
                continue
            head = train_head_epochs(
                embeddings,
                train_pairs,
                device,
                args,
                seed=args.seed
                + int(
                    hashlib.sha1(
                        f"{lineage}|{group_id}|{held_out}".encode("utf-8")
                    ).hexdigest(),
                    16,
                )
                % 10_000,
                n_epochs=n_epochs,
            )
            head.eval()
            with torch.no_grad():
                score = float(head(embeddings[sequence_index[held_out]].unsqueeze(0)).item())
            loo_scores[held_out] = score

        if len(loo_scores) < 3:
            continue
        scored = group[group["sequence_id"].isin(loo_scores)].copy()
        scored["interp_score"] = scored["sequence_id"].map(loo_scores)
        for row in scored.itertuples(index=False):
            score_rows.append(
                {
                    "lineage": lineage,
                    "comparison_group_id": group_id,
                    "sequence_id": row.sequence_id,
                    "pKD": float(row.pKD),
                    "interp_score": float(row.interp_score),
                }
            )
        spearman, kendall = correlation(
            scored["pKD"].tolist(),
            scored["interp_score"].tolist(),
        )
        # Temporary column name expected by group_pair_accuracy
        scored = scored.rename(columns={"interp_score": "oof_score"})
        correct, total = group_pair_accuracy(scored, args.eval_min_delta)
        metric_rows.append(
            {
                "lineage": lineage,
                "comparison_group_id": group_id,
                "n_sequences_scored": int(len(loo_scores)),
                "spearman": spearman,
                "kendall": kendall,
                "pairwise_accuracy": correct / total if total else float("nan"),
                "correct_pairs": correct,
                "total_pairs": total,
                "metric_type": "within_lineage_loo_interpolation",
            }
        )

    scores_df = pd.DataFrame(score_rows)
    metrics_df = pd.DataFrame(metric_rows)
    scores_df.to_csv(output_dir / "within_lineage_interpolation_scores.csv", index=False)
    metrics_df.to_csv(output_dir / "within_lineage_interpolation_metrics.csv", index=False)
    if metrics_df.empty:
        return {"skipped": False, "n_lineage_groups": 0, "total_pairs": 0}
    finite_s = metrics_df["spearman"].dropna()
    total_correct = int(metrics_df["correct_pairs"].sum())
    total_pairs = int(metrics_df["total_pairs"].sum())
    return {
        "skipped": False,
        "macro_lineage_spearman": float(finite_s.mean()) if len(finite_s) else float("nan"),
        "pooled_pairwise_accuracy": total_correct / total_pairs if total_pairs else float("nan"),
        "n_lineage_groups": int(len(metrics_df)),
        "total_pairs": total_pairs,
        "protocol": "leave-one-out head training on same-lineage pairs only",
        "encoder": "frozen pretrained ESM-C embeddings",
        "n_epochs": n_epochs,
    }


def evaluate_pairs(
    head: RankingHead,
    embeddings: torch.Tensor,
    pairs: list[PairRecord],
    device: torch.device,
) -> tuple[float, float]:
    if not pairs:
        return float("nan"), float("nan")
    head.eval()
    total_loss = 0.0
    correct = 0
    decided = 0
    with torch.no_grad():
        for start in range(0, len(pairs), 512):
            chunk = pairs[start : start + 512]
            left = torch.tensor([pair[0] for pair in chunk], device=device)
            right = torch.tensor([pair[1] for pair in chunk], device=device)
            soft_p = torch.tensor([pair[2] for pair in chunk], device=device).float()
            delta = head(embeddings[left]) - head(embeddings[right])
            total_loss += float(pairwise_soft_loss(delta, soft_p).sum().item())
            # Directional accuracy where soft target is not ambiguous (~0.5).
            decided_mask = (soft_p - 0.5).abs() > 1e-6
            if decided_mask.any():
                pred_left_better = delta > 0
                true_left_better = soft_p > 0.5
                correct += int((pred_left_better == true_left_better)[decided_mask].sum().item())
                decided += int(decided_mask.sum().item())
    return total_loss / len(pairs), correct / max(decided, 1)


def pair_counts_by_group(pairs: list[PairRecord]) -> Counter[str]:
    return Counter(pair[3] for pair in pairs)


def patent_from_pair_group(group_id: str) -> str:
    """Recover the patent-family scope encoded in direct/bridge group ids."""
    if group_id.startswith("patent_group::"):
        parts = group_id.split("::", 2)
        return parts[1] if len(parts) >= 3 else "patent_group"
    if group_id.startswith("bridge_graph::"):
        parts = group_id.split("::")
        return parts[1] if len(parts) >= 3 else "bridge_graph"
    return group_id.split("__", 1)[0]


def pair_sampling_weights(
    pairs: list[PairRecord],
    mode: str,
    max_weight_cap: float = 0.0,
) -> list[float]:
    """Return per-pair sampling weights for source/group balancing."""
    counts = pair_counts_by_group(pairs)
    if mode == "full_inverse":
        weights = [1.0 / counts[pair[3]] for pair in pairs]
    elif mode == "mild_sqrt":
        weights = [1.0 / math.sqrt(counts[pair[3]]) for pair in pairs]
    elif mode == "capped_inverse":
        weights = [1.0 / counts[pair[3]] for pair in pairs]
        if max_weight_cap <= 0:
            raise ValueError(
                "--source-max-weight-cap must be positive for capped_inverse"
            )
        mean_weight = sum(weights) / len(weights)
        cap = mean_weight * max_weight_cap
        weights = [min(weight, cap) for weight in weights]
    elif mode == "patent_group_uniform":
        groups_by_patent: dict[str, set[str]] = defaultdict(set)
        for group in counts:
            groups_by_patent[patent_from_pair_group(group)].add(group)
        weights = [
            1.0
            / (
                len(groups_by_patent[patent_from_pair_group(pair[3])])
                * counts[pair[3]]
            )
            for pair in pairs
        ]
    else:
        raise ValueError(f"Unknown source balance mode: {mode}")
    return weights


def source_weight_audit_rows(
    fold: int,
    pairs: list[PairRecord],
    mode: str,
    max_weight_cap: float,
) -> list[dict[str, object]]:
    counts = pair_counts_by_group(pairs)
    weights = pair_sampling_weights(pairs, mode, max_weight_cap)
    first_weight: dict[str, float] = {}
    for pair, weight in zip(pairs, weights):
        first_weight.setdefault(pair[3], weight)
    total_mass = sum(counts[group] * first_weight[group] for group in counts)
    return [
        {
            "fold": fold,
            "patent_family": patent_from_pair_group(group),
            "source_group": group,
            "source_balance_mode": mode,
            "n_pairs": counts[group],
            "pair_sampling_weight": first_weight[group],
            "group_sampling_mass": counts[group] * first_weight[group],
            "expected_sampling_fraction": (
                counts[group] * first_weight[group] / total_mass
            ),
            "max_weight_cap_multiple_of_mean": (
                max_weight_cap if mode == "capped_inverse" else None
            ),
        }
        for group in sorted(counts)
    ]


def configure_last_layers(encoder, n_layers: int) -> tuple[int, list[torch.nn.Parameter]]:
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    blocks = encoder.transformer.blocks
    start = len(blocks) - n_layers
    for block in blocks[start:]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    for parameter in encoder.transformer.norm.parameters():
        parameter.requires_grad = True
    return start, [parameter for parameter in encoder.parameters() if parameter.requires_grad]


def trainable_encoder_state(encoder) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in encoder.named_parameters()
        if parameter.requires_grad
    }


def restore_trainable_encoder_state(encoder, state: dict[str, torch.Tensor]) -> None:
    parameters = dict(encoder.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value.to(parameters[name].device))


def finetune_embeddings(
    encoder,
    sequences: list[str],
    device: torch.device,
    trainable_start: int,
) -> torch.Tensor:
    tokens = encoder._tokenize(sequences).to(device)
    sequence_mask = tokens != encoder.tokenizer.pad_token_id
    chain_id = torch.ones_like(tokens, dtype=torch.int64)
    selected_layers: list[torch.Tensor] = []
    capture_from = len(encoder.transformer.blocks) - 4
    with torch.no_grad():
        hidden = encoder.embed(tokens)
        for block_index, block in enumerate(
            encoder.transformer.blocks[:trainable_start]
        ):
            block_output = block(hidden, sequence_mask, None, None, chain_id)
            hidden = block_output[0] if isinstance(block_output, tuple) else block_output
            if MODEL_VARIANT in {"m2", "m3", "m4"} and block_index >= capture_from:
                selected_layers.append(hidden)
    for block_index, block in enumerate(
        encoder.transformer.blocks[trainable_start:],
        start=trainable_start,
    ):
        block_output = block(hidden, sequence_mask, None, None, chain_id)
        hidden = block_output[0] if isinstance(block_output, tuple) else block_output
        if MODEL_VARIANT in {"m2", "m3", "m4"} and block_index >= capture_from:
            selected_layers.append(hidden)
    hidden = encoder.transformer.norm(hidden)
    if MODEL_VARIANT != "m0":
        if MODEL_VARIANT == "m1":
            selected_layers = [hidden]
        else:
            if len(selected_layers) != 4:
                raise RuntimeError(
                    f"{MODEL_VARIANT} expected four captured layers, "
                    f"found {len(selected_layers)}"
                )
            selected_layers = [
                encoder.transformer.norm(layer) for layer in selected_layers
            ]
        return multi_view_embeddings(selected_layers, tokens, encoder, sequences)
    pool_mask = build_token_pool_mask(tokens, encoder, sequences, device)
    denominator = pool_mask.sum(dim=1).clamp_min(1).unsqueeze(-1)
    return (hidden * pool_mask.unsqueeze(-1)).sum(dim=1) / denominator


def make_finetune_head(args: argparse.Namespace, device: torch.device):
    if args.model_variant == "m0":
        return RankingHead(
            args.d_model,
            args.head_hidden_dim,
            args.dropout,
        ).to(device)
    from model_ablation import AblationRankingHead

    n_layers = 1 if args.model_variant == "m1" else 4
    return AblationRankingHead(
        d_model=args.d_model,
        n_layers=n_layers,
        n_views=4,
        hidden_dim=args.head_hidden_dim,
        dropout=args.dropout,
        activity_head=args.model_variant == "m4",
    ).to(device)


def scores_for_indices(
    encoder,
    head: RankingHead,
    indices: list[int],
    sequence_ids: list[str],
    sequence_by_id: dict[str, str],
    device: torch.device,
    trainable_start: int,
    batch_size: int,
) -> torch.Tensor:
    chunks = []
    for start in range(0, len(indices), batch_size):
        chunk = indices[start : start + batch_size]
        sequences = [sequence_by_id[sequence_ids[index]] for index in chunk]
        chunks.append(head(finetune_embeddings(encoder, sequences, device, trainable_start)))
    return torch.cat(chunks)


def finetune_pair_outputs(
    encoder,
    head,
    left: torch.Tensor,
    right: torch.Tensor,
    sequence_ids: list[str],
    sequence_by_id: dict[str, str],
    device: torch.device,
    trainable_start: int,
    include_activity: bool = False,
    extra_indices: list[int] | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    list[int],
    torch.Tensor,
    dict[int, int],
]:
    all_indices = left.tolist() + right.tolist() + (extra_indices or [])
    unique_indices = list(dict.fromkeys(int(index) for index in all_indices))
    position = {index: offset for offset, index in enumerate(unique_indices)}
    sequences = [sequence_by_id[sequence_ids[index]] for index in unique_indices]
    embeddings = finetune_embeddings(encoder, sequences, device, trainable_start)
    if include_activity:
        if not hasattr(head, "rank_and_activity"):
            raise TypeError("Auxiliary activity loss requires an activity-capable head")
        scores, activity_scores = head.rank_and_activity(embeddings)
    else:
        scores = head(embeddings)
        activity_scores = None
    left_positions = torch.tensor([position[int(index)] for index in left], device=device)
    right_positions = torch.tensor([position[int(index)] for index in right], device=device)
    return (
        scores[left_positions] - scores[right_positions],
        activity_scores,
        unique_indices,
        scores,
        position,
    )


def finetune_pair_delta(
    encoder,
    head,
    left: torch.Tensor,
    right: torch.Tensor,
    sequence_ids: list[str],
    sequence_by_id: dict[str, str],
    device: torch.device,
    trainable_start: int,
) -> torch.Tensor:
    delta, _, _, _, _ = finetune_pair_outputs(
        encoder,
        head,
        left,
        right,
        sequence_ids,
        sequence_by_id,
        device,
        trainable_start,
        include_activity=False,
    )
    return delta


def evaluate_finetune_pairs(
    encoder,
    head: RankingHead,
    pairs: list[PairRecord],
    sequence_ids: list[str],
    sequence_by_id: dict[str, str],
    device: torch.device,
    trainable_start: int,
    pair_batch_size: int,
) -> tuple[float, float]:
    if not pairs:
        return float("nan"), float("nan")
    encoder.eval()
    head.eval()
    total_loss = 0.0
    correct = 0
    decided = 0
    with torch.no_grad():
        for start in range(0, len(pairs), pair_batch_size):
            chunk = pairs[start : start + pair_batch_size]
            left = torch.tensor([pair[0] for pair in chunk], device=device)
            right = torch.tensor([pair[1] for pair in chunk], device=device)
            soft_p = torch.tensor([pair[2] for pair in chunk], device=device).float()
            delta = finetune_pair_delta(
                encoder,
                head,
                left,
                right,
                sequence_ids,
                sequence_by_id,
                device,
                trainable_start,
            )
            total_loss += float(pairwise_soft_loss(delta, soft_p).sum().item())
            decided_mask = (soft_p - 0.5).abs() > 1e-6
            if decided_mask.any():
                pred_left_better = delta > 0
                true_left_better = soft_p > 0.5
                correct += int((pred_left_better == true_left_better)[decided_mask].sum().item())
                decided += int(decided_mask.sum().item())
    return total_loss / len(pairs), correct / max(decided, 1)


def epoch_limit(args: argparse.Namespace) -> int:
    if args.fixed_epochs > 0:
        return args.fixed_epochs
    return args.max_epochs


def balanced_pair_loader(
    pairs: list[PairRecord],
    batch_size: int,
    seed: int,
    source_balance_mode: str = "full_inverse",
    source_max_weight_cap: float = 0.0,
) -> DataLoader:
    # Source/group balancing is applied through sampling; soft-label confidence
    # remains in the loss target and is not multiplied into these weights.
    weights = torch.tensor(
        pair_sampling_weights(
            pairs,
            source_balance_mode,
            source_max_weight_cap,
        ),
        dtype=torch.double,
    )
    sampler = WeightedRandomSampler(
        weights,
        num_samples=max(len(pairs), batch_size),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    return DataLoader(IndexedPairDataset(pairs), batch_size=batch_size, sampler=sampler)


def soft_target_entropy(soft_p: torch.Tensor) -> torch.Tensor:
    """Per-pair irreducible BCE entropy for a soft Bernoulli target."""
    return -(
        torch.xlogy(soft_p, soft_p)
        + torch.xlogy(1.0 - soft_p, 1.0 - soft_p)
    )


def train_finetune_fold(
    fold: int,
    encoder,
    pretrained_encoder_state: dict[str, torch.Tensor],
    trainable_start: int,
    trainable_parameters: list[torch.nn.Parameter],
    train_pairs: list[PairRecord],
    train_listwise_groups: list[ListwiseGroupRecord],
    train_indices: list[int],
    test_indices: list[int],
    sequence_ids: list[str],
    sequence_by_id: dict[str, str],
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, object], list[dict[str, object]], dict[str, object]]:
    """Single-phase fine-tune: train on all non-test folds until train loss converges."""
    restore_trainable_encoder_state(encoder, pretrained_encoder_state)
    torch.manual_seed(args.seed + fold)
    head = make_finetune_head(args, device)
    optimizer = torch.optim.AdamW(
        [
            {"params": head.parameters(), "lr": args.head_lr},
            {"params": trainable_parameters, "lr": args.encoder_lr},
        ],
        weight_decay=args.weight_decay,
    )
    loader = balanced_pair_loader(
        train_pairs,
        args.finetune_pair_batch_size,
        args.seed + fold,
        args.source_balance_mode,
        args.source_max_weight_cap,
    )
    best_epoch = 0
    best_train_loss = float("inf")
    best_head_state: dict[str, torch.Tensor] | None = None
    best_encoder_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history: list[dict[str, object]] = []
    activity_mean = 0.0
    activity_std = 1.0
    if args.aux_activity_weight > 0:
        train_activities = torch.tensor(
            [ACTIVITY_BY_INDEX[index] for index in train_indices],
            dtype=torch.float32,
        )
        activity_mean = float(train_activities.mean().item())
        activity_std = float(train_activities.std(unbiased=False).clamp_min(1e-6).item())

    for epoch in range(1, epoch_limit(args) + 1):
        encoder.train()
        head.train()
        total_loss = 0.0
        total_pair_loss = 0.0
        total_aux_loss = 0.0
        total_listwise_loss = 0.0
        total_rank_huber_loss = 0.0
        n_listwise_steps = 0
        n_aux_items = 0
        total_target_entropy = 0.0
        n_items = 0
        listwise_order = list(range(len(train_listwise_groups)))
        random.Random(args.seed + fold * 1000 + epoch).shuffle(listwise_order)
        for batch_number, (left, right, soft_p) in enumerate(loader):
            left, right = left.to(device), right.to(device)
            soft_p = soft_p.to(device).float()
            listwise_group = None
            if train_listwise_groups and (
                args.listwise_weight > 0 or args.rank_huber_weight > 0
            ):
                listwise_group = train_listwise_groups[
                    listwise_order[batch_number % len(listwise_order)]
                ]
            extra_indices = listwise_group[0] if listwise_group is not None else []
            (
                delta,
                activity_scores,
                unique_indices,
                unique_scores,
                position,
            ) = finetune_pair_outputs(
                encoder,
                head,
                left,
                right,
                sequence_ids,
                sequence_by_id,
                device,
                trainable_start,
                include_activity=args.aux_activity_weight > 0,
                extra_indices=extra_indices,
            )
            pair_loss = pairwise_soft_loss(delta, soft_p).mean()
            aux_loss = torch.zeros((), device=device)
            if activity_scores is not None:
                activity_targets = torch.tensor(
                    [
                        (ACTIVITY_BY_INDEX[index] - activity_mean) / activity_std
                        for index in unique_indices
                    ],
                    device=device,
                    dtype=torch.float32,
                )
                aux_loss = F.smooth_l1_loss(
                    activity_scores,
                    activity_targets,
                    beta=args.aux_huber_beta,
                )
            listwise_loss = torch.zeros((), device=device)
            rank_huber_loss = torch.zeros((), device=device)
            if listwise_group is not None:
                group_indices, group_activities, _, _ = listwise_group
                score_positions = torch.tensor(
                    [position[index] for index in group_indices],
                    device=device,
                )
                group_scores = unique_scores[score_positions]
                targets = torch.tensor(
                    group_activities,
                    device=device,
                    dtype=torch.float32,
                )
                targets = (targets - targets.mean()) / targets.std(
                    unbiased=False
                ).clamp_min(1e-6)
                target_distribution = F.softmax(
                    targets / args.listwise_temperature,
                    dim=0,
                )
                listwise_loss = -(
                    target_distribution * F.log_softmax(group_scores, dim=0)
                ).sum()
                rank_huber_loss = F.smooth_l1_loss(
                    group_scores - group_scores.mean(),
                    targets,
                    beta=args.rank_huber_beta,
                )
            loss = (
                args.pair_loss_weight * pair_loss
                + args.listwise_weight * listwise_loss
                + args.rank_huber_weight * rank_huber_loss
                + args.aux_activity_weight * aux_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(soft_p)
            total_pair_loss += float(pair_loss.item()) * len(soft_p)
            if activity_scores is not None:
                total_aux_loss += float(aux_loss.item()) * len(unique_indices)
                n_aux_items += len(unique_indices)
            if listwise_group is not None:
                total_listwise_loss += float(listwise_loss.item())
                total_rank_huber_loss += float(rank_huber_loss.item())
                n_listwise_steps += 1
            total_target_entropy += float(soft_target_entropy(soft_p).sum().item())
            n_items += len(soft_p)
        train_loss = total_loss / max(n_items, 1)
        train_pair_loss = total_pair_loss / max(n_items, 1)
        train_aux_loss = total_aux_loss / max(n_aux_items, 1)
        train_listwise_loss = total_listwise_loss / max(n_listwise_steps, 1)
        train_rank_huber_loss = total_rank_huber_loss / max(n_listwise_steps, 1)
        target_entropy = total_target_entropy / max(n_items, 1)
        excess_loss = train_pair_loss - target_entropy
        if args.fixed_epochs > 0:
            # Fixed schedule: always keep the final epoch weights.
            best_train_loss = train_loss
            best_epoch = epoch
            best_head_state = {
                key: value.detach().cpu().clone() for key, value in head.state_dict().items()
            }
            best_encoder_state = trainable_encoder_state(encoder)
            improved = True
        else:
            improved = train_loss < best_train_loss - args.min_improvement
            if improved:
                best_train_loss = train_loss
                best_epoch = epoch
                best_head_state = {
                    key: value.detach().cpu().clone() for key, value in head.state_dict().items()
                }
                best_encoder_state = trainable_encoder_state(encoder)
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        history.append(
            {
                "fold": fold,
                "phase": "fixed_epochs" if args.fixed_epochs > 0 else "train_until_convergence",
                "epoch": epoch,
                "train_loss": train_loss,
                "train_pair_loss": train_pair_loss,
                "train_aux_activity_loss": (
                    train_aux_loss if args.aux_activity_weight > 0 else float("nan")
                ),
                "train_listwise_loss": (
                    train_listwise_loss if args.listwise_weight > 0 else float("nan")
                ),
                "train_rank_huber_loss": (
                    train_rank_huber_loss
                    if args.rank_huber_weight > 0
                    else float("nan")
                ),
                "target_entropy": target_entropy,
                "excess_loss": excess_loss,
                "validation_loss": float("nan"),
                "validation_pairwise_accuracy": float("nan"),
                "early_stop_monitor": train_loss,
                "is_best": int(improved),
            }
        )
        aux_text = (
            f" aux_activity_loss={train_aux_loss:.5f}"
            if args.aux_activity_weight > 0
            else ""
        )
        hybrid_text = (
            f" listwise_loss={train_listwise_loss:.5f}"
            f" rank_huber_loss={train_rank_huber_loss:.5f}"
            if n_listwise_steps
            else ""
        )
        print(
            f"fold={fold} epoch={epoch:03d} train_loss={train_loss:.5f} "
            f"target_entropy={target_entropy:.5f} excess_loss={excess_loss:.5f}"
            f"{aux_text}{hybrid_text}"
        )
        if (
            args.fixed_epochs <= 0
            and epoch >= args.min_epochs
            and epochs_without_improvement >= args.patience
        ):
            break

    if best_head_state is None or best_encoder_state is None:
        raise RuntimeError(f"Fold {fold} did not produce a checkpoint")
    head.load_state_dict(best_head_state)
    restore_trainable_encoder_state(encoder, best_encoder_state)

    encoder.eval()
    head.eval()
    with torch.no_grad():
        train_scores = scores_for_indices(
            encoder,
            head,
            train_indices,
            sequence_ids,
            sequence_by_id,
            device,
            trainable_start,
            args.embed_batch_size,
        ).float()
        test_scores = scores_for_indices(
            encoder,
            head,
            test_indices,
            sequence_ids,
            sequence_by_id,
            device,
            trainable_start,
            args.embed_batch_size,
        ).float()
    mean = float(train_scores.mean().item())
    std = float(train_scores.std(unbiased=False).item())
    calibrated = ((test_scores - mean) / max(std, 1e-6)).cpu().numpy()
    state = {
        "head_state_dict": best_head_state,
        "encoder_trainable_state_dict": best_encoder_state,
    }
    fold_info = {
        "fold": fold,
        "best_epoch": best_epoch,
        "best_train_loss": best_train_loss,
        "score_calibration_mean": mean,
        "score_calibration_std": std,
        "train_pairs": len(train_pairs),
        "train_listwise_groups": len(train_listwise_groups),
        "train_sequences": len(train_indices),
        "test_sequences": len(test_indices),
        "unfreeze_last_layers": args.unfreeze_last_layers,
    }
    return calibrated, fold_info, history, state


def patent_centered_activity_targets(
    records: pd.DataFrame,
    allowed_sequences: set[str],
    allowed_eval_sets: set[str] | None,
) -> dict[str, float]:
    """Create fold-local regression targets without using held-out activities."""
    subset = records[records["sequence_id"].isin(allowed_sequences)].copy()
    if allowed_eval_sets is not None and "eval_set" in subset.columns:
        subset = subset[subset["eval_set"].isin(allowed_eval_sets)]
    if subset.empty:
        return {}
    subset["_patent_mean"] = subset.groupby("patent_family")["pKD"].transform("mean")
    subset["_centered_activity"] = subset["pKD"] - subset["_patent_mean"]
    return (
        subset.groupby("sequence_id")["_centered_activity"]
        .mean()
        .astype(float)
        .to_dict()
    )


def train_ridge_fold(
    fold: int,
    embeddings: torch.Tensor,
    records: pd.DataFrame,
    train_sequences: set[str],
    test_indices: list[int],
    sequence_ids: list[str],
    sequence_index: dict[str, int],
    allowed_eval_sets: set[str] | None,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, object], list[dict[str, object]], dict[str, object]]:
    """Frozen ESM-C kernel-ridge baseline with fold-local patent centering."""
    target_by_id = patent_centered_activity_targets(
        records,
        train_sequences,
        allowed_eval_sets,
    )
    target_ids = sorted(target_by_id)
    if len(target_ids) < 2:
        raise ValueError(f"Fold {fold} has fewer than two ridge targets")
    target_indices = [sequence_index[sequence_id] for sequence_id in target_ids]
    index_tensor = torch.tensor(target_indices, device=device)
    x_train = embeddings[index_tensor].float()
    feature_mean = x_train.mean(dim=0, keepdim=True)
    x_train = x_train - feature_mean
    y_train = torch.tensor(
        [target_by_id[sequence_id] for sequence_id in target_ids],
        device=device,
        dtype=torch.float32,
    )
    target_mean = y_train.mean()
    target_std = y_train.std(unbiased=False).clamp_min(1e-6)
    y_standardized = (y_train - target_mean) / target_std
    feature_scale = float(max(x_train.shape[1], 1))
    kernel = (x_train @ x_train.T) / feature_scale
    system = kernel + args.ridge_alpha * torch.eye(
        len(target_ids),
        device=device,
        dtype=kernel.dtype,
    )
    dual_coef = torch.linalg.solve(system, y_standardized)

    test_tensor = torch.tensor(test_indices, device=device)
    x_test = embeddings[test_tensor].float() - feature_mean
    test_scores = ((x_test @ x_train.T) / feature_scale) @ dual_coef
    train_scores = kernel @ dual_coef
    score_mean = float(train_scores.mean().item())
    score_std = float(train_scores.std(unbiased=False).clamp_min(1e-6).item())
    calibrated = ((test_scores - score_mean) / score_std).detach().cpu().numpy()
    train_mse = float(F.mse_loss(train_scores, y_standardized).item())
    state = {
        "feature_mean": feature_mean.detach().cpu(),
        "train_features_centered": x_train.detach().cpu(),
        "dual_coef": dual_coef.detach().cpu(),
        "ridge_alpha": args.ridge_alpha,
        "target_mean": float(target_mean.item()),
        "target_std": float(target_std.item()),
    }
    fold_info = {
        "fold": fold,
        "best_epoch": 0,
        "best_train_loss": train_mse,
        "score_calibration_mean": score_mean,
        "score_calibration_std": score_std,
        "train_pairs": 0,
        "train_sequences": len(target_ids),
        "test_sequences": len(test_indices),
        "estimator": "ridge",
        "ridge_alpha": args.ridge_alpha,
    }
    history = [
        {
            "fold": fold,
            "phase": "closed_form_ridge",
            "epoch": 0,
            "train_loss": train_mse,
            "target_entropy": float("nan"),
            "excess_loss": float("nan"),
            "validation_loss": float("nan"),
            "validation_pairwise_accuracy": float("nan"),
            "early_stop_monitor": train_mse,
            "is_best": 1,
        }
    ]
    return calibrated, fold_info, history, state


def train_fold(
    fold: int,
    embeddings: torch.Tensor,
    train_pairs: list[PairRecord],
    train_indices: list[int],
    test_indices: list[int],
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, object], list[dict[str, object]], dict[str, torch.Tensor]]:
    """Single-phase head training: train on all non-test folds until train loss converges."""
    torch.manual_seed(args.seed + fold)
    head = RankingHead(args.d_model, args.head_hidden_dim, args.dropout).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.head_lr, weight_decay=args.weight_decay)
    loader = balanced_pair_loader(
        train_pairs,
        args.batch_size,
        args.seed + fold,
        args.source_balance_mode,
        args.source_max_weight_cap,
    )

    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_train_loss = float("inf")
    epochs_without_improvement = 0
    history: list[dict[str, object]] = []

    for epoch in range(1, epoch_limit(args) + 1):
        head.train()
        total_loss = 0.0
        total_target_entropy = 0.0
        n_items = 0
        for left, right, soft_p in loader:
            left = left.to(device)
            right = right.to(device)
            soft_p = soft_p.to(device).float()
            delta = head(embeddings[left]) - head(embeddings[right])
            loss = pairwise_soft_loss(delta, soft_p).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(soft_p)
            total_target_entropy += float(soft_target_entropy(soft_p).sum().item())
            n_items += len(soft_p)

        train_loss = total_loss / max(n_items, 1)
        target_entropy = total_target_entropy / max(n_items, 1)
        excess_loss = train_loss - target_entropy
        if args.fixed_epochs > 0:
            best_train_loss = train_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
            improved = True
        else:
            improved = train_loss < best_train_loss - args.min_improvement
            if improved:
                best_train_loss = train_loss
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        history.append(
            {
                "fold": fold,
                "phase": "fixed_epochs" if args.fixed_epochs > 0 else "train_until_convergence",
                "epoch": epoch,
                "train_loss": train_loss,
                "target_entropy": target_entropy,
                "excess_loss": excess_loss,
                "validation_loss": float("nan"),
                "validation_pairwise_accuracy": float("nan"),
                "early_stop_monitor": train_loss,
                "is_best": int(improved),
            }
        )
        print(
            f"fold={fold} epoch={epoch:03d} train_loss={train_loss:.5f} "
            f"target_entropy={target_entropy:.5f} excess_loss={excess_loss:.5f}"
        )
        if (
            args.fixed_epochs <= 0
            and epoch >= args.min_epochs
            and epochs_without_improvement >= args.patience
        ):
            break

    if best_state is None:
        raise RuntimeError(f"Fold {fold} did not produce a checkpoint")
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        train_scores = head(embeddings[torch.tensor(train_indices, device=device)]).float()
        test_scores = head(embeddings[torch.tensor(test_indices, device=device)]).float()
    mean = float(train_scores.mean().item())
    std = float(train_scores.std(unbiased=False).item())
    calibrated = ((test_scores - mean) / max(std, 1e-6)).cpu().numpy()
    fold_info = {
        "fold": fold,
        "best_epoch": best_epoch,
        "best_train_loss": best_train_loss,
        "score_calibration_mean": mean,
        "score_calibration_std": std,
        "train_pairs": len(train_pairs),
        "train_sequences": len(train_indices),
        "test_sequences": len(test_indices),
        "train_pair_groups": len(pair_counts_by_group(train_pairs)),
    }
    return calibrated, fold_info, history, best_state


def correlation(values: list[float], predictions: list[float]) -> tuple[float, float]:
    if len(values) < 3 or len(set(values)) < 2 or len(set(predictions)) < 2:
        return float("nan"), float("nan")
    return (
        float(spearmanr(values, predictions).statistic),
        float(kendalltau(values, predictions).statistic),
    )


def group_pair_accuracy(group: pd.DataFrame, min_delta: float) -> tuple[int, int]:
    """Direction accuracy over within-group pairs.

    Keep the same pair set policy as training: with ``min_delta=0`` every pair
    that has a true ordering participates. Exact ties (``ΔpKD == 0``) are
    skipped because there is no ground-truth direction to score.
    """
    correct = 0
    total = 0
    rows = list(group.itertuples(index=False))
    for left, right in itertools.combinations(rows, 2):
        delta_true = float(left.pKD) - float(right.pKD)
        if abs(delta_true) < min_delta or delta_true == 0.0:
            continue
        delta_pred = float(left.oof_score) - float(right.oof_score)
        correct += int(delta_true * delta_pred > 0)
        total += 1
    return correct, total


def build_metrics(records: pd.DataFrame, min_delta: float):
    group_rows: list[dict[str, object]] = []
    for (family, group_id, fold), group in records.groupby(
        ["patent_family", "comparison_group_id", "fold"]
    ):
        spearman, kendall = correlation(group["pKD"].tolist(), group["oof_score"].tolist())
        correct, total = group_pair_accuracy(group, min_delta)
        group_rows.append(
            {
                "patent_family": family,
                "comparison_group_id": group_id,
                "fold": int(fold),
                "n_sequences": int(group["sequence_id"].nunique()),
                "spearman": spearman,
                "kendall": kendall,
                "pairwise_accuracy": correct / total if total else float("nan"),
                "correct_pairs": correct,
                "total_pairs": total,
            }
        )
    group_metrics = pd.DataFrame(group_rows)

    patent_rows: list[dict[str, object]] = []
    for family, group in group_metrics.groupby("patent_family"):
        finite_spearman = group["spearman"].dropna()
        finite_kendall = group["kendall"].dropna()
        correct = int(group["correct_pairs"].sum())
        total = int(group["total_pairs"].sum())
        patent_rows.append(
            {
                "patent_family": family,
                "n_comparison_groups": int(len(group)),
                "n_groups_with_correlation": int(group["spearman"].notna().sum()),
                "macro_spearman": float(finite_spearman.mean()) if len(finite_spearman) else float("nan"),
                "macro_kendall": float(finite_kendall.mean()) if len(finite_kendall) else float("nan"),
                "pooled_within_group_pairwise_accuracy": correct / total if total else float("nan"),
                "correct_pairs": correct,
                "total_pairs": total,
            }
        )
    patent_metrics = pd.DataFrame(patent_rows)
    finite_patents_s = patent_metrics["macro_spearman"].dropna()
    finite_patents_k = patent_metrics["macro_kendall"].dropna()
    total_correct = int(patent_metrics["correct_pairs"].sum())
    total_pairs = int(patent_metrics["total_pairs"].sum())
    overall = {
        "macro_patent_fold_local_spearman": (
            float(finite_patents_s.mean()) if len(finite_patents_s) else float("nan")
        ),
        "macro_patent_fold_local_kendall": (
            float(finite_patents_k.mean()) if len(finite_patents_k) else float("nan")
        ),
        "pooled_fold_local_within_group_pairwise_accuracy": (
            total_correct / total_pairs if total_pairs else float("nan")
        ),
        "evaluated_patents_for_correlation": int(len(finite_patents_s)),
        "total_evaluation_pairs": total_pairs,
    }
    return group_metrics, patent_metrics, overall


def main() -> None:
    scoring_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Five-fold ESM-C pairwise OOF training")
    parser.add_argument(
        "--input",
        type=Path,
        default=scoring_root
        / "data"
        / "pactivity_priority"
        / "kd_context_records.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=scoring_root / "results" / "esmc_kd_cv")
    parser.add_argument("--model", default="esmc_600m", choices=["esmc_300m", "esmc_600m"])
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=scoring_root / "configs" / "esmc_600m_2024_12_v0.pth",
    )
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--identity-threshold", type=float, default=0.98)
    parser.add_argument(
        "--pool-region",
        default="mean",
        choices=["mean", "cdr", "variable", "cdr_plus_variable"],
        help="Residue region to pool: full sequence (mean), CDR only, within-group variable positions only, or CDR + variable",
    )
    parser.add_argument(
        "--cdr-mask-file",
        type=Path,
        default=scoring_root / "data" / "pactivity_priority" / "cdr_masks.json",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.0,
        help="Hard |ΔpKD| filter for training pairs; 0 keeps all pairs (soft weights handle confidence)",
    )
    parser.add_argument(
        "--pair-tau",
        type=float,
        default=0.07,
        help="Soft pair temperature: p=sigmoid((y1-y2)/tau); smaller = sharper confidence",
    )
    parser.add_argument(
        "--soft-label-function",
        default="sigmoid",
        choices=[
            "sigmoid",
            "linear",
            "power_1_5",
            "power_2",
            "power_3",
            "power_4",
            "cosine_convex",
            "exp_beta_1",
            "exp_beta_2",
            "exp_beta_4",
            "exp_beta_8",
        ],
        help=(
            "Pair soft-label mapping. Convex mappings use "
            "r=min(|delta|/soft-label-scale,1) and "
            "p=0.5+sign(delta)*0.5*g(r)."
        ),
    )
    parser.add_argument(
        "--soft-label-scale",
        type=float,
        default=2.5,
        help="Activity-difference normalization D for non-sigmoid mappings.",
    )
    parser.add_argument(
        "--source-balance-mode",
        default="full_inverse",
        choices=[
            "full_inverse",
            "mild_sqrt",
            "capped_inverse",
            "patent_group_uniform",
        ],
        help=(
            "Pair sampling balance by comparison/source group: full_inverse "
            "uses 1/n, mild_sqrt uses 1/sqrt(n), capped_inverse clips 1/n, "
            "and patent_group_uniform gives equal mass to patents then groups."
        ),
    )
    parser.add_argument(
        "--source-max-weight-cap",
        type=float,
        default=0.0,
        help=(
            "For capped_inverse only: maximum pair weight as a multiple of "
            "the mean raw inverse-frequency weight."
        ),
    )
    parser.add_argument(
        "--eval-min-delta",
        type=float,
        default=0.0,
        help=(
            "|ΔpKD| filter for reporting pairwise accuracy / stratified metrics. "
            "Default 0 matches soft training (no hard near-tie drop); "
            "use >0 only for ablation against the old hard-threshold protocol."
        ),
    )
    parser.add_argument(
        "--exclude-challenge-from-train",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Train only on eval_set=standard; keep F020 Table-36 "
            "humanization_challenge for OOF test reporting."
        ),
    )
    parser.add_argument(
        "--no-transitive-pairs",
        action="store_true",
        help=(
            "Disable fold-local graph closure through sequences shared across "
            "comparison groups (ablation only)"
        ),
    )
    parser.add_argument(
        "--patent-local-pairs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Build direct and transitive training pairs strictly within each "
            "patent_family; never connect records from different patents."
        ),
    )
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument(
        "--fixed-epochs",
        type=int,
        default=0,
        help="If >0, run exactly this many epochs and skip train-loss early stopping",
    )
    parser.add_argument(
        "--min-epochs",
        type=int,
        default=10,
        help="Patience counter starts only after this epoch",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Stop when train loss does not improve for this many epochs",
    )
    parser.add_argument("--min-improvement", type=float, default=1e-4)
    parser.add_argument("--metric-filter", default="", help="Optional metric id filter, e.g. KD")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--embed-batch-size", type=int, default=8)
    parser.add_argument("--head-hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--encoder-lr", type=float, default=2e-6)
    parser.add_argument(
        "--estimator",
        default="neural",
        choices=["neural", "ridge"],
        help="Neural pair ranker or frozen ESM-C kernel-ridge baseline.",
    )
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--pair-loss-weight", type=float, default=1.0)
    parser.add_argument("--listwise-weight", type=float, default=0.0)
    parser.add_argument("--listwise-temperature", type=float, default=1.0)
    parser.add_argument("--rank-huber-weight", type=float, default=0.0)
    parser.add_argument("--rank-huber-beta", type=float, default=1.0)
    parser.add_argument("--unfreeze-last-layers", type=int, default=0, choices=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--model-variant",
        default="m0",
        choices=["m0", "m1", "m2", "m3", "m4"],
        help=(
            "M0 current variable pooling; M1 multi-view gated pooling; "
            "M2 M1 plus learned last-four-layer mixing; M3 M2 plus LoRA; "
            "M4 M3 plus an auxiliary activity-regression head."
        ),
    )
    parser.add_argument("--lora-last-layers", type=int, default=4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--aux-activity-weight",
        type=float,
        default=0.0,
        help="Weight of the fold-normalized pActivity Huber loss (M4 only).",
    )
    parser.add_argument("--aux-huber-beta", type=float, default=1.0)
    parser.add_argument("--finetune-pair-batch-size", type=int, default=2)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--device",
        default="cuda" if torch is not None and torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--resume-folds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Reuse completed fold checkpoints that contain cached OOF scores and "
            "training history. Legacy checkpoints without resume metadata are retrained."
        ),
    )
    parser.add_argument(
        "--full-train",
        action="store_true",
        help=(
            "Train one final model on every eligible sequence instead of running OOF CV. "
            "All reported scores are in-sample training scores, not validation metrics."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Build folds/pairs without loading ESM-C")
    args = parser.parse_args()

    if not 0 < args.identity_threshold <= 1:
        raise ValueError("--identity-threshold must be in (0, 1]")
    if args.ridge_alpha <= 0:
        raise ValueError("--ridge-alpha must be positive")
    if min(args.pair_loss_weight, args.listwise_weight, args.rank_huber_weight) < 0:
        raise ValueError("Loss weights must be non-negative")
    if args.pair_loss_weight <= 0:
        raise ValueError("--pair-loss-weight must be positive")
    if args.listwise_temperature <= 0 or args.rank_huber_beta <= 0:
        raise ValueError("Listwise temperature and rank Huber beta must be positive")
    if args.estimator == "ridge" and (
        args.unfreeze_last_layers > 0
        or args.listwise_weight > 0
        or args.rank_huber_weight > 0
        or args.model_variant != "m0"
    ):
        raise ValueError(
            "Ridge requires M0, frozen encoder, and zero listwise/Huber weights"
        )
    if (
        args.estimator == "neural"
        and (args.listwise_weight > 0 or args.rank_huber_weight > 0)
        and args.unfreeze_last_layers <= 0
    ):
        raise ValueError("Hybrid listwise/Huber loss currently requires fine-tuning")
    if args.model_variant in {"m1", "m2"} and args.unfreeze_last_layers <= 0:
        raise ValueError(f"{args.model_variant} requires --unfreeze-last-layers > 0")
    if args.model_variant in {"m3", "m4"} and args.unfreeze_last_layers != 0:
        raise ValueError(
            f"{args.model_variant} uses LoRA; set --unfreeze-last-layers 0"
        )
    if args.model_variant == "m4" and args.aux_activity_weight <= 0:
        raise ValueError("M4 requires --aux-activity-weight > 0")
    if args.model_variant != "m4" and args.aux_activity_weight != 0:
        raise ValueError("--aux-activity-weight is only valid for M4")
    if args.lora_rank <= 0 or args.lora_last_layers <= 0:
        raise ValueError("LoRA rank and last-layer count must be positive")
    if args.lora_alpha <= 0 or not 0 <= args.lora_dropout < 1:
        raise ValueError("LoRA alpha must be positive and dropout must be in [0,1)")
    if args.aux_huber_beta <= 0:
        raise ValueError("--aux-huber-beta must be positive")
    records = pd.read_csv(args.input)
    records = records[records["can_form_pair"] == 1].copy()
    if args.metric_filter:
        records = records[records["metric"] == args.metric_filter].copy()
        if records.empty:
            raise ValueError(f"No records left after --metric-filter {args.metric_filter!r}")
        print(f"metric_filter={args.metric_filter} records={len(records)}")

    global REGION_BY_SEQUENCE, MODEL_VARIANT, ACTIVITY_BY_INDEX
    MODEL_VARIANT = args.model_variant
    REGION_BY_SEQUENCE = load_region_masks(args.pool_region, args.cdr_mask_file, records)
    if REGION_BY_SEQUENCE is not None:
        pooled = [len(REGION_BY_SEQUENCE.get(s, set())) for s in records["sequence"].astype(str)]
        print(
            f"pool_region={args.pool_region} "
            f"mean_pooled_residues={sum(pooled) / max(len(pooled), 1):.1f}"
        )
    sequence_table = records[["sequence_id", "sequence"]].drop_duplicates()
    if sequence_table["sequence_id"].duplicated().any():
        raise ValueError("A sequence_id maps to multiple sequences")
    sequence_ids = sorted(sequence_table["sequence_id"])
    sequence_by_id = dict(zip(sequence_table["sequence_id"], sequence_table["sequence"]))
    sequence_index = {sequence_id: index for index, sequence_id in enumerate(sequence_ids)}
    activity_column = "pActivity" if "pActivity" in records.columns else "pKD"
    activity_by_id = (
        records[["sequence_id", activity_column]]
        .drop_duplicates("sequence_id")
        .set_index("sequence_id")[activity_column]
        .astype(float)
        .to_dict()
    )
    ACTIVITY_BY_INDEX = [activity_by_id[sequence_id] for sequence_id in sequence_ids]

    cluster_by_sequence = cluster_sequences(sequence_by_id, args.identity_threshold)
    fold_by_sequence = (
        {sequence_id: -1 for sequence_id in sequence_ids}
        if args.full_train
        else assign_clusters_to_folds(
            records,
            cluster_by_sequence,
            args.n_folds,
            args.seed,
        )
    )
    split_rows = [
        {
            "sequence_id": sequence_id,
            "sequence": sequence_by_id[sequence_id],
            "cluster_id": cluster_by_sequence[sequence_id],
            "fold": fold_by_sequence[sequence_id],
            "patent_families": " | ".join(
                sorted(set(records.loc[records["sequence_id"] == sequence_id, "patent_family"]))
            ),
        }
        for sequence_id in sequence_ids
    ]
    split_df = pd.DataFrame(split_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(args.output_dir / "split_assignments.csv", index=False)

    fold_pair_info = []
    fold_data = []
    source_weight_rows: list[dict[str, object]] = []
    all_sequences = set(sequence_ids)
    train_eval_sets = {"standard"} if args.exclude_challenge_from_train else None
    include_transitive = not args.no_transitive_pairs

    def transitive_count(pairs: list[tuple[int, int, float, str]]) -> int:
        return sum(str(pair[3]).startswith("bridge_graph::") for pair in pairs)

    if args.full_train:
        split_specs = [(0, all_sequences, all_sequences)]
    else:
        split_specs = [
            (
                fold,
                all_sequences
                - {sid for sid in sequence_ids if fold_by_sequence[sid] == fold},
                {sid for sid in sequence_ids if fold_by_sequence[sid] == fold},
            )
            for fold in range(args.n_folds)
        ]

    for fold, train_sequences, test_sequences in split_specs:
        train_pairs = build_pairs(
            records,
            train_sequences,
            sequence_index,
            args.pair_tau,
            args.soft_label_function,
            args.soft_label_scale,
            allowed_eval_sets=train_eval_sets,
            include_transitive_pairs=include_transitive,
            min_delta=args.min_delta,
            patent_local_pairs=args.patent_local_pairs,
        )
        train_listwise_groups = build_listwise_groups(
            records,
            train_sequences,
            sequence_index,
            allowed_eval_sets=train_eval_sets,
        )
        if not train_pairs:
            raise ValueError(f"Fold {fold} has no training pairs")
        soft_ps = [pair[2] for pair in train_pairs]
        source_weight_rows.extend(
            source_weight_audit_rows(
                fold,
                train_pairs,
                args.source_balance_mode,
                args.source_max_weight_cap,
            )
        )
        fold_pair_info.append(
            {
                "fold": fold,
                "train_sequences": len(train_sequences),
                "test_sequences": len(test_sequences),
                "held_out_sequences": (
                    0 if args.full_train else len(test_sequences)
                ),
                "train_pairs": len(train_pairs),
                "train_transitive_pairs": transitive_count(train_pairs),
                "train_pair_groups": len(pair_counts_by_group(train_pairs)),
                "train_listwise_groups": len(train_listwise_groups),
                "mean_soft_p": float(sum(soft_ps) / len(soft_ps)),
                "soft_p_away_from_half": float(
                    sum(abs(p - 0.5) for p in soft_ps) / len(soft_ps)
                ),
            }
        )
        fold_data.append(
            (
                train_sequences,
                test_sequences,
                train_pairs,
                train_listwise_groups,
            )
        )
    pd.DataFrame(fold_pair_info).to_csv(args.output_dir / "fold_pair_summary.csv", index=False)
    pd.DataFrame(source_weight_rows).to_csv(
        args.output_dir / "source_weight_audit.csv",
        index=False,
    )
    print(pd.DataFrame(fold_pair_info).to_string(index=False))
    print(
        f"Sequences={len(sequence_ids)} clusters={len(set(cluster_by_sequence.values()))} "
        f"identity_threshold={args.identity_threshold} "
        f"soft_label_function={args.soft_label_function} "
        f"soft_label_scale={args.soft_label_scale} pair_tau={args.pair_tau} "
        f"source_balance_mode={args.source_balance_mode} "
        f"min_delta={args.min_delta} eval_min_delta={args.eval_min_delta} "
        f"exclude_challenge_from_train={args.exclude_challenge_from_train} "
        f"fold_local_transitive_pairs={include_transitive} "
        f"patent_local_pairs={args.patent_local_pairs} "
        f"split={'all_sequences_train' if args.full_train else '4train_1test_until_train_loss_converges'}"
    )
    if args.pair_tau <= 0:
        raise ValueError("--pair-tau must be positive")
    if args.soft_label_scale <= 0:
        raise ValueError("--soft-label-scale must be positive")
    if (
        args.source_balance_mode == "capped_inverse"
        and args.source_max_weight_cap <= 0
    ):
        raise ValueError(
            "--source-max-weight-cap must be positive for capped_inverse"
        )
    if args.dry_run:
        print(f"Dry run complete -> {args.output_dir}")
        return

    if torch is None:
        raise ModuleNotFoundError(
            "Full training requires torch and the ESM-C environment; "
            "--dry-run can be used without them."
        )
    global load_esmc_model, RankingHead, mean_pool_embeddings
    from esmc_loader import load_esmc_model as _load_esmc_model
    from train_pairwise_ranker import RankingHead as _RankingHead
    from train_pairwise_ranker import mean_pool_embeddings as _mean_pool_embeddings

    load_esmc_model = _load_esmc_model
    RankingHead = _RankingHead
    mean_pool_embeddings = _mean_pool_embeddings

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    use_encoder_training = args.estimator == "neural" and (
        args.unfreeze_last_layers > 0 or args.model_variant in {"m3", "m4"}
    )
    encoder = load_esmc_model(
        args.model,
        checkpoint=args.checkpoint,
        device=device,
        dtype="fp32" if use_encoder_training else "auto",
        use_flash_attn=False if use_encoder_training else True,
    )
    encoder.eval()
    args.d_model = encoder.embed.embedding_dim
    embeddings = None
    frozen_embeddings = None
    trainable_start = None
    trainable_parameters = None
    pretrained_encoder_state = None
    lora_injected_modules: list[str] = []
    if use_encoder_training:
        if args.model_variant in {"m3", "m4"}:
            from model_ablation import configure_lora

            trainable_start, trainable_parameters, lora_injected_modules = configure_lora(
                encoder,
                last_layers=args.lora_last_layers,
                rank=args.lora_rank,
                alpha=args.lora_alpha,
                dropout=args.lora_dropout,
            )
            tuning_description = (
                f"LoRA last {args.lora_last_layers} blocks "
                f"(rank={args.lora_rank}, alpha={args.lora_alpha:g})"
            )
        else:
            trainable_start, trainable_parameters = configure_last_layers(
                encoder,
                args.unfreeze_last_layers,
            )
            tuning_description = (
                f"Fine-tuning last {args.unfreeze_last_layers} block(s)"
            )
        pretrained_encoder_state = trainable_encoder_state(encoder)
        print(
            f"{tuning_description}; "
            f"trainable encoder params={sum(p.numel() for p in trainable_parameters) / 1e6:.3f}M"
        )
        # Keep a frozen embedding matrix for within-lineage interpolation reporting.
        trainable_names = {
            name
            for name, parameter in encoder.named_parameters()
            if parameter.requires_grad
        }
        with torch.no_grad():
            for parameter in encoder.parameters():
                parameter.requires_grad = False
            frozen_chunks = []
            for start in range(0, len(sequence_ids), args.embed_batch_size):
                batch_ids = sequence_ids[start : start + args.embed_batch_size]
                frozen_chunks.append(
                    pool_embeddings(
                        encoder,
                        [sequence_by_id[sid] for sid in batch_ids],
                        device,
                    ).float()
                )
            frozen_embeddings = torch.cat(frozen_chunks, dim=0).to(device)
        for name, parameter in encoder.named_parameters():
            parameter.requires_grad = name in trainable_names
        trainable_parameters = [
            parameter for parameter in encoder.parameters() if parameter.requires_grad
        ]
    else:
        embedding_chunks = []
        with torch.no_grad():
            for start in range(0, len(sequence_ids), args.embed_batch_size):
                batch_ids = sequence_ids[start : start + args.embed_batch_size]
                embedding_chunks.append(
                    pool_embeddings(
                        encoder,
                        [sequence_by_id[sid] for sid in batch_ids],
                        device,
                    ).float()
                )
        embeddings = torch.cat(embedding_chunks, dim=0).to(device)
        frozen_embeddings = embeddings
        del encoder
        if device.type == "cuda":
            torch.cuda.empty_cache()

    oof_scores: dict[str, float] = {}
    fold_infos = []
    all_history = []
    checkpoint_dir = args.output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    for fold, (
        train_sequences,
        test_sequences,
        train_pairs,
        train_listwise_groups,
    ) in enumerate(fold_data):
        train_indices = [sequence_index[sid] for sid in sorted(train_sequences)]
        test_ids = sorted(test_sequences)
        test_indices = [sequence_index[sid] for sid in test_ids]
        checkpoint_path = checkpoint_dir / (
            "full_model.pt" if args.full_train else f"fold_{fold}.pt"
        )
        resume_payload = None
        if args.resume_folds and checkpoint_path.exists():
            try:
                resume_payload = torch.load(
                    checkpoint_path,
                    map_location="cpu",
                    weights_only=False,
                )
            except (EOFError, RuntimeError, TypeError, ValueError):
                resume_payload = None
        can_resume = (
            isinstance(resume_payload, dict)
            and resume_payload.get("resume_payload_version") == 1
            and resume_payload.get("test_sequence_ids") == test_ids
            and len(resume_payload.get("calibrated_test_scores", [])) == len(test_ids)
        )
        if can_resume:
            calibrated = torch.tensor(
                resume_payload["calibrated_test_scores"],
                dtype=torch.float32,
            )
            fold_info = resume_payload["fold_info"]
            history = resume_payload["training_history"]
            best_state = None
            print(
                f"fold={fold} resumed from completed checkpoint "
                f"best_epoch={fold_info['best_epoch']}",
                flush=True,
            )
        elif args.estimator == "ridge":
            assert embeddings is not None
            calibrated, fold_info, history, best_state = train_ridge_fold(
                fold,
                embeddings,
                records,
                train_sequences,
                test_indices,
                sequence_ids,
                sequence_index,
                train_eval_sets,
                device,
                args,
            )
        elif use_encoder_training:
            assert trainable_start is not None
            assert trainable_parameters is not None
            assert pretrained_encoder_state is not None
            calibrated, fold_info, history, best_state = train_finetune_fold(
                fold,
                encoder,
                pretrained_encoder_state,
                trainable_start,
                trainable_parameters,
                train_pairs,
                train_listwise_groups,
                train_indices,
                test_indices,
                sequence_ids,
                sequence_by_id,
                device,
                args,
            )
        else:
            assert embeddings is not None
            calibrated, fold_info, history, best_state = train_fold(
                fold,
                embeddings,
                train_pairs,
                train_indices,
                test_indices,
                device,
                args,
            )
        oof_scores.update(dict(zip(test_ids, calibrated.tolist())))
        fold_infos.append(fold_info)
        all_history.extend(history)
        if can_resume:
            del resume_payload
            continue
        checkpoint_payload = {
            "resume_payload_version": 1,
            "training_mode": "full_data" if args.full_train else "oof_cv",
            "fold": fold,
            "model": args.model,
            "best_epoch": fold_info["best_epoch"],
            "head_hidden_dim": args.head_hidden_dim,
            "dropout": args.dropout,
            "identity_threshold": args.identity_threshold,
            "min_delta": args.min_delta,
            "pair_tau": args.pair_tau,
            "soft_label_function": args.soft_label_function,
            "soft_label_scale": args.soft_label_scale,
            "source_balance_mode": args.source_balance_mode,
            "source_max_weight_cap": args.source_max_weight_cap or None,
            "patent_local_pairs": args.patent_local_pairs,
            "eval_min_delta": args.eval_min_delta,
            "pool_region": args.pool_region,
            "variable_pool_window": 0,
            "score_calibration_mean": fold_info["score_calibration_mean"],
            "score_calibration_std": fold_info["score_calibration_std"],
            "unfreeze_last_layers": args.unfreeze_last_layers,
            "model_variant": args.model_variant,
            "multi_view_order": (
                ["global_mean", "cdr_mean", "variable_mean", "bos"]
                if args.model_variant != "m0"
                else None
            ),
            "layer_mix_count": (
                1 if args.model_variant == "m1"
                else 4 if args.model_variant in {"m2", "m3", "m4"}
                else 1
            ),
            "lora_last_layers": (
                args.lora_last_layers if args.model_variant in {"m3", "m4"} else None
            ),
            "lora_rank": (
                args.lora_rank if args.model_variant in {"m3", "m4"} else None
            ),
            "lora_alpha": (
                args.lora_alpha if args.model_variant in {"m3", "m4"} else None
            ),
            "lora_dropout": (
                args.lora_dropout if args.model_variant in {"m3", "m4"} else None
            ),
            "lora_injected_modules": lora_injected_modules or None,
            "aux_activity_weight": args.aux_activity_weight or None,
            "aux_huber_beta": (
                args.aux_huber_beta if args.aux_activity_weight > 0 else None
            ),
            "test_sequence_ids": test_ids,
            "calibrated_test_scores": (
                calibrated.tolist()
                if isinstance(calibrated, np.ndarray)
                else calibrated.detach().cpu().tolist()
            ),
            "fold_info": fold_info,
            "training_history": history,
        }
        if use_encoder_training:
            checkpoint_payload.update(best_state)
        elif args.estimator == "ridge":
            checkpoint_payload["ridge_state_dict"] = best_state
        else:
            checkpoint_payload["head_state_dict"] = best_state
        temporary_checkpoint = checkpoint_dir / f"fold_{fold}.pt.tmp"
        torch.save(checkpoint_payload, temporary_checkpoint)
        temporary_checkpoint.replace(checkpoint_path)

    if args.full_train:
        if len(oof_scores) != len(sequence_ids):
            raise RuntimeError("Full-training prediction count does not match sequence count")
        training_df = split_df.copy()
        training_df["training_score"] = training_df["sequence_id"].map(oof_scores)
        training_df.to_csv(
            args.output_dir / "training_predictions.csv",
            index=False,
        )
        training_context = records.merge(
            training_df[["sequence_id", "training_score"]],
            on="sequence_id",
            how="left",
        )
        training_context.to_csv(
            args.output_dir / "training_context_predictions.csv",
            index=False,
        )
        pd.DataFrame(fold_infos).to_csv(
            args.output_dir / "training_result.csv",
            index=False,
        )
        pd.DataFrame(all_history).to_csv(
            args.output_dir / "training_history.csv",
            index=False,
        )
        summary = {
            "training_mode": "full_data_final_model",
            "validation_metrics_available": False,
            "score_scope": "in-sample training scores calibrated on all training sequences",
            "unique_sequences": len(sequence_ids),
            "sequence_clusters": len(set(cluster_by_sequence.values())),
            "training_pairs": int(fold_infos[0]["train_pairs"]),
            "identity_threshold": args.identity_threshold,
            "pair_tau": args.pair_tau,
            "soft_label_function": args.soft_label_function,
            "soft_label_scale": args.soft_label_scale,
            "source_balance_mode": args.source_balance_mode,
            "source_max_weight_cap": args.source_max_weight_cap or None,
            "patent_local_pairs": args.patent_local_pairs,
            "pool_region": args.pool_region,
            "model": args.model,
            "model_variant": args.model_variant,
            "exclude_challenge_from_train": args.exclude_challenge_from_train,
            "unfreeze_last_layers": args.unfreeze_last_layers,
            "head_learning_rate": args.head_lr,
            "encoder_learning_rate": (
                args.encoder_lr if use_encoder_training else None
            ),
            "fixed_epochs": args.fixed_epochs or None,
            "seed": args.seed,
            "checkpoint": str(checkpoint_dir / "full_model.pt"),
            "best_epoch": int(fold_infos[0]["best_epoch"]),
            "best_train_loss": float(fold_infos[0]["best_train_loss"]),
            "score_calibration_mean": float(
                fold_infos[0]["score_calibration_mean"]
            ),
            "score_calibration_std": float(
                fold_infos[0]["score_calibration_std"]
            ),
        }
        (args.output_dir / "full_train_summary.json").write_text(
            json.dumps(
                summary,
                ensure_ascii=False,
                indent=2,
                allow_nan=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"Full-data training complete -> "
            f"{checkpoint_dir / 'full_model.pt'}",
            flush=True,
        )
        return

    if len(oof_scores) != len(sequence_ids):
        raise RuntimeError("OOF prediction count does not match sequence count")
    oof_df = split_df.copy()
    oof_df["oof_score"] = oof_df["sequence_id"].map(oof_scores)
    oof_df.to_csv(args.output_dir / "oof_predictions.csv", index=False)
    context_oof = records.merge(oof_df[["sequence_id", "fold", "oof_score"]], on="sequence_id", how="left")
    context_oof.to_csv(args.output_dir / "oof_context_predictions.csv", index=False)

    group_metrics, patent_metrics, overall = build_metrics(context_oof, args.eval_min_delta)
    group_metrics.to_csv(args.output_dir / "comparison_group_metrics.csv", index=False)
    patent_metrics.to_csv(args.output_dir / "patent_metrics.csv", index=False)
    calibrated_group_metrics, calibrated_patent_metrics, calibrated_overall = build_metrics(
        context_oof.assign(fold=0),
        args.eval_min_delta,
    )
    calibrated_group_metrics.to_csv(
        args.output_dir / "calibrated_oof_comparison_group_metrics.csv",
        index=False,
    )
    calibrated_patent_metrics.to_csv(
        args.output_dir / "calibrated_oof_patent_metrics.csv",
        index=False,
    )
    stratified = build_stratified_reports(context_oof, args.eval_min_delta, args.output_dir)
    within_lineage = {}
    if args.estimator == "ridge":
        within_lineage = {
            "skipped": True,
            "reason": "within-lineage neural interpolation is not part of ridge baseline",
        }
    elif frozen_embeddings is not None:
        args.d_model = int(frozen_embeddings.shape[1])
        within_lineage = evaluate_within_lineage_interpolation(
            frozen_embeddings,
            records,
            sequence_index,
            device,
            args,
            args.output_dir,
        )
    pd.DataFrame(fold_infos).to_csv(args.output_dir / "fold_results.csv", index=False)
    pd.DataFrame(all_history).to_csv(args.output_dir / "training_history.csv", index=False)
    summary = {
        **overall,
        "calibrated_oof_macro_patent_spearman": calibrated_overall[
            "macro_patent_fold_local_spearman"
        ],
        "calibrated_oof_macro_patent_kendall": calibrated_overall[
            "macro_patent_fold_local_kendall"
        ],
        "calibrated_oof_patents_for_correlation": calibrated_overall[
            "evaluated_patents_for_correlation"
        ],
        "unique_sequences": len(sequence_ids),
        "sequence_clusters": len(set(cluster_by_sequence.values())),
        "n_folds": args.n_folds,
        "identity_threshold": args.identity_threshold,
        "min_activity_delta": args.eval_min_delta,
        "pair_tau": args.pair_tau,
        "soft_label_function": args.soft_label_function,
        "soft_label_scale": args.soft_label_scale,
        "source_balance_mode": args.source_balance_mode,
        "source_max_weight_cap": args.source_max_weight_cap or None,
        "patent_local_pairs": args.patent_local_pairs,
        "train_min_delta": args.min_delta,
        "pool_region": args.pool_region,
        "variable_pool_window": 0,
        "model_variant": args.model_variant,
        "estimator": args.estimator,
        "ridge_alpha": args.ridge_alpha if args.estimator == "ridge" else None,
        "pair_loss_weight": args.pair_loss_weight,
        "listwise_weight": args.listwise_weight or None,
        "listwise_temperature": (
            args.listwise_temperature if args.listwise_weight > 0 else None
        ),
        "rank_huber_weight": args.rank_huber_weight or None,
        "rank_huber_beta": (
            args.rank_huber_beta if args.rank_huber_weight > 0 else None
        ),
        "multi_view_order": (
            ["global_mean", "cdr_mean", "variable_mean", "bos"]
            if args.model_variant != "m0"
            else None
        ),
        "layer_mix_count": (
            1 if args.model_variant == "m1"
            else 4 if args.model_variant in {"m2", "m3", "m4"}
            else 1
        ),
        "lora_last_layers": (
            args.lora_last_layers if args.model_variant in {"m3", "m4"} else None
        ),
        "lora_rank": args.lora_rank if args.model_variant in {"m3", "m4"} else None,
        "lora_alpha": args.lora_alpha if args.model_variant in {"m3", "m4"} else None,
        "lora_dropout": (
            args.lora_dropout if args.model_variant in {"m3", "m4"} else None
        ),
        "aux_activity_weight": args.aux_activity_weight or None,
        "aux_huber_beta": (
            args.aux_huber_beta if args.aux_activity_weight > 0 else None
        ),
        "exclude_challenge_from_train": args.exclude_challenge_from_train,
        "unfreeze_last_layers": args.unfreeze_last_layers,
        "head_learning_rate": args.head_lr,
        "encoder_learning_rate": args.encoder_lr if use_encoder_training else None,
        "fixed_epochs": args.fixed_epochs or None,
        "min_epochs": args.min_epochs,
        "patience": args.patience,
        "metric_filter": args.metric_filter or None,
        "cv_protocol": "5-fold OOF; each fold trains on the other 4 until train loss converges",
        "pair_weighting": (
            f"function={args.soft_label_function}; "
            f"scale={args.soft_label_scale}; tau={args.pair_tau}; "
            "loss = p*softplus(-Δs) + (1-p)*softplus(+Δs)"
        ),
        "score_calibration": "z-score against each fold's training-sequence scores",
        "cross_patent_raw_correlation_computed": False,
        "official_pairwise_metric_scope": "same outer fold and same comparison_group only",
        "calibrated_oof_correlation_is_secondary": True,
        "stratified_metrics": stratified,
        "within_lineage_interpolation": within_lineage,
        "primary_recommendation": {
            "train_on": "standard comparable contexts (F020 Table-25 kept; Table-36 excluded from train)",
            "formal_pair_threshold": f"|ΔpActivity| >= {args.eval_min_delta:g}",
            "report_separately": [
                "standard fold-local ranking",
                "F020 Table-36 cross-lineage challenge OOF",
                "within-lineage leave-one-out interpolation",
            ],
            "do_not": "unfreeze additional ESM-C layers to chase F020 Table-36",
        },
    }
    (args.output_dir / "cv_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "stratified_summary.json").write_text(
        json.dumps(
            {
                "min_activity_delta": args.eval_min_delta,
                "pair_tau": args.pair_tau,
                "soft_label_function": args.soft_label_function,
                "soft_label_scale": args.soft_label_scale,
                "source_balance_mode": args.source_balance_mode,
                "source_max_weight_cap": args.source_max_weight_cap or None,
                "exclude_challenge_from_train": args.exclude_challenge_from_train,
                "stratified_metrics": stratified,
                "within_lineage_interpolation": within_lineage,
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=True))
    print(f"Wrote five-fold OOF results -> {args.output_dir}")


if __name__ == "__main__":
    main()
