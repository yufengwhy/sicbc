"""Compute training-set Spearman correlations with average ranks for ties."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import json
from statistics import correlation, mean

ROOT = Path(__file__).resolve().parent


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def ranks(x):
    positions = defaultdict(list)
    for index, value in enumerate(sorted(x), 1):
        positions[value].append(index)
    return [mean(positions[value]) for value in x]


def metrics(predictions):
    train = rows(ROOT/"training/kd_context_records.csv")
    predicted = rows(predictions)
    scores = {r["sequence_id"]: r for r in predicted}
    if len(scores) != 79 or len(predicted) != 79 or len(train) != 79:
        raise ValueError("Supply the 79 training records and corresponding predictions")
    groups = defaultdict(list)
    for r in train:
        pred = scores[r["sequence_id"]]
        if pred["sequence"] != r["sequence"] or r["label_source_metric"] != "KD":
            raise ValueError("Check sequence and label identity")
        groups[r["comparison_group_id"]].append((float(r["pKD"]), float(pred["training_score"])))
    values = []
    for name, pairs in sorted(groups.items()):
        truth, model = zip(*pairs)
        rho = None
        if len(pairs) >= 3 and len(set(truth)) >= 2 and len(set(model)) >= 2:
            rho = correlation(ranks(truth), ranks(model))
        values.append(dict(group=name, sequences=len(pairs), spearman=rho))
    used = [r for r in values if r["spearman"] is not None]
    den = sum(r["sequences"] for r in used)
    average = sum(r["sequences"] * r["spearman"] for r in used) / den
    return dict(scope="training_set", weighting="sequence_count", minimum_group_size=3,
                included_groups=len(used), included_sequences=den, weighted_spearman=average, groups=values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=ROOT/"training/training_predictions.csv")
    args = parser.parse_args()
    print(json.dumps(metrics(args.predictions), ensure_ascii=False, indent=2))
