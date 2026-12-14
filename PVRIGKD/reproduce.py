"""Train KD79, compare every learned tensor and epoch, then rank all four groups."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from training_metrics import metrics

ROOT = Path(__file__).resolve().parent
PUBLISHED = ROOT / "model/B_sigmoid_M0_seed7_KD79.pt"
TRAIN = ROOT / "training"


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(test, label):
    if not test:
        raise ValueError("Check " + label)


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def write_json(p, value):
    with p.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def run(script, *args):
    env = dict(os.environ, PYTHONHASHSEED="7", PYTHONUTF8="1", HF_HUB_OFFLINE="1",
               OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", OPENBLAS_NUM_THREADS="2")
    subprocess.run([sys.executable, "-B", "-X", "utf8", "-u", str(ROOT / script),
                    *map(str, args)], check=True, cwd=ROOT, env=env)


def compare_training(run_dir):
    summary = read_json(run_dir / "full_train_summary.json")
    for k, target in {"unique_sequences":79, "sequence_clusters":42, "training_pairs":987,
                      "fixed_epochs":25, "best_epoch":25, "seed":7, "model_variant":"m0",
                      "training_mode":"full_data_final_model"}.items():
        require(summary[k] == target, k)
    fixed = ["fold_pair_summary.csv", "source_weight_audit.csv", "split_assignments.csv"]
    structure = {f:rows(TRAIN/f) == rows(run_dir/f) for f in fixed}
    published, actual = [rows(d/"training_history.csv") for d in (TRAIN, run_dir)]
    require([int(r["epoch"]) for r in actual] == list(range(1,26)) and len(published)==25, "training history")
    deltas = [abs(float(i["train_loss"]) - float(j["train_loss"])) for i,j in zip(published, actual)]
    require(all(map(math.isfinite, deltas)), "loss values")
    predictions = []
    for d in (TRAIN, run_dir):
        predictions.append({r["sequence_id"]: float(r["training_score"])
                            for r in rows(d/"training_predictions.csv")})
    require(predictions[0].keys() == predictions[1].keys() and len(predictions[0]) == 79, "training sequences")
    train_diff = max(abs(predictions[0][k]-predictions[1][k]) for k in predictions[0])
    checkpoint = run_dir / "checkpoints/full_model.pt"
    return dict(training_sequences=79, groups=5, pairs=987, seed=7, epochs=len(actual),
                inputs_match=all(structure.values()), history_match=actual == published,
                matching_epoch_losses=sum(x == 0 for x in deltas), max_abs_loss_difference=max(deltas),
                final_loss=float(actual[-1]["train_loss"]), max_abs_training_score_difference=train_diff,
                published_sha256=sha(PUBLISHED), reproduced_sha256=sha(checkpoint))


def compare_weights(path):
    import torch
    torch.set_num_threads(3)
    first, second = [torch.load(f, map_location="cpu", weights_only=True) for f in (PUBLISHED, path)]
    scalars = ["model", "model_variant", "best_epoch", "training_mode", "score_calibration_mean",
               "score_calibration_std", "pool_region", "unfreeze_last_layers", "head_hidden_dim"]
    same = all(first[k] == second[k] for k in scalars)
    maximum = 0.0
    groups = {}
    for name in ("encoder_trainable_state_dict", "head_state_dict"):
        a, b = first[name], second[name]
        require(a.keys() == b.keys() and len(a), name+" keys")
        elements = matches = 0
        for k, v in a.items():
            other = b[k]
            require(v.shape == other.shape and v.dtype == other.dtype, "tensor "+k)
            elements += v.numel()
            if torch.equal(v, other):
                matches += 1
            else:
                gap = (v.double()-other.double()).abs().max().item()
                require(math.isfinite(gap), "finite tensor values")
                maximum = max(maximum, gap)
        groups[name] = dict(tensors=len(a), exact_tensors=matches, elements=elements)
    return dict(groups=groups, model_and_calibration_match=same,
                parameter_elements=sum(g["elements"] for g in groups.values()),
                tensors=sum(g["tensors"] for g in groups.values()),
                exact_tensors=sum(g["exact_tensors"] for g in groups.values()),
                max_abs_weight_difference=maximum)


def compare_predictions(output, checkpoint):
    info = read_json(output.with_suffix(".json"))
    require(info["checkpoint_sha256"] == sha(checkpoint), "checkpoint provenance")
    require(info["input_sha256"] == sha(ROOT/"data/top2000_inputs.csv"), "inference input")
    records = rows(output)
    indexed = {(r["parent_id"],r["sequence"]):r for r in records}
    refs = rows(ROOT / "results/top2000.csv")
    require(len(indexed) == len(records) == len(refs) == 8000, "8000 distinct predictions")
    total_diff = 0.0
    same_order = same_rank = same_score = selected = same_selected = 0
    for r in refs:
        q = indexed[(r["parent_id"],r["sequence"])]
        require(q["sequence_sha256"] == r["sequence_sha256"], "sequence identity")
        delta_diff = abs(float(r["delta"]) - float(q["delta"]))
        require(math.isfinite(delta_diff), "scores")
        total_diff = max(total_diff, delta_diff)
        same_score += int(delta_diff == 0)
        rank_match = int(r["rank"]) == int(q["rank"])
        same_rank += int(rank_match)
        same_order += int(int(r["position"]) == int(q["position"]))
        if r["submission_rank"]:
            selected += 1
            same_selected += int(rank_match)
    require(selected == 50, "submission IDs")
    return dict(rows=len(records), exact_scores=same_score, max_abs_delta_difference=total_diff,
                matching_ranks=same_rank, matching_positions=same_order, submissions=selected,
                matching_submission_ranks=same_selected, batch=info["batch"], precision=info["dtype"],
                scored_checkpoint_sha256=info["checkpoint_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path, help="Local ESMC-600M directory")
    parser.add_argument("--out", type=Path, default=ROOT / "run/reproduction", help="Fresh run directory")
    parser.add_argument("--from-training", type=Path, help="Reuse a completed run from train.py")
    args = parser.parse_args()
    base = args.base.resolve()
    out = args.out.resolve()
    require(not out.exists() or (out.is_dir() and not any(out.iterdir())), "fresh output directory with --out")
    out.mkdir(parents=True,exist_ok=True)
    run("verify.py", "--with-weights")
    if args.from_training:
        fitted = args.from_training.resolve()
    else:
        fitted = out / "training"
        run("train.py", "--base", base, "--out", fitted)
    checkpoint = fitted / "checkpoints/full_model.pt"
    require(not checkpoint.samefile(PUBLISHED), "independently trained checkpoint")
    training = compare_training(fitted)
    training["weighted_training_spearman"] = metrics(fitted / "training_predictions.csv")["weighted_spearman"]
    print("Matching epoch losses", training["matching_epoch_losses"], "/ 25", flush=True)
    output = out / "predictions.csv"
    run("inference.py", "--base", base, "--weights", checkpoint, "--output", output)
    predictions = compare_predictions(output, checkpoint)
    weights = compare_weights(checkpoint)
    print("Matching parameter tensors", weights["exact_tensors"], "/", weights["tensors"])
    print("Matching scores", predictions["exact_scores"], "/ 8000")
    print("Matching ranks", predictions["matching_ranks"], "/ 8000")
    print("Matching submission ranks", predictions["matching_submission_ranks"], "/ 50")
    exact = (training["inputs_match"] and training["history_match"]
             and training["max_abs_training_score_difference"] == 0
             and weights["model_and_calibration_match"] and weights["exact_tensors"] == weights["tensors"]
             and predictions["exact_scores"] == predictions["matching_ranks"] == predictions["matching_positions"] == 8000
             and predictions["matching_submission_ranks"] == 50)
    report = dict(training=training, weights=weights, inference=predictions, exact_numeric_reproduction=exact)
    write_json(out / "reproduction.json", report)
    print("Comparison report", out / "reproduction.json")
    require(exact,"reproduction.json for numerical differences")


if __name__ == "__main__":
    main()
