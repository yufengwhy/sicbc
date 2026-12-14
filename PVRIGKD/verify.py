"""Audit the package with the Python standard library, optionally comparing a fresh replay."""
from pathlib import Path
from collections import Counter
import argparse
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
COUNTS = {"20H5_LOCK12": 14, "PVRIG-A50": 13, "PVRIG-A104": 12, "A32-131": 11}


def check(condition, error):
    if not condition:
        raise ValueError(error)


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(seq):
    return hashlib.sha256(seq.encode("ascii")).hexdigest()


def validate(require_weights=False):
    from train import training_data
    training_data()
    paths = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in paths:
        sha, rel = line.split("  ", 1)
        path = (ROOT / rel).resolve()
        check(path.is_relative_to(ROOT), "Unexpected path")
        content = path.read_bytes()
        valid = hashlib.sha256(content).hexdigest() == sha
        # Windows Git can expand LF to CRLF for an entire text file on checkout.
        if not valid and path.suffix in {".py", ".md", ".html", ".json", ".fasta", ".yml"}:
            lf = content.replace(b"\r\n", b"\n")
            valid = (lf.replace(b"\n", b"\r\n") == content
                     and hashlib.sha256(lf).hexdigest() == sha)
        check(valid, "Hash mismatch: " + rel)
    print(f"Verified {len(paths)} file hashes")
    spec = json.loads((ROOT / "weights.json").read_text(encoding="utf8"))
    rel = "model/B_sigmoid_M0_seed7_KD79.pt"
    check(list(spec["files"]) == [rel], "Expected one KD79 model file")
    target = ROOT / rel
    if require_weights or target.exists():
        check(target.is_file(), "Run python get_weights.py to install the published model")
        with target.open("rb") as stream:
            check(hashlib.file_digest(stream, "sha256").hexdigest() == spec["files"][rel]["sha256"],
                  "Check " + rel)
        print("Verified the published KD79 model")
    else:
        print("Source checkout verified. Run python get_weights.py to install the model.")
    cfg = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    check((cfg["epoch"],cfg["training_sequences"],cfg["source_size_per_parent"],cfg["top_k"]) == (25,79,100000,2000), "Configuration")
    proof = json.loads((RESULTS / "reproduction.json").read_text(encoding="utf8"))
    check(cfg["checkpoint"] == rel and cfg["checkpoint_sha256"] == spec["files"][rel]["sha256"]
          == proof["training"]["published_sha256"] == proof["training"]["reproduced_sha256"]
          == proof["inference"]["scored_checkpoint_sha256"], "Published model identity")
    check(proof["exact_numeric_reproduction"] and proof["training"]["matching_epoch_losses"] == 25
          and proof["weights"]["exact_tensors"] == proof["weights"]["tensors"] == 27
          and proof["inference"]["exact_scores"] == proof["inference"]["matching_ranks"] == 8000,
          "Reproduction report")
    ref = rows(RESULTS / "top2000.csv")
    raw = rows(ROOT / "data/top2000_inputs.csv")
    check(len(raw) == len(ref) == len({r["sequence"] for r in raw}) == 8000, "Input count")
    check(all(list(r) == ["parent_id", "sequence"] for r in raw), "Columns")
    check(Counter((r["parent_id"],r["sequence"]) for r in raw) == Counter((r["parent_id"],r["sequence"]) for r in ref), "Inputs differ")
    check(all(key(r["sequence"]) == r["sequence_sha256"] for r in ref), "Sequence digest")
    sub = rows(ROOT / "candidates/submission_50.csv")
    check([int(r["submission_rank"]) for r in sub] == list(range(1,51)), "July order")
    check(len({r["name"] for r in sub}) == 50 and Counter(r["parent_id"] for r in sub) == COUNTS, "Submission counts")
    indexed = {r["sequence_sha256"]: r for r in ref}
    check(len(indexed) == 8000 and sum(bool(r["name"]) for r in ref) == 50, "Annotations")
    for group, n in COUNTS.items():
        group_rows = [r for r in ref if r["parent_id"] == group]
        check(len(group_rows) == 2000, group)
        ordered = sorted(group_rows, key=lambda r: (-float(r["delta"]), r["sequence_sha256"]))
        check(group_rows == ordered, group + " not ordered")
        check(sum(bool(r["submission_rank"]) for r in ordered) == n, group + " marked rows")
        meta = cfg["parents"][group]
        check(float(ordered[-1]["delta"]) == meta["cutoff_delta"] > meta["next_delta"], group + " cutoff")
        last = {}
        first = {}
        for i,r in enumerate(ordered,1):
            x = float(r["delta"])
            check(math.isfinite(x) and int(r["position"]) == i, "Position")
            first.setdefault(x,i)
            last[x] = i
        for r in ordered:
            x = float(r["delta"])
            check((int(r["rank"]),int(r["rank_last"])) == (first[x],last[x]), "Ties")
    fasta = (ROOT / "candidates/submission_50.fasta").read_text(encoding="ascii").splitlines()
    check(len(fasta) == 100, "FASTA length")
    for i, r in enumerate(sub):
        item = indexed[r["sequence_sha256"]]
        check(all(r[k] == item[k] for k in ["parent_id","submission_rank","name","sequence","rank_last","delta"]),r["name"])
        check(r["rank_in_100k"] == item["rank"] and int(r["rank_last"]) <= 2000 and r["in_top2000"] == "1", "Rank check")
        check(float(r["top2000_cutoff"]) == cfg["parents"][r["parent_id"]]["cutoff_delta"], "Submission cutoff")
        check(float(r["margin"]) == float(r["delta"]) - float(r["top2000_cutoff"]), "Submission margin")
        check(fasta[2*i].split()[0] == ">"+r["name"] and fasta[2*i+1] == r["sequence"], "FASTA mismatch")
    check(sum(int(r["in_top2000"]) for r in sub) == cfg["submitted_hits"] == 50, "Top 2000 coverage")
    trainfile = ROOT / "training/kd_context_records.csv"
    train = rows(trainfile)
    masks = json.loads((ROOT / "training/cdr_masks.json").read_text(encoding="utf-8-sig"))
    trainseq = {r["sequence"] for r in train}
    check(len(train) == len(trainseq) == len({r["sequence_id"] for r in train}) == 79, "Training count")
    check(trainseq == set(masks) and not trainseq.intersection(r["sequence"] for r in sub), "Training masks or overlap")
    check(hashlib.sha256(trainfile.read_bytes()).hexdigest() == "58ac3297a9e7b817601db211b70a87e421562e4561e28abfe313cb638f769bcb", "Training data identity")
    for r in train:
        check(r["label_source_metric"] == r["label_source_metrics_considered"] == "KD", "Unexpected endpoint")
        check(float(r["value_nM_best"]) > 0 and float(r["pActivity"]) == float(r["pKD"]), "Labels")
        check(math.isclose(float(r["pKD"]), 9-math.log10(float(r["value_nM_best"])), abs_tol=1e-10), "KD conversion")
    sizes = Counter(r["comparison_group_id"] for r in train)
    check(len(sizes)==5 and sum(math.comb(n,2) for n in sizes.values())==987, "Pair counts")
    history = rows(ROOT / "training/training_history.csv")
    check([int(item["epoch"]) for item in history] == list(range(1,26)), "Training history")
    check(all(math.isfinite(float(item["train_loss"])) for item in history), "Training loss")
    check(len(rows(ROOT / "training/training_predictions.csv")) == 79, "Training scores")
    check(float(history[-1]["train_loss"]) == 0.23207349922760884, "Final loss")
    print("Verified 25 epochs and 79 training scores")
    print("Verified 4 x 2000 entries, all 50 July submissions, positions, scores and FASTA")
    return ref


def compare(reference, predictions):
    new = rows(predictions)
    lookup = {(r["parent_id"],r["sequence"]): r for r in new}
    check(len(lookup) == len(new) == len(reference), "Replay count")
    diffs = []
    rank_changes = submitted_changes = 0
    for r in reference:
        q = lookup[(r["parent_id"],r["sequence"])]
        check(key(q["sequence"]) == q["sequence_sha256"] and math.isfinite(float(q["delta"])), "Prediction row")
        change = int(q["rank"]) != int(r["rank"])
        rank_changes += int(change)
        submitted_changes += int(change and bool(r["name"]))
        diffs.append(abs(float(q["delta"]) - float(r["delta"])))
    print(f"Replayed {len(new)} rows. Max absolute delta difference {max(diffs):.10g}. "
          f"Rank changes {rank_changes}, including {submitted_changes} submitted rows.")
    check(max(diffs) == 0 and rank_changes == 0, "Compare software versions, precision and batch size.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--with-weights", action="store_true", help="Include the KD79 checkpoint in validation")
    args = parser.parse_args()
    ref = validate(args.with_weights)
    if args.predictions:
        compare(ref, args.predictions)
