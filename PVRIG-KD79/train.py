"""Fit the published KD79 model from its external initialization and the 79 training records."""
from pathlib import Path
from collections import Counter
import argparse
import csv
import hashlib
import json
import math
import os
import runpy
import sys

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "training"
BASE_SHA = "e4232c30fd35fe2f57051ec88a703996ac94520580b4b836894207a3d45d9ff8"
DATA_SHA = "58ac3297a9e7b817601db211b70a87e421562e4561e28abfe313cb638f769bcb"
MASK_SHA = "8d55ebbabaca6cefa48c5a2328b1cddcec69deeecb827eeb7fe820c89bc03c4a"
ARGS_SHA = "e8fe62a95b1b660d27fca5cb02ee3c61ca84219dabf01bb230afd9102dc4165c"


def sha(p):
    with p.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def training_data():
    data = TRAIN / "kd_context_records.csv"
    masks = TRAIN / "cdr_masks.json"
    config = TRAIN / "args.json"
    for path, expected in [(data, DATA_SHA), (masks, MASK_SHA), (config, ARGS_SHA)]:
        check(sha(path) == expected, f"Restore the published file {path.name}")
    records = rows(data)
    sequences = {r["sequence"] for r in records}
    check(len(records) == len(sequences) == len({r["sequence_id"] for r in records}) == 79, "Expected 79 sequences")
    check(sequences == set(json.loads(masks.read_text(encoding="utf-8-sig"))), "Restore the matching masks")
    for rec in records:
        check(rec["label_source_metric"] == rec["label_source_metrics_considered"] == "KD", "Expected KD labels")
        kd = float(rec["value_nM_best"])
        check(kd > 0 and math.isclose(9 - math.log10(kd), float(rec["pKD"]), abs_tol=1e-10)
              and float(rec["pActivity"]) == float(rec["pKD"]), "Check KD units and pKD")
    sizes = Counter(r["comparison_group_id"] for r in records)
    check(len(sizes) == 5 and sum(math.comb(n, 2) for n in sizes.values()) == 987, "Check the five comparison groups")
    print("Verified 79 KD sequences, 79 annotations and 987 within-group pairs.", flush=True)
    return json.loads(config.read_text(encoding="utf8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Local ESMC-600M directory")
    parser.add_argument("--out", type=Path, default=ROOT / "run/training", help="Fresh output directory")
    parser.add_argument("--audit", action="store_true", help="Check the inputs and pair construction only")
    args = parser.parse_args()
    base = args.base.resolve()
    out = args.out.resolve()
    flags = training_data()
    check(list(base.glob("*.safetensors")) == [base / "model.safetensors"] and sha(base / "model.safetensors") == BASE_SHA,
          "Use the ESMC-600M initialization specified in README.md")
    check(not out.exists() or (out.is_dir() and not any(out.iterdir())), "Select a fresh destination with --out")
    flags[flags.index("--checkpoint") + 1] = str(base)
    flags[flags.index("--output-dir") + 1] = str(out)
    if args.audit:
        flags.append("--dry-run")
    os.chdir(ROOT)
    os.environ.update(OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", OPENBLAS_NUM_THREADS="2", HF_HUB_OFFLINE="1")
    target = ROOT / "src/train_pairwise_cv.py"
    sys.argv = [str(target), *flags]
    sys.path.insert(0, str(target.parent))
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    expected = os.environ.get("PVRIG_EXPECT_UUID")
    if expected:
        check(torch.cuda.device_count() == 1 and
              str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") ==
              expected.lower().removeprefix("gpu-"), "Check the selected execution environment")
    if torch.cuda.is_available() and os.environ.get("PVRIG_MEMORY_FRACTION"):
        torch.cuda.memory.set_per_process_memory_fraction(float(os.environ["PVRIG_MEMORY_FRACTION"]))
    print("KD79 | M0 | Seed 7 | 25 epochs | full-data fit", flush=True)
    runpy.run_path(str(target), run_name="__main__")
    fold = rows(out / "fold_pair_summary.csv")[0]
    check((int(fold["train_sequences"]), int(fold["train_pairs"]), int(fold["held_out_sequences"])) == (79,987,0),
          "Check the full-data pair table")
    if args.audit:
        print("Audit complete.")
        return
    hist = rows(out / "training_history.csv")
    cfg = json.loads((out / "full_train_summary.json").read_text(encoding="utf-8-sig"))
    check([int(r["epoch"]) for r in hist] == list(range(1,26)) and cfg["fixed_epochs"] == cfg["best_epoch"] == 25
          and cfg["seed"] == 7 and cfg["training_pairs"] == 987 and cfg["unique_sequences"] == 79, "Check the 25 epochs")
    print("Final model SHA-256", sha(out / "checkpoints/full_model.pt"), flush=True)


if __name__ == "__main__":
    main()
