"""Score PVRIG sequences by parent and sequence with the published or reproduced weights."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import os
import sys

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model/B_sigmoid_M0_seed7_KD79.pt"
MODEL_SHA = "360751135db2e05c9a6609147cf15179cd47d6649c333e5c0c9e15f880fb5a89"
BASE_SHA = "e4232c30fd35fe2f57051ec88a703996ac94520580b4b836894207a3d45d9ff8"
PARENTS_SHA = "599aa15184ce349a3df0b0cdd825baf84c2b9d4fead669f61a644dd62821e16c"


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key(sequence):
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def read_input(path, parents):
    groups = {parent: set() for parent in parents}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["parent_id", "sequence"]:
            raise ValueError("Input columns must be parent_id,sequence")
        for i, row in enumerate(reader, 2):
            p, seq = row["parent_id"], row["sequence"]
            if p not in parents or not seq or len(seq) != len(parents[p]["sequence"]):
                raise ValueError(f"Check parent and sequence length at line {i}")
            if set(seq) - set("ACDEFGHIKLMNPQRSTVWY") or seq in groups[p]:
                raise ValueError(f"Check sequence and uniqueness at line {i}")
            groups[p].add(seq)
    if not any(groups.values()):
        raise ValueError("Supply at least one sequence")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path, help="External local ESMC-600M directory")
    parser.add_argument("--input", type=Path, default=ROOT / "data/top2000_inputs.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "run/predictions.csv")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--weights", type=Path, default=MODEL, help="Model checkpoint for scoring")
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("Choose a positive batch size")
    out = args.output.resolve()
    if out.suffix.lower() != ".csv" or out.exists() or out.with_suffix(".json").exists():
        parser.error("Use a fresh .csv output path to protect existing files")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.update(OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", OPENBLAS_NUM_THREADS="2")
    weights = args.weights.resolve()
    actual_sha = digest(weights)
    if weights == MODEL and actual_sha != MODEL_SHA:
        raise ValueError("Restore the published model file")
    parentfile = ROOT / "data/parents.json"
    for path, expected in [(parentfile, PARENTS_SHA),
                           (args.base / "model.safetensors", BASE_SHA)]:
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Check the file and its SHA-256 hash: {path}")
    if len(list(args.base.glob("*.safetensors"))) != 1:
        raise ValueError("Only one safetensors file is expected in --base")
    parents = json.loads(parentfile.read_text(encoding="utf8"))
    groups = read_input(args.input, parents)
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    from scoring import load_model, score_raw
    from importlib.metadata import version
    torch.set_num_threads(4)
    expected = os.environ.get("PVRIG_EXPECT_UUID")
    if expected:
        if (torch.cuda.device_count() != 1 or
                str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") !=
                expected.lower().removeprefix("gpu-")):
            raise RuntimeError("Check the selected execution environment")
    if torch.cuda.is_available() and os.environ.get("PVRIG_MEMORY_FRACTION"):
        torch.cuda.memory.set_per_process_memory_fraction(float(os.environ["PVRIG_MEMORY_FRACTION"]))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = args.precision
    encoder, head, std, payload = load_model(ROOT / "src", args.base, weights, dev, dtype)
    if (payload["best_epoch"], payload["model_variant"]) != (25, "m0"):
        raise ValueError("Choose the M0 checkpoint from epoch 25")
    results = []
    with torch.inference_mode():
        for p, seqs in groups.items():
            if not seqs:
                continue
            ref, pos = parents[p]["sequence"], parents[p]["imgt_pool_1based"]
            pool = sorted(seqs, key=key)
            baseline = score_raw(encoder, head, [ref], pos, dev).item()
            scores = []
            for start in range(0, len(pool), args.batch):
                chunk = pool[start:start+args.batch]
                padded = chunk + [ref] * (args.batch - len(chunk))
                raw = score_raw(encoder, head, padded, pos, dev)[:len(chunk)]
                scores.extend(((raw - baseline) / std).cpu().tolist())
            if not all(map(math.isfinite, scores)):
                raise ValueError("Check the numerical scores")
            # Stable ordering by SHA-256 within score ties, with shared rank.
            last = None
            for i, (seq, value) in enumerate(sorted(zip(pool, scores), key=lambda t: -t[1]), 1):
                if last != value:
                    rank = i
                last = value
                results.append(dict(parent_id=p, position=i, rank=rank, delta=value,
                                    sequence=seq, sequence_sha256=key(seq)))
            print(f"{p}: {len(seqs)} scored", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    meta = dict(torch=str(torch.__version__), esm=version("esm"), safetensors=version("safetensors"),
                dtype=dtype, batch=args.batch, calibration_std=std,
                input_sha256=digest(args.input), checkpoint_sha256=actual_sha,
                base_sha256=BASE_SHA, total=len(results))
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf8")
    print("Predictions saved to", out)


if __name__ == "__main__":
    main()
