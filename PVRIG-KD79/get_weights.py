"""Install the published KD79 checkpoint and verify its SHA-256 hash."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def origin():
    try:
        remote = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=ROOT,
                                         text=True, stderr=subprocess.DEVNULL).strip().removesuffix("/")
    except (FileNotFoundError, subprocess.CalledProcessError):
        return ""
    match = re.fullmatch(r"(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)([\w.-]+/[\w.-]+)", remote)
    return match.group(1).removesuffix(".git") if match else ""


def install(archive, spec, tmp):
    rel, value = next(iter(spec["files"].items()))
    dest = ROOT / rel
    with zipfile.ZipFile(archive) as z:
        info = z.getinfo(spec["prefix"] + "/" + rel)
        if info.file_size != value["bytes"] or info.file_size > 200_000_000:
            raise ValueError("Check release size for " + rel)
        staged = tmp / dest.name
        with z.open(info) as source, staged.open("xb") as f:
            shutil.copyfileobj(source, f, 1 << 20)
        if sha(staged) != value["sha256"]:
            raise ValueError("Check SHA-256 for " + rel)
    dest.parent.mkdir(exist_ok=True, parents=True)
    staged.replace(dest)
    print("Installed and verified", rel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--archive", type=Path, help="Release ZIP already on disk")
    group.add_argument("--repo", help="GitHub OWNER/REPOSITORY, defaults to the origin remote")
    args = parser.parse_args()
    spec = json.loads((ROOT/"weights.json").read_text(encoding="utf8"))
    rel = "model/B_sigmoid_M0_seed7_KD79.pt"
    if list(spec["files"]) != [rel]:
        raise ValueError("Check the KD79 model entry in weights.json")
    dest = ROOT / rel
    if dest.exists():
        if sha(dest) != spec["files"][rel]["sha256"]:
            raise FileExistsError("Preserve the existing file and select a clean folder: " + rel)
        print("Verified KD79 model", rel)
        return
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".weight-fetch-") as dirname:
        tmp = Path(dirname)
        archive = args.archive
        if archive is None:
            repo = args.repo or origin()
            if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_.-]+",repo) or repo.split("/")[1] in (".",".."):
                parser.error("Specify --repo OWNER/REPOSITORY or --archive PATH")
            archive = tmp/"release.zip"
            url = f"https://github.com/{repo}/releases/download/{spec['tag']}/{spec['asset']}"
            with urllib.request.urlopen(url, timeout=180) as source, archive.open("xb") as dest:
                shutil.copyfileobj(source, dest, 1<<20)
        install(archive, spec, tmp)


if __name__ == "__main__":
    main()
