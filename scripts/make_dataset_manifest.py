"""Write datasets/MANIFEST.csv: one row per file under datasets/ with its size and SHA-256.

The data itself is not committed (about 30 GB). This manifest lets anyone who
re-downloads or rebuilds datasets/ check that their copy matches the one used.

Usage (from the repo root):
    python scripts/make_dataset_manifest.py                  # hashes ./datasets
    python scripts/make_dataset_manifest.py --root D:/other/datasets
    python scripts/make_dataset_manifest.py --check          # verify ./datasets against the manifest
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "datasets" / "MANIFEST.csv"
SKIP = {"MANIFEST.csv", "README.md", "datasets.rar", "datasets.rar.part"}


def sha256(path, bufsize=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def files_under(root):
    for p in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        if p.is_file() and not (p.parent == root and (p.name in SKIP or p.name.startswith(".extracted_"))):
            yield p


def write(root):
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(MANIFEST, "w", newline="", encoding="utf-8") as out:
        w = csv.writer(out)
        w.writerow(["path", "bytes", "sha256"])
        for p in files_under(root):
            w.writerow([p.relative_to(root).as_posix(), p.stat().st_size, sha256(p)])
            n += 1
            if n % 5000 == 0:
                print(f"{n} files", flush=True)
    print(f"wrote {n} rows to {MANIFEST}")


def check(root):
    with open(MANIFEST, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    bad = 0
    for r in rows:
        p = root / r["path"]
        if not p.is_file():
            print(f"MISSING  {r['path']}")
            bad += 1
        elif p.stat().st_size != int(r["bytes"]) or sha256(p) != r["sha256"]:
            print(f"DIFFERS  {r['path']}")
            bad += 1
    print(f"{len(rows) - bad}/{len(rows)} files match")
    return bad == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=REPO / "datasets")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check(a.root) else 1)
    write(a.root)
