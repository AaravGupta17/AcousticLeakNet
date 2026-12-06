"""
download_datasets.py — fetch the full datasets/ folder from Zenodo
==================================================================
Zenodo record 24904955 (doi:10.5281/zenodo.24904955, CC BY 4.0) holds
datasets.rar: the exact datasets/ folder used for this project (~31.6 GB
archive, ~30 GB extracted, 116,820 files). See datasets/README.md for what is
in it and where each part originally came from.

Steps: download datasets.rar (resumes if interrupted) -> check its MD5 against
Zenodo -> extract into datasets/ -> check every file against
datasets/MANIFEST.csv.

Needs about 62 GB free disk while it runs (archive + extracted data). Pass
--delete-archive to remove datasets.rar once extraction succeeds.

Usage (from the repo root):
    python scripts/download_datasets.py
    python scripts/download_datasets.py --delete-archive
    python scripts/download_datasets.py --skip-check      # skip the per-file SHA-256 check
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATASETS = REPO / "datasets"
RECORD = "https://zenodo.org/api/records/24904955"
ARCHIVE = "datasets.rar"
HEADERS = {"User-Agent": "Mozilla/5.0 (research data download)"}


def _open(url, timeout, start=0):
    headers = dict(HEADERS)
    if start:
        headers["Range"] = f"bytes={start}-"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest, size, md5):
    if dest.exists() and dest.stat().st_size == size:
        print(f"{dest.name} already downloaded")
    else:
        tmp = dest.with_suffix(dest.suffix + ".part")
        start = tmp.stat().st_size if tmp.exists() else 0
        print(f"downloading {dest.name} ({size / 1e9:.1f} GB)"
              + (f", resuming at {start / 1e9:.1f} GB" if start else ""))
        with _open(url, 120, start) as r:
            if start and r.status != 206:      # server ignored Range: start over
                start = 0
            with open(tmp, "ab" if start else "wb") as f:
                done, last = start, start
                while chunk := r.read(1 << 22):
                    f.write(chunk)
                    done += len(chunk)
                    if done - last >= 1 << 30:
                        print(f"  {done / 1e9:.1f} / {size / 1e9:.1f} GB", flush=True)
                        last = done
        if tmp.stat().st_size != size:
            raise IOError(f"size mismatch: {tmp.stat().st_size} != {size}; re-run to resume")
        tmp.replace(dest)
    print("checking MD5 ...")
    if _md5(dest) != md5:
        raise IOError(f"MD5 mismatch for {dest.name}: delete it and re-run")


def extract(archive):
    """Extract into datasets/, whether the archive's top level is datasets/ or its sub-folders."""
    marker = DATASETS / f".extracted_{archive.name}"
    if marker.exists():
        print("already extracted")
        return
    staging = DATASETS / "_extract"
    staging.mkdir(parents=True, exist_ok=True)
    # bsdtar reads RAR (built into Windows 10/11; libarchive on Linux/macOS). Git's GNU tar can't.
    win_tar = Path(r"C:\Windows\System32\tar.exe")
    tar = shutil.which("bsdtar") or (str(win_tar) if win_tar.exists() else shutil.which("tar"))
    print("extracting (this takes a while) ...")
    subprocess.run([tar, "-xf", str(archive), "-C", str(staging)], check=True)
    top = [p for p in staging.iterdir()]
    src = top[0] if len(top) == 1 and top[0].is_dir() and top[0].name.lower() == "datasets" else staging
    for p in src.iterdir():
        dest = DATASETS / p.name
        if p.name in ("README.md", "MANIFEST.csv") and dest.exists():
            continue                          # keep the repo's copies
        if dest.exists():
            raise FileExistsError(f"{dest} already exists; move it aside and re-run")
        p.replace(dest)
    shutil.rmtree(staging)
    marker.touch()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete-archive", action="store_true")
    ap.add_argument("--skip-check", action="store_true")
    a = ap.parse_args()

    with _open(RECORD, 60) as r:
        meta = json.load(r)
    f = next(f for f in meta["files"] if f["key"] == ARCHIVE)
    archive = DATASETS / ARCHIVE
    DATASETS.mkdir(exist_ok=True)
    download(f["links"]["self"], archive, f["size"], f["checksum"].split(":", 1)[1])
    extract(archive)
    if a.delete_archive:
        archive.unlink()
    if not a.skip_check:
        print("checking every file against MANIFEST.csv ...")
        r = subprocess.run([sys.executable, str(REPO / "scripts" / "make_dataset_manifest.py"), "--check"])
        sys.exit(r.returncode)


if __name__ == "__main__":
    main()
