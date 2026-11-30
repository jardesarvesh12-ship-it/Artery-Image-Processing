"""Reproducible dataset download and integrity verification utilities."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

ARCADE_ZENODO_URL = "https://zenodo.org/api/records/10390295/files/arcade.zip/content"
ARCADE_EXPECTED_MD5 = None  # Recorded from Zenodo metadata once downloaded


def download_file_with_progress(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    """Download a file with streaming progress reporting."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "CardiologyAngioResearch/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total_header = resp.headers.get("Content-Length")
        total_bytes = int(total_header) if total_header else 0
        downloaded = 0
        next_report = 25 * 1024 * 1024
        with tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_report or (total_bytes and downloaded == total_bytes):
                    mb = downloaded / (1024 * 1024)
                    tot_mb = total_bytes / (1024 * 1024) if total_bytes else 0.0
                    print(f"Downloaded {mb:.1f} MB" + (f" / {tot_mb:.1f} MB" if tot_mb else ""), flush=True)
                    next_report += 25 * 1024 * 1024
    shutil.move(str(tmp_path), str(dest))
    return dest


def download_arcade(data_root: Path = Path("data/raw"), extract: bool = True) -> Path:
    """Download and extract the CC0 1.0 ARCADE dataset from Zenodo."""
    zip_path = data_root / "arcade.zip"
    extract_dir = data_root / "arcade"
    if extract_dir.exists() and any(extract_dir.rglob("*.png")):
        print(f"ARCADE already extracted at {extract_dir}")
        return extract_dir

    if not zip_path.exists():
        print(f"Downloading ARCADE (CC0 1.0) from {ARCADE_ZENODO_URL} ...")
        download_file_with_progress(ARCADE_ZENODO_URL, zip_path)
    else:
        print(f"Found existing archive: {zip_path}")

    md5 = hashlib.md5(zip_path.read_bytes()).hexdigest()
    print(f"arcade.zip size={zip_path.stat().st_size} bytes md5={md5}")

    if extract:
        extract_dir.mkdir(parents=True, exist_ok=True)
        print(f"Extracting to {extract_dir} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        print("Extraction complete.")
    return extract_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public coronary angiography datasets.")
    parser.add_argument("--dataset", choices=["arcade"], default="arcade")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--no-extract", action="store_true")
    args = parser.parse_args()

    if args.dataset == "arcade":
        download_arcade(data_root=args.data_root, extract=not args.no_extract)


if __name__ == "__main__":
    main()
