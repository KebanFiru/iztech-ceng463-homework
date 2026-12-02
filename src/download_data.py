"""Downloads the two public datasets into data/ and verifies their SHA-256
checksums, so that every run uses exactly the files the report was built on.

Usage (from the repository root or from src/):
    python src/download_data.py
Existing files with the correct checksum are not downloaded again.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"

DATASETS = {
    "telco_churn.csv": {
        "url": "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
        "sha256": "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91",
    },
    "housing.csv": {
        "url": "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv",
        "sha256": "8a3727f4cf54ac1a327f69b1d5b4db54c5834ea81c6e4efc0d163300022a685e",
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, spec in DATASETS.items():
        target = DATA / name
        if target.exists() and sha256(target) == spec["sha256"]:
            print(f"[ok]       {name} already present, checksum verified")
            continue
        print(f"[download] {name} <- {spec['url']}")
        urllib.request.urlretrieve(spec["url"], target)
        digest = sha256(target)
        if digest == spec["sha256"]:
            print(f"[ok]       {name} checksum verified")
        else:
            ok = False
            print(f"[MISMATCH] {name}: expected {spec['sha256']}, got {digest}.\n"
                  "           The upstream file has changed; results may differ from the report.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
