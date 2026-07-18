"""
Downloads a subset of Fashionpedia validation/test images (~1,000) into
data/images/ so the index can be built quickly.

Fashionpedia val/test zip (CVDF-hosted, ~1GB full):
    https://s3.amazonaws.com/ifashionist-dataset/images/val_test2020.zip

    python -m data.download_fashionpedia --n 1000
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import config

URL = "https://s3.amazonaws.com/ifashionist-dataset/images/val_test2020.zip"


def main(n: int):
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = config.DATA_DIR / "val_test2020.zip"
    if not zip_path.exists():
        print(f"Downloading {URL} ...")
        urlretrieve(URL, zip_path)

    config.IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith((".jpg", ".jpeg", ".png"))]
        for m in members[:n]:
            target = config.IMAGE_DIR / Path(m).name
            if not target.exists():
                target.write_bytes(zf.read(m))
    print(f"Extracted {min(n, len(members))} images to {config.IMAGE_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    main(ap.parse_args().n)
