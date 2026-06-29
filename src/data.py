"""Data loading utilities for the Allociné dataset.

The dataset (Théophile Blard, 2019) contains 200k French movie reviews
scraped from allocine.fr, labeled by star rating:
negative (<= 2 stars) = 0, positive (>= 4 stars) = 1.
Source: https://huggingface.co/datasets/tblard/allocine
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

BASE_URL = "https://huggingface.co/api/datasets/tblard/allocine/parquet/allocine"
SPLITS = ("train", "validation", "test")


def download(data_dir: str | Path = "data") -> None:
    """Download the three parquet splits from the Hugging Face Hub."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        dest = data_dir / f"{split}.parquet"
        if dest.exists():
            print(f"[skip] {dest} already exists")
            continue
        url = f"{BASE_URL}/{split}/0.parquet"
        print(f"[download] {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)


def load_split(split: str, data_dir: str | Path = "data") -> pd.DataFrame:
    """Load one split as a DataFrame with columns `review` and `label`."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    path = Path(data_dir) / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.data` first.")
    df = pd.read_parquet(path)
    return df[["review", "label"]]


def load_all(data_dir: str | Path = "data") -> dict[str, pd.DataFrame]:
    """Load train/validation/test splits."""
    return {split: load_split(split, data_dir) for split in SPLITS}


if __name__ == "__main__":
    download()
    for name, df in load_all().items():
        pos = (df.label == 1).mean()
        print(f"{name:>10}: {len(df):>7,} reviews | {pos:.1%} positive")
