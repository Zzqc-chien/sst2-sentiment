"""Download SST-2 (SetFit/sst2) and save the official splits as CSV.

Run once:  python src/data.py
Creates data/train.csv, data/validation.csv, data/test.csv (columns: text, label).
Everyone should load these CSVs instead of re-splitting the data.
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SPLITS = ["train", "validation", "test"]


def download():
    from datasets import load_dataset

    DATA_DIR.mkdir(exist_ok=True)
    ds = load_dataset("SetFit/sst2")
    for split in SPLITS:
        df = ds[split].to_pandas()[["text", "label"]]
        df.to_csv(DATA_DIR / f"{split}.csv", index=False)
        print(f"{split}: {len(df)} rows, positive rate = {df.label.mean():.2f}")


def load_splits():
    """Return (train, val, test) DataFrames with columns text, label."""
    return tuple(pd.read_csv(DATA_DIR / f"{s}.csv") for s in SPLITS)


if __name__ == "__main__":
    download()
