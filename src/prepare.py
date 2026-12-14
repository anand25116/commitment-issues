"""Rebuild the labelled CommitBench splits used in the CS533 project.

Reproduces the original notebook's filtering exactly (so numbers are comparable),
then writes data/{train,val,test}.parquet. No Google Drive needed.

    python src/prepare.py --raw /path/to/commitbench   # dir holding train.csv, val.csv, test.csv
"""
import argparse
import re
from pathlib import Path

import pandas as pd

LABEL_MAP = {
    "fix": "fix", "bugfix": "fix", "fixed": "fix", "bug": "fix",
    "docs": "doc", "doc": "doc",
    "maint": "chore", "chore": "chore",
    "enh": "feat", "feat": "feat",
    "test": "test", "tests": "test", "tst": "test",
    "refactor": "refactor",
}
EXCLUDE = {"core", "task", "minor", "build"}
# min count for a tag to be kept, per split. train/test as in the notebook; val
# was not shown there, any value 1-100 reproduces its 12,664 rows
THRESHOLDS = {"train": 500, "val": 100, "test": 190}

_URL = re.compile(r"http\S+")
_ISSUE = re.compile(r"#\d+")
_HASH = re.compile(r"\b[0-9a-f]{7,40}\b")
_REF = re.compile(r"\(?#\s*(\d+|<i>)\)?")
_WS = re.compile(r"\s+")
TAG = r"^([a-z0-9]+)[\(:]"
PREFIX = r"^[a-z0-9]+(\([^\)]*\))?[:]"


def clean_noise(text: str) -> str:
    text = _URL.sub("", text)
    text = _ISSUE.sub("", text)
    text = _HASH.sub("", text)
    text = _REF.sub("", text)
    return _WS.sub(" ", text).strip()


def strip_prefix(msg: str) -> str:
    """What the model sees: lower-cased message with the 'type(scope):' prefix removed."""
    return clean_noise(re.sub(PREFIX, "", msg.lower()))


def preprocess(df: pd.DataFrame, threshold: int) -> pd.DataFrame:
    keep = [c for c in ("message", "project", "diff_languages", "diff") if c in df]
    df = df[keep].copy()
    df["message"] = df["message"].astype(str).str.lower()
    df["original_tag"] = df["message"].str.extract(TAG, expand=False)
    df = df.dropna(subset=["original_tag"])
    counts = df["original_tag"].value_counts()
    df = df[df["original_tag"].isin(counts[counts >= threshold].index)]
    df = df[~df["original_tag"].isin(EXCLUDE)]
    df["label"] = df["original_tag"].map(LABEL_MAP)
    df = df.dropna(subset=["label"])
    df["message"] = df["message"].str.replace(PREFIX, "", regex=True).map(clean_noise)
    df = df[df["message"].str.split().str.len() >= 3]
    if "diff" in df:
        # keep only the changed file paths, not the diff body
        df["files"] = df["diff"].astype(str).map(changed_files)
        df = df.drop(columns="diff")
    return df.reset_index(drop=True)


_FILE = re.compile(r"^diff --git a/(\S+) b/", re.M)


def changed_files(diff: str) -> str:
    return " ".join(dict.fromkeys(_FILE.findall(diff)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--out", default=Path("data"), type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for split, thr in THRESHOLDS.items():
        raw = pd.read_csv(a.raw / f"{split}.csv", usecols=lambda c: c in {"message", "project", "diff_languages", "diff"})
        out = preprocess(raw, thr)
        out.to_parquet(a.out / f"{split}.parquet", index=False)
        print(f"{split}: {len(raw):,} raw -> {len(out):,} labelled")
        print(out["label"].value_counts().to_string(), "\n")


if __name__ == "__main__":
    main()
