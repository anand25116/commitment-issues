"""Build a fresh out-of-distribution test set from recent commits in public repos.

CommitBench was collected before 2024. These commits are from 2025-2026, from repos
that use Conventional Commits, so the 'type:' prefix gives a free label. They go
through exactly the same cleaning as the training data.

    git clone --filter=blob:none --no-checkout --shallow-since=2025-01-01 https://github.com/OWNER/REPO
    git -C REPO log --since=2025-01-01 --no-merges --name-only --format='@@@%H%x1f%aI%x1f%s' > OWNER_REPO.log
    python src/mine_wild.py logs/*.log
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from prepare import EXCLUDE, LABEL_MAP, PREFIX, TAG, clean_noise  # noqa: E402

BOTS = re.compile(r"^(chore\(deps|build\(deps|chore: release|release:|chore\(release)", re.I)


def parse(path: Path):
    repo = path.stem.replace("_", "/", 1)
    rows, cur = [], None
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("@@@"):
            if cur:
                rows.append(cur)
            h, date, subj = line[3:].split("\x1f", 2)
            cur = {"repo": repo, "hash": h, "date": date[:10], "raw": subj, "files": []}
        elif line.strip() and cur:
            cur["files"].append(line.strip())
    if cur:
        rows.append(cur)
    return rows


def main(paths):
    rows = [r for p in paths for r in parse(Path(p))]
    df = pd.DataFrame(rows)
    df["files"] = df["files"].map(" ".join)
    df["message"] = df["raw"].str.lower()
    df["original_tag"] = df["message"].str.extract(TAG, expand=False)
    df = df.dropna(subset=["original_tag"])
    df = df[~df["original_tag"].isin(EXCLUDE)]
    df = df[df["date"] >= "2025-01-01"]  # author date; old PRs merged late are dropped
    df = df[~df["raw"].str.match(BOTS)]  # dependency bumps and release commits are bot noise
    df["label"] = df["original_tag"].map(LABEL_MAP)
    df = df.dropna(subset=["label"])
    df["message"] = df["message"].str.replace(PREFIX, "", regex=True).map(clean_noise)
    df = df[df["message"].str.split().str.len() >= 3]
    df = df.drop_duplicates("message")
    df.to_parquet("data/wild.parquet", index=False)
    print(len(df), "labelled commits from", df.repo.nunique(), "repos")
    print(df.groupby("repo").size().to_string())
    print(df.label.value_counts().to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
