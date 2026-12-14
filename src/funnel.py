"""Count how many commits survive each preprocessing step (train split)."""
import json
import sys

import pandas as pd

sys.path.insert(0, "src")
from prepare import EXCLUDE, LABEL_MAP, PREFIX, TAG, clean_noise

raw = pd.read_csv(sys.argv[1], usecols=["message"])
steps = [["All commits in CommitBench train", len(raw)]]
m = raw["message"].astype(str).str.lower()
tag = m.str.extract(TAG, expand=False)
steps.append(["Start with a 'word:' or 'word(' prefix", int(tag.notna().sum())])
vc = tag.value_counts()
keep = tag.isin(vc[vc >= 500].index)
steps.append(["Prefix used 500+ times", int(keep.sum())])
keep &= ~tag.isin(EXCLUDE)
keep &= tag.isin(LABEL_MAP.keys())
steps.append(["Prefix maps to one of 6 classes", int(keep.sum())])
msg = m[keep].str.replace(PREFIX, "", regex=True).map(clean_noise)
steps.append(["3+ words left after cleaning", int((msg.str.split().str.len() >= 3).sum())])
top = vc.head(25)
json.dump({"funnel": steps, "top_prefixes": [[k, int(v), LABEL_MAP.get(k)] for k, v in top.items()]},
          open("reports/funnel.json", "w"), indent=1)
print(json.dumps(steps, indent=1)); print(top.to_string())
