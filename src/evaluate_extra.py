"""Extra evaluations: fresh 2025-26 commits, and accuracy by original prefix."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, "src")
from train import FIELD, LABELS, fit, te, tr  # noqa: E402

wild = pd.read_parquet("data/wild.parquet")
wild = wild[~wild.message.isin(set(tr.message))]
out = {"wild_n": len(wild), "wild_repos": wild.groupby("repo").size().to_dict(),
       "wild_counts": wild.label.value_counts().reindex(LABELS).fillna(0).astype(int).to_dict(), "wild": {}, "by_tag": {}}


def score(name, pred_te, pred_w):
    out["wild"][name] = {"acc": round(accuracy_score(wild.label, pred_w), 4),
                         "macro_f1": round(f1_score(wild.label, pred_w, average="macro"), 4),
                         "per_class_recall": {l: round(float((pred_w[wild.label.values == l] == l).mean()), 3) for l in LABELS if (wild.label == l).any()}}
    ok = pred_te == te.label.values
    out["by_tag"][name] = [{"tag": t, "label": g.label.iloc[0], "n": len(g), "acc": round(float(ok[g.index].mean()), 3)}
                           for t, g in te.groupby("original_tag") if len(g) >= 50]
    print(name, out["wild"][name]["acc"], out["wild"][name]["macro_f1"], flush=True)


v = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, stop_words="english")
clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42).fit(v.fit_transform(tr.message), tr.label)
score("tfidf_orig", clf.predict(v.transform(te.message)), clf.predict(v.transform(wild.message)))

for name, cw in (("msg_plus_files", None), ("msg_plus_files_balanced", "balanced")):
    vecs, clf, X = fit(("word", "char", "files"), C=2.0, cw=cw)
    from scipy.sparse import hstack
    Xw = hstack([vec.transform(wild[FIELD[k]]) for k, vec in vecs.items()]).tocsr()
    pw = clf.predict(Xw)
    score(name, clf.predict(X["test"]), pw)
    if cw is None:
        ex = wild.assign(pred=pw, conf=clf.predict_proba(Xw).max(1).round(3))
        ex[["repo", "date", "raw", "label", "pred", "conf"]].sample(min(300, len(ex)), random_state=3).to_json("reports/wild_sample.json", orient="records")

json.dump(out, open("reports/extra.json", "w"), indent=1)
