"""Linear models: the original TF-IDF baseline and the upgraded variants."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

D = Path("data")
tr, va, te = [pd.read_parquet(D / f"{s}.parquet") for s in ("train", "val", "test")]
LABELS = sorted(tr.label.unique())


def run(name, vecs, C=1.0, cw="balanced", fields=("message",)):
    t = time.time()
    Xs = {s: [] for s in ("tr", "va", "te")}
    for v, f in zip(vecs, fields):
        Xs["tr"].append(v.fit_transform(tr[f]))
        Xs["va"].append(v.transform(va[f]))
        Xs["te"].append(v.transform(te[f]))
    Xtr, Xva, Xte = (hstack(Xs[k]).tocsr() for k in ("tr", "va", "te"))
    clf = LogisticRegression(C=C, class_weight=cw, max_iter=2000, random_state=42)
    clf.fit(Xtr, tr.label)
    r = {"name": name}
    for s, X, y in (("val", Xva, va.label), ("test", Xte, te.label)):
        p = clf.predict(X)
        r[s] = {"acc": round(accuracy_score(y, p), 4), "macro_f1": round(f1_score(y, p, average="macro"), 4)}
    r["sec"] = round(time.time() - t, 1)
    print(json.dumps(r), flush=True)
    return clf, vecs, r


if __name__ == "__main__":
    which = sys.argv[1:] or ["orig"]
    W = lambda **k: TfidfVectorizer(**k)
    if "orig" in which:
        run("original: word 1-2g, 10k, stopwords", [W(ngram_range=(1, 2), max_features=10000, stop_words="english")])
    if "nostop" in which:
        run("word 1-2g, 10k, keep stopwords", [W(ngram_range=(1, 2), max_features=10000)])
    if "sweep" in which:
        for C in (0.5, 2, 5):
            for cw in ("balanced", None):
                run(f"word1-2 + char2-5 C={C} cw={cw}",
                    [W(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                     W(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True)],
                    C=C, cw=cw, fields=("message", "message"))
    if "files" in which:
        for cw in ("balanced", None):
            run(f"msg + changed file paths cw={cw}",
                [W(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                 W(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True),
                 W(token_pattern=r"[A-Za-z]+", min_df=2, sublinear_tf=True)],
                C=2, cw=cw, fields=("message", "message", "files"))
