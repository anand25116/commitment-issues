"""Train the final linear models, evaluate them, and export results + a browser model.

Writes:
  reports/results.json     metrics, confusion matrices, abstain curve, per-project split
  models/web_model.json    compact TF-IDF + logistic regression weights for the in-browser demo
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

D = Path("data")
tr, va, te = [pd.read_parquet(D / f"{s}.parquet") for s in ("train", "val", "test")]
LABELS = sorted(tr.label.unique())
FILE_TOKEN = r"[A-Za-z]+"


def featurizers(compact=False):
    if compact:  # small enough to ship to a browser
        return {
            "word": TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=12000, sublinear_tf=True),
            "char": TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=5, max_features=12000, sublinear_tf=True),
            "files": TfidfVectorizer(token_pattern=FILE_TOKEN, lowercase=True, min_df=5, max_features=3000, sublinear_tf=True),
        }
    return {
        "word": TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        "char": TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True),
        "files": TfidfVectorizer(token_pattern=FILE_TOKEN, min_df=2, sublinear_tf=True),
    }


FIELD = {"word": "message", "char": "message", "files": "files"}


def fit(blocks, C=2.0, cw=None, compact=False):
    vecs = {k: v for k, v in featurizers(compact).items() if k in blocks}
    X = {}
    for s, df in (("train", tr), ("val", va), ("test", te)):
        mats = [(v.fit_transform if s == "train" else v.transform)(df[FIELD[k]]) for k, v in vecs.items()]
        X[s] = hstack(mats).tocsr()
    clf = LogisticRegression(C=C, class_weight=cw, max_iter=3000, random_state=42).fit(X["train"], tr.label)
    return vecs, clf, X


def metrics(y, p):
    P, R, F, N = precision_recall_fscore_support(y, p, labels=LABELS, zero_division=0)
    return {
        "acc": round(accuracy_score(y, p), 4),
        "macro_f1": round(f1_score(y, p, average="macro"), 4),
        "per_class": {l: {"p": round(a, 3), "r": round(b, 3), "f1": round(c, 3), "n": int(n)} for l, a, b, c, n in zip(LABELS, P, R, F, N)},
        "confusion": confusion_matrix(y, p, labels=LABELS).tolist(),
    }


def main():
    out = {"labels": LABELS, "sizes": {s: len(d) for s, d in (("train", tr), ("val", va), ("test", te))},
           "test_counts": te.label.value_counts().reindex(LABELS).astype(int).to_dict(), "models": {}}
    seen = te.project.isin(set(tr.project))
    out["test_unseen_projects"] = int((~seen).sum())

    runs = {
        "tfidf_orig": dict(blocks=None),
        "msg_words_chars": dict(blocks=("word", "char"), C=2.0, cw="balanced"),
        "msg_plus_files_balanced": dict(blocks=("word", "char", "files"), C=2.0, cw="balanced"),
        "msg_plus_files": dict(blocks=("word", "char", "files"), C=2.0, cw=None),
    }
    keep = {}
    for name, cfg in runs.items():
        if cfg["blocks"] is None:  # the notebook's exact baseline
            v = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, stop_words="english")
            Xtr, Xte = v.fit_transform(tr.message), v.transform(te.message)
            clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42).fit(Xtr, tr.label)
            prob = clf.predict_proba(Xte)
        else:
            vecs, clf, X = fit(**cfg)
            prob = clf.predict_proba(X["test"])
            keep[name] = (vecs, clf, X)
        pred = clf.classes_[prob.argmax(1)]
        m = metrics(te.label, pred)
        m["acc_seen_projects"] = round(accuracy_score(te.label[seen], pred[seen]), 4)
        m["acc_unseen_projects"] = round(accuracy_score(te.label[~seen], pred[~seen]), 4)
        # selective prediction: answer only when confident
        conf = prob.max(1)
        order = np.argsort(-conf)
        correct = (pred == te.label.values)[order]
        curve = []
        for cov in np.arange(0.1, 1.0001, 0.05):
            k = int(round(cov * len(order)))
            curve.append({"coverage": round(float(cov), 2), "acc": round(float(correct[:k].mean()), 4),
                          "threshold": round(float(conf[order][k - 1]), 3)})
        m["abstain_curve"] = curve
        # calibration (10 bins)
        bins = np.minimum((conf * 10).astype(int), 9)
        ok = pred == te.label.values
        m["calibration"] = [{"bin": b / 10, "n": int((bins == b).sum()), "conf": round(float(conf[bins == b].mean()), 3),
                             "acc": round(float(ok[bins == b].mean()), 3)} for b in range(10) if (bins == b).sum() >= 30]
        out["models"][name] = m
        print(name, m["acc"], m["macro_f1"], "unseen", m["acc_unseen_projects"], flush=True)
        if name == "msg_plus_files":
            ex = te.assign(pred=pred, conf=conf.round(3))
            ex[["message", "files", "label", "pred", "conf"]].sample(400, random_state=7).to_json(
                "reports/test_sample_predictions.json", orient="records")

    # which files-tokens push hardest toward each class (interpretable)
    vecs, clf, _ = keep["msg_plus_files"]
    off = len(vecs["word"].vocabulary_) + len(vecs["char"].vocabulary_)
    fnames = vecs["files"].get_feature_names_out()
    wnames = vecs["word"].get_feature_names_out()
    out["top_features"] = {}
    for i, l in enumerate(clf.classes_):
        fw = clf.coef_[i, off:]
        ww = clf.coef_[i, :len(wnames)]
        out["top_features"][l] = {
            "files": [[fnames[j], round(float(fw[j]), 2)] for j in np.argsort(-fw)[:8]],
            "words": [[wnames[j], round(float(ww[j]), 2)] for j in np.argsort(-ww)[:8]],
        }

    Path("reports").mkdir(exist_ok=True)
    json.dump(out, open("reports/results.json", "w"), indent=1)

    # compact browser model
    vecs, clf, X = fit(("word", "char", "files"), C=2.0, cw=None, compact=True)
    p = clf.predict(X["test"])
    print("compact web model test acc", accuracy_score(te.label, p), "macro f1", f1_score(te.label, p, average="macro"))
    web = {"labels": list(clf.classes_), "intercept": [round(float(b), 4) for b in clf.intercept_],
           "test_acc": round(accuracy_score(te.label, p), 4), "test_macro_f1": round(f1_score(te.label, p, average="macro"), 4)}
    col = 0
    for k, v in vecs.items():
        vocab = v.get_feature_names_out()
        n = len(vocab)
        W = clf.coef_[:, col:col + n]
        col += n
        web[k] = {"vocab": list(vocab), "idf": [round(float(x), 3) for x in v.idf_],
                  "w": [[int(round(x * 100)) for x in W[:, j]] for j in range(n)]}
    web["files"]["token"] = FILE_TOKEN
    json.dump(web, open("models/web_model.json", "w"), separators=(",", ":"))
    print("web model bytes", Path("models/web_model.json").stat().st_size)


if __name__ == "__main__":
    main()
