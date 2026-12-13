#!/usr/bin/env python
"""Cross-validated comparison of LR, KNN, SVM, RF, XGBoost and AdaBoost on the
feature table, with SMOTE applied inside each training fold only.

Example:
    python scripts/train_ml.py --features features.csv --out results_ml
    python scripts/train_ml.py --features features.csv --by-domain     # one run per feature domain
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from coughprint.models import classical_models, make_pipeline


def cv_predict(X, y, groups, model, folds, seed, smote):
    probs = np.zeros(len(y))
    if groups is not None:
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed).split(X, y, groups)
    else:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(X, y)
    for tr, te in splitter:
        pipe = make_pipeline(model, smote=smote, seed=seed)
        pipe.fit(X[tr], y[tr])
        probs[te] = pipe.predict_proba(X[te])[:, 1]
    return probs


def score(y, p, thr=0.5):
    yp = (p >= thr).astype(int)
    return {"auc": roc_auc_score(y, p), "accuracy": accuracy_score(y, yp),
            "balanced_accuracy": balanced_accuracy_score(y, yp),
            "sensitivity": recall_score(y, yp), "specificity": recall_score(1 - y, 1 - yp),
            "f1": f1_score(y, yp)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", default="results_ml")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--positive", default=None, help="label value treated as positive (default: 1 or 'positive')")
    ap.add_argument("--no-smote", action="store_true")
    ap.add_argument("--by-domain", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.features)
    pos = args.positive
    if pos is None:
        pos = 1 if set(df["label"].unique()) <= {0, 1} else "positive"
    y = (df["label"].astype(str) == str(pos)).astype(int).values
    groups = df["group"].astype(str).values if "group" in df.columns else None
    feat_cols = [c for c in df.columns if "__" in c]
    os.makedirs(args.out, exist_ok=True)

    subsets = {"all": feat_cols}
    if args.by_domain:
        for d in sorted({c.split("__")[0] for c in feat_cols}):
            subsets[d] = [c for c in feat_cols if c.startswith(d + "__")]

    rows, curves = [], {}
    for sub, cols in subsets.items():
        X = df[cols].values.astype(float)
        for name, model in classical_models(args.seed).items():
            p = cv_predict(X, y, groups, model, args.folds, args.seed, not args.no_smote)
            m = score(y, p)
            rows.append({"features": sub, "model": name, **m})
            if sub == "all":
                curves[name] = (p, m["auc"])
            print(f"{sub:10s} {name:18s} AUC {m['auc']:.3f}  bal.acc {m['balanced_accuracy']:.3f}")

    res = pd.DataFrame(rows).sort_values(["features", "auc"], ascending=[True, False])
    res.to_csv(os.path.join(args.out, "cv_results.csv"), index=False)

    plt.figure(figsize=(7, 6))
    for name, (p, a) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        plt.plot(fpr, tpr, label=f"{name} (AUC {a:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title(f"Out-of-fold ROC, {args.folds}-fold{' grouped' if groups is not None else ''} CV")
    plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(os.path.join(args.out, "roc_all_models.png"), dpi=200); plt.close()

    Xs = StandardScaler().fit_transform(np.nan_to_num(df[feat_cols].values.astype(float)))
    emb = TSNE(n_components=2, perplexity=min(30, max(5, len(y) // 4)), random_state=args.seed,
               init="pca").fit_transform(Xs)
    plt.figure(figsize=(6, 5))
    for lab, col, txt in ((0, "#4C72B0", "negative"), (1, "#DD8452", "positive")):
        plt.scatter(emb[y == lab, 0], emb[y == lab, 1], s=8, c=col, label=txt, alpha=0.7)
    plt.title("t-SNE of hand-crafted features"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(args.out, "tsne.png"), dpi=200); plt.close()

    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({**vars(args), "n": int(len(y)), "n_positive": int(y.sum()),
                   "grouped": groups is not None, "n_features": len(feat_cols)}, f, indent=2)
    print(f"\nsaved to {args.out}")


if __name__ == "__main__":
    main()
