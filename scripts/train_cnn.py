#!/usr/bin/env python
"""Small CNN on mel-spectrograms with a participant-disjoint split.

Example:
    python scripts/train_cnn.py --manifest manifest.csv --root data/ --epochs 40
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

from coughprint.audio import SR, load, peak_normalise, segment_events
from coughprint.models import MelCNN, to_tensor_batch
from coughprint.representations import mel_spectrogram


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default="")
    ap.add_argument("--out", default="results_cnn")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--frames", type=int, default=128)
    ap.add_argument("--positive", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    man = pd.read_csv(args.manifest)
    pos = args.positive if args.positive is not None else (
        1 if set(man["label"].unique()) <= {0, 1} else "positive")
    mels, labels, groups = [], [], []
    for _, r in tqdm(man.iterrows(), total=len(man), desc="mel"):
        try:
            y = peak_normalise(load(os.path.join(args.root, str(r["path"]))))
        except Exception:
            continue
        ev = segment_events(y, SR)
        if ev:
            y = np.concatenate([y[s:e] for s, e in ev])
        mels.append(mel_spectrogram(y, SR, n_mels=64))
        labels.append(int(str(r["label"]) == str(pos)))
        groups.append(str(r["group"]) if "group" in man.columns else str(len(groups)))
    X = to_tensor_batch(mels, args.frames)
    y = torch.tensor(labels, dtype=torch.long)
    groups = np.array(groups)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    tr, te = next(gss.split(np.zeros(len(y)), y.numpy(), groups))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MelCNN(2).to(device)
    w = torch.tensor(len(tr) / (2 * np.bincount(y[tr].numpy(), minlength=2) + 1e-6), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w.to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    for epoch in range(args.epochs):
        model.train()
        perm = np.random.permutation(tr)
        for i in range(0, len(perm), args.batch_size):
            b = perm[i:i + args.batch_size]
            xb = X[b].to(device)
            # light SpecAugment: one time mask and one frequency mask
            t0 = np.random.randint(0, args.frames - 16); xb[..., t0:t0 + 16] = 0
            f0 = np.random.randint(0, 64 - 8); xb[..., f0:f0 + 8, :] = 0
            opt.zero_grad()
            loss = loss_fn(model(xb), y[b].to(device))
            loss.backward(); opt.step()

    model.eval()
    with torch.no_grad():
        p = torch.softmax(model(X[te].to(device)), 1)[:, 1].cpu().numpy()
    yt = y[te].numpy()
    res = {"n_test": int(len(te)), "test_patients": int(len(set(groups[te])))}
    if len(set(yt)) == 2:
        res["auc"] = float(roc_auc_score(yt, p))
    res["balanced_accuracy"] = float(balanced_accuracy_score(yt, (p >= 0.5).astype(int)))
    os.makedirs(args.out, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.out, "melcnn.pt"))
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump({**res, "config": vars(args)}, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
