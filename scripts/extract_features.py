#!/usr/bin/env python
"""Hand-crafted features for every recording in a manifest.

Manifest CSV columns: path, label (0/1 or a string), and optionally group
(participant ID, so recordings of one person never land in both train and test).

Example:
    python scripts/extract_features.py --manifest manifest.csv --out features.csv --segment
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from tqdm import tqdm

from coughprint.audio import SR, load, peak_normalise, segment_events
from coughprint.features import DOMAINS, extract


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default="", help="prefix joined to each path")
    ap.add_argument("--segment", action="store_true",
                    help="keep only detected events (concatenated) before extracting")
    ap.add_argument("--domains", nargs="+", default=list(DOMAINS), choices=list(DOMAINS))
    args = ap.parse_args()

    man = pd.read_csv(args.manifest)
    rows, skipped = [], 0
    for _, r in tqdm(man.iterrows(), total=len(man)):
        try:
            y = peak_normalise(load(os.path.join(args.root, str(r["path"]))))
        except Exception:
            skipped += 1
            continue
        if args.segment:
            ev = segment_events(y, SR)
            if ev:
                y = np.concatenate([y[s:e] for s, e in ev])
        if len(y) < SR // 4:
            skipped += 1
            continue
        feats = extract(y, SR, args.domains)
        feats["path"], feats["label"] = r["path"], r["label"]
        if "group" in man.columns:
            feats["group"] = r["group"]
        rows.append(feats)
    df = pd.DataFrame(rows)
    front = [c for c in ("path", "group", "label") if c in df.columns]
    df[front + [c for c in df.columns if c not in front]].to_csv(args.out, index=False)
    print(f"{len(df)} recordings, {df.shape[1] - len(front)} features -> {args.out} ({skipped} skipped)")


if __name__ == "__main__":
    main()
