"""End-to-end test on synthetic cough-like audio (no real recordings needed).

Each clip has 2-4 bursts of band-passed noise with a fast attack and decay.
Class 1 clips add a weak harmonic component and slightly longer bursts, so the
classifiers have something to find.

Run:  python tests/test_pipeline.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal

ROOT = os.path.join(os.path.dirname(__file__), "..")
SR = 16000


def synth_cough(label, rng, dur=2.0):
    y = np.zeros(int(SR * dur))
    b, a = signal.butter(4, [300, 4000], btype="band", fs=SR)
    for _ in range(rng.integers(2, 5)):
        n = int(SR * rng.uniform(0.25, 0.35) * (1.3 if label else 1.0))
        t = np.arange(n) / SR
        env = (1 - np.exp(-t / 0.01)) * np.exp(-t / (0.12 if label else 0.08))
        burst = signal.lfilter(b, a, rng.normal(size=n)) * env
        if label:
            burst += 0.3 * env * np.sin(2 * np.pi * rng.uniform(180, 260) * t)
        s = rng.integers(0, len(y) - n)
        y[s:s + n] += burst
    y += 0.003 * rng.normal(size=len(y))
    return 0.9 * y / np.max(np.abs(y))


def run(*cmd):
    r = subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return r.stdout


def main():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        rows = []
        for pid in range(40):
            label = pid % 2
            for k in range(2):
                p = os.path.join(d, f"p{pid}_{k}.wav")
                sf.write(p, synth_cough(label, rng), SR)
                rows.append({"path": p, "label": label, "group": f"p{pid}"})
        man = os.path.join(d, "manifest.csv")
        pd.DataFrame(rows).to_csv(man, index=False)

        print(run("scripts/plot_representations.py", rows[1]["path"], "--out",
                  os.path.join(d, "panels.png"))[-200:])
        assert os.path.exists(os.path.join(d, "panels.png"))

        feats = os.path.join(d, "features.csv")
        run("scripts/extract_features.py", "--manifest", man, "--out", feats, "--segment")
        df = pd.read_csv(feats)
        assert len(df) == 80 and sum("__" in c for c in df.columns) > 100

        out = run("scripts/train_ml.py", "--features", feats, "--out", os.path.join(d, "ml"),
                  "--folds", "4", "--by-domain")
        res = pd.read_csv(os.path.join(d, "ml", "cv_results.csv"))
        assert res[res.features == "all"].auc.max() > 0.8, res

        run("scripts/train_cnn.py", "--manifest", man, "--out", os.path.join(d, "cnn"),
            "--epochs", "3", "--batch-size", "16")
        assert os.path.exists(os.path.join(d, "cnn", "metrics.json"))
        print(out.splitlines()[-3:])
    print("representations + features + ML + CNN ok")


if __name__ == "__main__":
    main()
