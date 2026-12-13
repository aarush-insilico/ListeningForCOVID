#!/usr/bin/env python
"""Draw the Fig. 4 panel for any recording: eight time-frequency images plus an
annotated STFT with detected cough events, clipping and broadband-noise frames.

Example:
    python scripts/plot_representations.py cough.wav --out cough_panels.png
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from coughprint import representations as R
from coughprint.audio import SR, load, quality_report, segment_events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--out", default="representations.png")
    ap.add_argument("--cmap", default="magma")
    args = ap.parse_args()

    y = load(args.audio)
    sr = SR
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    ax = axes.ravel()

    def show(a, data, title, y_axis=None, **kw):
        librosa.display.specshow(data, sr=sr, hop_length=R.HOP, x_axis="time", y_axis=y_axis,
                                 ax=a, cmap=args.cmap, **kw)
        a.set_title(title)

    show(ax[0], R.mel_spectrogram(y, sr), "(a) Mel spectrogram", "mel")
    show(ax[1], R.chromagram(y, sr), "(b) Chromagram", "chroma")
    q, c = R.cepstrum(y, sr)
    keep = (q > 1) & (q < 25)
    ax[2].plot(q[keep], c[keep], lw=0.8)
    ax[2].set_xlabel("Quefrency (ms)"); ax[2].set_ylabel("Amplitude"); ax[2].set_title("(c) Cepstral analysis")
    G, centres = R.gammatonegram(y, sr)
    ax[3].imshow(G, aspect="auto", origin="lower", cmap=args.cmap,
                 extent=[0, len(y) / sr, 0, len(centres)])
    ax[3].set_yticks([0, len(centres) // 2, len(centres) - 1])
    ax[3].set_yticklabels([f"{centres[0]:.0f}", f"{centres[len(centres) // 2]:.0f}", f"{centres[-1]:.0f}"])
    ax[3].set_xlabel("Time"); ax[3].set_ylabel("Hz (ERB-spaced)"); ax[3].set_title("(d) Gammatonegram")
    show(ax[4], R.power_spectrogram(y, sr), "(e) Power spectrogram", "log")
    show(ax[5], R.stft(y, sr), "(f) STFT", "linear")
    S, freqs = R.scalogram(y, sr)
    ax[6].imshow(20 * np.log10(S / S.max() + 1e-6), vmin=-60, aspect="auto", cmap=args.cmap, extent=[0, len(y) / sr, freqs[-1], freqs[0]])
    ax[6].set_yscale("log"); ax[6].set_xlabel("Time"); ax[6].set_ylabel("Hz"); ax[6].set_title("(g) Scalogram (Morlet CWT)")
    Sp = R.spectrogram(y, sr)
    ax[7].imshow(Sp, aspect="auto", origin="lower", cmap=args.cmap, extent=[0, len(y) / sr, 0, sr / 2])
    ax[7].set_xlabel("Time"); ax[7].set_ylabel("Hz"); ax[7].set_title("(h) Spectrogram")

    show(ax[8], R.stft(y, sr), "(i) STFT with detected events", "linear")
    for s, e in segment_events(y, sr):
        ax[8].add_patch(patches.Rectangle((s / sr, 50), (e - s) / sr, sr / 2 - 100, fill=False,
                                          ec="white", lw=1.5))
    rep = quality_report(y, sr)
    clip = np.where(np.abs(y) >= 0.99 * np.max(np.abs(y)))[0]
    if rep["clipping"] and len(clip):
        ax[8].axvline(clip[0] / sr, color="cyan", lw=1, ls="--", label="clipping")
        ax[8].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(args.out, dpi=130)
    print(json.dumps(rep, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
