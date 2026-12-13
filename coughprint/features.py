"""Hand-crafted features in the seven domains of Fig. 3.

time, frequency, cepstral, image-based, sparsity, wavelet are computed here.
Deep features (the remaining domain) come from the CNN in models.py.
Every function returns a flat dict of floats.
"""
import librosa
import numpy as np
import pywt
from scipy import stats
from skimage.feature import graycomatrix, graycoprops

from .representations import HOP, N_FFT, mel_spectrogram, mfcc


def _summ(name, x):
    x = np.asarray(x, dtype=float).ravel()
    return {f"{name}_mean": float(np.mean(x)), f"{name}_std": float(np.std(x)),
            f"{name}_max": float(np.max(x)), f"{name}_min": float(np.min(x))}


def time_domain(y, sr):
    f = {}
    f.update(_summ("rms", librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)))
    f.update(_summ("zcr", librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP)))
    f["duration_s"] = len(y) / sr
    f["skew"] = float(stats.skew(y))
    f["kurtosis"] = float(stats.kurtosis(y))
    f["crest_factor"] = float(np.max(np.abs(y)) / (np.sqrt(np.mean(y ** 2)) + 1e-10))
    return f


def frequency_domain(y, sr):
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    f = {}
    f.update(_summ("centroid", librosa.feature.spectral_centroid(S=S, sr=sr)))
    f.update(_summ("bandwidth", librosa.feature.spectral_bandwidth(S=S, sr=sr)))
    f.update(_summ("rolloff", librosa.feature.spectral_rolloff(S=S, sr=sr)))
    f.update(_summ("flatness", librosa.feature.spectral_flatness(S=S)))
    contrast = librosa.feature.spectral_contrast(S=S, sr=sr)
    for i, band in enumerate(contrast):
        f[f"contrast_b{i}"] = float(band.mean())
    try:
        f0 = librosa.yin(y, fmin=60, fmax=800, sr=sr, frame_length=2048)
        f.update(_summ("f0", f0))
    except Exception:
        f.update({"f0_mean": 0.0, "f0_std": 0.0, "f0_max": 0.0, "f0_min": 0.0})
    return f


def cepstral_domain(y, sr, n_mfcc=20):
    M = mfcc(y, sr, n_mfcc)
    d1 = librosa.feature.delta(M, width=min(9, M.shape[1] - (1 - M.shape[1] % 2))) if M.shape[1] >= 3 else np.zeros_like(M)
    f = {}
    for i in range(n_mfcc):
        f[f"mfcc{i}_mean"] = float(M[i].mean())
        f[f"mfcc{i}_std"] = float(M[i].std())
        f[f"dmfcc{i}_mean"] = float(d1[i].mean())
    return f


def image_domain(y, sr, levels=32):
    """GLCM texture and intensity statistics of the mel-spectrogram treated as an image."""
    M = mel_spectrogram(y, sr)
    img = np.uint8((M - M.min()) / (M.max() - M.min() + 1e-10) * (levels - 1))
    glcm = graycomatrix(img, [1], [0, np.pi / 2], levels=levels, symmetric=True, normed=True)
    f = {f"glcm_{p}": float(graycoprops(glcm, p).mean())
         for p in ("contrast", "homogeneity", "energy", "correlation", "dissimilarity")}
    p = glcm.mean(axis=(2, 3))
    f["glcm_entropy"] = float(-np.sum(p * np.log2(p + 1e-12)))
    f.update(_summ("mel_db", M))
    return f


def sparsity_domain(y, sr):
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    flat = S.ravel()
    n = flat.size
    l1, l2 = np.sum(flat), np.sqrt(np.sum(flat ** 2)) + 1e-12
    hoyer = (np.sqrt(n) - l1 / l2) / (np.sqrt(n) - 1)
    srt = np.sort(flat)
    idx = np.arange(1, n + 1)
    gini = 1 - 2 * np.sum(srt * (n - idx + 0.5) / n) / (l1 + 1e-12)
    return {"hoyer_sparsity": float(hoyer), "gini_index": float(gini),
            "near_zero_fraction": float(np.mean(flat < 1e-3 * flat.max()))}


def wavelet_domain(y, sr, wavelet="db4", level=5):
    level = min(level, pywt.dwt_max_level(len(y), pywt.Wavelet(wavelet).dec_len))
    coeffs = pywt.wavedec(y, wavelet, level=level)
    total = sum(np.sum(c ** 2) for c in coeffs) + 1e-12
    f = {}
    for i, c in enumerate(coeffs):
        tag = "A" if i == 0 else f"D{level - i + 1}"
        f[f"dwt_{tag}_energy_ratio"] = float(np.sum(c ** 2) / total)
        f[f"dwt_{tag}_std"] = float(np.std(c))
        p = c ** 2 / (np.sum(c ** 2) + 1e-12)
        f[f"dwt_{tag}_entropy"] = float(-np.sum(p * np.log2(p + 1e-12)))
    return f


DOMAINS = {
    "time": time_domain,
    "frequency": frequency_domain,
    "cepstral": cepstral_domain,
    "image": image_domain,
    "sparsity": sparsity_domain,
    "wavelet": wavelet_domain,
}


def extract(y, sr, domains=None):
    out = {}
    for name in (domains or DOMAINS):
        for k, v in DOMAINS[name](y, sr).items():
            out[f"{name}__{k}"] = v
    return out
