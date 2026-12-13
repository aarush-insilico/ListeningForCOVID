"""The eight time-frequency images of Fig. 4.

Every function returns a 2-D array (or 1-D for the cepstrum) ready to plot or
to feed into a CNN.
"""
import librosa
import numpy as np
import pywt
from scipy import signal

N_FFT, HOP = 1024, 256


def stft(y, sr):
    """Complex STFT magnitude in dB (Hann window, 1024 / 256)."""
    return librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)), ref=np.max)


def spectrogram(y, sr):
    """Classic linear-frequency spectrogram (scipy, 512-sample Hann)."""
    f, t, S = signal.spectrogram(y, fs=sr, nperseg=512, noverlap=384)
    return 10 * np.log10(S + 1e-12)


def power_spectrogram(y, sr):
    """|STFT|^2 in dB, i.e. the power distribution over time."""
    P = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2
    return librosa.power_to_db(P, ref=np.max)


def mel_spectrogram(y, sr, n_mels=128):
    M = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=n_mels)
    return librosa.power_to_db(M, ref=np.max)


def chromagram(y, sr):
    return librosa.feature.chroma_stft(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP)


def cepstrum(y, sr):
    """Real cepstrum of the whole signal: IFFT(log|FFT|). Returns (quefrency_ms, c)."""
    spec = np.fft.rfft(y * np.hanning(len(y)))
    c = np.fft.irfft(np.log(np.abs(spec) + 1e-10))
    q = np.arange(len(c)) / sr * 1000
    half = len(c) // 2
    return q[:half], c[:half]


def mfcc(y, sr, n_mfcc=20):
    return librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=N_FFT, hop_length=HOP)


def _erb_space(low, high, n):
    ear_q, min_bw = 9.26449, 24.7
    a = ear_q * min_bw
    return -a + np.exp(np.arange(1, n + 1) * (np.log(low + a) - np.log(high + a)) / n) * (high + a)


def gammatonegram(y, sr, n_bands=64, fmin=50.0):
    """Energy per frame in ERB-spaced 4th-order gammatone bands (low to high)."""
    fmax = 0.9 * sr / 2
    centres = np.sort(_erb_space(fmin, fmax, n_bands))
    n_frames = 1 + max(0, (len(y) - N_FFT) // HOP)
    G = np.zeros((n_bands, max(n_frames, 1)))
    for k, fc in enumerate(centres):
        b, a = signal.gammatone(fc, "iir", fs=sr)
        out = signal.lfilter(b, a, y) ** 2
        frames = librosa.util.frame(np.pad(out, (0, max(0, N_FFT - len(out)))),
                                    frame_length=N_FFT, hop_length=HOP)
        G[k, :frames.shape[1]] = frames.mean(0)[:G.shape[1]]
    return 10 * np.log10(G + 1e-12), centres


def scalogram(y, sr, n_scales=96, wavelet="morl", max_len=4 * 16000):
    """Continuous wavelet transform magnitude (Morlet). Long signals are decimated first."""
    step = max(1, int(np.ceil(len(y) / max_len)))
    y = y[::step]
    scales = np.geomspace(2, 256, n_scales)
    coef, freqs = pywt.cwt(y, scales, wavelet, sampling_period=step / sr)
    return np.abs(coef), freqs


ALL = {
    "mel_spectrogram": mel_spectrogram,
    "chromagram": chromagram,
    "gammatonegram": lambda y, sr: gammatonegram(y, sr)[0],
    "power_spectrogram": power_spectrogram,
    "stft": stft,
    "scalogram": lambda y, sr: scalogram(y, sr)[0],
    "spectrogram": spectrogram,
    "mfcc": mfcc,
}
