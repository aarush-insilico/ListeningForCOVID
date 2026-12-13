"""Loading, cough-event segmentation and signal-quality checks."""
import librosa
import numpy as np

SR = 16000


def load(path, sr=SR):
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def peak_normalise(y):
    m = np.max(np.abs(y))
    return y / m if m > 0 else y


def segment_events(y, sr=SR, frame_ms=25, hop_ms=10, threshold_db=-30, min_ms=150, merge_ms=200):
    """Energy-based event detection. Returns a list of (start, end) sample indices.

    Frames whose RMS is within `threshold_db` of the loudest frame are active;
    gaps shorter than `merge_ms` are merged, and events shorter than `min_ms`
    are dropped.
    """
    frame, hop = int(sr * frame_ms / 1000), int(sr * hop_ms / 1000)
    rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)[0]
    if rms.max() <= 0:
        return []
    db = 20 * np.log10(rms / rms.max() + 1e-10)
    active = db > threshold_db
    events, start = [], None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            events.append([start, i]); start = None
    if start is not None:
        events.append([start, len(active)])
    merged = []
    gap = merge_ms / hop_ms
    for s, e in events:
        if merged and s - merged[-1][1] < gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    out = [(s * hop, min(e * hop + frame, len(y))) for s, e in merged
           if (e - s) * hop_ms >= min_ms]
    return out


def quality_report(y, sr=SR, clip_level=0.99):
    """Flags the artefacts annotated in Fig. 4(i): clipping and broadband noise."""
    clipped = float(np.mean(np.abs(y) >= clip_level * np.max(np.abs(y) + 1e-12)))
    flat = librosa.feature.spectral_flatness(y=y)[0]
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2
    noise_floor = np.percentile(S.sum(0), 10)
    return {
        "duration_s": len(y) / sr,
        "clipped_fraction": clipped,
        "clipping": clipped > 0.001,
        "median_spectral_flatness": float(np.median(flat)),
        "broadband_frames_fraction": float(np.mean(flat > 0.3)),
        "noise_floor_db": float(10 * np.log10(noise_floor + 1e-12)),
        "n_events": len(segment_events(y, sr)),
    }
