"""Objective loop-quality metrics. Reference-free ones are reusable on real recordings."""
from __future__ import annotations

import numpy as np
from scipy import signal


def band_ltas_db(y: np.ndarray, sr: int, fmin=40.0, fmax=12000.0, per_oct=6) -> np.ndarray:
    f, p = signal.welch(y, sr, nperseg=16384, noverlap=8192)
    edges = fmin * 2.0 ** (np.arange(0, int(np.log2(fmax / fmin) * per_oct) + 1) / per_oct)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (f >= lo) & (f < hi)
        out.append(p[m].mean() if m.any() else np.interp(np.sqrt(lo * hi), f, p))
    return 10 * np.log10(np.asarray(out) + 1e-16)


def seam_metrics(loop: np.ndarray, sr: int) -> dict:
    """Click / flux at the wrap point relative to the body of the loop."""
    n = len(loop)
    x = np.tile(loop, 3)
    hop, win = 128, 1024
    f, t, z = signal.stft(x, sr, nperseg=win, noverlap=win - hop, boundary=None, padded=False)
    mag = np.log1p(200 * np.abs(z))
    flux = np.sqrt(np.sum(np.diff(mag, axis=1) ** 2, axis=0))
    centres = (np.arange(len(flux)) + 1) * hop + win // 2
    seam = np.zeros(len(flux), bool)
    for s in (n, 2 * n):
        seam |= np.abs(centres - s) <= win // 2 + hop
    body = flux[~seam]
    d = np.abs(np.diff(x))
    jump = max(d[n - 1], d[2 * n - 1])
    hp = signal.sosfilt(signal.butter(4, 6000 / (sr / 2), "high", output="sos"), x)
    e = hp ** 2
    k = 64
    seam_hp = max(e[n - k:n + k].mean(), e[2 * n - k:2 * n + k].mean())
    blocks = e[: len(e) // (2 * k) * 2 * k].reshape(-1, 2 * k).mean(axis=1)
    return {
        "seam_flux_ratio": float(flux[seam].max() / (np.percentile(body, 95) + 1e-12)),
        "seam_jump_ratio": float(jump / (np.percentile(d, 99.5) + 1e-12)),
        "seam_hf_ratio": float(seam_hp / (np.percentile(blocks, 99) + 1e-18)),
    }


def cycle_harmonic_stats(loop: np.ndarray, n_cycles: int) -> dict:
    """Loop is periodic: cycle harmonics fall on FFT bins k*n_cycles."""
    spec = np.abs(np.fft.rfft(loop)) ** 2
    spec[0] = 0.0
    k = np.arange(len(spec))
    harm = (k % n_cycles) == 0
    eh, en = spec[harm].sum(), spec[~harm].sum()
    return {"hnr_db": float(10 * np.log10((eh + 1e-18) / (en + 1e-18)))}


def measured_rpm(loop: np.ndarray, sr: int, target_rpm: float, cylinders: int, span=0.04) -> float:
    """Fine comb search around the target; returns the best-fitting RPM."""
    x = np.tile(loop, int(np.ceil(4.0 * sr / len(loop))))
    x = x[: 4 * sr] * np.hanning(4 * sr)
    nfft = 1 << 20
    spec = np.abs(np.fft.rfft(x, nfft))
    cands = target_rpm * (1 + np.linspace(-span, span, 801))
    best, best_s = target_rpm, -1.0
    for r in cands:
        fc = r / 120.0
        kmax = int(min(3000.0, sr / 2) / fc)
        bins = np.round(np.arange(1, kmax + 1) * fc * nfft / sr).astype(int)
        s = spec[bins].sum()
        if s > best_s:
            best, best_s = r, s
    return float(best)


def envelope_roughness(y: np.ndarray, sr: int) -> float:
    """Depth of slow (0.5-8 Hz) amplitude modulation: phasing/beating shows up here."""
    env = np.abs(signal.hilbert(y))
    b = signal.butter(2, [0.5 / (sr / 2), 8.0 / (sr / 2)], "band", output="sos")
    dec = signal.resample_poly(env, 1, 100)
    b = signal.butter(2, [0.5 / (sr / 200), 8.0 / (sr / 200)], "band", output="sos")
    mod = signal.sosfiltfilt(b, dec - dec.mean())
    return float(np.std(mod) / (dec.mean() + 1e-12))


def compare_to_reference(loop: np.ndarray, ref: np.ndarray, sr: int) -> dict:
    x = np.tile(loop, int(np.ceil(len(ref) / len(loop))))[: len(ref)]
    a, b = band_ltas_db(x, sr), band_ltas_db(ref, sr)
    d = a - b
    w = np.clip((b - (b.max() - 60.0)) / 60.0, 0.0, 1.0)
    dm = d - np.sum(w * d) / np.sum(w)
    return {
        "timbre_rms_db": float(np.sqrt(np.sum(w * dm ** 2) / np.sum(w))),
        "timbre_max_db": float(np.max(np.abs(dm[w > 0.3]))),
        "level_db": float(10 * np.log10(np.mean(x ** 2) / np.mean(ref ** 2))),
        "roughness_loop": envelope_roughness(x, sr),
        "roughness_ref": envelope_roughness(ref, sr),
    }
