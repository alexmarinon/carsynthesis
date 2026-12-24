"""Reference-free loop measurements and the grade derived from them."""
from __future__ import annotations

import numpy as np
from scipy import signal

SEAM_WARN, SEAM_FAIL = 1.8, 3.5
WRAP_STEP_WARN_DB = 3.0
RPM_WARN_PCT, RPM_FAIL_PCT = 0.25, 0.8
THIN_SOURCE_S = 0.35
SHIFT_WARN = 0.10
MIN_DISTINCT_CYCLES = 8
OTHER_DIRECTION_WARN = 0.5


def seam_metrics(loop: np.ndarray, sr: int) -> dict:
    """Click / spectral-flux at the wrap point relative to the body of the loop (about 1 = indistinguishable)."""
    n = len(loop)
    x = np.tile(np.asarray(loop, np.float64), 3)
    hop, win = 128, 1024
    _, _, z = signal.stft(x, sr, nperseg=win, noverlap=win - hop, boundary=None, padded=False)
    mag = np.log1p(200 * np.abs(z) / (np.abs(z).max() + 1e-12))
    flux = np.sqrt(np.sum(np.diff(mag, axis=1) ** 2, axis=0))
    centres = (np.arange(len(flux)) + 1) * hop + win // 2
    seam = np.zeros(len(flux), bool)
    for s in (n, 2 * n):
        seam |= np.abs(centres - s) <= win // 2 + hop
    d = np.abs(np.diff(x))
    jump = max(d[n - 1], d[2 * n - 1])
    hp = signal.sosfilt(signal.butter(4, 6000 / (sr / 2), "high", output="sos"), x)
    e = hp ** 2
    k = 64
    seam_hp = max(e[n - k:n + k].mean(), e[2 * n - k:2 * n + k].mean())
    blocks = e[: len(e) // (2 * k) * 2 * k].reshape(-1, 2 * k).mean(axis=1)
    return {
        "seam_flux_ratio": float(flux[seam].max() / (np.percentile(flux[~seam], 95) + 1e-12)),
        "seam_jump_ratio": float(jump / (np.percentile(d, 99.5) + 1e-12)),
        "seam_hf_ratio": float(seam_hp / (np.percentile(blocks, 99) + 1e-18)),
    }


def wrap_step_db(loop: np.ndarray, sr: int, n_cycles: int) -> tuple:
    """(level above 125 Hz of a quarter second against the one before it where the ends of the loop meet, the 95th percentile of
    such steps anywhere in the loop), dB. Loops are turned into phase after they are cut, so the ends meet within the first cycle."""
    z = np.fft.rfft(np.asarray(loop, np.float64))
    e = np.fft.irfft(z * (np.fft.rfftfreq(len(loop), 1.0 / sr) > 125.0), len(loop)) ** 2
    w = min(int(0.25 * sr), len(loop) // 4)
    c = np.concatenate([[0.0], np.cumsum(np.concatenate([e[-w:], e, e[:w]]))])
    hop = max(w // 12, 1)
    i = np.arange(0, len(loop), hop) + w
    d = 10 * np.log10((c[i + w] - c[i] + 1e-18) / (c[i] - c[i - w] + 1e-18))
    near = d[:len(loop) // n_cycles // hop + 1]
    return float(near[np.argmax(np.abs(near))]), float(np.percentile(np.abs(d), 95))


def loudness_db(loop: np.ndarray, sr: int) -> float:
    """A-weighted level of a loop (dB re full scale): the ear, and a small speaker more so, hardly takes in the deep bass."""
    f = np.fft.rfftfreq(len(loop), 1.0 / sr) ** 2
    a = 1.2589 * 12194 ** 2 * f ** 2 / ((f + 20.6 ** 2) * np.sqrt((f + 107.7 ** 2) * (f + 737.9 ** 2)) * (f + 12194 ** 2))
    return float(10 * np.log10(2 * np.sum(np.abs(np.fft.rfft(np.asarray(loop, np.float64)) * a) ** 2) / len(loop) ** 2 + 1e-18))


def cycle_hnr_db(loop: np.ndarray, n_cycles: int) -> float:
    """Energy on engine-cycle harmonics over energy between them. The loop is periodic, so harmonics sit on bins k*n_cycles."""
    spec = np.abs(np.fft.rfft(np.asarray(loop, np.float64))) ** 2
    spec[0] = 0.0
    harm = (np.arange(len(spec)) % n_cycles) == 0
    return float(10 * np.log10((spec[harm].sum() + 1e-18) / (spec[~harm].sum() + 1e-18)))


def measured_rpm(loop: np.ndarray, sr: int, target_rpm: float, cycle_revs: float = 2.0, span: float = 0.04) -> float:
    """Best-fitting RPM within +-span of the target, from a harmonic comb on the tiled loop."""
    reps = int(np.ceil(4.0 * sr / len(loop)))
    x = np.tile(np.asarray(loop, np.float64), reps)[: 4 * sr] * np.hanning(4 * sr)
    nfft = 1 << 20
    spec = np.abs(np.fft.rfft(x, nfft))
    best, best_s = target_rpm, -1.0
    for r in target_rpm * (1 + np.linspace(-span, span, 801)):
        fc = r / (60.0 * cycle_revs)
        kmax = int(min(3000.0, sr / 2) / fc)
        s = spec[np.round(np.arange(1, kmax + 1) * fc * nfft / sr).astype(int)].sum()
        if s > best_s:
            best, best_s = r, s
    return float(best)


def measure(loop: np.ndarray, sr: int, target_rpm: float, n_cycles: int, cycle_revs: float = 2.0) -> dict:
    m = seam_metrics(loop, sr)
    m["seam"] = max(m["seam_flux_ratio"], m["seam_jump_ratio"], min(m["seam_hf_ratio"], 50.0))
    m["wrap_step_db"], m["usual_step_db"] = wrap_step_db(loop, sr, n_cycles)
    m["hnr_db"] = cycle_hnr_db(loop, n_cycles)
    m["rpm_err_pct"] = 100.0 * (measured_rpm(loop, sr, target_rpm, cycle_revs) / target_rpm - 1.0)
    m["peak"] = float(np.abs(loop).max())
    m["rms_db"] = float(10 * np.log10(np.mean(np.asarray(loop, np.float64) ** 2) + 1e-18))
    expected = n_cycles * 60.0 * cycle_revs / target_rpm * sr
    m["length_error_samples"] = float(len(loop) - expected)
    return m


def grade(metrics: dict, source_seconds: float | None, max_shift: float | None, derived: bool = False,
          mean_conf: float | None = None, unchecked: list | None = None, other_direction: float | None = None,
          distinct_cycles: int | None = None) -> tuple:
    """('A'|'B'|'C', reasons). A = ship, B = listen first, C = do not use as is."""
    reasons, level = [], 0

    def flag(lv, text):
        nonlocal level
        level = max(level, lv)
        reasons.append(text)

    if not np.isfinite(metrics["rms_db"]) or metrics["rms_db"] < -80:
        flag(2, "silent")
    if abs(metrics["length_error_samples"]) > 1.0:
        flag(2, "length is not a whole number of engine cycles")
    e = abs(metrics["rpm_err_pct"])
    if e > RPM_FAIL_PCT:
        flag(2, f"pitch is {metrics['rpm_err_pct']:+.2f} % off the target")
    elif e > RPM_WARN_PCT:
        flag(1, f"pitch is {metrics['rpm_err_pct']:+.2f} % off the target")
    if metrics["seam"] > SEAM_FAIL:
        flag(2, f"audible seam ({metrics['seam']:.1f}x)")
    elif metrics["seam"] > SEAM_WARN:
        flag(1, f"possible seam ({metrics['seam']:.1f}x)")
    if abs(metrics.get("wrap_step_db", 0.0)) > max(WRAP_STEP_WARN_DB, metrics.get("usual_step_db", 0.0)):
        flag(1, f"level steps by {metrics['wrap_step_db']:+.1f} dB at the loop point")
    if source_seconds is not None and source_seconds < THIN_SOURCE_S:
        flag(1, f"only {source_seconds:.2f} s of recording near this RPM")
    if max_shift is not None and max_shift > SHIFT_WARN:
        flag(1, f"source pitched by up to {100 * max_shift:.0f} %")
    if distinct_cycles is not None and distinct_cycles < MIN_DISTINCT_CYCLES:
        flag(1, f"repeats only {distinct_cycles} different engine cycle{'s' if distinct_cycles != 1 else ''}")
    if other_direction is not None and other_direction >= OTHER_DIRECTION_WARN:
        flag(1, f"{100 * other_direction:.0f} % of it comes from material of the other throttle state")
    if mean_conf is not None and mean_conf < 0.5:
        flag(1, f"RPM tracking confidence {mean_conf:.2f} in the source")
    if unchecked:
        flag(1, f"RPM track of {', '.join(unchecked)} is flagged and has not been checked")
    if derived:
        flag(1, "derived from another microphone position")
    return "ABC"[level], reasons
