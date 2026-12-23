"""Non-looping samples cut from recordings: the engine start."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

PRE_ROLL_S = 0.08
SETTLE_WINDOW_S = 1.0
SETTLE_RATE = 0.05
MAX_AFTER_FIRE_S = 9.0
FADE_S = 0.6
QUIET_GAP_S = 0.4
RIDE_S = 0.25                 # a start is turned down around its peaks over this time,
RIDE_DB = 6.0                 # by at most this much


def _frame_db(y: np.ndarray, sr: int, hop: int) -> np.ndarray:
    n = len(y) // hop
    e = np.mean(y[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1)
    return 10 * np.log10(e + 1e-14)


def extract_start(y: np.ndarray, sr: int, times: np.ndarray, rpm: np.ndarray, sound: np.ndarray | None = None,
                  idle_rpm: float | None = None) -> dict | None:
    """Cut from just before the first sound to the point where the idle has settled, with a fade-out tail. With `idle_rpm`,
    that of the loop that follows, the fade lies where the engine comes down to it, so that the loop goes on at that pitch.
    `sound` is what is cut (the recording after an EQ); where to cut is read from `y`, the recording itself.

    Returns {"audio", "onset_s", "fire_s", "end_s", "settled_rms_db"} or None when no start-up is found.
    """
    run = np.isfinite(rpm)
    if run.sum() < 20 or len(y) < sr:
        return None
    fire_s = float(times[np.argmax(run)])
    hop = sr // 100
    db = _frame_db(y, sr, hop)
    floor = np.percentile(db, 5)
    loud = db > max(floor + 12.0, np.max(db) - 45.0)
    upto = min(len(loud), max(1, int(fire_s * 100)))
    quiet_run = int(QUIET_GAP_S * 100)
    onset = 0
    run_len = 0
    for i in range(upto - 1, -1, -1):
        run_len = run_len + 1 if not loud[i] else 0
        if run_len >= quiet_run:
            onset = i + run_len
            break
    onset_s = float(max(0.0, onset / 100.0 - PRE_ROLL_S))
    hop_t = float(np.median(np.diff(times)))
    lr = np.log(np.where(run, rpm, np.nan))
    w = max(3, int(SETTLE_WINDOW_S / hop_t))
    end_s = min(fire_s + MAX_AFTER_FIRE_S, len(y) / sr)
    start_i = int(np.argmax(run)) + int(0.8 / hop_t)
    for i in range(start_i, len(times) - w):
        seg = lr[i:i + w]
        if np.all(np.isfinite(seg)) and (seg.max() - seg.min()) < SETTLE_RATE:
            end_s = min(end_s, float(times[i + w]) + FADE_S)
            break
    with np.errstate(invalid="ignore"):
        near = np.flatnonzero(rpm[start_i:] <= idle_rpm * (1.0 + SETTLE_RATE)) if idle_rpm else []
    if len(near) and times[start_i + near[0]] < fire_s + MAX_AFTER_FIRE_S:
        end_s = float(times[start_i + near[0]]) + 0.5 * FADE_S
    end_s = min(end_s, len(y) / sr)
    a, b = int(onset_s * sr), int(end_s * sr)
    if b - a < sr // 2:
        return None
    y = y if sound is None else sound
    audio = y[a:b].astype(np.float64).copy()
    nf = min(int(FADE_S * sr), len(audio) // 2)
    audio[-nf:] *= np.cos(np.linspace(0, np.pi / 2, nf)) ** 2
    nin = min(int(0.01 * sr), len(audio) // 4)
    audio[:nin] *= np.linspace(0, 1, nin)
    settled = y[max(a, b - int((FADE_S + SETTLE_WINDOW_S) * sr)): b - nf]
    return {"audio": audio, "onset_s": onset_s, "fire_s": fire_s, "end_s": end_s,
            "settled_rms_db": float(10 * np.log10(np.mean(settled.astype(np.float64) ** 2) + 1e-18))}


def ride(audio: np.ndarray, sr: int, gain: float, limit: float) -> np.ndarray:
    """The gain with which a start ends at the level of its idle loop, eased around the peaks that would pass `limit` (by up
    to RIDE_DB; what is still over after that lowers the whole)."""
    span = 2 * int(0.5 * RIDE_S * sr) + 1
    top = ndimage.maximum_filter1d(np.abs(audio), span, mode="nearest")
    gain = min(gain, limit * 10 ** (RIDE_DB / 20.0) / max(float(top.max()), 1e-9))
    return ndimage.uniform_filter1d(np.minimum(gain, limit / np.maximum(top, 1e-9)), span, mode="nearest")
