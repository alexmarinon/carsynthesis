"""Non-looping samples cut from recordings: the engine start, the shut-off, single pops of the exhaust."""
from __future__ import annotations

import numpy as np
from scipy import signal

PRE_ROLL_S = 0.08
SETTLE_WINDOW_S = 1.0
SETTLE_RATE = 0.05
MAX_AFTER_FIRE_S = 9.0
FADE_S = 0.6
QUIET_GAP_S = 0.4
JOIN_S = 0.3                      # the idle loop comes in over the first half of the start's fade
STOP_FADES_S = (0.12, 0.18)
POP_S = (0.012, 0.085)            # cut this long before and after the time given for a pop,
POP_FADES_S = (0.006, 0.05)       # with these fades
POP_HZ = 160.0                    # below this a pop is mostly the engine that ran behind it, at another pitch than the loops


def _frame_db(y: np.ndarray, sr: int, hop: int) -> np.ndarray:
    n = len(y) // hop
    e = np.mean(y[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1)
    return 10 * np.log10(e + 1e-14)


def extract_start(y: np.ndarray, sr: int, times: np.ndarray, rpm: np.ndarray, sound: np.ndarray | None = None,
                  idle_rpm: float | None = None) -> dict | None:
    """Cut from just before the first sound to the point where the idle has settled, with a fade-out tail. With `idle_rpm`,
    that of the loop that follows, the fade lies where the engine comes down to it, so that the loop goes on at that pitch.
    `sound` is what is cut (the recording after an EQ); where to cut is read from `y`, the recording itself.

    Returns {"audio", "onset_s", "fire_s", "end_s", "end_rpm", "settled_rms_db"} or None when no start-up is found.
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
    start_i, calm_s = int(np.argmax(run)) + int(0.8 / hop_t), fire_s + MAX_AFTER_FIRE_S
    for i in range(start_i, len(times) - w):
        seg = lr[i:i + w]
        if np.all(np.isfinite(seg)) and (seg.max() - seg.min()) < SETTLE_RATE:
            end_s = min(end_s, float(times[i + w]) + FADE_S)
            if not idle_rpm or np.exp(seg.mean()) > 0.9 * idle_rpm:
                calm_s = min(calm_s, float(times[i]))                 # what the engine does after its first settled second is not the start
                break
    with np.errstate(invalid="ignore"):
        if idle_rpm:                                              # an engine that catches slowly revs up later: look after that
            soon = np.where(run & (times <= calm_s), rpm, 0.0)
            if soon.max() > idle_rpm * (1.0 + SETTLE_RATE):
                start_i = max(start_i, int(np.argmax(soon)))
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
    settled = y[b - nf:b]                                         # where the idle loop takes over
    joins = rpm[run & (times > end_s - 0.75 * FADE_S) & (times < end_s - 0.25 * FADE_S)]
    return {"audio": audio, "onset_s": onset_s, "fire_s": fire_s, "end_s": end_s, "end_rpm": float(np.median(joins)) if len(joins) else None,
            "settled_rms_db": float(10 * np.log10(np.mean(settled.astype(np.float64) ** 2) + 1e-18))}


def _faded(y: np.ndarray, sr: int, fades: tuple) -> np.ndarray:
    y = y.astype(np.float64).copy()
    a, b = (min(int(f * sr), len(y) // 2) for f in fades)
    y[:a] *= np.sin(np.linspace(0, np.pi / 2, a))
    y[len(y) - b:] *= np.cos(np.linspace(0, np.pi / 2, b)) ** 2
    return y


def extract_stop(y: np.ndarray, sr: int) -> np.ndarray:
    """A shut-off clip, trimmed to begin while the engine still idles: it comes in while the idle loop goes out."""
    db = _frame_db(y, sr, sr // 100)
    silent = int(np.argmax(db > db.max() - 60.0)) * (sr // 100)                           # the empty lead-in of an edited file
    return _faded(y[silent:], sr, STOP_FADES_S)


def extract_pops(y: np.ndarray, sr: int, at: list) -> list:
    """The bangs at the given times (seconds of the clip), each on its own."""
    y = signal.sosfiltfilt(signal.butter(3, POP_HZ, "high", fs=sr, output="sos"), y)
    cut = lambda t: y[max(int((t - POP_S[0]) * sr), 0):int((t + POP_S[1]) * sr)]
    return [_faded(cut(t), sr, POP_FADES_S) for t in at]
