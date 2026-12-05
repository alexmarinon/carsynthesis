"""RPM tracking from time-domain periodicity of the firing pulse train."""
from __future__ import annotations

import numpy as np
from scipy import signal

SR_WORK = 12000
HOP_S = 0.01
GRID_STEP = 0.005
PERIODS_PER_WINDOW = 8
MODE = lambda c: c
KAPPA = 1.0


def _prepare(y, sr):
    """Two-channel front end: low band waveform and high band envelope, both at SR_WORK."""
    y = np.asarray(y, np.float64)
    nyq = sr / 2
    low = signal.sosfiltfilt(signal.butter(4, [20.0 / nyq, 1000.0 / nyq], "band", output="sos"), y)
    high = signal.sosfiltfilt(signal.butter(4, [1000.0 / nyq, min(8000.0, 0.9 * nyq) / nyq], "band", output="sos"), y)
    env = np.abs(signal.hilbert(high))
    g = np.gcd(sr, SR_WORK)
    chans = [signal.resample_poly(c, SR_WORK // g, sr // g) for c in (low, env)]
    hp = signal.butter(2, 20.0 / (SR_WORK / 2), "high", output="sos")
    return [signal.sosfiltfilt(hp, c) for c in chans]


def _acf(x, win, hop, n, compress=0.5):
    """Spectrally compressed, taper-corrected, normalised autocorrelation of frames centred on k*hop."""
    pad = np.pad(x, (win // 2, win // 2 + hop * n))
    idx = np.arange(n)[:, None] * hop + np.arange(win)[None, :]
    w = np.hanning(win)
    spec = np.abs(np.fft.rfft(pad[idx] * w, 2 * win)) ** (2 * compress)
    r = np.fft.irfft(spec, 2 * win)[:, :win]
    bias = np.fft.irfft(np.abs(np.fft.rfft(w, 2 * win)) ** 2, 2 * win)[:win]
    r = r / np.maximum(bias / bias[0], 0.1)
    return r / np.maximum(r[:, :1], 1e-12)


def _comb(acf, period, max_lag):
    """Mean ACF at the multiples of `period` that fit below max_lag."""
    k_max = np.maximum(1, np.floor(max_lag / period)).astype(int)
    kk = np.arange(1, k_max.max() + 1)
    on = period[:, None] * kk[None, :]
    valid = (kk[None, :] <= k_max[:, None]) / k_max[:, None]
    n = acf.shape[-1]

    def at(lags):
        i = np.clip(np.floor(lags).astype(int), 0, n - 2)
        f = lags - i
        return acf[:, i] * (1 - f) + acf[:, i + 1] * f

    return (at(on) * valid).sum(-1)


def _salience(chans, periods, hop, n):
    """Periodicity salience for each candidate firing period, penalised when a 2x / 3x shorter period fits too."""
    win_for = 2 ** np.ceil(np.log2(PERIODS_PER_WINDOW * periods)).astype(int)
    win_for = np.clip(win_for, 256, None)
    out = np.zeros((n, len(periods)))
    for win in np.unique(win_for):
        sel = win_for == win
        p = periods[sel]
        acf = sum(_acf(x, win, hop, n) for x in MODE(chans)) 
        c = _comb(acf, p, win // 2)
        sub = np.maximum(_comb(acf, p / 2, win // 2), _comb(acf, p / 3, win // 2))
        out[:, sel] = c - KAPPA * np.maximum(sub, 0)
    return out


def _viterbi(score, max_step, step_cost):
    n, s = score.shape
    shifts = np.arange(-max_step, max_step + 1)
    pen = step_cost * np.abs(shifts)
    acc = score[0].copy()
    back = np.zeros((n, s), np.int32)
    cols = np.arange(s)
    for t in range(1, n):
        padded = np.pad(acc, max_step, constant_values=-np.inf)
        cand = np.lib.stride_tricks.sliding_window_view(padded, s)[::1] - pen[:, None]
        j = np.argmax(cand, 0)
        back[t] = cols + shifts[j]
        acc = cand[j, cols] + score[t]
    path = np.empty(n, int)
    path[-1] = int(np.argmax(acc))
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def track(y, sr, hints, debug=False):
    cyl = int(hints["cylinders"])
    lo, hi = 0.55 * hints["idle_rpm"], 1.15 * hints["redline_rpm"]
    x = _prepare(y, sr)
    hop = int(round(HOP_S * SR_WORK))
    n = 1 + (len(x[0]) - 1) // hop
    grid = np.exp(np.arange(np.log(lo), np.log(hi), GRID_STEP))
    periods = 120.0 / (cyl * grid) * SR_WORK
    score = _salience(x, periods, hop, n)
    path = _viterbi(score, int(0.25 / GRID_STEP), 0.002)
    rpm = grid[path]
    conf = np.clip(score[np.arange(n), path], 0, 1)
    out = {"times": np.arange(n) * hop / SR_WORK, "rpm": rpm, "confidence": conf}
    if debug:
        out["debug"] = {"score": score, "grid": grid}
    return out
