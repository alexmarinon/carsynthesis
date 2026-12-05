"""RPM tracker: multi-resolution harmonic-comb salience over engine-cycle harmonics, decoded with Viterbi.

Every analysis window turns the spectrum into a "line presence" map (how far each bin stands above the local
valley floor, saturated so resonances cannot dominate), resampled to a log-frequency axis where the comb of a
candidate RPM is a fixed pattern. Cycle harmonics are split into firing lines, bank lines and weak lines whose
expected presence depends on the cylinder layout; a candidate is scored by the log-likelihood ratio of the
observed presence of its lines against chance, so sub-multiples pay for their empty teeth and multiples for the
lines they leave unexplained.
"""
from __future__ import annotations

import numpy as np
from scipy import fft, ndimage, signal

FS = 8000
HOP = 80
BINS_PER_OCTAVE = 160
F_LO, F_HI = 22.0, 1600.0
WINDOWS = (256, 512, 1024, 2048, 4096)
ZERO_PAD = 2
LINE_DB = (10.0, 26.0)
UNEVEN_BANK_LAYOUTS = ("v8_cross", "boxer4", "v4", "v2")


def track(y: np.ndarray, sr: int, hints: dict) -> dict:
    y8 = _to_analysis_rate(np.asarray(y, np.float32), sr)
    n_frames = 1 + (len(y8) - 1) // HOP
    times = np.arange(n_frames) * HOP / FS
    grid = _CandidateGrid(hints)
    salience = np.zeros((n_frames, grid.n), np.float32)
    for n_win in WINDOWS:
        presence = _line_presence(y8, n_win, n_frames, grid)
        salience += np.maximum(_comb_score(presence, grid), 0.0)
    path = _decode(salience, grid, hints)
    rpm, conf = _refine(salience, path, grid)
    return {"times": times, "rpm": rpm, "confidence": conf}


def _to_analysis_rate(y: np.ndarray, sr: int) -> np.ndarray:
    g = np.gcd(sr, FS)
    return signal.resample_poly(y, FS // g, sr // g).astype(np.float32)


class _CandidateGrid:
    """Log-spaced RPM candidates aligned with the log-frequency axis of the line-presence maps."""

    def __init__(self, hints: dict):
        self.step = np.log(2.0) / BINS_PER_OCTAVE
        self.cylinders = int(hints["cylinders"])
        self.bank_order = _bank_order(hints)
        lo, hi = _rpm_bounds(hints)
        self.n = int(np.ceil(np.log(hi / lo) / self.step)) + 1
        self.rpm = lo * np.exp(self.step * np.arange(self.n))
        self.cycle_hz = self.rpm / 120.0
        self.n_log = int(np.ceil(np.log(F_HI / F_LO) / self.step)) + 1
        self.log_freqs = F_LO * np.exp(self.step * np.arange(self.n_log))
        self.offset = np.log(self.cycle_hz[0] / F_LO) / self.step
        self.templates = self._templates()

    def _templates(self) -> dict:
        """Per line class: shifts (in log bins) of its cycle harmonics relative to the cycle frequency."""
        k_max = int(F_HI / self.cycle_hz[0])
        k = np.arange(1, k_max + 1)
        firing = k % self.cylinders == 0
        bank = (k % self.bank_order == 0) & ~firing
        weak = ~firing & ~bank
        return {name: np.round(np.log(k[sel]) / self.step).astype(int)
                for name, sel in (("firing", firing), ("bank", bank), ("weak", weak))}


def _bank_order(hints: dict) -> int:
    """Lowest cycle harmonic produced by one cylinder bank on its own."""
    n = int(hints["cylinders"])
    layout = str(hints.get("layout", "")).lower()
    if layout.startswith(UNEVEN_BANK_LAYOUTS):
        return 1
    if layout.startswith(("v", "boxer", "flat", "w", "h")) and n % 2 == 0:
        return n // 2
    return n


def _rpm_bounds(hints: dict) -> tuple[float, float]:
    idle, redline = float(hints["idle_rpm"]), float(hints["redline_rpm"])
    kind = hints.get("kind", "")
    lo = 0.6 * idle
    if kind == "idle":
        return lo, 1.6 * idle
    if kind == "cold_start":
        return lo, min(1.08 * redline, 4.0 * idle)
    return lo, 1.08 * redline


def _line_presence(y: np.ndarray, n_win: int, n_frames: int, grid: _CandidateGrid) -> np.ndarray:
    """Frames x log-frequency map in 0..1 of how clearly a spectral line stands above the valley floor."""
    n_fft = n_win * ZERO_PAD
    pad = n_win // 2
    yp = np.concatenate([np.zeros(pad, np.float32), y, np.zeros(pad + n_win, np.float32)])
    frames = np.lib.stride_tricks.sliding_window_view(yp, n_win)[::HOP][:n_frames]
    window = signal.get_window("hann", n_win).astype(np.float32)
    n_keep = int(np.ceil(F_HI * 1.05 * n_fft / FS)) + 1
    spec = fft.rfft(frames * window, n_fft, axis=1)[:, :n_keep]
    level = 10.0 * np.log10(spec.real ** 2 + spec.imag ** 2 + 1e-12)
    size = 8 * ZERO_PAD + 1
    floor = ndimage.maximum_filter1d(ndimage.minimum_filter1d(level, size, axis=1), size, axis=1)
    presence = np.clip((level - floor - LINE_DB[0]) / (LINE_DB[1] - LINE_DB[0]), 0.0, 1.0)
    return _to_log_axis(presence, n_fft, grid)


def _to_log_axis(presence: np.ndarray, n_fft: int, grid: _CandidateGrid) -> np.ndarray:
    """Interpolate where linear bins are wider than log bins, max-pool where they are narrower."""
    pos = grid.log_freqs * n_fft / FS
    width = pos * grid.step
    i0 = np.floor(pos).astype(int)
    frac = (pos - i0).astype(np.float32)
    out = presence[:, i0] * (1.0 - frac) + presence[:, i0 + 1] * frac
    size = 3
    while (wide := width > 0.5 * (size - 1)).any():
        pooled = ndimage.maximum_filter1d(presence, size, axis=1)
        out[:, wide] = pooled[:, np.round(pos[wide]).astype(int)]
        size = 2 * size - 1
    return out


PRESENCE_PRIOR = {"firing": 0.9, "bank": 0.8, "weak": 0.7}


def _comb_score(presence: np.ndarray, grid: _CandidateGrid) -> np.ndarray:
    """Log-likelihood ratio (frames x candidates) of the candidate's line pattern against chance."""
    chance = np.clip(presence.mean(axis=1, keepdims=True), 0.02, 0.5)
    n_fft = fft.next_fast_len(grid.n_log + max(int(t[-1]) for t in grid.templates.values() if len(t)) + grid.n)
    spectrum = fft.rfft(presence, n_fft, axis=1)
    band = fft.rfft(np.ones(grid.n_log, np.float32), n_fft)
    first = int(round(grid.offset))
    score = np.zeros((presence.shape[0], grid.n), np.float32)
    for name, shifts in grid.templates.items():
        if len(shifts) == 0:
            continue
        comb = np.zeros(n_fft, np.float32)
        np.add.at(comb, shifts, 1.0)
        kernel = np.conj(fft.rfft(comb))
        lag = np.arange(first, first + grid.n) % n_fft
        found = fft.irfft(spectrum * kernel, n_fft, axis=1)[:, lag]
        teeth = np.round(fft.irfft(band * kernel, n_fft)[lag])
        prior = PRESENCE_PRIOR[name]
        gain = np.log(prior / chance)
        cost = np.log((1.0 - prior) / (1.0 - chance))
        llr = found * (gain - cost) + teeth * cost
        score += llr if name == "firing" else np.maximum(llr, 0.0)
    return score


def _decode(salience: np.ndarray, grid: _CandidateGrid, hints: dict) -> np.ndarray:
    """Viterbi over candidates plus an engine-off state (index -1) under an RPM slew limit."""
    n_frames, n = salience.shape
    idle, redline = float(hints["idle_rpm"]), float(hints["redline_rpm"])
    dt = HOP / FS
    span = redline - idle
    up, down = span / 0.2 * dt, span / 0.3 * dt
    max_jump = int(np.ceil(np.log1p(up / grid.rpm[0]) / grid.step))
    jumps = np.arange(-max_jump, max_jump + 1)
    src = np.arange(n)[None, :] - jumps[:, None]
    ok = (src >= 0) & (src < n)
    src_c = np.clip(src, 0, n - 1)
    delta = grid.rpm[None, :] - grid.rpm[src_c]
    ok &= (delta <= up) & (delta >= -down)
    trans = np.where(ok, -1.5 * (delta / np.where(delta >= 0, up, down)) ** 2, -np.inf).astype(np.float32)

    off_level, switch = 6.0, 12.0
    start = np.zeros(n, np.float32)
    if hints.get("kind") in ("rev", "sweep", "hold", "limiter"):
        start -= 15.0 * ((grid.rpm < 0.7 * idle) | (grid.rpm > 1.4 * idle))
    score = np.concatenate([salience[0] + start - switch, [off_level]])
    back = np.zeros((n_frames, n + 1), np.int32)
    for t in range(1, n_frames):
        on = score[:n]
        stay = on[src_c] + trans
        best = np.argmax(stay, axis=0)
        via_on = stay[best, np.arange(n)]
        via_off = score[n] - switch
        from_off = via_off > via_on
        back[t, :n] = np.where(from_off, n, src_c[best, np.arange(n)])
        new_on = np.where(from_off, via_off, via_on) + salience[t]
        j = int(np.argmax(on))
        to_off = on[j] - switch
        back[t, n] = j if to_off > score[n] else n
        score = np.concatenate([new_on, [max(to_off, score[n]) + off_level]])
    path = np.empty(n_frames, np.int64)
    path[-1] = int(np.argmax(score))
    for t in range(n_frames - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    path[path == n] = -1
    return path


def _refine(salience: np.ndarray, path: np.ndarray, grid: _CandidateGrid) -> tuple[np.ndarray, np.ndarray]:
    """Parabolic interpolation of the salience peak around the decoded candidate."""
    n_frames, n = salience.shape
    rpm = np.full(n_frames, np.nan)
    conf = np.zeros(n_frames)
    on = np.flatnonzero(path >= 0)
    j = np.clip(path[on], 1, n - 2)
    a, b, c = salience[on, j - 1], salience[on, j], salience[on, j + 1]
    curv = a - 2.0 * b + c
    shift = np.where(curv < 0, 0.5 * (a - c) / np.where(curv < 0, curv, -1.0), 0.0)
    rpm[on] = grid.rpm[j] * np.exp(grid.step * np.clip(shift, -1.0, 1.0))
    conf[on] = 1.0 - np.exp(-b / 30.0)
    return rpm, conf
