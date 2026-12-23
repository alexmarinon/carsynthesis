"""Move a loop from one microphone position to another with a smooth zero-phase EQ.

The EQ is applied in the FFT domain of the periodic loop, so the result stays seamless and at the same RPM.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

MAX_GAIN_DB = 30.0
MATCH_LIMIT_DB = 12.0         # matching recordings to each other: a band moves by at most this much against the whole
MATCH_EMPTY_DB = 60.0         # and says nothing where one of them holds this much less than in its strongest band,
                              # or where they are further apart than the limit could bring together
BAND_FRACTION = 3.0

PRESETS = {
    ("exhaust", "interior"): ((30, 2.0), (60, 4.0), (120, 2.0), (250, -4.0), (500, -9.0), (1000, -15.0),
                              (2000, -21.0), (4000, -27.0), (8000, -33.0), (16000, -38.0)),
    ("exterior", "interior"): ((30, 1.0), (60, 3.0), (120, 1.0), (250, -5.0), (500, -10.0), (1000, -16.0),
                               (2000, -22.0), (4000, -28.0), (8000, -34.0), (16000, -38.0)),
    ("engine_bay", "interior"): ((30, 0.0), (100, -1.0), (200, -4.0), (500, -9.0), (1000, -14.0), (2000, -20.0),
                                 (4000, -26.0), (8000, -32.0), (16000, -36.0)),
    ("intake", "interior"): ((30, 0.0), (100, 0.0), (250, -4.0), (500, -8.0), (1000, -13.0), (2000, -19.0),
                             (4000, -25.0), (8000, -31.0), (16000, -36.0)),
}


def band_spectrum_db(loop: np.ndarray, sr: int, fmin: float = 25.0) -> tuple:
    """Power per fractional-octave band of a periodic loop: (centre_hz, level_db). A line between two band centres
    counts towards both by its distance: at round RPMs harmonics fall on the edges hard bands would have, and
    rounding would tip them from one band into the next."""
    spec = np.abs(np.fft.rfft(loop)) ** 2 / len(loop) ** 2
    f = np.fft.rfftfreq(len(loop), 1.0 / sr)
    n_bands = int(np.floor(np.log2(0.45 * sr / fmin) * BAND_FRACTION))
    centres = fmin * 2.0 ** ((np.arange(n_bands) + 0.5) / BAND_FRACTION)
    inside = (f >= fmin) & (f < fmin * 2.0 ** (n_bands / BAND_FRACTION))
    at = np.clip(np.log2(f[inside] / centres[0]) * BAND_FRACTION, 0.0, n_bands - 1.0)
    low = np.minimum(at.astype(int), n_bands - 2)
    share = at - low
    level = (np.bincount(low, spec[inside] * (1.0 - share), n_bands) + np.bincount(low + 1, spec[inside] * share, n_bands))
    ok = level > 0
    if not ok.any():
        return centres, np.full(n_bands, -200.0)
    return centres, np.interp(np.log(centres), np.log(centres[ok]), 10 * np.log10(level[ok]))


def transfer_curve(pairs: list, sr: int) -> tuple:
    """Average target-minus-source band spectrum over (source_loop, target_loop) pairs at matching RPM."""
    if not pairs:
        raise ValueError("need at least one (source, target) pair")
    curves = []
    for src, dst in pairs:
        fc, a = band_spectrum_db(np.asarray(src, np.float64), sr)
        _, b = band_spectrum_db(np.asarray(dst, np.float64), sr)
        curves.append(b - a)
    g = np.mean(curves, axis=0)
    floor = np.max([band_spectrum_db(np.asarray(s, np.float64), sr)[1] for s, _ in pairs], axis=0)
    weak = floor < floor.max() - 70.0
    if weak.any() and (~weak).any():
        g[weak] = np.interp(np.log(fc[weak]), np.log(fc[~weak]), g[~weak])
    g = np.convolve(np.pad(g, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    return fc, np.clip(g, -MAX_GAIN_DB, MAX_GAIN_DB)


def matching_curves(observations: list, sr: int, reference: tuple = ()) -> tuple:
    """EQ curves that bring recordings of one microphone position to a common tone and level.

    observations: [{recording: loop, ...}, ...], each holding loops of two or more recordings at one RPM with the engine
    doing the same, so that what differs is microphone, room and recording level. Bands one of them does not hold (a
    low-passed mp3, a phone without low end) take the difference of the nearest band all of them hold. Returns
    (centre_hz, {recording: gain_db}, [groups of recordings linked by observations]). In every group the curves
    average to zero in each band, so the common tone is the mean of its recordings; with `reference`, the mean of those
    of its recordings that are named there."""
    names = sorted({k for o in observations for k in o})
    rows, rhs, fc = [], [], None
    for o in observations:
        bands = {}
        for k, loop in o.items():
            fc, bands[k] = band_spectrum_db(np.asarray(loop, np.float64), sr)
        held = np.all([b > b.max() - MATCH_EMPTY_DB for b in bands.values()], axis=0)
        level = {k: b - np.median(b[held]) if held.any() else b for k, b in bands.items()}
        held &= np.ptp(list(level.values()), axis=0) <= 2 * MATCH_LIMIT_DB        # more than the limit can bridge
        if not held.any():
            continue
        mean = np.mean(list(bands.values()), axis=0)
        for k in bands:
            rows.append([(1.0 if n == k else 0.0) - (1.0 / len(bands) if n in bands else 0.0) for n in names])
            rhs.append(np.interp(np.log(fc), np.log(fc[held]), (mean - bands[k])[held]))
    if not rows:
        raise ValueError("no RPM at which two recordings can be compared")
    gains = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=1e-9)[0]
    group = {n: {n} for n in names}
    for o in observations:
        joined = set().union(*(group[k] for k in o))
        for k in joined:
            group[k] = joined
    for g in {id(v): v for v in group.values()}.values():
        lead = [names.index(n) for n in sorted(g) if n in reference]
        if lead:
            members = [names.index(n) for n in sorted(g)]
            gains[members] -= gains[lead].mean(axis=0)
    out = {}
    for n, g in zip(names, gains):
        g = np.median(g) + np.clip(g - np.median(g), -MATCH_LIMIT_DB, MATCH_LIMIT_DB)
        out[n] = np.convolve(np.pad(g, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    return fc, out, sorted({tuple(sorted(g)) for g in group.values()})


def preset_curve(source: str, target: str) -> tuple:
    key = (source, target)
    if key not in PRESETS:
        raise ValueError(f"no generic preset for {source} -> {target}; record at least one {target} clip and use match_eq")
    pts = np.array(PRESETS[key], float)
    return pts[:, 0], pts[:, 1]


def yard(loop: np.ndarray) -> np.ndarray:
    """An exhaust loop as heard four metres to the side in the open yard of the simulated cars: off the ground, off the walls,
    with their short tail. The loop stays seamless."""
    from . import virtual
    spike = np.zeros(1 << 15)
    spike[0] = 1.0
    h = virtual._place(spike, (0.0, 0.3, 0.32), np.array(virtual.MIC["exterior"]), 1.0, np.random.default_rng(4), -12.0)
    h = signal.oaconvolve(h, virtual._even(h))[:len(h)]
    x = np.tile(np.asarray(loop, np.float64), 1 + int(np.ceil(len(h) / len(loop))))
    return signal.oaconvolve(x, h)[len(x) - len(loop):len(x)]


def apply_curve(loop: np.ndarray, sr: int, freqs: np.ndarray, gain_db: np.ndarray) -> np.ndarray:
    """Zero-phase circular EQ. Gain is interpolated on log-frequency and held flat beyond the curve ends."""
    x = np.asarray(loop, np.float64)
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    g = np.interp(np.log(np.maximum(f, freqs[0] * 0.5)), np.log(freqs), gain_db)
    spec *= 10.0 ** (g / 20.0)
    spec[0] = 0.0
    return np.fft.irfft(spec, len(x))
