"""Cycle-synchronous granular loop builder working in the crank-angle domain.

Cycles near the target RPM are resampled onto a uniform crank-angle grid. The RPM track only seeds the
crank phase: each pass through the target is phase-tracked against the signal (lag and drift rate per
cycle) and its firing slot resolved against a pooled mean cycle. Every grain is one 720-degree cycle
cut at the quietest point of that mean cycle, extended by half a cycle either side and Hann-windowed, so
neighbouring grains overlap-add to unity (PSOLA with cycle-synchronous marks). Grains are level-matched,
ordered so that crossfades join similar waveforms, and summed into a cyclic buffer holding a whole
number of cycles, which is finally resampled to the exact loop length.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import signal
from scipy.interpolate import CubicSpline

CORE_REACH = 0.06  # some material must lie within this relative RPM distance, else no loop
REACH_STEPS = (0.015, 0.03, 0.045, 0.06, 0.09, 0.12, 0.15)
MIN_GRAINS = 8
STEADY_SLOPE = 0.08  # |d ln(rpm)/dt| per second below which RPM counts as held
LEVEL_OUTLIER = np.log(10 ** (3.0 / 20))
FINE_DT = 1e-3
MAX_DRIFT = 0.05  # largest RPM-track error corrected, relative
NEIGHBOURS = 4  # cycles either side used to fit a grain's phase lag and drift
XFADE = 0.5  # grain extension either side, in cycles
COARSE_ITERS = 3
SLOT_MARGIN = 0.2


@dataclass
class Segment:
    """A running stretch of one clip: crank cycles (720 deg) integrated from the RPM track."""
    clip: int
    t: np.ndarray
    phi: np.ndarray
    rpm: np.ndarray
    slope: np.ndarray
    level: np.ndarray


@dataclass
class Candidate:
    seg: Segment
    start: float
    mean: float
    dev: float
    lo: float
    hi: float
    motion: int


@dataclass
class Grain:
    cand: Candidate
    audio: np.ndarray


def _segments(ci: int, clip: dict) -> list[Segment]:
    times, rpm = np.asarray(clip["times"], float), np.asarray(clip["rpm"], float)
    sr = clip["sr"]
    energy = np.concatenate([[0.0], np.cumsum(np.asarray(clip["y"], np.float64) ** 2)])
    ok = np.isfinite(rpm) & (rpm > 0)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
    out = []
    for a, b in zip(edges[::2], edges[1::2]):
        t = np.arange(times[a], min(times[b - 1], (len(clip["y"]) - 1) / sr), FINE_DT)
        if len(t) < 100:
            continue
        r = np.interp(t, times[a:b], rpm[a:b])
        phi = np.concatenate([[0.0], np.cumsum(0.5 * (r[1:] + r[:-1]) / 120.0 * FINE_DT)])
        slope = np.gradient(signal.savgol_filter(np.log(r), 61, 2), FINE_DT)
        i0 = np.round(np.interp(phi - 0.5, phi, t) * sr).astype(int)
        i1 = np.round(np.interp(phi + 0.5, phi, t) * sr).astype(int)
        level = 0.5 * np.log((energy[i1] - energy[i0] + 1e-12) / np.maximum(i1 - i0, 1))
        out.append(Segment(ci, t, phi, r, slope, level))
    return out


def _candidates(seg: Segment, target: float, pad: float) -> list[Candidate]:
    """Every whole cycle of the integrated track that fits inside the segment with `pad` cycles to spare."""
    k = np.arange(np.ceil(seg.phi[0] + pad), np.floor(seg.phi[-1] - pad - 1) + 1)
    if len(k) == 0:
        return []
    i0 = np.searchsorted(seg.phi, k)
    i1 = np.maximum(np.searchsorted(seg.phi, k + 1), i0 + 1)
    lr = np.log(seg.rpm / target)
    cum = np.concatenate([[0.0], np.cumsum(lr)])
    cum2 = np.concatenate([[0.0], np.cumsum(lr ** 2)])
    cnt = i1 - i0
    mean = (cum[i1] - cum[i0]) / cnt
    dev = np.sqrt((cum2[i1] - cum2[i0]) / cnt)
    bounds = np.ravel(np.column_stack([i0, i1]))
    lo = np.minimum.reduceat(lr, bounds)[::2]
    hi = np.maximum.reduceat(lr, bounds)[::2]
    cs = np.concatenate([[0.0], np.cumsum(seg.slope)])
    slope = (cs[i1] - cs[i0]) / cnt
    motion = np.where(slope > STEADY_SLOPE, 1, np.where(slope < -STEADY_SLOPE, -1, 0))
    return [Candidate(seg, float(kk), float(mu), float(d), float(a), float(b), int(m))
            for kk, mu, d, a, b, m in zip(k, mean, dev, lo, hi, motion)]


def _reaches(c: Candidate, reach: float) -> bool:
    return c.lo <= np.log1p(reach) and c.hi >= -np.log1p(reach)


def _pool(segments, target, load, pad):
    """Candidates matching the requested load; held RPM stands in for rising RPM only when there is none."""
    cands = [c for s in segments for c in _candidates(s, target, pad)]
    if load == "any":
        return cands
    want = 1 if load == "on" else -1
    pool = [c for c in cands if c.motion == want and _reaches(c, CORE_REACH)]
    if not pool and load == "on":
        return [c for c in cands if c.motion == 0]
    return [c for c in cands if c.motion == want]


def _choose_reach(pool, margin=0):
    """Closest material first: widen the RPM reach until enough distinct cycles are found, else fall
    back to every cycle the RPM sweeps through the target in (fast blips). `margin` extra reach steps
    keep candidates whose RPM may still move once the track is corrected against the signal."""
    for j, r in enumerate(REACH_STEPS):
        if sum(c.dev <= np.log1p(r) for c in pool) >= MIN_GRAINS:
            r = REACH_STEPS[min(j + margin, len(REACH_STEPS) - 1)]
            return [c for c in pool if c.dev <= np.log1p(r)]
    return [c for c in pool if c.dev <= np.log1p(REACH_STEPS[-1]) or _reaches(c, CORE_REACH)]


def _retune(c: Candidate, rate: float, spc: int) -> Candidate:
    """Candidate statistics after the signal-based drift correction: true RPM = track RPM / (1 + rate)."""
    d = -np.log1p(rate / spc)
    dev = np.sqrt(max(c.dev ** 2 + 2 * d * c.mean + d * d, 0.0))
    return replace(c, mean=c.mean + d, dev=dev, lo=c.lo + d, hi=c.hi + d)


def _render(clips, jobs):
    """Source audio at crank angles (`jobs`: list of (candidate, theta)), by cubic-spline interpolation
    after an anti-alias low-pass whenever cycles are compressed. The level trend of the surrounding
    material is removed so a grain does not swell or fade within itself."""
    out = [None] * len(jobs)
    for ci in sorted({c.seg.clip for c, _ in jobs}):
        clip = clips[ci]
        sr = clip["sr"]
        mine = [i for i, (c, _) in enumerate(jobs) if c.seg.clip == ci]
        y = np.asarray(clip["y"], np.float64)
        ratio = min(1.0, np.exp(min(jobs[i][0].lo for i in mine)))
        if ratio < 0.999:
            y = signal.sosfiltfilt(signal.cheby2(10, 80, 0.97 * ratio, output="sos"), y)
        spline = CubicSpline(np.arange(len(y)), y)
        for i in mine:
            c, theta = jobs[i]
            seg = c.seg
            t = np.clip(np.interp(theta, seg.phi, seg.t), 0.0, (len(y) - 1) / sr)
            centre = c.start + 0.5
            trend = 0.5 * (np.interp(centre + 1, seg.phi, seg.level) - np.interp(centre - 1, seg.phi, seg.level))
            out[i] = spline(t * sr) * np.exp(-trend * (theta - centre))
    return out


def _cycle_theta(c, spc, pad_n, lag=0.0, rate=0.0):
    """Source crank angles for output samples -pad_n..spc+pad_n of a grain whose content lags the nominal
    phase by `lag` samples at its centre, drifting by `rate` samples per cycle."""
    i = np.arange(-pad_n, spc + pad_n)
    return c.start + (i + lag + rate * (i / spc - 0.5)) / spc


def _circ_lag(x, ref, max_lag=None, centre=0, fractional=False):
    """Circular lag of x against ref (samples), optionally restricted to centre +- max_lag."""
    n = len(x)
    c = np.fft.irfft(np.fft.rfft(x) * np.conj(np.fft.rfft(ref)), n)
    lags = np.arange(n)
    lags = np.where(lags > n // 2, lags - n, lags)
    if max_lag is not None:
        lags = centre + (lags - centre + n // 2) % n - n // 2
        c = np.where(np.abs(lags - centre) <= max_lag, c, -np.inf)
    i = int(np.argmax(c))
    if not fractional:
        return int(lags[i])
    a, b, d = c[i - 1], c[i], c[(i + 1) % n]
    den = a - 2 * b + d
    step = 0.5 * (a - d) / den if np.isfinite(den) and den < 0 else 0.0
    return float(lags[i] + np.clip(step, -0.5, 0.5))


def _slot_lag(x, ref, cyl):
    """Whole-cycle lag. Plain correlation locks onto a firing pulse but barely tells cylinders apart, so
    the firing slot is chosen on what distinguishes cylinders (the part of the cycle that does not repeat
    every firing interval), and only when that evidence clearly beats the slot the RPM track predicts."""
    n = len(x)
    steps = np.round(np.arange(cyl) * n / cyl).astype(int)

    def residual(v):
        r = v - np.mean([np.roll(v, s) for s in steps], axis=0)
        return r / (np.linalg.norm(r) + 1e-18)

    lag = _circ_lag(x, ref)
    rx, rr = residual(x), residual(ref)
    cands = [_circ_lag(x, ref, n // (4 * cyl), lag + s) for s in steps]
    score = [float(np.dot(np.roll(rx, -c), rr)) for c in cands]
    wrapped = [(c + n // 2) % n - n // 2 for c in cands]
    near = int(np.argmin(np.abs(wrapped)))
    best = int(np.argmax(score))
    return wrapped[best] if score[best] - score[near] > SLOT_MARGIN else wrapped[near]


def _runs(cands):
    """Group candidates into passes: same segment, start cycles close enough to be tracked continuously."""
    order = sorted(range(len(cands)), key=lambda i: (id(cands[i].seg), cands[i].start))
    runs = []
    for i in order:
        c = cands[i]
        if runs and cands[runs[-1][-1]].seg is c.seg and c.start - cands[runs[-1][-1]].start <= 2 * NEIGHBOURS + 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    return runs


def _run_cycles(clips, cands, runs, spc, max_shift):
    """Render every cycle of each pass (plus NEIGHBOURS either side) on the track's crank angle and walk
    the cycle-to-cycle lag through it, so phase slips never jump a firing interval within a pass."""
    jobs, firsts = [], []
    for run in runs:
        seg = cands[run[0]].seg
        k0 = max(cands[run[0]].start - NEIGHBOURS, np.ceil(seg.phi[0]) + 1)
        k1 = min(cands[run[-1]].start + NEIGHBOURS, np.floor(seg.phi[-1]) - 2)
        jobs.append((cands[run[0]], k0 + np.arange(int(round((k1 - k0 + 1) * spc))) / spc))
        firsts.append(k0)
    out = []
    for audio, k0 in zip(_render(clips, jobs), firsts):
        cyc = audio.reshape(-1, spc)
        rel = np.zeros(len(cyc))
        for j in range(1, len(cyc)):
            rel[j] = rel[j - 1] + _circ_lag(cyc[j], cyc[j - 1], max_shift // 2)
        out.append((cyc, k0, rel))
    return out


def _track_warps(cands, runs, rendered, spc, max_shift, cyl):
    """Whole-cycle lag per pass (iterated against the pooled mean cycle), per-cycle refinement against that
    template, and a lag plus drift rate per candidate from a line through its neighbours' lags."""
    means = [np.mean([np.roll(c, -int(r)) for c, r in zip(cyc, rel)], axis=0) for cyc, _, rel in rendered]
    weights = np.array([len(r[0]) for r in rendered], float)
    template = means[int(np.argmax(weights))]
    for _ in range(COARSE_ITERS):
        run_lags = [_slot_lag(m, template, cyl) for m in means]
        template = np.average([np.roll(m, -lag) for m, lag in zip(means, run_lags)], axis=0, weights=weights)
    warps = [None] * len(cands)
    for run, (cyc, k0, rel), lag0 in zip(runs, rendered, run_lags):
        lags = np.array([_circ_lag(c, template, max_shift, int(lag0 + r), fractional=True) for c, r in zip(cyc, rel)], float)
        for i in run:
            j = int(round(cands[i].start - k0))
            near = np.arange(max(0, j - NEIGHBOURS), min(len(cyc), j + NEIGHBOURS + 1))
            fit = np.polyfit(near - j, lags[near], 1) if len(near) > 1 else (0.0, lags[j])
            warps[i] = (float(fit[1]), float(np.clip(fit[0], -MAX_DRIFT * spc, MAX_DRIFT * spc)))
    return warps, template


def _quiet_point(template, spc):
    env = signal.convolve(np.tile(template ** 2, 3), np.hanning(max(3, spc // 16)), "same")[spc:2 * spc]
    return int(np.argmin(env))


def _residual_lags(audio, template, spc, base, max_shift):
    """Sub-sample residual crank-phase lag of each rendered grain against the running mean cycle."""
    core = [a[base:base + spc] for a in audio]
    for _ in range(2):
        lags = [_circ_lag(c, template, max_shift, fractional=True) for c in core]
        template = np.mean([np.roll(c, -int(round(lag))) for c, lag in zip(core, lags)], axis=0)
    return lags


def _match_levels(grains, spc, base):
    """Drop throttle transitions (blip peaks, tip-in) that sit far from the bulk level, then give every
    grain the pool's mean power: level steps between grains come from transients and from different
    blips or clips, not from steady-state cycle-to-cycle variation."""
    power = np.array([np.mean(g.audio[base:base + spc] ** 2) for g in grains]) + 1e-18
    lv = 0.5 * np.log(power)
    dev = np.abs(lv - np.median(lv))
    keep = dev <= max(LEVEL_OUTLIER, 3.0 * 1.4826 * np.median(dev))
    gain = np.sqrt(np.mean(power[keep]) / power[keep])
    return [Grain(g.cand, g.audio * k) for g, k in zip(np.array(grains, object)[keep], gain)]


def _join_costs(grains, spc, xf):
    """Squared difference between the tail of grain a and the head of grain b, over their overlap."""
    heads = np.array([g.audio[:2 * xf] for g in grains])
    tails = np.array([g.audio[spc:spc + 2 * xf] for g in grains])
    cost = np.sum(tails ** 2, 1)[:, None] + np.sum(heads ** 2, 1)[None, :] - 2 * tails @ heads.T
    np.fill_diagonal(cost, np.inf)
    return cost


def _tour(cost):
    """Cheapest cyclic order found by nearest-neighbour from every start."""
    n = len(cost)
    if n == 1:
        return [0]
    best, best_c = None, np.inf
    for s in range(n):
        seen = np.zeros(n, bool)
        seen[s] = True
        order, total = [s], 0.0
        for _ in range(n - 1):
            row = np.where(seen, np.inf, cost[order[-1]])
            j = int(np.argmin(row))
            total += row[j]
            seen[j] = True
            order.append(j)
        total += cost[order[-1], s]
        if total < best_c:
            best, best_c = order, total
    return best


def _sequence(grains, n_min, n_max, spc, xf):
    """Grain order for the loop: the closest grains, as many as fit (or every grain, repeated to the
    minimum length), in the cyclic order with the smoothest crossfades."""
    if len(grains) >= n_min:
        n = min(n_max, len(grains))
        chosen = np.argsort([g.cand.dev for g in grains], kind="stable")[:n]
        return [int(chosen[i]) for i in _tour(_join_costs([grains[i] for i in chosen], spc, xf))]
    tour = _tour(_join_costs(grains, spc, xf))
    return tour * int(np.ceil(n_min / len(grains)))


def _overlap_add(grains, seq, spc, xf):
    buf = np.zeros(len(seq) * spc)
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(2 * xf) + 0.5) / (2 * xf))
    win = np.concatenate([ramp, np.ones(spc - 2 * xf), ramp[::-1]])
    for j, gi in enumerate(seq):
        idx = (j * spc - xf + np.arange(spc + 2 * xf)) % len(buf)
        np.add.at(buf, idx, grains[gi].audio * win)
    return buf


def build_loop(clips, target_rpm, load, hints, cfg):
    sr = int(clips[0]["sr"])
    target = float(target_rpm)
    period = 120.0 * sr / target
    spc = int(np.ceil(period))
    cyl = int(hints.get("cylinders", 4))
    n_min = int(np.ceil(cfg["min_s"] * target / 120.0))
    n_max = int(np.floor(cfg["max_s"] * target / 120.0))
    xf = max(8, int(XFADE * spc))
    max_shift = max(8, spc // (2 * cyl))

    segments = [s for ci, c in enumerate(clips) for s in _segments(ci, c)]
    pool = _pool(segments, target, load, 2.0 + XFADE)
    if not any(_reaches(c, CORE_REACH) for c in pool):
        return None
    cands = _choose_reach(pool, margin=1)
    runs = _runs(cands)
    warps, template = _track_warps(cands, runs, _run_cycles(clips, cands, runs, spc, max_shift), spc, max_shift, cyl)
    cut = _quiet_point(template, spc)
    template = np.roll(template, -cut)
    tuned = [_retune(c, rate, spc) for c, (_, rate) in zip(cands, warps)]
    chosen = {id(c) for c in _choose_reach(tuned)} or {id(c) for c in tuned}
    cands, warps = zip(*[(c, (lag + cut, rate)) for c, (lag, rate) in zip(tuned, warps) if id(c) in chosen])
    audio = _render(clips, [(c, _cycle_theta(c, spc, xf, *w)) for c, w in zip(cands, warps)])
    warps = [(lag + d, rate) for (lag, rate), d in zip(warps, _residual_lags(audio, template, spc, xf, max_shift))]
    audio = _render(clips, [(c, _cycle_theta(c, spc, xf, *w)) for c, w in zip(cands, warps)])
    grains = _match_levels([Grain(c, a) for c, a in zip(cands, audio)], spc, xf)
    seq = _sequence(grains, n_min, n_max, spc, xf)
    n_cycles = len(seq)
    audio = signal.resample(_overlap_add(grains, seq, spc, xf), int(round(n_cycles * period)))
    return {"audio": audio.astype(np.float32), "sr": sr, "n_cycles": n_cycles,
            "meta": {"grains": len(grains), "distinct_grains": len(set(seq)),
                     "rpm_spread": float(np.sqrt(np.mean([g.cand.dev ** 2 for g in grains])))}}
