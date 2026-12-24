"""Loop builder: splice crank-angle-resampled source material into a seamless constant-RPM loop.

The RPM track of every clip is integrated to crank phase and, near the target RPM, corrected cycle by
cycle against the signal itself. Stretches near the target are then read on a uniform crank-angle
grid, so their pitch is exactly the target's, and aligned to a common engine-cycle phase by
cross-correlation. Two planners turn the aligned stretches into a phase-continuous chain holding a
whole number of engine cycles:

* steady material (idle, holds) long enough to stand on its own is chained as whole runs;
* otherwise the cycle is cut into slots and every slot of every loop cycle is filled with a grain
  near the target RPM, rotating through the best grains of all passes along a slow deviation
  triangle, with the first-order effect of each grain's RPM deviation regressed out.

Junctions, including the wrap, get a short correlation-aware crossfade.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal

REACH = 0.06                  # |ln(rpm/target)| matching material must reach for the job to be buildable
STEADY_TOLERANCE = 0.03       # deviation a run may wander within and still be looped as it is
STEADY_RUN_S = 0.5            # shortest run that may be looped on its own
STEADY_SLACK = 1.5            # a longer run wins while its unevenness stays within this factor of the best
STEADY_RATE = 0.08            # |d ln(rpm)/dt| per second below which the engine counts as held
SLOPE_SPAN_S = 0.05
SMOOTH_SPAN_S = 0.3           # span over which the frame jitter of an RPM track averages out
STEADY_KINDS = ("idle", "hold", "pull", "coast")   # clips that sit at an RPM: what their track does within SMOOTH_SPAN_S is jitter
GRAIN_TOLERANCE = 0.02        # deviation up to which a grain is as good as any other
GRAIN_REACH = 0.24            # deviation beyond which material is never used
FIT_TOLERANCE = 0.06          # deviation range over which the RPM sensitivity of the waveform is fitted
FIT_SAMPLES = 8               # the sensitivity keeps harmonics with at least this many samples per period
MIN_FIT_CYCLES = 6
MIN_ROTATION = 8              # grains per slot to rotate through; short of that, GRAIN_TOLERANCE counts from the best
AGAIN = 0.5                   # unlikeness equivalent of having played a cycle once more than the others
STRAY = 0.3                   # and of the draw that keeps two rounds through the same cycles apart
POP_HZ, POP_DB = 300.0, 5.0   # a cycle whose peak above that frequency stands that far over the usual one holds a pop;
TICK_HZ, TICK_DB = 2000.0, 8.0          # one whose treble peaks that much further out of its own hiss than usual, a tick
BODY_HZ = 125.0               # level steps are heard above this
HUM_SHARE = 0.2               # what counts of the hum below it when grains are levelled: some, or gusts above make it pump
VARIETY_REACH = 0.12          # cost beyond that of the best grain accepted for the sake of cfg["variety_s"]
DIRECTION_PENALTY = 0.08      # deviation equivalent of using material of the other load direction
VARIETY_DIRECTION_PENALTY = 0.14          # the same where a loop strings many cycles: throttles that take turns are heard as pumping
LEVEL_CYCLES = 3              # cycles over which a grain's level is measured
LEVEL_PENALTY = 0.005         # deviation equivalent of each dB between a grain and the source level
SLOT_PENALTY = 0.02           # deviation equivalent of one more junction per cycle
MIN_SLOT_S = 0.006
GRID_S = 0.001
CROSSFADE_S = 0.004
MIN_SEGMENT_CYCLES = 0.1
ALIGN_CYCLES = 6
MAX_SLIP = 0.04               # largest phase drift per cycle followed; below half a firing interval of a V12
SLIP_MEMORY = 0.5             # weight of the newest cycle in the running cycle average
FOLLOW_PASSES = 2             # the second pass measures cycles the first has already straightened
FOLLOW_BLOCK = 1 << 18        # samples of a long run read at a time; bounds the memory, not the result
MAX_GAIN_DB = 9.0
SWELL_HZ = (150.0, 500.0, 2000.0)        # bands in which a spliced loop is kept from rising and falling,
SWELL_S = 0.4                 # as heard over this long, at least three engine cycles;
SWELL_KEPT = 0.3              # this share of it stays, as no engine is quite even
OVERSAMPLE = 8
FIR_TAPS_PER_PHASE = 16


class _Track:
    """One clip with its RPM track on a fine grid: crank phase (cycles) and ln(rpm/target)."""

    def __init__(self, clip: dict, target_rpm: float, load: str, cycle_revs: float = 2.0):
        self.y = np.asarray(clip["y"], np.float64)
        self.sr = int(clip["sr"])
        self.id = clip.get("id")
        self.grid, rpm_g, self.valid = _on_grid(clip["times"], clip["rpm"], len(self.y) / self.sr)
        self.matches = self.valid
        self.phase = np.arange(len(self.grid), dtype=float)
        self.dev = np.full(len(self.grid), np.inf)
        self._energy = {}
        if rpm_g is not None:
            self.phase = np.concatenate([[0.0], np.cumsum(rpm_g[1:] + rpm_g[:-1]) * (GRID_S / (120.0 * cycle_revs))])
            self.dev = np.log(rpm_g / target_rpm)
            self.matches = self.valid & _direction_mask(self.dev, load, clip.get("kind"))
            source, kept = (clip["y"], clip["times"], clip["rpm"]), clip.get("followed")   # on and off at one RPM share it
            if kept and kept[0] == (target_rpm, cycle_revs, self.sr) and all(a is b for a, b in zip(kept[2], source)):
                self.phase, self.dev, self._energy = kept[1]
            else:
                for _ in range(FOLLOW_PASSES):
                    self._follow_signal(int(round(60.0 * cycle_revs / target_rpm * self.sr)))
                clip["followed"] = ((target_rpm, cycle_revs, self.sr), (self.phase, self.dev, self._energy), source)
            if clip.get("kind") not in STEADY_KINDS:
                self.matches = self.valid & _direction_mask(self.dev, load, clip.get("kind"))

    def _follow_signal(self, per_cycle: int) -> None:
        """Correct the crank phase against the signal wherever the clip is within reach of the target.

        An RPM track is good to a per cent or so, which integrates to a drift of a hundredth of a cycle
        per cycle. Every cycle is cross-correlated with a running average of the cycles before it; the
        lag found is taken out of the phase, and its slope out of the deviation.
        """
        orders = np.arange(per_cycle // 2 + 1)
        search = np.arange(-int(MAX_SLIP * per_cycle), int(MAX_SLIP * per_cycle) + 1)
        block = max(FOLLOW_BLOCK // per_cycle, 1) * per_cycle
        for r0, r1 in _runs(self.valid & (np.abs(self.dev) <= GRAIN_REACH)):
            start, n = self.phase[r0], int(self.phase[r1 - 1] - self.phase[r0])
            if n < 2:
                continue
            cuts = [*range(0, n * per_cycle, block), n * per_cycle]
            stride = max(self.stride(start + np.arange(i0, min(i1 + 1, cuts[-1])) / per_cycle)
                         for i0, i1 in zip(cuts, cuts[1:]))
            average, lags = None, []
            for i0, i1 in zip(cuts, cuts[1:]):
                rows = self.read(start + np.arange(i0, i1) / per_cycle, stride).reshape(-1, per_cycle)
                for spectrum in np.fft.rfft(rows, axis=1):
                    if average is None:
                        average, lags = spectrum, [0.0]
                        continue
                    xc = np.fft.irfft(spectrum * np.conj(average), per_cycle)
                    j = int(round(lags[-1] * per_cycle)) + search
                    j = int(j[np.argmax(xc[j % per_cycle])])
                    y0, y1, y2 = xc[(j - 1) % per_cycle], xc[j % per_cycle], xc[(j + 1) % per_cycle]
                    if y1 <= 0.0:
                        lags.append(lags[-1])
                        continue
                    peak = float(np.clip(0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 - 1e-30), -0.5, 0.5))
                    lags.append((j + peak) / per_cycle)
                    aligned = spectrum * np.exp(2j * np.pi * orders * lags[-1])
                    average = (1 - SLIP_MEMORY) * average + SLIP_MEMORY * aligned
            shift = np.interp(self.phase[r0:r1], start + 0.5 + np.arange(n), lags)
            self.dev[r0:r1] += np.log1p(-np.gradient(shift, self.phase[r0:r1]))
            self.phase[r0:r1] -= shift
            self.phase[r1:] -= shift[-1]

    def time_at(self, phase):
        return np.interp(phase, self.phase, self.grid)

    def dev_at(self, phase):
        return np.interp(phase, self.phase, self.dev)

    def rms(self, phase0: float, phase1: float, above: float = 0.0, hum: float = 0.0) -> float:
        """Level between two phases, of what lies above a frequency and a share `hum` of what lies below."""
        key = (above, hum)
        if key not in self._energy:
            y = signal.sosfiltfilt(signal.butter(2, above, "high", fs=self.sr, output="sos"), self.y) if above else self.y
            self._energy[key] = np.concatenate([[0.0], np.cumsum(((1.0 - hum) * y + hum * self.y) ** 2)])
        i0, i1 = (int(round(float(self.time_at(p)) * self.sr)) for p in (phase0, phase1))
        return float(np.sqrt((self._energy[key][i1] - self._energy[key][i0]) / max(i1 - i0, 1)))

    def stride(self, phase: np.ndarray) -> float:
        """Largest step, in clip samples, between successive crank phases."""
        pos = self.time_at(phase) * self.sr
        return float(np.max(np.diff(pos))) if len(pos) > 1 else 1.0

    def read(self, phase: np.ndarray, stride: float | None = None) -> np.ndarray:
        """Band-limited samples of the clip at the given crank phases (cycles), which may be part of a longer read."""
        pos = self.time_at(phase) * self.sr
        pad = FIR_TAPS_PER_PHASE + 2
        lo = int(np.floor(pos.min())) - pad
        hi = int(np.ceil(pos.max())) + pad + 1
        excerpt = np.zeros(hi - lo)
        s0, s1 = max(lo, 0), min(hi, len(self.y))
        excerpt[s0 - lo:s1 - lo] = self.y[s0:s1]
        ratio = self.stride(phase) if stride is None else stride
        fir = signal.firwin(2 * FIR_TAPS_PER_PHASE * OVERSAMPLE + 1, min(1.0, 1.0 / ratio) / OVERSAMPLE,
                            window=("kaiser", 10.0))
        dense = signal.resample_poly(excerpt, OVERSAMPLE, 1, window=fir)
        return _lagrange4(dense, (pos - lo) * OVERSAMPLE)


def _on_grid(times, rpm, duration: float) -> tuple:
    """(grid times, RPM on the grid or None when the track is empty, grid points between two known frames)."""
    times, rpm = np.asarray(times, float), np.asarray(rpm, float)
    known = np.isfinite(rpm) & (rpm > 0)
    grid = np.arange(0.0, duration, GRID_S)
    if known.sum() < 2:
        return grid, None, np.zeros(len(grid), bool)
    valid = np.interp(grid, times, known.astype(float), left=0.0, right=0.0) > 0.999
    return grid, np.interp(grid, times[known], rpm[known]), valid


def load_matches(times, rpm, load: str, kind: str | None = None, duration: float | None = None) -> np.ndarray:
    """Per frame of an RPM track: whether the builder takes it as material for `load`, as far as the track tells.

    Outside STEADY_KINDS the builder reads the trend again off the deviation it has corrected against the
    signal, so there it can differ from this by the frames the signal does not bear out.
    """
    times, rpm = np.asarray(times, float), np.asarray(rpm, float)
    grid, rpm_g, valid = _on_grid(times, rpm, float(times[-1]) + GRID_S if duration is None else duration)
    if rpm_g is None or not len(grid):
        return np.zeros(len(rpm), bool)
    on_grid = valid & _direction_mask(np.log(rpm_g), load, kind)
    return np.isfinite(rpm) & (rpm > 0) & on_grid[np.clip(np.rint(times / GRID_S).astype(int), 0, len(grid) - 1)]


def _lagrange4(x: np.ndarray, pos: np.ndarray) -> np.ndarray:
    i = np.floor(pos).astype(np.int64)
    f = pos - i
    return (-f * (f - 1) * (f - 2) / 6 * x[i - 1] + (f + 1) * (f - 1) * (f - 2) / 2 * x[i]
            - (f + 1) * f * (f - 2) / 2 * x[i + 1] + (f + 1) * f * (f - 1) / 6 * x[i + 2])


def _slopes(x: np.ndarray, span_s: float) -> np.ndarray:
    """Rate of change into and out of every grid point over a span."""
    span = int(round(span_s / GRID_S))
    padded = np.pad(x, span, mode="edge")
    return np.array([x - padded[:-2 * span], padded[2 * span:] - x]) / span_s


def _direction_mask(dev: np.ndarray, load: str, kind: str | None) -> np.ndarray:
    """Grid points whose RPM trend suits the load: rising or held for "on", clearly falling for "off".

    The trend is the rate into and out of a point over SLOPE_SPAN_S, which places the turning points of
    a blip; a point where the two disagree is neither. An idle or hold clip (STEADY_KINDS) is steady by
    its label, and the jitter of its track is larger than what the engine does in that time. There a
    point takes the trend of the longest span, halving from SMOOTH_SPAN_S, over which a running median
    of the track goes the same way into and out of it; it is held wherever that trend is not a fall,
    and falls only where the longest span says so and no shorter one sees the track climb through it
    (a swing faster than the longest span can follow). A pull is open and a coast closed throttle over its whole length.
    """
    if load not in ("on", "off"):
        return np.ones(len(dev), bool)
    if kind in ("pull", "coast"):      # the label says where the throttle is, whatever the RPM does
        return np.full(len(dev), load == ("on" if kind == "pull" else "off"))
    rate = _slopes(dev, SLOPE_SPAN_S)
    if kind not in STEADY_KINDS:
        return rate.min(axis=0) > -STEADY_RATE if load == "on" else rate.max(axis=0) < -STEADY_RATE
    climbs = np.zeros(len(dev), bool)
    for span in (SMOOTH_SPAN_S / 2 ** k for k in range(int(np.log2(SMOOTH_SPAN_S / SLOPE_SPAN_S)), -1, -1)):
        slow = _slopes(ndimage.median_filter(dev, 2 * int(round(0.5 * span / GRID_S)) + 1, mode="nearest"), span)
        rate = np.where((slow.min(axis=0) > -STEADY_RATE) | (slow.max(axis=0) < -STEADY_RATE), slow, rate)
        climbs |= slow.min(axis=0) > STEADY_RATE
    return (slow.max(axis=0) < -STEADY_RATE) & ~climbs if load == "off" else rate.max(axis=0) >= -STEADY_RATE


@dataclass
class _Window:
    """A stretch [a, b] of one clip in crank phase, extendable to [lo, hi].

    `offset` maps clip phase to the cycle phase shared by all windows; `centre` is where the stretch
    comes closest to the target RPM.
    """
    track: _Track
    a: float
    b: float
    lo: float
    hi: float
    centre: float
    matches: bool = True
    offset: float = 0.0
    gain: float = 1.0
    uses: int = 0

    @property
    def length(self) -> float:
        return self.b - self.a


@dataclass
class _Segment:
    """Aligned phases [v0, v1] of a window, played in the loop at a gain."""
    win: _Window
    v0: float
    v1: float
    gain: float = 1.0

    @property
    def length(self) -> float:
        return self.v1 - self.v0


def _runs(mask: np.ndarray):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return edges.reshape(-1, 2)


def _windows(tracks: list[_Track], tol: float, guard: float, matches: bool = True) -> list[_Window]:
    """Maximal runs within `tol` of the target whose load direction does (or does not) match."""
    out = []
    for tr in tracks:
        if not tr.valid.any():
            continue
        v0, v1 = (tr.phase[i] for i in np.flatnonzero(tr.valid)[[0, -1]])
        for r0, r1 in _runs(tr.valid & (tr.matches == matches)):
            lo, hi = max(tr.phase[r0], v0 + guard), min(tr.phase[r1 - 1], v1 - guard)
            for i0, i1 in _runs(np.abs(tr.dev[r0:r1]) <= tol):
                a, b = max(tr.phase[r0 + i0], lo), min(tr.phase[r0 + i1 - 1], hi)
                if b - a >= MIN_SEGMENT_CYCLES:
                    centre = tr.phase[r0 + i0 + int(np.argmin(np.abs(tr.dev[r0 + i0:r0 + i1])))]
                    out.append(_Window(tr, a, b, lo, hi, float(np.clip(centre, a, b)), matches))
    return out


def _steadiest(win: _Window, cycles: int):
    """The `cycles` whole cycles of a window with the most even level and RPM whose end goes on at the level of their start,
    and their unevenness."""
    n = int(win.length)
    edges = win.a + 0.5 * (win.length - n) + np.arange(n + 1)
    level = np.array([20 * np.log10(win.track.rms(p, p + 1) + 1e-12) for p in edges[:-1]])
    dev = np.abs(win.track.dev_at(edges[:-1] + 0.5))
    body, m = np.array([20 * np.log10(win.track.rms(p, p + 1, BODY_HZ) + 1e-12) for p in edges[:-1]]), max(1, min(4, cycles // 2))
    cost = [np.std(level[k:k + cycles]) * (1.0 + np.mean(dev[k:k + cycles]) / STEADY_TOLERANCE)
            + 0.5 * abs(np.mean(body[k:k + m]) - np.mean(body[k + cycles - m:k + cycles])) for k in range(n - cycles + 1)]
    ear = np.array([win.track.rms(p, p + 1, BODY_HZ) ** 2 for p in edges[:-1]])
    span = max(1, int(round(0.6 * n / float(win.track.time_at(edges[-1]) - win.track.time_at(edges[0])))))
    w = np.hanning(span + 2)[1:-1]
    def swell(x):
        kernel = np.zeros(len(x)); kernel[:min(span, len(x))] = w[:len(x)]
        return np.ptp(10 * np.log10(np.maximum(np.fft.irfft(np.fft.rfft(x) * np.fft.rfft(kernel), len(x)), 1e-20)))
    cost = [c + 0.5 * swell(ear[k:k + cycles]) for k, c in enumerate(cost)]
    k = int(np.argmin(cost))
    a, b = edges[k], edges[k + cycles]
    return float(cost[k]), _Window(win.track, a, b, win.lo, win.hi, 0.5 * (a + b))


def _steady_runs(tracks: list[_Track], guard: float, n_min: int, n_max: int, cycle_s: float) -> list[_Window]:
    """Runs that can be looped as they are: the single best one when it fills a loop, else all of them."""
    runs = [w for w in _windows(tracks, STEADY_TOLERANCE, guard) if w.length * cycle_s >= STEADY_RUN_S]
    full = [_steadiest(w, n) for w in runs for n in {min(n_max, int(w.length)), n_min} if n_min <= n <= w.length]
    if not full:
        return [_steadiest(w, int(w.length))[1] for w in runs]
    limit = STEADY_SLACK * min(cost for cost, _ in full)
    return [max((c for c in full if c[0] <= limit), key=lambda c: (c[1].length, -c[0]))[1]]


def _set_gains(windows: list[_Window]) -> None:
    """Bring every window to the length-weighted mean level of all of them."""
    for w in windows:
        w.gain = w.track.rms(w.a, w.b, BODY_HZ, HUM_SHARE)
    level = np.sqrt(sum(w.length * w.gain ** 2 for w in windows) / sum(w.length for w in windows))
    limit = 10 ** (MAX_GAIN_DB / 20)
    for w in windows:
        w.gain = float(np.clip(level / (w.gain + 1e-12), 1 / limit, limit))


def _source_level(tracks: list[_Track], guard: float, reach: float = REACH, *band: float) -> float:
    """Duration-weighted RMS of all material within reach of the target that matches the load."""
    energy = duration = 0.0
    for w in _windows(tracks, reach, guard):
        seconds = float(w.track.time_at(w.b) - w.track.time_at(w.a))
        energy += seconds * w.track.rms(w.a, w.b, *band) ** 2
        duration += seconds
    return float(np.sqrt(energy / duration)) if duration else 0.0


def _level_gain(win: _Window, phase: float, level: float) -> float:
    """Gain that brings the few cycles of a window around a clip phase to the source level."""
    start = float(np.clip(phase - 0.5 * LEVEL_CYCLES, win.a, max(win.a, win.b - LEVEL_CYCLES)))
    return level / (win.track.rms(start, min(start + LEVEL_CYCLES, win.b), BODY_HZ, HUM_SHARE) + 1e-12)


def _align(windows: list[_Window], per_cycle: int) -> np.ndarray:
    """Set each window's offset so all share one engine-cycle phase; returns the mean aligned cycle."""
    template = None
    for w in sorted(windows, key=lambda w: (not w.matches, -w.length)):
        tr = w.track
        v0, v1 = (tr.phase[i] for i in np.flatnonzero(tr.valid)[[0, -1]])
        k = int(np.clip(np.floor(w.length), 1, ALIGN_CYCLES))
        start = float(np.clip(w.centre - k / 2, max(v0, min(w.a, w.b - k)), max(v0, min(v1, max(w.b, w.a + k)) - k)))
        x = tr.read(start + np.arange(k * per_cycle) / per_cycle).reshape(k, per_cycle).mean(axis=0)
        x -= x.mean()
        if template is None:
            template, w.offset = x * k, start
            continue
        xc = np.fft.irfft(np.fft.rfft(x) * np.conj(np.fft.rfft(template)), per_cycle)
        j = int(np.argmax(xc))
        y0, y1, y2 = xc[j - 1], xc[j], xc[(j + 1) % per_cycle]
        w.offset = start + (j + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 - 1e-30)) / per_cycle
        template += np.roll(x, -j) * k
    return template


def _excess(win: _Window, v: float, tol: float) -> float:
    """How far beyond the tolerance (or outside its run) the window is at aligned phase v."""
    u = v + win.offset
    if u < win.lo or u > win.hi:
        return np.inf
    return max(0.0, abs(float(win.track.dev_at(u))) - tol)


def _join(prev: _Segment, nxt: _Window, tol: float):
    """Cheapest way to make `nxt` start at the cycle phase where `prev` ends.

    Returns (cost, new end of prev, start in nxt). The phase gap is either filled by extending both
    sides beyond their windows or removed by trimming one cycle minus the gap off them.
    """
    a = nxt.a - nxt.offset
    gap = (a - prev.v1) % 1.0
    best = (np.inf, prev.v1, a)
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        end, start = prev.v1 + share * gap, a - (1 - share) * gap
        cost = max(_excess(prev.win, end, tol), _excess(nxt, start, tol))
        if cost < best[0]:
            best = (cost, end, start)
        end, start = prev.v1 - share * (1 - gap), a + (1 - share) * (1 - gap)
        if end - prev.v0 >= MIN_SEGMENT_CYCLES and nxt.b - nxt.offset - start >= MIN_SEGMENT_CYCLES:
            cost = tol * (1 - gap) / (prev.length + nxt.length)
            if cost < best[0]:
                best = (cost, end, start)
    return best


def _chain_runs(windows: list[_Window], n_min: int, n_max: int, tol: float) -> list[_Segment] | None:
    """Greedy phase-continuous chain of whole windows; as long as the longest allows, n_min..n_max cycles."""
    first = max(windows, key=lambda w: w.length)
    goal = float(np.clip(first.length, n_min, n_max))
    first.uses = 1
    chain = [_Segment(first, first.a - first.offset, first.b - first.offset, first.gain)]
    for _ in range(64 * n_max):
        total = sum(s.length for s in chain)
        if total >= goal - 1e-6:
            cost, end, start = _join(chain[-1], chain[0].win, tol)
            closed = total + (end - chain[-1].v1) + (chain[0].v0 - start)
            if np.isfinite(cost) and round(closed) >= n_min:
                chain[-1].v1 = end
                chain[0].v0 = start
                if min(s.length for s in chain) >= MIN_SEGMENT_CYCLES:
                    return _fit(chain, n_max)
                return None
        options = []
        for w in windows:
            cost, end, start = _join(chain[-1], w, tol)
            options.append((cost + tol * (w.uses + 4.0 * (w is chain[-1].win)), end, start, w))
        cost, end, start, w = min(options, key=lambda o: o[0])
        if not np.isfinite(cost):
            return None
        chain[-1].v1 = end
        chain.append(_Segment(w, start, min(w.b - w.offset, start + max(n_max - total, 1.0)), w.gain))
        w.uses += 1
    return None


def _fit(chain: list[_Segment], n_max: int) -> list[_Segment] | None:
    """Drop whole cycles from the longest segments until the chain fits the longest allowed loop."""
    extra = int(round(sum(s.length for s in chain))) - n_max
    while extra > 0:
        longest = max(chain, key=lambda s: s.length)
        cut = min(extra, int(longest.length - MIN_SEGMENT_CYCLES))
        if cut < 1:
            return None
        longest.v1 -= cut
        extra -= cut
    return chain


def _quiet_cut(template: np.ndarray, slots: int, sr: int) -> float:
    """Cycle phase at which `slots` evenly spaced junctions meet the least signal energy."""
    n = len(template)
    width = max(int(CROSSFADE_S * sr), 1)
    kernel = np.zeros(n)
    kernel[:min(width, n)] = 1.0
    energy = np.fft.irfft(np.fft.rfft(template ** 2) * np.conj(np.fft.rfft(np.roll(kernel, -width // 2))), n)
    span = n // slots
    cost = sum(np.roll(energy, -round(s * n / slots))[:span] for s in range(slots))
    return float(np.argmin(cost)) / n


def _slot_grains(passes: list[_Window], slots: int, cut: float, level: float, wanted: int = 0):
    """Per slot of the cycle: the grains to rotate through, sorted by deviation, and their mean cost.

    A grain costs its largest RPM deviation, plus penalties for the wrong load direction and for a
    level away from the source level; it is played at the gain that brings its neighbourhood to that level.
    Where fewer than MIN_ROTATION grains cost less than GRAIN_TOLERANCE, all within that of the cheapest are kept;
    where that leaves fewer than `wanted`, further ones of the right load up to VARIETY_REACH above the cheapest.
    """
    chosen, costs = [], []
    for s in range(slots):
        found = []
        for w in passes:
            first = np.ceil(w.a - w.offset - cut - s / slots)
            last = np.floor(w.b - w.offset - cut - (s + 1) / slots)
            for c in np.arange(first, last + 1):
                v0 = c + cut + s / slots
                u = v0 + w.offset + np.array([0.0, 0.5, 1.0]) / slots
                dev = w.track.dev_at(u)
                gain = _level_gain(w, u[1], level)
                cost = (float(np.max(np.abs(dev))) + (0.0 if w.matches else VARIETY_DIRECTION_PENALTY if wanted else DIRECTION_PENALTY)
                        + LEVEL_PENALTY * abs(20 * np.log10(gain)))
                found.append((cost, float(dev[1]), v0, w, gain))
        if not found:
            return None, np.inf
        found.sort(key=lambda g: g[0])
        good = sum(g[0] <= GRAIN_TOLERANCE for g in found)
        if good < MIN_ROTATION:
            good = max(MIN_ROTATION, sum(g[0] <= found[0][0] + GRAIN_TOLERANCE for g in found))
        more = [g for g in found[good:] if g[3].matches and g[0] <= found[0][0] + VARIETY_REACH and abs(20 * np.log10(g[4])) <= MAX_GAIN_DB]
        found = found[:good] + more[:max(wanted - good, 0)]
        chosen.append(sorted(found, key=lambda g: g[1]))
        costs.append(np.mean([g[0] for g in found]))
    return chosen, float(np.mean(costs))


def _without_pops(grains: list, n: int, sr: int) -> list:
    """The grains (whole cycles) without those that hold a pop: once in a recording it is life, coming round it is a tick."""
    at = np.arange(-int(CROSSFADE_S * sr), n + int(CROSSFADE_S * sr)) / n            # with what the crossfades take from either side
    cycles = np.array([g[4] * g[3].track.read(g[2] + g[3].offset + at) for g in grains])
    above = lambda hz: signal.sosfiltfilt(signal.butter(4, hz, "high", fs=sr, output="sos"), cycles, axis=1)
    top = np.abs(above(POP_HZ)).max(1)
    hiss = ndimage.uniform_filter1d(above(TICK_HZ) ** 2, max(int(0.002 * sr), 1), axis=1)
    out = 10 * np.log10((hiss.max(1) + 1e-18) / (np.median(hiss, 1) + 1e-18))
    fine = (top <= np.median(top) * 10 ** (POP_DB / 20)) & (out <= np.median(out) + TICK_DB)
    calm = [g for g, ok in zip(grains, fine) if ok]
    return calm if len(calm) >= 3 else grains


def _chain_texture(passes: list[_Window], template: np.ndarray, level: float, n_min: int, n_max: int, sr: int, variety_s: float):
    """Whole cycles in the order of a video texture (Schoedl et al., 2000): each is followed by the one most like its own
    successor in the recording, among those played least so far. Neighbours stay together where they can, the engine
    wanders from cycle to cycle as it did, joins fall between cycles that are alike, and nothing comes round in the same
    order: a short pattern that repeats is heard as a machine."""
    n = len(template)
    wanted = int(np.ceil(variety_s * sr / n))
    chosen, _ = _slot_grains(passes, 1, _quiet_cut(template, 1, sr), level, 2 * wanted)               # some to spare for those with a pop
    if chosen is None or len(chosen[0]) < 3:
        return None
    grains, turn = sorted(_without_pops(chosen[0], n, sr), key=lambda g: g[0]), np.arange(n) / n
    grains = grains[:max(wanted, MIN_ROTATION, sum(g[0] <= GRAIN_TOLERANCE for g in grains))]
    unit = lambda x: (x - x.mean()) / (np.linalg.norm(x - x.mean()) + 1e-30)
    own = np.array([unit(w.track.read(v0 + w.offset + turn)) for _, _, v0, w, _ in grains])
    after = np.array([unit(w.track.read(v0 + 1.0 + w.offset + turn)) if v0 + 2.0 + w.offset <= w.b else x
                      for x, (_, _, v0, w, _) in zip(own, grains)])
    unlike = 1.0 - after @ own.T
    np.fill_diagonal(unlike, np.inf)
    rng, used = np.random.default_rng(len(grains)), np.zeros(len(grains))
    order = [int(np.argmin([g[0] for g in grains]))]
    while len(order) < n_max:
        used[order[-1]] += 1
        order.append(int(np.argmin(unlike[order[-1]] + AGAIN * (used - used.min()) + STRAY * rng.random(len(grains)))))
    n_cycles = min(range(n_min, n_max + 1), key=lambda k: (unlike[order[k - 1], order[0]], -k))
    limit = 10 ** (MAX_GAIN_DB / 20)
    return [_Segment(grains[k][3], grains[k][2], grains[k][2] + 1.0, float(np.clip(grains[k][4], 1 / limit, limit))) for k in order[:n_cycles]]


def _chain_grains(passes: list[_Window], template: np.ndarray, level: float, n_min: int, n_max: int, sr: int):
    """Fill every slot of every loop cycle with a grain, visiting each slot's grains along a triangle."""
    cycle_s = len(template) / sr
    best = None
    for slots in range(1, max(1, int(cycle_s / MIN_SLOT_S)) + 1):
        cut = _quiet_cut(template, slots, sr)
        chosen, cost = _slot_grains(passes, slots, cut, level)
        cost += SLOT_PENALTY * (slots - 1)
        if chosen is not None and (best is None or cost < best[0]):
            best = (cost, slots, chosen)
    if best is None:
        return None, 0
    _, slots, chosen = best
    period = min(max(len(c) for c in chosen), n_max)
    n_cycles = min(period * int(np.ceil(n_min / period)), n_max)
    triangle = np.concatenate([np.arange(0, period, 2), np.arange(period - 1 - period % 2, 0, -2)])
    limit = 10 ** (MAX_GAIN_DB / 20)
    chain = []
    for i in range(n_cycles):
        q = triangle[i % period] / max(period - 1, 1)
        for s in range(slots):
            _, _, v0, w, gain = chosen[s][int(round(q * (len(chosen[s]) - 1)))]
            chain.append(_Segment(w, v0, v0 + 1.0 / slots, float(np.clip(gain, 1 / limit, limit))))
    return chain, slots


def _even_out(y: np.ndarray, sr: int, per_cycle: int) -> np.ndarray:
    """Take most of the slow rise and fall out of a loop spliced from recordings of different tone, which one gain for each
    part cannot do. Filters and gains wrap round, so the loop stays seamless."""
    n, width = len(y), max(int(SWELL_S * sr), 3 * per_cycle)
    if n < 2 * width:
        return y
    kernel = np.roll(np.pad(np.hanning(width) / np.hanning(width).sum(), (0, n - width)), -(width // 2))
    spec, smooth, f = np.fft.rfft(y), np.fft.rfft(kernel), np.maximum(np.fft.rfftfreq(n, 1 / sr), 1e-3)
    out, below = np.zeros(n), np.zeros(len(f))
    for edge in (*SWELL_HZ, 1e9):
        upto = 0.5 - 0.5 * np.sin(np.pi * np.clip(np.log2(f / edge), -0.5, 0.5))
        band, below = np.fft.irfft(spec * (upto - below), n), upto
        power = np.fft.irfft(np.fft.rfft(band ** 2) * smooth, n)
        db = 10 * np.log10(np.maximum(power / max(np.mean(band ** 2), 1e-30), 1e-6))
        out += band * 10 ** (np.clip(-(1 - SWELL_KEPT) * db, -MAX_GAIN_DB, MAX_GAIN_DB) / 20)
    return out


def _sensitivity(passes: list[_Window], per_cycle: int, level: float) -> np.ndarray:
    """Change of the levelled cycle waveform per unit ln(rpm), regressed at every cycle phase.

    Harmonics ride up and down the fixed resonances as RPM moves, so cycles recorded slightly off the
    target differ from the target cycle in a systematic way. Regressing all matching cycles near the
    target on their momentary deviation isolates that part; `_render` subtracts it. The spread of the
    deviations is taken about the target, not about their mean, which shrinks the slope to nothing
    where all the material lies to one side of the target and cannot tell it.
    """
    grid = np.arange(per_cycle) / per_cycle
    rows, devs = [], []
    for w in passes:
        if not w.matches:
            continue
        for c in np.arange(np.floor(w.a - w.offset), np.ceil(w.b - w.offset)):
            u = c + grid + w.offset
            inside = (u >= w.a) & (u <= w.b)
            dev = np.where(inside, w.track.dev_at(u), np.inf)
            if np.sum(np.abs(dev) <= FIT_TOLERANCE) < 2:
                continue
            gain = _level_gain(w, c + 0.5 + w.offset, level)
            rows.append(gain * w.track.read(np.clip(u, w.a, w.b)))
            devs.append(dev)
    if len(rows) < MIN_FIT_CYCLES:
        return np.zeros(per_cycle)
    z, x = np.array(rows), np.array(devs)
    use = np.abs(x) <= FIT_TOLERANCE
    x = np.where(use, x, 0.0)
    n = np.maximum(use.sum(axis=0), 1)
    dx = np.where(use, x - x.sum(axis=0) / n, 0.0)
    dz = np.where(use, z - (z * use).sum(axis=0) / n, 0.0)
    sxx = (x * x).sum(axis=0)
    slope = np.where((n >= MIN_FIT_CYCLES) & (sxx > 0), (dx * dz).sum(axis=0) / np.maximum(sxx, 1e-30), 0.0)
    spectrum = np.fft.rfft(slope)
    spectrum[per_cycle // FIT_SAMPLES + 1:] = 0.0
    return np.fft.irfft(spectrum, per_cycle)


def _render(chain: list[_Segment], n_cycles: int, length: int, sr: int, sensitivity: np.ndarray) -> np.ndarray:
    """Read every segment on the loop's sample grid and crossfade the junctions, including the wrap."""
    per_cycle = length / n_cycles
    count = len(chain)
    starts = np.concatenate([[0.0], np.cumsum([s.length for s in chain])]) * per_cycle
    half = [0.5 * min(CROSSFADE_S * sr, 0.5 * per_cycle * min(chain[k - 1].length, chain[k].length))
            for k in range(count)]
    lo = [int(np.ceil(starts[k] - half[k])) for k in range(count)]
    hi = [int(np.floor(starts[k] + half[k])) for k in range(count)]
    lo.append(lo[0] + length)
    hi.append(hi[0] + length)
    pieces = []
    for k, seg in enumerate(chain):
        idx = np.arange(lo[k], hi[k + 1] + 1)
        aligned = seg.v0 + (idx - starts[k]) / per_cycle
        phase = aligned + seg.win.offset
        slope = np.interp(aligned % 1.0 * len(sensitivity), np.arange(len(sensitivity) + 1),
                          np.append(sensitivity, sensitivity[0]))
        dev = np.clip(seg.win.track.dev_at(phase), -FIT_TOLERANCE, FIT_TOLERANCE)
        pieces.append(seg.gain * seg.win.track.read(phase) - slope * dev)
    out = np.zeros(length)
    for k in range(count):
        idx = np.arange(lo[k], hi[k] + 1)
        a, b = pieces[k - 1][len(pieces[k - 1]) - len(idx):], pieces[k][:len(idx)]
        t = np.clip((idx - (starts[k] - half[k])) / (2 * half[k]), 0.0, 1.0)
        rho = float(np.clip(np.sum(a * b) / (np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-30), 0.0, 1.0))
        out[idx % length] = ((1 - t) * a + t * b) / np.sqrt((1 - t) ** 2 + t ** 2 + 2 * rho * t * (1 - t))
        body = np.arange(hi[k] + 1, lo[k + 1])
        out[body % length] = pieces[k][len(idx):len(idx) + len(body)]
    return out


def _distinct(spans: list) -> float:
    """Cycles covered by (track, from, to) stretches of crank phase; what is played more than once counts once."""
    total, last, end = 0.0, None, 0.0
    for track, a, b in sorted(spans):
        if track != last:
            last, end = track, a
        total += max(b - max(a, end), 0.0)
        end = max(end, b)
    return total


def build_loop(clips: list[dict], target_rpm: float, load: str, hints: dict, cfg: dict) -> dict | None:
    """Seamless loop of whole engine cycles at `target_rpm`, or None when no material is within reach."""
    if not clips:
        return None
    sr = int(clips[0]["sr"])
    cycle_revs = float(hints.get("cycle_revs") or 2.0)
    per_cycle = 60.0 * cycle_revs / target_rpm * sr
    cycle = int(round(per_cycle))
    n_min = int(np.ceil(cfg["min_s"] * sr / per_cycle))
    n_max = int(np.floor(cfg["max_s"] * sr / per_cycle))
    tracks = [_Track(c, target_rpm, load, cycle_revs) for c in clips if int(c["sr"]) == sr]
    guard = 2.0 * CROSSFADE_S * sr / per_cycle
    level = _source_level(tracks, guard, cfg.get("reach", REACH))
    body = _source_level(tracks, guard, cfg.get("reach", REACH), BODY_HZ, HUM_SHARE)
    if n_max < n_min or level <= 0.0:
        return None

    chain, sensitivity, meta = None, np.zeros(cycle), {"planner": "runs"}
    windows = _steady_runs(tracks, guard, n_min, n_max, per_cycle / sr)
    if windows:
        _set_gains(windows)
        _align(windows, cycle)
        chain = _chain_runs(windows, n_min, n_max, STEADY_TOLERANCE)
    if not chain:
        windows = _windows(tracks, GRAIN_REACH, guard) + _windows(tracks, GRAIN_REACH, guard, matches=False)
        template = _align(windows, cycle)
        chain, meta = None, {"planner": "texture"}
        if cfg.get("variety_s"):
            chain = _chain_texture(windows, template, body, n_min, n_max, sr, cfg["variety_s"])
        if not chain:
            chain, slots = _chain_grains(windows, template, body, n_min, n_max, sr)
            meta = {"planner": "grains", "slots": slots}
        sensitivity = _sensitivity(windows, cycle, body)
    if not chain:
        return None
    n_cycles = int(round(sum(s.length for s in chain)))
    audio = _render(chain, n_cycles, int(round(n_cycles * per_cycle)), sr, sensitivity)
    if meta["planner"] != "runs":
        audio = _even_out(audio, sr, cycle)
    audio *= level / (np.sqrt(np.mean(audio ** 2)) + 1e-12)
    ends = [s.win.track.dev_at(np.array([s.v0, s.v1]) + s.win.offset) for s in chain]
    order = {id(t): i for i, t in enumerate(tracks)}
    used = _distinct([(order[id(s.win.track)], s.v0 + s.win.offset, s.v1 + s.win.offset) for s in chain])
    other = round(sum(s.length for s in chain if not s.win.matches) / sum(s.length for s in chain), 9)
    meta.update(segments=len(chain), windows=len({id(s.win) for s in chain}),
                source_seconds=float(used * per_cycle / sr),
                distinct_cycles=int(round(used)), other_direction=float(other),
                max_shift=float(np.expm1(np.max(np.abs(ends)))),
                sources=sorted({str(s.win.track.id) for s in chain if s.win.track.id is not None}))
    return {"audio": audio.astype(np.float32), "sr": sr, "n_cycles": n_cycles, "meta": meta}

