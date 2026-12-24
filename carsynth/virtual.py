"""Recordings of an engine nobody recorded: `carsynth simulate cars/<slug>` renders them from the geometry in virtual.yaml.

Every exhaust valve opening sends a blowdown pulse down its own header pipe. Length and loss of that pipe decide when and
how rounded it reaches the collector; a turbine, a cat-back pipe that rings between its ends, a muffler and the open tips
follow, and swallow more the higher the pitch. No two combustions are alike: a lean one lingers into the next, at idle one
hardly burns now and then, and a free crank hunts after them. The gas they push out is turbulent: that noise is gated by the
pulses and leaves through the same pipes. Tips, muffler skin, engine and air box are separate sources in an open yard, heard by a microphone
and a recorder. The result is written to raw/ as steady clips at known RPM, with a car.yaml that labels them, and then goes
through the same pipeline as a real recording. Deterministic: the same virtual.yaml gives the same files.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from scipy import ndimage, signal

from .manifest import LAYOUTS, ManifestError

SR = 48000
MIC = {"exhaust": (-1.2, 0.35, 0.32), "exterior": (1.0, 4.2, 0.9)}       # metres: forward of the tailpipes, left, up
AT = {"shell": (0.7, 0.1, 0.35), "block": (3.5, 0.0, 0.5), "intake": (3.8, 0.4, 0.85)}          # muffler, engine, air box
WALLS = ((0, -7.5, 0.55), (1, 9.0, 0.5), (1, -13.0, 0.5))                 # an open yard: axis, position, share sent back
BODY = ((0.15, -0.28), (0.29, 0.09), (0.46, 0.17), (0.80, 0.19), (0.93, -0.19), (1.04, 0.25))   # detours along the bumper and floor: metres, share
EVO_DEG = 130.0                                              # the exhaust valve opens this far after top dead centre


@dataclass(frozen=True)
class VirtualEngine:
    name: str
    slug: str
    layout: str
    idle_rpm: float
    redline_rpm: float
    firing_order: tuple
    header_m: dict                    # pipe from each cylinder to the collector
    firing_deg: tuple = ()            # default: even spacing
    header_loss_db_per_m: float = 6.0
    turbo: bool = False
    exhaust_m: float = 3.4            # collector or turbine to tailpipe
    muffler: float = 0.5              # 0 straight pipe .. 1 quiet
    rasp: float = 0.5
    outlets: int = 2                  # tailpipes, side by side
    seed: int = 1
    rpms: tuple = ()
    positions: tuple = ("exhaust",)
    seconds: float = 20.0             # long enough to choose an even stretch from


def read_yaml(path: Path) -> dict:
    """The mapping in a small settings file, its lists checked for numbers and its slug for a plain file name."""
    if not path.exists():
        raise ManifestError(f"no {path.name} in {path.parent}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as err:
        raise ManifestError(f"{path.name} is not valid YAML: {err}") from None
    if not isinstance(raw, dict):
        raise ManifestError(f"{path.name} must hold fields with values")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", str(raw.get("slug", "x"))):
        raise ManifestError(f"{path.name}: slug may hold letters, digits, - and _ only")
    return raw


def numbers(raw: dict, where: str, single: tuple, lists: tuple) -> None:
    good = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)
    for k in single:
        if k in raw and not (good(raw[k]) and raw[k] >= 0):
            raise ManifestError(f"{where}: {k} must be a number, 0 or more")
    for k in lists:
        if k in raw and not (isinstance(raw[k], list) and raw[k] and all(good(v) for v in raw[k])):
            raise ManifestError(f"{where}: {k} must be a list of numbers")


def load(car_dir: Path) -> VirtualEngine:
    raw = read_yaml(Path(car_dir) / "virtual.yaml")
    names = {f.name for f in fields(VirtualEngine)}
    if set(raw) - names:
        raise ManifestError(f"virtual.yaml: unknown {sorted(map(str, set(raw) - names))}; choose from {sorted(names)}")
    lost = {"name", "slug", "layout", "idle_rpm", "redline_rpm", "firing_order", "header_m", "rpms"} - set(raw)
    if lost:
        raise ManifestError(f"virtual.yaml needs {sorted(lost)}")
    numbers(raw, "virtual.yaml", ("idle_rpm", "redline_rpm", "header_loss_db_per_m", "exhaust_m", "muffler", "rasp", "outlets", "seed", "seconds"), ("rpms", "firing_deg"))
    if not isinstance(raw["header_m"], dict) or not isinstance(raw["firing_order"], list) or not all(
            isinstance(v, (int, float)) and 0 < v < 10 for v in raw["header_m"].values()):
        raise ManifestError("virtual.yaml: firing_order is a list of cylinders, header_m gives each its pipe length in metres")
    e = VirtualEngine(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})
    if e.layout.startswith("rotary"):
        raise ManifestError("virtual.yaml: rotary engines cannot be simulated, only four-strokes")
    if e.exhaust_m < 0.5 or e.muffler > 1 or e.rasp > 2 or e.seconds < 3 or e.idle_rpm < 300 or int(e.seed) != e.seed or not 1 <= e.outlets <= 8 or int(e.outlets) != e.outlets:
        raise ManifestError("virtual.yaml: exhaust_m from 0.5, muffler up to 1, rasp up to 2, seconds from 3, idle_rpm from 300, a whole seed, 1 to 8 outlets")
    if len({round(r) for r in e.rpms}) != len(e.rpms):
        raise ManifestError("virtual.yaml: rpms lists the same speed twice")
    if e.layout not in LAYOUTS:
        raise ManifestError(f"virtual.yaml: layout '{e.layout}' not in {sorted(LAYOUTS)}")
    if set(e.header_m) != set(e.firing_order) or len(set(e.firing_order)) != len(e.firing_order):
        raise ManifestError("virtual.yaml: header_m needs the pipe length of every cylinder in firing_order, each named once")
    if e.firing_deg and len(e.firing_deg) != len(e.firing_order):
        raise ManifestError("virtual.yaml: firing_deg needs one angle per cylinder")
    if not isinstance(e.positions, tuple) or not e.positions or set(e.positions) - set(MIC) or len(set(e.positions)) != len(e.positions):
        raise ManifestError(f"virtual.yaml: positions can be {sorted(MIC)}, each once")
    if not 0 < e.idle_rpm < min(e.rpms) or max(e.rpms) > 1.05 * e.redline_rpm:
        raise ManifestError("virtual.yaml: rpms must lie between idle and redline")
    return replace(e, seed=int(e.seed))


def _sos(x, fc, kind, order=2):
    return signal.sosfilt(signal.butter(order, np.asarray(fc) / (SR / 2), kind, output="sos"), x)


def _onepole(x, fc):
    a = np.exp(-2 * np.pi * fc / SR)
    return signal.lfilter([1 - a], [1, -a], x)


def _pipe(x, length_m, c, back, damp_hz):
    """A pipe between a nearly closed and an open end: the reflection comes back inverted and duller every trip."""
    d = max(2, int(round(2 * length_m / c * SR)))
    a = np.exp(-2 * np.pi * damp_hz / SR)
    den = np.zeros(d + 1)
    den[0], den[1], den[d] = 1.0, -a, back * (1 - a)
    return signal.lfilter([1.0, -a], den, x)


def _filter(db, m):
    """Minimum-phase impulse response of m samples for a curve in dB on rfftfreq(m)."""
    c = np.fft.irfft(db / 8.686, m)
    c[1:m // 2] *= 2
    c[m // 2 + 1:] = 0
    return np.fft.irfft(np.exp(np.fft.rfft(c)), m)


def _silence(x, e):
    """What the way out swallows."""
    m = 4096
    f = np.fft.rfftfreq(m, 1 / SR) + 1.0
    db = e.exhaust_m * np.sqrt(f / 1000)                                             # friction at the walls
    db = db + 9.0 * e.turbo / (1 + (800 / f) ** 2)                                   # waves too short to pass the turbine whole
    db = db + 36.0 * e.muffler / (1 + (np.log2(f / 2600) / 1.5) ** 2)                # packing, around waves that fit its depth
    at = np.arange(np.log2(70.0), np.log2(6000.0), 1 / 3)                            # chambers, catalyst and bends favour the same pitches at any revs
    ring = 2.5 * ndimage.gaussian_filter1d(np.random.default_rng(2002 + e.seed).standard_normal(len(at)), 0.4) / 0.82
    around = ndimage.uniform_filter1d(ring, 3)
    ring = np.clip(around + np.clip(ring - around, -2.4, 2.4), -3.0, 5.5)            # a pitch that stands out further is a honk
    ring = np.concatenate([[0.0], ring, [0.0]])
    db = db + np.interp(np.log2(f), at[0] + np.arange(-1, len(at) + 1) / 3, ring)
    return signal.oaconvolve(x, _filter(-db, m))[:len(x)]


def _steepen(x, most):
    """The crest of a strong pulse outruns its foot, `most` samples per unit of flow, until the front stands upright."""
    n = np.arange(len(x))
    return np.interp(n, np.maximum.accumulate(n - most * x), x)


def _scatter(x, delays_ms=(0.71, 1.63, 2.9, 4.3), g=0.45):
    """Baffles and bends send a pulse on in many small pieces: same spectrum, softer peaks (a chain of all-passes)."""
    for ms in delays_ms:
        d = int(ms * 1e-3 * SR)
        b, a = np.zeros(d + 1), np.zeros(d + 1)
        b[0], b[d], a[0], a[d] = -g, 1.0, 1.0, -g
        x = signal.lfilter(b, a, x)
    return x


def _modes(x, hz, q, gain):
    """Panels and castings ring at a handful of frequencies."""
    return sum(g * signal.lfilter(*signal.iirpeak(f, q, fs=SR), x) for f, g in zip(hz, gain))


def _wander(n, rng, depth, hz=0.8, at=None):
    """Slow drift below `hz`, for every sample or only at the sample positions `at`."""
    at = np.arange(n) if at is None else at
    if depth <= 0:
        return np.zeros(len(at))
    m = n // 480 + 40
    w = signal.sosfiltfilt(signal.butter(2, hz / 50.0, output="sos"), rng.standard_normal(m))
    return np.interp(at / 480.0, np.arange(m), depth * w / np.std(w))


def _eddies(n, rng, low, high):
    """Turbulence: pink noise between two frequencies, coming in gusts of every length and not as an even hiss."""
    white = rng.standard_normal((2, n + 4800))
    w = signal.lfilter([0.049922, -0.095994, 0.050613, -0.004409], [1, -2.494956, 2.017266, -0.522189], white[0])
    g = _onepole(_onepole(white[1], 8.0), 160.0)[4800:]
    w = _sos(w[4800:] / np.std(w[4800:]), low, "high", 1)
    high = np.maximum(high, 40.0)
    slow, fast = np.min(high), np.max(high)
    if fast < 1.2 * slow:
        w = _onepole(w, float(np.mean(high)))
    else:                                                                            # the upper end moves with the flow
        w = _onepole(w, slow) + np.log(high / slow) / np.log(fast / slow) * (_onepole(w, fast) - _onepole(w, slow))
    return w * np.exp(0.12 * g / np.std(g))


def _firings(phase, deg):
    """Sample positions at which the crank (phase in revolutions) passes `deg` of its 720-degree cycle."""
    cyc = np.arange(np.ceil(phase[0] / 2 - deg / 720), np.floor(phase[-1] / 2 - deg / 720) + 1)
    return np.interp(2 * (cyc + deg / 720), phase, np.arange(len(phase)))


def _place(x, src, mic, near, rng, tail_db, shade_hz=None, body=()):
    """x as heard at the microphone: straight, off the ground, along the bodywork, off the walls, and a short dense tail."""
    m = 1 << 14
    f, t = np.fft.rfftfreq(m, 1 / SR), np.arange(m) / SR
    dull = lambda fc: 1 / (1 + 1j * f / fc)
    h = np.zeros(len(f), complex)
    for axis, pos, back in ((0, None, 1.0),) + WALLS:
        s = np.array(src, float)
        if pos is not None:
            s[axis] = 2 * pos - s[axis]                                              # a mirror image behind the wall
        for up in (1, -1):
            r = np.linalg.norm(s * (1, 1, up) - mic)
            g = back * near / r * np.exp(-1.2e-3 * r * (f / 4000) ** 1.6 - 2j * np.pi * f * r / 343.0)   # air takes the highs
            g = g * (1 if up > 0 else 0.75 * dull(7000.0)) * (dull(3500.0) if pos is not None else 1 if shade_hz is None else dull(shade_hz))
            h += g if pos is not None else g * (1 + sum(a * dull(9000.0) * np.exp(-2j * np.pi * f * more / 343.0) for more, a in body))
    r = np.linalg.norm(np.array(src) - mic)
    tail = sum(_sos(rng.standard_normal(m), band, "band", 1) * 10 ** ((tail_db + db) / 20) * np.exp(-6.9 * t / rt) / np.sqrt(rt / 13.8 * SR)
               for band, rt, db in (([90.0, 600.0], 0.32, 0.0), ([600.0, 2500.0], 0.26, 0.0), ([2500.0, 8000.0], 0.16, -3.0)))
    tail *= np.clip((t - r / 343.0 - 0.003) / 0.012, 0, 1) * np.clip((t[-1] - t) / 0.05, 0, 1) * near / max(near, 0.5 * r)
    return signal.oaconvolve(x, np.fft.irfft(h, m) + tail)[:len(x)]


def _even(h, most_db=9.0):
    """Correction (minimum phase) for the broad dips and humps of a response. No two spots around a car share them, and a colour
    that stays put while the revs move is heard as a box; half of them, the tilt and the fine structure of the place remain."""
    m = len(h)
    f, p = np.fft.rfftfreq(m, 1 / SR), np.abs(np.fft.rfft(h)) ** 2
    total, at = np.concatenate([[0.0], np.cumsum(p)]), np.maximum(f, 30.0)
    mean = lambda octaves: (np.interp(at * 2 ** (octaves / 2), f, total[1:]) - np.interp(at * 2 ** (-octaves / 2), f, total[1:])) / at / (2 ** (octaves / 2) - 2 ** (-octaves / 2))
    db = np.clip(10 * np.log10(mean(2.0) / mean(1 / 6)), -most_db, most_db) * np.clip((at - 40.0) / 40.0, 0, 1)
    return _filter(0.5 * db, m)                                                      # all of them gone, no place would be left


def _record(y, peaks=1.6, lean=0.10):
    """Microphone and recorder: what stands far above the running level is squeezed, and a push a little more than a pull."""
    y = _sos(y, 28.0, "high", 2)
    a = np.exp(-1 / (0.12 * SR))
    run = lambda p: signal.lfilter([1 - a], [1, -a], p, zi=[a * np.mean(p[:SR // 4])])[0]
    lev = peaks * np.sqrt(np.maximum(run(y ** 2), run(y[::-1] ** 2)[::-1]) + 1e-6 * np.mean(y ** 2) + 1e-20)
    y = (np.tanh(y / lev + lean) - np.tanh(lean)) * lev
    return _sos(_sos(y, 24.0, "high", 4), 9500.0, "low", 2)


def render(e: VirtualEngine, rpm: np.ndarray, load: np.ndarray, position: str = "exhaust", seed: int = 0,
           fired: np.ndarray | None = None, held: bool = False, fresh: np.ndarray | float = 0.0) -> np.ndarray:
    """Sound at the microphone for per-sample RPM and load (0 closed throttle .. 1 full); the crank hunts around that RPM
    unless a brake has it `held`. `fresh` (0 to 1): how much of the exhaust is still cold and empty, so that the gas hisses into it."""
    build = np.random.default_rng(1000 + e.seed)               # the engine and its yard: cylinders never quite match
    rng = np.random.default_rng([e.seed, seed])                # the take
    n = len(rpm)
    fired = np.ones(n) if fired is None else fired
    phase = np.cumsum(rpm) / 60.0 / SR + 1e-9
    k = len(e.firing_order)
    degs = e.firing_deg or tuple(720.0 * i / k for i in range(k))
    strength, late = 1 + 0.03 * build.standard_normal(k), 1.5 * build.standard_normal(k)
    shortest, full = min(e.header_m.values()), 0.35 * max(k, 4)                      # flow through the collector at full power
    drift, sway = _wander(n, rng, 50e-6 * SR, 1.2), 1 + _wander(n, rng, 0.07, 0.6)
    burns = []
    for i, deg in enumerate(degs):                                                   # what each combustion gives, cycle after cycle
        at = _firings(phase, (deg + EVO_DEG) % 720.0)
        ix = np.clip(at.astype(int), 0, n - 1)
        r, ld = np.maximum(rpm[ix], 60.0), load[ix]
        slack = 0.11 + 0.18 * np.exp(-ld / 0.07)                                     # closed throttle and idle burn unevenly
        quick = 1 - 0.5 * np.clip(2 - r / e.idle_rpm, 0, 1)                          # at idle that comes in spells, in the overrun stroke by stroke
        lean = 0.9 * quick * signal.lfilter([0.8], [1, -0.6], rng.standard_normal(len(at)))            # a lean cycle lingers into the next,
        w = 1 + slack * (lean + _wander(n, rng, 0.85, 0.5, at))                      # a lean spell lasts for many
        faint = rng.random(len(at)) < 0.06 * np.exp(-ld / 0.1) * np.clip(2 - r / e.idle_rpm, 0, 1)      # idling, one hardly burns
        faint = faint * rng.uniform(0.35, 0.75, len(at))
        w = np.clip(w * (1 - faint) + 0.25 * np.concatenate([[0.0], faint[:-1]]), 0.1, 2.0)             # its rest burns next time
        kick = (not held) * 0.02 * np.minimum(e.idle_rpm / r, 3.0) ** 2 * (w - 1) * fired[ix]
        burns.append((at, ix, r, ld, slack, quick, w, kick))
    when, kick = (np.concatenate([[0.0]] + [b[j] for b in burns]) for j in (0, 7))
    kick, when = kick[np.argsort(when)], np.sort(when)
    ahead, v, turn = np.zeros(len(when)), 0.0, 0.0                                   # they push the crank, the idle control pulls it back
    for j in range(1, len(when)):
        rev, dt = max(rpm[min(int(when[j]), n - 1)], 60.0) / 60, (when[j] - when[j - 1]) / SR
        v += kick[j] - dt * (6.0 * v + 70.0 * turn / rev)
        turn += v * rev * dt
        ahead[j] = turn / rev * SR                                                   # samples
    flow, tick, stir = np.zeros(n + SR), np.zeros(n), []
    for i, (cyl, deg, (at, ix, r, ld, slack, quick, w, _)) in enumerate(zip(e.firing_order, degs, burns)):
        u = rng.standard_normal((4, len(at)))                                        # every combustion is its own
        mood = [_wander(n, rng, d, 0.5, at) for d in (0.04, 200e-6 * SR, 0.3)]       # and each cylinder drifts: strength, timing, front
        amp = strength[i] * (1 + mood[0]) * sway[ix]
        amp = amp * (0.18 + 0.82 * ld ** 0.75) * (fired[ix] + 0.3 * (1 - np.minimum(fired[ix], 1)) * np.minimum(r / e.idle_rpm, 1.0)) * (0.6 + 0.8 * r / e.redline_rpm)
        c = 540.0 + 110.0 * ld                                                       # hotter gas under load is faster
        extra = e.header_m[cyl] - shortest
        start = at + (e.header_m[cyl] / c + (late[i] + 4.0 * quick * slack * u[0]) / 6 / r + 20e-6 * u[1]) * SR
        start = start - np.interp(at, when, ahead) + mood[1] * e.idle_rpm / r + drift[ix]
        front = (9.0 if e.turbo else 5.0) / 6 / r * (1.6 - 0.6 * ld ** 0.5) * SR     # the valve opens by degrees: slow revs, soft pulses
        soft = 10 ** (e.header_loss_db_per_m * extra / 20)                           # a long pipe takes the edge off a pulse, not the gas
        rise = front * soft * np.exp(np.maximum(quick * (0.2 + slack) * u[2] + mood[2], -0.3))
        fall = (0.0007 + 14.0 / 6 / r) * SR
        decay = fall * soft ** 0.8 * np.exp(0.12 * quick * u[3])
        gas = lambda up, down: down - 2 / (1 / down + 1 / up) + 1 / (1 / down + 2 / up)      # area under a pulse
        blow = w * gas(front, fall) / gas(rise, decay)
        stroke = 0.16 - 0.10 * fired[ix] * np.exp(-((ld - 0.1) / 0.05) ** 2)
        hump = 60 / r * 170 / 360 * SR
        for s, a, up, down, h, g, p in zip(start, amp, rise, decay, hump, blow, stroke):
            j = max(int(np.ceil(s)), 0)
            m = int(min(max(9 * down, 1.2 * h), len(flow) - j))
            if m <= 0:
                continue
            t = np.maximum(np.arange(j, j + m) - s, 0.0)
            flow[j:j + m] += a * (g * (1 - np.exp(-t / up)) ** 2 * np.exp(-t / down) + p * np.sin(np.pi * np.clip(t / h, 0, 1)) ** 2)
        stir += zip(start, rng.standard_normal(len(at)))
        for shift, g in ((0, 1.0), (230, 0.6), (360, 0.8)):                          # exhaust valve, intake valve, seats
            a = _firings(phase, (deg + EVO_DEG + shift) % 720.0)
            a = a - np.interp(a, when, ahead) + 0.16e-3 * SR * rng.standard_normal(len(a))
            np.add.at(tick, np.clip(a.astype(int), 0, n - 1), g * np.exp(0.3 * rng.standard_normal(len(a))))      # play in the train
    flow = flow[:n]
    speed = np.clip(rpm / e.redline_rpm, 0, 1.2)
    s, w = np.array(sorted(stir) or [(0.0, 0.0)]).T                                  # each pulse stirs the gas in its own way
    gust = np.clip(flow / full, 0, 1.5) * np.exp(0.3 * np.interp(np.arange(n), s, w) - 0.045)
    pace = np.maximum(ndimage.uniform_filter1d(gust, SR // 4, mode="nearest"), 0.0) * max(k, 4) / k      # fast gas tears into smaller, brighter eddies
    beat, slow = flow - _onepole(flow, 12.0), lambda v: np.sqrt(_onepole(v ** 2, 1.0) + 1e-12)
    x = _steepen(beat, 2.6e-3 * e.rasp * SR / full)
    calm, more, least = (0.1, 1.5, 0.0) if e.turbo else (0.2, 0.6, 400.0)            # a turbine leaves hardly any at idle
    roar = (1.3 + (more - e.turbo * load) * (1 - speed)) * (calm + (1 - calm) * load) * slow(beat) * gust ** 1.1 / slow(gust ** 1.1)      # as strong as the pulses that tear it off
    x = x + roar * _eddies(n, rng, 300.0, least + 3800.0 * pace ** 1.6)
    c = 430.0 + 90.0 * float(np.mean(load))
    x = _pipe(x, e.exhaust_m, c, 0.28 - 0.12 * e.muffler, 420.0)
    hz = np.geomspace(280.0, 1400.0, 7) * (1 + 0.08 * build.standard_normal(7))
    shell = _modes(x, hz, 7.0, build.choice([-1, 1], 7) * (300.0 / hz) ** 0.5)       # the muffler's skin, before its packing
    x = _silence(_scatter(_scatter(x), (5.3, 8.9, 13.7, 19.1), 0.6), e)              # chambers: without them each pulse is a knock
    push = _onepole(gust, 120.0)                                                     # the muffler evens the outflow
    rush = push * (slow(push ** 3) / slow(push))                                     # noise grows with the cube of the speed, but no single stroke bursts out

    mic, side = np.array(MIC[position]), np.linspace(-0.55, 0.55, int(e.outlets)) if e.outlets > 1 else np.array([0.3])
    near = min(np.linalg.norm((0.0, w, 0.32) - mic) for w in side)
    spike = np.zeros(1 << 15)
    spike[0] = 1.0
    ways = []
    for i, w in enumerate(side):                                                     # from the muffler through each tailpipe to the microphone
        h = _pipe(spike, (0.55 + 0.25 * e.muffler) * (1 + 0.16 * i), c, 0.3, 1500.0)
        h = h - _onepole(h, 1300.0)                                                  # an open tip sounds by the change of its outflow
        far = np.linalg.norm((0.0, w, 0.32) - mic) - near
        ways.append(_place(h, (0.0, w, 0.32), mic, near, build, -12.0, None if far < 0.5 else 160.0, BODY))      # the far one is hidden behind the tail
    even = _even(sum(ways))
    out = np.zeros(n)
    for h in ways:
        y = (x * (1 + _wander(n, rng, 0.06)) + 0.08 * k ** 0.5 * rush * _eddies(n, rng, 60.0, 300.0 + 3000.0 * pace + 1000.0 * fresh)) / np.sqrt(len(side))
        out += signal.oaconvolve(y, signal.oaconvolve(h, even)[:len(h)])[:n]
    out += 0.02 * _place(shell, AT["shell"], mic, near, build, -10.0, 1500.0)
    hidden = 1.0 if position == "exhaust" else 0.5                                  # seen from the side the bodywork covers the engine bay
    gear = _scatter(tick) + 0.02 * (0.3 + speed) * (1 + _wander(n, rng, 0.2, 2.0)) * rng.standard_normal(n)
    gear = _modes(gear, build.uniform(300.0, 2600.0, 9), 4.0, build.uniform(0.4, 1.0, 9)) * (0.5 + 0.5 * load) * (0.08 + 1.2 * speed ** 2)
    out += 0.02 * hidden * _place(gear, AT["block"], mic, near, build, -4.0, 1500.0)
    draw = _eddies(n, rng, 300.0, 2500.0) * (0.5 + 0.5 * load) * speed               # shut, the throttle plate hisses
    out += (0.0014 if e.turbo else 0.0007) * hidden * _place(draw, AT["intake"], mic, near, build, -4.0, 1500.0)
    return _record(out)


def steady(e: VirtualEngine, rpm: float, ld: float, position: str, seed: int, seconds: float) -> np.ndarray:
    n = int((seconds + 0.5) * SR)
    return render(e, np.full(n, float(rpm)), np.full(n, float(ld)), position, seed, held=True)[SR // 2:]


def _turn_over(e: VirtualEngine, rng, key: float, fuel: float, end: float) -> tuple:
    """From the key to the settled idle in steps of half a millisecond. The starter works against friction and compression; the first
    combustions are weak, strong or missing and find the manifold full, so the engine flares; then the idle control leads it down while it
    warms and evens out. Returns crank speed, starter speed, pull of the starter, load and strength of the combustion at hand for every
    sample, and the samples at which the first good combustion is heard and the starter lets go."""
    dt, k, idle = 1 / 2000, len(e.firing_order), e.idle_rpm
    steps, n = int(end / dt), int(end * SR)
    at = np.arange(steps) * dt * SR
    deg = np.array(e.firing_deg or [720.0 * i / k for i in range(k)])
    drag = lambda w, cold: 500.0 + (0.25 + 0.35 * cold) * w                          # rpm lost per second
    squeeze = 2700.0 * min((4 / k) ** 0.7, 1.3)                                      # one compression
    push = 6 / 53 * 120 * drag(idle, 0) / k / 0.09                                   # one combustion: at a load of 0.09 they just hold the idle
    high, slow = 1.85 * (800.0 / idle) ** 0.4, _wander(n, rng, 0.007, at=at)
    asleep, burn = rng.random(k) < 0.35, np.zeros(k)                                 # not every cylinder joins in at once
    w = m = turn = 0.0
    load, lit, caught, phi, log = 0.8, 0, end, -deg, []
    for j in range(steps):
        now = j * dt
        t = max(now - fuel, 0.0)
        was, phi = phi, (turn - deg + 180.0) % 720.0 - 180.0                         # degrees from each cylinder's firing top
        for i in np.flatnonzero((phi >= 0) & (was < 0)) if t > 0 else ():
            miss = asleep[i] or rng.random() < 0.25 * np.exp(-t / 0.7) + 0.04 * np.exp(-(t / 1.5) ** 4)
            rough = 0.35 * np.exp(-t / 0.8) + 0.09 * np.exp(-t / 3.0)
            good = np.clip((1.2 if burn[i] == 0 else 1.0) + rough * rng.standard_normal(), 0.2, 1.4)       # what was left unburnt burns now
            burn[i] = rng.uniform(0.2, 0.4) if lit == 0 else 0.0 if miss else good
            lit, asleep[i] = lit + 1, False
            if burn[i] > 0.5:
                caught = min(caught, now)
        on = key < now < caught + 0.12
        drives = on and w < 330.0                                                    # beyond that the engine outruns it
        m = w if drives else m + dt * ((370.0 if on else 0.0) - m) / (0.12 if on else 0.16)
        pull = 1650.0 * (1 - w / 330.0) if drives else 0.0
        gas = phi / 32 * np.exp(0.5 - (phi / 32) ** 2 / 2) * np.where(phi < 0, squeeze, 0.7 * squeeze + push * burn)
        w = max(w + dt * (load * gas.sum() + pull - drag(w, (t > 0) * np.exp(-t / 2.0))), 40.0 if now > key else 0.0)
        turn += 6 * w * dt
        want = idle * (1 + high * np.exp(-t / 1.05) + slow[j])
        load += dt * w / 60 * 3.0 * ((np.clip(0.09 * (1 + 8 * (want - w) / idle), 0.03, 0.75) if now > caught else 0.8) - load)
        log.append((w, m, pull, load, *burn))
    log = np.array(log).T
    rpm, motor, pull, load = (np.interp(np.arange(n), at, v) for v in log[:4])
    phase = np.cumsum(rpm) / 60.0 / SR + 1e-9
    opens, gave = np.array(sorted((s, np.interp(s, at, v)) for d, v in zip(deg, log[4:]) for s in _firings(phase, (d + EVO_DEG) % 720.0))).T
    fired = gave[np.searchsorted((opens[1:] + opens[:-1]) / 2, np.arange(n))]
    return rpm, motor, pull, load, fired, int(opens[(opens > caught * SR) & (gave > 0.5)][0]), int((caught + 0.12) * SR)


def _starter(e: VirtualEngine, speed, pull, key: int, off: int, position: str) -> np.ndarray:
    """The starter, heard from behind through the car: every tooth of the ring gear knocks as hard as the pinion pushes, so it growls on
    each compression, no tooth is like the next, and casing, floor and yard take the edge off."""
    n, rng = len(speed), np.random.default_rng([e.seed, 8])
    force = 0.04 * (speed > 60) + 1.2 * np.minimum(pull / 1000.0, 1.2) ** 3.5
    turns = np.cumsum(speed) / 60 / SR
    x = 0.05 * force * np.sqrt(speed / 200) * rng.standard_normal(n)
    for teeth, g in ((int(rng.integers(118, 142)), 1.0), (int(rng.integers(330, 380)), 0.8)):       # ring gear, reduction gear
        i = np.arange(1, int(turns[-1] * teeth))
        at = np.interp(i, turns * teeth, np.arange(n)) + 60e-6 * SR * rng.standard_normal(len(i))
        at = np.clip(at, 0, n - 1).astype(int)
        np.add.at(x, at, g * force[at] * np.exp(0.17 * rng.standard_normal(teeth)[i % teeth] + 0.15 * rng.standard_normal(len(i))))
    m = np.arange(int(0.03 * SR))
    for at, a in ((key - len(m), 0.7), (key, 1.2), (off, 0.4)):                      # plunger, pinion, pinion back
        x[at + m] += a * np.exp(-m / (0.004 * SR)) * rng.standard_normal(len(m))
    hz = np.geomspace(150.0, 5000.0, 11) * np.exp(0.08 * rng.standard_normal(11))
    x = _modes(x, hz, 3.0, (-1.0) ** np.arange(11) * (hz / 400) ** -0.7)
    return _place(x, (3.0, 0.2, 0.3), np.array(MIC[position]), 1.0, rng, 0.0, 900.0)


def cold_start(e: VirtualEngine, position: str = "exhaust") -> tuple:
    """(sound, [[seconds, RPM], ...] from the moment it fires)."""
    rng = np.random.default_rng([e.seed, 99])
    rpm, motor, pull, load, fired, first, off = _turn_over(e, rng, 0.6, 1.55 + 0.2 * rng.random(), 10.0)
    fresh = np.exp(-np.maximum(np.arange(len(rpm)) - first, 0) / (0.35 * SR)) * (np.arange(len(rpm)) >= first)
    y, key = render(e, rpm, load, position, 98, fired, held=True, fresh=fresh), int(0.6 * SR)
    last, wide = y[-3 * SR:], SR // 16
    whirr = _starter(e, motor, pull, key, off, position)
    whirr *= 0.06 * np.std(_sos(last, 250.0, "low", 4)) / np.std(whirr[key + SR // 10:first])       # set against the hum of the idle, not its hiss
    loud = lambda x: ndimage.uniform_filter1d(ndimage.maximum_filter1d(np.abs(x), wide), wide) / np.abs(last).max()
    sound = sum(x / (1 + (loud(x) / 1.6) ** 8) ** 0.125 for x in (y, whirr))                 # the recorder turns itself down: no peak stands far above the idle
    even = signal.sosfiltfilt(signal.butter(2, 5.0, fs=SR, output="sos"), rpm)       # without the beat of the single strokes
    return sound, [[round(i / SR, 3), round(float(even[i]), 1)] for i in range(first, len(rpm), SR // 20)]


def _clip(name, position, kind, anchors):
    return f"  - {{file: raw/{name}, position: {position}, kind: {kind}, anchors: {anchors}, exact: true, notes: \"simulated\"}}\n"


def simulate(car_dir: Path) -> Path:
    """Render every clip of virtual.yaml into raw/ and write the car.yaml that labels them."""
    car_dir = Path(car_dir)
    e = load(car_dir)
    raw = car_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for old in raw.glob("sim_*.flac"):
        old.unlink()
    main = "exhaust" if "exhaust" in e.positions else e.positions[0]
    takes, clips = [], ""
    for pos in e.positions:
        jobs = [("idle", e.idle_rpm, 0.09, "idle")] + [(f"{ld}_{r:.0f}", float(r), v, kind) for ld, v, kind in
                                                      (("on", 1.0, "pull"), ("off", 0.0, "coast")) for r in e.rpms]
        for i, (tag, r, ld, kind) in enumerate(jobs):
            name = f"sim_{pos}_{tag}.flac"
            takes.append((name, (r, ld, pos, i)))
            clips += _clip(name, pos, kind, [[0, r], [e.seconds, r]])
    with ThreadPoolExecutor(4) as pool:
        takes = list(pool.map(lambda job: (job[0], steady(e, *job[1], e.seconds)), takes))
    for pos in e.positions:                                    # the same start, heard from each
        y, curve = cold_start(e, pos)
        takes.append((f"sim_{pos}_start.flac", y))
        clips += _clip(f"sim_{pos}_start.flac", pos, "cold_start", curve)
    peak = max(np.abs(y).max() for _, y in takes)              # one gain for all, so levels stay as rendered
    for name, y in takes:
        sf.write(raw / name, y * 0.89 / peak, SR, subtype="PCM_24")
    path, shortest = car_dir / "car.yaml", min(4.0, e.seconds / 2)      # what never repeats in the takes must not come round too soon in the loops
    path.write_text(
        "# Written by `carsynth simulate` from virtual.yaml; change that file, not this one.\n"
        f"car:\n  name: {json.dumps(str(e.name), ensure_ascii=False)}\n  slug: {json.dumps(str(e.slug))}\nengine:\n  layout: {e.layout}\n  cylinders: {len(e.firing_order)}\n"
        f"  idle_rpm: {e.idle_rpm:.0f}\n  redline_rpm: {e.redline_rpm:.0f}\nclips:\n{clips}"
        f"output:\n  rpms: {[int(r) for r in e.rpms]}\n  loads: [\"on\", \"off\"]\n  loop_seconds: [{shortest:g}, {shortest + 1:g}]\n  level: equal\n"
        f"derive:\n  - {{position: interior, from: {main}, method: preset}}\n")
    return path
