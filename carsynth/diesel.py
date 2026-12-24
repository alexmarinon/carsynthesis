"""A turbo diesel nobody recorded, in stems: `carsynth diesel cars/<slug>` renders it from diesel.yaml.

Five sources: the exhaust, the knock of the combustions through the block, the mechanics (valves, injection pump, gears), the
intake and the fan. All are rendered from the same turning crank, so the stems of one RPM lie on each other sample for
sample, and played together at their volumes they are the full sound. Everything is computed on a circle of whole engine
cycles: the loops close exactly. Start, stop and revs come from a crank that is pushed by its combustions, held back by
friction and compression and led by the governor.
"""
from __future__ import annotations

import json
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field, fields, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import fft

from . import __version__, oneshots, pipeline, virtual
from .accessory import _clunk, _drift, _place as _inside
from .manifest import ManifestError
from .quality import loudness_db
from .virtual import SR, numbers, read_yaml

PEAK = 10 ** (-1 / 20)
STEMS = ("exhaust", "combustion", "mechanical", "intake", "fan")
ALL = STEMS + ("turbo", "starter", "driveline")
SPOOLS = (0.15, 0.25, 0.37, 0.5, 0.63, 0.76, 0.88, 1.0)      # shaft speeds of the turbo loops, against full boost
IDLE_LOAD = 0.12              # fuel that just holds the idle, against full fuel
DROOP = 0.25                  # foot off, the governor feeds less and less up to this far above the idle, then nothing
COLD = 0.6                    # what is left of a cold engine's roughness once it idles; 1 at the first combustion
VOLUME_SHARE = 0.45           # of the real range of loudness that the volumes keep, as for the other cars
SHOT_SHARE = 0.65             # and that a rev keeps, from the idle up: heard as an event, it may swell more than the loops
FOOT_SHARE = 0.65             # of what lifting the foot takes away: a coasting engine stays louder than its idle, as recorded
TURBO_SHARE = 0.65            # the same for the turbo over its shaft speed
ENGINE_DBA = {"outside": -24.0, "cabin": -31.0}      # the loudest loop at its volume, dB(A) re full scale, as in the other packs

# Blows through the block: level of the bands (dB), how long they ring (s, amplitude to 1/e), and how much of a blow is the same every time.
KNOCK_DB = ((90, -16), (180, -10), (400, -5), (800, -1), (1300, 0), (2200, -2), (3200, -7), (4500, -11), (5600, -12), (8000, -20), (12000, -28))
KNOCK_S = ((90, 0.020), (300, 0.011), (800, 0.006), (1500, 0.0042), (3000, 0.0030), (6000, 0.0020), (12000, 0.0014))
LINGER_SLOW = 0.17               # more of it where the next blow is long in coming
LINGER, LINGER_S = (0.50, 0.08), 0.028   # a blow goes on in rods, pan, manifolds and tin: its share of the start, idling and at full load, and how long (s)
RISE_S = ((300, 0.0020), (900, 0.0014), (2000, 0.0006), (5000, 0.0002))      # the treble strikes first, the body of the block swells after it
LINGER_SAME = ((800, 0.95), (2400, 0.6), (4800, 0.3), (9000, 0.0))         # what is the same every time fades out of it, the treble first
KNOCK_SAME = ((150, 0.97), (600, 0.95), (1500, 0.95), (4000, 0.96), (9000, 0.88))
TICK_DB = ((200, -20), (500, -9), (1000, -2), (2000, -1), (3500, -2), (5000, -4), (8000, -9), (12000, -16))
TICK_S = ((200, 0.010), (1000, 0.006), (3000, 0.004), (12000, 0.0015))
TICK_SAME = ((200, 0.9), (2000, 0.8), (8000, 0.6))
# Level of every stem outside, dB(A): at 3000 rpm under full load, dB per tenfold of the revs, and what is left with no fuel, at idle fuel and at a third.
TAIL_DB = ((30, -5), (60, -4), (125, -1), (250, 4), (500, 1), (1000, -4), (2000, -2), (4000, -3), (12000, -4))      # the tone at the tail pipe, against that of the petrol engines
LOADS = (0.0, IDLE_LOAD, 0.35, 1.0)
LEVEL = {"exhaust": (0.0, 33.0, (-13.0, -10.5, -6.0, 0.0)), "combustion": (-3.0, 28.0, (-14.0, 0.0, 2.0, 0.0)), "mechanical": (-12.5, 14.0, (-0.5, -1.0, -0.5, 0.0)),
         "intake": (-11.0, 40.0, (-8.0, -7.0, -4.0, 0.0)), "fan": (-14.0, 36.0, (0.0, 0.0, 0.0, 0.0))}
TURBO_DB, STARTER_DB = -13.0, 5.0         # the turbo at full speed on the same scale; the starter against the idle that follows
CHANGE_DB = {"outside": -3.0, "cabin": 4.0}          # the loudest 20 ms of a gear change against the warm idle
# The starter: its spectrum, and how much of it is left from one compression (phase 0) to the next, below 800 Hz, up to 2.5 kHz and above, as recorded at a straight six.
STARTER_TONE = ((60, -18), (125, -24), (250, -20), (500, -9), (1000, -4), (2000, -2), (4000, -6), (8000, -16), (14000, -28))
SQUEEZED_DB = ((-13, -11, -4, -1, 0, -1, -3, -5, -9, -11), (-14, -12, -4, -1, 0, 0, -2, -4, -8, -11), (-8, -8, -4, -3, -2, -1, -1, 0, -2, -4))
LEVER_DB = ((63, -4), (125, -1), (250, -3), (500, -7), (1000, -11), (2000, -14), (4000, -19), (8000, -23), (14000, -30))
# Where one stands: dB on every stem. The cabin adds what bulkhead, floor and glass let through.
MIXES = {"exterior": ("outside", {}), "exhaust": ("outside", {"exhaust": 6.0, "combustion": -9.0, "mechanical": -9.0, "intake": -12.0, "fan": -12.0, "turbo": -8.0, "starter": -8.0, "driveline": -6.0}),
         "engine_bay": ("outside", {"exhaust": -9.0, "combustion": 3.0, "mechanical": 3.0, "intake": 5.0, "fan": 4.0, "turbo": 4.0, "starter": 3.0, "driveline": -3.0}), "interior": ("cabin", {})}
CABIN_DB = {"exhaust": ((40, -9), (90, -7), (160, -3), (300, 1), (400, -6), (1000, -17), (2500, -21), (6000, -26), (12000, -32)),
            "combustion": ((40, -2), (150, 2), (300, 4), (420, -1), (750, -8), (1500, -12), (3000, -16), (6000, -20), (12000, -24)),
            "mechanical": ((40, -2), (300, 3), (420, -1), (750, -8), (1500, -12), (3000, -16), (6000, -20), (12000, -24)),
            "intake": ((40, -6), (150, -1), (300, 1), (420, -5), (1000, -14), (3000, -20), (12000, -30)),
            "fan": ((40, 0), (150, 0), (400, -3), (1000, -13), (3000, -18), (12000, -28)),
            "turbo": ((40, 0), (500, -6), (1500, -10), (3000, -14), (12000, -22)), "starter": ((40, -3), (300, -5), (1000, -15), (3000, -21), (12000, -32))}


@dataclass(frozen=True)
class Diesel:
    name: str
    slug: str
    idle_rpm: float
    governed_rpm: float                   # where the injection pump cuts back
    firing_order: tuple
    header_m: dict                        # pipe from each cylinder to the turbine
    rpms: tuple
    firing_deg: tuple = ()                # default: even spacing
    cold_idle_rpm: float = 0.0            # default: 1.25 times the idle
    displacement_l: float = 4.2
    compression: float = 18.6
    torque_nm: float = 380.0
    inertia: float = 0.7                  # crank, flywheel and clutch, kg m2
    exhaust_m: float = 4.5
    muffler: float = 0.5                  # 0 straight pipe .. 1 quiet
    fan_blades: int = 8
    fan_ratio: float = 1.45               # turns of the fan per turn of the crank
    gear_teeth: int = 40                  # of the crank gear that drives camshaft and pump
    turbo_krpm: float = 92.0              # shaft speed at full boost
    turbo_blades: int = 5                 # full blades of its compressor
    balance: dict = field(default_factory=dict)      # dB by stem, to taste
    loop_seconds: float = 4.0
    seed: int = 1

    def degrees(self) -> tuple:
        k = len(self.firing_order)
        return self.firing_deg or tuple(720.0 * i / k for i in range(k))


@dataclass
class Run:
    """What the crank does: for every sample its turns so far, speed, fuel (0 none .. 1 full) and the strength of the combustion at hand."""
    turn: np.ndarray
    rpm: np.ndarray
    load: np.ndarray
    cold: np.ndarray
    burnt: np.ndarray
    cycles: int = 0                       # engine cycles in a loop; 0: this is no loop

    def when(self, deg: float) -> np.ndarray:
        """Samples at which the crank passes `deg` of its 720 degrees, one after the other."""
        if not self.cycles:
            return virtual._firings(np.maximum.accumulate(self.turn) + 1e-9 * np.arange(len(self.turn)), deg % 720.0)
        whole = 2.0 * self.cycles
        goal = self.turn[0] + np.sort((2 * (np.arange(self.cycles) + (deg % 720.0) / 720) - self.turn[0]) % whole)
        return np.interp(goal, np.append(self.turn, self.turn[0] + whole), np.arange(len(self.turn) + 1.0))

    def spin(self, order: float) -> np.ndarray:
        """Turns of a wheel geared to the crank, whole at the end of a loop."""
        return self.turn * (round(order * 2 * self.cycles) / (2 * self.cycles) if self.cycles else order)

    def alive(self, e) -> np.ndarray:
        """1 from idle on, falling to 0 as the engine stands still."""
        x = np.clip(self.rpm / e.idle_rpm, 0, 1)
        return x ** 0.8 * np.clip(x / 0.2, 0, 1) ** 0.7


# ------------------------------------------------------------------------------------------------ on the circle

def _ring(x, h):
    """x through the impulse response h, round the circle."""
    n = len(x)
    m = -(-len(h) // n) * n
    return fft.irfft(fft.rfft(x) * fft.rfft(np.pad(h, (0, m - len(h))).reshape(-1, n).sum(0)), n)


def _low(x, hz):
    return fft.irfft(fft.rfft(x) / (1 + 1j * fft.rfftfreq(len(x), 1 / SR) / hz), len(x))


def _hiss(n, rng, shape):
    f = np.maximum(fft.rfftfreq(n, 1 / SR), 1.0)
    s = shape(f) * np.exp(2j * np.pi * rng.random(len(f)))
    s[0] = 0
    y = fft.irfft(s, n)
    return y / (np.std(y) + 1e-12)


def _pulses(n, at, gain):
    """A row of clicks between samples."""
    i, x = np.floor(at).astype(int), np.zeros(n)
    np.add.at(x, i % n, gain * (1 - at + i))
    np.add.at(x, (i + 1) % n, gain * (at - i))
    return x


def _spells(k, rng, keep):
    """k numbers of unit variance, each taking a share of the one before along, the first of the last."""
    if k < 3:
        return rng.standard_normal(k)
    return fft.irfft(fft.rfft(rng.standard_normal(k)) / (1 - keep * np.exp(-2j * np.pi * np.arange(k // 2 + 1) / k)), k) * np.sqrt(1 - keep ** 2)


def _at(points, f):
    return np.interp(np.log(f), np.log([p[0] for p in points]), [p[1] for p in points])


# ------------------------------------------------------------------------------------------------ sources

@dataclass
class Burns:
    """All combustions of a run, cylinder by cylinder: sample of the top dead centre, cylinder, speed, fuel, strength, cold."""
    at: np.ndarray
    who: np.ndarray
    rpm: np.ndarray
    load: np.ndarray
    much: np.ndarray
    cold: np.ndarray


def _burns(e: Diesel, run: Run, rng) -> Burns:
    fixed, rows, n = np.random.default_rng([e.seed, 1]), [], len(run.turn)
    own = 0.07 * fixed.standard_normal(len(e.firing_order))
    for i, deg in enumerate(e.degrees()):
        at = run.when(deg)
        ix = at.astype(int) % n
        ld, cold = run.load[ix], run.cold[ix]
        loose = 0.05 + 0.10 * np.exp(-ld / 0.15) + 0.10 * cold
        much = np.clip(1 + own[i] + loose * (0.8 * rng.standard_normal(len(at)) + 0.6 * _spells(len(at), rng, 0.7)), 0.3, 1.8)
        rows.append((at, np.full(len(at), i), np.maximum(run.rpm[ix], 60.0), ld, much * run.burnt[np.minimum(ix + 40, n - 1)], cold))
    return Burns(*(np.concatenate(c) for c in zip(*rows)))


def _blows(n, at, who, gain_db, bands, level, ring, same, linger, rng, fixed):
    """Blows on the block. Every band of a blow has its own strength and its own ring; a share `same` of the sound is what this
    cylinder always rings like, the rest is new every time."""
    m = int(0.10 * SR)
    t, f, near = np.arange(m) / SR, np.maximum(fft.rfftfreq(n, 1 / SR), 1.0), np.maximum(fft.rfftfreq(m, 1 / SR), 1.0)
    gate = lambda f, c: np.cos(np.pi / 2 * np.clip(np.abs(np.log2(f / c)) * 2, 0, 1))              # half an octave either way
    env = np.array([np.exp(-t / _at(ring, c)) * (1 - np.exp(-t / _at(RISE_S, c))) for c in bands])
    tail = np.exp(-t / LINGER_S) * (1 - np.exp(-t / 0.003)) * np.clip((t[-1] - t) / 0.02, 0, 1)
    gain, share = 10 ** ((gain_db + _at(level, bands)) / 20), _at(same, bands)
    late = share * _at(LINGER_SAME, bands)
    y = np.zeros(n)
    for b, c in enumerate(bands):
        start, rest = (np.sqrt(1 - q[b] ** 2) * p for q, p in ((share, fft.rfft(env[b], n)), (late, fft.rfft(tail, n))))
        y += _hiss(n, rng, lambda f: gate(f, c)) * fft.irfft(fft.rfft(_pulses(n, at, gain[:, b])) * start + fft.rfft(_pulses(n, at, gain[:, b] * linger)) * rest, n)
    first, part = np.floor(at).astype(int), at - np.floor(at)
    for i in np.unique(who):
        sound = np.array([_hiss(m, fixed, lambda f: gate(f, c)) for c in bands])
        mine = np.flatnonzero(who == i)
        for j, wave in zip(mine, (gain[mine] * share) @ (sound * env) + (gain[mine] * late * np.broadcast_to(linger, len(at))[mine, None]) @ (sound * tail)):
            np.add.at(y, (first[j] + np.arange(m + 1)) % n, np.append(wave * (1 - part[j]), 0) + np.insert(wave * part[j], 0, 0))
    return y


def _exhaust(e: Diesel, run: Run, b: Burns, rng) -> np.ndarray:
    """The puffs of the cylinders through manifold, turbine, pipe and muffler, and the noise of the gas they stir."""
    fixed, n, k = np.random.default_rng([e.seed, 2]), len(run.turn), len(e.firing_order)
    shortest, full = min(e.header_m.values()), 0.35 * max(k, 4)
    flow = np.zeros(n)
    late, even = 2.5 * fixed.standard_normal(k), 0.20 * fixed.standard_normal(k)
    for i, deg in enumerate(e.degrees()):
        at, mine = run.when(deg + virtual.EVO_DEG), b.who == i
        ix = at.astype(int) % n
        r, ld = np.maximum(run.rpm[ix], 60.0), run.load[ix]
        last = np.searchsorted(b.at[mine], at) - 1                                   # the combustion whose gas comes out; that of the first is the last
        much = b.much[mine][last] if mine.any() else np.zeros(len(at))
        u = rng.standard_normal((5, len(at)))
        extra = e.header_m[e.firing_order[i]] - shortest
        start = at + (e.header_m[e.firing_order[i]] / (430 + 130 * ld) + (late[i] + 0.8 * u[0]) / 6 / r) * SR
        soft = 10 ** (6.0 * extra / 20)
        rise = 9.0 / 6 / r * (1.6 - 0.6 * ld ** 0.5) * SR * soft * np.exp(0.12 * u[1])
        fall = (0.0007 + 14.0 / 6 / r) * SR * soft ** 0.8 * np.exp(0.08 * u[2])
        blow = (0.22 + 0.10 * u[3]) * (1 - ld) + 0.05 + 0.90 * ld ** 0.8 * much      # no throttle: every stroke pushes out a full cylinder, with
        stroke = (0.06 + 0.07 * ld) * (1 + even[i] + 0.10 * u[4])                    # fuel or without; the pressure left in it depends on the fuel
        hump, wait = 60 / r * 170 / 360 * SR, 45.0 / 6 / r * SR                       # the piston comes up well after the valve has opened
        for s, g, up, down, h, w, p in zip(start, blow, rise, fall, hump, wait, stroke):
            j = int(np.ceil(s))
            t = np.arange(j, j + int(min(max(9 * down, w + h + 1), n))) - s
            np.add.at(flow, (j + np.arange(len(t))) % n, g * (1 - np.exp(-t / up)) ** 2 * np.exp(-t / down) + p * np.sin(np.pi * np.clip((t - w) / h, 0, 1)) ** 2)
    beat, m = flow - _low(flow, 8.0), 512
    x = virtual._steepen(np.concatenate([beat[-m:], beat, beat[:m]]), 1.0e-3 * SR / full)[m:-m]
    gust = np.clip(flow / full, 0, 1.5) * np.exp(np.clip(0.3 * _drift(n, rng, 5.0, 200.0), -0.6, 0.45) - 0.045)
    eddy = _hiss(n, rng, lambda f: 1 / np.sqrt(1 + (300 / f) ** 2) / np.sqrt(f) / (1 + (f / 2200) ** 2) ** 0.5)
    x = x + 0.4 * (0.25 + run.load) * (0.4 + np.clip(run.rpm / e.governed_rpm, 0, 1.2)) * gust ** 1.1 * eddy
    return _ring(x, _tailpipe(e.exhaust_m, e.muffler, e.seed))


@lru_cache(maxsize=8)
def _tailpipe(exhaust_m: float, muffler: float, seed: int) -> np.ndarray:
    """From the turbine to a microphone a metre from the open end."""
    v = virtual.VirtualEngine("", "", "i6", 700, 4500, (1,), {1: 1.0}, turbo=True, exhaust_m=exhaust_m, muffler=muffler, seed=seed)
    h, c = np.zeros(1 << 15), 470.0
    h[0] = 1.0
    h = virtual._pipe(h, exhaust_m, c, 0.28 - 0.12 * muffler, 420.0)
    h = virtual._silence(virtual._scatter(virtual._scatter(h), (5.3, 8.9, 13.7, 19.1), 0.6), v)
    h = virtual._pipe(h, 0.55 + 0.25 * muffler, c, 0.3, 1500.0)
    h = h - virtual._onepole(h, 1300.0)                                              # an open tip sounds by the change of its outflow
    h = virtual.signal.oaconvolve(h, virtual._filter(_at(TAIL_DB, np.maximum(fft.rfftfreq(1 << 14, 1 / SR), 1.0)), 1 << 14))[:len(h)]
    return _heard(h, (0.0, 0.3, 0.45), (-1.0, 0.45, 0.45), seed, virtual.BODY)


def _heard(h, src, mic, seed, body=(), shade=None):
    """A source as a microphone near the car hears it: ground, walls and the space around, without a colour of its own."""
    h = virtual._place(h, src, np.array(mic), float(np.linalg.norm(np.subtract(src, mic))), np.random.default_rng([seed, 5]), -13.0, shade, body)
    return virtual.signal.oaconvolve(h, virtual._even(h))[:len(h)]


@lru_cache(maxsize=16)
def _bonnet(where: float, seed: int) -> np.ndarray:
    """Out of a hollow full of tin: what gets out from under the bonnet has mostly been round it a few times."""
    h, t = np.zeros(1 << 14), np.arange(1 << 14) / SR
    late = np.random.default_rng([seed, 9, int(10 * where)]).standard_normal(len(h)) * np.exp(-t / 0.007) * (1 - np.exp(-t / 0.0015))
    h[0] = 1.0
    h = h + 0.6 * _low(late, 3500.0) / np.sqrt(np.sum(late ** 2))
    mic, out = (where + 0.5, 0.8, 1.2), 0.0
    for dx, up in np.random.default_rng([seed, 11]).uniform((-0.4, 0.5), (0.4, 1.05), (7, 2)):       # an engine is no point: its echo off the ground is smeared
        far = np.linalg.norm(np.subtract((where + dx, 0.0, up), mic)) / 343.0 * SR
        out = out + np.roll(_heard(h, (where + dx, 0.0, up), mic, seed), 200 - int(round(far))) / 7
    fine, broad = (_smooth(out, x) for x in (1 / 12, 1.0))                                            # half of its peaks and holes: what stands still
    return virtual.signal.oaconvolve(out, virtual._filter(np.clip(0.5 * (broad - fine), -6, 6), len(out)))[:len(out)]      # while the revs move rings


def _smooth(h, octaves):
    """dB of a response, averaged over so many octaves."""
    total, at = np.concatenate([[0.0], np.cumsum(np.abs(fft.rfft(h)) ** 2)]), np.arange(len(h) // 2 + 1)
    lo, hi = np.floor(at / 2 ** (octaves / 2)).astype(int), np.minimum(np.ceil(at * 2 ** (octaves / 2)).astype(int) + 1, len(at))
    return 10 * np.log10((total[hi] - total[lo]) / (hi - lo))


@lru_cache(maxsize=16)
def _bonnet_tone(where: float, seed: int) -> np.ndarray:
    """The same without its fine peaks and holes: a whistle would sit on one at one speed and in one at the next."""
    h = _bonnet(where, seed)
    return virtual._filter(_smooth(h, 0.5), len(h))


@lru_cache(maxsize=16)
def _block(where: float, seed: int) -> np.ndarray:
    """The same for what the block itself radiates: a dozen of its walls and covers stand out at any speed, by 2 to 5 dB."""
    rng, m = np.random.default_rng([seed, 10]), 1 << 14
    f = np.maximum(fft.rfftfreq(m, 1 / SR), 1.0)
    at = np.concatenate([(1080.0, 1650.0), np.geomspace(430.0, 5200.0, 11)]) * np.exp(0.08 * rng.standard_normal(13))
    db = sum(g / (1 + (q * (f / c - c / f)) ** 2) for c, q, g in zip(at, rng.uniform(10, 25, 13), rng.uniform(2, 5, 13)))
    return virtual.signal.oaconvolve(_bonnet(where, seed), virtual._filter(db, m))[:m]


def _bands(lo, hi):
    return lo * 2 ** np.arange(0, np.log2(hi / lo) + 0.01, 0.5)


def _spread(k, bands, rng, every, tilt, each):
    """dB by blow and band: as a whole, by tilt (per octave from 1.5 kHz) and by band."""
    return every * rng.standard_normal((k, 1)) + tilt * rng.standard_normal((k, 1)) * np.log2(bands / 1500.0) + each * rng.standard_normal((k, len(bands)))


def _combustion(e: Diesel, run: Run, b: Burns, rng) -> np.ndarray:
    """The fuel that gathered while the charge was not yet alight goes off at once and the block rings: the knock. Lightly loaded and
    cold it waits longer and knocks harder for its size; without fuel only the compression pushes."""
    fixed, bands, n = np.random.default_rng([e.seed, 3]), _bands(90.0, 11500.0), len(run.turn)
    less = np.where(b.much > 0.05, 1 - np.clip(b.load / IDLE_LOAD, 0, 1), 1.0)       # 0 burning .. 1 only squeezed
    own = _spread(len(e.firing_order), bands, np.random.default_rng([e.seed, 4]), 0.4, 0.5, 1.1)[b.who]
    gain = own + _spread(len(b.at), bands, rng, 0.3, 0.3, 1.7) + 20 * np.log10(np.where(b.much > 0.05, np.maximum(b.much, 0.2), 1.0))[:, None]
    gain = gain + b.cold[:, None] * (4.5 + 1.0 * np.log2(bands / 1500.0))
    gain = gain - less[:, None] * (14.0 + 5.0 * np.maximum(np.log2(bands / 300.0), 0))
    lag = 6.0 + 3.0 * np.exp(-b.load / 0.2) + 3.0 * b.cold                           # degrees past the top
    early = 25e-6 + 110e-6 * np.exp(-b.load / 0.15) * (1 - less) + 100e-6 * b.cold   # s; the less fuel, the less alike the waits
    at = b.at + (lag / 6 / b.rpm + early * rng.standard_normal(len(b.at))) * SR
    linger = np.interp(b.load, (IDLE_LOAD, 1.0), LINGER) + LINGER_SLOW * np.clip((b.load - IDLE_LOAD) / 0.5, 0, 1) * np.clip((1700 - b.rpm) / 900, 0, 1)
    y = _blows(n, at, b.who, gain, bands, KNOCK_DB, KNOCK_S, KNOCK_SAME, linger, rng, fixed)
    return _ring(y * (0.2 + 0.8 * run.alive(e)), _block(2.9, e.seed))


def _mechanical(e: Diesel, run: Run, b: Burns, rng) -> np.ndarray:
    """Valves on their seats, the strokes of the injection pump, needles, gears under a load that comes and goes, belts and bearings."""
    fixed, bands, n = np.random.default_rng([e.seed, 6]), _bands(250.0, 11500.0), len(run.turn)
    k, at, who, lvl = len(e.firing_order), [], [], []
    events = ((-14.0, -1.0, 1), (4.0, -4.0, 1), (370.0, -4.0, 1), (585.0, -3.0, 1), (35.0, -3.0, 7), (58.0, -2.0, 7), (80.0, -3.0, 7))
    for j, (deg, db, loose) in enumerate(events):                                    # pump, needle, valves; gears that lift and fall back between two combustions
        for i, d in enumerate(e.degrees()):
            t = run.when(d + deg + 1.5 * fixed.standard_normal())
            at.append(t + (0.8 * loose / 6 / np.maximum(run.rpm[t.astype(int) % n], 60.0) + 80e-6) * SR * rng.standard_normal(len(t)))
            who.append(np.full(len(t), j * k + i))
            lvl.append(db + 1.5 * fixed.standard_normal() - (loose > 1) * 24 * np.log10(np.maximum(run.rpm[t.astype(int) % n] / e.idle_rpm, 1.0)))
    at, who, lvl = (np.concatenate(v) for v in (at, who, lvl))
    y = 0.02 * np.sqrt(e.idle_rpm * 3 / np.maximum(run.rpm, e.idle_rpm)) * _blows(n, at, who, lvl[:, None] + _spread(len(at), bands, rng, 2.5, 0.8, 1.0),
                                                                                bands, TICK_DB, TICK_S, TICK_SAME, LINGER[0], rng, fixed)
    beat = 0.5 + 0.5 * np.cos(2 * np.pi * run.spin(k / 2) - 0.6)
    turn = 2 * np.pi * run.spin(e.gear_teeth)
    whine = sum(a * np.cos(h * turn + 0.5 * h * _drift(n, rng, 0.5, 12.0) + h) for h, a in ((1, 1.0), (2, 0.6), (3, 0.35)))
    rumble = _hiss(n, rng, lambda f: 1 / np.sqrt(1 + (500 / f) ** 2) / (1 + (f / 4000) ** 2))
    y = y + 0.026 * rumble * (0.8 + 0.4 * beat) + 0.002 * whine * (0.4 + 1.2 * beat)
    return _ring(y * run.alive(e), _block(3.1, e.seed))


def _intake(e: Diesel, run: Run, b: Burns, rng) -> np.ndarray:
    """Every inlet stroke pulls on the pipe to the air box: a hollow drone, and the rush of the compressor's air over it."""
    fixed, n = np.random.default_rng([e.seed, 7]), len(run.turn)
    own, draw = 1 + 0.004 * fixed.standard_normal(len(e.firing_order)), np.zeros(n)
    for i, deg in enumerate(e.degrees()):
        for s in run.when(deg + 365.0):
            h = 60 / max(run.rpm[int(s) % n], 60.0) * 195 / 360 * SR
            t = np.arange(int(np.ceil(s)), int(np.ceil(s)) + int(min(h, n)))
            np.add.at(draw, t % n, own[i] * (1 + 0.005 * rng.standard_normal()) * np.sin(np.pi * np.clip((t - s) / h, 0, 1)) ** 1.5)
    f = fft.rfftfreq(n, 1 / SR) + 1e-3
    box = 1 / (1 + 1j * f / 260.0) + sum(g / (1 + 1j * q * (f / f0 - f0 / f)) for f0, q, g in ((74.0, 3.0, 0.5), (190.0, 5.0, 0.5), (330.0, 6.0, 0.35), (520.0, 6.0, 0.2)))
    drone = fft.irfft(fft.rfft(draw) * box * (f > 15), n)
    pull = np.clip(draw / (0.2 * len(e.firing_order)), 0.2, 3)
    rush = _hiss(n, rng, lambda f: np.exp(-0.5 * (np.log2(f / 900.0) / 1.3) ** 2)) * pull ** 0.7 * (1 + 0.12 * _drift(n, rng, 1.0, 20.0))
    return _ring((drone + (0.04 + 0.10 * run.load) * rush) * run.alive(e), _bonnet(3.3, e.seed))


def _fan(e: Diesel, run: Run, b: Burns, rng) -> np.ndarray:
    """Blades set at uneven angles chop the air behind the radiator: a broad roar with a soft beat."""
    n, turn = len(run.turn), 2 * np.pi * run.spin(e.fan_ratio)
    fixed = np.random.default_rng([e.seed, 8])
    beat = sum(a * np.cos(h * turn + 2 * np.pi * fixed.random() + 0.5 * _drift(n, rng, 0.5, 15.0)) * (1 + 0.3 * _drift(n, rng, 0.5, 12.0))
               for h, a in ((e.fan_blades, 0.5), (e.fan_blades - 2, 0.22), (e.fan_blades + 2, 0.22), (2 * e.fan_blades, 0.25), (3 * e.fan_blades, 0.12)))
    roar = _hiss(n, rng, lambda f: 1 / np.sqrt(1 + (180 / f) ** 4) / (1 + (f / 700) ** 2) ** 0.75)
    chop = 1 + 0.18 * np.cos(e.fan_blades * turn + 1.0) + 0.10 * _drift(n, rng, 1.0, 20.0)
    return _ring((roar * chop + beat) * run.alive(e), _bonnet(3.6, e.seed))


SOURCES = {"exhaust": _exhaust, "combustion": _combustion, "mechanical": _mechanical, "intake": _intake, "fan": _fan}


# ------------------------------------------------------------------------------------------------ loops

def _length(rpm: float, seconds: float) -> tuple:
    """(whole engine cycles, samples): about as long as asked for, at the RPM to a few parts in ten thousand, and of a length that transforms fast."""
    want = seconds * rpm / 120
    tries = [(c, m, abs(m / (c * 120 / rpm * SR) - 1)) for c in range(max(4, round(0.9 * want)), round(1.25 * want) + 2)
             for m in (fft.next_fast_len(int(c * 120 / rpm * SR * q)) for q in (0.9995, 0.9998, 1.0))]
    return min(tries, key=lambda t: (max(t[2], 1e-4), t[0]))[:2]


def steady(e: Diesel, rpm: float, load: float, index: int, cold: float = 0.0, seconds: float | None = None) -> Run:
    """The crank through whole cycles at one speed; the governor hunts slowly around it, by a few thousandths at idle and hardly at other
    speeds, where the loops have to stay in step with their neighbours."""
    cycles, n = _length(rpm, seconds or e.loop_seconds)
    exact, depth = cycles * 120 * SR / n, 0.005 * e.idle_rpm / rpm * (1.0 if load == IDLE_LOAD else 0.2)
    hunt = lambda summed: depth * _drift(n, np.random.default_rng([e.seed, index, 11]), 0.1, 0.8, summed)
    return Run(2.0 * cycles * np.arange(n) / n + exact / 60 * hunt(True), exact * (1 + hunt(False)), np.full(n, float(load)), np.full(n, float(cold)), np.ones(n), cycles)


def raw(e: Diesel, run: Run, index: int) -> dict:
    b = _burns(e, run, np.random.default_rng([e.seed, index, 12]))
    return {s: SOURCES[s](e, run, b, np.random.default_rng([e.seed, index, 13 + i])) for i, s in enumerate(STEMS)}


def _target(e: Diesel, stem: str, rpm, load):
    top, slope, shut = LEVEL[stem]
    return top + e.balance.get(stem, 0.0) + slope * np.log10(np.maximum(rpm, 1.0) / 3000) + np.interp(load, LOADS, shut)


def _measure(job) -> list:
    e, rpm, load, i = job
    return [loudness_db(y, SR) for y in raw(e, steady(e, rpm, load, 500 + i, seconds=2.5), 500 + i).values()]


def _gains(e: Diesel, pool) -> dict:
    """dB that bring every source to its level, for any speed and fuel: a smooth line over the revs, so what rings stays louder there."""
    rpms = np.geomspace(e.idle_rpm, e.governed_rpm, 6)
    got = np.array(list(pool.map(_measure, [(e, r, ld, i) for i, (ld, r) in enumerate((a, b) for a in LOADS for b in rpms)]))).reshape(len(LOADS), len(rpms), len(STEMS))
    at = np.log(rpms / 1500)
    lines = {s: [np.polyfit(at, _target(e, s, rpms, ld) - got[j, :, i], 2) for j, ld in enumerate(LOADS)] for i, s in enumerate(STEMS)}
    return {"lines": lines, "span": (rpms[0], rpms[-1])}


def _gain(gains: dict, stem: str, rpm, load):
    """As a factor, for arrays of speed and fuel."""
    x = np.log(np.clip(rpm, *gains["span"]) / 1500)
    db = np.array([np.polyval(c, x) for c in gains["lines"][stem]])
    load = np.broadcast_to(load, np.shape(x))
    j = np.clip(np.searchsorted(LOADS, load, "right") - 1, 0, len(LOADS) - 2)
    a, b = np.take(LOADS, j), np.take(LOADS, j + 1)
    pick = lambda j: np.take_along_axis(db, np.expand_dims(j, 0), 0)[0]
    return 10 ** ((pick(j) + (load - a) / (b - a) * (pick(j + 1) - pick(j))) / 20)


def _turbo(e: Diesel, turns: np.ndarray, krpm: np.ndarray, rng) -> np.ndarray:
    """The shaft whistles once a turn, the blades far above it as they pass the housing: no clean tones but narrow bands of noise around the
    pitch. The air rushes with them. turns: of the shaft, whole at the end of a loop; louder with the square of the speed."""
    n, x, hz = len(turns), krpm / e.turbo_krpm, krpm * 1000 / 60
    turns = turns + np.cumsum(hz * 0.004 * _drift(n, rng, 2.0, 40.0)) / SR             # it swims in proportion to its speed
    def band(order):
        audible, a = np.clip((0.42 * SR - order * hz) / 2000, 0, 1), 2 * np.pi * order * turns + 2.4 * order
        wide = float(np.clip(0.02 * order * np.mean(hz), 25.0, 200.0))
        return audible * ((0.4 + 0.7 * _drift(n, rng, 1.0, wide)) * np.cos(a) + 0.7 * _drift(n, rng, 1.0, wide) * np.sin(a))
    blades = 0.35 * band(e.turbo_blades) + 0.10 * band(2 * e.turbo_blades) + 0.08 * (band(e.turbo_blades - 1) + band(e.turbo_blades + 1)) + 0.7 * band(1)
    rush = _hiss(n, rng, lambda f: np.exp(-0.5 * (np.log2(f / 2200.0) / 1.0) ** 2) + 0.4 * np.exp(-0.5 * (np.log2(f / 7000.0) / 0.5) ** 2))
    loud = np.clip(x, 0, 1.2) ** 2
    return _ring(blades * loud, _bonnet_tone(3.0, e.seed)) + _ring(0.55 * rush * (1 + 0.15 * _drift(n, rng, 1.0, 25.0)) * loud, _bonnet(3.0, e.seed))


def boost_krpm(e: Diesel, rpm, load):
    """Speed the turbo settles at: unloaded it follows the revs, on full fuel it is up by 2000 rpm."""
    free, full = 0.80 * (rpm / e.governed_rpm) ** 1.1, 1 - np.exp(-(rpm / 1500.0) ** 2)
    return e.turbo_krpm * np.maximum(free, free + np.sqrt(load) * (full - free))


def spool(e: Diesel, krpm: float, index: int) -> tuple:
    """(sound, exact shaft speed)"""
    n = fft.next_fast_len(int(e.loop_seconds * SR))
    turns = 2 * round(krpm * 1000 / 60 * n / SR / 2)
    rng, exact = np.random.default_rng([e.seed, 40, index]), turns * SR / n * 0.06
    return _turbo(e, turns * np.arange(n) / n + 0.0015 * turns * SR / n * _drift(n, rng, 0.5, 6.0, summed=True), np.full(n, exact), rng), exact


# ------------------------------------------------------------------------------------------------ start, stop, revs

def _torques(e: Diesel) -> tuple:
    """(Nm of the compressed air of all cylinders over 720 degrees, Nm of one full combustion over the degrees after its top)"""
    k = len(e.firing_order)
    vol = e.displacement_l / 1000 / k
    a = np.radians(np.arange(-180, 180))
    v = vol / (e.compression - 1) + vol / 2 * (1 - np.cos(a) + np.sin(a) ** 2 / 6.6)
    lever = vol / 2 * (np.sin(a) + np.sin(2 * a) / 6.6)
    squeeze = 1e5 * ((v[0] / v) ** 1.32 - 1) * lever * np.where(a > 0, 0.90, 1.0)     # some of it leaks and cools away
    gas = np.zeros(720)
    for d in e.degrees():
        np.add.at(gas, (np.arange(-180, 180) + round(d)) % 720, squeeze)
    t = np.arange(140)
    burn = t / 22 * np.exp(1 - t / 22) * np.clip((140 - t) / 20, 0, 1)
    return gas, burn / (burn.sum() * np.pi / 180) * 4 * np.pi / k * e.torque_nm * 1.2


@dataclass
class Story:
    """What the driver does, in seconds: key (to start), fuel (first injection), cut (switched off), pedal [[from, to, how far], ...]."""
    seconds: float
    key: float | None = None
    fuel: float = 0.0
    cut: float = 1e9
    pedal: tuple = ()
    cold: float = 0.0                     # 0 warm .. 1 cold


def _crank(e: Diesel, story: Story, rng) -> tuple:
    """(run, speed of the starter, its pull, moment of the first good combustion, shaft speed of the turbo). The crank is pushed by the
    combustions and the starter, held back by friction and by the compressions, and led by the governor of the injection pump."""
    dt, k = 1 / 4000, len(e.firing_order)
    gas, burn = (t.tolist() for t in _torques(e))
    deg = [float(d) for d in e.degrees()]
    full, to_rpm = e.torque_nm * 1.2, 60 / (2 * np.pi) / e.inertia
    hold = max(IDLE_LOAD * full + float(np.mean(gas)), 0.3 * IDLE_LOAD * full)       # friction: what idle fuel leaves after the leaks of the compressions
    want0 = e.idle_rpm + (story.cold > 0.5) * ((e.cold_idle_rpm or 1.25 * e.idle_rpm) - e.idle_rpm)
    steps = int(story.seconds / dt)
    w = 0.0 if story.key is not None else e.idle_rpm
    rest = next(i for i in range(200, 720) if gas[i] > 0 >= gas[i + 1])              # where the compressed air leaves a standing crank
    turn, load, more, air, top = 720.0 + rest, IDLE_LOAD if story.key is None else 0.0, 0.0, 1.0, float(boost_krpm(e, max(w, 1.0), IDLE_LOAD))
    stall = max(430.0, 8.0 * hold, -1.25 * min(gas))                                 # Nm of the starter: a larger engine has a larger one
    push, caught, log = [1.0] * k, None if story.key is not None else 0.0, np.zeros((steps, 6))
    last, glow = turn, 0.0
    wander = 1 + 0.005 * _drift(steps, np.random.default_rng([e.seed, 77, steps]), 0.3 * SR * dt, 5.0 * SR * dt)      # the governor hunts
    for j in range(steps):
        now = j * dt
        fed = now >= story.fuel and now < story.cut
        since = now - caught if caught is not None else -1.0
        cold = story.cold * (COLD + (1 - COLD) * np.exp(-max(since, 0) / 2.5)) if story.cold > 0.5 else story.cold * np.exp(-max(since, 0) / 0.5)
        strength = 1.0
        for i in range(k):                                                           # a cylinder passes its top: will it fire, and how well?
            if (turn - deg[i]) // 720 > (last - deg[i]) // 720:
                good = 1.0
                if fed and since < 0:
                    late = now - story.fuel
                    good = 0.0 if rng.random() < 0.9 * np.exp(-late / (0.12 + 0.35 * story.cold)) else rng.uniform(0.5, 1.2)
                    if good > 0.6 and w > 110:
                        caught = now
                elif fed:
                    good = 0.0 if rng.random() < 0.30 * story.cold * np.exp(-since / 0.8) else max(0.2, 1 + 0.30 * cold * rng.standard_normal())
                push[i] = good
        last = turn
        phase = turn % 720
        torque = gas[int(phase)] * air
        if fed or load > 0.004:
            newest = 120.0
            for i in range(k):
                q = (phase - deg[i]) % 720
                if q < 140:
                    torque += burn[int(q)] * load * push[i]
                if q < newest:
                    newest, strength = q, push[i]
        x = abs(w) / e.idle_rpm
        drag = hold * (0.6 + 0.4 * x if now < story.cut else max(1.9 * x - 0.2, 0.4)) * (1 + 0.6 * cold)      # switched off, it also pumps against a shut intake
        pedal = max([p * min((now - a) / 0.35, 1.0) for a, b, p in story.pedal if a < now < b] or [0.0])       # the foot goes down in a third of a second
        on = story.key is not None and story.key <= now and (caught is None or since < 0.28)
        pull = 0.0
        if on and w < 230.0:
            pull = stall * (1 - 0.10 * cold) * (1 - max(w, 0) / 230.0) * min((now - story.key) / 0.05, 1.0)
        w += dt * to_rpm * (torque + pull - np.sign(w) * drag * min(abs(w) / 6.0, 1.0))
        turn += 6 * w * dt
        goal = wander[j] * (want0 if pedal == 0 else want0 + pedal * (e.governed_rpm * 1.02 - want0))
        more = min(max(more + dt * 3.0 * IDLE_LOAD * (goal - w) / want0, -0.05), 0.15) if pedal == 0 and since > 0 and w < 1.15 * want0 else 0.9 * more
        limit = 0.36 + 0.50 * min(top / e.turbo_krpm / 0.7, 1.0)                     # no more fuel than the air on hand will burn
        ask = min(max(IDLE_LOAD * (1 + 0.6 * cold) + more + (IDLE_LOAD / DROOP if pedal == 0 else 6.0) * (goal - w) / want0, 0.0), limit) if since >= 0 else 0.75
        if story.key is not None and since >= 0:                                      # the pump gives extra until it runs and a while after, so it runs over
            ask = 0.8 if since < 0.35 + 0.15 * story.cold and w < 1.12 * want0 else max(ask, 0.30 * np.exp(-since / 0.4))
        load = load + dt / 0.02 * ((ask if fed else 0.0) - load)
        air = air + dt / 0.25 * (0.35 - air) if now >= story.cut else 1.0            # the shutter in the intake closes: less to compress, less shake
        there = float(boost_krpm(e, max(w, 1.0), max(load, 0.0)))
        top += dt * (there - top) / (0.9 if there > top else 1.8)
        glow = max(load, glow * (1 - dt / 0.17)) if now < story.cut else max(load, 0.0)      # what is hot and under pressure sounds on when the foot is off
        log[j] = w, turn / 360, glow, cold, strength if glow > 0.004 else 0.0, top
    if caught is None:
        raise ManifestError("diesel.yaml: the engine does not start; check torque_nm, inertia, compression and displacement_l against each other")
    at, to = np.arange(steps) * dt * SR, np.arange(int(story.seconds * SR))
    v = [np.interp(to, at, c) for c in log.T]
    return Run(v[1], np.maximum(v[0], 0.0), v[2], v[3], v[4]), caught, v[5]


def _starter(e: Diesel, run: Run, key: float, fires: float, rng) -> np.ndarray:
    """A relay, the pinion thrown into the ring gear, then the motor: noise more than tone, choked by every compression and off again after it."""
    n, t = len(run.turn), np.arange(len(run.turn)) / SR
    tops = np.sort(np.concatenate([run.when(d) for d in e.degrees()]))
    count = np.interp(np.arange(n), tops, np.arange(len(tops)), left=0.0, right=len(tops) - 1.0)
    phase, turning = count % 1.0, np.clip(run.rpm / 120.0, 0, 1) ** 0.5
    tone = lambda lo, hi: lambda f: 10 ** (_at(STARTER_TONE, f) / 20) / np.sqrt(f) / np.sqrt(1 + (lo / f) ** 8) / np.sqrt(1 + (f / hi) ** 8)
    whole, y = np.sqrt(np.sum(tone(1.0, 1e6)(np.maximum(fft.rfftfreq(n, 1 / SR), 1.0)) ** 2)), np.zeros(n)
    for (lo, hi), left in zip(((1.0, 800.0), (800.0, 2500.0), (2500.0, 1e6)), SQUEEZED_DB):
        part = np.sqrt(np.sum(tone(lo, hi)(np.maximum(fft.rfftfreq(n, 1 / SR), 1.0)) ** 2)) / whole
        db = np.interp(phase, np.arange(11) / 10, left + left[:1]) + np.interp(count, np.arange(len(tops)), 2.0 * rng.standard_normal(len(tops)))
        y += part * 10 ** (db / 20) * _hiss(n, rng, tone(lo, hi))
    squeeze = 10 ** (np.interp(phase, np.arange(11) / 10, SQUEEZED_DB[1] + SQUEEZED_DB[1][:1]) / 20)
    turning_at = run.rpm[int((key + 0.3 * (fires - key)) * SR):int(fires * SR)].mean()
    own = np.cumsum(np.where(t < fires, run.rpm, np.minimum(run.rpm, 1.3 * turning_at))) / 60 / SR        # the pinion runs free once the engine overtakes it
    for teeth, g in ((118, 0.10), (352, 0.13), (828, 0.11)):                         # ring gear, reduction gear, armature
        a = 2 * np.pi * teeth * own + 0.8 * _drift(n, rng, 3.0, 60.0)
        y += g * squeeze * np.cos(a) * np.exp(0.4 * _drift(n, rng, 2.0, 30.0))
    y *= turning * (t >= key) * np.exp(-np.maximum(t - fires - 0.25, 0) / 0.03)
    def knock(at, gain, shape, ring):
        i, m = int(at * SR), int(8 * ring * SR)
        y[i:i + m] += gain * _hiss(m, rng, shape) * np.exp(-np.arange(m) / (ring * SR)) * (1 - np.exp(-np.arange(m) / (0.0008 * SR)))
    knock(key - 0.12, 0.10, lambda f: 1 / (1 + (1500 / f) ** 2) / np.sqrt(f), 0.005)
    knock(key, 2.6, tone(1.0, 1e6), 0.012)
    knock(key + 0.030, 1.3, tone(1.0, 500.0), 0.020)
    return _ring(y, _bonnet(2.6, e.seed))


LEAD = 0.75                   # seconds rendered before a sample begins: the tail of its end comes round the circle there

STORIES = {"start_cold": Story(8.0, key=0.30, fuel=1.45, cold=1.0), "start_warm": Story(4.5, key=0.30, fuel=0.85, cold=0.4), "stop": Story(2.8, cut=0.4),
           "rev_short": Story(3.8, pedal=((0.15, 0.90, 1.0),)), "rev_full": Story(8.4, pedal=((0.15, 3.0, 1.0),)), "rev_double": Story(5.4, pedal=((0.15, 0.75, 1.0), (1.35, 1.95, 1.0)))}


def tell(e: Diesel, name: str, gains: dict) -> tuple:
    """(stems of a one-shot outside, in the cabin, when the engine fires, its RPM, the speed of its turbo, its fuel)"""
    story, index = STORIES[name], 60 + list(STORIES).index(name)
    late = lambda t: None if t is None else t + LEAD
    shifted = Story(story.seconds + LEAD, late(story.key), late(story.fuel) if story.key is not None else 0.0, late(story.cut),
                    tuple((a + LEAD, b + LEAD, p) for a, b, p in story.pedal), story.cold)
    goal = (e.cold_idle_rpm or 1.25 * e.idle_rpm) if story.cold > 0.5 else e.idle_rpm
    for longer in range(9):                                                          # a heavy flywheel takes its time
        n = fft.next_fast_len(int((story.seconds + LEAD + longer) * SR))
        run, fires, krpm = _crank(e, replace(shifted, seconds=(n + 0.5) / SR), np.random.default_rng([e.seed, index]))
        end = run.rpm[-int(0.8 * SR):]
        if (end[-int(0.15 * SR):].max() < 5 if name == "stop" else abs(end.mean() / goal - 1) < 0.05):
            break
    else:
        raise ManifestError(f"diesel.yaml: the engine does not come to rest or back to its idle in {name}; check inertia and torque_nm")
    cut = int(LEAD * SR)
    calm = lambda v: _low(v, 12.0)
    stems = {s: y * _gain(gains, s, np.maximum(calm(run.rpm), 1.0), np.clip(calm(run.load), 0, 1)) for s, y in raw(e, run, index).items()}
    turns = np.cumsum(krpm) * 1000 / 60 / SR
    stems["turbo"] = _turbo(e, turns, krpm, np.random.default_rng([e.seed, index, 30])) * gains["turbo"]
    if story.key is not None:
        whirr = _starter(e, run, shifted.key, fires, np.random.default_rng([e.seed, index, 31]))
        idle, cranks = sum(stems.values())[-SR:], whirr[int((shifted.key + 0.05) * SR):int(fires * SR)]
        stems["starter"] = whirr * 10 ** ((loudness_db(idle, SR) + STARTER_DB + e.balance.get("starter", 0.0) - loudness_db(cranks, SR)) / 20)
    return {s: y[cut:] for s, y in stems.items()}, {s: _cabin(e, s, y)[cut:] for s, y in stems.items()}, fires - LEAD, run.rpm[cut:], krpm[cut:], run.load[cut:]


def change(e: Diesel, variant: int, view: str) -> np.ndarray:
    """A gear change by hand: the lever out of its gate, the next gear through its synchroniser, then the slack of transfer box, shafts and axles
    taken up with a dull thump. Little of the lever is heard outside."""
    lever, share = (LEVER_DB, 1.0) if view == "cabin" else (tuple((f, db - 6 * max(np.log2(f / 700), 0)) for f, db in LEVER_DB), 0.3)
    rng, n = np.random.default_rng([e.seed, 90, variant]), int(0.95 * SR)
    low = ((50, 0), (120, 0), (260, -4), (500, -12), (1200, -24), (6000, -45))
    y, t = np.zeros(n), np.arange(n) / SR
    ms = np.cumsum([8.0, rng.uniform(120, 190), rng.uniform(100, 170)])
    for at, lvl, shape, hard in zip(ms, (0.35 * share, 0.8 * share, 1.0), (lever, lever, low), (0.6, 0.5, 2.0)):
        i, part = int(at * 1e-3 * SR), _clunk(rng, shape, hard)
        y[i:i + len(part)] += lvl * 10 ** (0.1 * np.clip(rng.standard_normal(), -1.5, 1.5)) * part[:n - i] / np.abs(part).max()
    f0, i = rng.uniform(48, 60), int(ms[2] * 1e-3 * SR)
    y[i:] += (0.5 * np.sin(2 * np.pi * f0 * t) * np.exp(-t / 0.05) * (1 - np.exp(-t / 0.006)))[:n - i]
    y[-SR // 5:] *= np.cos(np.linspace(0, np.pi / 2, SR // 5)) ** 2
    return y


# ------------------------------------------------------------------------------------------------ the pack

def load(folder: Path) -> Diesel:
    file = "diesel.yaml"
    given = read_yaml(Path(folder) / file)
    names = {f.name for f in fields(Diesel)}
    lost = {"name", "slug", "idle_rpm", "governed_rpm", "firing_order", "header_m", "rpms"} - set(given)
    if set(given) - names or lost:
        raise ManifestError(f"{file}: unknown {sorted(map(str, set(given) - names))}, missing {sorted(lost)}; the fields are {sorted(names)}")
    lists = {"firing_order", "rpms", "firing_deg"}
    numbers(given, file, tuple(names - lists - {"name", "slug", "header_m", "balance"}), tuple(lists & set(given)))
    e = Diesel(**{k: tuple(v) if isinstance(v, list) else v for k, v in given.items()})
    if not isinstance(e.name, str) or not isinstance(e.slug, str) or not e.slug.replace("_", "").replace("-", "").isalnum():
        raise ManifestError(f"{file}: name is a text; slug names the files, use letters, digits, - and _")
    k = len(e.firing_order)
    if k < 2 or sorted(e.firing_order) != list(range(1, k + 1)):
        raise ManifestError(f"{file}: firing_order names every cylinder once, from 1 on, and at least two")
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if not isinstance(e.header_m, dict) or set(e.header_m) != set(e.firing_order) or not all(number(v) and 0.05 <= v <= 3 for v in e.header_m.values()):
        raise ManifestError(f"{file}: header_m gives the pipe length of every cylinder in the firing order, 0.05 to 3 m")
    if e.firing_deg and (len(e.firing_deg) != k or e.firing_deg[0] != 0 or list(e.firing_deg) != sorted(set(e.firing_deg)) or e.firing_deg[-1] >= 720):
        raise ManifestError(f"{file}: firing_deg gives {k} rising angles from 0 to below 720, in firing order")
    if not isinstance(e.balance, dict) or set(e.balance) - set(ALL) or not all(number(v) and abs(v) <= 24 for v in e.balance.values()):
        raise ManifestError(f"{file}: balance gives dB (at most 24) for any of {', '.join(ALL)}")
    if not 350 <= e.idle_rpm < 0.5 * e.governed_rpm or e.governed_rpm > 6500:
        raise ManifestError(f"{file}: idle_rpm from 350, governed_rpm more than twice that and at most 6500")
    if list(e.rpms) != sorted(set(e.rpms)) or e.rpms[0] < 1.05 * e.idle_rpm or e.rpms[-1] > 1.05 * e.governed_rpm or len(e.rpms) < 3 or len({round(r) for r in e.rpms}) != len(e.rpms):
        raise ManifestError(f"{file}: rpms rises in at least 3 steps from above the idle (which has a loop of its own) to governed_rpm")
    if e.cold_idle_rpm and not 1.05 * e.idle_rpm <= e.cold_idle_rpm <= 2 * e.idle_rpm:
        raise ManifestError(f"{file}: cold_idle_rpm lies between 1.05 and 2 times the idle")
    ranges = {"displacement_l": (0.5, 20), "compression": (12, 25), "torque_nm": (30, 4000), "inertia": (0.05, 10), "exhaust_m": (0.3, 12), "muffler": (0, 1),
              "fan_blades": (3, 16), "fan_ratio": (0.3, 3), "gear_teeth": (10, 120), "turbo_krpm": (30, 300), "turbo_blades": (3, 12), "loop_seconds": (1, 20), "seed": (0, 1e9)}
    for name, (lo, hi) in ranges.items():
        if not lo <= getattr(e, name) <= hi:
            raise ManifestError(f"{file}: {name} from {lo:g} to {hi:g}")
    if any(int(getattr(e, n)) != getattr(e, n) for n in ("fan_blades", "gear_teeth", "turbo_blades", "seed")):
        raise ManifestError(f"{file}: fan_blades, gear_teeth, turbo_blades and seed are whole numbers")
    return replace(e, fan_blades=int(e.fan_blades), gear_teeth=int(e.gear_teeth), turbo_blades=int(e.turbo_blades), seed=int(e.seed))


def _cabin(e: Diesel, stem: str, y: np.ndarray) -> np.ndarray:
    """A stem as it gets through bulkhead, floor and glass into the cabin."""
    m = 1 << 14
    return _inside(_ring(y, virtual._filter(_at(CABIN_DB[stem], np.maximum(fft.rfftfreq(m, 1 / SR), 1.0)), m)), np.random.default_rng([e.seed, 50, list(CABIN_DB).index(stem)]), "interior")


def _weight(position: str, stem: str) -> float:
    return 10 ** (MIXES[position][1].get(stem, 0.0) / 20)


def _blend(position: str, stems: dict) -> np.ndarray:
    return sum(_weight(position, s) * y for s, y in stems.items())


def _render_loop(job) -> dict:
    e, gains, name, rpm, fuel, index, cold = job
    run = steady(e, rpm, fuel, index, cold, e.loop_seconds * (1.75 if rpm < 1.3 * e.idle_rpm and fuel < 1 else 1))      # an idle is listened to for long
    out = {s: y * _gain(gains, s, run.rpm, run.load) for s, y in raw(e, run, index).items()}
    exact = run.cycles * 120 * SR / len(run.turn)
    return {"name": name, "load": name.split("_")[0], "rpm": exact, "cycles": run.cycles, "krpm": float(boost_krpm(e, exact, fuel)),
            "outside": out, "cabin": {s: _cabin(e, s, y) for s, y in out.items()}}


def _in_step(e: Diesel, loops: list) -> None:
    """The firing order of neighbouring loops comes at the same moment of the cycle, so none cancels the other half way: the exhaust is turned to it."""
    refs, before = {}, None
    for m in sorted(loops, key=lambda m: (m["load"] == "off", m["rpm"])):
        near = refs[min(refs, key=lambda r: abs(np.log(r / m["rpm"])))] if m["load"] == "off" else before
        if near is not None:
            y = pipeline.in_phase(near, m["outside"]["exhaust"], m["cycles"], 0.0 if m["load"] == "off" else pipeline.PHASE_REACH)
            m["outside"]["exhaust"], m["cabin"]["exhaust"] = y, _cabin(e, "exhaust", y)
        if m["load"] != "off":
            before = refs[m["rpm"]] = pipeline.cycle_harmonics(m["outside"]["exhaust"], m["cycles"])


def _render_spool(job) -> dict:
    e, gains, krpm, index = job
    y, exact = spool(e, krpm, index)
    y = y * gains["turbo"]
    return {"krpm": exact, "outside": y, "cabin": _cabin(e, "turbo", y)}


def _render_story(job) -> dict:
    e, gains, name = job
    outside, cabin, fires, rpm, krpm, load = tell(e, name, gains)
    return {"name": name, "fires": fires, "rpm": rpm, "krpm": krpm, "load": load, "outside": outside, "cabin": cabin}


def _loudest(y: np.ndarray) -> float:
    w = SR // 50
    return max(loudness_db(y[i:i + w], SR) for i in range(0, len(y) - w, w // 2))


def _turned_down(loops: list, view: str) -> tuple:
    """(dB on every loop of a view, dB on a one-shot by its speed and fuel): a share of the range from idle to the top, and of what
    lifting the foot takes away. All stems of a loop get the same, so the balance between them stays."""
    position = "exterior" if view == "outside" else "interior"
    loud = {m["name"]: loudness_db(_blend(position, m[view]), SR) for m in loops}
    on = sorted((m["rpm"], loud[m["name"]]) for m in loops if m["load"] in ("on", "idle") and m["name"] != "idle_cold")
    x, y = np.log([r for r, _ in on]), np.array([v for _, v in on])
    held = lambda r: np.interp(np.log(np.maximum(r, 1.0)), x, y)
    db = {m["name"]: ENGINE_DBA[view] - (1 - VOLUME_SHARE) * (held(m["rpm"]) - y.max()) - y.max()
          + (1 - FOOT_SHARE) * (m["load"] == "off") * (held(m["rpm"]) - loud[m["name"]]) for m in loops}
    off = sorted((m["rpm"], held(m["rpm"]) - loud[m["name"]]) for m in loops if m["load"] == "off")
    idle = held(on[0][0])
    def shot(r, load):
        foot = np.clip((r / on[0][0] - 1) / DROOP, 0, 1) * (1 - np.clip(load / IDLE_LOAD, 0, 1))
        lost = np.interp(r, *np.transpose(off))
        return ENGINE_DBA[view] - (1 - VOLUME_SHARE) * (idle - y.max()) - (1 - SHOT_SHARE) * (held(r) - idle) - y.max() + (1 - FOOT_SHARE) * foot * lost
    return db, shot


def build(folder: Path) -> list:
    """Loops as mixes and stems, the turbo on a ladder of its own, one-shots, pack.json and the zips, all in out/."""
    folder, e = Path(folder), load(folder)
    states = [("idle", e.idle_rpm, IDLE_LOAD, 0.0), ("idle_cold", e.cold_idle_rpm or 1.25 * e.idle_rpm, 1.2 * IDLE_LOAD, COLD)]
    states += [(f"on_{round(r):05d}", r, 1.0, 0.0) for r in e.rpms]
    states += [(f"off_{round(r):05d}", r, max(IDLE_LOAD * (1 - (r / e.idle_rpm - 1) / DROOP), 0.0), 0.0) for r in e.rpms]
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        gains = _gains(e, pool)
        top = spool(e, e.turbo_krpm, 99)[0]
        gains["turbo"] = 10 ** ((TURBO_DB + e.balance.get("turbo", 0.0) - loudness_db(top, SR)) / 20)
        shots = [pool.submit(_render_story, (e, gains, n)) for n in STORIES]
        loops = list(pool.map(_render_loop, [(e, gains, n, r, fuel, i, cold) for i, (n, r, fuel, cold) in enumerate(states)]))
        spools = list(pool.map(_render_spool, [(e, gains, k * e.turbo_krpm, i) for i, k in enumerate(SPOOLS)]))
        shots = [s.result() for s in shots]
    _in_step(e, loops)
    still = {v: loudness_db(_blend(p, loops[0][v]), SR) for v, p in (("outside", "exterior"), ("cabin", "interior"))}
    for i in (1, 2, 3):
        clunks = {v: change(e, i, v) for v in still}
        clunks = {v: {"driveline": y * 10 ** ((still[v] + CHANGE_DB[v] + e.balance.get("driveline", 0.0) - _loudest(y)) / 20)} for v, y in clunks.items()}
        shots.append({"name": f"gear_change{i}", "fires": 0.0, "rpm": np.full(len(clunks["cabin"]["driveline"]), e.idle_rpm), **clunks})
    out = folder / "out"
    for p in [*out.rglob("*.wav"), *out.glob("*.zip")]:
        p.unlink()
    down = {view: _turned_down(loops, view) for view in ("outside", "cabin")}
    places = {}
    for position, (view, _) in MIXES.items():                                        # every place as loud as the others at its loudest
        top = max(loudness_db(_blend(position, m[view]), SR) + down[view][0][m["name"]] for m in loops)
        places[position] = {"stems": view, "gain": {s: round(_weight(position, s) * 10 ** ((ENGINE_DBA[view] - top) / 20), 5) for s in ALL}}
    jobs = []

    def put(path: str, y: np.ndarray) -> dict:
        peak = max(float(np.abs(y).max()), 1e-9)
        file = f"{path}.wav"
        jobs.append((out / file, y / peak * PEAK))
        return {"file": file, "volume": round(peak / PEAK, 6)}

    def both(name: str, stems: dict, db: dict, under: str = "") -> dict:
        stems = {v: {s: y * 10 ** (db[v] / 20) for s, y in stems[v].items()} for v in ("outside", "cabin")}
        return {"mixes": {p: put(f"mixes/{p}/{under}{e.slug}_{p}_{name}", sum(q["gain"][s] * y for s, y in stems[q["stems"]].items())) for p, q in places.items()},
                "stems": {v: {s: put(f"stems_{v}/{under or s + '/'}{e.slug}_{v}_{s}_{name}", y) for s, y in stems[v].items()} for v in stems}}

    rows = [{"name": m["name"], "load": m["load"], "rpm": round(m["rpm"], 3), "cycles": m["cycles"], "samples": len(m["outside"]["exhaust"]),
             "turbo_krpm": round(m["krpm"], 1), **both(m["name"], m, {v: down[v][0][m["name"]] for v in down})} for m in loops]
    fast = max((m for m in loops if m["load"] == "on"), key=lambda m: m["rpm"])
    turbo = []
    for m in spools:                                                                 # as loud under the engine as it is at the top, and a share of its own range below
        files = {}
        for v in ("outside", "cabin"):
            own, at_top = loudness_db(m[v], SR), loudness_db(spools[-1][v], SR)
            db = down[v][0][fast["name"]] + (TURBO_SHARE - 1) * (own - at_top)
            files[v] = put(f"turbo/{v}/{e.slug}_{v}_turbo_{round(m['krpm']):03d}k", m[v] * 10 ** (db / 20))
        turbo.append({"krpm": round(m["krpm"], 2), "samples": len(m["outside"]), "stems": files})
    one, spun = [], np.log([m["krpm"] for m in spools])
    for m in shots:
        name, db = m["name"], {v: _low(down[v][1](np.maximum(m["rpm"], e.idle_rpm), m.get("load", IDLE_LOAD)), 6.0) for v in down}
        shaped = {v: {s: y * 10 ** (db[v] / 20) for s, y in m[v].items()} for v in down}
        for v in down:
            if "turbo" in m[v]:                                                      # at the level of the turbo loops of its speed
                own = np.array([loudness_db(q[v], SR) for q in spools])
                lift = down[v][0][fast["name"]] + (TURBO_SHARE - 1) * (np.interp(np.log(np.maximum(m["krpm"], 1e-3)), spun, own) - own[-1])
                shaped[v]["turbo"] = m[v]["turbo"] * 10 ** (lift / 20)
        n, row = len(m["rpm"]), {"name": name, "seconds": round(len(m["rpm"]) / SR, 3)}
        fade = np.ones(n)
        if not name.startswith("gear"):
            if name.startswith("start"):
                row |= {"key_s": STORIES[name].key, "fires_s": round(m["fires"], 3)}
            else:
                in_s = int(oneshots.STOP_FADES_S[0] * SR)
                fade[:in_s] = np.sin(np.linspace(0, np.pi / 2, in_s))
                row["idle_out_s"] = oneshots.STOP_FADES_S[0]
                row |= {"cut_s": STORIES[name].cut} if name == "stop" else {"pedal_s": [t for a, b, _ in STORIES[name].pedal for t in (a, b)]}
            if name != "stop":
                out_s = int(oneshots.FADE_S * SR)
                fade[-out_s:] = np.cos(np.linspace(0, np.pi / 2, out_s)) ** 2
                row |= {"idle_loop": "idle_cold" if name == "start_cold" else "idle", "idle_from_s": round(n / SR - oneshots.FADE_S, 3), "idle_in_s": oneshots.JOIN_S, "turbo_krpm_end": round(float(m["krpm"][-1]), 1)}
        one.append({**row, **both(name, {v: {s: y * fade for s, y in q.items()} for v, q in shaped.items()}, dict.fromkeys(down, 0.0), "oneshots/")})
    with ThreadPoolExecutor(4) as pool:
        for path in {j[0].parent for j in jobs}:
            path.mkdir(parents=True, exist_ok=True)
        list(pool.map(lambda j: sf.write(j[0], j[1], SR, subtype="PCM_24"), jobs))
    index = out / "pack.json"
    index.write_text(json.dumps({"carsynth": __version__, "car": e.name, "slug": e.slug, "sample_rate": SR, "simulated": True, "idle_rpm": e.idle_rpm,
                                 "governed_rpm": e.governed_rpm, "positions": places, "loops": rows, "turbo": turbo, "oneshots": one}, indent=1))

    def pack(part: str, *with_: str) -> Path:
        path = out / f"{e.slug}_{part}.zip"
        with zipfile.ZipFile(path, "w") as z:
            for p in [f for d in (part, *with_) for f in sorted((out / d).rglob("*.wav"))] + [index]:
                z.write(p, p.relative_to(out))
        return path

    return [pack("mixes", "turbo"), pack("stems_outside", "turbo/outside"), pack("stems_cabin", "turbo/cabin")]
