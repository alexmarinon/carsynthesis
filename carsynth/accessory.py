"""Supercharger and straight-cut gearbox sounds that belong to no car: `carsynth supercharger superchargers/<slug>` and
`carsynth gearbox gearboxes/<slug>` render them from supercharger.yaml and gearbox.yaml.

Loops at a ladder of RPMs, throttle on and off, seen from outside and from the cabin, plus one-shots. Every part is
periodic in the loop, so the seam is exact. What keeps a whine from sounding like a test tone was taken from recordings
of real blowers, reversing cars and old lorries: every harmonic swells and fades by itself, its pitch is never quite
still, no two teeth are alike, and the housing colours the sound at fixed frequencies while the pitch moves through them.
"""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import soundfile as sf

from . import __version__
from .manifest import ManifestError
from .quality import loudness_db
from .turbo import _noise
from .virtual import numbers, read_yaml

SR = 48000
PEAK = 10 ** (-1 / 20)
TOP_HZ = 0.42 * SR
VOLUME_SHARE = 0.45           # of the real range of loudness that `volume` keeps, as for the loops of an engine
# The loudest loop of an engine pack at its volume, dB(A) re full scale. In the cabin that is -31, but there gears and blower stand 4 dB nearer to it.
ENGINE_DBA = {"exterior": -24.0, "interior": -27.0}
REF_TEETH = 20                # gear loops carry the input RPM at which a driving gear with this many teeth sounds so
POSITIONS = ("exterior", "interior")

# Straight-cut gears. Harmonics of the tooth rate at the source, and what the overrun takes from them (dB).
GEAR_DB = (0, -5, -9, -10, -12, -15, -19, -21, -25, -28, -30, -32)
COAST_DB = (-10, -6, -8, -14, -14, -14, -11, -4, -2, 0, 0, 0)
GEAR_HOUSING = ((150, -11), (300, -7), (600, -3), (850, -1), (1200, 0), (1700, 0), (2400, -1), (3400, -2), (4800, -5), (6800, -10), (9600, -16), (13500, -23), (20000, -33))
PAIR = (17, 24)               # the pair the loops are made of: the fourth gear of a rally box
IDLERS = (12, 13, 15, 21, 19)       # driving gears of the other ratios: always in mesh, turning along unloaded
# Superchargers. Harmonics of the timing gears against the pitch of the first (dB), and the lobes of a four-lobe rotor.
MESH_DB = ((1300, (0, -1, -7, -16, -24)), (2100, (0, -6, -15, -27, -40)), (3500, (0, -15, -25, -40, -50)), (5000, (0, -18, -34, -50, -60)))
LOBE_DB = (0, 0, 3, -5, -8, -11, -14, -17)
BLOWER_HOUSING = ((100, -8), (400, 0), (820, 6), (960, 6), (1400, 1), (2000, 2), (2600, 6), (3500, -4), (4400, 5), (4700, -3), (5100, 4), (7000, -3), (12000, -8), (20000, -18))
BLADE_DB = (-2, 0, -12)       # full blades, blades with splitters, and the next: on a Vortech at 50, 100 and 150 times the crank, from 4000 rpm
BLADE_GAIN = 0.40
BYPASS_DB = {True: -8.0, False: -2.0}        # over the loudest loop: a blower with lobes, a centrifugal one
MESH_FADE_HZ = 5000.0         # above it the step-up gears of a centrifugal blower lose 12 dB per octave
CABIN = ((60, 4), (250, 2), (600, 0), (1500, -3), (3000, -8), (6000, -16), (12000, -26))      # through the bulkhead, against outside
# A shift, near the box and in the cabin (dB), and how long its parts ring (RT60, s).
CLUNK_NEAR = ((63, -16), (150, -15), (315, -13), (600, -11), (1000, -9), (1260, -7), (1600, 0), (2000, -3), (2500, -5), (4000, -13), (8000, -19), (14000, -28))
CLUNK_CABIN = ((63, 6), (125, 0), (200, -3), (315, 6), (630, 5), (800, -1), (2000, 0), (4000, -2), (6300, -4), (9000, -9), (12500, -17), (16000, -28))
RATTLE_GAP, RATTLE_NEXT, RATTLE_LOOSE = 0.24, 0.72, 0.16        # hits of one pulse: how far apart (of a pulse), each against the last, scatter
RING_S = ((60, 0.30), (180, 0.45), (600, 0.40), (1000, 0.16), (2000, 0.11), (8000, 0.10))


@dataclass(frozen=True)
class Supercharger:
    name: str
    slug: str
    rpms: tuple                   # engine RPM of the loops, at this ratio
    ratio: float                  # turns of the blower's input shaft per turn of the crank
    gear_teeth: int               # teeth of its timing or step-up gear, per turn of the input shaft
    lobes: int = 0                # of one rotor; 0 for a centrifugal blower
    step_up: float = 1.0          # turns of the impeller per turn of the input shaft
    blades: int = 0               # full blades of the impeller; splitters pass at twice that
    cylinders: int = 8            # of the engine: the belt passes its pulses on
    whine: float = 1.0            # timing or step-up gears
    growl: float = 1.0            # lobes, or the blades of an impeller
    air: float = 1.0
    under_engine_db: float = 9.0
    loop_seconds: float = 4.0
    seed: int = 1


@dataclass(frozen=True)
class Gearbox:
    name: str
    slug: str
    rpms: tuple
    boxes: dict                   # name: {input: [driven, driving] or none, gears: [[driven, driving], ...], final: [driven, driving]}
    wear: float = 0.7             # 0 to 2: how unlike the teeth are; 1 as in the old gears that were measured
    air: float = 1.0
    idle_rpm: float = 850.0
    rattle_cylinders: tuple = (4, 8)
    under_engine_db: float = 9.0
    loop_seconds: float = 4.0
    seed: int = 1


def _read(folder: Path, kind: type):
    file = f"{kind.__name__.lower()}.yaml"
    raw = read_yaml(Path(folder) / file)
    names = {f.name for f in fields(kind)}
    lost = {f for f in ("name", "slug", "rpms", "ratio", "gear_teeth", "boxes") if f in names} - set(raw)
    if set(raw) - names or lost:
        raise ManifestError(f"{file}: unknown {sorted(map(str, set(raw) - names))}, missing {sorted(lost)}; the fields are {sorted(names)}")
    lists = {"rpms", "rattle_cylinders"} & names
    numbers(raw, file, tuple(names - lists - {"name", "slug", "boxes"}), tuple(lists))
    a = kind(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})
    if not isinstance(a.name, str):
        raise ManifestError(f"{file}: name is a text")
    if not isinstance(a.slug, str) or not a.slug.replace("_", "").replace("-", "").isalnum():
        raise ManifestError(f"{file}: slug names the files; use letters, digits, - and _")
    if list(a.rpms) != sorted(set(a.rpms)) or not 200 <= a.rpms[0] or a.rpms[-1] > 20000 or len({round(r) for r in a.rpms}) != len(a.rpms):
        raise ManifestError(f"{file}: rpms must rise from at least 200 to at most 20000, each a whole number apart")
    if not 1 <= a.loop_seconds <= 30 or int(a.seed) != a.seed:
        raise ManifestError(f"{file}: loop_seconds 1 to 30, and seed a whole number")
    return replace(a, seed=int(a.seed))


def load_supercharger(folder: Path) -> Supercharger:
    s = _read(folder, Supercharger)
    whole = all(int(v) == v for v in (s.gear_teeth, s.lobes, s.cylinders, s.blades))
    if not whole or s.gear_teeth < 5 or s.cylinders < 1 or min(s.lobes, s.blades) < 0 or not 0.3 <= s.ratio <= 12 or not 1 <= s.step_up <= 20:
        raise ManifestError("supercharger.yaml: gear_teeth (from 5), lobes, blades and cylinders are whole numbers, ratio 0.3 to 12, step_up 1 to 20")
    if not s.whine + s.growl * bool(s.lobes or s.blades) + s.air > 0:
        raise ManifestError("supercharger.yaml: some of whine, growl or air is needed")
    return replace(s, gear_teeth=int(s.gear_teeth), lobes=int(s.lobes), blades=int(s.blades), cylinders=int(s.cylinders))


def load_gearbox(folder: Path) -> Gearbox:
    g = _read(folder, Gearbox)
    pair = lambda p: isinstance(p, list) and len(p) == 2 and all(isinstance(t, int) and not isinstance(t, bool) and 5 <= t <= 120 for t in p)
    if not isinstance(g.boxes, dict) or not g.boxes:
        raise ManifestError("gearbox.yaml: boxes holds at least one gearbox by name")
    for name, box in g.boxes.items():
        if not isinstance(name, (str, int)) or not isinstance(box, dict) or set(box) - {"input", "gears", "final"} or not isinstance(box.get("gears"), list) or not box["gears"]:
            raise ManifestError(f"gearbox.yaml: {name} needs gears, and may have input and final")
        if not all(pair(p) or p == "direct" for p in box["gears"]) or not all(pair(box[k]) for k in ("input", "final") if k in box):
            raise ManifestError(f"gearbox.yaml: {name}: a pair is [teeth of the driven gear, teeth of the driving gear], 5 to 120 each; a gear can be `direct`")
        if "direct" in box["gears"] and "input" not in box:
            raise ManifestError(f"gearbox.yaml: {name}: a direct gear needs an input pair, the only one that turns with it")
    if any(int(c) != c or c < 1 for c in g.rattle_cylinders) or len(set(g.rattle_cylinders)) != len(g.rattle_cylinders) or g.wear > 2 or not 300 <= g.idle_rpm <= 3000:
        raise ManifestError("gearbox.yaml: rattle_cylinders are whole numbers, each once, wear 0 to 2, idle_rpm 300 to 3000")
    return g


# ------------------------------------------------------------------------------------------------ parts of a loop

def _curve(points):
    """dB over frequency as a gain, straight lines over log(f)."""
    hz, db = np.log(np.array(points, float).T[0]), np.array(points, float).T[1]
    return lambda f: 10 ** (np.interp(np.log(np.maximum(f, 1.0)), hz, db) / 20)


def _ripple(seed: list, rms_db: float, notches: int = 0):
    """The resonances of one housing: humps and dips that stay where they are while the pitch moves."""
    rng = np.random.default_rng(seed)
    at = np.log2(150) + (np.arange(24) + rng.random(24)) / 3.5
    high, wide = rng.standard_normal(24), rng.uniform(0.10, 0.20, 24)
    grid = np.linspace(np.log2(100), np.log2(20000), 2000)
    db = np.sum(high[:, None] * np.exp(-0.5 * ((grid - at[:, None]) / wide[:, None]) ** 2), axis=0)
    db = rms_db * (db - db.mean()) / db.std()
    for c in np.log2(rng.uniform(380, 950, notches)):
        db -= 5.0 * np.exp(-0.5 * ((grid - c) / 0.05) ** 2)
    return lambda f: 10 ** (np.interp(np.log2(np.maximum(f, 1.0)), grid, db) / 20)


def _through(y: np.ndarray, *gains) -> np.ndarray:
    f = np.fft.rfftfreq(len(y), 1 / SR)
    return np.fft.irfft(np.fft.rfft(y) * np.prod([g(f) for g in gains], axis=0), len(y))


def _drift(n: int, rng, lo: float, hi: float, summed: bool = False) -> np.ndarray:
    """Random movement with as much of it in every octave from lo to hi Hz, unit variance; summed: what it adds up to over
    time (per second), back where it was at the end of the loop."""
    a = max(1, int(np.ceil(lo * n / SR)))
    b = max(a, int(hi * n / SR)) + 1                                                 # once a loop, where it is too short for more
    f = np.arange(a, b) * SR / n
    part = np.exp(2j * np.pi * rng.random(b - a)) / np.sqrt(f)
    part *= n / np.sqrt(2 * np.sum(np.abs(part) ** 2))
    s = np.zeros(n // 2 + 1, complex)
    s[a:b] = part / (2j * np.pi * f) if summed else part
    return np.fft.irfft(s, n)


def _cents(c: float) -> float:
    return 2 ** (c / 1200) - 1


def _once_a_turn(fixed, angle, depth):
    """(change of force, change of phase in radians) of a wheel over its own turns: never quite round, never centred. The
    lower sideband comes out a few dB stronger, as on real gears."""
    force, phase = np.zeros(len(angle)), np.zeros(len(angle))
    for k in range(1, 4):
        p, q, a = 2 * np.pi * fixed.random(), np.pi * fixed.uniform(0.55, 0.75), fixed.uniform(0.7, 1.3)
        force += depth * (0.12 if k == 1 else 0.10) * a * np.cos(2 * np.pi * k * angle + p)
        phase += depth * (0.24 if k == 1 else 0.18) * a * np.sin(2 * np.pi * k * angle + p + q)
    return force, phase


def _tones(rate: np.ndarray, hz: float, level_db, rng, fixed, force=0.0, phase=0.0, fade_db=3.0, loose_cents=4.0, skirt=0.0, loose_hz=0.0):
    """A row of harmonics. rate: passings so far; hz: passings per second. Each one swells, fades and slides by itself."""
    n, y = len(rate), np.zeros(len(rate))
    for h, db in enumerate(level_db, 1):
        start = 2 * np.pi * fixed.random()
        if h * hz > TOP_HZ or db < -45:
            continue
        own = 2 * np.pi * _cents(max(loose_cents, loose_hz * 1731 / (h * hz))) * h * hz * _drift(n, rng, 0.5, 9.0, summed=True)
        amp = 10 ** ((db + fade_db * _drift(n, rng, 0.8, 14.0)) / 20)
        if skirt:
            amp = amp * (1 + skirt * _noise(n, rng, lambda f, w=0.015 * h * hz: np.exp(-0.5 * (f / w) ** 2)))
        y += amp * (1 + force) * np.cos(2 * np.pi * h * rate + phase * h ** 0.4 + own + start)
    return y


def _shaft(n, turns, rng, cents):
    """Turns of the shaft so far, whole at the end of the loop, at a speed that is never quite still."""
    return turns * np.arange(n) / n + _cents(cents) * turns * SR / n * _drift(n, rng, 0.5, 8.0, summed=True)


def _rasp(n, rng, shape, rate, depth):
    """Noise of the contact, or of the gas: strongest while teeth press or a pocket opens."""
    return _noise(n, rng, shape) * (1 + depth * np.cos(2 * np.pi * rate)) * (1 + 0.12 * _drift(n, rng, 1.0, 14.0))


def _place(y, rng, position):
    """The sound off the ground and the walls, or round the cabin: laid round the loop, so it closes too."""
    seconds, share, dark = (0.030, 0.45, 5000.0) if position == "exterior" else (0.022, 0.55, 2500.0)
    m = int(4 * seconds * SR)
    late = np.zeros(len(y))
    late[:m] = rng.standard_normal(m) * np.exp(-np.arange(m) / (seconds * SR))
    late[:int(0.0025 * SR)] = 0
    late /= np.sqrt(np.sum(late ** 2))
    f = np.fft.rfftfreq(len(y), 1 / SR)
    return np.fft.irfft(np.fft.rfft(y) * (1 + share * np.fft.rfft(late) / np.sqrt(1 + (f / dark) ** 2)), len(y))


# ------------------------------------------------------------------------------------------------ gearbox

def gear_loop(g: Gearbox, rpm: float, load: str, index: int) -> tuple:
    """({position: audio}, exact RPM)."""
    n = int(round(g.loop_seconds * SR))
    turns = round(rpm / 60 * REF_TEETH / PAIR[0] * n / SR)           # of the input shaft; it carries the pair's driving gear
    rng, fixed = np.random.default_rng([g.seed, index, load == "on"]), np.random.default_rng([g.seed, 900])
    shaft = _shaft(n, turns, rng, 5.0)
    output = round(turns * PAIR[0] / PAIR[1]) / turns * shaft
    hz = PAIR[0] * turns * SR / n
    f1, p1 = _once_a_turn(fixed, shaft, g.wear)
    f2, p2 = _once_a_turn(fixed, output, 0.6 * g.wear)
    uneven = 2.0 * fixed.standard_normal(len(GEAR_DB)).clip(-1.3, 1.3)
    level = np.array(GEAR_DB) + uneven - uneven[0] + (np.array(COAST_DB) if load == "off" else 0)
    whine = _tones(PAIR[0] * shaft, hz, level, rng, fixed, f1 + f2, p1 + p2, fade_db=3.5, skirt=0.2, loose_hz=2.5)
    for i, teeth in enumerate(IDLERS):
        db = np.array((-17, -19, -22, -25)) + 3.0 * np.random.default_rng([g.seed, 910 + i]).standard_normal()
        whine += _tones(teeth * shaft, teeth * turns * SR / n, db, rng, np.random.default_rng([g.seed, 920 + i]), 0.8 * f1, 0.8 * p1, fade_db=4.0)
    rasp = _rasp(n, rng, lambda f: 1 / np.sqrt(1 + (f / 3500) ** 4), PAIR[0] * shaft, 0.35) * (1 + 0.5 * f1)
    ref = np.sqrt(np.sum(10 ** (level / 10)) / 2)
    y = whine + 0.95 * g.air * ref * rasp
    house = _through(y, _curve(GEAR_HOUSING))
    out = {"interior": _place(_through(house, _ripple([g.seed, 930], 2.4, 2)), rng, "interior"),
           "exterior": _place(_through(house, _ripple([g.seed, 931], 2.4, 2), _curve(((150, -4), (500, -1), (1500, 0), (4000, 1), (9000, 0), (16000, -4)))), rng, "exterior")}
    return out, turns * 60 * SR / n * PAIR[0] / REF_TEETH


def rattle_loop(g: Gearbox, cylinders: int, index: int) -> tuple:
    """Neutral at idle: every pulse of the engine throws the unloaded gears across their backlash."""
    pulses = cylinders * max(1, round(g.loop_seconds * g.idle_rpm / 120))             # whole engine cycles
    n = int(round(g.loop_seconds * SR))
    rng = np.random.default_rng([g.seed, 940 + index])
    out = {}
    plan = []
    for i in range(pulses):
        strong = 1 + 0.25 * np.cos(2 * np.pi * i / cylinders + 1.0)                   # no cylinder pushes like the next
        for k in range(1 + (rng.random() < 0.8) + (rng.random() < 0.5) + (rng.random() < 0.3)):
            at = (i + RATTLE_GAP * k * rng.uniform(0.5, 1.6) + RATTLE_LOOSE * rng.standard_normal()) / pulses
            plan.append((at % 1.0, strong * RATTLE_NEXT ** k * 10 ** (3.0 * rng.standard_normal() / 20), int(rng.integers(30))))
    for position, curve in (("exterior", CLUNK_NEAR), ("interior", CLUNK_CABIN)):
        parts = [_clunk(np.random.default_rng([g.seed, 1000 + v]), curve, 0.25 + 0.2 * v / 29, 0.25) for v in range(30)]
        y = np.zeros(n)
        for at, lvl, v in plan:
            part = parts[v][:n]
            np.add.at(y, (int(at * n) + np.arange(len(part))) % n, lvl * part)
        out[position] = _place(_through(y, _curve(((60, -30), (200, -12), (500, 0), (20000, 0)))), rng, position)
    return out, pulses / (cylinders / 2) * 60 * SR / n


def _clunk(rng, curve, hard_ms: float, seconds: float = 0.45) -> np.ndarray:
    """One blow of steel on steel in a gear case: a few parts ring for themselves, countless small ones together, and it
    cracks as it starts. No two blows excite the same ones."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    lift = _ripple([int(rng.integers(1 << 30))], 3.5)
    shape = lambda f: _curve(curve)(f) * lift(f)
    ring = lambda f: np.exp(np.interp(np.log(f), np.log([p[0] for p in RING_S]), np.log([p[1] for p in RING_S])))
    f = 70 * (13000 / 70) ** ((np.arange(90) + rng.random(90)) / 90)
    rt = ring(f) * rng.uniform(0.55, 1.2, 90)
    amp = 0.4 * shape(f) * np.exp(0.45 * rng.standard_normal(90)) * rng.choice([-1, 1], 90) / np.sqrt(rt)
    y = np.sum(amp[:, None] * np.exp(-6.9 * t / rt[:, None]) * np.sin(2 * np.pi * f[:, None] * t), axis=0)
    hz = np.maximum(np.fft.rfftfreq(n, 1 / SR), 20.0)
    for c in 90 * 2 ** np.arange(0, 7.5, 0.5):
        band = shape(hz) / np.sqrt(hz) * np.cos(np.pi / 2 * np.clip(2 * np.abs(np.log2(hz / c)), 0, 1))
        y += 2.9 * n * np.fft.irfft(band * np.exp(2j * np.pi * rng.random(len(hz))), n) * np.exp(-6.9 * t / ring(c)) / np.sqrt(ring(c))
    crack = _through(_noise(n, rng, lambda f: 1.0 / (1 + (f * hard_ms * 1e-3) ** 2)), shape) * np.exp(-t / 0.006)
    y = y + 0.8 * crack * np.sqrt(np.sum(y[:SR // 100] ** 2) / np.sum(crack[:SR // 100] ** 2))
    return y * (1 - np.exp(-t / (hard_ms * 1e-3)))


def shift(g: Gearbox, up: bool, variant: int, position: str) -> np.ndarray:
    """A dog box changing gear: the old dogs let go, the new ones strike, the driveline takes up the load."""
    rng = np.random.default_rng([g.seed, 960 + variant, up])
    tilt = (0.0, 1.2, -1.2)[variant % 3]                                             # dB per octave: one dull, one plain, one sharp
    curve = [(f, db + tilt * np.log2(f / 1600)) for f, db in (CLUNK_NEAR if position == "exterior" else CLUNK_CABIN)]
    late = lambda ms, spread: ms * (1 + spread * np.clip(rng.standard_normal(), -1.5, 1.5))
    plan = [(2, 0.30, 0.5), (late(26, 0.2), 1.0, 0.22), (late(39, 0.15), 0.55, 0.3), (late(66, 0.12), 0.28, 0.9)] if up else \
           [(2, 0.36, 0.5), (late(52, 0.2), 0.42, 0.3), (late(84, 0.1), 1.0, 0.25), (late(99, 0.08), 0.5, 0.35), (late(135, 0.1), 0.24, 1.0)]
    n = int(0.62 * SR)
    y = np.zeros(n)
    for ms, lvl, hard in plan:
        i = int(ms * 1e-3 * SR)
        part = _clunk(rng, curve, hard)
        lvl *= 1 if lvl == 1 else 10 ** (0.15 * np.clip(rng.standard_normal(), -1.5, 1.5))
        y[i:i + len(part)] += lvl * part[:n - i] / np.sqrt(np.sum(part ** 2))
    i, t = int((plan[-1][0]) * 1e-3 * SR), np.arange(n) / SR
    thump = np.zeros(n)
    for f0, tau, lvl in ((rng.uniform(52, 62), 0.035, 1.0), (rng.uniform(125, 150), 0.014, 0.5)):
        thump[i:] += lvl * (np.sin(2 * np.pi * f0 * t) * np.exp(-t / tau) * (1 - np.exp(-t / 0.004)))[:n - i]
    y = y / np.abs(y).max() + (0.35 if position == "exterior" else 0.55) * thump / np.abs(thump).max()
    k = int(0.15 * SR)
    y[-k:] *= np.cos(np.linspace(0, np.pi / 2, k)) ** 2
    return y


# ------------------------------------------------------------------------------------------------ supercharger

def _mesh_db(hz: float) -> np.ndarray:
    """The higher the whine, the purer it is."""
    at = np.log([p[0] for p in MESH_DB])
    return np.array([np.interp(np.log(hz), at, [p[1][h] for p in MESH_DB]) for h in range(5)])


def blower_loop(s: Supercharger, rpm: float, load: str, index: int) -> tuple:
    """({position: audio}, exact engine RPM)."""
    n = int(round(s.loop_seconds * SR))
    turns = round(rpm / 60 * n / SR * s.ratio)                   # whole turns of the blower set the RPM; whole engine cycles, the nearest, only its throb
    crank = 2 * max(1, round(turns / s.ratio / 2))
    rng, fixed = np.random.default_rng([s.seed, index, load == "on"]), np.random.default_rng([s.seed, 700])
    engine = _shaft(n, crank, rng, 6.0)
    shaft = turns / crank * engine
    on = load == "on"
    fire = s.cylinders / 2
    throb = 0.6 if on else 0.4                                                          # the belt hands on the engine's own unevenness
    force = throb * sum(a * np.cos(2 * np.pi * k * engine + 2 * np.pi * fixed.random()) for k, a in ((0.5, .14), (1, .10), (1.5, .08), (2, .07), (fire, .16)))
    phase = throb * sum(a * np.cos(2 * np.pi * k * engine + 2 * np.pi * fixed.random()) for k, a in ((0.5, .30), (1, .22), (1.5, .15), (2, .12), (fire, .20)))
    f1, p1 = _once_a_turn(fixed, shaft, 0.8)
    hz = s.gear_teeth * turns * SR / n
    x = rpm / s.rpms[-1]
    y = np.zeros(n)
    if s.lobes:
        y += 0.40 * s.whine * (1.0 if on else 0.62) * _tones(s.gear_teeth * shaft, hz, _mesh_db(hz), rng, fixed, force + f1, phase + p1, skirt=0.30)
        rate = s.lobes * shaft
        lobe = _tones(rate, s.lobes * turns * SR / n, LOBE_DB, rng, fixed, 1.4 * force + 0.8 * f1, 0.8 * (phase + p1), fade_db=3.5, skirt=0.25)
        half = _tones(shaft, turns * SR / n, [-60 if k % s.lobes == 0 else -13 - 0.6 * k for k in range(1, 4 * s.lobes)], rng, fixed, force, phase, fade_db=4.0)
        y += 0.42 * s.growl * (1.0 if on else 0.20) * (lobe + half)
        air = _rasp(n, rng, lambda f: 1 / np.sqrt(1 + (f / 900) ** 2) + 0.35 * np.exp(-0.5 * (np.log2(f / 3000) / 0.8) ** 2), 2 * rate, 0.45 if on else 0.2)
        y += 0.55 * s.air * (1.0 if on else 0.45) * (0.5 + 0.5 * x) * air
    else:
        # Step-up gears with teeth of two wheels against each other: not one line but a handful close together, coming and going.
        other = round(turns * s.step_up) / turns * shaft
        f2, p2 = _once_a_turn(fixed, other, 0.7)
        whine = _tones(s.gear_teeth * shaft, hz, _mesh_db(hz), rng, fixed, f1 + f2 + force, p1 + p2 + phase, fade_db=4.5, skirt=0.30)
        for k, db in ((-2, -5), (-1, -3), (1, -4), (2, -7)):
            whine += _tones((s.gear_teeth + k) * shaft, hz, [db], rng, fixed, force, phase, fade_db=5.5)
        y += 0.42 * s.whine * (1.0 if on else 0.66) * whine * min(1.0, (MESH_FADE_HZ / hz) ** 2)
        if s.blades:                                              # as the gears climb out of hearing the blades take over the whistle
            blades = _tones(s.blades * other, s.blades * round(turns * s.step_up) * SR / n, BLADE_DB, rng, fixed, 0.5 * force + f2, 0.5 * phase + p2, fade_db=4.0, skirt=0.25)
            y += BLADE_GAIN * s.growl * (1.0 if on else 0.55) * x * blades
        air = _rasp(n, rng, lambda f: np.exp(-0.5 * (np.log2(f / (900 + 2300 * x)) / 1.0) ** 2) + 0.45 * np.exp(-0.5 * (np.log2(f / (4500 + 3000 * x)) / 0.6) ** 2), other, 0.12)
        y += 0.27 * s.air * (1.0 if on else 0.45) * (0.25 + 0.75 * x) * air
    house = _through(y, _curve(BLOWER_HOUSING))
    out = {"exterior": _place(_through(house, _ripple([s.seed, 730], 2.6)), rng, "exterior"),
           "interior": _place(_through(house, _ripple([s.seed, 731], 2.6), _curve(CABIN)), rng, "interior")}
    return out, turns / s.ratio * 60 * SR / n


def bypass(s: Supercharger, position: str, variant: int) -> np.ndarray:
    """The bypass valve opens as the throttle shuts: a short soft rush. A centrifugal blower has more air to get rid of."""
    rng = np.random.default_rng([s.seed, 750, bool(s.lobes), variant])
    n = int(0.9 * SR)
    t = np.arange(n) / SR
    pitch, long = (1.0, 1.0) if s.lobes else (1.7, 1.4)
    pitch, long = pitch * 2 ** (0.12 * rng.uniform(-1, 1)), long * rng.uniform(0.8, 1.2)
    y = _noise(n, rng, lambda f: np.exp(-0.5 * (np.log2(f / (1200 * pitch)) / 0.9) ** 2)) * np.exp(-t / (0.05 * long)) + 0.6 * _noise(
        n, rng, lambda f: np.exp(-0.5 * (np.log2(f / (750 * pitch)) / 0.8) ** 2)) * np.exp(-t / (0.16 * long))
    y = y * (1 - np.exp(-t / 0.012)) * np.clip(1 + 0.25 * _drift(n, rng, 4.0, 60.0), 0, None)
    y = _through(np.concatenate([y, np.zeros(n)]), _ripple([s.seed, 730], 2.6), *([_curve(CABIN)] if position == "interior" else []))[:n]
    k = int(0.2 * SR)
    y[-k:] *= np.cos(np.linspace(0, np.pi / 2, k)) ** 2
    return y


# ------------------------------------------------------------------------------------------------ packs

def _levels(made: list, slope: float, off_db: float | None) -> None:
    """natural_db of every loop: `slope` dB per octave, half of what the resonances add, the overrun quieter by off_db, or
    by what its parts lose (a line over the octaves), so that no part comes out louder with the throttle shut."""
    for position in POSITIONS:
        mine = [m for m in made if m["position"] == position]
        on = [m for m in mine if m["load"] == "on"]
        oct_, raw = np.log2([m["rpm"] for m in on]), np.array([20 * np.log10(np.std(m["audio"])) for m in on])
        fit = np.polyval(np.polyfit(oct_, raw, 1), oct_) if len(on) > 2 else raw
        bump = np.clip(0.5 * (raw - fit), -3, 3)
        lost = np.full(len(on), off_db)
        if off_db is None:
            lost = np.array([loudness_db(a["audio"], SR) - loudness_db(b["audio"], SR) for a, b in zip(on, [m for m in mine if m["load"] == "off"])])
            lost = np.clip(np.polyval(np.polyfit(oct_, lost, 1), oct_) if len(on) > 2 else lost, 3.0, 12.0)
        for m in mine:
            m["shut_db"] = float(np.interp(np.log2(m["rpm"]), oct_, lost)) if m["load"] == "off" else 0.0
            m["natural_db"] = slope * np.log2(m["rpm"] / on[-1]["rpm"]) + float(np.interp(np.log2(m["rpm"]), oct_, bump)) - m["shut_db"]
        top = max(m["natural_db"] for m in mine)
        for m in mine:
            m["natural_db"] -= top


def _volumes(made: list, under_db: dict, share: dict) -> None:
    """One level for all loops, and the volume at which they stand under an engine pack played at its volumes: a share of
    the range from idle to the top, the whole of what the overrun takes away."""
    rms = min(PEAK / (np.abs(m["audio"]).max() / np.std(m["audio"])) for m in made)
    rms = min(rms, 0.1)
    for m in made:
        m["audio"] = m["audio"] * rms / np.std(m["audio"])
    for position in POSITIONS:
        mine = [m for m in made if m["position"] == position]
        now = np.array([loudness_db(m["audio"], SR) for m in mine])
        shut = np.array([m["shut_db"] for m in mine])
        on = np.array([m["load"] == "on" for m in mine])
        real = now + np.array([m["natural_db"] for m in mine]) + shut
        for m, g in zip(mine, share[position] * (real - real[on].max()) - shut + ENGINE_DBA[position] - under_db[position] - now):
            m["volume"] = float(10 ** (g / 20))


def _write(folder: Path, kind: str, a, made: list, shots: list, extra: dict) -> Path:
    names = [(m["position"], m["name"]) for m in made]
    twice = sorted({n for p, n in names if names.count((p, n)) > 1})
    if twice:
        raise ManifestError(f"{kind}.yaml: {', '.join(twice)} would be made twice; put the RPMs further apart or make loop_seconds longer")
    out = folder / "out"
    other = [p.name for p in out.glob("*.json") if p.name != f"{kind}.json"]
    if other:
        raise ManifestError(f"{out} holds another pack ({other[0]}), which this one would delete; give every accessory its own folder")
    for d in ("loops", "oneshots"):
        for p in (out / d).rglob("*.wav"):
            p.unlink()
        for p in POSITIONS:
            (out / d / p).mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.zip"):
        old.unlink()
    rows = []
    for m in made:
        file = f"loops/{m['position']}/{a.slug}_{m['position']}_{m['name']}.wav"
        sf.write(out / file, m["audio"], SR, subtype="PCM_24")
        rows.append({"file": file, "position": m["position"], "load": m["load"], "rpm": round(m["rpm"], 3), "seconds": len(m["audio"]) / SR,
                     "natural_db": round(m["natural_db"], 2), "volume": round(m["volume"], 4), **m.get("more", {})})
    one = []
    for s in shots:
        file = f"oneshots/{s['position']}/{a.slug}_{s['position']}_{s['name']}.wav"
        sf.write(out / file, s["audio"], SR, subtype="PCM_24")
        one.append({"file": file, "position": s["position"], "name": s["name"], "seconds": round(len(s["audio"]) / SR, 3), "volume": round(s["volume"], 4)})
    index = out / f"{kind}.json"
    index.write_text(json.dumps({"carsynth": __version__, kind: a.name, "slug": a.slug, "sample_rate": SR, "simulated": True, **extra, "loops": rows, "oneshots": one}, indent=1))
    path = out / f"{a.slug}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in [out / r["file"] for r in rows + one] + [index]:
            z.write(p, p.relative_to(out))
    return path


def _shot(audio, position, name, loops, against_db):
    """A one-shot at full scale, with the volume that puts its loudest 20 ms against_db over the loudest loop of its place."""
    audio = audio / np.abs(audio).max() * PEAK
    top = max(m["volume"] * 10 ** (loudness_db(m["audio"], SR) / 20) for m in loops if m["position"] == position)
    w = int(0.02 * SR)
    loud = max(loudness_db(audio[i:i + w], SR) for i in range(0, len(audio) - w, w // 2))
    return {"position": position, "name": name, "audio": audio, "volume": min(1.0, top * 10 ** ((against_db - loud) / 20))}


def build_supercharger(folder: Path) -> Path:
    s = load_supercharger(folder)
    made = []
    for load in ("on", "off"):
        for i, rpm in enumerate(s.rpms):
            sounds, exact = blower_loop(s, rpm, load, i)
            made += [{"position": p, "load": load, "rpm": exact, "name": f"{load}_{round(exact):05d}", "audio": y,
                      "more": {"blower_rpm": round(exact * s.ratio, 1)}} for p, y in sounds.items()]
    silent = sorted({round(m["rpm"]) for m in made if not np.std(m["audio"]) > 0})
    if silent:
        raise ManifestError(f"supercharger.yaml: nothing audible is left at {silent} rpm, the whine lies above hearing there; add some growl or air")
    _levels(made, 9.0, None)
    near = 4.0 if s.lobes else 0.0           # outside, an exhaust at full throttle hides rotors
    _volumes(made, {"exterior": s.under_engine_db - near, "interior": s.under_engine_db}, {"exterior": 0.6 if s.lobes else VOLUME_SHARE, "interior": VOLUME_SHARE})
    shots = [_shot(bypass(s, p, v), p, f"bypass{v}", made, BYPASS_DB[bool(s.lobes)]) for p in POSITIONS for v in (1, 2, 3)]
    return _write(Path(folder), "supercharger", s, made, shots, {"ratio": s.ratio})


def gears_of(box: dict) -> dict:
    """What a game multiplies its RPM by to find the loop of every gear."""
    across = box["input"][0] / box["input"][1] if "input" in box else 1.0             # turns of the input shaft per turn of the layshaft
    rows = []
    for i, p in enumerate(box["gears"], 1):
        if p == "direct":
            rows.append({"gear": i, "ratio": 1.0, "pitch": None})
        else:
            rows.append({"gear": i, "ratio": round(across * p[0] / p[1], 4), "pitch": round(p[1] / across / REF_TEETH, 5)})
    out = {"gears": rows}
    if "input" in box:
        out["input_pitch"] = round(box["input"][1] / REF_TEETH, 5)
    if "final" in box:
        out["final"] = {"ratio": round(box["final"][0] / box["final"][1], 4), "pitch": round(box["final"][1] / REF_TEETH, 5)}
    return out


def build_gearbox(folder: Path) -> Path:
    g = load_gearbox(folder)
    made = []
    for load in ("on", "off"):
        for i, rpm in enumerate(g.rpms):
            sounds, exact = gear_loop(g, rpm, load, i)
            made += [{"position": p, "load": load, "rpm": exact, "name": f"{load}_{round(exact):05d}", "audio": y} for p, y in sounds.items()]
    _levels(made, 6.0, 8.0)
    _volumes(made, dict.fromkeys(POSITIONS, g.under_engine_db), dict.fromkeys(POSITIONS, VOLUME_SHARE))
    top = {p: max(m["volume"] * 10 ** (loudness_db(m["audio"], SR) / 20) for m in made if m["position"] == p) for p in POSITIONS}
    rattles = []
    for i, c in enumerate(int(c) for c in g.rattle_cylinders):
        sounds, exact = rattle_loop(g, c, i)
        for p, y in sounds.items():
            y = y * min(0.1 / np.std(y), PEAK / np.abs(y).max())
            rattles.append({"position": p, "load": "neutral", "rpm": exact, "name": f"rattle_{c}cyl", "audio": y, "natural_db": -24.0,
                            "volume": top[p] * 10 ** ((-17.0 - loudness_db(y, SR)) / 20), "more": {"cylinders": c}})
    shots = [_shot(shift(g, up, v, p), p, f"shift_{'up' if up else 'down'}{v}", made, 3.0 if up else 1.0) for p in POSITIONS for up in (True, False) for v in (1, 2, 3)]
    return _write(Path(folder), "gearbox", g, made + rattles, shots, {"boxes": {k: gears_of(b) for k, b in g.boxes.items()}})
