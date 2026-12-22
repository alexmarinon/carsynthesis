"""Recordings of an engine nobody recorded: `carsynth simulate cars/<slug>` renders them from the geometry in virtual.yaml.

Every exhaust valve opening sends a blowdown pulse down its own header pipe. Length and loss of that pipe decide when and
how strongly it reaches the collector; a turbine, a cat-back pipe that rings between its ends, a muffler and the open tip
follow. The result is written to raw/ as steady clips at known RPM, with a car.yaml that labels them, and then goes
through the same pipeline as a real recording. Deterministic: the same virtual.yaml gives the same files.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from scipy import signal

from .manifest import LAYOUTS, ManifestError

SR = 48000
MIC = {"exhaust": (0.0, 0.0), "exterior": (0.35, -26.0)}     # share of ground reflection, level of the valve gear (dB)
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
    seed: int = 1
    rpms: tuple = ()
    positions: tuple = ("exhaust",)
    seconds: float = 6.0


def read_yaml(path: Path) -> dict:
    """The mapping in a small settings file, its lists checked for numbers and its slug for a plain file name."""
    if not path.exists():
        raise ManifestError(f"no {path.name} in {path.parent}")
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as err:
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
        raise ManifestError(f"virtual.yaml: unknown {sorted(set(raw) - names)}; choose from {sorted(names)}")
    lost = {"name", "slug", "layout", "idle_rpm", "redline_rpm", "firing_order", "header_m", "rpms"} - set(raw)
    if lost:
        raise ManifestError(f"virtual.yaml needs {sorted(lost)}")
    numbers(raw, "virtual.yaml", ("idle_rpm", "redline_rpm", "header_loss_db_per_m", "exhaust_m", "muffler", "rasp", "seed", "seconds"), ("rpms", "firing_deg"))
    if not isinstance(raw["header_m"], dict) or not isinstance(raw["firing_order"], list) or not all(
            isinstance(v, (int, float)) and 0 < v < 10 for v in raw["header_m"].values()):
        raise ManifestError("virtual.yaml: firing_order is a list of cylinders, header_m gives each its pipe length in metres")
    e = VirtualEngine(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})
    if e.layout.startswith("rotary"):
        raise ManifestError("virtual.yaml: rotary engines cannot be simulated, only four-strokes")
    if e.exhaust_m < 0.5 or e.muffler > 1 or e.rasp > 2 or e.seconds < 3 or e.idle_rpm < 300 or int(e.seed) != e.seed:
        raise ManifestError("virtual.yaml: exhaust_m from 0.5, muffler up to 1, rasp up to 2, seconds from 3, idle_rpm from 300, a whole seed")
    if len({round(r) for r in e.rpms}) != len(e.rpms):
        raise ManifestError("virtual.yaml: rpms lists the same speed twice")
    if e.layout not in LAYOUTS:
        raise ManifestError(f"virtual.yaml: layout '{e.layout}' not in {sorted(LAYOUTS)}")
    if set(e.header_m) != set(e.firing_order) or len(set(e.firing_order)) != len(e.firing_order):
        raise ManifestError("virtual.yaml: header_m needs the pipe length of every cylinder in firing_order, each named once")
    if e.firing_deg and len(e.firing_deg) != len(e.firing_order):
        raise ManifestError("virtual.yaml: firing_deg needs one angle per cylinder")
    if not isinstance(e.positions, tuple) or not e.positions or set(e.positions) - set(MIC):
        raise ManifestError(f"virtual.yaml: positions can be {sorted(MIC)}")
    if not 0 < e.idle_rpm < min(e.rpms) or max(e.rpms) > 1.05 * e.redline_rpm:
        raise ManifestError("virtual.yaml: rpms must lie between idle and redline")
    return e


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


def _absorb(x, f0, q, db):
    """Broad dip: the packing of a muffler takes most out of the middle."""
    w, a = 2 * np.pi * f0 / SR, 10 ** (db / 40)
    al = np.sin(w) / (2 * q)
    b, c = np.array([1 + al * a, -2 * np.cos(w), 1 - al * a]), np.array([1 + al / a, -2 * np.cos(w), 1 - al / a])
    return signal.lfilter(b / c[0], c / c[0], x)


def _scatter(x, delays_ms=(0.71, 1.63, 2.9, 4.3), g=0.45):
    """Baffles and bends send a pulse on in many small pieces: same spectrum, softer peaks (a chain of all-passes)."""
    for ms in delays_ms:
        d = int(ms * 1e-3 * SR)
        b, a = np.zeros(d + 1), np.zeros(d + 1)
        b[0], b[d], a[0], a[d] = -g, 1.0, 1.0, -g
        x = signal.lfilter(b, a, x)
    return x


def _wander(n, rng, depth):
    if depth <= 0:
        return np.zeros(n)
    m = n // 480 + 40
    w = signal.sosfiltfilt(signal.butter(2, 0.8 / 50.0, output="sos"), rng.standard_normal(m))
    return np.interp(np.arange(n) / 480.0, np.arange(m), depth * w / np.std(w))


def _firings(phase, deg):
    """Sample positions at which the crank (phase in revolutions) passes `deg` of its 720-degree cycle."""
    cyc = np.arange(np.ceil(phase[0] / 2 - deg / 720), np.floor(phase[-1] / 2 - deg / 720) + 1)
    return np.interp(2 * (cyc + deg / 720), phase, np.arange(len(phase)))


def render(e: VirtualEngine, rpm: np.ndarray, load: np.ndarray, position: str = "exhaust", seed: int = 0,
           fired: np.ndarray | None = None) -> np.ndarray:
    """Sound at the microphone for per-sample RPM and load (0 closed throttle .. 1 full)."""
    build = np.random.default_rng(1000 + e.seed)               # the engine: its cylinders never quite match
    rng = np.random.default_rng([e.seed, seed])                # the take
    n = len(rpm)
    fired = np.ones(n) if fired is None else fired
    phase = np.cumsum(rpm) / 60.0 / SR + 1e-9
    k = len(e.firing_order)
    degs = e.firing_deg or tuple(720.0 * i / k for i in range(k))
    strength, late = 1 + 0.05 * build.standard_normal(k), 1.5 * build.standard_normal(k)
    shortest = min(e.header_m.values())
    flow, tick = np.zeros(n + SR), np.zeros(n)
    for i, (cyl, deg) in enumerate(zip(e.firing_order, degs)):
        at = _firings(phase, (deg + EVO_DEG) % 720.0)
        ix = np.clip(at.astype(int), 0, n - 1)
        r, ld, burns = np.maximum(rpm[ix], 60.0), load[ix], fired[ix]
        slack = np.where(ld < 0.05, 0.13, 0.03 + 0.09 * np.exp(-ld / 0.15))          # closed throttle and idle burn unevenly
        amp = strength[i] * (1 + slack * rng.standard_normal(len(at))) * (0.18 + 0.82 * ld ** 0.75) * (0.10 + 0.90 * burns)
        c = 540.0 + 110.0 * ld                                                       # hotter gas under load is faster
        extra = e.header_m[cyl] - shortest
        start = at + e.header_m[cyl] / c * SR + (late[i] + 6 * slack * rng.standard_normal(len(at))) / 360 * 60 / r * SR
        gain = 10 ** (-e.header_loss_db_per_m * extra / 20)
        steep = np.clip(r / 2000, 0.4, 4.0) ** (0.5 + 0.9 * ld)                      # more flow, steeper fronts
        rise = (0.60 - 0.36 * ld ** 0.5) / steep * (1 + 1.3 * extra) * 1e-3 * SR      # a long pipe rounds them off
        decay = (0.0011 + 0.55 * 60 / r * 40 / 360) * SR
        hump = 60 / r * 170 / 360 * SR
        for s, a, up, down, h in zip(start, amp * gain, rise, decay, hump):
            j = int(np.ceil(s))
            m = int(min(max(9 * down, 1.2 * h), len(flow) - j))
            if m <= 0:
                continue
            t = np.arange(j, j + m) - s
            y = (1 - np.exp(-t / up)) * np.exp(-t / down) + 0.30 * np.sin(np.pi * np.clip(t / h, 0, 1)) ** 2
            flow[j:j + m] += a * y
        np.add.at(tick, ix, 0.5 + 0.5 * ld)
    flow = flow[:n]
    speed = np.clip(rpm / e.redline_rpm, 0, 1.2)
    gust = flow / (np.percentile(flow, 99.5) + 1e-9)
    hiss = _onepole(_sos(rng.standard_normal(n), [350.0, 9000.0], "band"), 3500.0)
    x = flow - _onepole(flow, 12.0)
    if e.turbo:                                                                      # the turbine rounds the pulses and adds hiss
        x = 0.6 * _onepole(x, 1800.0) + 0.4 * x
    peak = np.percentile(np.abs(x), 99.5) + 1e-9
    x = x + peak * hiss * np.clip(gust, 0, 1.5) ** 1.5 * (0.05 + 0.24 * load) * (0.14 + 1.4 * speed ** 2)
    drive = e.rasp * (0.25 + 0.75 * load)
    x = x + drive * 0.45 * peak * np.tanh(1.5 * x / peak) ** 2 * (x > 0)             # steepening of strong pulses
    c = 430.0 + 90.0 * float(np.mean(load))
    x = _pipe(x, e.exhaust_m, c, 0.42 - 0.12 * e.muffler, 420.0)
    x = _pipe(x, 0.55 + 0.25 * e.muffler, c, 0.25, 1500.0)                           # tail section behind the muffler
    x = _absorb(_scatter(x), 750.0, 0.6, -13.0 * e.muffler)
    soft = _onepole(x, 2600.0)
    x = (1 - e.muffler) * x + e.muffler * soft
    out = 0.10 * x + (x - _onepole(x, 1100.0))                                        # an open tip radiates highs better than lows
    ground, gear_db = MIC[position]
    if ground:
        out = _onepole(out, 7000.0)
        d = int(0.0021 * SR)
        out[d:] += ground * _onepole(out[:-d], 3500.0)
    if gear_db > -90 and position != "exhaust":
        gear = _sos(tick, [1200.0, 6500.0], "band") + 0.02 * _sos(rng.standard_normal(n), [800.0, 6000.0], "band") * (0.3 + speed)
        out = out + 10 ** (gear_db / 20) * gear / (np.std(gear) + 1e-12) * np.std(out) * 1.0
    return _sos(out, 24.0, "high", 4)


def steady(e: VirtualEngine, rpm: float, ld: float, position: str, seed: int, seconds: float) -> np.ndarray:
    n = int((seconds + 0.5) * SR)
    rng = np.random.default_rng([e.seed, seed, 7])
    wob = _wander(n, rng, 0.006 if rpm <= e.idle_rpm else 0.0015)
    return render(e, rpm * (1 + wob), np.full(n, ld), position, seed)[SR // 2:]


def cold_start(e: VirtualEngine, position: str = "exhaust") -> tuple:
    """(sound, seconds at which it fires, the RPM it settles at)."""
    rng = np.random.default_rng([e.seed, 99])
    lead, crank, run = int(0.6 * SR), int(0.95 * SR), int(8.5 * SR)
    t = np.arange(run) / SR
    comp = len(e.firing_order) / 2 * 190 / 60
    rc = 190 * (1 + 0.16 * np.sin(2 * np.pi * comp * np.arange(crank) / SR))
    rr = e.idle_rpm * (1 + 1.15 * (1 - np.exp(-t / 0.16)) * np.exp(-np.clip(t - 0.45, 0, None) / 1.1)) * (1 - 0.7 * np.exp(-t / 0.10))
    rpm = np.concatenate([np.full(lead, 0.0), rc, rr * (1 + _wander(run, rng, 0.007))])
    load = np.concatenate([np.zeros(lead + crank), 0.10 + 0.16 * np.exp(-t / 0.45)])
    fired = np.concatenate([np.zeros(lead + crank), np.ones(run)])
    y = render(e, rpm, load, position, 98, fired)
    s = np.arange(len(rpm)) / SR - (lead + crank) / SR          # the starter turns on until the engine outruns it
    cr = np.clip((s + crank / SR) / 0.01, 0, 1) * np.clip((0.30 - s) / 0.14, 0, 1)
    mesh = 2 * np.pi * np.cumsum(np.concatenate([np.zeros(lead), rc, 190.0 * (1 + 0.9 * np.minimum(t, 0.3))]) / 60 * 125) / SR
    whirr = sum(a * np.sin(m * mesh + m) for m, a in ((1, 1.0), (2, 0.7), (3, 0.35), (5, 0.2)))
    whirr = _sos(whirr * (0.75 + 0.25 * np.sin(2 * np.pi * comp * np.arange(len(rpm)) / SR)) + 0.8 * rng.standard_normal(len(rpm)), [250.0, 5000.0], "band")
    return y + 0.35 * np.std(y[-3 * SR:]) * whirr / (np.std(whirr) + 1e-12) * cr, (lead + crank) / SR, e.idle_rpm


def _clip(name, position, kind, seconds, rpm):
    at = [[round(0.05 + 0.1 * i, 2), round(rpm)] for i in range(int(seconds * 10))]      # close enough to leave the tracker no choice of order
    return (f"  - {{file: raw/{name}, position: {position}, kind: {kind}, rpm_hint: {{min: {0.9 * rpm:.0f}, max: {1.1 * rpm:.0f}}}, "
            f"anchors: {at}, guide: true, checked: true, notes: \"simulated, RPM exact by construction\"}}\n")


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
            takes.append((name, steady(e, r, ld, pos, i, e.seconds)))
            clips += _clip(name, pos, kind, e.seconds, r)
    y, fire, idle = cold_start(e, main)
    takes.append((f"sim_{main}_start.flac", y))
    clips += (f"  - {{file: raw/sim_{main}_start.flac, position: {main}, kind: cold_start, anchors: [[{len(y) / SR - 1.5:.1f}, {idle:.0f}]], "
              "notes: \"simulated\"}\n")
    peak = max(np.abs(y).max() for _, y in takes)              # one gain for all, so levels stay as rendered
    for name, y in takes:
        sf.write(raw / name, y * 0.89 / peak, SR, subtype="PCM_24")
    path = car_dir / "car.yaml"
    path.write_text(
        "# Written by `carsynth simulate` from virtual.yaml; change that file, not this one.\n"
        f"car:\n  name: {json.dumps(str(e.name), ensure_ascii=False)}\n  slug: {json.dumps(str(e.slug))}\nengine:\n  layout: {e.layout}\n  cylinders: {len(e.firing_order)}\n"
        f"  idle_rpm: {e.idle_rpm:.0f}\n  redline_rpm: {e.redline_rpm:.0f}\nclips:\n{clips}"
        f"output:\n  rpms: {[int(r) for r in e.rpms]}\n  loads: [\"on\", \"off\"]\n  loop_seconds: [2.0, 4.0]\n  level: equal\n"
        f"derive:\n  - {{position: interior, from: {main}, method: preset}}\n")
    return path
