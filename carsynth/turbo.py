"""Turbocharger sounds that belong to no car: `carsynth turbo turbos/<slug>` renders them from turbo.yaml.

Spool loops at a ladder of shaft speeds, each holding whole shaft turns, so its tones close exactly at the seam: the once-
per-turn whine, the compressor blades passing (the whistle), and the rush of air. Every part is made in the frequency
domain on the bins of the loop, which makes it periodic by construction. Plus two one-shots: blow-off valve and flutter.
"""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from . import __version__
from .manifest import ManifestError
from .virtual import numbers, read_yaml

SR = 48000
PEAK = 10 ** (-1 / 20)


@dataclass(frozen=True)
class Turbo:
    name: str
    slug: str
    max_krpm: float                                   # shaft speed at full boost
    blades: int = 6                                   # full blades of the compressor wheel; splitters pass at twice that
    krpm: tuple = ()                                  # shaft speeds of the ladder
    whine: float = 1.0                                # once per turn
    whistle: float = 0.6                              # blades passing
    air: float = 0.8
    loop_seconds: float = 3.0
    seed: int = 1


def load(folder: Path) -> Turbo:
    raw = read_yaml(Path(folder) / "turbo.yaml")
    names = {f.name for f in fields(Turbo)}
    lost = {"name", "slug", "max_krpm", "krpm"} - set(raw)
    if set(raw) - names or lost:
        raise ManifestError(f"turbo.yaml: unknown {sorted(map(str, set(raw) - names))}, missing {sorted(lost)}; the fields are {sorted(names)}")
    numbers(raw, "turbo.yaml", ("max_krpm", "blades", "whine", "whistle", "air", "loop_seconds", "seed"), ("krpm",))
    t = Turbo(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})
    if not t.krpm or list(t.krpm) != sorted(set(t.krpm)) or not 5 <= t.krpm[0] or t.krpm[-1] > t.max_krpm:
        raise ManifestError("turbo.yaml: krpm must rise from at least 5 to at most max_krpm")
    if len({round(k) for k in t.krpm}) != len(t.krpm):
        raise ManifestError("turbo.yaml: two speeds in krpm round to the same thousand, which names their files")
    if not 0.5 <= t.loop_seconds <= 30 or int(t.blades) != t.blades or t.blades < 3 or int(t.seed) != t.seed or not t.whine + t.whistle + t.air > 0:
        raise ManifestError("turbo.yaml: loop_seconds 0.5 to 30, blades a whole number from 3, a whole seed, and some of whine, whistle or air")
    return replace(t, seed=int(t.seed))


def _noise(n, rng, shape):
    """Periodic noise with the magnitude `shape(f)`."""
    f = np.fft.rfftfreq(n, 1 / SR)
    s = shape(np.maximum(f, 1.0)) * np.exp(2j * np.pi * rng.random(len(f)))
    s[0] = 0
    y = np.fft.irfft(s, n)
    return y / (np.std(y) + 1e-12)


def _band(f, centre, octaves):
    return np.exp(-0.5 * (np.log2(f / centre) / octaves) ** 2)


def _slow(n, rng, hz):
    """Periodic slow random movement, unit variance."""
    return _noise(n, rng, lambda f: (f < hz).astype(float))


def spool_loop(t: Turbo, krpm: float, index: int) -> tuple:
    """(audio, exact shaft speed in rpm, seconds)."""
    n = int(round(t.loop_seconds * SR))
    turns = 2 * round(krpm * 1000 / 60 * n / SR / 2)                                    # even, so the half order closes too
    hz = turns * SR / n
    x = krpm / t.max_krpm
    rng = np.random.default_rng([t.seed, index])
    turn = 2 * np.pi * turns * np.arange(n) / n
    wob = 0.9 * _slow(n, rng, 5.0)                    # shaft speed breathes a little: phase drift that returns to its start
    def tone(order, width):
        if order * hz > 0.42 * SR:
            return np.zeros(n)
        drift = order * 0.35 * wob + width * _slow(n, rng, 25.0)
        return np.sin(order * turn + drift + 2.4 * order) * (1 + 0.18 * _slow(n, rng, 9.0))
    whine = tone(1, 0.25) + 0.30 * tone(2, 0.4) + 0.10 * tone(3, 0.5) + 0.12 * tone(0.5, 0.8)
    whistle = tone(t.blades, 0.9) + 0.45 * tone(2 * t.blades, 1.2) + 0.25 * (tone(t.blades - 1, 1.0) + tone(t.blades + 1, 1.0))
    rush = _noise(n, rng, lambda f: _band(f, 900 + 2600 * x, 1.0) + 0.5 * _band(f, 5200 + 3500 * x, 0.55) + 0.25 * _band(f, t.blades * hz, 0.16))
    rush = rush * (1 + 0.10 * _slow(n, rng, 14.0))
    y = 0.30 * t.whine * whine * (1.3 - 0.3 * x) + 0.36 * t.whistle * whistle + 0.62 * t.air * rush * (0.7 + 0.3 * x)
    return y * x ** 2, hz * 60, n / SR                # the sound of a compressor grows steeply with its speed


def _duct(x, hz=(230.0, 610.0, 1020.0, 1480.0, 1950.0, 2710.0, 3600.0), rng=None):
    """What the intake pipe and airbox make of a sound: its own few resonances, and the space under the bonnet."""
    y = 0.35 * x
    for i, f in enumerate(hz):
        f = f * (1 + 0.03 * rng.standard_normal())
        r = np.exp(-np.pi * (45 + 0.09 * f) / SR)
        y = y + 0.9 / (1 + 0.25 * i) * signal.lfilter([1 - r, 0, r - 1], [1, -2 * r * np.cos(2 * np.pi * f / SR), r * r], x) * 6
    m = int(0.045 * SR)
    room = rng.standard_normal(m) * np.exp(-np.arange(m) / (0.009 * SR)) * (rng.random(m) < 0.06)
    room[:int(0.0012 * SR)] = 0
    return y + 0.5 * signal.fftconvolve(y, room / np.sqrt(np.sum(room ** 2)))[:len(y)]


def _shaft(t, s, share, fade, rng):
    """The wheel running down: a thin, unsteady whistle."""
    w = np.interp(s, np.linspace(0, s[-1], 60), rng.standard_normal(60))
    f = share * t.max_krpm * 1000 / 60 * np.exp(-s / fade) * (1 + 0.012 * w)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * (1 + 0.35 * np.interp(s, np.linspace(0, s[-1], 90), rng.standard_normal(90)))


def blow_off(t: Turbo) -> np.ndarray:
    """The valve opens: a burst of air whose pitch falls as the pressure goes, with the whistle running down under it."""
    rng = np.random.default_rng([t.seed, 100])
    n = int(1.1 * SR)
    s = np.arange(n) / SR
    left = np.exp(-s / 0.20)
    hop, size = 256, 1024
    win = np.hanning(size + 1)[:-1]
    white = rng.standard_normal(n + 2 * size)
    f = np.maximum(np.fft.rfftfreq(size, 1 / SR), 1)
    out = np.zeros(n + 2 * size)
    for i in range(0, n + size, hop):
        p = left[min(i, n - 1)]
        g = _band(f, 1300 + 3600 * p, 0.95) + 0.35 * _band(f, 6500 + 2500 * p, 0.6) + 0.25 * _band(f, 420, 0.8)
        out[i:i + size] += win * np.fft.irfft(np.fft.rfft(white[i:i + size]) * g, size)
    air = _duct(out[size // 2:size // 2 + n], rng=rng)
    rough = np.interp(s, np.arange(0, 1.2, 0.007), rng.standard_normal(len(np.arange(0, 1.2, 0.007))))
    env = (1 - np.exp(-s / 0.005)) * (left + 0.22 * np.exp(-s / 0.45)) * (1 + 0.22 * rough)
    y = air / np.std(air[:SR // 4]) * env + 0.07 * _shaft(t, s, 0.72, 1.1, rng) * np.exp(-s / 0.30) * (1 - np.exp(-s / 0.01))
    return _ends(y)


def flutter(t: Turbo) -> np.ndarray:
    """Throttle shut with nowhere for the air to go: it slams back through the wheel, a row of chuffs that slows and dies."""
    rng = np.random.default_rng([t.seed, 101])
    n = int(1.25 * SR)
    s = np.arange(n) / SR
    y = np.zeros(n)
    at, gap, k = 0.012, 0.043, 0
    while at < 0.98:
        i, m = int(at * SR), int(0.09 * SR)
        u = np.arange(min(m, n - i)) / SR
        lvl = np.exp(-at / 0.38) * (1 + 0.16 * rng.standard_normal()) * (0.7 if k == 0 else 1.0)
        f0 = (2100 - 800 * at) * (1 + 0.10 * rng.standard_normal())
        hard = _noise(m, rng, lambda f: _band(f, f0, 0.8) + 0.30 * _band(f, 2.6 * f0, 0.6))[:len(u)]
        soft = _noise(m, rng, lambda f: _band(f, 0.45 * f0, 0.9) + 0.5 * _band(f, 190.0, 0.6))[:len(u)]
        rise = 0.0015 + 0.002 * rng.random()
        y[i:i + len(u)] += lvl * ((1 - np.exp(-u / rise)) * (hard * np.exp(-u / 0.010) + 0.6 * soft * np.exp(-u / (0.020 + 0.008 * rng.random()))))
        at += gap * (1 + 0.07 * rng.standard_normal())
        gap *= 1.055
        k += 1
    y = _duct(y, rng=rng)
    y = y / np.abs(y).max() + 0.012 * _shaft(t, s, 0.8, 0.9, rng) * np.exp(-s / 0.4) * (1 - np.exp(-s / 0.01))
    return _ends(y)


def _ends(y, fade_s=0.08):
    k = int(fade_s * SR)
    y = y.copy()
    y[-k:] *= np.cos(np.linspace(0, np.pi / 2, k)) ** 2
    return y - np.mean(y) * np.hanning(len(y)) * 2


def build(folder: Path) -> Path:
    """Write out/loops, out/oneshots, out/turbo.json and the zip; returns the zip."""
    folder = Path(folder)
    t = load(folder)
    made = [(k, *spool_loop(t, k, i)) for i, k in enumerate(t.krpm)]
    silent = [k for k, y, _, _ in made if not np.std(y) > 0]
    if silent:
        raise ManifestError(f"turbo.yaml: nothing audible is left at {silent} thousand rpm, the whistle lies above hearing there; add some whine or air")
    out = folder / "out"
    for d in ("loops", "oneshots"):
        (out / d).mkdir(parents=True, exist_ok=True)
        for p in (out / d).glob("*.wav"):
            p.unlink()
    for old in out.glob("*.zip"):
        old.unlink()
    rms = min(PEAK / (np.abs(y).max() / np.std(y)) for _, y, _, _ in made)          # one level for all that no peak passes
    rows, loudest = [], max(np.std(y) for _, y, _, _ in made)
    for k, y, rpm, secs in made:
        name = f"loops/{t.slug}_spool_{round(k):03d}krpm.wav"
        sf.write(out / name, y * rms / np.std(y), SR, subtype="PCM_24")
        rows.append({"file": name, "shaft_rpm": round(rpm, 3), "spool": round(rpm / 1000 / t.max_krpm, 4), "seconds": secs,
                     "natural_db": round(20 * np.log10(np.std(y) / loudest), 2)})
    shots = []
    for name, y in (("blow_off", blow_off(t)), ("flutter", flutter(t))):
        path = f"oneshots/{t.slug}_{name}.wav"
        sf.write(out / path, y / np.abs(y).max() * PEAK, SR, subtype="PCM_24")
        shots.append({"file": path, "name": name, "seconds": round(len(y) / SR, 3)})
    (out / "turbo.json").write_text(json.dumps({"carsynth": __version__, "turbo": t.name, "slug": t.slug, "max_shaft_rpm": t.max_krpm * 1000,
                                                "sample_rate": SR, "loops": rows, "oneshots": shots}, indent=1))
    path = out / f"{t.slug}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in [out / r["file"] for r in rows + shots] + [out / "turbo.json"]:
            z.write(p, p.relative_to(out))
    return path
