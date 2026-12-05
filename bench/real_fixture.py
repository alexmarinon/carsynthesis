"""Real-audio fixture: RPM-labelled loops of one four-cylinder car, engine-bay and exhaust microphones.

Played back like a game engine along a known RPM trajectory, they give real timbre with exact RPM truth.
Fetch the audio with bench/fetch_real.sh (it is never committed).
"""
from __future__ import annotations

import hashlib
import re
from types import SimpleNamespace

import numpy as np
import soundfile as sf

import common
from carsynth.testing import synth_engine as se

REAL = common.CACHE / "real"
SR = common.SR
LABEL_SCALE = 44100.0 / 48000.0   # the file names overstate RPM by exactly this ratio (measured on all 29 loops)
MICS = {"eng": "engine_bay", "exh": "exhaust"}


def available() -> bool:
    return REAL.exists() and any(REAL.glob("vns_*.wav"))


def cycle_rpm(y: np.ndarray, sr: int, guess: float, span: float = 0.03) -> float:
    """RPM of a steady recording: best harmonic comb on the 720-degree cycle frequency near the guess."""
    x = y[: 4 * sr] * np.hanning(min(len(y), 4 * sr))
    nfft = 1 << 21
    spec = np.abs(np.fft.rfft(x, nfft))
    best, best_s = guess, -1.0
    for r in guess * (1 + np.linspace(-span, span, 1201)):
        fc = r / 120.0
        s = spec[np.round(np.arange(1, int(3000.0 / fc) + 1) * fc * nfft / sr).astype(int)].sum()
        if s > best_s:
            best, best_s = r, s
    return float(best)


def load_bank(mic: str) -> list[dict]:
    bank = []
    for f in sorted(REAL.glob(f"vns_{mic}_*.wav")):
        y, sr = sf.read(f, dtype="float64")
        assert sr == SR
        label = float(re.search(r"_(\d+)\.wav$", f.name).group(1))
        bank.append({"label": label, "rpm": cycle_rpm(y, sr, label * LABEL_SCALE), "y": y, "file": f.name})
    return sorted(bank, key=lambda b: b["rpm"])


def _read(y: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Circular Catmull-Rom read."""
    n = len(y)
    i = np.floor(pos).astype(np.int64)
    t = pos - i
    p0, p1, p2, p3 = y[(i - 1) % n], y[i % n], y[(i + 1) % n], y[(i + 2) % n]
    return p1 + 0.5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)))


def play(bank: list[dict], rpm: np.ndarray, gain: float = 0.5) -> np.ndarray:
    """Each loop read at rate rpm / loop_rpm, equal-power crossfade between neighbours in log-RPM."""
    rpm = np.asarray(rpm, np.float64)
    where = np.interp(np.log(rpm), np.log([b["rpm"] for b in bank]), np.arange(len(bank)))
    out = np.zeros(len(rpm))
    for k, b in enumerate(bank):
        w = np.clip(1.0 - np.abs(where - k), 0.0, 1.0)
        on = w > 0
        if not on.any():
            continue
        pos = np.cumsum(rpm / b["rpm"])
        out[on] += np.sin(0.5 * np.pi * w[on]) * _read(b["y"], pos[on])
    return (gain * out).astype(np.float32)


def engine(bank: list[dict]) -> SimpleNamespace:
    return SimpleNamespace(idle_rpm=bank[0]["rpm"], redline_rpm=bank[-1]["rpm"] * 0.985)


def hints(bank: list[dict], kind: str, position: str) -> dict:
    return {"cylinders": 4, "layout": "i4", "idle_rpm": float(round(bank[0]["rpm"] / 50.0) * 50),
            "redline_rpm": float(round(bank[-1]["rpm"] / 100.0) * 100), "kind": kind, "position": position}


def _profile(bank, kind: str, seed: int, **kw) -> se.Profile:
    eng = engine(bank)
    if kind == "idle":
        return se.profile_idle(eng, seed=seed, **kw)
    if kind == "rev":
        return se.profile_blips(eng, seed=seed, **kw)
    if kind == "sweep":
        return se.profile_sweep(eng, seed=seed, **kw)
    if kind == "hold":
        return se.profile_holds(eng, seed=seed, **kw)
    raise ValueError(kind)


def make_clip(mic: str, kind: str, seed: int = 1, mp3: bool = True, **kw) -> dict:
    """A clip in the shape of common.make_clip, with real timbre and exact truth."""
    key = repr([mic, kind, seed, mp3, sorted(kw.items())])
    tag = f"real_{mic}_{kind}_s{seed}_" + hashlib.sha1(key.encode()).hexdigest()[:8]
    npz = common.CACHE / f"{tag}.npz"
    bank = load_bank(mic)
    if npz.exists():
        z = np.load(npz)
        y, rpm = z["y"], z["rpm"]
    else:
        prof = _profile(bank, kind, seed, **kw)
        rpm = np.clip(prof.rpm, bank[0]["rpm"], bank[-1]["rpm"])
        y = play(bank, rpm)
        if mp3:
            y = common.mp3_roundtrip(y, SR, tag)
        np.savez(npz, y=y, rpm=rpm)
    n = len(y)
    return {"name": tag, "y": y, "sr": SR, "true_rpm": rpm, "true_load": np.full(n, 0.5), "true_state": np.full(n, 2, np.int8),
            "engine": "real_i4", "kind": kind, "position": MICS[mic], "hints": hints(bank, kind, MICS[mic])}


def loop_clip(mic: str, entry: dict, dur: float = 5.0) -> dict:
    """One original loop tiled to a steady 'hold' recording (untouched real audio)."""
    bank = load_bank(mic)
    y = np.tile(entry["y"], int(np.ceil(dur * SR / len(entry["y"])))).astype(np.float32)[: int(dur * SR)] * 0.5
    n = len(y)
    return {"name": f"real_{mic}_loop_{int(entry['label'])}", "y": y, "sr": SR, "true_rpm": np.full(n, entry["rpm"]),
            "true_load": np.full(n, 0.5), "true_state": np.full(n, 2, np.int8), "engine": "real_i4", "kind": "hold",
            "position": MICS[mic], "hints": hints(bank, "hold", MICS[mic])}
