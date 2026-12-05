"""Shared benchmark plumbing: synthetic cases, mp3 round trip, caching."""
from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from carsynth.testing import synth_engine as se

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "_cache"
RESULTS = ROOT / "_results"
SR = se.SR
LAYOUT_ALIAS: dict = {}


def load_impl(spec: str):
    """'pkg.module:function' -> callable. Repo root is put on sys.path."""
    root = str(ROOT.parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def mp3_roundtrip(y: np.ndarray, sr: int, tag: str, bitrate="160k") -> np.ndarray:
    """Encode to mp3 and decode back, time-aligned to the original."""
    CACHE.mkdir(exist_ok=True)
    wav, mp3 = CACHE / f"{tag}.wav", CACHE / f"{tag}.mp3"
    sf.write(wav, np.clip(y, -1, 1), sr, subtype="PCM_16")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-c:a", "libmp3lame", "-b:a", bitrate, str(mp3)],
                   check=True)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp3), "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"],
                         check=True, capture_output=True).stdout
    d = np.frombuffer(raw, np.float32)
    seg = slice(sr, min(len(y), len(d), 6 * sr))
    a, b = y[seg], d[seg]
    n = 1 << int(np.ceil(np.log2(len(a) * 2)))
    xc = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)
    lag = int(np.argmax(xc))
    lag = lag - n if lag > n // 2 else lag
    d = d[lag:] if lag >= 0 else np.concatenate([np.zeros(-lag, np.float32), d])
    out = np.zeros(len(y), np.float32)
    m = min(len(y), len(d))
    out[:m] = d[:m]
    wav.unlink()
    return out


def hints_for(engine: str, kind: str, position: str) -> dict:
    eng = se.ENGINES[engine]
    return {
        "cylinders": eng.cylinders,
        "layout": LAYOUT_ALIAS.get(engine, engine),
        "idle_rpm": float(round(eng.idle_rpm / 50.0) * 50),
        "redline_rpm": float(eng.redline_rpm),
        "kind": kind,
        "position": position,
    }


def make_clip(engine: str, kind: str, position: str, seed: int, rough: bool = False, mp3: bool = True, **kw) -> dict:
    """Render (cached) one clip. Returns dict with y, sr, truth arrays at sample rate, hints."""
    key = json.dumps([engine, kind, position, seed, rough, mp3, sorted(kw.items())], default=str)
    tag = f"{engine}_{kind}_{position}_s{seed}{'_rough' if rough else ''}_" + hashlib.sha1(key.encode()).hexdigest()[:8]
    CACHE.mkdir(exist_ok=True)
    npz = CACHE / f"{tag}.npz"
    if npz.exists():
        z = np.load(npz)
        y, rpm, load, state = z["y"], z["rpm"], z["load"], z["state"]
    else:
        r = se.render_case(engine, kind, position, seed=seed, rough=rough, **kw)
        y = mp3_roundtrip(r.audio, r.sr, tag) if mp3 else r.audio
        rpm, load, state = r.rpm, r.load, r.state
        np.savez(npz, y=y, rpm=rpm, load=load, state=state)
    return {"name": tag, "y": y, "sr": SR, "true_rpm": rpm, "true_load": load, "true_state": state,
            "engine": engine, "kind": kind, "position": position, "hints": hints_for(engine, kind, position)}


TRACKER_CASES_DEV = [
    ("i4", "idle", "exhaust", 1, False), ("i4", "rev", "exhaust", 1, False), ("i4", "rev", "engine_bay", 1, False),
    ("i4", "sweep", "interior", 1, False), ("i4", "cold_start", "exhaust", 1, False),
    ("i4", "limiter", "exhaust", 1, False), ("i4", "hold", "exhaust", 1, False),
    ("i3", "rev", "exhaust", 1, False), ("i5", "sweep", "exhaust", 1, False), ("i6", "rev", "engine_bay", 1, False),
    ("i6", "cold_start", "interior", 1, False), ("v6", "rev", "exhaust", 1, False), ("v6", "hold", "interior", 1, False),
    ("v6", "idle", "engine_bay", 1, False), ("boxer4", "idle", "exhaust", 1, False),
    ("boxer4", "rev", "exhaust", 1, False), ("v8_cross", "idle", "exhaust", 1, False),
    ("v8_cross", "rev", "exhaust", 1, False), ("v8_cross", "sweep", "exhaust", 1, False),
    ("v8_cross", "rev", "interior", 1, False), ("v8_flat", "rev", "exhaust", 1, False),
    ("v8_flat", "limiter", "engine_bay", 1, False), ("v10", "sweep", "exhaust", 1, False),
    ("v12", "rev", "exhaust", 1, False), ("v12", "hold", "engine_bay", 1, False),
    ("i4", "rev", "exhaust", 2, True), ("v8_cross", "rev", "engine_bay", 2, True), ("i6", "sweep", "exhaust", 2, True),
]

LOOP_SESSIONS_DEV = [
    {"engine": "i4", "position": "exhaust", "tier": "rich", "seed": 1},
    {"engine": "i4", "position": "engine_bay", "tier": "poor", "seed": 1},
    {"engine": "v8_cross", "position": "exhaust", "tier": "poor", "seed": 1},
    {"engine": "i6", "position": "interior", "tier": "poor", "seed": 1},
    {"engine": "v6", "position": "exhaust", "tier": "rich", "seed": 1},
]


def loop_session_clips(sess: dict) -> list[dict]:
    e, p, s = sess["engine"], sess["position"], sess["seed"]
    clips = [make_clip(e, "idle", p, s), make_clip(e, "rev", p, s),
             make_clip(e, "rev", p, s + 100, peaks=(0.45, 0.85, 0.65, 0.3, 0.95))]
    if sess["tier"] == "rich":
        clips += [make_clip(e, "sweep", p, s), make_clip(e, "hold", p, s)]
    return clips


def loop_targets(engine: str) -> list[float]:
    eng = se.ENGINES[engine]
    hi = eng.redline_rpm * 0.88
    return [float(r) for r in range(1000, int(hi) + 1, 1000) if r > eng.idle_rpm * 1.25]


def truth_track(clip: dict, hop_s: float = 0.01):
    """Ground-truth RPM as a frame track (NaN when the engine is not firing)."""
    hop = int(hop_s * clip["sr"])
    rpm = clip["true_rpm"][::hop].astype(float).copy()
    rpm[clip["true_state"][::hop] != 2] = np.nan
    return np.arange(len(rpm)) * hop_s, rpm
