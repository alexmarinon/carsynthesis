"""Score output.match_recordings: one simulated engine recorded through three microphones.

    python bench/eval_match.py [--set heldout] [--seeds N]

Three recordings cover different RPM ranges and overlap in part: the idle and the lower part of a sweep, the upper part
of the sweep, and blips with idling between them. Each gets its own random smooth EQ (up to +-10 dB) and gain (+-12 dB).
Compared with the same clip without any EQ, a recording carries its microphone's EQ plus the correction. When matching
works that sum is the same for every recording, so the score is how much it differs between them: tone (dB RMS over
third-octave bands from 50 Hz to 6 kHz, level removed) and level (dB SD). "one microphone, matched" matches the clips
without any EQ, where every correction is a false one. The RPM tracks are the true ones.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from carsynth import manifest, pipeline
from carsynth.position import apply_curve, band_spectrum_db
from carsynth.testing import synth_engine as se

SR = se.SR
CLIPS = (("a", "idle", None), ("a", "sweep", (0.0, 0.5)), ("b", "sweep", (0.4, 1.0)), ("c", "rev", (0.0, 0.7)))


def microphone(rng):
    f = np.geomspace(30, 16000, 8)
    return f, np.clip(rng.normal(0, 6, len(f)), -10, 10) + rng.uniform(-12, 12)


def session(name, seed, same):
    rng = np.random.default_rng(seed)
    eng = se.ENGINES[name]
    mics = {k: microphone(rng) for k in "abc"}
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "raw").mkdir()
        for k in "abc":
            (root / "raw" / f"{k}.wav").write_bytes(b"x")
        lines = "".join(f"  - {{file: raw/{k}.wav, position: exhaust, kind: {kind}, trim: [{10 * i}, {10 * i + 9}]}}\n"
                        for i, (k, kind, _) in enumerate(CLIPS))
        (root / "car.yaml").write_text(f"car: {{name: T}}\nengine: {{layout: {eng.layout if hasattr(eng, 'layout') else 'i4'}, "
                                       f"cylinders: {eng.cylinders}, idle_rpm: {eng.idle_rpm:.0f}, redline_rpm: {eng.redline_rpm:.0f}}}\n"
                                       f"clips:\n{lines}output: {{level: natural, loads: [on]}}\n")
        man = manifest.load(root)
    tracked = []
    for i, ((k, kind, part), clip) in enumerate(zip(CLIPS, man.clips)):
        r = se.render_case(name, kind, "exhaust", seed=seed + (i if kind == "idle" else 7))
        hop = SR // 100
        rpm = r.rpm[::hop].astype(float).copy()
        rpm[r.state[::hop] != 2] = np.nan
        if part:
            lo, hi = (eng.idle_rpm + x * (eng.redline_rpm - eng.idle_rpm) for x in part)
            rpm[~((rpm >= lo) & (rpm <= hi))] = np.nan
        y = r.audio.astype(float)
        if not same:
            y = apply_curve(y, SR, *mics[k])
        tracked.append(pipeline.Tracked(clip, y, np.arange(len(rpm)) * 0.01, rpm, np.where(np.isfinite(rpm), 1.0, 0.0), {}))
    return man, tracked


def spread(tracked, dry):
    sums = {}
    for t, d in zip(tracked, dry):
        fc, x = band_spectrum_db(t.y, SR)
        _, y = band_spectrum_db(d.y, SR)
        sums.setdefault(t.clip.file, []).append((x - y)[(fc > 50) & (fc < 6000)])
    d = np.array([np.mean(v, axis=0) for v in sums.values()])
    level = d.mean(axis=1)
    d = d - level[:, None]
    return float(np.sqrt(np.mean((d - d.mean(axis=0)) ** 2))), float(level.std())


def job(a):
    name, seed = a
    pipeline.log = lambda *_: None
    row = {"engine": name, "seed": seed}
    man, dry = session(name, seed, True)
    _, wet = session(name, seed, False)
    row["as recorded"] = spread(wet, dry)
    row["matched"] = spread(pipeline.match_recordings(man, "exhaust", wet)[0], dry)
    row["one microphone, matched"] = spread(pipeline.match_recordings(man, "exhaust", dry)[0], dry)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev", choices=("dev", "heldout"))
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    names = ["i4", "i6", "v6", "v8_cross", "boxer4", "v12"]
    if a.set == "heldout":
        import heldout  # noqa: F401  (adds its engines to the simulator)
        names = [n for n in se.ENGINES if n.endswith(("_b", "_c", "_hi", "_lazy", "_odd"))][:6]
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(job, [(n, 100 * i + s) for i, n in enumerate(names) for s in range(1, a.seeds + 1)]))
    kinds = ("as recorded", "matched", "one microphone, matched")
    for r in rows:
        print(f"{r['engine']:12s} seed {r['seed']}  " + "  ".join(f"{k}: tone {r[k][0]:4.1f} level {r[k][1]:4.1f}" for k in kinds))
    summary = {"set": a.set, "n": len(rows)} | {k: {"tone_db": round(float(np.mean([r[k][0] for r in rows])), 2),
                                                   "level_db": round(float(np.mean([r[k][1] for r in rows])), 2)} for k in kinds}
    print("\nSUMMARY " + json.dumps(summary))


if __name__ == "__main__":
    main()
