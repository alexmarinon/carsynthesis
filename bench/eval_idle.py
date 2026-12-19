"""An idle recorded above the stated idle (a cold or fast idle), given without rpm_hint: how often is it read at a
wrong ratio, and how often does a tracker warning or the pipeline's idle window (0.7 to 1.45 times the stated
idle) say so?

    python bench/eval_idle.py carsynth.rpm:track
"""
from __future__ import annotations

import dataclasses
import json
import sys

import numpy as np

from common import load_impl, se

FACTORS = (1.5, 1.6, 1.8, 2.0)
POSITIONS = ("exhaust", "engine_bay", "interior")


def main():
    track = load_impl(sys.argv[1] if len(sys.argv) > 1 else "carsynth.rpm:track")
    rows = []
    for name, base in se.ENGINES.items():
        stated = float(base.idle_rpm)
        for pos in POSITIONS:
            for f in FACTORS:
                eng = dataclasses.replace(base, idle_rpm=stated * f)
                r = se.render(eng, se.profile_idle(eng, dur=5.0, seed=4), pos, seed=4)
                hints = {"cylinders": base.cylinders, "idle_rpm": stated, "redline_rpm": float(base.redline_rpm), "kind": "idle"}
                res = track(r.audio.astype(float), se.SR, hints)
                ok = np.isfinite(res["rpm"])
                idx = np.clip((np.asarray(res["times"]) * se.SR).astype(int), 0, len(r.rpm) - 1)
                ratio = float(np.median(res["rpm"][ok] / r.rpm[idx][ok])) if ok.any() else float("nan")
                med = float(np.median(res["rpm"][ok])) if ok.any() else float("nan")
                wrong = not abs(ratio - 1.0) < 0.04
                flagged = bool(res.get("info", {}).get("warnings")) or not (0.7 * stated <= med <= 1.45 * stated)
                rows.append({"engine": name, "position": pos, "factor": f, "ratio": round(ratio, 3), "wrong": wrong, "flagged": flagged})
                print(f"{name:9s} {pos:10s} x{f:g}: read at x{ratio:.3f} of the truth, {'flagged' if flagged else 'not flagged'}", flush=True)
    wrong = [r for r in rows if r["wrong"]]
    silent = [r for r in wrong if not r["flagged"]]
    print("\nSUMMARY", json.dumps({"clips": len(rows), "engines": len(se.ENGINES), "wrong": len(wrong), "wrong_flagged": len(wrong) - len(silent),
                                 "wrong_unflagged": len(silent), "silent_engines": sorted({r["engine"] for r in silent})}))


if __name__ == "__main__":
    main()
