"""Score loops extended to a higher RPM (carsynth.loops.extend_loop) against the truth at that RPM.

    python bench/eval_extend.py [--real]

A loop at about a third of the redline is extended to higher RPMs and compared with a steady render of the same
simulated engine at the target RPM; with --real, loops of the real car between 1800 and 3200 rpm are extended and
compared with its own loops (run fetch_real.sh first). The share of the spectral envelope that stays in place is
swept; 0 is plain resampling, which is what playing a loop faster does.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import loop_metrics as lm
from carsynth import loops
from carsynth.testing import synth_engine as se

KEEPS = sorted({0.0, 0.25, 0.5, 0.75, 1.0, loops.EXTEND_KEEP})
BANDS = ((1.15, 1.6), (1.6, 2.2), (2.2, 3.01))


def whole_cycles(y, rpm, sr, seconds=3.0):
    cycles = max(1, int(seconds * rpm / 120.0))
    return y[:int(round(cycles * 120.0 / rpm * sr))], cycles


def score(src, cycles, rpm, tgt, target, sr):
    ref = np.tile(tgt, int(np.ceil(4.0 * sr / len(tgt))))
    out, shipped = [], loops.EXTEND_KEEP
    for keep in KEEPS:
        loops.EXTEND_KEEP = keep
        y, _ = loops.extend_loop(src, sr, cycles, rpm, target, min_s=2.0)
        out.append(lm.compare_to_reference(np.tile(y, int(np.ceil(4.0 * sr / len(y)))), ref, sr)["timbre_rms_db"])
    loops.EXTEND_KEEP = shipped
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()
    rows = {}
    if a.real:
        import real_fixture as rf
        if not rf.available():
            raise SystemExit("run bench/fetch_real.sh first")
        rows["real"] = []
        for mic in rf.MICS:
            bank = rf.load_bank(mic)
            for i, src in enumerate(bank):
                if not 1800 < src["rpm"] < 3200:
                    continue
                cycles = int(round(len(src["y"]) / rf.SR * src["rpm"] / 120.0))
                for tgt in bank[i + 1:]:
                    if 1.15 < tgt["rpm"] / src["rpm"] <= 3.0:
                        rows["real"].append((tgt["rpm"] / src["rpm"], score(src["y"], cycles, src["rpm"], tgt["y"], tgt["rpm"], rf.SR)))
    else:
        import heldout  # noqa: F401  (adds the held-out engines to the simulator)
        dev = ("i3", "i4", "i5", "i6", "v6", "boxer4", "v8_cross", "v8_flat", "v10", "v12")
        for group, names in (("dev", dev), ("held-out", sorted(set(se.ENGINES) - set(dev)))):
            rows[group] = []
            for name in names:
                eng = se.ENGINES[name]
                for pos in ("exhaust", "interior"):
                    r0 = round(0.33 * eng.redline_rpm)
                    src, cycles = whole_cycles(se.render_steady(name, r0, 0.5, pos, dur=3.5).audio.astype(float), r0, se.SR)
                    for frac in (0.45, 0.6, 0.8, 0.95):
                        r1 = round(frac * eng.redline_rpm)
                        tgt, _ = whole_cycles(se.render_steady(name, r1, 0.5, pos, dur=3.5).audio.astype(float), r1, se.SR)
                        rows[group].append((r1 / r0, score(src, cycles, r0, tgt, r1, se.SR)))
    print("mean timbre RMS dB to the truth, by RPM ratio and by the share of the envelope kept (0 = plain resampling)")
    print(f"{'set':10s} {'ratio':>9s} {'n':>3s}  " + "  ".join(f"keep {k:4.2f}" for k in KEEPS))
    summary = {"keeps": KEEPS, "shipped": loops.EXTEND_KEEP, "rows": []}
    for group, data in rows.items():
        for lo, hi in BANDS:
            sel = np.array([s for r, s in data if lo < r <= hi])
            if len(sel):
                print(f"{group:10s} {lo:.2f}-{hi:.2f} {len(sel):3d}  " + "  ".join(f"{v:9.2f}" for v in sel.mean(0)))
                summary["rows"].append({"set": group, "ratio": [lo, hi], "n": len(sel), "timbre_db": [round(float(v), 2) for v in sel.mean(0)]})
    print("\nSUMMARY " + json.dumps(summary))


if __name__ == "__main__":
    main()
