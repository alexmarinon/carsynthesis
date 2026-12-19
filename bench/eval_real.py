"""Score a tracker and a loop builder on real engine audio (see real_fixture.py, fetch_real.sh).

    python bench/eval_real.py tracker carsynth.rpm:track [--hint] [--anchors N]
    python bench/eval_real.py loops carsynth.loops:build_loop [--tracks truth|carsynth.rpm:track]

tracker: every original loop as a steady clip, plus idle / rev / sweep / hold clips replayed from the loop bank (mp3).
         --hint gives every original loop the rpm_hint a user reading the tachometer would give (0.8x to 1.25x the truth),
         --anchors N gives every replayed rev / sweep / hold clip N evenly spaced [time, rpm] anchors.
loops:   loops rebuilt from the replayed revs and sweeps at the RPM of each original loop, compared with that original.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

import loop_metrics as lm
import real_fixture as rf
from common import RESULTS, load_impl, truth_track
from eval_loops import CFG
from eval_tracker import doubt_counts, score_clip


def tracker_cases():
    for mic in rf.MICS:
        for entry in rf.load_bank(mic):
            yield rf.loop_clip(mic, entry)
        for kind, kw in (("idle", {}), ("rev", {}), ("rev", {"peaks": (0.45, 0.85, 0.65, 0.3, 0.95)}), ("sweep", {}), ("hold", {})):
            yield rf.make_clip(mic, kind, seed=3, **kw)


def run_tracker(a):
    track = load_impl(a.impl)
    rows = []
    for clip in tracker_cases():
        hints = dict(clip["hints"])
        running = clip["true_rpm"][clip["true_state"] == 2]
        if a.hint and "_loop_" in clip["name"]:
            hints["rpm_min"], hints["rpm_max"] = 0.8 * float(np.median(running)), 1.25 * float(np.median(running))
        if a.anchors and "_loop_" not in clip["name"] and clip["kind"] != "idle":
            dur = len(clip["y"]) / clip["sr"]
            hints["anchors"] = [[float(t), float(clip["true_rpm"][int(t * clip["sr"])])]
                                for t in np.linspace(0.5, dur - 0.5, a.anchors)]
        try:
            est = track(clip["y"].copy(), clip["sr"], hints)
        except Exception as ex:  # noqa: BLE001
            print(f"{clip['name']}: EXCEPTION {ex!r}")
            est = {"times": [], "rpm": [], "confidence": []}
        row = score_clip(clip, est)
        rows.append(row)
        print(f"{row['name'][:40]:40s} gross {row['gross_pct']:6.2f}%  miss {row['missing_pct']:5.1f}%  "
              f"fine med {row['fine_median_pct']:.3f}%  doubts {row['doubts']}  {row['ratio_errors'] or ''}")
    g = np.array([r["gross_pct"] for r in rows])
    steady = np.array(["_loop_" in r["name"] for r in rows])
    summary = {"impl": a.impl, "hint": a.hint, "anchors": a.anchors, "n": len(rows), "mean_gross_pct": float(g.mean()), "worst_gross_pct": float(g.max()),
               "clips_over_2pct_gross": int((g > 2).sum()), "original_loops_mean_gross_pct": float(g[steady].mean()),
               "original_loops_over_2pct_gross": int((g[steady] > 2).sum()), "original_loops": int(steady.sum()),
               "replayed_mean_gross_pct": float(g[~steady].mean()),
               "doubts": doubt_counts(rows), "original_loops_doubts": doubt_counts([r for r, s in zip(rows, steady) if s]),
               "mean_fine_median_pct": float(np.nanmean([r["fine_median_pct"] for r in rows]))}
    return summary, [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]


def run_loops(a):
    build = load_impl(a.impl)
    tracker = None if a.tracks == "truth" else load_impl(a.tracks)
    rows = []
    for mic, position in rf.MICS.items():
        bank = rf.load_bank(mic)
        clips = [rf.make_clip(mic, "idle", seed=5), rf.make_clip(mic, "rev", seed=5),
                 rf.make_clip(mic, "rev", seed=6, peaks=(0.45, 0.85, 0.65, 0.3, 0.95)), rf.make_clip(mic, "sweep", seed=5)]
        pub = []
        for c in clips:
            if tracker is None:
                t, r = truth_track(c)
            else:
                est = tracker(c["y"].copy(), c["sr"], dict(c["hints"]))
                t, r = np.asarray(est["times"]), np.asarray(est["rpm"])
            pub.append({"y": c["y"], "sr": c["sr"], "times": t, "rpm": r, "kind": c["kind"]})
        hints = rf.hints(bank, "", position)
        jobs = [(bank[0], "any")] + [(b, ld) for b in bank[1:-1] for ld in ("on", "off")]
        for entry, load in jobs:
            target = entry["rpm"]
            row = {"mic": mic, "rpm": target, "load": load}
            try:
                res = build([dict(p) for p in pub], target, load, dict(hints), dict(CFG))
            except Exception as ex:  # noqa: BLE001
                row["error"], res = repr(ex), None
            row["built"] = res is not None
            if res is None:
                rows.append(row)
                print(f"{mic} {target:6.0f} {load:3s}  NOT BUILT {row.get('error', '')}")
                continue
            y, n_cyc = np.asarray(res["audio"], np.float64), int(res["n_cycles"])
            row["len_ok"] = bool(abs(len(y) - n_cyc * 120.0 / target * rf.SR) <= 1.0)
            row.update(lm.seam_metrics(y, rf.SR))
            row.update(lm.cycle_harmonic_stats(y, n_cyc))
            row["rpm_err_pct"] = 100.0 * (lm.measured_rpm(y, rf.SR, target, 4) / target - 1.0)
            ref = np.tile(entry["y"], int(np.ceil(4.0 * rf.SR / len(entry["y"]))))
            row.update(lm.compare_to_reference(y, ref, rf.SR))
            rows.append(row)
            print(f"{mic} {target:6.0f} {load:3s}  rpm_err {row['rpm_err_pct']:+.2f}%  seam {row['seam_flux_ratio']:.2f}/"
                  f"{row['seam_jump_ratio']:.2f}/{row['seam_hf_ratio']:.2f}  timbre {row['timbre_rms_db']:.2f} dB  hnr {row['hnr_db']:.1f}")
    built = [r for r in rows if r["built"]]
    summary = {"impl": a.impl, "tracks": a.tracks, "jobs": len(rows), "built": len(built),
               "len_bad": sum(1 for r in built if not r["len_ok"]),
               "mean_abs_rpm_err_pct": float(np.mean([abs(r["rpm_err_pct"]) for r in built])),
               "worst_abs_rpm_err_pct": float(np.max([abs(r["rpm_err_pct"]) for r in built])),
               "worst_seam_flux_ratio": float(np.max([r["seam_flux_ratio"] for r in built])),
               "mean_timbre_rms_db": float(np.mean([r["timbre_rms_db"] for r in built])),
               "worst_timbre_rms_db": float(np.max([r["timbre_rms_db"] for r in built]))}
    return summary, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("tracker", "loops"))
    ap.add_argument("impl")
    ap.add_argument("--tracks", default="truth")
    ap.add_argument("--hint", action="store_true")
    ap.add_argument("--anchors", type=int, default=0)
    a = ap.parse_args()
    if not rf.available():
        sys.exit("no real fixtures: run bench/fetch_real.sh first")
    summary, rows = run_tracker(a) if a.what == "tracker" else run_loops(a)
    print("\nSUMMARY", json.dumps(summary, indent=1))
    RESULTS.mkdir(exist_ok=True)
    tag = f"{'_hint' if a.hint else ''}{f'_anchors{a.anchors}' if a.anchors else ''}"
    (RESULTS / f"real_{a.what}_{a.impl.replace(':', '_')}_{a.tracks.replace(':', '_')}{tag}.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
