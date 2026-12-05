"""Score a loop builder against ground-truth steady-state renders.

    python bench/eval_loops.py proto.loops_x:build_loop [--set dev] [--tracks truth|proto.tracker_x:track] [--save]

Contract:
  build_loop(clips, target_rpm, load, hints, cfg) -> dict | None
    clips: [{"y": float32 mono, "sr": 48000, "times": s, "rpm": NaN where unknown, "kind": "idle|rev|sweep|hold"}]
    load:  "on" (use material where RPM is rising / throttle open) | "off" (RPM falling / throttle closed) | "any"
    hints: {cylinders, layout, idle_rpm, redline_rpm, position}
    cfg:   {"min_s": 1.5, "max_s": 4.0}
  returns {"audio": float32 mono, wraps seamlessly end->start, "sr": 48000, "n_cycles": int engine cycles (720 deg) in the loop,
           "meta": {...}}  or None when there is no usable material for that target.
  The loop must contain exactly n_cycles cycles at target_rpm: len(audio) == round(n_cycles * 120 / target_rpm * sr).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import soundfile as sf

import loop_metrics as lm
from common import LOOP_SESSIONS_DEV, RESULTS, SR, hints_for, load_impl, loop_session_clips, loop_targets, truth_track
from carsynth.testing import synth_engine as se

CFG = {"min_s": 1.5, "max_s": 4.0}


def source_load(clips, target, load, tol=0.06):
    """Mean true throttle of the source frames a builder is expected to draw from."""
    vals = []
    for c in clips:
        rpm, ld, st = c["true_rpm"].astype(float), c["true_load"], c["true_state"]
        d = np.gradient(rpm[::480])
        d = np.repeat(d, 480)[: len(rpm)]
        m = (np.abs(rpm / target - 1) < tol) & (st == 2)
        if load == "on":
            m &= d > 0.5
        elif load == "off":
            m &= d < -0.5
        if m.any():
            vals.append(ld[m])
    if not vals:
        return None
    v = np.concatenate(vals)
    return float(np.mean(v)), len(v) / SR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("impl")
    ap.add_argument("--set", default="dev")
    ap.add_argument("--tracks", default="truth")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    build = load_impl(a.impl)
    tracker = None if a.tracks == "truth" else load_impl(a.tracks)
    if a.set == "dev":
        sessions = LOOP_SESSIONS_DEV
    else:
        import heldout
        sessions = heldout.LOOP_SESSIONS
    rows = []
    for sess in sessions:
        tag = f"{sess['engine']}_{sess['position']}_{sess['tier']}"
        if a.only and a.only not in tag:
            continue
        clips = loop_session_clips(sess)
        eng = se.ENGINES[sess["engine"]]
        hints = hints_for(sess["engine"], "", sess["position"])
        pub = []
        for c in clips:
            if tracker is None:
                t, r = truth_track(c)
            else:
                est = tracker(c["y"].copy(), c["sr"], dict(c["hints"]))
                t, r = np.asarray(est["times"]), np.asarray(est["rpm"])
            pub.append({"y": c["y"], "sr": c["sr"], "times": t, "rpm": r, "kind": c["kind"]})
        jobs = [(float(hints["idle_rpm"]), "any")]
        for r in loop_targets(sess["engine"]):
            jobs += [(r, "on"), (r, "off")]
        for target, load in jobs:
            src = source_load(clips, target if load != "any" else eng.idle_rpm, load)
            row = {"session": tag, "rpm": target, "load": load, "has_source": src is not None}
            t0 = time.time()
            try:
                res = build([dict(p) for p in pub], target, load, dict(hints), dict(CFG))
            except Exception as ex:  # noqa: BLE001
                row["error"] = repr(ex)
                res = None
            row["runtime_s"] = time.time() - t0
            if res is None:
                row["built"] = False
                rows.append(row)
                print(f"{tag:28s} {target:6.0f} {load:3s}  NOT BUILT  (source {'yes' if src else 'no'}) {row.get('error', '')}")
                continue
            y = np.asarray(res["audio"], np.float64)
            n_cyc = int(res["n_cycles"])
            row["built"] = True
            row["meta"] = {k: v for k, v in (res.get("meta") or {}).items() if isinstance(v, (int, float, str))}
            row["dur_s"] = len(y) / SR
            row["len_ok"] = bool(abs(len(y) - n_cyc * 120.0 / target * SR) <= 1.0) and CFG["min_s"] - 0.05 <= len(y) / SR <= CFG["max_s"] + 0.05
            row["finite"] = bool(np.all(np.isfinite(y)))
            row["peak"] = float(np.abs(y).max())
            row.update(lm.seam_metrics(y, SR))
            row.update(lm.cycle_harmonic_stats(y, n_cyc))
            row["rpm_err_pct"] = 100.0 * (lm.measured_rpm(y, SR, target, eng.cylinders) / target - 1.0)
            if src is not None:
                u, src_s = src
                ref_rpm = target if load != "any" else eng.idle_rpm
                ref = se.render_steady(sess["engine"], ref_rpm, u, sess["position"], dur=6.5, wander=0.0).audio
                ref = ref[SR // 2:].astype(np.float64)
                nref = min(len(ref), int(round(n_cyc * 120.0 / ref_rpm * SR)))
                ref_cyc = int(round(nref / (120.0 / ref_rpm * SR)))
                row["ref_hnr_db"] = lm.cycle_harmonic_stats(ref[: int(round(ref_cyc * 120.0 / ref_rpm * SR))], ref_cyc)["hnr_db"]
                row.update(lm.compare_to_reference(y, ref, SR))
                row["src_seconds"] = src_s
            rows.append(row)
            if a.save:
                RESULTS.mkdir(exist_ok=True)
                sf.write(RESULTS / f"loop_{a.impl.split(':')[0].split('.')[-1]}_{tag}_{int(target)}_{load}.wav", np.tile(y, 2), SR)
            print(f"{tag:28s} {target:6.0f} {load:3s}  {row['dur_s']:.2f}s len_ok {int(row['len_ok'])}  rpm_err {row['rpm_err_pct']:+.2f}%  "
                  f"seam flux {row['seam_flux_ratio']:.2f} jump {row['seam_jump_ratio']:.2f} hf {row['seam_hf_ratio']:.2f}  "
                  f"timbre {row.get('timbre_rms_db', float('nan')):.2f}dB (max {row.get('timbre_max_db', float('nan')):.1f})  "
                  f"lvl {row.get('level_db', float('nan')):+.1f}dB  hnr {row['hnr_db']:.1f} (ref {row.get('ref_hnr_db', float('nan')):.1f})  "
                  f"rough {row.get('roughness_loop', float('nan')):.3f}/{row.get('roughness_ref', float('nan')):.3f}")
    built = [r for r in rows if r.get("built")]
    with_ref = [r for r in built if "timbre_rms_db" in r]

    def mean(key, rs):
        v = [r[key] for r in rs if key in r and np.isfinite(r[key])]
        return float(np.mean(v)) if v else float("nan")

    summary = {
        "impl": a.impl, "tracks": a.tracks, "jobs": len(rows), "built": len(built),
        "missed_with_source": sum(1 for r in rows if not r.get("built") and r["has_source"]),
        "built_without_source": sum(1 for r in built if not r["has_source"]),
        "len_bad": sum(1 for r in built if not r["len_ok"]),
        "mean_abs_rpm_err_pct": float(np.mean([abs(r["rpm_err_pct"]) for r in built])) if built else float("nan"),
        "worst_abs_rpm_err_pct": float(np.max([abs(r["rpm_err_pct"]) for r in built])) if built else float("nan"),
        "mean_seam_flux_ratio": mean("seam_flux_ratio", built), "worst_seam_flux_ratio": max([r["seam_flux_ratio"] for r in built], default=float("nan")),
        "worst_seam_jump_ratio": max([r["seam_jump_ratio"] for r in built], default=float("nan")),
        "worst_seam_hf_ratio": max([r["seam_hf_ratio"] for r in built], default=float("nan")),
        "mean_timbre_rms_db": mean("timbre_rms_db", with_ref), "worst_timbre_rms_db": max([r["timbre_rms_db"] for r in with_ref], default=float("nan")),
        "mean_abs_level_db": float(np.mean([abs(r["level_db"]) for r in with_ref])) if with_ref else float("nan"),
        "mean_abs_hnr_gap_db": float(np.mean([abs(r["hnr_db"] - r["ref_hnr_db"]) for r in with_ref])) if with_ref else float("nan"),
        "mean_roughness_excess": float(np.mean([r["roughness_loop"] - r["roughness_ref"] for r in with_ref])) if with_ref else float("nan"),
        "mean_runtime_s": mean("runtime_s", rows),
    }
    print("\nSUMMARY", json.dumps(summary, indent=1))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"loops_{a.impl.replace(':', '_')}_{a.set}_{a.tracks.replace(':', '_')}.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
