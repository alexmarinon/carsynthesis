"""Score an RPM tracker against ground truth.

    python bench/eval_tracker.py proto.tracker_x:track [--set dev] [--plot] [--only substr]

Contract:  track(y: float32 mono, sr: int, hints: dict) -> {"times": s, "rpm": NaN = engine not running, "confidence": 0..1}
hints = {cylinders, layout, idle_rpm (nominal), redline_rpm, kind, position}
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from common import RESULTS, TRACKER_CASES_DEV, load_impl, make_clip

GROSS = 0.04
TOL_S = 0.04


def score_clip(clip: dict, est: dict) -> dict:
    sr = clip["sr"]
    grid = np.arange(0.1, len(clip["y"]) / sr - 0.1, 0.01)
    t = np.asarray(est["times"], float)
    r = np.asarray(est["rpm"], float)
    if len(t) < 2:
        e = np.full(len(grid), np.nan)
    else:
        e = np.interp(grid, t, np.nan_to_num(r, nan=0.0))
        near = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
        near = np.where(np.abs(t[near - 1] - grid) < np.abs(t[near] - grid), near - 1, near)
        e[np.isnan(r[near]) | (np.abs(t[near] - grid) > 0.05)] = np.nan
    tol = int(TOL_S * sr)
    idx = (grid * sr).astype(int)
    tr, st = clip["true_rpm"], clip["true_state"]
    offs = np.arange(-tol, tol + 1, max(1, tol // 8))
    cand = tr[np.clip(idx[:, None] + offs[None, :], 0, len(tr) - 1)]
    state = st[idx]
    run = state == 2
    with np.errstate(invalid="ignore", divide="ignore"):
        err = np.min(np.abs(e[:, None] - cand) / np.maximum(cand, 1.0), axis=1)
        ratio = e / np.maximum(tr[idx], 1.0)
    gross = run & (np.isnan(e) | (err > GROSS))
    fine = run & ~gross
    sil = state == 0
    bad_ratio = ratio[run & ~np.isnan(e) & (err > GROSS)]
    common = {}
    for name, v in (("x0.5", 0.5), ("x2", 2.0), ("x1.5", 1.5), ("x0.667", 2 / 3), ("x0.75", 0.75), ("x1.33", 4 / 3)):
        common[name] = int(np.sum(np.abs(bad_ratio / v - 1) < 0.05))
    info = est.get("info") or {}
    return {
        "name": clip["name"],
        "doubts": sum(len(info.get(k) or []) for k in ("warnings", "anchors_unused", "anchors_missed")),
        "gross_pct": 100.0 * gross.sum() / max(1, run.sum()),
        "missing_pct": 100.0 * (run & np.isnan(e)).sum() / max(1, run.sum()),
        "fine_median_pct": float(100.0 * np.median(err[fine])) if fine.any() else float("nan"),
        "fine_p95_pct": float(100.0 * np.percentile(err[fine], 95)) if fine.any() else float("nan"),
        "false_alarm_pct": 100.0 * (sil & ~np.isnan(e)).sum() / max(1, sil.sum()) if sil.any() else 0.0,
        "ratio_errors": {k: v for k, v in common.items() if v},
        "_grid": grid, "_est": e, "_true": np.where(run, tr[idx], np.nan),
    }


def doubt_counts(rows: list) -> dict:
    """Tracks that are wrong (over 2 % gross error) against the tracker's own doubts about them: its warnings and
    the anchors it could not use or does not pass. The pipeline holds every loop of a doubted clip at grade B."""
    wrong = np.array([r["gross_pct"] > 2 for r in rows])
    flagged = np.array([r["doubts"] > 0 for r in rows])
    return {"wrong_flagged": int((wrong & flagged).sum()), "wrong_unflagged": int((wrong & ~flagged).sum()),
            "right_flagged": int((~wrong & flagged).sum()), "right_unflagged": int((~wrong & ~flagged).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("impl")
    ap.add_argument("--set", default="dev")
    ap.add_argument("--only", default="")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    track = load_impl(a.impl)
    if a.set == "dev":
        cases = TRACKER_CASES_DEV
    else:
        import heldout
        cases = heldout.TRACKER_CASES
    rows, t_all = [], 0.0
    for (e, k, p, s, rough) in cases:
        clip = make_clip(e, k, p, s, rough)
        if a.only and a.only not in clip["name"]:
            continue
        t0 = time.time()
        try:
            est = track(clip["y"].copy(), clip["sr"], dict(clip["hints"]))
        except Exception as ex:  # noqa: BLE001
            print(f"{clip['name']}: EXCEPTION {ex!r}")
            est = {"times": [], "rpm": [], "confidence": []}
        dt = time.time() - t0
        t_all += dt
        row = score_clip(clip, est)
        row["runtime_x"] = dt / (len(clip["y"]) / clip["sr"])
        rows.append(row)
        print(f"{row['name'][:44]:44s} gross {row['gross_pct']:6.2f}%  miss {row['missing_pct']:5.1f}%  "
              f"fine med {row['fine_median_pct']:.3f}%  p95 {row['fine_p95_pct']:.2f}%  FA {row['false_alarm_pct']:5.1f}%  "
              f"doubts {row['doubts']}  {row['ratio_errors'] or ''}")
        if a.plot:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            RESULTS.mkdir(exist_ok=True)
            fig, ax = plt.subplots(figsize=(12, 3.5))
            ax.plot(row["_grid"], row["_true"], "k-", lw=2, label="truth")
            ax.plot(row["_grid"], row["_est"], "r.", ms=2, label="estimate")
            ax.set_title(f"{row['name']}  gross {row['gross_pct']:.1f}%")
            ax.legend()
            fig.savefig(RESULTS / f"track_{a.impl.replace(':', '_')}_{row['name']}.png", dpi=70)
            plt.close(fig)
    g = np.array([r["gross_pct"] for r in rows])
    f = np.array([r["fine_median_pct"] for r in rows])
    summary = {"impl": a.impl, "set": a.set, "n": len(rows), "mean_gross_pct": float(g.mean()),
               "worst_gross_pct": float(g.max()), "clips_over_2pct_gross": int((g > 2).sum()),
               "mean_fine_median_pct": float(np.nanmean(f)),
               "mean_false_alarm_pct": float(np.mean([r["false_alarm_pct"] for r in rows])),
               "doubts": doubt_counts(rows),
               "runtime_x_realtime": float(np.mean([r["runtime_x"] for r in rows]))}
    print("\nSUMMARY", json.dumps(summary, indent=1))
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"tracker_{a.impl.replace(':', '_')}_{a.set}.json"
    out.write_text(json.dumps({"summary": summary, "rows": [{k: v for k, v in r.items() if not k.startswith('_')}
                                                           for r in rows]}, indent=1))


if __name__ == "__main__":
    main()
