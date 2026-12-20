"""Score the tracker's guide mode: every moving dev clip tracked with the true RPM as guide, given at a spacing.

    python bench/eval_guide.py carsynth.rpm:track [--set heldout]

A guide decides the engine order and the tracker refines the RPM, so what matters is how far apart the guide
points may lie. Reported per spacing: the share of running frames tracked at an RPM over 4 % off, and the share
tracked at all. The first row is the tracker without any guide.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from common import TRACKER_CASES_DEV, load_impl, make_clip

SPACINGS = (0.1, 0.2, 0.3, 0.5, 1.0)


def shares(clip, est):
    t, r = np.asarray(est["times"]), np.asarray(est["rpm"], float)
    idx = np.clip((t * clip["sr"]).astype(int), 0, len(clip["true_rpm"]) - 1)
    offs = np.arange(-int(0.04 * clip["sr"]), int(0.04 * clip["sr"]) + 1, 240)
    cand = clip["true_rpm"][np.clip(idx[:, None] + offs[None, :], 0, len(clip["true_rpm"]) - 1)].astype(float)
    run = clip["true_state"][idx] == 2
    with np.errstate(invalid="ignore"):
        err = np.min(np.abs(r[:, None] - cand) / np.maximum(cand, 1.0), axis=1)
    n = max(1, int(run.sum()))
    return 100.0 * (run & np.isfinite(r) & ~(err <= 0.04)).sum() / n, 100.0 * (run & np.isfinite(r)).sum() / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("impl")
    ap.add_argument("--set", default="dev", choices=("dev", "heldout"))
    a = ap.parse_args()
    track = load_impl(a.impl)
    rows = {None: []} | {s: [] for s in SPACINGS}
    cases = TRACKER_CASES_DEV
    if a.set == "heldout":
        import heldout
        cases = heldout.TRACKER_CASES
    for e, k, p, s, rough in cases:
        if k not in ("rev", "sweep"):
            continue
        clip = make_clip(e, k, p, s, rough)
        y, dur = clip["y"], len(clip["y"]) / clip["sr"]
        for spacing in rows:
            hints = dict(clip["hints"])
            if spacing:
                at = [t for t in np.arange(0.05, dur - 0.05, spacing) if clip["true_state"][int(t * clip["sr"])] == 2]
                hints.update(anchors=[[float(t), float(clip["true_rpm"][int(t * clip["sr"])])] for t in at], guide=True)
            rows[spacing].append(shares(clip, track(y.copy(), clip["sr"], hints)))
        print(f"{clip['name'][:34]:34s} " + "  ".join(f"{'free' if s is None else f'{s:g}s'} {rows[s][-1][0]:5.1f}" for s in rows))
    summary = {"set": a.set, "clips": len(rows[None]),
               "wrong_pct": {("free" if s is None else f"{s:g}"): round(float(np.mean([w for w, _ in v])), 2) for s, v in rows.items()},
               "worst_wrong_pct": {("free" if s is None else f"{s:g}"): round(float(np.max([w for w, _ in v])), 2) for s, v in rows.items()},
               "tracked_pct": {("free" if s is None else f"{s:g}"): round(float(np.mean([k for _, k in v])), 1) for s, v in rows.items()}}
    print("\nSUMMARY " + json.dumps(summary))


if __name__ == "__main__":
    main()
