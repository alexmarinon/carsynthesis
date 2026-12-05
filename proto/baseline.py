"""Deliberately naive baselines that only show the harness contracts."""
import numpy as np


def track(y, sr, hints):
    hop = 480
    n = len(y) // hop
    return {"times": np.arange(n) * hop / sr, "rpm": np.full(n, hints["idle_rpm"]), "confidence": np.ones(n)}


def build_loop(clips, target_rpm, load, hints, cfg):
    sr = clips[0]["sr"]
    best = None
    for c in clips:
        d = np.abs(np.nan_to_num(c["rpm"], nan=1e9) - target_rpm)
        i = int(np.argmin(d))
        if best is None or d[i] < best[0]:
            best = (d[i], c, c["times"][i])
    if best is None or best[0] > 0.1 * target_rpm:
        return None
    cyc = 120.0 / target_rpm * sr
    n_cycles = int(2.0 * sr / cyc)
    n = int(round(n_cycles * cyc))
    s = max(0, int(best[2] * sr) - n // 2)
    seg = best[1]["y"][s:s + n]
    if len(seg) < n:
        return None
    return {"audio": seg.astype(np.float32), "sr": sr, "n_cycles": n_cycles, "meta": {}}
