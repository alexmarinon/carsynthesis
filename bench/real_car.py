"""End-to-end run of the pipeline on real audio: a car folder made from the real fixture, built like any upload.

    python bench/real_car.py [--tier rich|poor] [--anchors N]

rich: idle, two rev clips, a sweep, and every second original loop as a `hold`; the idle and the holds carry the
      RPM hint a user reading the tachometer would give. poor: idle and two rev clips only, nothing stated.
Loops are requested at the RPMs of the original loops that were NOT given as holds, and compared with them.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess

import loop_metrics as lm
import numpy as np
import real_fixture as rf
import soundfile as sf
from common import CACHE

from carsynth import manifest, pipeline
from carsynth.selftest import tracking_error


def write_mp3(path, y):
    wav = path.with_suffix(".wav")
    sf.write(wav, np.clip(y, -1, 1), rf.SR, subtype="PCM_16")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-c:a", "libmp3lame", "-b:a", "160k", str(path)], check=True)
    wav.unlink()


def make_car(tier: str, anchors: int):
    car = CACHE / f"real_car_{tier}"
    if car.exists():
        shutil.rmtree(car)
    (car / "raw").mkdir(parents=True)
    truth, lines, held_out = {}, [], {}
    bank0 = rf.load_bank("eng")
    for mic, position in rf.MICS.items():
        bank = rf.load_bank(mic)
        clips = [("idle", rf.make_clip(mic, "idle", seed=5, mp3=False)), ("revs", rf.make_clip(mic, "rev", seed=5, mp3=False)),
                 ("more_revs", rf.make_clip(mic, "rev", seed=6, mp3=False, peaks=(0.45, 0.85, 0.65, 0.3, 0.95)))]
        if tier == "rich":
            clips.append(("sweep", rf.make_clip(mic, "sweep", seed=5, mp3=False)))
        for name, c in clips:
            cid = f"{mic}_{name}"
            write_mp3(car / "raw" / f"{cid}.mp3", c["y"])
            truth[cid] = (c["true_rpm"], c["true_state"])
            lines.append(f"  - file: raw/{cid}.mp3\n    position: {position}\n    kind: {c['kind']}\n")
            if tier == "rich" and c["kind"] == "idle":
                at = float(np.median(c["true_rpm"][c["true_state"] == 2]))
                lines.append(f"    rpm_hint: {{min: {0.85 * at:.0f}, max: {1.15 * at:.0f}}}\n")
            if anchors and c["kind"] != "idle":
                dur = len(c["y"]) / rf.SR
                ts = np.linspace(0.5, dur - 0.5, anchors)
                pts = ", ".join(f"[{t:.2f}, {c['true_rpm'][int(t * rf.SR)]:.0f}]" for t in ts)
                lines.append(f"    anchors: [{pts}]\n")
        held_out[position] = []
        for k, entry in enumerate(bank[1:-1], start=1):
            if tier == "rich" and k % 2 == 0:
                c = rf.loop_clip(mic, entry)
                cid = f"{mic}_hold_{int(round(entry['rpm']))}"
                write_mp3(car / "raw" / f"{cid}.mp3", c["y"])
                truth[cid] = (c["true_rpm"], c["true_state"])
                lines.append(f"  - file: raw/{cid}.mp3\n    position: {position}\n    kind: hold\n"
                             f"    rpm_hint: {{min: {0.85 * entry['rpm']:.0f}, max: {1.15 * entry['rpm']:.0f}}}\n")
            else:
                held_out[position].append(entry)
    rpms = sorted({float(round(e["rpm"])) for v in held_out.values() for e in v})
    idle = float(round(bank0[0]["rpm"] / 50.0) * 50)
    redline = float(round(bank0[-1]["rpm"] / 100.0) * 100)
    (car / "car.yaml").write_text(
        f"car:\n  name: Real fixture {tier}\n  slug: real_{tier}\nengine:\n  layout: i4\n  idle_rpm: {idle:.0f}\n"
        f"  redline_rpm: {redline:.0f}\nclips:\n{''.join(lines)}output:\n  rpms: {json.dumps(rpms)}\n")
    return car, truth, held_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="rich", choices=("rich", "poor"))
    ap.add_argument("--anchors", type=int, default=0)
    a = ap.parse_args()
    if not rf.available():
        raise SystemExit("run bench/fetch_real.sh first")
    car, truth, held_out = make_car(a.tier, a.anchors)
    res = pipeline.build(manifest.load(car), use_cache=False)
    print("\nTRACKING")
    gross = {}
    for t in res["tracked"]:
        g, f = tracking_error(t.times, t.rpm, *truth[t.clip.id], sr=rf.SR)
        gross[t.clip.id] = g
        print(f"  {t.clip.id:22s} {t.clip.kind:6s} gross {g:6.2f} %  fine {f:.3f} %  warnings {len(t.warnings)}")
    print("\nLOOPS AGAINST THE HELD-OUT ORIGINALS")
    rows = []
    for lp in res["loops"]:
        if lp.derived or lp.load == "any":
            continue
        ref = next((e for e in held_out[lp.position] if abs(e["rpm"] - lp.rpm) < 1.0), None)
        if ref is None:
            continue
        tiled = np.tile(ref["y"], int(np.ceil(4.0 * rf.SR / len(ref["y"]))))
        cmp_ = lm.compare_to_reference(lp.audio, tiled, rf.SR)
        rows.append({"position": lp.position, "rpm": lp.rpm, "load": lp.load, "grade": lp.grade, "timbre_rms_db": cmp_["timbre_rms_db"],
                     "seam": lp.metrics["seam"], "rpm_err_pct": lp.metrics["rpm_err_pct"], "reasons": lp.reasons})
        print(f"  {lp.position:11s} {lp.load:3s} {lp.rpm:6.0f}  grade {lp.grade}  timbre {cmp_['timbre_rms_db']:5.2f} dB  "
              f"seam {lp.metrics['seam']:.2f}  {'; '.join(lp.reasons)}")
    summary = {"tier": a.tier, "anchors": a.anchors, "clips": len(gross), "clips_over_2pct": int(sum(g > 2 for g in gross.values())),
               "mean_gross_pct": float(np.mean(list(gross.values()))), "loops": len(rows),
               "grades": {k: int(v) for k, v in res["grades"].items()},
               "graded_a_over_6db": int(sum(r["grade"] == "A" and r["timbre_rms_db"] > 6 for r in rows)),
               "mean_timbre_rms_db": float(np.mean([r["timbre_rms_db"] for r in rows])) if rows else None,
               "worst_timbre_rms_db": float(np.max([r["timbre_rms_db"] for r in rows])) if rows else None,
               "worst_seam": float(np.max([r["seam"] for r in rows])) if rows else None,
               "timbre_by_grade": {g: {"n": len(v), "mean_db": round(float(np.mean(v)), 2), "worst_db": round(float(np.max(v)), 2)}
                                   for g in "ABC" for v in [[r["timbre_rms_db"] for r in rows if r["grade"] == g]] if v},
               "notes": res["notes"], "report": str(res["report"])}
    print("\nSUMMARY", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
