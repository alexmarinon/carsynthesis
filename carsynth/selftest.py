"""End-to-end check on a simulated engine with exactly known RPM."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from . import audio_io, manifest, pipeline
from .testing import synth_engine as se

ENGINE = "i4"
HOLD_LEVELS = (0.25, 0.45, 0.7)
EXTRA = {"engine_bay_holds": "    rpm_hint: {min: 700, max: 6000}\n"}
CLIPS = (
    ("exhaust_idle", "idle", "exhaust", 1, {}),
    ("exhaust_revs", "rev", "exhaust", 1, {}),
    ("exhaust_more_revs", "rev", "exhaust", 101, {"peaks": (0.45, 0.85, 0.65, 0.3, 0.95)}),
    ("engine_bay_idle", "idle", "engine_bay", 2, {}),
    ("engine_bay_revs", "rev", "engine_bay", 2, {}),
    ("engine_bay_sweep", "sweep", "engine_bay", 2, {}),
    ("engine_bay_holds", "hold", "engine_bay", 4, {"levels": HOLD_LEVELS}),
    ("interior_idle", "idle", "interior", 3, {}),
)
YAML = """\
car:
  name: Selftest inline four
  slug: selftest
engine:
  layout: i4
  idle_rpm: 850
  redline_rpm: 7000
clips:
{clips}
output:
  step: 1000
derive:
  - position: interior
    from: exhaust
    method: match_eq
"""


def make_car(car_dir: Path) -> dict:
    """Write mp3 recordings + car.yaml; return ground truth per clip id."""
    raw = car_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    truth, lines = {}, []
    for name, kind, pos, seed, kw in CLIPS:
        r = se.render_case(ENGINE, kind, pos, seed=seed, **kw)
        wav = raw / f"{name}.wav"
        sf.write(wav, np.clip(r.audio, -1, 1), r.sr, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-c:a", "libmp3lame", "-b:a", "160k",
                        str(raw / f"{name}.mp3")], check=True)
        wav.unlink()
        truth[name] = (r.rpm, r.state)
        lines.append(f"  - file: raw/{name}.mp3\n    position: {pos}\n    kind: {kind}\n{EXTRA.get(name, '')}")
    (car_dir / "car.yaml").write_text(YAML.format(clips="".join(lines)))
    return truth


def tracking_error(times, rpm, true_rpm, true_state, sr=se.SR, tol_s=0.04) -> tuple:
    """(gross %, median fine %) on frames where the simulated engine is running."""
    idx = np.clip((times * sr).astype(int), 0, len(true_rpm) - 1)
    offs = np.arange(-int(tol_s * sr), int(tol_s * sr) + 1, 240)
    cand = true_rpm[np.clip(idx[:, None] + offs[None, :], 0, len(true_rpm) - 1)].astype(float)
    run = true_state[idx] == 2
    with np.errstate(invalid="ignore"):
        err = np.min(np.abs(rpm[:, None] - cand) / np.maximum(cand, 1.0), axis=1)
    gross = run & (~np.isfinite(rpm) | (err > 0.04))
    fine = run & ~gross
    return 100.0 * gross.sum() / max(1, run.sum()), 100.0 * float(np.median(err[fine])) if fine.any() else float("nan")


def run(work_dir: Path | None = None, keep: bool = False) -> int:
    tmp = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="carsynth_selftest_"))
    car_dir = tmp / "selftest"
    if car_dir.exists():
        shutil.rmtree(car_dir)
    truth = make_car(car_dir)
    man = manifest.load(car_dir)
    res = pipeline.build(man, use_cache=False)
    failures = []

    def check(ok: bool, text: str) -> None:
        print(("PASS  " if ok else "FAIL  ") + text)
        if not ok:
            failures.append(text)

    for t in res["tracked"]:
        g, f = tracking_error(t.times, t.rpm, *truth[t.clip.id])
        check(g < 3.0 and f < 0.5, f"tracking {t.clip.id}: {g:.2f} % gross, {f:.3f} % median error")
    loops = res["loops"]
    recorded = [lp for lp in loops if not lp.derived]
    check(len(recorded) >= 20, f"{len(recorded)} loops built from recordings")
    check(any(lp.derived for lp in loops), "interior loops derived from exhaust")
    worst_pitch = max(abs(lp.metrics["rpm_err_pct"]) for lp in loops)
    check(worst_pitch < 0.25, f"worst loop pitch error {worst_pitch:.3f} %")
    worst_seam = max(lp.metrics["seam"] for lp in loops)
    check(worst_seam < 1.8, f"worst seam ratio {worst_seam:.2f}")
    poor = [lp for lp in loops if lp.grade == "C"]
    check(not poor, f"{len(poor)} loops graded poor")
    eng = se.ENGINES[ENGINE]
    worst_timbre = 0.0
    for lp in recorded:
        if lp.position != "exhaust" or lp.load != "on" or lp.rpm > 5000:
            continue
        ref = se.render_steady(ENGINE, lp.rpm, 0.75, "exhaust", dur=5.0, wander=0.0).audio[se.SR // 2:].astype(float)
        worst_timbre = max(worst_timbre, _timbre_db(np.tile(lp.audio, int(np.ceil(len(ref) / len(lp.audio))))[: len(ref)], ref))
    check(worst_timbre < 4.0, f"exhaust on-throttle loops within {worst_timbre:.2f} dB of the true steady-state spectrum")
    for k, level in enumerate(HOLD_LEVELS):
        held = float(np.median(truth["engine_bay_holds"][0][int((3.0 + 3.5 * k) * se.SR):int((5.0 + 3.5 * k) * se.SR)]))
        lp = next((lp for lp in recorded if lp.position == "engine_bay" and lp.load == "on" and abs(lp.rpm / held - 1) < 0.01), None)
        if lp is None or "engine_bay_holds" not in lp.sources:
            check(False, f"loop at the held {held:.0f} rpm built from the hold recording")
            continue
        ref = se.render_steady(ENGINE, lp.rpm, 0.06 + 0.35 * level, "engine_bay", dur=5.0, wander=0.0).audio[se.SR // 2:].astype(float)
        d = _timbre_db(np.tile(lp.audio, int(np.ceil(len(ref) / len(lp.audio))))[: len(ref)], ref)
        check(d < 4.0 and lp.grade == "A", f"hold at {held:.0f} rpm: loop at {lp.rpm:.0f} rpm, grade {lp.grade}, {d:.2f} dB from the true spectrum")
    out = res["out_dir"]
    first = out / "loops" / recorded[0].file
    span = audio_io.read_smpl_loop(first)
    info = sf.info(first)
    check(span == (0, info.frames - 1), f"loop points embedded in {first.name}")
    check((out / "report.html").stat().st_size > 100_000, "report written")
    print(f"\n{'SELFTEST PASSED' if not failures else 'SELFTEST FAILED'}  ({eng.name}, output in {out})")
    if not keep and not work_dir and not failures:
        shutil.rmtree(tmp)
    return 0 if not failures else 1


def _timbre_db(x: np.ndarray, ref: np.ndarray, sr: int = se.SR) -> float:
    from scipy import signal

    def bands(y):
        f, p = signal.welch(y, sr, nperseg=16384, noverlap=8192)
        edges = 40.0 * 2.0 ** (np.arange(0, 50) / 6.0)
        edges = edges[edges < 12000]
        return 10 * np.log10(np.array([p[(f >= lo) & (f < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])]) + 1e-16)

    a, b = bands(x), bands(ref)
    w = np.clip((b - (b.max() - 60.0)) / 60.0, 0.0, 1.0)
    d = a - b
    d = d - np.sum(w * d) / np.sum(w)
    return float(np.sqrt(np.sum(w * d ** 2) / np.sum(w)))
