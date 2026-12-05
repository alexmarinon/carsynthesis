"""car.yaml + raw recordings -> tracked clips -> graded loops -> report. Deterministic for fixed inputs."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import __version__, audio_io, export, loops as loop_builder, oneshots, position as position_eq, quality, report, rpm as rpm_tracker
from .manifest import Clip, Manifest

SR = audio_io.SR
REACH = 0.06
MIN_CONF = 0.3
RATE_THRESHOLD = 0.04
MIN_COVERAGE_S = 0.12
PHASE_HARMONICS = 48
PHASE_GRID = 4096


@dataclass
class Tracked:
    clip: Clip
    y: np.ndarray
    times: np.ndarray
    rpm: np.ndarray
    conf: np.ndarray
    direction: np.ndarray
    info: dict
    warnings: list = field(default_factory=list)
    doubts: list = field(default_factory=list)

    @property
    def hop(self) -> float:
        return float(self.times[1] - self.times[0]) if len(self.times) > 1 else 0.01


@dataclass
class Loop:
    position: str
    load: str
    rpm: float
    audio: np.ndarray
    n_cycles: int
    source_seconds: float | None
    max_shift: float | None
    sources: list
    mean_conf: float | None = None
    derived: bool = False
    metrics: dict = field(default_factory=dict)
    grade: str = "C"
    reasons: list = field(default_factory=list)
    gain_db: float = 0.0
    file: str = ""
    used_seconds: float | None = None
    unchecked: list = field(default_factory=list)


@dataclass
class OneShot:
    position: str
    name: str
    audio: np.ndarray
    source: str
    file: str = ""


def log(msg: str) -> None:
    print(msg, flush=True)


def direction_of(times: np.ndarray, rpm: np.ndarray, kind: str) -> np.ndarray:
    """Per frame: +1 RPM rising (throttle open), -1 falling (throttle closed), 0 steady, NaN unknown."""
    out = np.full(len(rpm), np.nan)
    ok = np.isfinite(rpm)
    if ok.sum() < 5:
        return out
    if kind in ("idle", "hold"):
        out[ok] = 0.0
        return out
    hop = float(np.median(np.diff(times)))
    lr = np.interp(times, times[ok], np.log(rpm[ok]))
    k = max(3, int(round(0.15 / hop)) | 1)
    sm = np.convolve(np.pad(lr, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
    rate = np.gradient(sm, hop)
    out[ok] = np.where(rate[ok] > RATE_THRESHOLD, 1.0, np.where(rate[ok] < -RATE_THRESHOLD, -1.0, 0.0))
    return out


def load_mask(tr: Tracked, load: str) -> np.ndarray:
    good = np.isfinite(tr.rpm) & (tr.conf >= MIN_CONF)
    if load == "on":
        return good & (tr.direction >= 0)
    if load == "off":
        return good & (tr.direction < 0)
    return good & (tr.direction == 0)


def _cache_key(man: Manifest, clip: Clip, hints: dict) -> str:
    blob = json.dumps([audio_io.file_hash(man.clip_path(clip)), clip.trim, hints, rpm_tracker.VERSION], sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def clip_hints(man: Manifest, clip: Clip) -> dict:
    h = man.engine.hints()
    h.update({"kind": clip.kind, "position": clip.position, "cycle_revs": man.engine.cycle_revs})
    if clip.rpm_min:
        h["rpm_min"] = clip.rpm_min
    if clip.rpm_max:
        h["rpm_max"] = clip.rpm_max
    if clip.anchors:
        h["anchors"] = [list(a) for a in clip.anchors]
    return h


def track_clip(man: Manifest, clip: Clip, use_cache: bool = True) -> Tracked:
    y = audio_io.decode(man.clip_path(clip), SR, mono=True, trim=clip.trim)
    hints = clip_hints(man, clip)
    work = man.root / "work"
    cache = work / f"{clip.id}.{_cache_key(man, clip, hints)}.npz"
    if use_cache and cache.exists():
        z = np.load(cache)
        times, rpm, conf, notes = z["times"], z["rpm"], z["conf"], json.loads(str(z["notes"]))
    else:
        res = rpm_tracker.track(y, SR, hints)
        times, rpm, conf = (np.asarray(res[k], float) for k in ("times", "rpm", "confidence"))
        notes = list(res.get("info", {}).get("warnings", []))
        work.mkdir(exist_ok=True)
        for old in work.glob(f"{clip.id}.*.npz"):
            old.unlink()
        np.savez(cache, times=times, rpm=rpm, conf=conf, notes=json.dumps(notes))
    info = audio_io.probe(man.clip_path(clip))
    tr = Tracked(clip, y, times, rpm, conf, direction_of(times, rpm, clip.kind), info)
    tr.warnings, jumps = clip_warnings(man, tr)
    tr.doubts = jumps + notes
    tr.warnings += notes
    if tr.doubts and clip.checked:
        tr.warnings.append("Marked checked in car.yaml: loops from this clip are not downgraded for the warnings above.")
    return tr


def clip_warnings(man: Manifest, tr: Tracked) -> tuple:
    """(all warnings, the ones among them that put the RPM track itself in doubt)."""
    w, doubt = [], []
    eng = man.engine
    peak = float(np.abs(tr.y).max())
    if peak >= 0.999 and np.mean(np.abs(tr.y) >= 0.98) > 1e-4:
        w.append("The recording is clipped; loud passages will sound harsh in the loops.")
    if tr.info.get("bit_rate") and tr.info["codec"] == "mp3" and tr.info["bit_rate"] < 96000:
        w.append(f"Low mp3 bitrate ({tr.info['bit_rate'] // 1000} kbps); high frequencies are already degraded.")
    ok = np.isfinite(tr.rpm)
    if ok.mean() < 0.2:
        w.append("The engine was tracked in under 20 % of the clip. Check the labels, or add rpm_hint / anchors.")
        return w, doubt
    r = tr.rpm[ok]
    if tr.clip.kind == "idle":
        med = float(np.median(r))
        if not 0.7 * eng.idle_rpm <= med <= 1.45 * eng.idle_rpm:
            w.append(f"Tracked idle is {med:.0f} rpm but car.yaml says {eng.idle_rpm:.0f}. One of them is wrong; "
                     "a factor near 2 or 1.5 means the tracker locked onto the wrong engine order.")
    if np.percentile(r, 99) > 1.08 * eng.redline_rpm:
        w.append(f"Tracked RPM reaches {np.percentile(r, 99):.0f}, above the stated redline of {eng.redline_rpm:.0f}.")
    low = ok & (tr.conf < MIN_CONF)
    if low.sum() * tr.hop > 0.5:
        spans = _spans(low, tr.times)
        txt = ", ".join(f"{a:.1f}-{b:.1f} s" for a, b in spans[:4]) + (" ..." if len(spans) > 4 else "")
        w.append(f"Low tracking confidence for {low.sum() * tr.hop:.1f} s ({txt}); those parts are not used for loops.")
    jump = np.abs(np.diff(np.log(np.where(ok, tr.rpm, np.nan))))
    if np.nansum(jump > 0.25) > 0:
        doubt.append("The RPM track has sudden jumps; look at the spectrogram overlay before trusting loops from this clip.")
    return w + doubt, doubt


def _spans(mask: np.ndarray, times: np.ndarray) -> list:
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = times[i]
        if not m and start is not None:
            out.append((float(start), float(times[i])))
            start = None
    if start is not None:
        out.append((float(start), float(times[-1])))
    return out


def idle_target(man: Manifest, tracked: list) -> float:
    vals = [np.median(t.rpm[np.isfinite(t.rpm)]) for t in tracked if t.clip.kind == "idle" and np.isfinite(t.rpm).sum() > 20]
    idle = float(np.median(vals)) if vals else man.engine.idle_rpm
    if not 0.7 * man.engine.idle_rpm <= idle <= 1.45 * man.engine.idle_rpm:
        idle = man.engine.idle_rpm
    return float(round(idle / 10.0) * 10)


def plan_targets(man: Manifest, tracked: list) -> tuple:
    """(idle_rpm, [targets above idle])."""
    idle = idle_target(man, tracked)
    out = man.output
    if out.rpms != "auto":
        rp = sorted(float(r) for r in out.rpms)
        return idle, [r for r in rp if r > idle * 1.1]
    tops = [np.percentile(t.rpm[np.isfinite(t.rpm)], 99.5) for t in tracked if np.isfinite(t.rpm).sum() > 20]
    top = min(max(tops) if tops else idle, man.engine.redline_rpm * 1.02)
    limit = top * (1 + REACH)
    if out.spacing == "geometric":
        q = 2.0 ** (out.semitones / 12.0)
        n = int(np.floor(np.log(limit / idle) / np.log(q)))
        return idle, [float(round(idle * q ** k / 10.0) * 10) for k in range(1, n + 1)]
    first = np.ceil(idle * 1.2 / out.step) * out.step
    return idle, [float(r) for r in np.arange(first, limit + 1e-6, out.step)]


def coverage_seconds(tracked: list, target: float, load: str) -> float:
    s = 0.0
    for t in tracked:
        m = load_mask(t, load) & (np.abs(np.where(np.isfinite(t.rpm), t.rpm, 0.0) / target - 1.0) < REACH)
        s += float(m.sum()) * t.hop
    return s


def build_position(man: Manifest, pos: str, tracked: list, idle: float, targets: list) -> list:
    mine = [t for t in tracked if t.clip.position == pos]
    hints = man.engine.hints()
    hints.update({"position": pos, "cycle_revs": man.engine.cycle_revs})
    cfg = {"min_s": man.output.min_s, "max_s": man.output.max_s}
    jobs = [(idle, "any")] + [(r, ld) for r in targets for ld in man.output.loads]
    out = []
    for target, load in jobs:
        cover = coverage_seconds(mine, target, load)
        if cover < MIN_COVERAGE_S:
            continue
        clips = [{"y": t.y, "sr": SR, "times": t.times, "rpm": np.where(t.conf >= MIN_CONF, t.rpm, np.nan),
                  "kind": t.clip.kind, "id": t.clip.id} for t in mine]
        res = loop_builder.build_loop(clips, target, load, hints, cfg)
        if res is None:
            continue
        meta = res.get("meta", {})
        near = [load_mask(t, load) & (np.abs(np.nan_to_num(t.rpm) / target - 1) < REACH) for t in mine]
        confs = [float(np.mean(t.conf[m])) for t, m in zip(mine, near) if m.any()]
        flagged = {t.clip.id: t.clip.file for t in mine if t.doubts and not t.clip.checked}
        out.append(Loop(pos, load, float(target), np.asarray(res["audio"], np.float64), int(res["n_cycles"]),
                        cover, meta.get("max_shift"), meta.get("sources", []),
                        float(np.mean(confs)) if confs else None, used_seconds=meta.get("source_seconds"),
                        unchecked=[Path(flagged[i]).name for i in meta.get("sources", []) if i in flagged]))
        log(f"  {pos:11s} {load:3s} {target:6.0f} rpm  {len(res['audio']) / SR:.2f} s  from {cover:.2f} s within "
            f"{100 * REACH:.0f} %, {meta.get('planner', '?')}")
    return out


def derive_positions(man: Manifest, loops: list) -> list:
    made = []
    for d in man.derive:
        have = {(lp.load, lp.rpm): lp for lp in loops if lp.position == d.position}
        src = {(lp.load, lp.rpm): lp for lp in loops if lp.position == d.source}
        if not src:
            log(f"  derive {d.position}: no {d.source} loops to derive from")
            continue
        if d.method == "match_eq":
            pairs = [(src[k].audio, have[k].audio) for k in have if k in src]
            if not pairs:
                log(f"  derive {d.position}: no RPM where both {d.source} and {d.position} have a loop; using the generic preset")
                freqs, gain = position_eq.preset_curve(d.source, d.position)
            else:
                freqs, gain = position_eq.transfer_curve(pairs, SR)
        else:
            freqs, gain = position_eq.preset_curve(d.source, d.position)
        for k, lp in src.items():
            if k in have:
                continue
            audio = position_eq.apply_curve(lp.audio, SR, freqs, gain)
            made.append(Loop(d.position, lp.load, lp.rpm, audio, lp.n_cycles, lp.source_seconds, lp.max_shift,
                             lp.sources, lp.mean_conf, derived=True, used_seconds=lp.used_seconds,
                             unchecked=list(lp.unchecked)))
            log(f"  {d.position:11s} {lp.load:3s} {lp.rpm:6.0f} rpm  derived from {d.source}")
    return made


def _fit_levels(rpms: np.ndarray, db: np.ndarray) -> np.ndarray:
    if len(rpms) < 3:
        return db.copy()
    x = np.log(rpms)
    deg = 2 if len(rpms) >= 5 else 1
    w = np.ones(len(x))
    for _ in range(3):
        fit = np.polyval(np.polyfit(x, db, deg, w=w), x)
        res = np.abs(db - fit)
        w = 1.0 / np.maximum(1.0, res / 1.5)
    return fit


def apply_levels(man: Manifest, loops: list) -> None:
    """Remove level jumps between neighbouring loops, then set each position's loudest peak to peak_dbfs."""
    mode = man.output.level
    for pos in {lp.position for lp in loops}:
        mine = [lp for lp in loops if lp.position == pos]
        nat = np.array([10 * np.log10(np.mean(lp.audio ** 2) + 1e-18) for lp in mine])
        tgt = nat.copy()
        if mode == "equal":
            tgt[:] = np.median(nat)
        elif mode == "smooth":
            for load in ("on", "off"):
                idx = [i for i, lp in enumerate(mine) if lp.load in (load, "any")]
                if len(idx) >= 3:
                    fit = _fit_levels(np.array([mine[i].rpm for i in idx]), nat[idx])
                    for j, i in enumerate(idx):
                        if mine[i].load == load:
                            tgt[i] = fit[j]
        gains = 10 ** ((tgt - nat) / 20.0)
        peak = max(float(np.abs(lp.audio).max()) * g for lp, g in zip(mine, gains))
        common = 10 ** (man.output.peak_dbfs / 20.0) / max(peak, 1e-9)
        for lp, g in zip(mine, gains):
            lp.audio = lp.audio * g * common
            lp.gain_db = float(20 * np.log10(g * common))


def cycle_harmonics(audio: np.ndarray, n_cycles: int, count: int = PHASE_HARMONICS) -> np.ndarray:
    """Complex amplitude of the first engine-cycle harmonics of a periodic loop."""
    spec = np.fft.rfft(audio)
    idx = np.arange(1, count + 1) * n_cycles
    out = np.zeros(count, complex)
    ok = idx < len(spec)
    out[ok] = spec[idx[ok]]
    return out


def phase_offset_cycles(ref: np.ndarray, other: np.ndarray) -> float:
    """Delay, in engine cycles (0..1), that best lines `other` up with `ref` (both from cycle_harmonics)."""
    cross = ref * np.conj(other)
    grid = np.zeros(PHASE_GRID, complex)
    grid[1:len(cross) + 1] = cross
    corr = np.fft.ifft(grid).real
    return float(np.argmax(corr)) / PHASE_GRID


def align_phases(loops: list) -> None:
    """Rotate every loop of a position so all start at the same point of the engine cycle.

    Game engines advance all loops through the cycle at the same rate, so loops that start in phase stay in
    phase and crossfade without comb filtering. Rotating a seamless loop is lossless.
    """
    for pos in {lp.position for lp in loops}:
        mine = sorted((lp for lp in loops if lp.position == pos), key=lambda lp: (lp.rpm, lp.load != "any", lp.load != "on"))
        last = {}
        for lp in mine:
            ref = None
            if lp.load == "off" and last.get("on") is not None and last["on"][0] == lp.rpm:
                ref = last["on"][1]
            if ref is None:
                prev = last.get(lp.load) or last.get("on") or last.get("any") or last.get("off")
                ref = prev[1] if prev else None
            if ref is not None:
                phi = phase_offset_cycles(ref, cycle_harmonics(lp.audio, lp.n_cycles))
                shift = int(round(phi * len(lp.audio) / lp.n_cycles))
                lp.audio = np.roll(lp.audio, shift)
            last[lp.load] = (lp.rpm, cycle_harmonics(lp.audio, lp.n_cycles))
            if lp.load == "any":
                last["on"] = last["off"] = last["any"]


def extract_oneshots(man: Manifest, tracked: list, loops: list) -> list:
    """Engine-start samples, level-matched to the idle loop of the same position when there is one."""
    out = []
    limit = 10 ** (man.output.peak_dbfs / 20.0)
    for t in tracked:
        if t.clip.kind != "cold_start":
            continue
        cut = oneshots.extract_start(t.y, SR, t.times, t.rpm)
        if cut is None:
            log(f"  {t.clip.file}: no engine start found")
            continue
        audio = cut["audio"]
        idle = next((lp for lp in loops if lp.position == t.clip.position and lp.load == "any" and not lp.derived), None)
        gain = limit / max(float(np.abs(audio).max()), 1e-9)
        if idle is not None:
            idle_db = 10 * np.log10(np.mean(idle.audio ** 2) + 1e-18)
            gain = min(gain, 10 ** ((idle_db - cut["settled_rms_db"]) / 20.0))
        n = sum(1 for o in out if o.position == t.clip.position)
        out.append(OneShot(t.clip.position, "start" if n == 0 else f"start{n + 1}", audio * gain, t.clip.file))
        log(f"  {t.clip.position:11s} start    {len(audio) / SR:.2f} s  from {t.clip.file}")
    return out


def write_oneshots(man: Manifest, shots: list, out_dir: Path) -> None:
    for o in shots:
        o.file = f"{o.position}/{man.slug}_{o.position}_{o.name}.{man.output.format}"
        audio = o.audio
        if man.output.sample_rate != SR:
            from scipy import signal
            audio = signal.resample_poly(audio, man.output.sample_rate, SR)
        audio_io.write_audio(out_dir / "oneshots" / o.file, audio, man.output.sample_rate, man.output.bit_depth, man.output.format)


def grade_loops(man: Manifest, loops: list) -> None:
    for lp in loops:
        lp.metrics = quality.measure(lp.audio, SR, lp.rpm, lp.n_cycles, man.engine.cycle_revs)
        lp.grade, lp.reasons = quality.grade(lp.metrics, lp.source_seconds, lp.max_shift, lp.derived, lp.mean_conf,
                                             lp.unchecked)


def loop_filename(man: Manifest, lp: Loop) -> str:
    load = {"on": "on", "off": "off", "any": "idle"}[lp.load]
    return f"{lp.position}/{man.slug}_{lp.position}_{load}_{int(round(lp.rpm)):05d}.{man.output.format}"


def _clear(root: Path) -> None:
    if root.exists():
        for old in root.rglob("*"):
            if old.is_file():
                old.unlink()


def write_loops(man: Manifest, loops: list, out_dir: Path) -> dict:
    root = out_dir / "loops"
    for lp in loops:
        lp.file = loop_filename(man, lp)
        audio = lp.audio
        if man.output.sample_rate != SR:
            audio = export._resample_loop(audio, SR, man.output.sample_rate)
        audio_io.write_loop(root / lp.file, audio, man.output.sample_rate, man.output.bit_depth, man.output.format)
    index = {
        "car": {"name": man.name, "slug": man.slug}, "engine": man.engine.hints(), "carsynth": __version__,
        "sample_rate": man.output.sample_rate,
        "loops": [{"file": "loops/" + lp.file, "position": lp.position, "load": lp.load, "rpm": lp.rpm,
                   "n_cycles": lp.n_cycles, "seconds": len(lp.audio) / SR, "grade": lp.grade, "reasons": lp.reasons,
                   "gain_db": round(lp.gain_db, 2), "derived": lp.derived, "sources": lp.sources,
                   "source_seconds": lp.source_seconds, "used_seconds": lp.used_seconds, "max_shift": lp.max_shift,
                   "metrics": {k: round(float(v), 4) for k, v in lp.metrics.items()}} for lp in loops],
    }
    return index


def advice(man: Manifest, tracked: list, positions: list, idle: float, targets: list) -> list:
    tips = []
    for pos in positions:
        mine = [t for t in tracked if t.clip.position == pos]
        if not mine:
            continue
        if not any(t.clip.kind == "idle" for t in mine):
            tips.append(f"{pos.replace('_', ' ')}: no idle recording. Ten seconds of warm idle gives a clean idle loop.")
        for load, word in (("on", "on throttle"), ("off", "off throttle")):
            if load not in man.output.loads:
                continue
            thin = [r for r in targets if r <= man.engine.redline_rpm and coverage_seconds(mine, r, load) < quality.THIN_SOURCE_S]
            if thin:
                rng = f"{thin[0]:,.0f}" if len(thin) == 1 else f"{thin[0]:,.0f}-{thin[-1]:,.0f}"
                how = ("a slow rev that takes 5-10 s to climb" if load == "on" else "letting the revs fall with the throttle closed from high RPM")
                tips.append(f"{pos.replace('_', ' ')} · {word}: thin or missing material at {rng} rpm. Record {how}, "
                            "or hold steady for 3 s at a few RPMs.")
    return tips


def report_data(man: Manifest, tracked: list, loops: list, idle: float, targets: list, shots: list = ()) -> dict:
    eng = man.engine
    firing_per_rpm = eng.cylinders / (60.0 * eng.cycle_revs)
    positions = list(dict.fromkeys([t.clip.position for t in tracked] + [lp.position for lp in loops]))
    clips = []
    for t in tracked:
        ok = np.isfinite(t.rpm)
        top = float(np.percentile(t.rpm[ok], 99.5)) if ok.any() else eng.redline_rpm * 0.5
        fmax = float(np.clip(np.ceil(1.7 * firing_per_rpm * top / 100.0) * 100.0, 400.0, 3000.0))
        clips.append({
            "id": t.clip.id, "file": t.clip.file, "position": t.clip.position, "kind": t.clip.kind,
            "duration": len(t.y) / SR, "track": report.thin_track(t.times, t.rpm, t.conf),
            "spec_png_b64": report.spectrogram_png_b64(t.y, SR, fmax), "spec_fmax": fmax, "firing_per_rpm": firing_per_rpm,
            "voiced_pct": float(100 * ok.mean()), "rpm_min": float(np.min(t.rpm[ok])) if ok.any() else None,
            "rpm_max": float(np.max(t.rpm[ok])) if ok.any() else None,
            "mean_conf": float(np.mean(t.conf[ok])) if ok.any() else 0.0, "warnings": t.warnings,
        })
    recorded = list(dict.fromkeys(t.clip.position for t in tracked))
    cov_rpms = [idle] + list(targets)
    rows = []
    for pos in recorded:
        mine = [t for t in tracked if t.clip.position == pos]
        for load in man.output.loads:
            rows.append({"position": pos, "load": load,
                         "seconds": [round(coverage_seconds(mine, r, "any" if i == 0 else load), 2)
                                     for i, r in enumerate(cov_rpms)]})
    order = {"any": 0, "on": 1, "off": 2}
    loops_sorted = sorted(loops, key=lambda lp: (positions.index(lp.position), lp.rpm, order[lp.load]))
    return {
        "car": {"name": man.name, "slug": man.slug},
        "engine": {"layout": eng.layout, "cylinders": eng.cylinders, "idle_rpm": eng.idle_rpm, "redline_rpm": eng.redline_rpm},
        "version": __version__, "built_at": dt.date.today().isoformat(), "sample_rate": SR, "positions": positions,
        "clips": clips, "coverage": {"rpms": cov_rpms, "rows": rows},
        "advice": advice(man, tracked, recorded, idle, targets),
        "oneshots": [{"id": f"o{i}", "position": o.position, "name": o.name, "duration": len(o.audio) / SR, "source": o.source,
                      "audio_b64": report.loop_flac_b64(o.audio, SR)} for i, o in enumerate(shots)],
        "loops": [{"id": f"l{i}", "position": lp.position, "load": lp.load, "rpm": lp.rpm, "duration": len(lp.audio) / SR,
                   "n_cycles": lp.n_cycles, "grade": lp.grade, "reasons": lp.reasons,
                   "metrics": {"rpm_err_pct": lp.metrics["rpm_err_pct"], "seam": lp.metrics["seam"], "hnr_db": lp.metrics["hnr_db"]},
                   "source_seconds": lp.source_seconds, "derived": lp.derived,
                   "audio_b64": report.loop_flac_b64(lp.audio, SR)} for i, lp in enumerate(loops_sorted)],
    }


def analyse(man: Manifest, use_cache: bool = True) -> list:
    tracked = []
    for clip in man.clips:
        if not clip.use:
            continue
        log(f"tracking {clip.file} ({clip.position}, {clip.kind})")
        t = track_clip(man, clip, use_cache)
        ok = np.isfinite(t.rpm)
        rng = f"{np.min(t.rpm[ok]):.0f}-{np.max(t.rpm[ok]):.0f} rpm" if ok.any() else "engine not found"
        log(f"  {len(t.y) / SR:.1f} s, tracked {100 * ok.mean():.0f} %, {rng}")
        for w in t.warnings:
            log(f"  WARNING {w}")
        tracked.append(t)
    return tracked


def build(man: Manifest, out_dir: Path | None = None, use_cache: bool = True, loops_wanted: bool = True) -> dict:
    out_dir = Path(out_dir) if out_dir else man.root / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    tracked = analyse(man, use_cache)
    idle, targets = plan_targets(man, tracked)
    loops, shots = [], []
    if loops_wanted:
        positions = man.positions() if man.output.positions == "auto" else [p for p in man.output.positions]
        log(f"building loops: idle {idle:.0f} rpm, targets {', '.join(f'{r:.0f}' for r in targets)}")
        for pos in positions:
            if any(t.clip.position == pos for t in tracked):
                loops += build_position(man, pos, tracked, idle, targets)
        loops += derive_positions(man, loops)
        _clear(out_dir / "loops")
        _clear(out_dir / "oneshots")
        index = {"car": {"name": man.name, "slug": man.slug}, "loops": []}
        if loops:
            align_phases(loops)
            apply_levels(man, loops)
            grade_loops(man, loops)
            index = write_loops(man, loops, out_dir)
        shots = extract_oneshots(man, tracked, loops)
        write_oneshots(man, shots, out_dir)
        index["oneshots"] = [{"file": "oneshots/" + o.file, "position": o.position, "name": o.name,
                              "seconds": len(o.audio) / SR, "source": o.source} for o in shots]
        (out_dir / "loops.json").write_text(json.dumps(index, indent=1))
        for preset in man.output.presets:
            made = export.run(preset, man, loops, out_dir, SR)
            log(f"export {preset}: {len(made)} files under {out_dir / 'export' / preset}")
    data = report_data(man, tracked, loops, idle, targets, shots)
    path = report.write_report(data, out_dir / "report.html")
    grades = {g: sum(1 for lp in loops if lp.grade == g) for g in "ABC"}
    log(f"report: {path}")
    if loops:
        log(f"loops: {len(loops)} built, {grades['A']} good, {grades['B']} to check, {grades['C']} poor -> {out_dir / 'loops'}")
    return {"tracked": tracked, "loops": loops, "oneshots": shots, "idle": idle, "targets": targets, "report": path,
            "grades": grades, "out_dir": out_dir}
