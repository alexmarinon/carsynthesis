"""car.yaml + raw recordings -> tracked clips -> graded loops -> report. Deterministic for fixed inputs."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

import numpy as np

from scipy import ndimage

from . import __version__, audio_io, export, oneshots, quality, report
from . import loops as loop_builder
from . import position as position_eq
from . import rpm as rpm_tracker
from .manifest import EFFECTS, Clip, Manifest, fast_idle_word

SR = audio_io.SR
REACH = 0.06
MATCH_POINTS = 4              # RPMs at which two recordings are compared, the ones both cover best, two steps apart
TONE_SHARE = 0.8              # tone: smooth moves a loop this far towards the ladder's fitted tone,
TONE_BANDS = 9                # by a curve this many third-octave bands wide,
TONE_LIMIT_DB = 8.0           # of at most this much
MOTION_WORD = {"steady": "held", "on": "rising", "off": "falling"}
STEADY_SPAN_S = 0.5           # for that comparison the engine is held where its RPM moves by less than
STEADY_LOG = 0.04             # this much in ln(rpm) over this time
MIN_CONF = 0.3
MIN_COVERAGE_S = 0.12
PHASE_HARMONICS = 48
PHASE_GRID = 4096
PHASE_REACH = np.pi / 4       # neighbouring loops may differ by this much in the phase of an engine order
IDLE_BAND = 0.15              # a recording idles while its RPM is this near the idle loop's
START_JUMP = 0.22             # ln(rpm) between the end of a start and the idle loop it leads to, above which the join is heard
HEADROOM_DB = 6.0             # by at most this the loops are turned down so that the engine start fits above its idle
STEP_HARMONICS = 16           # harmonics of the engine cycle (order 8 of a four-stroke) that blended voices bring into phase
JUMP_LOG = 0.25
HINT_SLACK = 0.07             # octaves a track may leave rpm_hint by, as in the tracker's own range cost
PLATEAU_S = 1.0
PLATEAU_BAND = 0.03
MIN_TRACKED = 20              # tracked frames below which a clip says nothing about its RPM
PAST_END_S = 0.25             # an exact anchor this far after the end of a clip is still its end
SPAN_GAP_S = 0.2              # low-confidence spans closer than this are listed as one
HINT_PINS = 1.4               # an rpm_hint whose max is under this many times its min (with HINT_SLACK either side,
                              # under 1.5) cannot hold two readings of a clip, so it states one
VOLUME_SHARE = 0.45           # of the loudness range of the real engine that Loop.volume keeps: a car is 40 dB louder at the redline than at idle
DRAFT_KINDS = ("rev", "sweep", "pull", "coast", "limiter", "driving")     # clips in which the RPM moves: these get a
DRAFT_CONF = 0.75             # draft of a guide when their mean confidence is below this or with one of these doubts
DRAFT_DOUBTS = ("engine order is ambiguous", "leaves the stated rpm_hint")
LOAD_WORD = {"on": "on throttle", "off": "off throttle", "any": "idle"}


@dataclass
class Tracked:
    clip: Clip
    y: np.ndarray
    times: np.ndarray
    rpm: np.ndarray
    conf: np.ndarray
    info: dict
    warnings: list = field(default_factory=list)
    doubts: list = field(default_factory=list)
    masks: dict = field(default_factory=dict, repr=False)
    filled: np.ndarray | None = None        # frames of a guided clip that carry the guide's RPM, not a followed one
    draft: list = field(default_factory=list)       # points of a drafted guide, for a person: no loop uses it

    @property
    def followed(self) -> np.ndarray:
        """Frames in which the tracker followed the engine itself."""
        ok = np.isfinite(self.rpm)
        return ok if self.filled is None else ok & ~self.filled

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
    other_direction: float | None = None
    distinct_cycles: int | None = None
    files: tuple = ()
    natural_db: float = 0.0         # level as recorded, against the loudest loop of the position
    volume: float = 1.0             # to play it at, 0 to 1


@dataclass
class OneShot:
    position: str
    name: str
    audio: np.ndarray
    source: str
    file: str = ""
    vs_idle_db: float | None = None     # settled end against the idle loop; below 0 where its peak kept it from matching
    volume: float | None = None         # to play it at, so that the idle loop goes on at the same level
    kind: str = "start"                 # or stop, pop
    idle_rpm: float | None = None       # of the idle loop it leads to or takes over from
    end_rpm: float | None = None        # of the engine where that loop comes in


def log(msg: str) -> None:
    print(msg, flush=True)


def builder_rpm(tr: Tracked) -> np.ndarray:
    """The RPM track as the loop builder gets it: frames of low confidence are unknown."""
    return np.where(tr.conf >= MIN_CONF, tr.rpm, np.nan)


def load_mask(tr: Tracked, load: str) -> np.ndarray:
    """Frames the loop builder takes as material for `load`, by the builder's own rule."""
    if load not in tr.masks:
        tr.masks[load] = loop_builder.load_matches(tr.times, builder_rpm(tr), load, tr.clip.kind, len(tr.y) / SR)
    return tr.masks[load]


def _cache_key(man: Manifest, clip: Clip, hints: dict) -> str:
    blob = json.dumps([audio_io.file_hash(man.clip_path(clip)), clip.trim, hints, rpm_tracker.VERSION, __version__],
                      sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def clip_hints(man: Manifest, clip: Clip) -> dict:
    h = man.engine.hints()
    h.update({"kind": clip.kind, "position": clip.position, "cycle_revs": man.engine.cycle_revs})
    if clip.rpm_min:
        h["rpm_min"] = clip.rpm_min
    if clip.rpm_max:
        h["rpm_max"] = clip.rpm_max
    if clip.anchors:
        h["anchors"] = [[t - clip.start, r] for t, r in clip.anchors]
    if clip.guide:
        h["guide"] = True
    return h


def _short(clip: Clip) -> str:
    """A clip's label without the folder of its file."""
    return clip.label[len(clip.file) - len(Path(clip.file).name):]


def track_clip(man: Manifest, clip: Clip, use_cache: bool = True) -> Tracked:
    probed = audio_io.probe(man.clip_path(clip))
    y = audio_io.decode_kept(man.clip_path(clip), clip.file, clip.trim)
    invalid = int(np.count_nonzero(~np.isfinite(y)))
    if invalid:
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    late = [f"{at:g}" for at in clip.pops if at - clip.start >= len(y) / SR]
    if late:
        raise audio_io.AudioError(f"{clip.label}: pops at {', '.join(late)} s, but the recording ends at {clip.start + len(y) / SR:.1f} s.")
    hints = clip_hints(man, clip)
    if clip.kind in EFFECTS:
        n = 1 + int(len(y) / SR / rpm_tracker.HOP_S)
        tr = Tracked(clip, y, np.arange(n) * rpm_tracker.HOP_S, np.full(n, np.nan), np.zeros(n), probed)
        tr.warnings, _ = clip_warnings(man, tr)
        return tr
    work = man.root / "work"
    cache = work / f"{clip.id}.{_cache_key(man, clip, hints)}.npz"
    if clip.exact:
        times = np.arange(1 + int(len(y) / SR / rpm_tracker.HOP_S)) * rpm_tracker.HOP_S
        at, value = np.array(sorted(hints["anchors"], key=lambda a: a[0])).T               # two at one time are a step, as written
        rpm = np.interp(times, at, value, left=np.nan, right=np.nan)
        conf, filled = np.isfinite(rpm).astype(float), np.zeros(len(rpm), bool)
        remarks, notes = [], [f"The anchor [{t + clip.start:g}, {r:g}] lies after the end of the recording ({len(y) / SR + clip.start:.1f} s). With "
                              "exact: true the RPM runs straight towards it, so a mistyped time makes every RPM before it wrong."
                              for t, r in zip(at, value) if t > len(y) / SR + PAST_END_S]
    elif use_cache and cache.exists():
        z = np.load(cache)
        times, rpm, conf, filled = z["times"], z["rpm"], z["conf"], z["filled"]
        notes, remarks = json.loads(str(z["notes"])), json.loads(str(z["remarks"]))
    else:
        res = rpm_tracker.track(y, SR, hints)
        times, rpm, conf = (np.asarray(res[k], float) for k in ("times", "rpm", "confidence"))
        filled = np.asarray(res.get("filled", np.zeros(len(rpm))), bool)
        info = res.get("info", {})
        notes = list(info.get("warnings", []))
        for t, r in info.get("anchors_unused", []):
            notes.append(f"The anchor [{t + clip.start:g}, {r:g}] was not used: the engine is not tracked within "
                         f"{rpm_tracker.ANCHOR_REACH_S:g} s of "
                         f"{t + clip.start:g} s. Anchor times count from the start of the file.")
        for t, r, got in info.get("anchors_missed", []):
            notes.append(f"The track passes {got:.0f} rpm at the anchor [{t + clip.start:g}, {r:g}] ({100 * (got / r - 1):+.0f} %). "
                         "An anchor that is off can pull the whole clip to a wrong ratio, and one the track cannot "
                         "reach means the track is off there: check the anchor's time and RPM against the overlay.")
        remarks = []
        for cut, where in zip(info.get("level_cut", []), ("start", "end")):
            if cut:
                remarks.append(f"{cut:.1f} s at the {where} of the clip repeat at the engine's RPM but are over "
                               f"{rpm_tracker.FIRED_DB:g} dB quieter than the rest, and were taken as engine not running. "
                               "If the engine was running there (microphone moved, recording level changed), that "
                               "part is simply left unused.")
        work.mkdir(exist_ok=True)
        for old in work.glob(f"{clip.id}.*.npz"):
            old.unlink()
        np.savez(cache, times=times, rpm=rpm, conf=conf, filled=filled, notes=json.dumps(notes), remarks=json.dumps(remarks))
    tr = Tracked(clip, y, times, rpm, conf, probed, filled=filled)
    tr.warnings, doubts = clip_warnings(man, tr)
    tr.doubts = doubts + notes
    tr.warnings += notes + remarks
    if invalid:
        tr.warnings.append(f"The recording contains {invalid} invalid samples (NaN or infinity); they were replaced by silence.")
    if tr.doubts and clip.checked:
        tr.warnings.append("Marked checked in car.yaml: loops from this clip are not downgraded for the warnings above.")
    return tr


def draft_guide(man: Manifest, tr: Tracked) -> list:
    """[[time_s, rpm], ...] from the start of the clip: a draft of the RPM curve of a moving clip whose track is in
    doubt, also written to work/<clip id>.guide.yaml as anchors to correct and paste. Empty where none is needed."""
    clip, ok = tr.clip, np.isfinite(tr.rpm)
    path = man.root / "work" / f"{clip.id}.guide.yaml"
    doubted = (not ok.any() or np.mean(tr.conf[ok]) < DRAFT_CONF
               or any(s in d for d in tr.doubts for s in DRAFT_DOUBTS))
    given = [[t - clip.start, r] for t, r in clip.anchors if t - clip.start <= len(tr.y) / SR]
    points = []
    if doubted and clip.kind in DRAFT_KINDS and not (clip.exact or clip.guide or clip.checked):
        hints = {**clip_hints(man, clip), "anchors": given}
        points = rpm_tracker.guide_points(*rpm_tracker.draft_guide(tr.y, SR, hints))
    if not points:
        path.unlink(missing_ok=True)
        return []
    near = rpm_tracker.DRAFT_POINT_S / 2
    points = sorted(given + [p for p in points if all(abs(p[0] - t) > near for t, _ in given)])
    rows = [f"[{round(t + clip.start, 6)}, {r:g}]" for t, r in points]
    rows = (",\n" + " " * 14).join(", ".join(rows[i:i + 8]) for i in range(0, len(rows), 8))
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"# Draft of the RPM curve of {clip.label}: a first guess, used for no loop.\n"
                    "# All or part of it may lie at half or twice the RPM or at another wrong ratio. Compare it\n"
                    "# with the spectrogram (dashed line in out/report.html), correct it, and put it into the clip\n"
                    "# in car.yaml in place of its anchors; every run writes this file anew. Set checked: true only\n"
                    "# after a look at the rebuilt report.\n"
                    f"    anchors: [{rows}]\n    guide: true\n", encoding="utf-8")
    return points


def clip_warnings(man: Manifest, tr: Tracked) -> tuple:
    """(all warnings, the ones among them that put the RPM track itself in doubt)."""
    w, doubt = [], []
    eng = man.engine
    peak = float(np.abs(tr.y).max())
    if peak >= 0.999 and np.mean(np.abs(tr.y) >= 0.98) > 1e-4:
        w.append("The recording is clipped; loud passages will sound harsh in the loops.")
    if tr.info.get("bit_rate") and tr.info["codec"] == "mp3" and tr.info["bit_rate"] < 96000:
        w.append(f"Low mp3 bitrate ({tr.info['bit_rate'] // 1000} kbps); high frequencies are already degraded.")
    if tr.clip.kind in EFFECTS:
        return w, []
    ok = np.isfinite(tr.rpm)
    if tr.clip.guide:
        taken = 100.0 * float((ok & ~tr.followed).sum()) / max(1, int(ok.sum()))
        doubt.append("The RPM of this clip follows the anchors in car.yaml (guide: true): they decide the engine order, "
                     "the tracker only refines the RPM between them"
                     + (f", and {taken:.0f} % of what is tracked is the curve through the anchors itself, where the "
                        "engine could not be followed" if taken >= 1 else "")
                     + ". A guide that is a whole ratio off gives loops at a wrong RPM, so compare the line with the "
                       "spectrogram before trusting them.")
    if tr.followed.mean() < 0.2:
        w.append("The engine was tracked in under 20 % of the clip. Check the labels, or add rpm_hint / anchors.")
        if ok.sum() < MIN_TRACKED:
            return w + doubt, doubt
    r = tr.rpm[ok]
    if tr.clip.kind == "idle" and not tr.clip.exact:
        med = float(np.median(r))
        if not (_near_stated_idle(man, med) or _hint_covers(tr.clip, med)):
            doubt.append(f"Tracked idle is {med:.0f} rpm but car.yaml says {eng.idle_rpm:.0f}. If this recording does idle "
                         f"near {med:.0f} rpm (a cold or fast idle), say so on the clip with rpm_hint: {{min, max}} about "
                         "15 % either side of it. Otherwise a factor near 2 or 1.5 means the tracker locked onto the "
                         "wrong engine order.")
        word = fast_idle_word(f"{Path(tr.clip.file).stem} {tr.clip.notes}")
        if word and not doubt and not (tr.clip.rpm_min or tr.clip.rpm_max):
            doubt.append(f"The description of this idle says '{word}', and no rpm_hint states what it sat at: it was read "
                         f"as an idle near {eng.idle_rpm:.0f} rpm, and a cold or fast idle read that way shows half its "
                         "true RPM. Set rpm_hint: {min, max} about 15 % either side of the RPM it sat at, also when "
                         "that is the stated idle.")
    if np.percentile(r, 99) > 1.08 * eng.redline_rpm:
        doubt.append(f"Tracked RPM reaches {np.percentile(r, 99):.0f}, above the stated redline of {eng.redline_rpm:.0f}.")
    lo, hi = tr.clip.rpm_min, tr.clip.rpm_max
    if (lo and np.percentile(r, 5) < lo * 2 ** -HINT_SLACK) or (hi and np.percentile(r, 95) > hi * 2 ** HINT_SLACK):
        stated = f"{lo:.0f}-{hi:.0f}" if lo and hi else f"from {lo:.0f}" if lo else f"up to {hi:.0f}"
        doubt.append(f"The track leaves the stated rpm_hint ({stated} rpm): it runs {np.percentile(r, 5):.0f}-"
                     f"{np.percentile(r, 95):.0f} rpm. Either the hint leaves part of the clip out (it must span "
                     "everything in the clip, idle at either end included: widen it, or trim the clip to the part it "
                     "describes), or the track is at a wrong ratio: look at the overlay, and if the hint is right, add "
                     "anchors.")
    low = ok & (tr.conf < MIN_CONF)
    if low.sum() * tr.hop > 0.5:
        spans = _spans(low, tr.times + tr.clip.start, SPAN_GAP_S)
        txt = ", ".join(f"{a:.1f}-{max(b, a + 0.1):.1f} s" for a, b in spans[:4]) + (" ..." if len(spans) > 4 else "")
        w.append(f"Low tracking confidence for {low.sum() * tr.hop:.1f} s, within {txt} of the file; those parts are "
                 "not used for loops.")
    if not tr.clip.exact and _jumps(tr.times, tr.rpm, tr.hop):
        doubt.append("The RPM track has sudden jumps; look at the spectrogram overlay before trusting loops from this clip.")
    return w + doubt, doubt


def _jumps(times: np.ndarray, rpm: np.ndarray, hop: float) -> bool:
    """True when the RPM moves faster between tracked frames, dropouts included, than an engine can."""
    i = np.flatnonzero(np.isfinite(rpm))
    if len(i) < 2:
        return False
    step = np.diff(np.log(rpm[i]))
    gap = np.maximum(np.diff(times[i]) - hop, 0.0)
    return bool(np.any((step > JUMP_LOG + rpm_tracker.LINK_RISE * gap) | (step < -JUMP_LOG - rpm_tracker.LINK_FALL * gap)))


def _spans(mask: np.ndarray, times: np.ndarray, gap: float = 0.0) -> list:
    """(start, end) of every run of marked frames; runs less than `gap` apart are joined."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = times[i]
        if not m and start is not None:
            out.append((float(start), float(times[i])))
            start = None
    if start is not None:
        out.append((float(start), float(times[-1])))
    joined = []
    for a, b in out:
        if joined and a - joined[-1][1] < gap:
            joined[-1] = (joined[-1][0], b)
        else:
            joined.append((a, b))
    return joined


def _near_stated_idle(man: Manifest, rpm: float) -> bool:
    return 0.7 * man.engine.idle_rpm <= rpm <= 1.45 * man.engine.idle_rpm


def _hint_covers(clip: Clip, rpm: float) -> bool:
    """The clip states its own RPM: as exact, or with both ends of a range too narrow to hold two readings that `rpm` lies in."""
    return clip.exact or bool(clip.rpm_min and clip.rpm_max and clip.rpm_max < HINT_PINS * clip.rpm_min
                and clip.rpm_min * 2 ** -HINT_SLACK <= rpm <= clip.rpm_max * 2 ** HINT_SLACK)


def _idle_values(man: Manifest, tracked: list, own: bool = False) -> list:
    """Idle RPMs of the idle recordings. For the car (`own` false): those near the stated idle whose track is not
    in doubt. For one position: also a doubted one (its loop is held at grade B) and one that idles elsewhere
    by its own rpm_hint (a cold idle)."""
    vals = []
    for t in tracked:
        if t.clip.kind != "idle" or np.isfinite(t.rpm).sum() <= MIN_TRACKED:
            continue
        med = float(np.median(t.rpm[np.isfinite(t.rpm)]))
        if (_near_stated_idle(man, med) and (own or t.clip.checked or not t.doubts)) or (own and _hint_covers(t.clip, med)):
            vals.append(med)
    return sorted(vals)


def idle_target(man: Manifest, tracked: list) -> float:
    """Idle RPM of the car: that of one of its idle recordings (the lower median; those of a layer only where the main
    voice has none), else the stated idle."""
    vals = _idle_values(man, [t for t in tracked if not t.clip.layer]) or _idle_values(man, tracked)
    idle = vals[(len(vals) - 1) // 2] if vals else man.engine.idle_rpm
    return float(round(idle / 10.0) * 10)


def position_idles(man: Manifest, mine: list, idle: float) -> list:
    """Idle RPMs of one position, lowest first; each gets an idle loop. Its own idle recordings count where they
    idle: recordings within REACH of each other as one (the lower median), within REACH / 2 of the car's idle as
    the car's. A position whose recordings all idle away from the stated idle by rpm_hint (cold or fast idles)
    keeps the car's idle as well, for what its other recordings hold there."""
    groups = []
    for v in _idle_values(man, mine, own=True):
        if groups and v <= groups[-1][0] * (1.0 + REACH):
            groups[-1].append(v)
        else:
            groups.append([v])
    own = [float(round(g[(len(g) - 1) // 2] / 10.0) * 10) for g in groups]
    own = [idle if abs(v / idle - 1.0) <= REACH / 2 else v for v in own]
    if not any(_near_stated_idle(man, v) for g in groups for v in g):
        own.append(idle)
    return sorted(set(own))


def hold_rpms(tracked: list) -> list:
    """RPMs at which `hold` recordings sit within +-PLATEAU_BAND for at least PLATEAU_S, rounded to 10 rpm.
    Plateaus within REACH of each other (one level found twice while the engine settles, two recordings of
    nearly the same level) count as one, at the mean of their RPMs weighted by how long each lasts; the closest
    pair is joined first, until no two levels are within REACH."""
    found, band = [], (1.0 + PLATEAU_BAND) ** 2
    for t in tracked:
        if t.clip.kind != "hold":
            continue
        good = np.isfinite(t.rpm) & (t.conf >= MIN_CONF)
        need = max(2, int(round(PLATEAU_S / t.hop)))
        i = 0
        while i + need <= len(good):
            if not good[i:i + need].all() or t.rpm[i:i + need].max() > t.rpm[i:i + need].min() * band:
                i += 1
                continue
            j = i + need
            lo, hi = float(t.rpm[i:j].min()), float(t.rpm[i:j].max())
            while j < len(good) and good[j] and max(hi, t.rpm[j]) <= min(lo, t.rpm[j]) * band:
                lo, hi = min(lo, float(t.rpm[j])), max(hi, float(t.rpm[j]))
                j += 1
            found.append((float(np.median(t.rpm[i:j])), (j - i) * t.hop))
            i = j
    levels = sorted(found)
    while len(levels) > 1:
        gaps = [levels[k + 1][0] / levels[k][0] for k in range(len(levels) - 1)]
        k = int(np.argmin(gaps))
        if gaps[k] > 1.0 + REACH + 1e-9:
            break
        (v0, s0), (v1, s1) = levels[k], levels[k + 1]
        levels[k:k + 2] = [((v0 * s0 + v1 * s1) / (s0 + s1), s0 + s1)]
    return [float(round(v / 10.0) * 10) for v, _ in levels]


def plan_targets(man: Manifest, tracked: list) -> tuple:
    """(idle_rpm, [targets above idle], notes on requested RPMs that are not built)."""
    idle = idle_target(man, tracked)
    out = man.output
    if out.rpms != "auto":
        rp = sorted({float(r) for r in out.rpms})
        low = [r for r in rp if r <= idle * 1.1]
        notes = [f"output.rpms: {', '.join(f'{r:.0f}' for r in low)} rpm not built; at or below the idle loop ({idle:.0f} rpm) "
                 "or within 10 % of it."] if low else []
        return idle, [r for r in rp if r > idle * 1.1], notes
    tops = [np.percentile(t.rpm[np.isfinite(t.rpm)], 99.5) for t in tracked if np.isfinite(t.rpm).sum() > 20]
    top = min(max(tops) if tops else idle, man.engine.redline_rpm * 1.02)
    limit = top * (1 + REACH)
    if out.spacing == "geometric":
        q = 2.0 ** (out.semitones / 12.0)
        n = int(np.floor(np.log(limit / idle) / np.log(q)))
        grid = [float(round(idle * q ** k / 10.0) * 10) for k in range(1, n + 1)]
    else:
        first = np.ceil(idle * 1.2 / out.step) * out.step
        grid = [float(r) for r in np.arange(first, limit + 1e-6, out.step)]
    held = [r for r in hold_rpms(tracked) if idle * 1.1 < r <= limit]
    return idle, sorted(set(held) | {g for g in grid if all(abs(g / h - 1.0) > REACH for h in held)}), []


def coverage_seconds(tracked: list, target: float, load: str, reach: float = REACH) -> float:
    s = 0.0
    for t in tracked:
        m = load_mask(t, load) & (np.abs(np.where(np.isfinite(t.rpm), t.rpm, 0.0) / target - 1.0) < reach)
        s += float(m.sum()) * t.hop
    return s


def _clear_of(targets: list, idles: list) -> list:
    """Targets that are not within reach of one of a position's idle loops."""
    return [r for r in targets if all(abs(r / own - 1.0) > REACH for own in idles)]


def _motion(t: Tracked) -> dict:
    """Frames of a clip by what the engine is doing: held at an RPM, pulling up or falling. An idle and a pull through
    idle RPM are both `on` material for a loop, but they do not sound alike."""
    rpm = builder_rpm(t)
    ok = np.isfinite(rpm)
    whole = {"idle": "steady", "hold": "steady", "pull": "on", "coast": "off"}.get(t.clip.kind)
    if whole:
        return {m: ok if m == whole else np.zeros(len(ok), bool) for m in ("steady", "on", "off")}
    span = max(1, int(round(STEADY_SPAN_S / t.hop)))
    lr = np.interp(np.arange(len(rpm)), np.flatnonzero(ok), np.log(rpm[ok])) if ok.any() else np.zeros(len(rpm))
    lr = ndimage.median_filter(lr, 2 * (span // 5) + 1, mode="nearest")
    at = np.arange(len(rpm))
    moved = lr[np.minimum(at + span // 2, len(rpm) - 1)] - lr[np.maximum(at - span // 2, 0)]
    steady = np.abs(moved) < STEADY_LOG
    return {"steady": ok & steady, "on": ok & ~steady & (moved > 0), "off": ok & ~steady & (moved < 0)}


def match_recordings(man: Manifest, pos: str, tracked: list) -> tuple:
    """(the clips of a position with the tone and level of their recordings brought together, notes).

    Every two recordings are compared at up to MATCH_POINTS RPMs that both cover with the engine doing the same (held,
    pulling up, falling), by a loop built from each alone; idles that nothing else links are compared halfway between
    them when both can be pitched there."""
    mine = [t for t in tracked if t.clip.position == pos]
    runs = [t for t in mine if t.clip.kind not in EFFECTS]
    setups = {}
    for t in runs:
        setups.setdefault(t.clip.recorded_as, []).append(t)
    if len(setups) < 2:
        return mine, []
    short = {n: n if any(t.clip.setup for t in ts) else Path(n).name for n, ts in setups.items()}
    hints = man.engine.hints()
    hints.update({"position": pos, "cycle_revs": man.engine.cycle_revs})
    cfg = {"min_s": man.output.min_s, "max_s": man.output.max_s}
    doing = {id(t): _motion(t) for t in runs}

    def loop(name, target, motion):
        clips = [{"y": t.y, "sr": SR, "times": t.times, "rpm": np.where(doing[id(t)][motion], t.rpm, np.nan),
                  "kind": "hold" if motion == "steady" else t.clip.kind, "id": t.clip.id} for t in setups[name]]
        res = loop_builder.build_loop(clips, target, "any", hints, cfg)
        return None if res is None else np.asarray(res["audio"], np.float64)

    def seconds(name, target, motion):
        return sum(float((doing[id(t)][motion] & (np.abs(np.nan_to_num(t.rpm) / target - 1.0) < REACH)).sum()) * t.hop for t in setups[name])

    seen, linked, built, where = [], set(), {}, {}

    def compare(a, b, target, motion):
        for n in (a, b):
            if (n, target, motion) not in built:
                built[n, target, motion] = loop(n, target, motion)
        got = {n: built[n, target, motion] for n in (a, b) if built[n, target, motion] is not None}
        if len(got) == 2:
            seen.append(got)
            linked.add((a, b))
            where.setdefault((a, b), []).append(f"{target:,.0f} {MOTION_WORD[motion]}")

    heard = [builder_rpm(t) for t in runs if np.isfinite(builder_rpm(t)).any()]
    lows, tops = ([float(np.nanpercentile(r, q)) for r in heard] for q in (0.5, 99.5))
    grid = np.geomspace(min(lows), max(tops), 2 + int(np.log(max(tops) / min(lows)) / REACH)) if heard else []
    cover = {(n, m): np.array([seconds(n, r, m) for r in grid]) for n in setups for m in ("steady", "on", "off")}
    names = sorted(setups)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ranked = sorted(((v, m, k) for m in ("steady", "on", "off") for k, v in enumerate(np.minimum(cover[a, m], cover[b, m]))
                             if v >= MIN_COVERAGE_S), reverse=True)
            taken = []
            for _, m, k in ranked:
                if len(taken) < MATCH_POINTS and all(abs(k - j) > 1 for j in taken):
                    taken.append(k)
                    compare(a, b, float(grid[k]), m)
    sits = [(n, float(np.nanmedian(t.rpm))) for n in setups for t in setups[n] if t.clip.kind == "idle" and np.isfinite(t.rpm).any()]
    for a, ra in sits:
        for b, rb in sits:
            if a < b and (a, b) not in linked and abs(np.log(rb / ra)) < loop_builder.GRAIN_REACH:
                compare(a, b, float(np.sqrt(ra * rb)), "steady")
    name = pos.replace("_", " ")
    alike = "no two recordings cover the same RPM with the engine doing the same (held, pulling up, falling)"
    if not seen:
        return mine, [f"{name}: match_recordings changed nothing; {alike}."]
    lead = man.output.match_recordings
    freqs, gains, groups = position_eq.matching_curves(seen, SR, lead if isinstance(lead, tuple) else ())
    notes = []
    alone = sorted(set(setups) - set(gains))
    if alone or len(groups) > 1:
        apart = [" + ".join(short[n] for n in g) for g in groups] + [short[n] for n in alone]
        notes.append(f"{name}: match_recordings could not bring all recordings together: between these groups {alike}: "
                     f"{'; '.join(apart)}.")
    for (a, b), at in where.items():
        log(f"  {pos}: {short[a]} and {short[b]} compared at {', '.join(at)} rpm")
    for n, g in gains.items():
        log(f"  {pos}: {short[n]} matched, {np.median(g):+.1f} dB overall, {np.min(g - np.median(g)):+.1f} to "
            f"{np.max(g - np.median(g)):+.1f} dB across the spectrum")
    out = []
    for t in mine:
        g = gains.get(t.clip.recorded_as)
        pad = np.zeros(SR // 5)
        y = t.y if g is None else position_eq.apply_curve(np.concatenate([t.y, pad]), SR, freqs, g)[:len(t.y)]
        out.append(replace(t, y=y))
    power = lambda y: 10 * np.log10(np.mean(y ** 2) + 1e-18)
    for layer in {t.clip.layer for t in mine if t.clip.layer and t.clip.exact}:      # simulated clips differ in level as they should
        known = [i for i, t in enumerate(mine) if t.clip.layer == layer and t.clip.exact]
        change = [power(out[i].y) - power(mine[i].y) for i in known]
        for i, c in zip(known, change):
            out[i].y = out[i].y * 10 ** ((np.mean(change) - c) / 20.0)
    return out, notes


def equalised(man: Manifest, tracked: list) -> list:
    """The clips with output.eq laid over them."""
    f, db = np.array(man.output.eq).T
    return [replace(t, y=position_eq.apply_curve(np.concatenate([t.y, np.zeros(SR // 5)]), SR, f, db)[:len(t.y)]) for t in tracked]


def in_step(main: Loop, under: Loop) -> np.ndarray:
    """The sound of `under`, turned to where its engine cycle lines up best with that of `main`, and the lines of its first
    engine orders turned into phase with the other's: two voices whose orders meet at random lose some of them and sound
    hollow. What swings around a line from cycle to cycle turns with it."""
    return in_phase(cycle_harmonics(main.audio, main.n_cycles), under.audio, under.n_cycles)


def in_phase(ref: np.ndarray, audio: np.ndarray, n_cycles: int, reach: float = 0.0) -> np.ndarray:
    """A loop shifted to where its engine cycle lines up best with `ref` (cycle_harmonics of another), and its first engine
    orders then turned to within `reach` (radians) of the phase they have there."""
    phi = phase_offset_cycles(ref, cycle_harmonics(audio, n_cycles))
    y = np.roll(audio, int(round(phi * len(audio) / n_cycles)))
    off = np.angle(ref[:STEP_HARMONICS] * np.conj(cycle_harmonics(y, n_cycles, STEP_HARMONICS)))
    turn = np.concatenate([[1.0], np.exp(1j * (off - np.clip(off, -reach, reach))), [1.0]])
    spec = np.fft.rfft(y)
    near = np.minimum(np.rint(np.arange(len(spec)) / n_cycles).astype(int), STEP_HARMONICS + 1)
    return np.fft.irfft(spec * turn[near], len(y))


def blend(main: Loop, under: Loop, level_db: float) -> Loop:
    """`main` with `under` beneath it at `level_db`, both with the same number of engine cycles and in step."""
    b = in_step(main, under)
    rms = float(np.sqrt(np.mean(main.audio ** 2)))
    y = main.audio / max(rms, 1e-12) + 10 ** (level_db / 20.0) * b / max(float(np.sqrt(np.mean(b ** 2))), 1e-12)
    both = [x for x in (main.mean_conf, under.mean_conf) if x is not None]
    return replace(main, audio=y * rms / max(float(np.sqrt(np.mean(y ** 2))), 1e-12), sources=main.sources + under.sources,
                   source_seconds=main.source_seconds + under.source_seconds, mean_conf=float(np.mean(both)) if both else None,
                   unchecked=main.unchecked + under.unchecked, files=tuple(sorted({*main.files, *under.files})))


def layer_level(level: float | tuple, rpm: float) -> float:
    """dB of a layer against the main voice at an RPM: one figure, or straight lines over ln(rpm) through ((rpm, dB), ...)."""
    if not isinstance(level, tuple):
        return level
    at, db = zip(*level)
    return float(np.interp(np.log(rpm), np.log(at), db))


def layer_gains_db(both: list, lone: list) -> list:
    """Gains for the loops only the layer has, so that they go on at the level of the main voice. `both` holds (layer's loop,
    main voice's loop) of the same RPM and throttle: along each throttle state the gain runs in straight lines over ln(rpm). An idle
    lies on the line of the throttle being open."""
    db = lambda p: 10 * np.log10(np.mean(p[1].audio ** 2) / max(np.mean(p[0].audio ** 2), 1e-18))
    out = []
    for lp in lone:
        load = next(ld for ld in (lp.load, "on", "off", "any") if any(p[0].load == ld for p in both))
        at, gain = zip(*sorted((np.log(p[0].rpm), db(p)) for p in both if p[0].load in ((load, "on") if lp.load == "any" else (load,))))
        out.append(float(np.interp(np.log(lp.rpm), at, gain)))
    return out


def build_layers(man: Manifest, pos: str, tracked: list, idle: float, targets: list) -> tuple:
    """(loops of a position with its layers blended, notes). Where only one voice has a loop, that one stands alone. A
    layer idles where the main voice does, when its idle can be pitched there. A layer that goes on above the main voice and has a loop
    for most of its own also gives them their level: only it knows how load and revs change it over the whole range."""
    mine = [t for t in tracked if t.clip.position == pos]
    main, notes = build_position(man, pos, [t for t in mine if not t.clip.layer], idle, targets)
    for layer in sorted({t.clip.layer for t in mine if t.clip.layer}):
        have = {(lp.load, lp.rpm): i for i, lp in enumerate(main)}
        log(f"  {pos}: layer '{layer}'")
        clips = [t for t in mine if t.clip.layer == layer]
        far = lambda rpm, own: abs(np.log(rpm / own))
        idles = {min([rpm for ld, rpm in have if ld == "any" and far(rpm, own) < loop_builder.GRAIN_REACH], key=lambda rpm: far(rpm, own),
                     default=own): own for own in position_idles(man, clips, idle)} if any(t.clip.kind == "idle" for t in clips) else None
        under, more = build_position(man, pos, clips, idle, targets, {k: main[i].n_cycles for k, i in have.items()}, idles)
        notes += [n for n in more if n not in notes]
        both = [(lp, main[have[lp.load, lp.rpm]]) for lp in under if (lp.load, lp.rpm) in have]
        lone = [lp for lp in under if (lp.load, lp.rpm) not in have]
        above = any(lp.rpm > max(over.rpm for over in main) for lp in lone) if main else False
        if both and lone and (len(both) == len(main) or above and 2 * len(both) >= len(main)):      # one voice sets the level over the revs
            paired = {(lp.load, lp.rpm) for lp, _ in both}
            rest = [over for over in main if (over.load, over.rpm) not in paired]
            log(f"  {pos}: layer '{layer}' sets the level of every loop"
                + (f"; between its own for {', '.join(f'{lp.load} {lp.rpm:.0f}' for lp in rest)}" if rest else ""))
            if any(lp.load == "any" for lp in rest) and not any(lp.load == "any" for lp in under):
                notes.append(f"{pos.replace('_', ' ')}: layer '{layer}' sets the level over the revs but has no idle, so how much quieter the "
                             "idle is than the revs is a guess (as in the recordings of the first voice). Give the layer an idle.")
                log(f"  WARNING {notes[-1]}")
            for over, gain in zip(rest, layer_gains_db([(over, lp) for lp, over in both], rest)):
                over.audio = over.audio * 10 ** (gain / 20.0)
            for lp, over in both:
                over.audio = over.audio * float(np.sqrt(np.mean(lp.audio ** 2) / max(np.mean(over.audio ** 2), 1e-18)))
        elif both:
            for lp, gain in zip(lone, layer_gains_db(both, lone)):
                lp.audio = lp.audio * 10 ** (gain / 20.0)
        for lp, over in both:
            if lp.n_cycles == over.n_cycles:
                main[have[lp.load, lp.rpm]] = blend(over, lp, layer_level(man.output.layers[layer], lp.rpm))
        main += lone
        main.sort(key=lambda lp: (lp.load != "any", lp.rpm, lp.load != "on"))
    return main, notes


def build_position(man: Manifest, pos: str, tracked: list, idle: float, targets: list, cycles: dict | None = None,
                   sits: dict | None = None) -> tuple:
    """(loops, notes on what could not be built). `cycles` fixes the length of a loop, {(load, rpm): engine cycles}, and
    `sits` the RPMs of the idle loops, {rpm: where the recordings idle}."""
    mine = [t for t in tracked if t.clip.position == pos]
    hints = man.engine.hints()
    hints.update({"position": pos, "cycle_revs": man.engine.cycle_revs})
    cfg = {"min_s": man.output.min_s, "max_s": man.output.max_s, "variety_s": man.output.variety_s}
    idles = sorted(sits) if sits else position_idles(man, mine, idle)
    name = pos.replace("_", " ")
    for own in idles:
        if own != idle:
            log(f"  {pos}: an idle recording of its own runs at {own:.0f} rpm, the car's idle loops at {idle:.0f}; "
                f"an idle loop is built at {own:.0f}")
    jobs = [(r, "any") for r in idles]
    jobs += [(r, ld) for r in _clear_of(targets, idles) for ld in man.output.loads]
    out, notes = [], []
    clips = [{"y": t.y, "sr": SR, "times": t.times, "rpm": builder_rpm(t), "kind": t.clip.kind, "id": t.clip.id} for t in mine]
    for r in (r for r in targets if r not in _clear_of(targets, idles)):
        near = min(idles, key=lambda own: abs(r / own - 1.0))
        text = f"{name}: {r:,.0f} rpm not built; within {100 * REACH:.0f} % of its idle loop at {near:,.0f} rpm."
        log(f"  {'WARNING ' if man.output.rpms != 'auto' else ''}{text}")
        if man.output.rpms != "auto":
            notes.append(text)
    for target, load in jobs:
        reach = REACH + (abs(float(np.log(target / sits[target]))) if sits and load == "any" else 0.0)
        cover = coverage_seconds(mine, target, load, reach)
        if cover < MIN_COVERAGE_S:
            continue
        n = (cycles or {}).get((load, float(target)))
        exact = n and {"min_s": (n - 0.25) * 60.0 * man.engine.cycle_revs / target, "max_s": (n + 0.25) * 60.0 * man.engine.cycle_revs / target}
        res = loop_builder.build_loop(clips, target, load, hints, {**cfg, **(exact or {}), "reach": reach})
        if res is None:
            notes.append(f"{name} · {LOAD_WORD[load]} {target:,.0f} rpm: {cover:.2f} s of recording within reach, but no loop "
                         "could be built from it.")
            log(f"  WARNING {notes[-1]}")
            continue
        meta = res.get("meta", {})
        near = [load_mask(t, load) & (np.abs(np.nan_to_num(t.rpm) / target - 1) < REACH) for t in mine]
        confs = [float(np.mean(t.conf[m])) for t, m in zip(mine, near) if m.any()]
        flagged = {t.clip.id: _short(t.clip) for t in mine if t.doubts and not t.clip.checked}
        out.append(Loop(pos, load, float(target), np.asarray(res["audio"], np.float64), int(res["n_cycles"]),
                        cover, meta.get("max_shift"), meta.get("sources", []),
                        float(np.mean(confs)) if confs else None, used_seconds=meta.get("source_seconds"),
                        unchecked=[flagged[i] for i in meta.get("sources", []) if i in flagged],
                        other_direction=meta.get("other_direction"), distinct_cycles=meta.get("distinct_cycles"),
                        files=tuple(sorted({t.clip.recorded_as for t in mine if t.clip.id in meta.get("sources", [])}))))
        log(f"  {pos:11s} {load:3s} {target:6.0f} rpm  {len(res['audio']) / SR:.2f} s  from {cover:.2f} s within "
            f"{100 * REACH:.0f} %, {meta.get('planner', '?')}")
    if any(t.clip.kind == "idle" for t in mine) and not any(lp.load == "any" for lp in out):
        notes.append(f"{name}: no idle loop. Its idle recording gave no usable material near "
                     f"{' or '.join(f'{r:,.0f}' for r in idles)} rpm; see the warnings on that recording.")
        log(f"  WARNING {notes[-1]}")
    return out, notes


def derive_positions(man: Manifest, loops: list, moves: dict | None = None) -> tuple:
    """(derived loops, notes on what could not be derived). `moves` is filled with {position: (source, how a sound is moved)}."""
    made, notes = [], []
    for d in man.derive:
        have = {(lp.load, lp.rpm): lp for lp in loops if lp.position == d.position}
        src = {(lp.load, lp.rpm): lp for lp in loops if lp.position == d.source}
        if not src:
            notes.append(f"derive {d.position}: no {d.source} loops to derive from.")
            log(f"  WARNING {notes[-1]}")
            continue
        own_idles = [lp for lp in have.values() if lp.load == "any"]
        own_idle = own_idles[0] if own_idles else None
        pairs = [(src[k].audio, have[k].audio) for k in have if k in src]
        idle_pairs = [(s, o) for s in src.values() if s.load == "any" for o in own_idles]
        if not pairs and idle_pairs:
            s, o = min(idle_pairs, key=lambda p: abs(np.log(p[1].rpm / p[0].rpm)))
            if abs(np.log(o.rpm / s.rpm)) < loop_builder.GRAIN_REACH:
                pairs = [(s.audio, o.audio)]
        try:
            if d.method == "yard":
                freqs = gain = None
            elif d.method == "match_eq" and pairs:
                freqs, gain = position_eq.transfer_curve(pairs, SR)
            else:
                freqs, gain = position_eq.preset_curve(d.source, d.position)
                if d.method == "match_eq":
                    notes.append(f"derive {d.position}: match_eq needs an RPM at which both {d.source} and {d.position} "
                                 "have a loop (a warm idle of each is enough). There is none, so the generic preset was used.")
                    log(f"  WARNING {notes[-1]}")
        except ValueError as err:
            notes.append(f"derive {d.position}: nothing derived ({err}).")
            log(f"  WARNING {notes[-1]}")
            continue
        move = position_eq.yard if d.method == "yard" else partial(position_eq.apply_curve, sr=SR, freqs=freqs, gain_db=gain)
        if moves is not None:
            moves[d.position] = (d.source, move)
        for k, lp in src.items():
            if k in have or (lp.load == "any" and own_idle is not None):
                continue
            made.append(Loop(d.position, lp.load, lp.rpm, move(lp.audio), lp.n_cycles, lp.source_seconds, lp.max_shift,
                             lp.sources, lp.mean_conf, derived=True, used_seconds=lp.used_seconds,
                             unchecked=list(lp.unchecked), other_direction=lp.other_direction,
                             distinct_cycles=lp.distinct_cycles, files=lp.files))
            log(f"  {d.position:11s} {lp.load:3s} {lp.rpm:6.0f} rpm  derived from {d.source}")
    return made, notes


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


def apply_tones(man: Manifest, loops: list) -> None:
    """Bring loops whose tone stands out from the ladder nearer to it. The level of every third-octave band is fitted
    over RPM, and each loop is moved TONE_SHARE of the way to the fit, by a broad curve that leaves the pattern of its
    harmonics alone."""
    if man.output.tone != "smooth":
        return
    bell = np.hanning(TONE_BANDS + 2)[1:-1]
    for pos in sorted({lp.position for lp in loops}):
        moves = {}
        for load in ("on", "off"):
            mine = [lp for lp in loops if lp.position == pos and lp.load in (load, "any")]
            if len(mine) < 5 or not any(lp.load == load for lp in mine):
                continue
            spectra = [position_eq.band_spectrum_db(lp.audio, SR) for lp in mine]
            fc = spectra[0][0]
            use = (fc > 50) & (fc < 8000)
            db = np.array([s[1] for s in spectra])
            db -= db[:, use].mean(axis=1, keepdims=True)
            rpms = np.array([lp.rpm for lp in mine])
            off = np.stack([_fit_levels(rpms, db[:, j]) for j in range(len(fc))], axis=1) - db
            off[:, ~use] = 0.0
            for lp, d in zip(mine, off):
                moves.setdefault(id(lp), []).append(np.convolve(np.pad(d, TONE_BANDS // 2, mode="edge"), bell / bell.sum(), "valid"))
        for lp in loops:
            if id(lp) in moves:
                gain = TONE_SHARE * np.clip(np.mean(moves[id(lp)], axis=0), -TONE_LIMIT_DB, TONE_LIMIT_DB)
                lp.audio = position_eq.apply_curve(lp.audio, SR, fc, gain)


def apply_levels(man: Manifest, loops: list) -> None:
    """Remove level jumps between neighbouring loops, then set each position's loudest peak to peak_dbfs."""
    mode = man.output.level
    for pos in {lp.position for lp in loops}:
        mine = [lp for lp in loops if lp.position == pos]
        nat = np.array([10 * np.log10(np.mean(lp.audio ** 2) + 1e-18) for lp in mine])
        for lp, db in zip(mine, nat):
            lp.natural_db = float(db - nat.max())
        tgt = nat.copy()
        if mode == "equal":
            tgt[:] = np.median(nat)
        elif mode == "smooth":
            # one idle keeps its level against the revs; idles from different recordings have no common level
            from_files = [set(lp.files) for lp in mine if lp.load == "any"]
            mixed = len(from_files) > 1 and not set.intersection(*from_files)
            states = [ld for ld in ("on", "off") if any(lp.load == ld for lp in mine)]
            fitted = [ld for ld in states if sum(lp.load in (ld, "any") for lp in mine) >= 3]
            for load in fitted:
                idx = [i for i, lp in enumerate(mine) if lp.load in (load, "any")]
                fit = _fit_levels(np.array([mine[i].rpm for i in idx]), nat[idx])
                for j, i in enumerate(idx):
                    if mine[i].load == load or (mixed and load == fitted[0]):
                        tgt[i] = fit[j]
        gains = 10 ** ((tgt - nat) / 20.0)
        rates = {man.output.sample_rate} | ({export.SOURCE_SR} if "source" in man.output.presets else set()) - {SR}
        top = lambda y: max([float(np.abs(y).max())] + [float(np.abs(export._resample_loop(y, SR, r)).max()) for r in rates if r != SR])
        peak = max(top(lp.audio) * g for lp, g in zip(mine, gains)) * (1 + 1e-9)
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
    phase and crossfade without comb filtering. Rotating a seamless loop is lossless. One shift cannot suit every engine
    order, so the lines of the first ones are then turned near those of the neighbour: none cancels halfway between two loops.
    """
    for pos in {lp.position for lp in loops}:
        mine = sorted((lp for lp in loops if lp.position == pos), key=lambda lp: (lp.rpm, lp.load != "any", lp.load != "on"))
        last = {}
        for lp in mine:
            ref = None
            if lp.load == "off" and last.get("on") is not None and last["on"][0] == lp.rpm:
                ref = last["on"][1]
            if ref is None:
                prev = next((last[k] for k in (("newest",) if lp.load == "any" else (lp.load, "on", "any", "off")) if k in last), None)
                ref = prev[1] if prev else None
            if ref is not None:
                same = lp.load == "off" and last.get("on") is not None and last["on"][0] == lp.rpm
                lp.audio = in_phase(ref, lp.audio, lp.n_cycles, 0.0 if same else PHASE_REACH)
            last[lp.load] = last["newest"] = (lp.rpm, cycle_harmonics(lp.audio, lp.n_cycles))
            if lp.load == "any":
                last["on"] = last["off"] = last["any"]


def _nearest_idle(loops: list, pos: str, rpm: float) -> Loop | None:
    return min((lp for lp in loops if lp.position == pos and lp.load == "any"), key=lambda lp: abs(np.log(lp.rpm / rpm)), default=None)


def _elsewhere(shot: OneShot, loops: list, pos: str, move) -> OneShot:
    """A sample heard from a derived position, as much louder than the idle loop there as it is than the one of its own position."""
    here, there = (_nearest_idle(loops, p, shot.idle_rpm) for p in (shot.position, pos)) if shot.idle_rpm else (None, None)
    lead, tail = SR // 4, 0 if shot.kind == "start" else SR // 10                         # the yard rings on; a start ends in the idle loop
    n = len(shot.audio) + tail
    audio = move(np.concatenate([np.zeros(lead), shot.audio, np.zeros(SR)]))[lead:lead + n]      # the moves are made for loops: silence keeps the ends apart
    fade, rise = max(tail, SR // 100), int(oneshots.POP_FADES_S[0] * SR)
    audio[:rise] *= np.sin(np.linspace(0, np.pi / 2, rise))                               # an EQ rings before the sound too
    audio[-fade:] *= np.cos(np.linspace(0, np.pi / 2, fade)) ** 2
    if here is None or there is None:                                                     # no level of its own: as high a peak as it had
        audio *= float(np.abs(shot.audio).max()) / max(float(np.abs(audio).max()), 1e-9)
        return replace(shot, position=pos, audio=audio, vs_idle_db=None, idle_rpm=None)
    audio *= np.sqrt(np.mean(there.audio ** 2) / max(np.mean(move(here.audio) ** 2), 1e-18))
    return replace(shot, position=pos, audio=audio, vs_idle_db=0.0, idle_rpm=there.rpm)


def _rests_at(tracked: list, clip: Clip) -> float | None:
    """The RPM at which the recording a clip is part of idles, when it has a clip of that."""
    same = [builder_rpm(t) for t in tracked if t.clip.recorded_as == clip.recorded_as and t.clip.position == clip.position and t.clip.kind == "idle"]
    rpm = np.concatenate([np.zeros(0)] + same)
    return float(np.median(rpm[np.isfinite(rpm)])) if np.isfinite(rpm).any() else None


def _idle_power(tracked: list, clip: Clip, rpm: float) -> float | None:
    """Mean power of a recording while its engine runs near an idle RPM: what its shut-off and pops are measured against."""
    heard = [np.zeros(0)]
    for t in tracked:
        if t.clip.recorded_as == clip.recorded_as and t.clip.position == clip.position and t.clip.kind not in ("cold_start", *EFFECTS):
            near = np.abs(np.nan_to_num(builder_rpm(t)) / rpm - 1.0) < IDLE_BAND
            heard.append(t.y[near[np.minimum((np.arange(len(t.y)) / SR / t.hop).astype(int), len(near) - 1)]])
    y = np.concatenate(heard)
    return float(np.mean(y ** 2)) if len(y) > SR // 2 else None


def extract_oneshots(man: Manifest, tracked: list, loops: list, sounding: list = (), moves: dict | None = None, notes: list | None = None) -> list:
    """Engine starts that end at the level of the idle loop they lead to, shut-offs that begin at it, and single pops at the
    level they have against the idle of their recording. An engine that catches is far louder than its idle, so the loops are
    turned down (all alike) as far as its peaks need, up to HEADROOM_DB; what is over after that lowers the sample itself.
    `sounding` holds the clips with the tone the loops were built from, when it differs from the recordings', `moves` how the
    derived positions without a sample of their own get one."""
    sound = {t.clip.id: t.y for t in sounding or tracked}
    out, notes = [], [] if notes is None else notes
    limit = 10 ** (man.output.peak_dbfs / 20.0)
    power = lambda y: float(np.mean(y ** 2)) + 1e-18
    aside = set()                                                 # starts that lead to no loop leave the loops alone

    def jumps(shot, name):
        """Whether a start leads to an idle loop of another pitch; says so."""
        ends = shot.end_rpm
        if ends and abs(np.log(ends / shot.idle_rpm)) <= START_JUMP:
            return False
        notes.append(f"{shot.position.replace('_', ' ')}: the engine start {name} ends " + (f"at {ends:,.0f} rpm" if ends else "where the engine is not tracked")
                     + f", the nearest idle loop runs at {shot.idle_rpm:,.0f}: the pitch will jump there. Record the idle the start settles at, or trim the start to end later.")
        log(f"  WARNING {notes[-1]}")
        return True

    def add(t, kind, audio, gain, **more):
        n = 1 + sum(o.position == t.clip.position and o.kind == kind for o in out)
        out.append(OneShot(t.clip.position, kind if n == 1 and kind != "pop" else f"{kind}{n}", audio * gain, t.clip.label, kind=kind, **more))

    for t in tracked:
        pos, y = t.clip.position, sound.get(t.clip.id, t.y)
        idle = _nearest_idle(loops, pos, man.engine.idle_rpm)
        if t.clip.kind == "cold_start":
            cut = oneshots.extract_start(t.y, SR, t.times, t.rpm, y)
            if cut is None:
                log(f"  {t.clip.label}: no engine start found")
                continue
            if idle is not None:                                  # first where the engine settles, then the loop for it
                idle = _nearest_idle(loops, pos, cut["end_rpm"] or idle.rpm)
                cut = oneshots.extract_start(t.y, SR, t.times, t.rpm, y, idle.rpm) or cut
            audio, ends = cut["audio"], cut["end_rpm"]
            if idle is None:
                add(t, "start", audio, limit / max(float(np.abs(audio).max()), 1e-9), end_rpm=ends)
            else:
                add(t, "start", audio, np.sqrt(power(idle.audio)) / 10 ** (cut["settled_rms_db"] / 20.0), vs_idle_db=0.0, idle_rpm=idle.rpm, end_rpm=ends)
                if jumps(out[-1], _short(t.clip)):
                    aside.add(id(out[-1]))
            log(f"  {pos:11s} start    {len(audio) / SR:.2f} s  from {t.clip.label}")
        ref = None
        if idle is not None and (t.clip.kind == "shut_off" or t.clip.pops):               # against the idle of the same recording, and the loop for that
            rests = _rests_at(tracked, t.clip) or idle.rpm
            idle, ref = _nearest_idle(loops, pos, rests), _idle_power(sounding or tracked, t.clip, rests)
        if t.clip.kind == "shut_off" and len(y) > SR // 4:
            audio = oneshots.extract_stop(y, SR)
            if idle is None:
                add(t, "stop", audio, limit / max(float(np.abs(audio).max()), 1e-9))
            else:
                add(t, "stop", audio, np.sqrt(power(idle.audio) / (ref or max(power(y[i:i + SR // 7]) for i in range(0, min(2 * SR // 5, len(y) - SR // 7), SR // 20)))), vs_idle_db=0.0, idle_rpm=idle.rpm)
            log(f"  {pos:11s} stop     {len(audio) / SR:.2f} s  from {t.clip.label}")
        if t.clip.pops:
            cuts = oneshots.extract_pops(y, SR, [at - t.clip.start for at in t.clip.pops])
            peak = max(float(np.abs(c).max()) for c in cuts)
            for c in cuts:
                add(t, "pop", c, np.sqrt(power(idle.audio) / ref) if ref else limit / max(peak, 1e-9),
                    vs_idle_db=0.0 if ref else None, idle_rpm=idle.rpm if ref else None)
            if not ref:
                notes.append(f"{pos.replace('_', ' ')}: the pops of {_short(t.clip)} have no level of their own, because their recording holds no idle; set it by ear.")
                log(f"  WARNING {notes[-1]}")
            log(f"  {pos:11s} pops     {len(cuts)}  from {t.clip.label}")
    for pos, (source, move) in (moves or {}).items():
        for kind in ("start", "stop", "pop"):
            if not any(o.position == pos and o.kind == kind for o in out):
                for o in [o for o in out if o.position == source and o.kind == kind]:
                    out.append(_elsewhere(o, loops, pos, move))
                    if id(o) in aside or (kind == "start" and out[-1].idle_rpm and jumps(out[-1], "taken from " + source.replace("_", " "))):
                        aside.add(id(out[-1]))
    out.sort(key=lambda o: ("start", "stop", "pop").index(o.kind))
    top = lambda o: limit / max(float(np.abs(o.audio).max()), 1e-9)
    tied = [o for o in out if o.vs_idle_db is not None]
    room = min([1.0] + [top(o) for o in tied if o.kind != "pop" and id(o) not in aside])
    down = max(room, 10 ** (-HEADROOM_DB / 20.0))
    if down < 1.0:
        log(f"  loops turned down by {-20 * np.log10(down):.1f} dB to leave room for the engine start")
        for lp in loops:
            lp.audio = lp.audio * down
            lp.gain_db += float(20 * np.log10(down))
    for o in tied:
        fits = min(1.0, top(o) / down)
        o.audio, o.vs_idle_db = o.audio * down * fits, float(20 * np.log10(fits))
    return out


def set_volumes(loops: list, shots: list) -> None:
    """The volume to play each loop at: as loud over the revs as the car, by ear and not by power, with VOLUME_SHARE of its range."""
    for pos in {lp.position for lp in loops}:
        mine = [lp for lp in loops if lp.position == pos]
        now = np.array([quality.loudness_db(lp.audio, SR) for lp in mine])
        power = np.array([10 * np.log10(np.mean(lp.audio ** 2) + 1e-18) for lp in mine])
        real = now - power + np.array([lp.natural_db for lp in mine])
        gain = VOLUME_SHARE * (real - real.max()) - now
        for lp, g in zip(mine, gain - gain.max()):
            lp.volume = float(10 ** (g / 20.0))
    for o in shots:
        if o.idle_rpm and o.kind != "pop":
            o.volume = float(_nearest_idle(loops, o.position, o.idle_rpm).volume * 10 ** (-o.vs_idle_db / 20.0))
    for pos in {o.position for o in shots}:                       # a sample that had to be lowered may need more than full volume
        mine = [x for x in [*loops, *shots] if x.position == pos and x.volume is not None]
        over = max([1.0] + [x.volume for x in mine])
        for x in mine:
            x.volume /= over


def _shot_entry(o: OneShot) -> dict:
    out = {"file": "oneshots/" + o.file, "position": o.position, "name": o.name, "seconds": len(o.audio) / SR, "source": o.source,
           "level_vs_idle_db": None if o.vs_idle_db is None else round(o.vs_idle_db, 2) + 0.0}
    if o.kind == "pop":
        return {**out, "volume_of": "off"}                        # played at the volume of the off loop then sounding
    out.update(volume=None if o.volume is None else round(o.volume, 3), idle_loop_rpm=o.idle_rpm)
    if o.kind == "stop":
        return {**out, "idle_out_s": oneshots.STOP_FADES_S[0]}
    return {**out, "end_rpm": o.end_rpm and round(o.end_rpm), "idle_from_s": round(max(len(o.audio) / SR - oneshots.FADE_S, 0.0), 3), "idle_in_s": oneshots.JOIN_S}


def write_oneshots(man: Manifest, shots: list, out_dir: Path) -> None:
    for o in shots:
        o.file = f"{o.position}/{man.slug}_{o.position}_{o.name}.{man.output.format}"
        audio = o.audio
        if man.output.sample_rate != SR:
            from scipy import signal
            audio = signal.resample_poly(audio, man.output.sample_rate, SR)
            over = max(1.0, float(np.abs(audio).max()) / 10 ** (man.output.peak_dbfs / 20.0))
            audio = audio / over
            o.vs_idle_db = None if o.vs_idle_db is None else o.vs_idle_db - float(20 * np.log10(over))
            o.volume = None if o.volume is None else min(1.0, o.volume * over)
        audio_io.write_audio(out_dir / "oneshots" / o.file, audio, man.output.sample_rate, man.output.bit_depth, man.output.format)


def grade_loops(man: Manifest, loops: list) -> None:
    for lp in loops:
        lp.metrics = quality.measure(lp.audio, SR, lp.rpm, lp.n_cycles, man.engine.cycle_revs)
        lp.grade, lp.reasons = quality.grade(lp.metrics, lp.source_seconds, lp.max_shift, lp.derived, lp.mean_conf,
                                             lp.unchecked, lp.other_direction, lp.distinct_cycles)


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
                   "gain_db": round(lp.gain_db, 2), "natural_db": round(lp.natural_db, 2), "volume": round(lp.volume, 3), "derived": lp.derived, "sources": lp.sources,
                   "source_seconds": lp.source_seconds, "used_seconds": lp.used_seconds, "max_shift": lp.max_shift,
                   "other_direction": lp.other_direction, "distinct_cycles": lp.distinct_cycles,
                   "metrics": {k: round(float(v), 4) for k, v in lp.metrics.items()}} for lp in loops],
    }
    return index


def _ranges(rpms: list, mask: list) -> str:
    """'1,500, 2,500-3,500': the marked RPMs, neighbours in the list joined into ranges."""
    out, run = [], []
    for r, m in list(zip(rpms, mask)) + [(None, False)]:
        if m:
            run.append(r)
        elif run:
            out.append(f"{run[0]:,.0f}" if len(run) == 1 else f"{run[0]:,.0f}-{run[-1]:,.0f}")
            run = []
    return ", ".join(out)


def advice(man: Manifest, tracked: list, positions: list, idle: float, targets: list, loops: list = (), notes: list = ()) -> list:
    tips = list(notes)
    asked = man.output.rpms != "auto"
    wanted = positions if man.output.positions == "auto" else man.output.positions
    filled = {d.position for d in man.derive}
    for t in tracked:
        if t.draft:
            tips.append(f"{_short(t.clip)}: the RPM track is in doubt. work/{t.clip.id}.guide.yaml holds a draft of "
                        "its curve (dashed in the report): correct it against the spectrogram, then use it as "
                        "anchors with guide: true.")
    for pos in positions:
        mine = [t for t in tracked if t.clip.position == pos]
        if not mine or pos not in wanted:
            continue
        name = pos.replace("_", " ")
        if not any(t.clip.kind == "idle" for t in mine):
            tips.append(f"{name}: no idle recording. Ten seconds of warm idle gives a clean idle loop.")
        for load in ("on", "off"):
            if load not in man.output.loads or pos in filled:
                continue
            built = _clear_of(targets, position_idles(man, mine, idle))
            thin = [r in built and coverage_seconds(mine, r, load) < quality.THIN_SOURCE_S for r in targets]
            low = _ranges(targets, [t and r <= man.engine.redline_rpm for t, r in zip(thin, targets)])
            if low:
                how = ("Record a slow rev that takes 10 s or more from idle to the redline (a quicker one passes each "
                       "RPM too briefly; several add up), or hold steady for 3 s at a few RPMs" if load == "on"
                       else "Record the revs falling from high RPM with the throttle closed; an engine falls quickly, so "
                       "record several falls (their material adds up)")
                tips.append(f"{name} · {LOAD_WORD[load]}: thin or missing material at {low} rpm. {how}.")
            over = _ranges(targets, [asked and t and r > man.engine.redline_rpm for t, r in zip(thin, targets)])
            if over:
                tips.append(f"{name} · {LOAD_WORD[load]}: thin or missing material at {over} rpm, above the stated redline "
                            f"of {man.engine.redline_rpm:,.0f}.")
        used = {i for lp in loops if lp.position == pos and not lp.derived for i in lp.sources}
        for t in mine if loops else ():
            if t.clip.id in used or t.clip.kind in ("cold_start", *EFFECTS):
                continue
            ok = np.isfinite(t.rpm) & (t.conf >= MIN_CONF)
            where = f"it runs at {np.percentile(t.rpm[ok], 5):,.0f}-{np.percentile(t.rpm[ok], 95):,.0f} rpm" if ok.sum() > 20 else "the engine was not tracked in it"
            tips.append(f"{name}: no loop draws on {_short(t.clip)} ({where}). Other recordings cover that range "
                        "better, or no loop RPM lies within reach of it.")
    return tips


def report_data(man: Manifest, tracked: list, loops: list, idle: float, targets: list, shots: list = (), notes: list = ()) -> dict:
    eng = man.engine
    firing_per_rpm = eng.cylinders / (60.0 * eng.cycle_revs)
    positions = list(dict.fromkeys([t.clip.position for t in tracked] + [lp.position for lp in loops]))
    clips = []
    for t in tracked:
        ok = np.isfinite(t.rpm)
        top = float(np.percentile(t.rpm[ok], 99.5)) if ok.any() else eng.redline_rpm * 0.5
        top = max([top] + [r for _, r in t.draft])
        fmax = float(np.clip(np.ceil(1.7 * firing_per_rpm * top / 100.0) * 100.0, 400.0, 3000.0))
        clips.append({
            "id": t.clip.id, "file": t.clip.label, "position": t.clip.position, "kind": t.clip.kind,
            "duration": len(t.y) / SR, "t0": t.clip.start, "anchors": [[a - t.clip.start, r] for a, r in t.clip.anchors],
            "track": report.thin_track(t.times, t.rpm, t.conf),
            "spec_png_b64": report.spectrogram_png_b64(t.y, SR, fmax), "spec_fmax": fmax, "firing_per_rpm": firing_per_rpm,
            "cycle_png_b64": report.cycle_png_b64(t.y, SR) if t.clip.kind in ("idle", "hold", "driving") else None,
            "cycle_fmax": report.CYCLE_FMAX, "cycle_per_rpm": 1.0 / (60.0 * eng.cycle_revs), "draft": t.draft,
            "voiced_pct": float(100 * ok.mean()), "guide_pct": float(100 * (ok & ~t.followed).mean()), "rpm_min": float(np.min(t.rpm[ok])) if ok.any() else None,
            "rpm_max": float(np.max(t.rpm[ok])) if ok.any() else None,
            "mean_conf": float(np.mean(t.conf[ok])) if ok.any() else 0.0, "warnings": t.warnings,
        })
    recorded = list(dict.fromkeys(t.clip.position for t in tracked if t.clip.kind not in EFFECTS))
    cov_rpms = [idle] + list(targets)
    rows = []
    for pos in recorded:
        mine = [t for t in tracked if t.clip.position == pos]
        own = [position_idles(man, mine, idle)[0]] + list(targets)
        for load in man.output.loads:
            rows.append({"position": pos, "load": load, "idle_rpm": own[0],
                         "seconds": [round(coverage_seconds(mine, r, "any" if i == 0 else load), 2)
                                     for i, r in enumerate(own)]})
    order = {"any": 0, "on": 1, "off": 2}
    loops_sorted = sorted(loops, key=lambda lp: (positions.index(lp.position), lp.rpm, order[lp.load]))
    return {
        "car": {"name": man.name, "slug": man.slug},
        "engine": {"layout": eng.layout, "cylinders": eng.cylinders, "idle_rpm": eng.idle_rpm, "redline_rpm": eng.redline_rpm},
        "version": __version__, "built_at": dt.date.today().isoformat(), "sample_rate": SR, "positions": positions,
        "clips": clips, "coverage": {"rpms": cov_rpms, "rows": rows},
        "advice": advice(man, tracked, recorded, idle, targets, loops, notes),
        "oneshots": [{"id": f"o{i}", "position": o.position, "name": o.name, "kind": o.kind, "duration": len(o.audio) / SR, "source": o.source,
                      "volume": o.volume, "idle_rpm": o.idle_rpm, "audio_b64": report.loop_flac_b64(o.audio, SR)} for i, o in enumerate(shots)],
        "loops": [{"id": f"l{i}", "position": lp.position, "load": lp.load, "rpm": lp.rpm, "duration": len(lp.audio) / SR,
                   "n_cycles": lp.n_cycles, "volume": round(lp.volume, 3), "grade": lp.grade, "reasons": lp.reasons,
                   "metrics": {"rpm_err_pct": lp.metrics["rpm_err_pct"], "seam": lp.metrics["seam"], "hnr_db": lp.metrics["hnr_db"]},
                   "source_seconds": lp.source_seconds, "derived": lp.derived,
                   "audio_b64": report.loop_flac_b64(lp.audio, SR)} for i, lp in enumerate(loops_sorted)],
    }


def analyse(man: Manifest, use_cache: bool = True) -> list:
    tracked = []
    for clip in man.clips:
        if not clip.use:
            continue
        log(f"tracking {clip.label} ({clip.position}, {clip.kind})")
        t = track_clip(man, clip, use_cache)
        t.draft = draft_guide(man, t)
        ok = np.isfinite(t.rpm)
        rng = f"{np.min(t.rpm[ok]):.0f}-{np.max(t.rpm[ok]):.0f} rpm" if ok.any() else "engine not found"
        share = f"tracked {100 * ok.mean():.0f} %"
        if clip.kind in EFFECTS:
            share, rng = "not tracked", "cut out as it is"
        elif clip.exact:
            share = "RPM as given"
        elif clip.guide:
            share = f"followed {100 * t.followed.mean():.0f} %, taken from the guide {100 * (ok & ~t.followed).mean():.0f} %"
        log(f"  {len(t.y) / SR:.1f} s, {share}, {rng}")
        for w in t.warnings:
            log(f"  WARNING {w}")
        tracked.append(t)
    work = man.root / "work"
    for old in [*work.glob("*.npz"), *work.glob("*.guide.yaml")]:       # an edited trim gives a part a new id
        if old.name.split(".")[0] not in {c.id for c in man.clips}:
            old.unlink()
    return tracked


def build(man: Manifest, out_dir: Path | None = None, use_cache: bool = True, loops_wanted: bool = True) -> dict:
    out_dir = Path(out_dir) if out_dir else man.root / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    tracked = analyse(man, use_cache)
    runs = [t for t in tracked if t.clip.kind not in EFFECTS]
    idle, targets, notes = plan_targets(man, runs)
    for n in notes:
        log(f"WARNING {n}")
    loops, shots = [], []
    if loops_wanted:
        positions = man.positions() if man.output.positions == "auto" else [p for p in man.output.positions]
        log(f"building loops: idle {idle:.0f} rpm, targets {', '.join(f'{r:.0f}' for r in targets)}")
        sounding = list(tracked)
        for pos in positions:
            if any(t.clip.position == pos for t in runs):
                if man.output.match_recordings:
                    matched, said = match_recordings(man, pos, tracked)
                    sounding = [t for t in sounding if t.clip.position != pos] + matched
                    notes += said
                    for n in said:
                        log(f"  WARNING {n}")
                if man.output.eq:
                    sounding = [t for t in sounding if t.clip.position != pos] + equalised(man, [t for t in sounding if t.clip.position == pos])
                made, missed = build_layers(man, pos, [t for t in sounding if t.clip.kind not in EFFECTS], idle, targets)
                loops += made
                notes += missed
            elif not any(d.position == pos for d in man.derive):
                notes.append(f"{pos.replace('_', ' ')}: asked for in output.positions, but no recording in use has that "
                             "position and it is not derived; nothing was built for it.")
                log(f"  WARNING {notes[-1]}")
        moves = {}
        made, missed = derive_positions(man, loops, moves)
        loops += made
        notes += missed
        for folder in ("loops", "oneshots", "export"):
            _clear(out_dir / folder)
        for name in ("loops.json", "report.html"):                # what lies there from now on is this build or nothing
            (out_dir / name).unlink(missing_ok=True)
        index = {"car": {"name": man.name, "slug": man.slug}, "loops": []}
        if loops:
            align_phases(loops)
            apply_tones(man, loops)
            apply_levels(man, loops)
        shots = extract_oneshots(man, tracked, loops, sounding, moves, notes)
        if loops:
            set_volumes(loops, shots)
            grade_loops(man, loops)
            index = write_loops(man, loops, out_dir)
        write_oneshots(man, shots, out_dir)
        index["oneshots"] = [_shot_entry(o) for o in shots]
        (out_dir / "loops.json").write_text(json.dumps(index, indent=1))
        for preset in man.output.presets:
            made = export.run(preset, man, loops, out_dir, SR)
            log(f"export {preset}: {len(made)} files under {out_dir / 'export' / preset}")
    data = report_data(man, tracked, loops, idle, targets, shots, notes)
    path = report.write_report(data, out_dir / "report.html")
    for tip in data["advice"]:
        if tip not in notes:
            log(f"advice: {tip}")
    grades = {g: sum(1 for lp in loops if lp.grade == g) for g in "ABC"}
    log(f"report: {path}")
    if loops:
        log(f"loops: {len(loops)} built: {grades['A']} A (good), {grades['B']} B (listen first), {grades['C']} C (do not ship) "
            f"-> {out_dir / 'loops'}")
    return {"tracked": tracked, "loops": loops, "oneshots": shots, "idle": idle, "targets": targets, "report": path,
            "grades": grades, "out_dir": out_dir, "notes": notes}
