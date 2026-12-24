"""car.yaml: the single description of a car's recordings and the loops wanted from them."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from anyascii import anyascii

from .position import PRESETS as _PRESETS

POSITIONS = ("exhaust", "engine_bay", "interior", "intake", "exterior")
KINDS = ("idle", "rev", "sweep", "hold", "pull", "coast", "cold_start", "limiter", "driving", "shut_off", "pops")
EFFECTS = ("shut_off", "pops")                        # cut out as samples; no loop is built from them
LOADS = ("on", "off")
LEVEL_MODES = ("smooth", "natural", "equal")
TONE_MODES = ("natural", "smooth")
EXPORT_PRESETS = ("beamng", "sfz", "source")

LAYOUTS = {
    "i2": 2, "i3": 3, "i4": 4, "i5": 5, "i6": 6, "v6": 6, "vr6": 6, "boxer4": 4, "boxer6": 6,
    "v8_cross": 8, "v8_flat": 8, "v10": 10, "v12": 12, "w12": 12, "w16": 16, "v4": 4, "v2": 2, "single": 1,
    "rotary2": 2, "rotary3": 3,
}

# Label guessing. A word in *_WORDS names its label wherever it stands. A word in WEAK_* does so only in a name
# that is otherwise understood (nothing left but numbers and filler): next to words this vocabulary does not
# know, 'rear', 'start' or 'pull' usually mean something else ('rear bench', 'rolling start', 'pull away').
POSITION_WORDS = {
    "exhaust": r"exhausts?|tail ?pipes?|mufflers?",
    "interior": r"interior|cabin|cockpit|on ?board|back ?seats?|(drivers?( s)?|passengers?|rear) seats?",
    "intake": r"intake|air ?box|induction|throttle bod(y|ies)",
    "engine_bay": r"engine ?bay|bonnet|hood",
    "exterior": r"exterior|walk ?around",
}
WEAK_POSITION_WORDS = {"exhaust": r"rear", "engine_bay": r"engine", "interior": r"inside|in ?car", "exterior": r"outside"}
KIND_WORDS = {
    "cold_start": r"(cold|warm|hot) ?starts?|start ?ups?|starting",
    "shut_off": r"(shut|turn|switch)(s|ed|ing|ting)? ?(off|down)",
    "pops": r"pops?|popping|back ?fires?|crackles?",
    "limiter": r"rev ?limit(er|ers|ing)?|limiter|bouncing",
    "sweep": r"sweeps?|sweeping|slow revs?",
    "hold": r"hold(s|ing)?|held|steady|constant",
    "driving": r"driving|accelerat(e|es|ing|ion)|(fly|pass|drive) ?bys?",
    "rev": r"revs?|revving|revved|blips?|blipping",
    "idle": r"idle|idles|idling|tick(ing)? ?over",
}
WEAK_KIND_WORDS = {"cold_start": r"start", "sweep": r"ramps?|pulls?|dyno", "driving": r"drive|laps?"}
# Phrases in which a vocabulary word means something else; they name nothing and leave the name not understood.
FAST_IDLE = r"cold|fast|high|choke|warm(ing)? ?up"   # an idle described with one of these sits above the warm idle
HELD_REVS = r"(hold(s|ing)?|held|steady|constant) revs|revs (hold(s|ing)?|held|steady|constant)"
SET_ASIDE = r"speed limiter|rev match\w*|idle to|\d+ ?k? revs"
FILLER = {"the", "a", "an", "at", "then", "after", "and", "with", "from", "of", "to", "on", "in", "mic", "microphone",
          "take", "rpm", "recording", "sound", "audio", "car", "slow", "quick", "fast", "short", "long", "cold",
          "warm", "hot"}
# Of two kinds in one name the earlier one names the clip (a rev that starts at idle is a rev); a name with hold
# or driving and another kind is left to the user.
KIND_ORDER = ("cold_start", "limiter", "sweep", "rev", "idle")
NOT_RECORDINGS = (".txt", ".md", ".pdf", ".jpg", ".jpeg", ".png", ".heic", ".gif", ".yaml", ".yml", ".json", ".csv",
                  ".doc", ".docx", ".zip")
ID_MAX = 80                   # clip ids name cache files; a long name in another script would outgrow a file name


PRESET_PAIRS = tuple(_PRESETS)


class ManifestError(ValueError):
    pass


@dataclass
class Engine:
    cylinders: int
    layout: str
    idle_rpm: float
    redline_rpm: float
    strokes: int = 4

    @property
    def cycle_revs(self) -> float:
        """Crank revolutions per full engine cycle."""
        return 1.0 if self.layout.startswith("rotary") or self.strokes == 2 else 2.0

    def hints(self) -> dict:
        return {"cylinders": self.cylinders, "layout": self.layout, "idle_rpm": float(self.idle_rpm),
                "redline_rpm": float(self.redline_rpm)}


@dataclass
class Clip:
    file: str
    position: str
    kind: str
    notes: str = ""
    trim: tuple | None = None
    rpm_min: float | None = None
    rpm_max: float | None = None
    anchors: list = field(default_factory=list)
    use: bool = True
    checked: bool = False
    guide: bool = False         # the anchors are the RPM curve; the tracker only refines it
    layer: str = ""             # clips of a second voice, blended under the first (output.layers)
    setup: str = ""             # clips recorded alike (microphone, place, level); without it: those of one file
    shared: bool = False        # the file holds other clips as well; `trim` says which part of it this one is
    exact: bool = False         # the anchors are the RPM itself, known to the revolution: nothing is tracked
    pops: tuple = ()            # file times of single bangs, to cut out as samples

    @property
    def id(self) -> str:
        part = " " + "-".join(f"{v:g}".replace(".", "p") for v in self.trim) + "s" if self.shared else ""
        return _ascii_id(Path(self.file).stem + part) or "clip_" + hashlib.sha1((self.file + part).encode()).hexdigest()[:8]

    @property
    def recorded_as(self) -> str:
        return self.setup or os.path.normpath(self.file)

    @property
    def label(self) -> str:
        """The clip as messages name it: its file, and the part of it when the file holds several clips."""
        return f"{self.file} [{self.trim[0]:g}-{self.trim[1]:g} s]" if self.shared else self.file

    @property
    def start(self) -> float:
        """File time at which the used part of the clip begins."""
        return float(self.trim[0]) if self.trim else 0.0


@dataclass
class Output:
    rpms: list | str = "auto"
    spacing: str = "linear"
    step: float = 500.0
    semitones: float = 3.0
    loads: tuple = LOADS
    positions: list | str = "auto"
    sample_rate: int = 48000
    bit_depth: int = 24
    format: str = "wav"
    min_s: float = 2.0
    max_s: float = 4.0
    variety_s: float = 0.0                      # seconds of different engine cycles a spliced loop is to hold, where the recordings have them
    level: str = "smooth"
    tone: str = "natural"
    peak_dbfs: float = -1.0
    presets: tuple = ()
    eq: tuple = ()                              # ((Hz, dB), ...) laid over every recording
    layers: dict = field(default_factory=dict)  # {layer: dB against the main voice, or ((rpm, dB), ...)}
    match_recordings: bool | tuple = False      # or the recordings whose tone the others are brought to


@dataclass
class Derive:
    position: str
    source: str
    method: str = "match_eq"


@dataclass
class Manifest:
    name: str
    slug: str
    engine: Engine
    clips: list
    output: Output
    derive: list
    root: Path

    def clip_path(self, clip: Clip) -> Path:
        return self.root / clip.file

    def positions(self) -> list:
        seen = []
        for c in self.clips:
            if c.use and c.kind not in EFFECTS and c.position not in seen:
                seen.append(c.position)
        return seen


def _ascii_id(text: str) -> str:
    """Lower-case letters and digits of a name, other scripts transliterated, the rest as underscores."""
    out = re.sub(r"[^a-z0-9]+", "_", anyascii(unicodedata.normalize("NFC", text)).lower()).strip("_")
    return out if len(out) <= ID_MAX else out[:ID_MAX - 9].rstrip("_") + "_" + hashlib.sha1(out.encode()).hexdigest()[:8]


def slugify(name: str) -> str:
    return _ascii_id(name) or "car"


def _named(text: str, words: dict) -> tuple:
    """(labels whose words occur in the text, the text without those words). Words are taken in the order of
    `words`, so 'rev limiter' is a limiter and leaves no rev behind."""
    found = []
    for label, pat in words.items():
        text, n = re.subn(rf"\b({pat})\b", " ", text)
        if n:
            found.append(label)
    return found, text


def guess_labels(text: str) -> tuple:
    """Controlled-vocabulary (position, kind) from a filename or free-text description. None when the text names
    none, or names two that do not rank (two positions; hold or driving with another kind)."""
    t = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", " ", unicodedata.normalize("NFC", text))
    name = re.sub(r"[\W_]+", " ", t.lower())
    t, aside = re.subn(rf"\b({SET_ASIDE})\b", " ", name)
    positions, t = _named(t, POSITION_WORDS)
    kinds, t = _named(t, KIND_WORDS)
    if "hold" in kinds and "rev" in kinds and re.search(rf"\b({HELD_REVS})\b", name) and len(re.findall(rf"\b({KIND_WORDS['rev']})\b", name)) == 1:
        kinds.remove("rev")            # 'steady revs', 'revs held at 3000': the revs are what is held
    weak_positions, t = _named(t, WEAK_POSITION_WORDS)
    weak_kinds, t = _named(t, WEAK_KIND_WORDS)
    if positions and any(w not in positions and w != "engine_bay" for w in weak_positions):
        positions = []                 # 'exhaust from inside': a second place word, and no telling which is the microphone
    elif not aside and all(w in FILLER or w.isdigit() or len(w) == 1 for w in t.split()):
        positions, kinds = positions or weak_positions, kinds or weak_kinds
    position = positions[0] if len(positions) == 1 else None
    kinds = [k for k in kinds if k not in EFFECTS] or kinds            # 'idle and shut off', 'revs with pops': name what loops come from
    ranked = [k for k in KIND_ORDER if k in kinds]
    kind = kinds[0] if len(kinds) == 1 else ranked[0] if kinds and len(ranked) == len(kinds) else None
    return position, kind


def fast_idle_word(text: str) -> str | None:
    """The word in a file name or description that says an idle is a cold or fast one."""
    found = re.search(rf"\b({FAST_IDLE})\b", re.sub(r"[\W_]+", " ", text.lower()))
    return found.group(1) if found else None


def _require(d: dict, key: str, where: str):
    if not isinstance(d, dict) or key not in d or d[key] is None:
        raise ManifestError(f"{where}: missing '{key}'")
    return d[key]


def _known(d, keys: tuple, where: str) -> None:
    if not isinstance(d, dict):
        raise ManifestError(f"{where}: expected a mapping with {', '.join(keys)}")
    extra = [str(k) for k in d if k not in keys]
    if extra:
        raise ManifestError(f"{where}: unknown key {extra}; known keys are {', '.join(keys)}")


class _UniqueKeys(yaml.SafeLoader):
    """yaml.safe_load keeps the last of two equal keys without a word; a car.yaml that repeats one is refused."""

    def compose_mapping_node(self, anchor):
        node = super().compose_mapping_node(anchor)
        seen = set()
        for key_node, _ in node.value:
            if not isinstance(key_node, yaml.ScalarNode) or key_node.tag == "tag:yaml.org,2002:merge":
                continue
            key = (key_node.tag, key_node.value)
            if key in seen:
                raise ManifestError(f"car.yaml line {key_node.start_mark.line + 1}: '{key_node.value}' is written twice in "
                                    "the same block; the earlier one would be ignored")
            seen.add(key)
        return node


def load(path: Path) -> Manifest:
    try:
        return _load(path)
    except ManifestError:
        raise
    except (TypeError, ValueError, AttributeError) as e:
        raise ManifestError(f"car.yaml: a value has the wrong type or shape ({e})") from None


def _load(path: Path) -> Manifest:
    path = Path(path)
    if path.is_dir():
        path = path / "car.yaml"
    if not path.exists():
        raise ManifestError(f"no manifest at {path}")
    try:
        raw = yaml.load(path.read_text(), Loader=_UniqueKeys) or {}
    except yaml.YAMLError as e:
        raise ManifestError(f"car.yaml is not valid YAML: {e}") from None
    _known(raw, ("car", "engine", "clips", "output", "derive"), "car.yaml")
    car = _require(raw, "car", "car.yaml")
    _known(car, ("name", "slug"), "car")
    name = str(_require(car, "name", "car"))
    e = _require(raw, "engine", "car.yaml")
    _known(e, ("layout", "cylinders", "idle_rpm", "redline_rpm", "strokes"), "engine")
    layout = str(_require(e, "layout", "engine")).lower()
    if layout not in LAYOUTS:
        raise ManifestError(f"engine.layout '{layout}' unknown; use one of {sorted(LAYOUTS)}")
    cyl = int(e.get("cylinders", LAYOUTS[layout]))
    engine = Engine(cyl, layout, float(_require(e, "idle_rpm", "engine")), float(_require(e, "redline_rpm", "engine")),
                    int(e.get("strokes", 4)))
    if not 300 <= engine.idle_rpm < engine.redline_rpm <= 22000:
        raise ManifestError(f"engine: implausible idle/redline {engine.idle_rpm}/{engine.redline_rpm}")
    clips = []
    for i, c in enumerate(_require(raw, "clips", "car.yaml")):
        where = f"clips[{i}]"
        _known(c, ("file", "position", "kind", "notes", "trim", "rpm_hint", "anchors", "guide", "exact", "setup", "layer", "use", "checked", "pops"), where)
        where += f" ({c['file']})" if c.get("file") else ""
        pos, kind = str(_require(c, "position", where)), str(_require(c, "kind", where))
        if pos not in POSITIONS:
            raise ManifestError(f"{where}: position '{pos}' not in {POSITIONS}")
        if kind not in KINDS:
            raise ManifestError(f"{where}: kind '{kind}' not in {KINDS}")
        hint = c.get("rpm_hint") or {}
        try:
            trim = tuple(float(x) for x in c["trim"]) if c.get("trim") is not None else None
            _known(hint, ("min", "max"), f"{where}.rpm_hint")
            anchors = [(float(t), float(r)) for t, r in (c.get("anchors") or [])]
            lo, hi = (float(hint[k]) if hint.get(k) is not None else None for k in ("min", "max"))
        except (TypeError, ValueError):
            raise ManifestError(f"{where}: write trim: [start_s, end_s], rpm_hint: {{min: 2800, max: 3200}} and "
                                "anchors: [[time_s, rpm], ...]") from None
        if trim is not None and not (len(trim) == 2 and 0 <= trim[0] < trim[1] and math.isfinite(trim[1])):
            raise ManifestError(f"{where}: trim must be [start_s, end_s]")
        if c.get("rpm_hint") is not None and lo is None and hi is None:
            raise ManifestError(f"{where}: rpm_hint needs min, max or both, e.g. {{min: 2800, max: 3200}}")
        if any(not (math.isfinite(v) and v > 0) for v in (lo, hi) if v is not None) or (lo and hi and lo >= hi):
            raise ManifestError(f"{where}: rpm_hint needs positive RPMs with min below max")
        if any(not (math.isfinite(t) and t >= 0 and math.isfinite(r) and r > 0) for t, r in anchors):
            raise ManifestError(f"{where}: an anchor is [time_s, rpm]: seconds from the start of the file, RPM above 0")
        if trim and any(not trim[0] <= t <= trim[1] for t, _ in anchors):
            raise ManifestError(f"{where}: an anchor lies outside trim {list(trim)}; anchor times count from the start of "
                                "the file, not of the trimmed part")
        pops = c.get("pops") or []
        if not isinstance(pops, list) or any(not isinstance(t, (int, float)) or not math.isfinite(t) or not (trim or (0, math.inf))[0] <= t <= (trim or (0, math.inf))[1] for t in pops):
            raise ManifestError(f"{where}: pops is a list of the times of single bangs, in seconds from the start of the file and within trim")
        if kind == "pops" and not pops:
            raise ManifestError(f"{where}: kind pops needs the times of the bangs, e.g. pops: [22.4, 23.33]")
        if kind in EFFECTS and c.get("layer"):
            raise ManifestError(f"{where}: a {kind} clip feeds no loop, so it cannot be part of a layer")
        if not isinstance(c.get("setup"), (str, int, float, type(None))) or isinstance(c.get("setup"), bool) or c.get("setup") == "":
            raise ManifestError(f"{where}: setup is a name for clips recorded alike, e.g. setup: phone at the kerb")
        for key in ("use", "checked", "guide", "exact"):
            if not isinstance(c.get(key, True), bool):
                raise ManifestError(f"{where}: {key} must be true or false")
        if c.get("guide") and not anchors:
            raise ManifestError(f"{where}: guide: true needs anchors; they are the RPM curve the track follows")
        if c.get("exact") and (len({t for t, _ in anchors}) < 2 or c.get("guide")):
            raise ManifestError(f"{where}: exact: true needs two or more anchors at different times and no guide; the RPM runs straight from one to the next")
        clip = Clip(str(_require(c, "file", where)), pos, kind, str(c.get("notes", "")), trim, lo, hi,
                    anchors, bool(c.get("use", True)), bool(c.get("checked", False)), bool(c.get("guide", False)),
                    str(c.get("layer") or ""), "" if c.get("setup") is None else str(c["setup"]), exact=bool(c.get("exact", False)),
                    pops=tuple(sorted(float(t) for t in pops)))
        if not (path.parent / clip.file).exists():
            raise ManifestError(f"{where}: file not found: {clip.file}")
        clips.append(clip)
    by_file = {}
    for i, c in enumerate(clips):
        by_file.setdefault(os.path.normpath(c.file), []).append((i, c))
    for parts in by_file.values():
        if len(parts) < 2:
            continue
        for i, c in parts:
            if c.trim is None:
                raise ManifestError(f"clips[{i}]: {c.file} is listed {len(parts)} times; every entry then needs "
                                    "trim: [start_s, end_s] to say which part of the recording it is")
            c.shared = True
        parts = sorted(parts, key=lambda p: p[1].trim)
        for (i, a), (j, b) in zip(parts, parts[1:]):
            if b.trim[0] < a.trim[1]:
                raise ManifestError(f"clips[{i}] and clips[{j}]: the parts {list(a.trim)} and {list(b.trim)} of {a.file} "
                                    "overlap; a stretch of a recording can belong to one clip only")
    ids = [c.id for c in clips]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        same = "; ".join(" and ".join(c.label for c in clips if c.id == i) for i in sorted(dup))
        raise ManifestError(f"clip file names must differ in their letters and digits: {same}")
    if not any(c.use and c.kind not in EFFECTS for c in clips):
        raise ManifestError("car.yaml lists no recording to use (clips is empty, every clip has use: false, or there are only shut-offs and pops)")
    o = raw.get("output") or {}
    _known(o, ("rpms", "spacing", "step", "semitones", "loads", "positions", "loop_seconds", "sample_rate", "bit_depth", "tone",
               "format", "level", "peak_dbfs", "export", "match_recordings", "layers", "variety", "eq"), "output")
    loop_s = o.get("loop_seconds", [2.0, 4.0])
    loads = o.get("loads", LOADS)
    loads = tuple({True: "on", False: "off"}.get(v, v) if isinstance(v, bool) else str(v)
                  for v in ([loads] if isinstance(loads, (str, bool)) else loads))
    presets = o.get("export") or []
    presets = tuple([presets] if isinstance(presets, str) else presets)
    wanted = o.get("positions", "auto")
    wanted = [wanted] if isinstance(wanted, str) and wanted != "auto" else wanted
    if wanted != "auto" and not (isinstance(wanted, list) and wanted and all(x in POSITIONS for x in wanted)):
        raise ManifestError(f"output.positions must be auto or a list from {POSITIONS}")
    if not (isinstance(loop_s, list) and len(loop_s) == 2):
        raise ManifestError("output.loop_seconds must be [min, max]")
    out = Output(rpms=o.get("rpms", "auto"), spacing=str(o.get("spacing", "linear")), step=float(o.get("step", 500)),
                 semitones=float(o.get("semitones", 3.0)), loads=loads, presets=presets,
                 positions=wanted, sample_rate=int(o.get("sample_rate", 48000)),
                 bit_depth=int(o.get("bit_depth", 24)), format=str(o.get("format", "wav")).lower(),
                 min_s=float(loop_s[0]), max_s=float(loop_s[1]), level=str(o.get("level", "smooth")),
                 peak_dbfs=float(o.get("peak_dbfs", -1.0)), match_recordings=o.get("match_recordings", False))
    try:
        out.variety_s = float(o.get("variety", 0.0))
        out.eq = tuple(sorted((float(f), float(d)) for f, d in (o.get("eq") or {}).items()))
        out.layers = {str(k): tuple(sorted((float(r), float(d)) for r, d in v.items())) if isinstance(v, dict) else float(v)
                      for k, v in (o.get("layers") or {}).items()}
        if not 0.0 <= out.variety_s <= 30.0 or any(f <= 0 or not abs(d) <= 30.0 for f, d in out.eq) or any(v == () or v[0][0] <= 0 for v in out.layers.values() if isinstance(v, tuple)):
            raise ValueError
    except (AttributeError, TypeError, ValueError):
        raise ManifestError("output.layers must give each layer its level against the main voice in dB, e.g. {second: -3}, or by RPM, "
                            "e.g. {second: {1000: -9, 4000: 0}}; output.variety is a number of seconds (up to 30), output.eq dB by Hz, e.g. {1000: 0, 3000: 4}") from None
    named = {c.layer for c in clips if c.layer}
    if named != set(out.layers):
        raise ManifestError(f"output.layers names {sorted(out.layers)}, the clips use layer {sorted(named)}; every layer needs both")
    if isinstance(out.match_recordings, list):
        known = {name for c in clips for name in (c.recorded_as, c.file, Path(c.file).name)}
        lost = [n for n in out.match_recordings if n not in known]
        if lost or not out.match_recordings:
            raise ManifestError(f"output.match_recordings: no recording is called {lost}; name files or setups of the clips" if lost else
                                "output.match_recordings: the list is empty; name the recordings that set the tone, or write true")
        out.match_recordings = tuple(sorted({c.recorded_as for c in clips for n in out.match_recordings
                                             if n in (c.recorded_as, c.file, Path(c.file).name)}))
    elif not isinstance(out.match_recordings, bool):
        raise ManifestError("output.match_recordings must be true, false or a list of recordings")
    out.tone = str(o.get("tone", "natural"))
    if out.tone not in TONE_MODES:
        raise ManifestError(f"output.tone '{out.tone}' not in {TONE_MODES}")
    if out.level not in LEVEL_MODES:
        raise ManifestError(f"output.level '{out.level}' not in {LEVEL_MODES}")
    if out.bit_depth not in (16, 24, 32) or out.format not in ("wav", "flac"):
        raise ManifestError("output: bit_depth must be 16/24/32 and format wav or flac (a lossy format cannot hold a "
                            "seamless loop)")
    if not 8000 <= out.sample_rate <= 192000 or not -60.0 <= out.peak_dbfs <= 0.0:
        raise ManifestError("output: sample_rate must be 8000-192000 and peak_dbfs between -60 and 0")
    if out.rpms != "auto" and not (isinstance(out.rpms, list) and out.rpms and all(isinstance(r, (int, float)) and r > 0 for r in out.rpms)):
        raise ManifestError("output.rpms must be 'auto' or a list of positive numbers")
    if out.step <= 0 or not 0.5 <= out.semitones <= 12:
        raise ManifestError("output.step must be positive and output.semitones between 0.5 and 12")
    if out.spacing not in ("linear", "geometric"):
        raise ManifestError("output.spacing must be linear or geometric")
    bad = [x for x in out.presets if x not in EXPORT_PRESETS]
    if bad:
        raise ManifestError(f"output.export: unknown preset {bad}; choose from {EXPORT_PRESETS}")
    if not out.loads or any(ld not in LOADS for ld in out.loads):
        raise ManifestError(f"output.loads must be a subset of {LOADS}")
    if not 0.2 <= out.min_s < out.max_s <= 30:
        raise ManifestError("output.loop_seconds must be [min, max] with 0.2 <= min < max <= 30")
    derive = []
    for i, d in enumerate(raw.get("derive") or []):
        _known(d, ("position", "from", "method"), f"derive[{i}]")
        dv = Derive(str(_require(d, "position", f"derive[{i}]")), str(_require(d, "from", f"derive[{i}]")),
                    str(d.get("method", "match_eq")))
        if dv.position not in POSITIONS or dv.source not in POSITIONS:
            raise ManifestError(f"derive[{i}]: positions must be in {POSITIONS}")
        if dv.method not in ("match_eq", "preset", "yard"):
            raise ManifestError(f"derive[{i}]: method must be match_eq, preset or yard")
        if dv.method == "yard" and (dv.source, dv.position) != ("exhaust", "exterior"):
            raise ManifestError(f"derive[{i}]: yard leads from exhaust to exterior only")
        if dv.method == "preset" and (dv.source, dv.position) not in PRESET_PAIRS:
            raise ManifestError(f"derive[{i}]: there is no preset from {dv.source} to {dv.position} (presets only lead to "
                                f"interior); record one {dv.position} clip and use match_eq")
        derive.append(dv)
    return Manifest(name, str(car.get("slug") or slugify(name)), engine, clips, out, derive, path.parent)


TEMPLATE = """\
car:
  name: {name}
  slug: {slug}

engine:
  layout: {layout}          # {layouts}
  cylinders: {cylinders}
  idle_rpm: {idle}
  redline_rpm: {redline}

clips:
{clips}
output:
  rpms: auto              # or an explicit list, e.g. [1000, 2000, 3000]
  spacing: linear         # linear (every `step` rpm) | geometric (every `semitones`)
  step: 500
  loads: ["on", "off"]    # on = throttle open (RPM rising or held), off = throttle closed (RPM falling)
  loop_seconds: [2.0, 4.0]
  sample_rate: 48000
  bit_depth: 24
  format: wav
  level: smooth           # smooth | natural | equal
  # tone: smooth          # recordings of different cars: even out the tone from loop to loop
  # match_recordings: true  # recordings of one position made with different microphones or in different places
  # eq: {{1000: 0, 3000: 4}}  # dB by Hz, laid over every recording after matching
  # variety: 1.5          # seconds of different engine cycles a spliced loop is to hold: a short pattern does not come round
  # layers: {{second: {{1000: -9, 4000: 0}}}}   # level of a second voice against the first, dB, or dB by RPM
  # export: [beamng]      # extra packages next to the plain loops: beamng | sfz | source

# derive:                 # fill a microphone position that was not recorded across the RPM range
#   - position: interior
#     from: exhaust
#     method: match_eq    # match_eq needs a clip of that position at an RPM the source also has (a warm idle);
#                         # preset (to interior only) and yard (exhaust to exterior only) need none
"""


def draft(car_dir: Path, name: str, layout: str, idle: float, redline: float, cylinders: int | None = None,
          files: list | None = None) -> str:
    """Draft manifest text from `files` (default: every file in <car_dir>/raw that is not a note or a picture by
    its suffix), guessing labels from file names."""
    car_dir = Path(car_dir)
    if files is None:
        files = [p for p in (car_dir / "raw").glob("*")
                 if p.is_file() and not p.name.startswith(".") and p.suffix.lower() not in NOT_RECORDINGS]
    files = sorted(files)
    lines = []
    for p in files:
        pos, kind = guess_labels(p.stem)
        lines.append(f"  - file: {json.dumps('raw/' + p.name, ensure_ascii=False)}\n    position: {pos or 'TODO'}\n    kind: {kind or 'TODO'}\n"
                     + ("    rpm_hint: {min: TODO, max: TODO}      # a cold or fast idle: about 15 % either side of the RPM it sat at\n"
                        if kind == "idle" and fast_idle_word(p.stem) else "") + "    notes: \"\"\n")
    return TEMPLATE.format(name=json.dumps(name, ensure_ascii=False), slug=slugify(name), layout=layout, layouts=" ".join(sorted(LAYOUTS)),
                           cylinders=cylinders or LAYOUTS.get(layout, "TODO"), idle=int(idle), redline=int(redline),
                           clips="".join(lines) or "  []\n")
