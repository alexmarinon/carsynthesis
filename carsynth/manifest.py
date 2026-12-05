"""car.yaml: the single description of a car's recordings and the loops wanted from them."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

POSITIONS = ("exhaust", "engine_bay", "interior", "intake", "exterior")
KINDS = ("idle", "rev", "sweep", "hold", "cold_start", "limiter", "driving")
LOADS = ("on", "off")
LEVEL_MODES = ("smooth", "natural", "equal")
EXPORT_PRESETS = ("beamng", "sfz", "source")

LAYOUTS = {
    "i2": 2, "i3": 3, "i4": 4, "i5": 5, "i6": 6, "v6": 6, "vr6": 6, "boxer4": 4, "boxer6": 6,
    "v8_cross": 8, "v8_flat": 8, "v10": 10, "v12": 12, "w12": 12, "w16": 16, "v4": 4, "v2": 2, "single": 1,
    "rotary2": 2, "rotary3": 3,
}

POSITION_PATTERNS = {
    "exhaust": r"\b(exhaust|tail ?pipe|muffler|rear)\b",
    "interior": r"\b(interior|cabin|inside|cockpit|onboard|in car|drivers? seat)\b",
    "intake": r"\b(intake|airbox|induction|throttle body)\b",
    "engine_bay": r"\b(engine ?bay|bonnet|hood|engine)\b",
    "exterior": r"\b(exterior|outside|walk ?around)\b",
}
KIND_PATTERNS = {
    "cold_start": r"\b(cold ?start|start ?up|starting|start)\b",
    "limiter": r"\b(limiter|rev limit\w*|bouncing)\b",
    "sweep": r"\b(sweep\w*|ramp\w*|pull|dyno|slow rev\w*)\b",
    "hold": r"\b(hold\w*|steady|constant|held)\b",
    "driving": r"\b(driving|drive|accelerat\w*|fly ?by|pass ?by|lap)\b",
    "rev": r"\b(rev\w*|blip\w*|throttle)\b",
    "idle": r"\b(idl\w*|tick ?over)\b",
}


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

    @property
    def id(self) -> str:
        return re.sub(r"[^a-z0-9]+", "_", Path(self.file).stem.lower()).strip("_")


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
    level: str = "smooth"
    peak_dbfs: float = -1.0
    presets: tuple = ()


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
            if c.use and c.position not in seen:
                seen.append(c.position)
        return seen


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def guess_labels(text: str) -> tuple:
    """Controlled-vocabulary (position, kind) from a filename or free-text description. None when unsure."""
    t = re.sub(r"[_\-.']+", " ", text.lower())
    position = next((p for p, pat in POSITION_PATTERNS.items() if re.search(pat, t)), None)
    kind = next((k for k, pat in KIND_PATTERNS.items() if re.search(pat, t)), None)
    return position, kind


def _require(d: dict, key: str, where: str):
    if key not in d or d[key] is None:
        raise ManifestError(f"{where}: missing '{key}'")
    return d[key]


def load(path: Path) -> Manifest:
    path = Path(path)
    if path.is_dir():
        path = path / "car.yaml"
    if not path.exists():
        raise ManifestError(f"no manifest at {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    car = _require(raw, "car", "car.yaml")
    name = str(_require(car, "name", "car"))
    e = _require(raw, "engine", "car.yaml")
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
        pos, kind = str(_require(c, "position", where)), str(_require(c, "kind", where))
        if pos not in POSITIONS:
            raise ManifestError(f"{where}: position '{pos}' not in {POSITIONS}")
        if kind not in KINDS:
            raise ManifestError(f"{where}: kind '{kind}' not in {KINDS}")
        hint = c.get("rpm_hint") or {}
        trim = tuple(float(x) for x in c["trim"]) if c.get("trim") else None
        if trim and not (len(trim) == 2 and 0 <= trim[0] < trim[1]):
            raise ManifestError(f"{where}: trim must be [start_s, end_s]")
        anchors = [(float(t), float(r)) for t, r in (c.get("anchors") or [])]
        clip = Clip(str(_require(c, "file", where)), pos, kind, str(c.get("notes", "")), trim,
                    float(hint["min"]) if "min" in hint else None, float(hint["max"]) if "max" in hint else None,
                    anchors, bool(c.get("use", True)), bool(c.get("checked", False)))
        if not (path.parent / clip.file).exists():
            raise ManifestError(f"{where}: file not found: {clip.file}")
        clips.append(clip)
    ids = [c.id for c in clips]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ManifestError(f"clip file names must be unique after normalising: {sorted(dup)}")
    o = raw.get("output") or {}
    loop_s = o.get("loop_seconds", [2.0, 4.0])
    loads = tuple({True: "on", False: "off"}.get(v, v) if isinstance(v, bool) else str(v) for v in o.get("loads", LOADS))
    presets = o.get("export", [])
    presets = tuple([presets] if isinstance(presets, str) else presets)
    out = Output(rpms=o.get("rpms", "auto"), spacing=str(o.get("spacing", "linear")), step=float(o.get("step", 500)),
                 semitones=float(o.get("semitones", 3.0)), loads=loads, presets=presets,
                 positions=o.get("positions", "auto"), sample_rate=int(o.get("sample_rate", 48000)),
                 bit_depth=int(o.get("bit_depth", 24)), format=str(o.get("format", "wav")).lower(),
                 min_s=float(loop_s[0]), max_s=float(loop_s[1]), level=str(o.get("level", "smooth")),
                 peak_dbfs=float(o.get("peak_dbfs", -1.0)))
    if out.level not in LEVEL_MODES:
        raise ManifestError(f"output.level '{out.level}' not in {LEVEL_MODES}")
    if out.bit_depth not in (16, 24, 32) or out.format not in ("wav", "flac", "ogg"):
        raise ManifestError("output: bit_depth must be 16/24/32 and format wav/flac/ogg")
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
        dv = Derive(str(_require(d, "position", f"derive[{i}]")), str(_require(d, "from", f"derive[{i}]")),
                    str(d.get("method", "match_eq")))
        if dv.position not in POSITIONS or dv.source not in POSITIONS:
            raise ManifestError(f"derive[{i}]: positions must be in {POSITIONS}")
        if dv.method not in ("match_eq", "preset"):
            raise ManifestError(f"derive[{i}]: method must be match_eq or preset")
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
  # export: [beamng]      # extra packages next to the plain loops: beamng | sfz | source

# derive:                 # fill a microphone position that was not recorded across the RPM range
#   - position: interior
#     from: exhaust
#     method: match_eq    # match_eq needs at least one interior clip; preset needs none
"""


def draft(car_dir: Path, name: str, layout: str, idle: float, redline: float, cylinders: int | None = None) -> str:
    """Draft manifest text from the files in <car_dir>/raw, guessing labels from file names."""
    car_dir = Path(car_dir)
    files = sorted(p for p in (car_dir / "raw").glob("*") if p.is_file() and not p.name.startswith("."))
    lines = []
    for p in files:
        pos, kind = guess_labels(p.stem)
        lines.append(f"  - file: raw/{p.name}\n    position: {pos or 'TODO'}\n    kind: {kind or 'TODO'}\n    notes: \"\"\n")
    return TEMPLATE.format(name=name, slug=slugify(name), layout=layout, layouts=" ".join(sorted(LAYOUTS)),
                           cylinders=cylinders or LAYOUTS.get(layout, "TODO"), idle=int(idle), redline=int(redline),
                           clips="".join(lines) or "  []\n")
