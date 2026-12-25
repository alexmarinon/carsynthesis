"""Command line: carsynth new | check | analyse | build | simulate | diesel | turbo | supercharger | gearbox | selftest."""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

from . import audio_io, manifest


def cmd_new(a) -> int:
    car_dir = Path(a.car_dir)
    if a.source and not Path(a.source).is_dir():
        raise manifest.ManifestError(f"--from {a.source}: no such folder")
    raw = car_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if a.source:
        for p in sorted(Path(a.source).iterdir()):
            if p.is_file() and not p.name.startswith("."):
                shutil.copy2(p, raw / p.name)
    path = car_dir / "car.yaml"
    if path.exists() and not a.force:
        print(f"{path} already exists (use --force to overwrite)")
        return 1
    files = skipped = None
    if shutil.which("ffprobe"):
        every = sorted(p for p in raw.iterdir() if p.is_file() and not p.name.startswith("."))
        files = [p for p in every if audio_io.has_audio(p)]
        skipped = [p.name for p in every if p not in files]
    text = manifest.draft(car_dir, a.name, a.layout, a.idle, a.redline, a.cylinders, files)
    path.write_text(text)
    print(f"wrote {path}")
    if skipped:
        print(f"Left out, no audio found in them: {', '.join(skipped)}")
    below = sorted(p.name for p in Path(a.source or raw).iterdir() if p.is_dir())
    if below:
        print(f"Sub-folders of {a.source or raw} are not searched: {', '.join(below)}")
    if "clips:\n  []" in text:
        print(f"No recordings found in {a.source or raw}. Copy them into raw/ and run again with --force.")
        return 0
    print("Labels were guessed from the file names: check every one against the description of the recording.")
    if "kind: TODO" in text or "position: TODO" in text:
        print("Some could not be guessed: replace every TODO in car.yaml.")
    if "rpm_hint: {min: TODO" in text:
        print("An idle named cold, fast or high needs the RPM it sat at: fill in its rpm_hint in car.yaml.")
    return 0


def cmd_check(a) -> int:
    man = manifest.load(Path(a.car_dir))
    print(f"{man.name}: {man.engine.layout}, {man.engine.cylinders} cyl, idle {man.engine.idle_rpm:.0f}, redline {man.engine.redline_rpm:.0f}")
    wide = max(len(c.label) for c in man.clips)
    for c in man.clips:
        info = audio_io.probe(man.clip_path(c))
        if c.use and (c.trim or info["duration"] < 2 * audio_io.MIN_CLIP_S):
            audio_io.decode_kept(man.clip_path(c), c.file, c.trim)
        rate = f"{info['bit_rate'] // 1000} kbps" if info["bit_rate"] else "?"
        print(f"  {c.label:{wide}s}  {c.position:11s} {c.kind:10s} {info['duration']:6.1f} s  {info['codec']} {rate} {info['channels']} ch"
              + ("" if c.use else "  (unused)"))
    return 0


def _zip(out_dir: Path, slug: str) -> Path:
    path = out_dir / f"{slug}_loops.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("loops", "oneshots", "export"):
            for p in sorted((out_dir / folder).rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(out_dir))
        for name in ("loops.json", "report.html"):
            if (out_dir / name).exists():
                z.write(out_dir / name, name)
    return path


def cmd_build(a, loops_wanted: bool = True) -> int:
    from . import pipeline
    man = manifest.load(Path(a.car_dir))
    res = pipeline.build(man, Path(a.out) if a.out else None, use_cache=not a.no_cache, loops_wanted=loops_wanted)
    if loops_wanted and res["loops"] and (getattr(a, "zip", False) or (res["out_dir"] / f"{man.slug}_loops.zip").exists()):      # never leave an older pack behind
        print(f"zip: {_zip(res['out_dir'], man.slug)}")
    return 0


def cmd_simulate(a) -> int:
    from . import virtual
    print(f"wrote {virtual.simulate(Path(a.car_dir))} and the recordings it lists; now: carsynth build {a.car_dir} --zip")
    return 0


def cmd_diesel(a) -> int:
    from . import diesel
    print("\n".join(f"zip: {p}" for p in diesel.build(Path(a.car_dir))))
    print(f"to listen: open {Path(a.car_dir) / 'out' / 'preview.html'} in a browser")
    return 0


def cmd_turbo(a) -> int:
    from . import turbo
    print(f"zip: {turbo.build(Path(a.folder))}")
    return 0


def cmd_accessory(a) -> int:
    from . import accessory
    print(f"zip: {getattr(accessory, 'build_' + a.cmd)(Path(a.folder))}")
    return 0


def cmd_selftest(a) -> int:
    from . import selftest
    return selftest.run(Path(a.dir) if a.dir else None, keep=a.keep)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="carsynth", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("new", help="create a car folder and a draft car.yaml")
    p.add_argument("car_dir")
    p.add_argument("--name", required=True)
    p.add_argument("--layout", required=True, choices=sorted(manifest.LAYOUTS))
    p.add_argument("--idle", type=float, required=True)
    p.add_argument("--redline", type=float, required=True)
    p.add_argument("--cylinders", type=int)
    p.add_argument("--from", dest="source", help="folder of recordings to copy into raw/")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_new)
    p = sub.add_parser("check", help="validate car.yaml and list the recordings")
    p.add_argument("car_dir")
    p.set_defaults(fn=cmd_check)
    for name, wanted, text in (("analyse", False, "track RPM and write the report, without building loops"),
                               ("build", True, "track RPM, build loops, write the report")):
        p = sub.add_parser(name, help=text)
        p.add_argument("car_dir")
        p.add_argument("--out")
        p.add_argument("--no-cache", action="store_true")
        if wanted:
            p.add_argument("--zip", action="store_true", help="also write <slug>_loops.zip (one that is already there is always renewed)")
        p.set_defaults(fn=(lambda a, w=wanted: cmd_build(a, w)))
    p = sub.add_parser("simulate", help="render the recordings of an engine described in virtual.yaml")
    p.add_argument("car_dir")
    p.set_defaults(fn=cmd_simulate)
    p = sub.add_parser("diesel", help="render the loops, stems and one-shots of the turbo diesel described in diesel.yaml")
    p.add_argument("car_dir")
    p.set_defaults(fn=cmd_diesel)
    p = sub.add_parser("turbo", help="render the spool loops, blow-off and flutter of a turbo.yaml")
    p.add_argument("folder")
    p.set_defaults(fn=cmd_turbo)
    for name, text in (("supercharger", "render the loops and the bypass sound of a supercharger.yaml"),
                       ("gearbox", "render the straight-cut gear loops and shifts of a gearbox.yaml")):
        p = sub.add_parser(name, help=text)
        p.add_argument("folder")
        p.set_defaults(fn=cmd_accessory)
    p = sub.add_parser("selftest", help="end-to-end run on a simulated engine with known RPM")
    p.add_argument("--dir")
    p.add_argument("--keep", action="store_true")
    p.set_defaults(fn=cmd_selftest)
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except (manifest.ManifestError, audio_io.AudioError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
