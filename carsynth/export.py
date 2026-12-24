"""Repackage built loops for specific targets. Every exporter reads only the loops and their exact RPM."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import audio_io

PRESETS = ("generic", "beamng", "sfz", "source")
SOURCE_SR = 44100
LOAD_WORD = {"on": "on", "off": "off", "any": "idle"}


def _resample_loop(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Band-limited resampling of a periodic signal (exact, no edge effects)."""
    if sr_in == sr_out:
        return audio
    n_out = int(round(len(audio) * sr_out / sr_in))
    spec = np.fft.rfft(audio)
    out = np.zeros(n_out // 2 + 1, complex)
    k = min(len(out), len(spec))
    out[:k] = spec[:k]
    return np.fft.irfft(out, n_out) * (n_out / len(audio))


def _bank(loops: list, position: str, load: str) -> list:
    """Loops of one position for one load state with its idle loop, sorted by RPM. A position whose own idle is a
    fast one can have loops below its idle loop."""
    mine = [lp for lp in loops if lp.position == position and lp.load in (load, "any")]
    return sorted(mine, key=lambda lp: lp.rpm)


def export_beamng(man, loops: list, out_dir: Path, sr: int) -> list:
    """art/sound/engine/<name>_<layer>/<rpm>[_P].wav + art/sound/blends/<name>_<layer>.sfxBlend2D.json."""
    written = []
    have = set(lp.position for lp in loops)
    layers = {"eng": [p for p in ("engine_bay", "intake") if p in have], "exh": [p for p in ("exhaust", "exterior") if p in have]}
    for layer, (position, *rest) in ((k, v) for k, v in layers.items() if v):
        if rest:
            print(f"  beamng: layer '{layer}' is {position}; {', '.join(rest)} is left out (one position per layer)", flush=True)
        name = f"{man.slug}_{layer}"
        banks = []
        for load, suffix in (("off", ""), ("on", "_P")):
            entries = []
            for lp in _bank(loops, position, load):
                rel = f"art/sound/engine/{name}/{int(round(lp.rpm))}{suffix}.wav"
                audio_io.write_audio(out_dir / rel, _resample_loop(lp.audio, sr, 48000), 48000, 16, "wav", loop=True)
                entries.append([rel, int(round(lp.rpm))])
            banks.append(entries)
        if not any(banks):
            continue
        blend = out_dir / "art" / "sound" / "blends" / f"{name}.sfxBlend2D.json"
        blend.parent.mkdir(parents=True, exist_ok=True)
        blend.write_text(json.dumps({"header": {"version": 1}, "eventName": "event:>Engine>default", "samples": banks}, indent=2))
        written.append(blend)
    return written


def export_sfz(man, loops: list, out_dir: Path, sr: int) -> list:
    """One .sfz per position: keys follow the firing frequency, CC1 crossfades off-throttle to on-throttle."""
    written = []
    eng = man.engine
    for position in dict.fromkeys(lp.position for lp in loops):
        lines = [f"// {man.name} - {position}", "<control> default_path=samples/", "<global> loop_mode=loop_continuous ampeg_release=0.15", ""]
        for load, xf in (("off", "xfout_locc1=0 xfout_hicc1=127"), ("on", "xfin_locc1=0 xfin_hicc1=127")):
            bank = _bank(loops, position, load)
            if not bank:
                continue
            lines.append(f"<group> {xf}")
            notes = []
            for lp in bank:
                firing = lp.rpm * eng.cylinders / (60.0 * eng.cycle_revs)
                exact = 69.0 + 12.0 * np.log2(firing / 440.0)
                notes.append((int(round(exact)), int(round(100 * (exact - round(exact))))))
            for i, lp in enumerate(bank):
                key, cents = notes[i]
                lo = 0 if i == 0 else (notes[i - 1][0] + key) // 2 + 1
                hi = 127 if i == len(bank) - 1 else (key + notes[i + 1][0]) // 2
                fname = f"{man.slug}_{position}_{LOAD_WORD[lp.load]}_{int(round(lp.rpm)):05d}.wav"
                audio_io.write_audio(out_dir / "samples" / fname, lp.audio, sr, 24, "wav", loop=True)
                lines.append(f"<region> sample={fname} pitch_keycenter={key} tune={-cents} lokey={lo} hikey={hi}")
            lines.append("")
        path = out_dir / f"{man.slug}_{position}.sfz"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines))
        written.append(path)
    return written


def export_source(man, loops: list, out_dir: Path, sr: int) -> list:
    """Source engine / Garry's Mod: 44.1 kHz 16-bit mono with a cue marker, idle + mid + high per position."""
    written = []
    for position in dict.fromkeys(lp.position for lp in loops):
        bank = _bank(loops, position, "on")
        if not bank:
            continue
        top = bank[-1].rpm
        picks = {"idle": next((lp for lp in bank if lp.load == "any"), bank[0])}
        for name, frac in (("mid", 0.40), ("high", 0.75)):
            picks[name] = min(bank, key=lambda lp: abs(lp.rpm - frac * man.engine.redline_rpm))
        notes = {}
        for name, lp in picks.items():
            path = out_dir / f"{man.slug}_{position}_{name}.wav"
            audio_io.write_audio(path, _resample_loop(lp.audio, sr, SOURCE_SR), SOURCE_SR, 16, "wav", loop=True)
            notes[name] = {"file": path.name, "rpm": lp.rpm}
            written.append(path)
        (out_dir / f"{man.slug}_{position}_source.json").write_text(json.dumps({"highest_loop_rpm": top, "samples": notes}, indent=1))
    return written


def run(preset: str, man, loops: list, out_dir: Path, sr: int) -> list:
    if preset not in PRESETS:
        raise ValueError(f"unknown export preset '{preset}'; choose from {PRESETS}")
    if preset == "generic" or not loops:
        return []
    target = Path(out_dir) / "export" / preset
    if target.exists():
        for old in sorted(target.rglob("*"), reverse=True):
            old.unlink() if old.is_file() else old.rmdir()
    target.mkdir(parents=True, exist_ok=True)
    return {"beamng": export_beamng, "sfz": export_sfz, "source": export_source}[preset](man, loops, target, sr)
