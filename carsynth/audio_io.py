"""Decoding (via ffmpeg) and loop-aware WAV/FLAC writing."""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
MIN_CLIP_S = 0.5              # less than this of a recording cannot be tracked


class AudioError(RuntimeError):
    pass


def _need_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise AudioError("ffmpeg not found on PATH")
    return exe


def file_hash(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def probe(path: Path) -> dict:
    """Container/codec facts for the first audio stream."""
    exe = shutil.which("ffprobe")
    if not exe:
        raise AudioError("ffprobe not found on PATH")
    r = subprocess.run([exe, "-v", "error", "-select_streams", "a:0", "-show_entries",
                        "stream=codec_name,sample_rate,channels,bit_rate:format=duration", "-of", "json", str(path)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise AudioError(f"cannot read {path}: {r.stderr.strip()}")
    info = json.loads(r.stdout)
    if not info.get("streams"):
        raise AudioError(f"{path} has no audio stream")
    s = info["streams"][0]
    return {"codec": s.get("codec_name"), "sample_rate": int(s.get("sample_rate", 0)),
            "channels": int(s.get("channels", 0)), "bit_rate": int(s["bit_rate"]) if s.get("bit_rate") else None,
            "duration": float(info.get("format", {}).get("duration", 0.0))}


def has_audio(path: Path) -> bool:
    try:
        probe(path)
    except AudioError:
        return False
    return True


def decode_kept(path: Path, name: str, trim: tuple | None = None, sr: int = SR) -> np.ndarray:
    """Mono audio of what `trim` keeps of a recording; refused when that is under MIN_CLIP_S. Measured on the
    decoded audio: the duration a container states is only an estimate for some files (an mp3 with a variable
    bit rate and no header, raw AAC)."""
    y = decode(path, sr, mono=True, trim=trim, empty_ok=True)
    kept = len(y) / sr
    if kept < MIN_CLIP_S - 0.001:
        why = f"trim [{trim[0]:g}, {trim[1]:g}] keeps {kept:.2f} s of it" if trim else f"it is only {kept:.2f} s long"
        raise AudioError(f"{name}: {why}; a recording needs at least {MIN_CLIP_S:g} s.")
    return y


def decode(path: Path, sr: int = SR, mono: bool = True, trim: tuple | None = None, empty_ok: bool = False) -> np.ndarray:
    """Any ffmpeg-readable file -> float32. Mono: shape (n,). Otherwise (n, channels)."""
    path = Path(path)
    if not path.exists():
        raise AudioError(f"missing file: {path}")
    ch = 1 if mono else probe(path)["channels"]
    cmd = [_need_ffmpeg(), "-v", "error", "-i", str(path), "-vn", "-map", "0:a:0"]
    if trim:
        cmd += ["-af", f"atrim=start={float(trim[0])}:end={float(trim[1])},asetpts=PTS-STARTPTS"]
    cmd += ["-f", "f32le", "-ac", str(ch), "-ar", str(sr), "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise AudioError(f"ffmpeg failed on {path}: {r.stderr.decode(errors='replace').strip()}")
    y = np.frombuffer(r.stdout, np.float32)
    if len(y) == 0 and not empty_ok:
        raise AudioError(f"{path} decoded to zero samples")
    return y.copy() if mono else y.reshape(-1, ch).copy()


def _smpl_chunk(sr: int, n_frames: int, midi_note: int = 60) -> bytes:
    period_ns = int(round(1e9 / sr))
    head = struct.pack("<9I", 0, 0, period_ns, midi_note, 0, 0, 0, 1, 0)
    loop = struct.pack("<6I", 0, 0, 0, n_frames - 1, 0, 0)
    body = head + loop
    return b"smpl" + struct.pack("<I", len(body)) + body


def _cue_chunk() -> bytes:
    body = struct.pack("<I", 1) + struct.pack("<II4sIII", 1, 0, b"data", 0, 0, 0)
    return b"cue " + struct.pack("<I", len(body)) + body


def write_audio(path: Path, audio: np.ndarray, sr: int, bit_depth: int = 24, fmt: str | None = None,
                loop: bool = False) -> None:
    """Write WAV or FLAC. With loop=True a WAV gets 'smpl' and 'cue ' chunks marking the whole file as one loop."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = (fmt or path.suffix.lstrip(".")).lower()
    a = np.asarray(audio, np.float64)
    if np.abs(a).max() > 1.0:
        raise AudioError(f"{path.name}: peak {np.abs(a).max():.3f} exceeds full scale")
    if fmt == "wav":
        subtype = {16: "PCM_16", 24: "PCM_24", 32: "FLOAT"}[bit_depth]
        sf.write(path, a, sr, subtype=subtype, format="WAV")
        if loop:
            with open(path, "r+b") as f:
                f.seek(0, 2)
                f.write(_smpl_chunk(sr, len(a)) + _cue_chunk())
                size = f.tell() - 8
                f.seek(4)
                f.write(struct.pack("<I", size))
    elif fmt == "flac":
        sf.write(path, a, sr, subtype="PCM_24" if bit_depth >= 24 else "PCM_16", format="FLAC")
    else:
        raise AudioError(f"unsupported output format: {fmt}")


def write_loop(path: Path, audio: np.ndarray, sr: int, bit_depth: int = 24, fmt: str | None = None) -> None:
    write_audio(path, audio, sr, bit_depth, fmt, loop=True)


def read_smpl_loop(path: Path) -> tuple | None:
    """(start, end) sample indices of the first loop in a WAV 'smpl' chunk, if present."""
    data = Path(path).read_bytes()
    pos = 12
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        if cid == b"smpl":
            body = data[pos + 8:pos + 8 + size]
            if struct.unpack("<I", body[28:32])[0] < 1:
                return None
            start, end = struct.unpack("<2I", body[44:52])
            return start, end
        pos += 8 + size + (size & 1)
    return None
