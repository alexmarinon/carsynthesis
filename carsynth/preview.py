"""One page that plays a stem pack in a browser: the loops, stems, one-shots and turbo of a pack.json, driven by a simple car."""
from __future__ import annotations

import base64
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

TEMPLATE = Path(__file__).with_name("preview_template.html")
LEAD = 4096                   # samples around every file, for a loop its own end and start: what an MP3 decoder adds or eats never reaches the seam
LIMIT = 23_000_000            # bytes of the page
SQUEEZE = (0.4, 0.5, 0.6, 0.75, 0.9, 0.99)     # variable bit rate, from about 80 down to 35 kbit/s: the first that keeps the page under the limit


def _mp3(y: np.ndarray, sr: int, squeeze: float) -> str:
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="MP3", subtype="MPEG_LAYER_III", bitrate_mode="VARIABLE", compression_level=squeeze)
    return base64.b64encode(buf.getvalue()).decode()


def write(out: Path) -> Path:
    """out/preview.html from out/pack.json and the stems it lists; the mixes are left to the page, which adds them up."""
    out = Path(out)
    pack = json.loads((out / "pack.json").read_text(encoding="utf-8"))
    rows = [(r["file"], True) for row in pack.get("turbo", []) for r in row["stems"].values()]
    rows += [(r["file"], part == "loops") for part in ("loops", "oneshots") for row in pack[part] for view in row["stems"].values() for r in view.values()]
    sr = pack["sample_rate"]
    click = np.zeros(2 * LEAD)
    click[LEAD] = 0.8

    def sound(job) -> tuple:
        (file, loop), squeeze = job
        y = sf.read(out / file)[0]
        return file, [len(y), _mp3(np.pad(y, LEAD, mode="wrap" if loop else "constant"), sr, squeeze)]

    html = TEMPLATE.read_text(encoding="utf-8")
    title = f"{pack['car']} · preview".replace("&", "&amp;").replace("<", "&lt;")
    for squeeze in SQUEEZE:
        with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            audio = dict(pool.map(sound, [(r, squeeze) for r in rows]))
        seconds = sum(n + 2 * LEAD for n, _ in audio.values()) / sr
        data = {"pack": pack, "rate": sr, "lead": LEAD, "kbps": round(sum(len(b) for _, b in audio.values()) * 6 / 1000 / max(seconds, 1e-9)),
                "click": _mp3(click, sr, squeeze), "audio": audio}
        page = html.replace("__TITLE__", title).replace("__DATA__", json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")).encode("utf-8")
        if len(page) <= LIMIT:
            break
    path = out / "preview.html"
    path.write_bytes(page)
    return path
