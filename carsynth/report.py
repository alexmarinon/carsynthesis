"""Self-contained HTML QA report with an interactive engine preview."""
from __future__ import annotations

import base64
import io
import json
import struct
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

TEMPLATE = Path(__file__).with_name("report_template.html")
SPEC_COLUMNS = 1100
SPEC_ROWS = 220
SPEC_RANGE_DB = 55.0
CYCLE_WINDOW_S = 0.6          # the second picture of a steady clip: a window that parts the lines of the engine
CYCLE_FMAX = 300.0            # cycle (RPM / 120 apart), up to this frequency
CYCLE_ROWS = 440
CYCLE_RANGE_DB = 45.0


def _png_gray(img: np.ndarray) -> bytes:
    h, w = img.shape
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def spectrogram_png_b64(y: np.ndarray, sr: int, fmax: float, window_s: float | None = None, n_rows: int = SPEC_ROWS,
                        range_db: float = SPEC_RANGE_DB) -> str:
    """Grayscale log-magnitude spectrogram, 0..fmax Hz bottom to top; the page applies the colour ramp."""
    dec = max(1, int(sr // (4 * fmax)))
    x = signal.resample_poly(y.astype(np.float64), 1, dec) if dec > 1 else y.astype(np.float64)
    sr2 = sr / dec
    nper = int(window_s * sr2) if window_s else int(2 ** np.round(np.log2(sr2 * 0.085)))
    x = np.pad(x, (0, max(0, nper - len(x))))
    hop = max(1, int(np.ceil(len(x) / SPEC_COLUMNS)))
    hop = min(hop, nper // 2)
    f, _, z = signal.stft(x, sr2, nperseg=nper, noverlap=nper - hop, nfft=4 * nper, boundary="zeros", padded=True)
    mag = np.abs(z[f <= fmax])
    if mag.shape[1] > SPEC_COLUMNS:
        k = int(np.ceil(mag.shape[1] / SPEC_COLUMNS))
        pad = (-mag.shape[1]) % k
        mag = np.pad(mag, ((0, 0), (0, pad)), mode="edge").reshape(mag.shape[0], -1, k).max(axis=2)
    rows = np.linspace(0, mag.shape[0] - 1, n_rows)
    mag = mag[np.round(rows).astype(int)]
    db = 20 * np.log10(mag + 1e-9)
    top = np.percentile(db, 99.7)
    img = np.clip((db - (top - range_db)) / range_db, 0, 1)
    return base64.b64encode(_png_gray((img[::-1] * 255).astype(np.uint8))).decode()


def cycle_png_b64(y: np.ndarray, sr: int) -> str:
    """Spectrogram of the low end in which the single lines of the engine cycle stand apart: for steady clips."""
    return spectrogram_png_b64(y, sr, CYCLE_FMAX, CYCLE_WINDOW_S, CYCLE_ROWS, CYCLE_RANGE_DB)


def loop_flac_b64(audio: np.ndarray, sr: int) -> str:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(audio, np.float64), sr, format="FLAC", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode()


def thin_track(times: np.ndarray, rpm: np.ndarray, conf: np.ndarray, hop_s: float = 0.02) -> dict:
    step = max(1, int(round(hop_s / float(np.median(np.diff(times)))))) if len(times) > 1 else 1
    r = rpm[::step]
    return {"t": [round(float(t), 3) for t in times[::step]],
            "rpm": [None if not np.isfinite(v) else round(float(v), 1) for v in r],
            "conf": [round(float(c), 3) if np.isfinite(c) else 0.0 for c in conf[::step]]}


def write_report(data: dict, out_path: Path) -> Path:
    """data follows the structure produced by carsynth.pipeline.report_data()."""
    html = TEMPLATE.read_text()
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    title = f"{data['car']['name']} · loop report"
    out = html.replace("__TITLE__", title.replace("&", "&amp;").replace("<", "&lt;")).replace("__DATA__", payload)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out, encoding="utf-8")
    return out_path
