import subprocess

import numpy as np
import soundfile as sf

from carsynth import audio_io, position, quality

SR = 48000


def test_write_loop_embeds_loop_points(tmp_path, good_loop):
    loop, _ = good_loop
    path = tmp_path / "a.wav"
    audio_io.write_loop(path, loop * 0.5, SR, 24)
    assert audio_io.read_smpl_loop(path) == (0, len(loop) - 1)
    assert b"cue " in path.read_bytes()[-64:]
    back, sr = sf.read(path)
    assert sr == SR and len(back) == len(loop)
    assert np.max(np.abs(back - loop * 0.5)) < 1e-5
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"], check=True)


def test_decode_mp3_and_trim(tmp_path):
    t = np.arange(3 * SR) / SR
    wav = tmp_path / "tone.wav"
    sf.write(wav, 0.3 * np.sin(2 * np.pi * 220 * t), SR)
    mp3 = tmp_path / "tone.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-ac", "2", "-b:a", "128k", str(mp3)], check=True)
    y = audio_io.decode(mp3)
    assert y.ndim == 1 and abs(len(y) / SR - 3.0) < 0.1
    assert abs(len(audio_io.decode(mp3, trim=(0.5, 1.5))) / SR - 1.0) < 0.05
    assert audio_io.probe(mp3)["codec"] == "mp3"


def test_flat_curve_is_identity(good_loop):
    loop, _ = good_loop
    out = position.apply_curve(loop, SR, np.array([20.0, 20000.0]), np.array([0.0, 0.0]))
    assert np.max(np.abs(out - (loop - loop.mean()))) < 1e-9


def test_eq_keeps_loop_seamless_and_on_pitch(good_loop):
    loop, n_cycles = good_loop
    freqs, gain = position.preset_curve("exhaust", "interior")
    out = position.apply_curve(loop, SR, freqs, gain)
    m = quality.measure(out, SR, 3000.0, n_cycles)
    assert m["seam"] < 1.8 and abs(m["rpm_err_pct"]) < 0.05
    f, a = position.band_spectrum_db(loop, SR)
    _, b = position.band_spectrum_db(out, SR)
    hi, lo = f > 2000, (f > 60) & (f < 120)
    assert np.mean((b - a)[hi]) < -18 and np.mean((b - a)[lo]) > 0


def test_transfer_curve_recovers_a_known_filter(good_loop):
    loop, _ = good_loop
    freqs = np.array([30.0, 300.0, 3000.0, 16000.0])
    gain = np.array([3.0, 0.0, -12.0, -20.0])
    target = position.apply_curve(loop, SR, freqs, gain)
    fc, est = position.transfer_curve([(loop, target)], SR)
    want = np.interp(np.log(fc), np.log(freqs), gain)
    band = (fc > 60) & (fc < 8000)
    assert np.max(np.abs(est - want)[band]) < 1.5


def test_a_recording_of_which_next_to_nothing_is_kept_is_refused(tmp_path):
    import pytest

    path = tmp_path / "a.wav"
    sf.write(path, 0.1 * np.sin(np.arange(6 * SR) * 0.05).astype(np.float32), SR)
    assert len(audio_io.decode_kept(path, "raw/a.wav")) == 6 * SR
    assert len(audio_io.decode_kept(path, "raw/a.wav", (1.0, 20.0))) == 5 * SR
    assert len(audio_io.decode_kept(path, "raw/a.wav", (5.4, 6.0))) > 0.5 * SR
    for trim, needle in (((5.95, 20.0), "raw/a.wav: trim \\[5.95, 20\\] keeps 0.05 s of it"), ((7.0, 9.0), "keeps 0.00 s")):
        with pytest.raises(audio_io.AudioError, match=needle):
            audio_io.decode_kept(path, "raw/a.wav", trim)
    sf.write(path, np.zeros(2400, np.float32), SR)
    with pytest.raises(audio_io.AudioError, match="only 0.05 s long; a recording needs at least 0.5 s"):
        audio_io.decode_kept(path, "raw/a.wav")


def test_a_spectrogram_of_a_very_short_clip_does_not_fail():
    from carsynth import report

    assert report.spectrogram_png_b64(np.zeros(2400), SR, 400.0)


def test_a_harmonic_on_a_band_edge_does_not_jump_between_bands():
    from carsynth import position

    sr = 48000
    t = np.arange(sr) / sr
    fc, a = position.band_spectrum_db(sum(np.sin(2 * np.pi * f * 0.9995 * t) for f in (100, 200, 400)), sr)
    _, b = position.band_spectrum_db(sum(np.sin(2 * np.pi * f * 1.0005 * t) for f in (100, 200, 400)), sr)
    near = (fc > 80) & (fc < 500) & (a > a.max() - 20)
    assert near.sum() >= 5 and np.abs(a - b)[near].max() < 0.5


def test_matching_does_not_depend_on_the_order_python_hashes_names_in():
    code = ("import numpy as np; from carsynth import position; r = np.random.default_rng(0); "
            "o = [{a: r.standard_normal(9600) for a in p} for p in (('one', 'two'), ('two', 'three'), ('three', 'four'), ('four', 'five'))]; "
            "_, g, _ = position.matching_curves(o, 48000, ('one', 'three', 'five')); print(b''.join(g[k].tobytes() for k in sorted(g)).hex())")
    import os
    import sys

    seen = {subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": str(k)}, capture_output=True, text=True, check=True).stdout
            for k in range(4)}
    assert len(seen) == 1
