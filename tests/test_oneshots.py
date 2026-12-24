import json

import numpy as np
import pytest

from carsynth import manifest, oneshots, pipeline
from carsynth.manifest import ManifestError
from carsynth.pipeline import SR, Loop, OneShot

HOP = 0.01
CAR = """
car: {{name: T}}
engine: {{layout: i4, idle_rpm: 850, redline_rpm: 7000}}
clips:
{clips}
{rest}
"""


def car(tmp_path, clips, rest=""):
    (tmp_path / "raw").mkdir(exist_ok=True)
    for c in clips:
        (tmp_path / "raw" / c.split("raw/")[1].split(",")[0]).write_bytes(b"x")
    (tmp_path / "car.yaml").write_text(CAR.format(clips="\n".join(f"  - {{{c}}}" for c in clips), rest=rest))
    return manifest.load(tmp_path)


def heard(man, i, y, rpm):
    t = np.arange(int(len(y) / SR / HOP)) * HOP
    rpm = np.full(len(t), np.nan if rpm is None else 1.0) * (1.0 if rpm is None else rpm if np.isscalar(rpm) else rpm(t))
    return pipeline.Tracked(man.clips[i], y, t, rpm, np.isfinite(rpm).astype(float), {})


def noise(seconds, level, seed=1):
    return level * np.random.default_rng(seed).standard_normal(int(seconds * SR))


def idle(rpm, level=0.05, pos="exhaust", derived=False):
    return Loop(pos, "any", float(rpm), noise(1, level, 3), 7, None, None, ["i"], derived=derived)


rms = lambda x: 20 * np.log10(np.std(x))


def start_clip(man, i, settles):
    level = np.interp(np.arange(8 * SR) / SR, [0, 0.7, 0.701, 1.5, 1.51, 1.9, 2.3, 8], [0, 0, 0.02, 0.02, 0.3, 0.3, 0.1, 0.1])
    return heard(man, i, noise(8, 1.0, 2) * level, lambda t: np.where(t < 1.5, np.nan, settles + 900 * np.exp(1.5 * (1.5 - t))))


def test_a_start_leads_to_the_idle_it_settles_at(tmp_path):
    man = car(tmp_path, ["file: raw/a.mp3, position: exhaust, kind: cold_start"])
    loops, notes = [idle(850), idle(1250, 0.08)], []
    shot, = pipeline.extract_oneshots(man, [start_clip(man, 0, 1250.0)], loops, notes=notes)
    assert shot.idle_rpm == 1250.0 and abs(shot.end_rpm / 1250 - 1) < 0.1 and not notes
    n = int(oneshots.FADE_S * SR)
    assert abs(rms(shot.audio[-2 * n:-n]) - rms(loops[1].audio) - shot.vs_idle_db) < 1.0
    entry = pipeline._shot_entry(shot)
    assert entry["idle_loop_rpm"] == 1250.0 and abs(entry["idle_from_s"] - (len(shot.audio) / SR - 0.6)) < 1e-3


def test_a_start_that_settles_nowhere_near_an_idle_loop_is_said_and_leaves_the_loops_alone(tmp_path):
    man = car(tmp_path, ["file: raw/a.mp3, position: exhaust, kind: cold_start"])
    loops, notes = [idle(850, 0.2)], []
    before = loops[0].audio.copy()
    shot, = pipeline.extract_oneshots(man, [start_clip(man, 0, 1400.0)], loops, notes=notes)
    assert any("pitch will jump" in n for n in notes) and np.array_equal(loops[0].audio, before)
    assert np.abs(shot.audio).max() <= 10 ** (man.output.peak_dbfs / 20) + 1e-9


def stopping():
    y = np.concatenate([noise(0.17, 0.1, 5), noise(0.9, 0.02, 6)])
    return y


@pytest.mark.parametrize("own_idle", [True, False])
def test_a_shut_off_takes_over_at_the_level_of_the_idle_loop(tmp_path, own_idle):
    man = car(tmp_path, ["file: raw/a.mp3, position: exhaust, kind: idle, trim: [0, 5]", "file: raw/a.mp3, position: exhaust, kind: shut_off, trim: [5, 6.07]"],
              "derive:\n  - {position: interior, from: exhaust, method: preset}")
    clips = [heard(man, 0, noise(5, 0.1, 4), 850.0 if own_idle else None), heard(man, 1, stopping(), None)]
    loops, moves = [idle(850)], {}
    loops += pipeline.derive_positions(man, loops, moves)[0]
    shots = pipeline.extract_oneshots(man, clips, loops, moves=moves)
    assert [(o.position, o.kind, o.name) for o in shots] == [("exhaust", "stop", "stop"), ("interior", "stop", "stop")]
    stop, a, b = shots[0], int(0.12 * SR), int(0.17 * SR)
    assert abs(rms(stop.audio[a:b]) - rms(loops[0].audio)) < 1.0 and stop.audio[0] == 0.0 and abs(stop.audio[-1]) < 1e-9
    assert abs(rms(shots[1].audio[a:b]) - rms(loops[1].audio)) < 3.0
    pipeline.set_volumes(loops, shots)
    assert [o.volume for o in shots] == [lp.volume for lp in loops]
    assert pipeline._shot_entry(stop)["idle_out_s"] == 0.12


def test_pops_keep_the_level_they_have_against_the_idle_of_their_recording(tmp_path):
    man = car(tmp_path, ["file: raw/a.mp3, position: exhaust, kind: idle, trim: [0, 4], pops: [2.0]", "file: raw/a.mp3, position: exhaust, kind: pops, trim: [4, 6], pops: [4.5, 5.25]"])
    y, z = noise(4, 0.02, 4), noise(2, 0.02, 5)
    for x, at, a in ((y, 2.0, 0.3), (z, 0.5, 0.2), (z, 1.25, 0.1)):
        x[int(at * SR):int(at * SR) + 200] += a * np.sin(np.arange(200) * 2 * np.pi * 1000 / SR)
    loops = [idle(850, 0.04)]
    shots = pipeline.extract_oneshots(man, [heard(man, 0, y, 850.0), heard(man, 1, z, None)], loops)
    assert [o.name for o in shots] == ["pop1", "pop2", "pop3"]
    assert all(abs(len(o.audio) / SR - 0.097) < 1e-3 and abs(o.audio[0]) < 1e-9 and abs(o.audio[-1]) < 1e-9 for o in shots)
    peaks = [np.abs(o.audio).max() for o in shots]
    assert np.allclose(peaks, [0.6, 0.4, 0.2], atol=0.15)            # twice as loud as recorded, like the loop
    pipeline.set_volumes(loops, shots)
    assert all(o.volume is None and pipeline._shot_entry(o)["volume_of"] == "off" for o in shots)


def test_pops_without_an_idle_are_said_to_have_no_level(tmp_path):
    man = car(tmp_path, ["file: raw/b.mp3, position: exhaust, kind: idle", "file: raw/a.mp3, position: exhaust, kind: pops, pops: [0.5]"])
    notes = []
    shot, = pipeline.extract_oneshots(man, [heard(man, 1, noise(1, 0.1), None)], [idle(850)], notes=notes)
    assert shot.vs_idle_db is None and any("set it by ear" in n for n in notes) and abs(np.abs(shot.audio).max() - 10 ** (-1 / 20)) < 1e-6


def test_shut_offs_and_pops_change_no_loop(tmp_path, monkeypatch):
    from carsynth.testing import synth_engine as se
    sounds = {"a": se.render_steady("i4", 850, 0.05, "exhaust", dur=4).audio, "b": se.render_steady("i4", 3000, 0.5, "exhaust", dur=4, seed=2).audio, "s": stopping()}
    monkeypatch.setattr(pipeline.audio_io, "decode_kept", lambda path, name, trim=None: np.asarray(sounds[path.stem], float).copy())
    monkeypatch.setattr(pipeline.audio_io, "probe", lambda path: {"duration": 4.0, "codec": "wav", "sample_rate": SR, "channels": 1, "bit_rate": None})
    lines = ["file: raw/a.wav, position: exhaust, kind: idle, exact: true, anchors: [[0, 850], [4, 850]]", "file: raw/b.wav, position: exhaust, kind: pull, exact: true, anchors: [[0, 3000], [4, 3000]]"]
    rest = "output: {rpms: [3000], loads: ['on'], match_recordings: true}"
    out = {}
    for name, clips in (("plain", lines), ("more", [lines[0], lines[1] + ", pops: [1.0]", "file: raw/s.wav, position: exhaust, kind: shut_off"])):
        got = pipeline.build(car(tmp_path, clips, rest), tmp_path / name)
        out[name] = [(p.name, p.read_bytes()) for p in sorted((tmp_path / name / "loops").rglob("*.wav"))]
        assert got["tracked"][-1].clip.kind != "shut_off" or not np.isfinite(got["tracked"][-1].rpm).any()
    assert out["plain"] == out["more"] and len(out["plain"]) == 2
    index = json.loads((tmp_path / "more" / "loops.json").read_text())
    assert [o["name"] for o in index["oneshots"]] == ["stop", "pop1"]


@pytest.mark.parametrize("line, said", [
    ("kind: pops", "needs the times of the bangs"), ("kind: pops, pops: 3", "pops is a list"), ("kind: rev, trim: [1, 2], pops: [2.5]", "pops is a list"),
    ("kind: shut_off, layer: x", "cannot be part of a layer"), ("kind: shut_off", "no recording to use")])
def test_what_a_sample_clip_must_say(tmp_path, line, said):
    with pytest.raises(ManifestError, match=said):
        car(tmp_path, [f"file: raw/a.mp3, position: exhaust, {line}"])


@pytest.mark.parametrize("text, kind", [("exhaust shut off", "shut_off"), ("engine shutting down exhaust", "shut_off"), ("exhaust pops", "pops"), ("exhaust revs with pops", "rev"), ("exhaust idle and switch off", "idle")])
def test_sample_kinds_are_guessed_and_do_not_hide_a_loop_recording(text, kind):
    assert manifest.guess_labels(text) == ("exhaust", kind)


def test_a_sample_stays_below_full_scale_at_another_rate(tmp_path):
    man = car(tmp_path, ["file: raw/a.mp3, position: exhaust, kind: idle"], "output: {sample_rate: 44100}")
    peak = 10 ** (man.output.peak_dbfs / 20)
    y = peak * np.sign(noise(0.5, 1.0))                             # square edges overshoot when resampled
    shot = OneShot("exhaust", "start", y, "s", vs_idle_db=0.0, volume=0.5)
    pipeline.write_oneshots(man, [shot], tmp_path)
    got = pipeline.audio_io.decode(next((tmp_path / "oneshots").rglob("*.wav")))
    assert np.abs(got).max() < 1.05 * peak and shot.vs_idle_db < -1.0 and abs(shot.volume / 0.5 - 10 ** (-shot.vs_idle_db / 20)) < 1e-6


def test_a_pop_after_the_end_of_the_recording_is_refused_by_name(tmp_path, monkeypatch):
    man = car(tmp_path, ["file: raw/a.mp3, position: exhaust, kind: idle, pops: [1.0, 4.5]"])
    monkeypatch.setattr(pipeline.audio_io, "decode_kept", lambda *a, **k: noise(4, 0.1))
    monkeypatch.setattr(pipeline.audio_io, "probe", lambda path: {})
    with pytest.raises(pipeline.audio_io.AudioError, match=r"a\.mp3.*4\.5 s.*ends at 4\.0"):
        pipeline.track_clip(man, man.clips[0])


def test_stops_and_pops_go_by_the_idle_of_their_own_recording(tmp_path):
    man = car(tmp_path, ["file: raw/w.mp3, position: exhaust, kind: idle", "file: raw/a.mp3, position: exhaust, kind: idle, trim: [0, 4]",
                         "file: raw/a.mp3, position: exhaust, kind: coast, trim: [4, 8], pops: [6.0]", "file: raw/a.mp3, position: exhaust, kind: shut_off, trim: [8, 9.07]"])
    y = noise(4, 0.02, 5)
    y[2 * SR:2 * SR + 200] += 0.3 * np.sin(np.arange(200) * 2 * np.pi * 1000 / SR)
    clips = [heard(man, 0, noise(4, 0.01, 7), 850.0), heard(man, 1, noise(4, 0.1, 4), 1300.0), heard(man, 2, y, 2500.0), heard(man, 3, stopping(), None)]
    loops = [idle(850, 0.02), idle(1300, 0.05)]
    stop, bang = pipeline.extract_oneshots(man, clips, loops)
    assert stop.idle_rpm == bang.idle_rpm == 1300.0
    assert abs(rms(stop.audio[int(0.12 * SR):int(0.17 * SR)]) - rms(loops[1].audio)) < 1.0
    assert abs(np.abs(bang.audio).max() - 0.15) < 0.05               # half as loud as recorded, like the 1300 loop


def test_a_sample_recorded_where_the_idle_loop_is_derived_leads_to_that(tmp_path):
    man = car(tmp_path, ["file: raw/a.mp3, position: exhaust, kind: idle", "file: raw/b.mp3, position: exterior, kind: shut_off"],
              "derive:\n  - {position: exterior, from: exhaust, method: yard}")
    loops, silence = [idle(850), idle(850, 0.03, "exterior", True)], np.zeros(int(0.2 * SR))
    shot, = pipeline.extract_oneshots(man, [heard(man, 1, np.concatenate([silence, stopping()]), None)], loops)
    pipeline.set_volumes(loops, [shot])
    assert shot.idle_rpm == 850.0 and shot.volume == loops[1].volume
    assert abs(rms(shot.audio[int(0.12 * SR):int(0.17 * SR)]) - rms(loops[1].audio)) < 1.5          # the empty lead-in is gone


def test_samples_without_a_level_reach_derived_positions_and_a_jump_there_is_said(tmp_path):
    man = car(tmp_path, ["file: raw/a.mp3, position: exhaust, kind: cold_start", "file: raw/b.mp3, position: exhaust, kind: pops, pops: [0.5]"])
    loops, notes = [idle(1250), idle(850, 0.05, "interior")], []
    shots = pipeline.extract_oneshots(man, [start_clip(man, 0, 1250.0), heard(man, 1, noise(1, 0.1), None)], loops, moves={"interior": ("exhaust", lambda y: 0.5 * y + 1e-3)}, notes=notes)
    by = {(o.position, o.kind): o for o in shots}
    assert len(by) == 4 and by["interior", "pop"].vs_idle_db is None
    assert abs(np.abs(by["interior", "pop"].audio).max() / np.abs(by["exhaust", "pop"].audio).max() - 1) < 0.02
    assert all(abs(o.audio[0]) < 1e-9 and abs(o.audio[-1]) < 1e-9 for o in shots)
    assert by["interior", "start"].idle_rpm == 850.0 and sum("interior" in n and "pitch will jump" in n for n in notes) == 1


def test_a_lowered_sample_is_played_louder_than_the_loops_not_cut_off_at_full_volume():
    loops = [idle(850), idle(3000)]
    shot = OneShot("exhaust", "start", noise(1, 0.1), "s", vs_idle_db=-12.0, idle_rpm=850.0)
    pipeline.set_volumes(loops, [shot])
    assert abs(20 * np.log10(shot.volume / loops[0].volume) - 12.0) < 1e-6 and max(shot.volume, *(lp.volume for lp in loops)) == 1.0


def test_a_pop_leaves_the_engine_behind_it():
    t = np.arange(SR) / SR
    engine = 0.3 * np.sin(2 * np.pi * 47 * t)
    bang = 0.2 * np.sin(2 * np.pi * 800 * t) * ((t > 0.5) & (t < 0.52))
    a, b = (oneshots.extract_pops(y, SR, [0.5])[0] for y in (bang, bang + engine))
    assert np.abs(a - b).max() < 0.02
