import json
import zipfile

import numpy as np
import pytest
import soundfile as sf

from carsynth import accessory, manifest
from carsynth.cli import main
from carsynth.quality import loudness_db

SR = accessory.SR
BLOWER = "name: Blower\nslug: blower\nrpms: [900, 2000, 4500]\nratio: 2.353\ngear_teeth: 25\nlobes: 4\nloop_seconds: 2.0\n"
TURBINE = "name: Whistle\nslug: whistle\nrpms: [900, 3000]\nratio: 1.615\ngear_teeth: 86\nstep_up: 3.44\nblades: 9\nloop_seconds: 2.0\n"
GEARS = """name: Gears
slug: gears
rpms: [900, 2000, 4500]
loop_seconds: 2.0
rattle_cylinders: [4]
boxes:
  one: {gears: [[40, 12], [24, 17]], final: [39, 10]}
  two: {input: [28, 20], gears: [[33, 15], direct]}
"""


@pytest.fixture(scope="module")
def packs(tmp_path_factory):
    out = {}
    for kind, name, text in (("supercharger", "blower", BLOWER), ("supercharger", "whistle", TURBINE), ("gearbox", "gears", GEARS)):
        d = tmp_path_factory.mktemp(name)
        (d / f"{kind}.yaml").write_text(text)
        assert main([kind, str(d)]) == 0
        out[name] = d / "out", json.loads((d / "out" / f"{kind}.json").read_text())
    return out


def lines(y, hz, count):
    """Per harmonic of hz: (level in dB, how far it stands over the noise in one critical band)."""
    p, step = np.abs(np.fft.rfft(y)) ** 2, SR / len(y)
    f = np.arange(len(p)) * step
    out = []
    for h in range(1, count + 1):
        c, wide = h * hz, 24.7 * (4.37 * h * hz / 1000 + 1)
        tone = p[np.abs(f - c) < 0.02 * c + 6].sum()
        away = np.abs(f / hz - h)
        noise = np.median(p[(away > 0.34) & (away < 0.43)]) / np.log(2) * wide / step
        out.append((10 * np.log10(tone), 10 * np.log10(tone / noise)))
    return np.array(out).T


def test_what_loops_are_made_of_comes_round():
    rng, n = np.random.default_rng(1), 2 * SR
    for turns in (7, 110):
        y = accessory._shaft(n, turns, rng, 6.0)
        assert abs(2 * y[-1] - y[-2] - y[0] - turns) < 1e-7 * turns                     # the next step lands on whole turns
    y = accessory._drift(n, rng, 0.5, 9.0)
    assert abs(2 * y[-1] - y[-2] - y[0]) < 1e-5


def test_every_loop_closes_and_none_is_louder(packs):
    for out, ix in packs.values():
        levels = []
        for l in ix["loops"]:
            y, sr = sf.read(out / l["file"])
            assert sr == SR and abs(y[0] - y[-1]) <= np.abs(np.diff(y)).max() and np.abs(y).max() < 0.9
            if l["load"] != "neutral":
                levels.append(20 * np.log10(np.std(y)))
        assert max(levels) - min(levels) < 0.05
        assert {(l["position"], l["load"]) for l in ix["loops"]} >= {(p, s) for p in ("exterior", "interior") for s in ("on", "off")}
        files = sorted(r["file"] for r in ix["loops"] + ix["oneshots"])
        assert sorted(str(p.relative_to(out)) for p in out.rglob("*.wav")) == files
        assert sorted(n for n in zipfile.ZipFile(next(out.glob("*.zip"))).namelist() if n.endswith(".wav")) == files


def test_the_whine_is_where_the_teeth_put_it(packs):
    for name, order in (("blower", 25 * 2.353), ("whistle", 86 * 1.615), ("gears", 20)):
        out, ix = packs[name]
        for l in ix["loops"]:
            if l["load"] != "on":
                continue
            y, _ = sf.read(out / l["file"])
            p = np.convolve(np.abs(np.fft.rfft(y)) ** 2, np.ones(5), "same")
            near = np.arange(len(p)) * SR / len(y) / (order * l["rpm"] / 60)
            m = (near > 0.98) & (near < 1.02)
            assert abs(np.average(near[m], weights=p[m]) - 1) < 0.009, l["file"]


def test_gears_sound_like_gears_and_not_like_an_organ_pipe(packs):
    """The same figures of twelve recordings of whining gears, tooth rate 300 to 750 Hz: the middle one of the first six harmonics
    stands -3 to 11 dB over the noise around it, the clearest 1 to 19 dB, and 3 to 6 of them are within 20 dB of the loudest."""
    out, ix = packs["gears"]
    for l in [l for l in ix["loops"] if l["load"] == "on" and l["rpm"] < 2300]:
        y, _ = sf.read(out / l["file"])
        level, clear = lines(y, 20 * l["rpm"] / 60, 6)
        assert -3 < np.median(clear) < 11 and 1 < clear.max() < 21, (l["file"], clear)
        assert (level > level.max() - 20).sum() >= 4, (l["file"], level)


@pytest.mark.parametrize("name,order,count", [("gears", 20, 3), ("blower", 25 * 2.353, 2), ("whistle", 86 * 1.615, 1)])
def test_no_harmonic_keeps_its_level_or_pitch(packs, name, order, count):
    out, ix = packs[name]
    l = next(l for l in ix["loops"] if l["load"] == "on" and l["position"] == "exterior" and l["rpm"] > 1900)
    y, _ = sf.read(out / l["file"])
    f, t = np.fft.fftfreq(len(y), 1 / SR), np.arange(len(y)) / SR
    env = []
    for h in range(1, count + 1):
        z = np.fft.ifft(np.fft.fft(y * np.exp(-2j * np.pi * h * order * l["rpm"] / 60 * t)) * (np.abs(f) < 14))
        env.append(20 * np.log10(np.abs(z) + 1e-9))
    assert all(1.5 < np.std(e) < 9 for e in env), [np.std(e) for e in env]
    assert all(abs(np.corrcoef(env[i], env[j])[0, 1]) < 0.75 for i in range(count) for j in range(i))        # each by itself


def test_throttle_and_speed_set_the_volume(packs):
    for out, ix in packs.values():
        for position in ("exterior", "interior"):
            heard = {s: [] for s in ("on", "off")}
            for l in ix["loops"]:
                if l["position"] == position and l["load"] in heard:
                    y, _ = sf.read(out / l["file"])
                    heard[l["load"]].append(loudness_db(y, SR) + 20 * np.log10(l["volume"]))
            assert all(b > a for a, b in zip(heard["on"], heard["on"][1:])), heard
            assert all(2.9 < a - b < 12.5 for a, b in zip(heard["on"], heard["off"])), heard
            assert abs(max(heard["on"]) - (accessory.ENGINE_DBA[position] - (5 if out is packs["blower"][0] and position == "exterior" else 9))) < 0.1


def test_a_gear_table_says_where_every_gear_sounds(packs):
    boxes = packs["gears"][1]["boxes"]
    assert [g["pitch"] for g in boxes["one"]["gears"]] == [12 / 20, 17 / 20] and boxes["one"]["final"] == {"ratio": 3.9, "pitch": 0.5}
    first, fourth = boxes["two"]["gears"]
    assert first["ratio"] == pytest.approx(28 / 20 * 33 / 15, abs=1e-4) and first["pitch"] == pytest.approx(15 * 20 / 28 / 20, abs=1e-4)
    assert fourth == {"gear": 2, "ratio": 1.0, "pitch": None} and boxes["two"]["input_pitch"] == 1.0


def test_lobes_growl_the_overrun_is_thinner_and_the_cabin_darker(packs):
    def loop(name, load, position):
        out, ix = packs[name]
        l = next(l for l in ix["loops"] if (l["load"], l["position"]) == (load, position) and 1800 < l["rpm"] < 3500)
        p = np.abs(np.fft.rfft(sf.read(out / l["file"])[0])) ** 2
        return lambda lo, hi, hz=l["rpm"] / 60: 10 * np.log10(p[(np.arange(len(p)) / 2 > lo * hz) & (np.arange(len(p)) / 2 < hi * hz)].sum())
    growl, third = loop("blower", "on", "exterior"), 3 * 4 * 2.353
    assert growl(third - 0.35, third + 0.35) > 8 + max(growl(third - 1.6, third - 0.9), growl(third + 0.9, third + 1.6))
    for name in ("blower", "whistle"):
        near, cabin = loop(name, "on", "exterior"), loop(name, "on", "interior")
        assert cabin(60, 300) - cabin(5, 30) < near(60, 300) - near(5, 30) - 2
    on, off = loop("gears", "on", "exterior"), loop("gears", "off", "exterior")
    change = [off(20 * h - 1.2, 20 * h + 1.2) - on(20 * h - 1.2, 20 * h + 1.2) for h in range(1, 13)]
    assert np.mean(change[1:6]) < np.mean(change[7:]) - 3, change
    assert on(1414, 2828, 1.0) > on(5657, 11314, 1.0) + 18                      # the housing takes the treble


def test_shifts_strike_and_end(packs):
    out, ix = packs["gears"]
    assert {s["name"] for s in ix["oneshots"]} == {f"shift_{d}{v}" for d in ("up", "down") for v in (1, 2, 3)}
    for s in ix["oneshots"] + packs["blower"][1]["oneshots"]:
        y, _ = sf.read((out if "shift" in s["name"] else packs["blower"][0]) / s["file"])
        assert 0.85 < np.abs(y).max() < 0.9 and np.abs(y[-480:]).max() < 0.01 and abs(y[0]) < 0.02 and 0.01 < s["volume"] <= 1
    a, b = (sf.read(out / f"oneshots/interior/gears_interior_shift_up{v}.wav")[0] for v in (1, 2))
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.7


def test_a_shift_rings_like_a_case_and_not_like_a_bell(packs):
    """Unevenness of the ring's spectrum: 2 for noise and for four recorded shifts, 6 when single partials stand apart."""
    out, ix = packs["gears"]
    for s in ix["oneshots"]:
        y, _ = sf.read(out / s["file"])
        hit = int(np.argmax(np.add.reduceat(np.diff(y, prepend=0) ** 2, np.arange(0, len(y), 48)))) * 48
        ring = y[hit + 1440:hit + 5280]
        p = np.abs(np.fft.rfft(ring * np.hanning(len(ring)))) ** 2
        k = int(500 * len(ring) / SR)
        p, f = p / np.convolve(p, np.ones(k) / k, "same"), np.arange(len(p)) * SR / len(ring)
        p = p[(f > 1000) & (f < 8000)]
        assert np.mean(p ** 2) / np.mean(p) ** 2 < 3, s["file"]


def test_shutting_the_throttle_quietens_the_whine_too(packs):
    for name, order in (("blower", 25 * 2.353), ("whistle", 86 * 1.615)):
        out, ix = packs[name]
        for position in ("exterior", "interior"):
            heard = {}
            for l in [l for l in ix["loops"] if l["position"] == position]:
                p = np.abs(np.fft.rfft(sf.read(out / l["file"])[0])) ** 2
                near = np.arange(len(p)) * SR / 2 / len(p) / (order * l["rpm"] / 60)
                heard.setdefault(l["load"], []).append(10 * np.log10(p[(near > 0.97) & (near < 1.03)].sum()) + 20 * np.log10(l["volume"]))
            assert np.mean(heard["on"]) > np.mean(heard["off"]) + 0.5, (name, position, heard)


def test_the_blades_whistle_on_when_the_gears_are_out_of_hearing(tmp_path):
    levels = []
    for blades in (0, 9):
        s = accessory.Supercharger("w", "w", (3000, 7000), 1.615, 86, step_up=3.44, blades=blades, loop_seconds=2.0)
        sounds, rpm = accessory.blower_loop(s, 7000, "on", 1)
        p = np.abs(np.fft.rfft(sounds["interior"])) ** 2
        near = np.arange(len(p)) / 2 / (9 * 1.615 * 3.44 * rpm / 60)
        levels.append(10 * np.log10(p[(near > 0.99) & (near < 1.01)].sum()))
    assert levels[1] > levels[0] + 10, levels


def test_the_rattle_beats_with_the_engine_but_loosely(packs):
    """The firing rate is the strongest beat of the 2 to 4 kHz clatter, no deeper than in idling engines: a hammer that never misses reads over 0.4."""
    out, ix = packs["gears"]
    for l in [l for l in ix["loops"] if l["load"] == "neutral"]:
        y, _ = sf.read(out / l["file"])
        f = np.fft.rfftfreq(len(y), 1 / SR)
        clatter = np.fft.irfft(np.fft.rfft(y) * ((f > 2000) & (f < 4000)), len(y))
        beat = np.abs(np.fft.rfft(np.add.reduceat(np.abs(clatter), np.arange(0, len(y), 48))))
        fire = round(l["rpm"] / 120 * l["cylinders"] * len(y) / SR)
        assert abs(l["rpm"] - 850) < 60 and np.argmax(beat[fire // 2 + 1:fire * 3 // 2]) == fire - fire // 2 - 1
        assert 0.1 < 2 * beat[fire] / beat[0] < 0.4, l["file"]
        assert loudness_db(y, SR) + 20 * np.log10(l["volume"]) > -58


def test_the_same_file_gives_the_same_sound_and_a_new_slug_leaves_nothing_behind(tmp_path):
    took = []
    for slug in ("blower", "blower", "other"):
        (tmp_path / "supercharger.yaml").write_text(BLOWER.replace("[900, 2000, 4500]", "[900]").replace("slug: blower", f"slug: {slug}"))
        accessory.build_supercharger(tmp_path)
        took.append({p.name: p.read_bytes() for p in (tmp_path / "out").rglob("*.wav")})
    assert took[0] == took[1] and all("other" in name for name in took[2])


@pytest.mark.parametrize("kind,text,why", [
    ("supercharger", BLOWER + "bladez: 7\n", "unknown"), ("supercharger", BLOWER.replace("ratio: 2.353\n", ""), "missing"),
    ("supercharger", BLOWER.replace("gear_teeth: 25", "gear_teeth: 25.5"), "whole numbers"), ("supercharger", BLOWER.replace("[900, 2000, 4500]", "[2000, 900]"), "rise"),
    ("supercharger", BLOWER.replace("slug: blower", "slug: a/b"), "slug"), ("supercharger", TURBINE + "whine: 0\nair: 0\ngrowl: 0\n", "is needed"),
    ("gearbox", GEARS.replace("[40, 12]", "[40]"), "a pair is"), ("gearbox", GEARS.replace("input: [28, 20], ", ""), "direct"),
    ("gearbox", GEARS + "wear: 9\n", "wear"), ("gearbox", GEARS.replace("[4]", "[4, 4]"), "each once"), ("gearbox", GEARS.split("boxes")[0] + "boxes: {}\n", "at least one"),
    ("gearbox", GEARS.replace("{gears: [[40, 12], [24, 17]], final: [39, 10]}", "[[40, 12]]"), "needs gears")])
def test_mistakes_are_named(tmp_path, kind, text, why):
    (tmp_path / f"{kind}.yaml").write_text(text)
    with pytest.raises(manifest.ManifestError, match=why):
        getattr(accessory, f"load_{kind}")(tmp_path)


def test_what_cannot_become_a_pack_leaves_the_old_one_alone(tmp_path):
    one, two = tmp_path / "supercharger.yaml", tmp_path / "gearbox.yaml"
    one.write_text(BLOWER.replace("[900, 2000, 4500]", "[200, 900]").replace("loop_seconds: 2.0", "loop_seconds: 1.0"))       # low revs, short loops
    accessory.build_supercharger(tmp_path)
    before = {p: p.read_bytes() for p in (tmp_path / "out").rglob("*") if p.is_file()}
    one.write_text(BLOWER.replace("[900, 2000, 4500]", "[1003, 1004]"))
    with pytest.raises(manifest.ManifestError, match="twice"):
        accessory.build_supercharger(tmp_path)
    one.write_text(TURBINE.replace("[900, 3000]", "[900, 9000]") + "growl: 0\nair: 0\n")
    with pytest.raises(manifest.ManifestError, match="audible"):
        accessory.build_supercharger(tmp_path)
    two.write_text(GEARS.replace("[900, 2000, 4500]", "[900]"))
    with pytest.raises(manifest.ManifestError, match="another pack"):
        accessory.build_gearbox(tmp_path)
    assert before == {p: p.read_bytes() for p in (tmp_path / "out").rglob("*") if p.is_file()}
