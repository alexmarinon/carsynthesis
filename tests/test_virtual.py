import json

import numpy as np
import pytest
import soundfile as sf

from carsynth import manifest, pipeline, turbo, virtual

STI = """
name: Flat four
slug: flat
layout: boxer4
idle_rpm: 800
redline_rpm: 7000
firing_order: [1, 3, 2, 4]
header_m: {1: 0.35, 3: 0.45, 2: 0.95, 4: 1.05}
turbo: true
rpms: [3000]
seconds: 4.0
"""
SPOOL = "name: T\nslug: t\nmax_krpm: 160\nkrpm: [40, 100, 160]\nloop_seconds: 1.5\n"


def engine(tmp_path, text=STI):
    (tmp_path / "virtual.yaml").write_text(text)
    return virtual.load(tmp_path)


def order_db(y, rpm, order):
    f = np.fft.rfftfreq(len(y), 1 / virtual.SR)
    p = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
    hz = order * rpm / 60
    return 10 * np.log10(p[np.abs(f - hz) < 2.0].sum())


def test_the_firing_rate_is_exact_and_the_same_input_gives_the_same_sound(tmp_path):
    e = engine(tmp_path)
    y = virtual.steady(e, 3000.0, 1.0, "exhaust", 1, 4.0)
    p, f = np.abs(np.fft.rfft(y)), np.fft.rfftfreq(len(y), 1 / virtual.SR)
    near = (f > 90) & (f < 110)
    assert abs(f[near][np.argmax(p[near])] - 100.0) < 0.5
    assert np.array_equal(y, virtual.steady(e, 3000.0, 1.0, "exhaust", 1, 4.0))


def test_unequal_headers_make_the_rumble(tmp_path):
    from dataclasses import replace

    e = engine(tmp_path)
    even = replace(e, header_m={c: 0.5 for c in e.firing_order})
    for order in (1.5, 2.5):
        got = [order_db(y, 2500.0, order) - order_db(y, 2500.0, 2.0) for y in
               (virtual.steady(x, 2500.0, 1.0, "exhaust", 1, 4.0) for x in (e, even))]
        assert got[0] > got[1] + 8.0


def test_simulate_writes_a_car_the_pipeline_builds(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "log", lambda *_: None)
    engine(tmp_path)
    virtual.simulate(tmp_path)
    man = manifest.load(tmp_path)
    assert {c.kind for c in man.clips} == {"idle", "pull", "coast", "cold_start"}
    res = pipeline.build(man, tmp_path / "out")
    have = {(lp.position, lp.load) for lp in res["loops"] if round(lp.rpm) == 3000}
    assert have == {(p, ld) for p in ("exhaust", "interior") for ld in ("on", "off")}
    assert any(lp.load == "any" and abs(lp.rpm - 800) < 16 for lp in res["loops"])
    shot = json.loads((tmp_path / "out" / "loops.json").read_text())["oneshots"][0]
    y, sr = sf.read(tmp_path / "out" / shot["file"])
    idle = next(lp for lp in res["loops"] if lp.load == "any" and lp.position == "exhaust")
    end = y[-int(1.6 * sr):-int(0.6 * sr)]
    assert abs(20 * np.log10(np.std(end) / np.std(idle.audio)) - shot["level_vs_idle_db"]) < 0.5 and shot["level_vs_idle_db"] < 0.05


def test_the_starter_hands_over_to_the_engine_without_a_hole(tmp_path):
    y, fire, _ = virtual.cold_start(engine(tmp_path))
    h = virtual.SR // 50
    db = lambda v: 20 * np.log10(np.std(v) + 1e-12)
    settled = db(y[-3 * virtual.SR:])
    k = int(fire * virtual.SR)
    assert min(db(y[i:i + h]) for i in range(k - 10 * h, k + 20 * h, h)) > settled - 15.0


@pytest.mark.parametrize("old, new, why", [("4: 1.05", "5: 1.05", "every cylinder"), ("rpms: [3000]", "rpms: [300]", "between idle and redline"),
                                           ("turbo: true", "trubo: true", "unknown"), ("slug: flat\n", "", "needs"),
                                           ("seconds: 4.0", "positions: [roof]", "positions can be"),
                                           ("layout: boxer4", "layout: rotary2", "rotary"), ("rpms: [3000]", "rpms: 3000", "list of numbers"),
                                           ("rpms: [3000]", "rpms: [3000, 3000]", "twice"), ("slug: flat", "slug: a/b", "slug"),
                                           ("idle_rpm: 800", "idle_rpm: abc", "number"), ("name: Flat four", "name: [a", "not valid YAML")])
def test_mistakes_in_virtual_yaml_are_named(tmp_path, old, new, why):
    with pytest.raises(manifest.ManifestError, match=why):
        engine(tmp_path, STI.replace(old, new))


def test_spool_loops_hold_whole_turns_and_close(tmp_path):
    (tmp_path / "turbo.yaml").write_text(SPOOL)
    turbo.build(tmp_path)
    ix = json.loads((tmp_path / "out" / "turbo.json").read_text())
    assert [round(l["shaft_rpm"] / 1000) for l in ix["loops"]] == [40, 100, 160] and ix["loops"][-1]["natural_db"] == 0
    levels = []
    for l in ix["loops"]:
        y, sr = sf.read(tmp_path / "out" / l["file"])
        turns = l["shaft_rpm"] / 60 * len(y) / sr
        assert abs(turns - round(turns)) < 1e-3
        p = np.abs(np.fft.rfft(y))
        lo, hi = int(0.8 * turns), int(1.2 * turns)
        assert abs(lo + np.argmax(p[lo:hi]) - turns) < 0.01 * turns
        assert abs(y[0] - y[-1]) <= np.abs(np.diff(y)).max() and np.abs(y).max() < 0.9
        levels.append(np.std(y))
    assert max(levels) / min(levels) < 1.01
    assert {s["name"] for s in ix["oneshots"]} == {"blow_off", "flutter"}


def test_mistakes_in_turbo_yaml_are_named(tmp_path):
    for bad, why in ((SPOOL.replace("[40, 100, 160]", "[40, 200]"), "max_krpm"), (SPOOL + "bladez: 7\n", "unknown"),
                     (SPOOL.replace("[40, 100, 160]", "[40.2, 40.4]"), "same thousand"), (SPOOL.replace("[40, 100, 160]", "40"), "list of numbers")):
        (tmp_path / "turbo.yaml").write_text(bad)
        with pytest.raises(manifest.ManifestError, match=why):
            turbo.load(tmp_path)


def test_a_v8_is_followed_and_its_name_survives(tmp_path):
    text = ("name: \"Mustang: 5.0 #22\"\nslug: \"0123\"\nlayout: v8_cross\nidle_rpm: 700\nredline_rpm: 6500\nfiring_order: [1, 8, 4, 3, 6, 5, 7, 2]\n"
            "header_m: {1: 0.7, 2: 0.75, 3: 0.8, 4: 0.9, 5: 0.7, 6: 0.8, 7: 0.85, 8: 0.9}\nrpms: [3000]\nseconds: 3.0\npositions: [exterior]\n")
    engine(tmp_path, text)
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "sim_exhaust_on_9000.flac").write_bytes(b"old")
    (tmp_path / "raw" / "mine.flac").write_bytes(b"kept")
    virtual.simulate(tmp_path)
    man = manifest.load(tmp_path)
    assert (man.name, man.slug) == ("Mustang: 5.0 #22", "0123") and {c.position for c in man.clips} == {"exterior"}
    assert not (tmp_path / "raw" / "sim_exhaust_on_9000.flac").exists() and (tmp_path / "raw" / "mine.flac").exists()
    for c in man.clips:
        if c.kind in ("pull", "coast"):
            t = pipeline.track_clip(man, c)
            assert np.mean(np.isfinite(t.rpm)) > 0.9 and abs(np.nanmedian(t.rpm) / 3000 - 1) < 0.01
