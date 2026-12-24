import dataclasses
import json

import numpy as np
import pytest
import soundfile as sf
from scipy import ndimage, signal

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


def cycles(y, rpm):
    per = 120.0 / rpm * virtual.SR
    return np.array([np.interp(np.arange(2048) / 2048 * per + i * per, np.arange(len(y)), y) for i in range(int(len(y) // per))]), per


def repeats_db(y, rpm, lo, hi):
    """Energy that comes back every engine cycle over energy that does not, between two frequencies."""
    x, per = cycles(y, rpm)
    s = np.fft.rfft(x, axis=1)
    f = np.arange(s.shape[1]) / per * virtual.SR
    m, rest = (f >= lo) & (f < hi), s.var(0) * len(x) / (len(x) - 1)
    return 10 * np.log10(np.maximum(np.abs(s.mean(0)) ** 2 - rest / len(x), 0)[m].sum() / rest[m].sum())


@pytest.mark.parametrize("rpm, load", [(800, 0.09), (2000, 1.0), (2000, 0.0), (5000, 1.0), (5000, 0.0)])
def test_no_two_cycles_are_alike_and_none_is_a_stranger(tmp_path, rpm, load):
    """Real exhaust recordings: 2 to 15 dB, -11 to +5 dB, -13 to -5 dB and a likeness of 0.4 to 0.96. An engine that repeats
    better than that is heard as a synthesizer, one that repeats worse as wind."""
    y = virtual.steady(engine(tmp_path), rpm, load, "exhaust", 3, 5.0)
    assert 1 < repeats_db(y, rpm, 40, 150) < 18
    assert -13 < repeats_db(y, rpm, 500, 1500) < 5
    assert -20 < repeats_db(y, rpm, 1500, 4000) < 0
    x, _ = cycles(y, rpm)
    assert 0.4 < np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(x, x[1:])]) < 0.97


def colour(y):
    """Sixth octaves against the octave around them, 300 Hz to 5 kHz."""
    p, f = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2, np.fft.rfftfreq(len(y), 1 / virtual.SR)
    mean = lambda c, w: p[(f > c * 2 ** (-w / 2)) & (f < c * 2 ** (w / 2))].mean()
    return [10 * np.log10(mean(c, 1 / 6) / mean(c, 1.0)) for c in 300 * 2.0 ** (np.arange(25) / 6)]


@pytest.mark.parametrize("position, seed", [("exhaust", 1), ("exterior", 1), ("exhaust", 8)])
def test_no_tone_colour_stands_still_while_the_revs_move(tmp_path, position, seed):
    e = dataclasses.replace(engine(tmp_path), seed=seed)
    got = np.array([colour(virtual.steady(e, r, 1.0, position, i, 3.0)) for i, r in enumerate((1600.0, 2150.0, 2750.0, 3400.0, 4100.0, 4900.0, 5800.0, 6700.0))])
    assert got.min(0).max() < 2.0 and got.max(0).min() > -4.0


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
    end = y[-int(1.1 * sr):-int(0.6 * sr)]
    assert abs(20 * np.log10(np.std(end) / np.std(idle.audio)) - shot["level_vs_idle_db"]) < 1.5 and shot["level_vs_idle_db"] < 0.05


def test_the_starter_hands_over_to_the_engine_without_a_hole(tmp_path):
    y, curve = virtual.cold_start(engine(tmp_path))
    h = virtual.SR // 50
    db = lambda v: 20 * np.log10(np.std(v) + 1e-12)
    settled = db(y[-3 * virtual.SR:])
    k = int(curve[0][0] * virtual.SR)
    assert min(db(y[i:i + h]) for i in range(k, k + 20 * h, h)) > settled - 15.0          # from the catch on; a starter is quieter


def test_the_starter_growls_beneath_the_engine_and_is_no_tone(tmp_path):
    for seed in (1, 2, 3):
        y, curve = virtual.cold_start(dataclasses.replace(engine(tmp_path), seed=seed))
        fires = int(curve[0][0] * virtual.SR)
        crank, caught, idle = y[int(0.7 * virtual.SR):fires - 2400], y[fires:fires + virtual.SR // 2], y[-3 * virtual.SR:]
        assert np.std(crank) < 0.35 * np.std(idle) and np.std(caught) > 1.3 * np.std(idle)
        treble = [np.std(signal.sosfiltfilt(signal.butter(3, [1000, 4000], "band", fs=virtual.SR, output="sos"), x)) for x in (crank, caught)]
        assert 20 * np.log10(treble[1] / treble[0]) > -2.0                                      # hiss comes with the fire, 3 to 6 dB in a real Impreza
        f, p = signal.welch(crank, virtual.SR, nperseg=8192)
        band = (f > 250) & (f < 4000)
        assert (10 * np.log10(p / ndimage.median_filter(p, 61)))[band].max() < 17.0            # four sines stood 21 dB and more above it


def test_the_starter_heaves_against_each_compression(tmp_path):
    """Its whine swells and falls with the load: 7 to 11 dB in recordings, 3 dB is an even hiss."""
    y, curve = virtual.cold_start(engine(tmp_path))
    z = signal.sosfiltfilt(signal.butter(3, [1000, 4000], "band", fs=virtual.SR, output="sos"), y)[int(0.7 * virtual.SR):int((curve[0][0] - 0.05) * virtual.SR)]
    level = 10 * np.log10(np.convolve(z ** 2, np.ones(1920) / 1920, "valid"))
    assert 6 < np.percentile(level, 95) - np.percentile(level, 5) < 16


def loudest_moments(y, rpm):
    """How far the loudest 5 ms of each cycle stand over the median, dB(A), and the peaks of 2 to 8 kHz over the usual one."""
    f = np.fft.rfftfreq(len(y), 1 / virtual.SR)
    f[0] = 1e-3
    a = 12194 ** 2 * f ** 4 / ((f ** 2 + 20.6 ** 2) * np.sqrt((f ** 2 + 107.7 ** 2) * (f ** 2 + 737.9 ** 2)) * (f ** 2 + 12194 ** 2))
    level = lambda x, w: 10 * np.log10(np.convolve(x ** 2, np.ones(w) / w, "same") + 1e-18)
    n = int(120 / rpm * virtual.SR)
    knock = level(np.fft.irfft(np.fft.rfft(y) * a, len(y)), 240)
    top = level(signal.sosfiltfilt(signal.butter(3, [2000, 8000], "band", fs=virtual.SR, output="sos"), y), 48)
    peaks = lambda x, n: x[:len(x) // n * n].reshape(-1, n).max(1)
    tick = peaks(top, max(n // 4, 48))
    return np.median(peaks(knock, n)) - np.median(knock), np.percentile(tick, 99) - np.median(tick)


@pytest.mark.parametrize("rpm, load, knock", [(800, 0.09, 10), (1500, 1.0, 9), (3000, 1.0, 7), (6500, 1.0, 4), (7000, 1.0, 4)])
def test_no_pulse_knocks_and_nothing_crackles(tmp_path, rpm, load, knock):
    """Real idles knock 5 to 10 dB over their bed, and a real exhaust's sharpest ticks stand 4 to 12 dB out."""
    got = loudest_moments(virtual.steady(engine(tmp_path), rpm, load, "exhaust", 3, 5.0), rpm)
    assert got[0] < knock and got[1] < 8


OTHERS = [("single", 7000, [1], 1), ("v2", 5500, [1, 2], 2), ("i6", 7000, [1, 5, 3, 6, 2, 4], 2),
          ("v12", 8500, [1, 12, 5, 8, 3, 10, 6, 7, 2, 11, 4, 9], 2)]


@pytest.mark.parametrize("layout, top, order, outlets", OTHERS)
def test_gas_noise_keeps_its_share_whatever_the_number_of_cylinders(layout, top, order, outlets):
    """Neither wind (many cylinders) nor a buzzer (one)."""
    e = virtual.VirtualEngine(name="x", slug="x", layout=layout, idle_rpm=900, redline_rpm=top, firing_order=tuple(order), outlets=outlets,
                              header_m={c: 0.5 + 0.05 * i for i, c in enumerate(order)}, **({"firing_deg": (0, 315)} if layout == "v2" else {}))
    x, _ = cycles(virtual.steady(e, float(top), 1.0, "exhaust", 3, 4.0), top)
    assert 0.4 < np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(x, x[1:])]) < 0.95


@pytest.mark.parametrize("layout, order, deg, seed", [("single", (1,), (), 1), ("single", (1,), (), 2), ("i2", (1, 2), (0, 180), 2)])
def test_engines_with_long_silent_gaps_start_too(layout, order, deg, seed):
    e = virtual.VirtualEngine(name="x", slug="x", layout=layout, idle_rpm=1100, redline_rpm=7000, firing_order=order, firing_deg=deg, outlets=1,
                              header_m={c: 0.8 for c in order}, exhaust_m=1.0, seed=seed)
    y, curve = virtual.cold_start(e)
    assert np.isfinite(y).all() and np.std(y[-virtual.SR:]) > 0 and max(r for _, r in curve) > 1200


def test_an_open_pipe_is_brighter_than_a_muffled_one(tmp_path):
    v8 = virtual.VirtualEngine(name="x", slug="x", layout="v8_cross", idle_rpm=700, redline_rpm=6500, firing_order=(1, 8, 4, 3, 6, 5, 7, 2),
                               header_m={1: .6, 3: .62, 5: .65, 7: .7, 2: 1., 4: 1.02, 6: 1.05, 8: 1.1})
    for rpm, load in ((700.0, 0.09), (4500.0, 1.0)):
        share = []
        for m in (0.0, 0.8):
            y = virtual.steady(dataclasses.replace(v8, muffler=m), rpm, load, "exhaust", 3, 4.0)
            p, f = np.abs(np.fft.rfft(y)) ** 2, np.fft.rfftfreq(len(y), 1 / virtual.SR)
            share.append(10 * np.log10(p[(f > 1000) & (f < 8000)].sum() / p[f > 25].sum()))
        assert share[0] > share[1] + 5.0


def test_an_idling_engine_drifts_and_does_not_crackle(tmp_path):
    y, n = virtual.steady(engine(tmp_path), 800.0, 0.09, "exhaust", 3, 12.0), int(virtual.SR * 120 / 800)
    low, high = (signal.sosfiltfilt(signal.butter(3, b, "band", fs=virtual.SR, output="sos"), y) for b in ((150, 600), (600, 2000)))
    cycles = low[:len(low) // n * n].reshape(-1, n)
    cycles = cycles / np.linalg.norm(cycles, axis=1, keepdims=True)
    alike = [np.mean(np.sum(cycles[k:] * cycles[:-k], axis=1)) for k in (1, 8)]
    assert 0.8 < alike[0] < 0.98 and alike[1] < alike[0] - 0.015                                # neighbours are alike, distant cycles less so
    level = np.sqrt(np.maximum(signal.sosfiltfilt(signal.butter(2, 200, fs=virtual.SR, output="sos"), high ** 2), 0))
    assert level.max() < 10 ** (16 / 20) * np.median(level)                                     # no pop far above the bed: real idles 10 to 19 dB


@pytest.mark.parametrize("old, new, why", [("4: 1.05", "5: 1.05", "every cylinder"), ("rpms: [3000]", "rpms: [300]", "between idle and redline"),
                                           ("turbo: true", "trubo: true", "unknown"), ("slug: flat\n", "", "needs"),
                                           ("seconds: 4.0", "positions: [roof]", "positions can be"),
                                           ("seconds: 4.0", "positions: [exhaust, exhaust]", "each once"),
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
    for s in ix["oneshots"]:
        y, _ = sf.read(tmp_path / "out" / s["file"])
        p = np.abs(np.fft.rfft(y)) ** 2
        assert 0.85 < np.abs(y).max() < 0.9 and np.abs(y[-480:]).max() < 0.01
        assert p.max() < 0.05 * p.sum()                       # air, not a tone


def test_a_turbo_with_a_silent_speed_is_refused_and_keeps_the_old_files(tmp_path):
    (tmp_path / "turbo.yaml").write_text(SPOOL + "seed: 1.0\n")
    kept = turbo.build(tmp_path)
    (tmp_path / "turbo.yaml").write_text(SPOOL + "blades: 12\nwhine: 0\nair: 0\n")
    with pytest.raises(manifest.ManifestError, match="nothing audible"):
        turbo.build(tmp_path)
    assert kept.exists()


def test_mistakes_in_turbo_yaml_are_named(tmp_path):
    for bad, why in ((SPOOL.replace("[40, 100, 160]", "[40, 200]"), "max_krpm"), (SPOOL + "bladez: 7\n", "unknown"),
                     (SPOOL.replace("[40, 100, 160]", "[40.2, 40.4]"), "same thousand"), (SPOOL.replace("[40, 100, 160]", "40"), "list of numbers")):
        (tmp_path / "turbo.yaml").write_text(bad)
        with pytest.raises(manifest.ManifestError, match=why):
            turbo.load(tmp_path)


def test_a_v8_runs_at_its_rpm_and_its_name_survives(tmp_path):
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
            assert np.all(pipeline.track_clip(man, c).rpm == 3000)
            y, _ = sf.read(tmp_path / c.file)
            assert max(range(2940, 3061, 10), key=lambda r: repeats_db(y, r, 40, 1000)) == 3000


def test_an_exact_clip_is_taken_at_its_word(tmp_path):
    engine(tmp_path)
    virtual.simulate(tmp_path)
    text = (tmp_path / "car.yaml").read_text()
    man = manifest.load(tmp_path)
    start = next(c for c in man.clips if c.kind == "cold_start")
    t = pipeline.track_clip(man, start)
    k = np.argmax(np.isfinite(t.rpm))
    at, value = np.array(start.anchors).T
    assert np.nanmax(np.abs(t.rpm - np.interp(t.times, at, value))) < 1 and np.ptp(value) > 300
    assert abs(t.times[k] - start.anchors[0][0]) < 0.02 and np.isfinite(t.rpm[k:-20]).all() and not t.doubts and not t.warnings
    for bad in ("exact: true, guide: true", "exact: 1"):
        (tmp_path / "car.yaml").write_text(text.replace("exact: true", bad, 1))
        with pytest.raises(manifest.ManifestError, match="exact"):
            manifest.load(tmp_path)
    (tmp_path / "car.yaml").write_text(text.replace("[[0, 800], [4.0, 800]]", "[[0, 800]]", 1))
    with pytest.raises(manifest.ManifestError, match="two or more anchors"):
        manifest.load(tmp_path)


def test_exact_anchors_step_as_written_and_a_mistyped_time_is_doubted(tmp_path):
    from dataclasses import replace

    engine(tmp_path)
    virtual.simulate(tmp_path)
    man = manifest.load(tmp_path)
    clip, idle = (next(c for c in man.clips if c.kind == k) for k in ("pull", "idle"))
    step = pipeline.track_clip(man, replace(clip, anchors=((0, 4000), (2, 4000), (2, 3000), (4, 3000))))
    assert np.allclose(step.rpm[step.times < 1.95], 4000) and np.allclose(step.rpm[step.times > 2.05], 3000) and not step.doubts
    late = pipeline.track_clip(man, replace(clip, anchors=((0, 2000), (40, 4000))))
    assert len(late.doubts) == 1 and "[40, 4000]" in late.doubts[0]
    cold = pipeline.track_clip(man, replace(idle, anchors=((0, 1300), (4, 1300)), notes="cold"))
    assert not cold.doubts and pipeline._idle_values(man, [cold], own=True) == [1300.0]


def test_a_build_never_leaves_an_older_pack_behind(tmp_path):
    import zipfile

    from carsynth import cli

    engine(tmp_path)
    virtual.simulate(tmp_path)
    pack = tmp_path / "out" / "flat_loops.zip"
    assert cli.main(["build", str(tmp_path)]) == 0 and not pack.exists()
    with zipfile.ZipFile(pack, "w") as z:
        z.writestr("loops/old.wav", b"old")
    assert cli.main(["build", str(tmp_path)]) == 0
    with zipfile.ZipFile(pack) as z:
        names = z.namelist()
        assert "loops/old.wav" not in names and "loops.json" in names
        assert all(z.read(n) == (tmp_path / "out" / n).read_bytes() for n in names)
