import base64
import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from carsynth import diesel, preview, quality
from carsynth.manifest import ManifestError

SR = diesel.SR
SIX = """
name: Straight six
slug: six
idle_rpm: 680
governed_rpm: 4400
firing_order: [1, 4, 2, 6, 3, 5]
header_m: {1: 0.40, 2: 0.28, 3: 0.14, 4: 0.12, 5: 0.24, 6: 0.36}
rpms: [1200, 2200, 4000]
loop_seconds: 1.5
"""
FOUR = "name: Four\nslug: four\nidle_rpm: 800\ngoverned_rpm: 4800\nfiring_order: [1, 3, 4, 2]\nheader_m: {1: 0.3, 2: 0.2, 3: 0.2, 4: 0.3}\nrpms: [1500, 2500, 4500]\ndisplacement_l: 2.0\ntorque_nm: 200\ninertia: 0.25\n"
THREE = "name: Three\nslug: three\nidle_rpm: 850\ngoverned_rpm: 4500\nfiring_order: [1, 3, 2]\nheader_m: {1: 0.3, 2: 0.2, 3: 0.3}\nrpms: [1500, 2500, 4300]\ndisplacement_l: 1.4\ntorque_nm: 180\ninertia: 0.2\n"
FIVE = "name: Five\nslug: five\nidle_rpm: 750\ngoverned_rpm: 4500\nfiring_order: [1, 2, 4, 5, 3]\nheader_m: {1: 0.4, 2: 0.3, 3: 0.2, 4: 0.3, 5: 0.4}\nrpms: [1300, 2500, 4300]\ndisplacement_l: 2.7\ntorque_nm: 340\ninertia: 0.4\ncompression: 25\n"
V8 = """
name: V8
slug: v8
idle_rpm: 600
governed_rpm: 4200
firing_order: [1, 2, 7, 3, 4, 5, 6, 8]
header_m: {1: 0.3, 2: 0.6, 3: 0.3, 4: 0.6, 5: 0.3, 6: 0.6, 7: 0.3, 8: 0.6}
rpms: [1000, 2000, 4000]
displacement_l: 4.5
torque_nm: 650
inertia: 0.7
"""


def engine(tmp_path, text=SIX):
    (tmp_path / "diesel.yaml").write_text(text)
    return diesel.load(tmp_path)


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    folder = tmp_path_factory.mktemp("six")
    (folder / "diesel.yaml").write_text(SIX)
    zips = diesel.build(folder)
    return folder / "out", json.loads((folder / "out" / "pack.json").read_text()), zips


def sound(out, row):
    y, sr = sf.read(out / row["file"])
    assert sr == SR
    return y * row["volume"]


def test_the_stems_added_up_are_the_mix(pack):
    out, info, _ = pack
    for row in info["loops"] + info["oneshots"]:
        for position, mix in row["mixes"].items():
            place = info["positions"][position]
            y = sound(out, mix)
            total = sum(place["gain"][s] * sound(out, r) for s, r in row["stems"][place["stems"]].items())
            assert np.abs(total - y).max() < 1e-4 * np.abs(y).max()


def test_every_loop_closes_and_runs_at_its_rpm(pack):
    out, info, _ = pack
    assert [r["name"] for r in info["loops"]] == ["idle", "idle_cold", "on_01200", "on_02200", "on_04000", "off_01200", "off_02200", "off_04000"]
    for row in info["loops"]:
        assert row["samples"] == pytest.approx(row["cycles"] * 120 / row["rpm"] * SR, abs=0.6)
        for r in [*row["mixes"].values(), *row["stems"]["outside"].values(), *row["stems"]["cabin"].values()]:
            y = sound(out, r)
            assert len(y) == row["samples"] and 0 < r["volume"] <= 1
            seam = quality.seam_metrics(y, SR)
            assert max(seam["seam_flux_ratio"], seam["seam_jump_ratio"]) < quality.SEAM_WARN
        assert abs(quality.measured_rpm(sound(out, row["mixes"]["exhaust"]), SR, row["rpm"]) / row["rpm"] - 1) < (0.006 if "idle" in row["name"] else 0.0025)      # an idle hunts
    want = {r["name"]: r["rpm"] for r in info["loops"]}
    assert abs(want["idle"] / 680 - 1) < 1e-3 and abs(want["on_02200"] / 2200 - 1) < 1e-3


def test_the_volumes_rise_with_the_revs_and_fall_with_the_foot(pack):
    out, info, _ = pack
    loud = {r["name"]: quality.loudness_db(sound(out, r["mixes"]["exterior"]), SR) for r in info["loops"]}
    assert loud["idle"] < loud["on_01200"] < loud["on_02200"] < loud["on_04000"] == pytest.approx(diesel.ENGINE_DBA["outside"], abs=0.1)
    for rpm in ("01200", "02200", "04000"):
        assert 3 < loud[f"on_{rpm}"] - loud[f"off_{rpm}"] < 16
        assert rpm < "01500" or loud[f"off_{rpm}"] > loud["idle"] - 0.5                # a coasting engine is no quieter than its idle: recorded +2 to +14 dB


def test_the_pack_holds_what_its_list_says(pack):
    out, info, zips = pack
    listed = {r["file"] for row in info["loops"] + info["oneshots"] for r in [*row["mixes"].values(), *(x for v in row["stems"].values() for x in v.values())]}
    listed |= {r["file"] for t in info["turbo"] for r in t["stems"].values()}
    inside = [n for z in zips for n in zipfile.ZipFile(z).namelist() if n.endswith(".wav")]
    assert len(listed) == sum(len(row["mixes"]) + sum(len(v) for v in row["stems"].values()) for row in info["loops"] + info["oneshots"]) + 2 * len(info["turbo"])
    assert sorted(set(inside)) == sorted(listed) == sorted(str(p.relative_to(out)) for p in out.rglob("*.wav"))
    assert [t["krpm"] for t in info["turbo"]] == sorted(t["krpm"] for t in info["turbo"])
    assert {s["name"] for s in info["oneshots"]} == set(diesel.STORIES) | {"gear_change1", "gear_change2", "gear_change3"}
    assert info["simulated"] is True


def test_a_one_shot_meets_the_idle_loop(pack):
    out, info, _ = pack
    idle = {r["name"]: r for r in info["loops"]}
    for shot in info["oneshots"]:
        if shot["name"].startswith("gear"):
            assert list(shot["stems"]["cabin"]) == ["driveline"]
            continue
        for position in diesel.MIXES:
            y = sound(out, shot["mixes"][position])
            still = sound(out, idle["idle_cold" if shot["name"] == "start_cold" else "idle"]["mixes"][position])
            assert shot["mixes"][position]["volume"] <= 1
            if shot["name"] != "stop":
                join = int(shot["idle_from_s"] * SR)
                assert shot["idle_loop"] == ("idle_cold" if shot["name"] == "start_cold" else "idle") and np.abs(y[-5:]).max() < 1e-4
                assert quality.loudness_db(y[join - SR // 2:join], SR) == pytest.approx(quality.loudness_db(still, SR), abs=2.0)
            if not shot["name"].startswith("start"):
                assert quality.loudness_db(y[int(shot["idle_out_s"] * SR):int(0.3 * SR)], SR) == pytest.approx(quality.loudness_db(still, SR), abs=4.0) or shot["name"] != "stop"
            else:
                assert np.abs(y[:int(0.15 * SR)]).max() < 1e-4                        # nothing is heard before the relay


def test_the_preview_is_one_file_that_holds_every_loop(pack, tmp_path, monkeypatch):
    out, info, _ = pack
    page = (out / "preview.html").read_bytes()
    assert 100_000 < len(page) <= preview.LIMIT
    head, data, script = re.split(r'<script type="application/json" id="data">|</script>\n<script>', page.decode("utf-8"))
    assert not re.search(r"""\b(src|href)=|@import|url\(|https?:|fetch\(|import\(""", head + script)
    data = json.loads(data)
    assert data["pack"] == info
    stems = {r["file"]: row for row in info["loops"] + info["oneshots"] for v in row["stems"].values() for r in v.values()}
    assert set(data["audio"]) == set(stems) | {r["file"] for t in info["turbo"] for r in t["stems"].values()}
    lead = data["lead"]
    for row in info["loops"]:
        assert row["name"].encode() in page
        ref = row["stems"]["outside"]["exhaust"]
        n, mp3 = data["audio"][ref["file"]]
        x, y = sf.read(io.BytesIO(base64.b64decode(mp3)))[0], sf.read(out / ref["file"])[0]
        assert n == row["samples"] and np.corrcoef(x[lead:lead + n], y)[0, 1] > 0.97
        seam = quality.seam_metrics(x[lead:lead + n], SR)
        assert max(seam["seam_flux_ratio"], seam["seam_jump_ratio"]) < quality.SEAM_WARN
    for shot in info["oneshots"]:
        assert ("rpm_20hz" in shot) == ("gear" not in shot["name"])
        assert "rpm_20hz" not in shot or len(shot["rpm_20hz"]) == int(np.ceil(shot["seconds"] * 20))
    few = {**info, "turbo": [], "loops": info["loops"][:4], "oneshots": []}
    for file in {r["file"] for row in few["loops"] for v in row["stems"].values() for r in v.values()}:
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).symlink_to(out / file)
    (tmp_path / "pack.json").write_text(json.dumps(few))
    small = preview.write(tmp_path).read_bytes()
    assert small == preview.write(tmp_path).read_bytes() and len(small) < len(page)
    monkeypatch.setattr(preview, "LIMIT", 1)                                         # a pack too large for the page: every step down can be encoded
    assert len(preview.write(tmp_path).read_bytes()) < len(small)


def test_neighbouring_loops_do_not_cancel(pack):
    out, info, _ = pack
    rows = {r["name"]: r for r in info["loops"]}

    def at(row, rpm, position):
        y = sound(out, row["mixes"][position])
        x = np.arange(3 * SR) * rpm / 120 / SR % row["cycles"] / row["cycles"] * len(y)
        return np.interp(x, np.arange(len(y) + 1), np.append(y, y[0]))
    for a, b in (("idle", "on_01200"), ("on_01200", "on_02200"), ("on_02200", "on_04000"), ("off_01200", "off_02200"), ("off_02200", "off_04000"), ("on_02200", "off_02200")):
        rpm = np.sqrt(rows[a]["rpm"] * rows[b]["rpm"])
        for position in ("exterior", "exhaust"):
            v = [band(at(rows[n], rpm, position), rpm / 20 * 0.85, rpm / 20 * 1.15) for n in (a, b)]
            assert np.mean((v[0] + v[1]) ** 2) > 1.2 * (np.mean(v[0] ** 2) + np.mean(v[1] ** 2)) - 0.6 * abs(np.mean(v[0] ** 2) - np.mean(v[1] ** 2))


def test_a_rev_falls_as_the_loops_without_fuel_sound(pack):
    out, info, _ = pack
    shot, loop = next(r for r in info["oneshots"] if r["name"] == "rev_full"), next(r for r in info["loops"] if r["name"] == "off_02200")
    e = diesel.load(out.parent)
    run = diesel._crank(e, diesel.STORIES["rev_full"], np.random.default_rng(1))[0]
    at = len(run.rpm) - np.argmax(run.rpm[::-1] > 2200)
    for stem in ("combustion", "mechanical", "exhaust"):
        y = sound(out, shot["stems"]["outside"][stem])[at - SR // 10:at + SR // 10]
        assert quality.loudness_db(y, SR) == pytest.approx(quality.loudness_db(sound(out, loop["stems"]["outside"][stem]), SR), abs=5.0)


def test_a_heavy_flywheel_gets_a_longer_sample_and_a_hopeless_one_a_message(tmp_path):
    e = engine(tmp_path, SIX + "inertia: 1.5\n")
    gains = {"lines": {s: [(0.0, 0.0, 0.0)] * len(diesel.LOADS) for s in diesel.STEMS}, "span": (e.idle_rpm, e.governed_rpm), "turbo": 1.0}
    rpm = diesel.tell(e, "stop", gains)[3]
    assert len(rpm) > (diesel.STORIES["stop"].seconds + 0.5) * SR and rpm[-SR // 10:].max() < 5
    with pytest.raises(ManifestError, match="come to rest"):
        diesel.tell(engine(tmp_path, SIX + "inertia: 10\n"), "stop", gains)


def test_nothing_rings_at_one_pitch(tmp_path):
    e = engine(tmp_path)
    for position in ("exterior", "engine_bay", "interior"):
        y, _ = heard(e, 2200, 1.0, position)
        n = SR // 12
        p = np.mean([np.abs(np.fft.rfft(y[i:i + n] * np.hanning(n))) ** 2 for i in range(0, len(y) - n, n // 2)], axis=0)
        at = np.geomspace(1500, 4000, 136)
        db = np.interp(at, np.arange(len(p)) * SR / n, 10 * np.log10(p))
        assert (db - np.convolve(np.pad(db, 16, "edge"), np.ones(33) / 33, "valid")).max() < 8          # recorded: up to 7.3 dB over the third octave around


def test_a_lifted_foot_is_no_switch(pack):
    out, info, _ = pack
    y = band(sound(out, next(r for r in info["oneshots"] if r["name"] == "rev_full")["mixes"]["exterior"]), 1000, 4000)
    level = lambda t: 10 * np.log10(np.mean(y[int((t - 0.05) * SR):int((t + 0.05) * SR)] ** 2))
    foot = diesel.STORIES["rev_full"].pedal[0][1]
    fall = [level(foot + t) - level(foot - 0.06) for t in (0.1, 0.2, 0.4, 1.0)]        # recorded: -1 to -5, -3 to -8, -4 to -12, -5 to -19 dB
    assert all(lo < x < hi for x, lo, hi in zip(fall, (-6, -10, -14, -19), (1.5, -1, -4, -5)))


def test_the_governor_hunts_and_does_not_hold_a_note(tmp_path):
    run = diesel._crank(engine(tmp_path), diesel.STORIES["rev_full"], np.random.default_rng(1))[0]
    held = run.rpm[int(2.0 * SR):int(2.9 * SR)]
    assert 0.001 < np.std(held) / held.mean() < 0.01


def test_a_large_engine_has_a_starter_that_turns_it(tmp_path):
    big = SIX.replace("idle_rpm: 680", "idle_rpm: 550").replace("4400", "2300").replace("[1200, 2200, 4000]", "[800, 1300, 2200]") + "displacement_l: 12.8\ntorque_nm: 2400\ninertia: 3.0\n"
    run, fires, _ = diesel._crank(engine(tmp_path, big), diesel.STORIES["start_cold"], np.random.default_rng(1))
    assert fires < 3.0 and run.rpm[-SR:].mean() > 500


def test_the_same_yaml_gives_the_same_sound(tmp_path):
    e = engine(tmp_path)
    a, b = (diesel.raw(e, diesel.steady(e, 2200, 1.0, 3), 3) for _ in range(2))
    assert all(np.array_equal(a[s], b[s]) for s in diesel.STEMS)


@pytest.mark.parametrize("text", [SIX, FOUR, V8])
def test_the_crank_starts_revs_and_stops_like_an_engine(tmp_path, text):
    e = engine(tmp_path, text)
    for name in ("start_warm", "start_cold"):
        run, fires, _ = diesel._crank(e, diesel.STORIES[name], np.random.default_rng(1))
        story = diesel.STORIES[name]
        cranking = run.rpm[int((story.key + 0.4 * (fires - story.key)) * SR):int(fires * SR)]
        assert story.fuel < fires < story.fuel + 1.5 and 120 < cranking.mean() < 290      # recorded: sixes 140 to 190, fours up to 280
        goal = e.idle_rpm * (1.25 if name == "start_cold" else 1)
        assert run.rpm[-SR:].mean() == pytest.approx(goal, rel=0.05)
        assert 1.03 < run.rpm[int(fires * SR):].max() / goal < 1.6                     # it runs over before it settles
    run, _, krpm = diesel._crank(e, diesel.STORIES["rev_full"], np.random.default_rng(1))
    assert 0.95 * e.governed_rpm < run.rpm.max() < 1.05 * e.governed_rpm and run.rpm[-SR // 2:].mean() == pytest.approx(e.idle_rpm, rel=0.08)
    assert np.argmax(krpm) > np.argmax(run.rpm > 0.9 * e.governed_rpm)                # the turbo comes after the revs
    run = diesel._crank(e, diesel.STORIES["stop"], np.random.default_rng(1))[0]
    stands = np.argmax(run.rpm < 1.0) / SR - diesel.STORIES["stop"].cut
    assert 0.4 < stands < 2.0 and run.rpm[-SR // 5:].max() < 1.0


@pytest.mark.parametrize("text, seed", [
    (THREE, 1), (THREE, 2), (FOUR, 2), (FOUR, 3), (FIVE, 5), (THREE.replace("displacement_l: 1.4\ntorque_nm: 180\ninertia: 0.2", "displacement_l: 3.0\ntorque_nm: 300\ninertia: 0.3"), 1)],
    ids=["three", "three2", "four", "four2", "five", "big_three"])
def test_the_starter_gets_a_light_or_a_tight_engine_over_its_compressions(tmp_path, text, seed):
    e = engine(tmp_path, text + f"seed: {seed}\n")
    for index, name in ((60, "start_cold"), (61, "start_warm")):
        run, fires, _ = diesel._crank(e, diesel.STORIES[name], np.random.default_rng([seed, index]))
        cranking = run.rpm[int((diesel.STORIES[name].key + 0.08) * SR):int(fires * SR)]
        assert np.mean(cranking < 25) * len(cranking) / SR < 0.4 and cranking.mean() > 120


@pytest.mark.parametrize("seed", [1, 3])
def test_a_v8_does_not_drone_once_a_turn(tmp_path, seed):
    e = engine(tmp_path, V8 + f"seed: {seed}\n")
    for m in in_step(e, (("idle", 600, diesel.IDLE_LOAD), ("on", 4000, 1.0), ("off", 4000, 0.0)), 1.5)[1:]:
        for position in diesel.MIXES:
            p = np.abs(np.fft.rfft(blended(m, position))) ** 2
            order = lambda k: 10 * np.log10(p[2 * k * m["cycles"] - 2:2 * k * m["cycles"] + 3].sum())
            assert order(1) < max(order(4), order(8)) - 14


def test_the_hum_does_not_cancel_between_loops_near_1000_rpm(tmp_path):
    loops = in_step(engine(tmp_path), [("idle", 680, diesel.IDLE_LOAD)] + [(ld, rpm, float(ld == "on")) for rpm in (820, 980, 1180) for ld in ("on", "off")], 2.0)
    for m in loops:
        puff, draw = (diesel.pipeline.cycle_harmonics(m["outside"][s], m["cycles"], 6)[-1] for s in ("exhaust", "intake"))
        assert abs(np.angle(puff * np.conj(draw))) < 1.2, m["rpm"]                   # nor does the intake swallow the exhaust
    for a, b in ((0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (1, 2), (3, 4), (5, 6)):
        for source in ("engine_bay", "interior", "intake"):
            x, y = (diesel.pipeline.cycle_harmonics(v, m["cycles"], 6)[-1] / len(v) for m in (loops[a], loops[b]) for v in [m["outside"]["intake"] if source == "intake" else blended(m, source)])
            assert abs(np.angle(x * np.conj(y))) < 1.2, (a, b, source)                # half way at most 1.7 dB are lost of what two loops in step give


def test_the_cold_idle_does_not_turn_the_first_loops_away_from_the_warm_one(tmp_path):
    loops = in_step(engine(tmp_path, FOUR + "seed: 2\n"), (("idle", 800, diesel.IDLE_LOAD), ("idle_cold", 1000, 1.2 * diesel.IDLE_LOAD), ("on", 1440, 1.0)), 2.0)
    warm, _, on = (diesel.pipeline.cycle_harmonics(blended(m, "exterior"), m["cycles"], 4)[-1] for m in loops)
    assert abs(np.angle(warm * np.conj(on))) < 1.1


def test_the_intake_of_an_unevenly_firing_engine_keeps_to_the_same_cylinder(tmp_path):
    e = engine(tmp_path, SIX.replace("[1, 4, 2, 6, 3, 5]", "[1, 4, 2, 5, 3, 6]") + "firing_deg: [0, 90, 240, 330, 480, 570]\n")
    a, b = (diesel.pipeline.cycle_harmonics(m["outside"]["intake"], m["cycles"], 9) for m in in_step(e, (("on", 1450, 1.0), ("on", 3000, 1.0)), 1.5))
    assert np.vdot(a, b).real > 0.6 * np.linalg.norm(a) * np.linalg.norm(b)


def test_no_loop_drones_once_a_turn(pack):
    out, info, _ = pack
    for row in info["loops"]:
        parts = [row["stems"]["outside"]["intake"], *(row["mixes"][p] for p in ("exterior", "engine_bay", "interior"))]
        for y in (sound(out, part) for part in parts):
            p = np.abs(np.fft.rfft(y)) ** 2
            order = lambda k: 10 * np.log10(p[2 * k * row["cycles"] - 2:2 * k * row["cycles"] + 3].sum())
            assert order(1) < max(order(3), order(6)) - 16                             # recorded sixes: 26 to 34 dB under the firing order


def test_the_clatter_alone_is_no_row_of_ticks(tmp_path):
    e = engine(tmp_path)
    for rpm in (820, 1180):
        y, cycles = heard(e, rpm, 1.0, stem="combustion")
        for lo, hi in ((1000, 2000), (2000, 4000), (4000, 8000)):
            z = band(y, lo, hi)
            assert np.mean(z ** 4) / np.mean(z ** 2) ** 2 - 3 < 5                      # recorded close to the block: up to 6


def test_the_turbo_whistles_by_shaft_and_blade(tmp_path):
    e = engine(tmp_path)
    y, krpm = diesel.spool(e, 80.0, 2)
    p, f, hz = np.abs(np.fft.rfft(y)) ** 2, np.fft.rfftfreq(len(y), 1 / SR), krpm * 1000 / 60
    assert abs(krpm / 80 - 1) < 0.005
    for order in (1, e.turbo_blades):
        near = np.abs(f / (order * hz) - 1) < 0.15
        inside = np.abs(f / (order * hz) - 1) < 0.02
        assert p[inside].mean() > 5 * p[near & ~inside].mean()                       # a narrow band of noise around the pitch ..
        assert p[inside].max() < 0.5 * p[near].sum()                                 # .. but no clean tone


# The ranges below come from recordings of diesels: idling straight sixes from outside, a six-cylinder bus pulling, four-cylinder engines revved by hand.

def heard(e, rpm, load, position="exterior", seconds=6.0, stem=None):
    """(a loop as the pack blends it, the same cut into engine cycles by the turns of its crank)"""
    run = diesel.steady(e, rpm, load, 3, 0.0, seconds)
    stems = {s: y * 10 ** ((diesel._target(e, s, rpm, load) - quality.loudness_db(y, SR)) / 20) for s, y in diesel.raw(e, run, 3).items()}
    per = 6 * int(120 / rpm * SR / 6)
    at = np.interp(np.arange(run.cycles * per) / per * 2 + run.turn[0], run.turn, np.arange(len(run.turn)))
    if diesel.MIXES[position][0] == "cabin":
        stems = {s: diesel._cabin(e, s, y) for s, y in stems.items()}
    return stems[stem] if stem else diesel._blend(position, stems), lambda x: np.interp(at, np.arange(len(x)), x).reshape(run.cycles, per)


def in_step(e, states, seconds):
    """Loops (load, rpm, fuel) of all stems at their levels, turned to each other as the pack has them."""
    loops = []
    for i, (name, rpm, fuel) in enumerate(states):
        run = diesel.steady(e, rpm, fuel, i, 0.0, seconds)
        stems = {s: y * 10 ** ((diesel._target(e, s, rpm, fuel) - quality.loudness_db(y, SR)) / 20) for s, y in diesel.raw(e, run, i).items()}
        loops.append({"name": name, "load": name, "rpm": rpm, "cycles": run.cycles, "outside": stems, "cabin": {s: diesel._cabin(e, s, y) for s, y in stems.items()}})
    diesel._in_step(e, loops)
    return loops


def blended(loop, position):
    return diesel._blend(position, loop[diesel.MIXES[position][0]])


def band(y, lo, hi, order=3):
    return signal.sosfiltfilt(signal.butter(order, [lo, hi], "band", fs=SR, output="sos"), y)


def repeats(y, cycles, hz):
    """Share of a third octave that comes back two to six cycles later."""
    z = cycles(band(y, hz * 2 ** (-1 / 6), hz * 2 ** (1 / 6)))
    return np.mean([np.mean(z[:-k] * z[k:]) for k in range(2, 7)]) / np.mean(z ** 2)


def swell(y, cycles, lo, hi):
    """dB from the quietest to the loudest moment between two firings, all cylinders together."""
    v = cycles(np.convolve(band(y, lo, hi) ** 2, np.hanning(96), "same")).mean(0).reshape(6, -1).mean(0)
    return 10 * np.log10(v.max() / v.min())


def test_the_idle_knocks_like_a_recorded_six(tmp_path):
    y, cycles = heard(engine(tmp_path), 680, diesel.IDLE_LOAD, seconds=8.0)
    assert 0.25 < np.mean([repeats(y, cycles, hz) for hz in (500, 630, 800, 1000)]) < 0.65       # a chip repeats everything, wind nothing
    assert 0.05 < np.mean([repeats(y, cycles, hz) for hz in (1600, 2000)]) < 0.45
    assert all(repeats(y, cycles, hz) < 0.15 for hz in (3150, 5000))
    for lo, hi in ((500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)):
        z = band(y, lo, hi)
        assert 3 < swell(y, cycles, lo, hi) < 12 and np.mean(z ** 4) / np.mean(z ** 2) ** 2 - 3 < 4      # knocks, but no clicks in silence
    crest = [np.abs(y[i:i + SR]).max() / np.std(y[i:i + SR]) for i in range(0, len(y) - SR, SR)]
    assert 20 * np.log10(np.median(crest)) < 16


def ticks(y, cycles, lo, hi):
    """(share of the envelope that comes back one to three cycles later, dB from the quiet to the loud moments of the mean cycle)"""
    v = cycles(np.convolve(band(y, lo, hi) ** 2, np.hanning(96), "same"))
    z = 10 * np.log10(v[:, :v.shape[1] // 48 * 48].reshape(len(v), -1, 48).mean(2))
    z -= z.mean(1, keepdims=True)
    return np.mean([np.mean(z[:-k] * z[k:]) for k in (1, 2, 3)]) / np.mean(z ** 2), np.ptp(10 * np.log10(np.percentile(v.mean(0), (5, 95))))


def test_the_treble_is_ticks_over_a_quiet_floor(tmp_path):
    e = engine(tmp_path)
    y, cycles = heard(e, 680, diesel.IDLE_LOAD)
    z, turns = heard(e, 1700, 0.0)
    for lo, hi in ((2000, 4000), (4000, 8000)):
        same, deep = ticks(y, cycles, lo, hi)
        assert 0.3 < same < 0.65 and 5.3 < deep < 10                                  # recorded idles: about 0.4 and 5.5 to 7 dB
        same, deep = ticks(z, turns, lo, hi)
        assert 0.07 < same < 0.4 and 2.5 < deep < 6                                    # a foot lifted leaves less of it, but no steady noise


@pytest.mark.parametrize("rpm", [1700, 2950])
def test_the_clatter_beats_with_the_firing_under_load(tmp_path, rpm):
    e = engine(tmp_path)
    (y, cycles), (z, turns) = heard(e, rpm, 1.0), heard(e, rpm, 0.0)
    assert 0.15 < np.mean([repeats(y, cycles, hz) for hz in (500, 630, 800, 1000)]) < 0.9
    knock, cut = heard(e, rpm, 1.0, stem="combustion")                               # close by, each cylinder comes back almost as it was
    assert all(lo < repeats(knock, cut, hz) < hi for hz, lo, hi in ((1000, 0.5, 0.9), (2000, 0.4, 0.85), (4000, 0.25, 0.75), (8000, 0.03, 0.3)))
    assert swell(y, cycles, 1000, 4000) > 1.0 + (rpm < 2000) * 2.0 and swell(y, cycles, 1000, 4000) > swell(z, turns, 1000, 4000)


@pytest.mark.parametrize("position, rpm, load, want", [                              # octaves from 63 Hz to 8 kHz in dB of the whole in dB(A)
    ("exterior", 680, diesel.IDLE_LOAD, (-4, -5, -8, -5, -4, -6, -11, -17)), ("exterior", 1700, 1.0, (-1, 0, -4, -3, -4, -8, -15, -25)),
    ("exhaust", 680, diesel.IDLE_LOAD, (6, 5, -2, -3, -3, -11, -14, -22)), ("exhaust", 1400, 1.0, (5, 5, 1, -2, -5, -12, -19, -24))])
def test_the_tone_is_that_of_recorded_diesels(tmp_path, position, rpm, load, want):
    y, _ = heard(engine(tmp_path), rpm, load, position)
    f, p = signal.welch(y, SR, nperseg=8192)
    whole = quality.loudness_db(y, SR)
    got = [10 * np.log10(p[(f > c / 2 ** 0.5) & (f <= c * 2 ** 0.5)].sum() * f[1]) - whole for c in 62.5 * 2.0 ** np.arange(8)]
    off = np.subtract(got, want)
    assert np.abs(off).max() < 8 and np.abs(off).mean() < 4


@pytest.fixture(scope="module")
def gains(tmp_path_factory):
    with ThreadPoolExecutor(2) as pool:
        return {**diesel._gains(engine(tmp_path_factory.mktemp("gains")), pool), "turbo": 1e-3}


@pytest.mark.parametrize("seed", [1, 4])
def test_the_starter_heaves_over_every_compression_and_the_fuel_cut_ends_the_clatter(tmp_path, gains, seed):
    e = engine(tmp_path, SIX + f"seed: {seed}\n")
    stems, _, fires, *_ = diesel.tell(e, "start_cold", gains)
    y, key = sum(stems.values()), diesel.STORIES["start_cold"].key
    cranks, idle = y[int((key + 0.05) * SR):int(fires * SR)], y[-SR:]
    assert 3 < quality.loudness_db(cranks, SR) - quality.loudness_db(idle, SR) < 13
    level = lambda x, lo, hi: 10 * np.log10(np.mean(band(x, lo, hi) ** 2))
    assert level(cranks, 25, 200) < level(idle, 25, 200) - 3 and level(cranks, 2000, 8000) > level(idle, 2000, 8000) + 5
    heave = np.convolve(band(cranks, 800, 2500)[int(0.1 * SR):] ** 2, np.ones(1200) / 1200, "valid")
    assert 8 < 10 * np.log10(np.percentile(heave, 92) / np.percentile(heave, 8)) < 19
    stop, cut = sum(diesel.tell(e, "stop", gains)[0].values()), diesel.STORIES["stop"].cut
    after = stop[int((cut + 0.10) * SR):int((cut + 0.20) * SR)]
    assert level(after, 500, 4000) < level(stop[:int(cut * SR)], 500, 4000) - 4 and level(after, 20, 120) > level(after, 500, 4000)


@pytest.mark.parametrize("old, new, why", [
    ("slug: six", "slug: a b", "slug"), ("firing_order: [1, 4, 2, 6, 3, 5]", "firing_order: [1, 4, 2, 6, 3, 3]", "firing_order"), ("5: 0.24, ", "", "header_m"),
    ("rpms: [1200, 2200, 4000]", "rpms: [600, 2200, 4000]", "rpms"), ("rpms: [1200, 2200, 4000]", "rpms: [2200, 1200, 4000]", "rpms"), ("idle_rpm: 680", "idle_rpm: 3000", "idle_rpm"),
    ("loop_seconds: 1.5", "loop_seconds: 90", "loop_seconds"), ("loop_seconds: 1.5", "balance: {horn: 3}", "balance"), ("loop_seconds: 1.5", "cold_idle_rpm: 600", "cold_idle_rpm"),
    ("loop_seconds: 1.5", "fan_blades: 7.5", "fan_blades"), ("loop_seconds: 1.5", "colour: red", "colour"), ("governed_rpm: 4400\n", "", "governed_rpm"), ("idle_rpm: 680", "idle_rpm: fast", "idle_rpm"),
    ("loop_seconds: 1.5", "firing_deg: [0, 100]", "firing_deg"), ("firing_order: [1, 4, 2, 6, 3, 5]", "firing_order: [1]", "at least two"),
    ("loop_seconds: 1.5", "1: 2\nfoo: 3", "foo")])
def test_mistakes_in_diesel_yaml_are_named(tmp_path, old, new, why):
    assert old in SIX
    with pytest.raises(ManifestError, match=why):
        engine(tmp_path, SIX.replace(old, new))


def test_a_file_in_another_encoding_is_named(tmp_path):
    (tmp_path / "diesel.yaml").write_bytes("name: K\u00e4fer".encode("latin-1"))
    with pytest.raises(ManifestError, match="not valid YAML"):
        diesel.load(tmp_path)
