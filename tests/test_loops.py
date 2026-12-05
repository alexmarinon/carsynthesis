import numpy as np
import pytest

from carsynth import loops, quality
from carsynth.testing import synth_engine as se

SR = se.SR
CFG = {"min_s": 1.5, "max_s": 4.0}
HINTS = {"cylinders": 4, "idle_rpm": 850.0, "redline_rpm": 7000.0}


def clip_of(r, kind, name):
    hop = SR // 100
    rpm = r.rpm[::hop].astype(float).copy()
    rpm[r.state[::hop] != 2] = np.nan
    return {"y": r.audio.astype(float), "sr": SR, "times": np.arange(len(rpm)) * 0.01, "rpm": rpm, "kind": kind, "id": name}


@pytest.fixture(scope="module")
def hold():
    return clip_of(se.render_steady("i4", 3000.0, 0.5, "exhaust", dur=5.0), "hold", "hold")


@pytest.fixture(scope="module")
def blips():
    return clip_of(se.render_case("i4", "rev", "exhaust", seed=4, peaks=(0.5, 0.9)), "rev", "blips")


def check(res, target):
    audio, n = np.asarray(res["audio"], float), res["n_cycles"]
    assert abs(len(audio) - n * 120.0 / target * SR) <= 1.0
    assert CFG["min_s"] - 0.05 <= len(audio) / SR <= CFG["max_s"] + 0.05
    m = quality.measure(audio, SR, target, n)
    assert abs(m["rpm_err_pct"]) < 0.25 and m["seam"] < 1.8
    return m


def test_steady_material_is_looped_as_it_is(hold):
    res = loops.build_loop([hold], 3000.0, "on", dict(HINTS), dict(CFG))
    check(res, 3000.0)
    meta = res["meta"]
    assert meta["planner"] == "runs" and meta["sources"] == ["hold"]
    assert meta["source_seconds"] > 1.0 and meta["max_shift"] < 0.03


def test_blips_give_on_and_off_loops(blips):
    for load in ("on", "off"):
        res = loops.build_loop([blips], 2500.0, load, dict(HINTS), dict(CFG))
        check(res, 2500.0)
        assert res["meta"]["planner"] == "grains" and res["meta"]["max_shift"] < 0.3


def test_nothing_within_reach_builds_nothing(hold):
    assert loops.build_loop([hold], 5000.0, "on", dict(HINTS), dict(CFG)) is None
    assert loops.build_loop([], 3000.0, "on", dict(HINTS), dict(CFG)) is None
    untracked = dict(hold, rpm=np.full(len(hold["rpm"]), np.nan))
    assert loops.build_loop([untracked], 3000.0, "on", dict(HINTS), dict(CFG)) is None


def test_two_stroke_cycle_length(hold):
    res = loops.build_loop([hold], 3000.0, "on", dict(HINTS, cycle_revs=1), dict(CFG))
    assert abs(len(res["audio"]) - res["n_cycles"] * 60.0 / 3000.0 * SR) <= 1.0


def test_building_is_deterministic(blips):
    a, b = (loops.build_loop([dict(blips)], 2500.0, "on", dict(HINTS), dict(CFG))["audio"] for _ in range(2))
    assert np.array_equal(a, b)
