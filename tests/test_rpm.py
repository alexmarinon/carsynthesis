import dataclasses

import numpy as np
import pytest

from carsynth import rpm
from carsynth.testing import synth_engine as se

SR = se.SR
HINTS = {"cylinders": 4, "layout": "i4", "idle_rpm": 850.0, "redline_rpm": 7000.0}


def gross_pct(res, r, tol_s=0.04):
    idx = np.clip((res["times"] * SR).astype(int), 0, len(r.rpm) - 1)
    offs = np.arange(-int(tol_s * SR), int(tol_s * SR) + 1, 240)
    cand = r.rpm[np.clip(idx[:, None] + offs[None, :], 0, len(r.rpm) - 1)].astype(float)
    run = r.state[idx] == 2
    with np.errstate(invalid="ignore"):
        err = np.min(np.abs(res["rpm"][:, None] - cand) / np.maximum(cand, 1.0), axis=1)
    return 100.0 * (run & ~(err <= 0.04)).sum() / max(1, run.sum())


@pytest.fixture(scope="module")
def idle():
    return se.render_case("i4", "idle", "exhaust", seed=4, dur=5.0)


@pytest.fixture(scope="module")
def steady():
    return se.render_steady("i4", 3000.0, 0.5, "exhaust", dur=3.0)


def test_idle_is_tracked(idle):
    res = rpm.track(idle.audio.astype(float), SR, dict(HINTS, kind="idle"))
    assert len(res["times"]) == len(res["rpm"]) == len(res["confidence"])
    assert gross_pct(res, idle) < 3.0
    assert not res["info"]["warnings"]


def test_blips_are_tracked():
    r = se.render_case("i4", "rev", "exhaust", seed=4, peaks=(0.5, 0.9))
    res = rpm.track(r.audio.astype(float), SR, dict(HINTS, kind="rev"))
    assert gross_pct(res, r) < 5.0


def test_silence_and_noise_are_not_tracked():
    rng = np.random.default_rng(0)
    for y in (np.zeros(2 * SR), 0.1 * rng.standard_normal(2 * SR)):
        res = rpm.track(y, SR, dict(HINTS, kind="idle"))
        assert np.isfinite(res["rpm"]).mean() < 0.05


def test_steady_clip_warns_and_hint_pins_the_order(steady):
    y = steady.audio.astype(float)
    free = rpm.track(y, SR, dict(HINTS, kind="hold"))
    assert any("rpm_hint" in w for w in free["info"]["warnings"])
    wrong = dict(HINTS, kind="hold", cylinders=8)
    pinned = rpm.track(y, SR, dict(wrong, rpm_min=2700.0, rpm_max=3300.0))
    assert abs(np.nanmedian(pinned["rpm"]) / 3000.0 - 1.0) < 0.02
    anchored = rpm.track(y, SR, dict(wrong, anchors=[[1.5, 3000.0]]))
    assert abs(np.nanmedian(anchored["rpm"]) / 3000.0 - 1.0) < 0.02


def test_tracking_is_deterministic(idle):
    y = idle.audio.astype(float)[: 2 * SR]
    a, b = (rpm.track(y.copy(), SR, dict(HINTS, kind="idle"))["rpm"] for _ in range(2))
    assert np.array_equal(a, b, equal_nan=True)


def test_cold_start_reports_nothing_before_the_engine_fires():
    r = se.render_case("i4", "cold_start", "engine_bay", seed=4)
    res = rpm.track(r.audio.astype(float), SR, dict(HINTS, kind="cold_start"))
    idx = np.clip((res["times"] * SR).astype(int), 0, len(r.state) - 1)
    off = r.state[idx] < 2
    assert off.sum() > 100 and np.isfinite(res["rpm"][off]).mean() < 0.02
    assert gross_pct(res, r) < 5.0


def test_cold_start_with_a_fast_cold_idle_reports_nothing_before_the_engine_fires():
    eng = dataclasses.replace(se.ENGINES["i4"], idle_rpm=850.0 * 2.2 / 1.45)
    r = se.render(eng, se.profile_cold_start(eng, seed=4), "engine_bay", seed=4)
    res = rpm.track(r.audio.astype(float), SR, dict(HINTS, kind="cold_start"))
    idx = np.clip((res["times"] * SR).astype(int), 0, len(r.state) - 1)
    off = r.state[idx] < 2
    assert off.sum() > 100 and np.isfinite(res["rpm"][off]).mean() < 0.02
    assert np.isfinite(res["rpm"][~off]).mean() > 0.9


def test_idle_clip_reports_nothing_after_the_engine_is_switched_off():
    eng = se.ENGINES["i4"]
    p = se.profile_idle(eng, dur=5.0, seed=4)
    off = int(3.0 * SR)
    prof = se.Profile(np.concatenate([p.rpm, np.zeros(off)]), np.concatenate([p.load, np.zeros(off)]),
                      np.concatenate([p.state, np.zeros(off, np.int8)]), "idle")
    r = se.render(eng, prof, "engine_bay", seed=4)
    res = rpm.track(r.audio.astype(float), SR, dict(HINTS, kind="idle"))
    idx = np.clip((res["times"] * SR).astype(int), 0, len(r.state) - 1)
    stopped = r.state[idx] < 2
    assert stopped.sum() > 250 and np.isfinite(res["rpm"][stopped]).mean() < 0.05
    assert np.isfinite(res["rpm"][~stopped]).mean() > 0.95


def test_sweep_without_idle_warns_and_a_stated_range_decides():
    r = se.render_case("i4", "sweep", "exhaust", seed=4)
    keep = np.flatnonzero(r.rpm >= 2000.0)
    y, true = r.audio[keep[0]:keep[-1]].astype(float), r.rpm[keep[0]:keep[-1]]
    at = lambda res: true[np.clip((res["times"] * SR).astype(int), 0, len(true) - 1)]
    free = rpm.track(y, SR, dict(HINTS, kind="sweep"))
    assert any("rests on the label" in w for w in free["info"]["warnings"])
    told = rpm.track(y, SR, dict(HINTS, kind="sweep", rpm_min=1900.0, rpm_max=7000.0))
    assert abs(np.nanmedian(told["rpm"] / at(told)) - 1.0) < 0.02
    whole = rpm.track(r.audio.astype(float), SR, dict(HINTS, kind="sweep"))
    assert not any("rests on the label" in w for w in whole["info"]["warnings"])


def test_limiter_below_the_redline_warns_and_rpm_hint_decides():
    r = se.render_case("i4", "limiter", "exhaust", seed=4)
    y = r.audio.astype(float)
    hints = dict(HINTS, kind="limiter", redline_rpm=float(np.max(r.rpm)) * 1.6)
    free = rpm.track(y, SR, hints)
    assert any("rests on the label" in w for w in free["info"]["warnings"])
    told = rpm.track(y, SR, dict(hints, rpm_max=float(np.max(r.rpm)) * 1.1))
    assert gross_pct(told, r) < 5.0


def test_unused_anchor_is_reported_and_does_not_pin(steady):
    y = steady.audio.astype(float)
    res = rpm.track(y, SR, dict(HINTS, kind="hold", anchors=[[12.0, 3000.0]]))
    assert res["info"]["anchors_unused"] == [[12.0, 3000.0]] and not res["info"]["anchors_used"]
    assert any("rpm_hint" in w for w in res["info"]["warnings"])
    used = rpm.track(y, SR, dict(HINTS, kind="hold", anchors=[[1.5, 3000.0]]))
    assert used["info"]["anchors_used"] == [[1.5, 3000.0]] and not used["info"]["anchors_unused"]


def test_bad_input_is_refused_or_survived(steady):
    y = steady.audio.astype(float)
    for bad in ({"anchors": [[1.0, 0.0]]}, {"rpm_min": -100.0}, {"anchors": [[1.0]]}):
        with pytest.raises(ValueError):
            rpm.track(y, SR, dict(HINTS, kind="hold", **bad))
    with pytest.raises(ValueError):
        rpm.track(np.stack([y, y]), SR, dict(HINTS, kind="hold"))
    short = rpm.track(y[:20], SR, dict(HINTS, kind="hold"))
    assert not np.isfinite(short["rpm"]).any()
    holed = y.copy()
    holed[1000] = np.nan
    res = rpm.track(holed, SR, dict(HINTS, kind="hold", rpm_min=2700.0, rpm_max=3300.0))
    assert abs(np.nanmedian(res["rpm"]) / 3000.0 - 1.0) < 0.02
    assert any("invalid samples" in w for w in res["info"]["warnings"])


def test_slow_single_cylinder_idle_warns():
    y = np.zeros(SR)
    res = rpm.track(y, SR, {"cylinders": 1, "idle_rpm": 1300.0, "redline_rpm": 9000.0, "kind": "idle"})
    assert any("more slowly" in w for w in res["info"]["warnings"])
    assert not rpm.track(y, SR, dict(HINTS, kind="idle"))["info"]["warnings"]
    assert not rpm.track(y, SR, {"cylinders": 2, "idle_rpm": 900.0, "redline_rpm": 8000.0, "kind": "idle"})["info"]["warnings"]
    assert not rpm.track(y, SR, dict(HINTS, kind="hold"))["info"]["warnings"]


def test_a_stated_range_overrides_the_idle_assumption():
    r = se.render_steady("i4", 1500.0, 0.1, "exhaust", dur=3.0)
    hints = {"cylinders": 4, "layout": "i4", "idle_rpm": 800.0, "redline_rpm": 7000.0, "kind": "idle"}
    res = rpm.track(r.audio.astype(float), SR, dict(hints, rpm_min=1275.0, rpm_max=1725.0))
    assert abs(np.nanmedian(res["rpm"]) / 1500.0 - 1.0) < 0.02
