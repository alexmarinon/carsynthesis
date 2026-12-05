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
