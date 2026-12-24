import dataclasses

import numpy as np
import pytest
from scipy import signal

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


def wrong_pct(res, r, tol_s=0.04):
    """Share of the running frames that are tracked at an RPM over 4 % off."""
    idx = np.clip((res["times"] * SR).astype(int), 0, len(r.rpm) - 1)
    offs = np.arange(-int(tol_s * SR), int(tol_s * SR) + 1, 240)
    cand = r.rpm[np.clip(idx[:, None] + offs[None, :], 0, len(r.rpm) - 1)].astype(float)
    run = r.state[idx] == 2
    with np.errstate(invalid="ignore"):
        err = np.min(np.abs(res["rpm"][:, None] - cand) / np.maximum(cand, 1.0), axis=1)
    return 100.0 * (run & np.isfinite(res["rpm"]) & ~(err <= 0.04)).sum() / max(1, run.sum())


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


def test_an_idle_far_from_the_stated_idle_says_its_scale_rests_on_the_label():
    eng = dataclasses.replace(se.ENGINES["i4"], idle_rpm=850.0 * 1.6)
    r = se.render(eng, se.profile_idle(eng, dur=5.0, seed=4), "exhaust", seed=4)
    y = r.audio.astype(float)
    free = rpm.track(y, SR, dict(HINTS, kind="idle"))
    assert any("rests on the label 'idle'" in w and "x2 of what is shown" in w for w in free["info"]["warnings"])
    told = rpm.track(y, SR, dict(HINTS, kind="idle", rpm_min=1150.0, rpm_max=1550.0))
    assert gross_pct(told, r) < 3.0 and not told["info"]["warnings"]


def test_an_idle_whose_loudest_repeat_is_a_harmonic_of_the_firing_rate_says_what_its_reading_rests_on():
    r = se.render_steady("i4", 850.0, 0.1, "exhaust", dur=6.0)
    y = r.audio.astype(float)
    assert rpm.track(y, SR, dict(HINTS, kind="idle"))["info"]["warnings"] == []
    for harmonic, said in ((4, "Two readings of this idle"), (2, "rests on the label")):
        f = 850.0 / 60.0 * 2 * harmonic
        band = signal.sosfiltfilt(signal.butter(4, [0.85 * f, 1.18 * f], "bandpass", fs=SR, output="sos"), y)
        res = rpm.track(6.0 * band + 0.05 * y, SR, dict(HINTS, kind="idle"))
        assert abs(np.nanmedian(res["rpm"]) / 850.0 - 1.0) < 0.02 and "rare_order" not in res["info"]
        assert [said in w for w in res["info"]["warnings"]] == [True]
        hinted = rpm.track(6.0 * band + 0.05 * y, SR, dict(HINTS, kind="idle", rpm_min=720.0, rpm_max=980.0))
        assert abs(np.nanmedian(hinted["rpm"]) / 850.0 - 1.0) < 0.02 and hinted["info"]["warnings"] == []
    off = rpm.track(6.0 * band + 0.05 * y, SR, dict(HINTS, kind="idle", idle_rpm=782.0))
    assert abs(np.nanmedian(off["rpm"]) / 850.0 - 1.0) < 0.02


def test_between_two_readings_of_an_idle_the_one_nearer_the_stated_idle_is_taken_and_the_tie_is_reported():
    y = se.render_steady("i4", 850.0, 0.1, "exhaust", dur=6.0).audio.astype(float)
    f = 850.0 / 60.0 * 2 * 4
    x = 6.0 * signal.sosfiltfilt(signal.butter(4, [0.85 * f, 1.18 * f], "bandpass", fs=SR, output="sos"), y) + 0.05 * y
    for stated, ratio, other in ((918.0, 1.0, "x1.333"), (1000.0, 4.0 / 3.0, "x0.75")):
        res = rpm.track(x, SR, dict(HINTS, kind="idle", idle_rpm=stated))
        assert abs(np.nanmedian(res["rpm"]) / 850.0 - ratio) < 0.02
        assert any("Two readings of this idle" in w and other in w for w in res["info"]["warnings"])


def test_an_anchor_away_from_every_tracked_frame_is_not_used_and_one_within_reach_is_compared():
    hold = se.render_steady("i4", 3000.0, 0.5, "exhaust", dur=3.0).audio.astype(float)
    y = np.concatenate([np.zeros(SR), hold])
    hints = dict(HINTS, kind="hold", rpm_min=2700.0, rpm_max=3300.0)
    far = rpm.track(y, SR, dict(hints, anchors=[[0.7, 6000.0]]))
    assert far["info"]["anchors_unused"] == [[0.7, 6000.0]] and far["info"]["anchors_used"] == []
    assert abs(np.nanmedian(far["rpm"]) / 3000.0 - 1.0) < 0.02
    near = rpm.track(y, SR, dict(hints, anchors=[[0.9, 6000.0]]))
    assert near["info"]["anchors_used"] == [[0.9, 6000.0]] and [m[:2] for m in near["info"]["anchors_missed"]] == [[0.9, 6000.0]]


def test_a_cold_start_keeps_its_run_up_across_a_dropout_and_does_not_report_its_lead_in():
    for name, seed in (("v12", 23), ("boxer4", 23)):
        r = se.render_case(name, "cold_start", "engine_bay", seed=seed)
        eng = se.ENGINES[name]
        hints = {"cylinders": eng.cylinders, "idle_rpm": float(eng.idle_rpm), "redline_rpm": float(eng.redline_rpm), "kind": "cold_start"}
        res = rpm.track(r.audio.astype(float), SR, hints)
        fire = np.flatnonzero(r.state == 2)[0] / SR
        first = res["times"][np.isfinite(res["rpm"])][0]
        assert res["info"]["level_cut"] == [0.0, 0.0] and 0.0 <= first - fire < 0.1


def test_a_pin_that_pulls_the_clip_to_a_rare_order_is_reported(steady):
    y = steady.audio.astype(float)
    off = rpm.track(y, SR, dict(HINTS, kind="hold", anchors=[[1.5, 2610.0]]))
    assert abs(np.nanmedian(off["rpm"]) / 3000.0 - 0.8) < 0.02 and off["info"]["rare_order"] == 5.0
    assert any("5 repeats per engine cycle" in w and "x1.25" in w for w in off["info"]["warnings"])
    right = rpm.track(y, SR, dict(HINTS, kind="hold", anchors=[[1.5, 3000.0]]))
    assert "rare_order" not in right["info"] and right["info"]["anchors_missed"] == []
    assert not any("repeats per engine cycle" in w for w in right["info"]["warnings"])


def test_anchors_the_track_does_not_pass_are_reported(steady):
    res = rpm.track(steady.audio.astype(float), SR, dict(HINTS, kind="hold", anchors=[[1.0, 3000.0], [2.0, 6000.0]]))
    missed = res["info"]["anchors_missed"]
    assert [m[:2] for m in missed] == [[1.0, 3000.0], [2.0, 6000.0]] and res["info"]["anchors_unused"] == []
    assert all(abs(np.log2(got / r)) > rpm.ANCHOR_MISS for _, r, got in missed)


def test_the_run_up_after_the_fire_is_not_reported_at_a_wrong_order():
    eng = se.ENGINES["v6"]
    r = se.render_case("v6", "cold_start", "engine_bay", seed=23)
    hints = {"cylinders": eng.cylinders, "idle_rpm": float(eng.idle_rpm), "redline_rpm": float(eng.redline_rpm), "kind": "cold_start"}
    res = rpm.track(r.audio.astype(float), SR, hints)
    i = np.flatnonzero(np.isfinite(res["rpm"]))
    idx = np.clip((res["times"] * SR).astype(int), 0, len(r.rpm) - 1)
    assert np.abs(np.diff(np.log(res["rpm"][i[:40]]))).max() < rpm.FIRE_STEP
    assert np.abs(res["rpm"][i[:40]] / r.rpm[idx[i[:40]]] - 1.0).max() < 0.1
    assert res["times"][i[0]] - np.argmax(r.state[idx] == 2) * rpm.HOP_S < 0.2


def test_a_quiet_stretch_tracked_at_idle_and_dropped_by_level_is_reported():
    r = se.render_case("i4", "idle", "engine_bay", seed=4, dur=10.0)
    t = np.arange(len(r.audio)) / SR
    quiet = r.audio.astype(float) * np.interp(t, [0.0, 4.0, 4.5, 10.0], [10 ** (-8 / 20), 10 ** (-8 / 20), 1.0, 1.0])
    res = rpm.track(quiet, SR, dict(HINTS, kind="idle"))
    start, end = res["info"]["level_cut"]
    assert 3.5 < start < 4.6 and end == 0.0 and not res["info"]["warnings"]
    assert rpm.track(r.audio.astype(float), SR, dict(HINTS, kind="idle"))["info"]["level_cut"] == [0.0, 0.0]


def test_the_remedy_for_an_ambiguous_order_is_anchors_once_a_range_is_stated():
    info = {"alternatives": [{"extra_cost": 0.4, "rpm_factor": 0.5}]}
    assert "Pin it with rpm_hint or anchors" in rpm._warnings(info, dict(HINTS, kind="rev"))[0]
    assert "add anchors" in rpm._warnings(info, dict(HINTS, kind="rev", rpm_min=800.0, rpm_max=6500.0))[0]


V8 = {"cylinders": 8, "layout": "v8_cross", "idle_rpm": float(se.ENGINES["v8_cross"].idle_rpm),
      "redline_rpm": float(se.ENGINES["v8_cross"].redline_rpm)}


def truth_points(r, spacing, scale=1.0):
    return [[float(t), scale * float(r.rpm[int(t * SR)])] for t in np.arange(0.05, len(r.audio) / SR - 0.05, spacing)
            if r.state[int(t * SR)] == 2]


def test_a_guide_decides_the_engine_order_and_the_signal_the_exact_rpm():
    r = se.render_case("v8_cross", "rev", "exhaust", seed=1)
    y = r.audio.astype(float)
    free = rpm.track(y, SR, dict(V8, kind="rev"))
    guided = rpm.track(y, SR, dict(V8, kind="rev", anchors=truth_points(r, 0.2, scale=1.03), guide=True))    # a guide 3 % high
    assert wrong_pct(free, r) > 15.0 and wrong_pct(guided, r) < 3.0
    assert guided["info"]["guided"] and not guided["info"]["warnings"] and np.isfinite(guided["rpm"]).mean() > 0.8
    idx = np.clip((guided["times"] * SR).astype(int), 0, len(r.rpm) - 1)
    own = np.isfinite(guided["rpm"]) & ~guided["filled"] & (r.state[idx] == 2)
    curve = 2.0 ** rpm.guide_curve(guided["times"], truth_points(r, 0.2, scale=1.03))
    assert np.median(np.abs(guided["rpm"][own] / r.rpm[idx][own] - 1)) < 0.25 * np.median(np.abs(curve[own] / r.rpm[idx][own] - 1))
    half = rpm.track(y, SR, dict(V8, kind="rev", anchors=truth_points(r, 0.2, scale=0.5), guide=True))
    both = np.isfinite(half["rpm"]) & own
    assert abs(np.median(half["rpm"][both] / guided["rpm"][both]) - 0.5) < 0.02        # a guide a whole ratio off is followed
    with pytest.raises(ValueError, match="guide needs anchors"):
        rpm.track(y, SR, dict(V8, kind="rev", guide=True))
    part = [a for a in truth_points(r, 0.2) if 2.0 <= a[0] <= 4.0]                    # a guide says nothing beyond its ends
    seen = np.isfinite(rpm.track(y, SR, dict(V8, kind="rev", anchors=part, guide=True))["rpm"])
    inside = (guided["times"] >= part[0][0] - 0.1) & (guided["times"] <= part[-1][0] + 0.1)
    assert seen[inside].mean() > 0.8 and not seen[~inside].any()


def test_the_guide_curve_passes_through_its_anchors_without_overshoot_and_is_level_beyond_them():
    t = np.arange(0, 6, 0.01)
    c = rpm.guide_curve(t, [[2.0, 3000], [1.0, 1000], [2.5, 3000], [4.0, 800]])
    assert np.allclose(2 ** c[[100, 200, 250, 400]], [1000, 3000, 3000, 800])
    assert c.max() <= np.log2(3000) + 1e-9 and c.min() >= np.log2(800) - 1e-9
    assert np.allclose(2 ** c[:100], 1000) and np.allclose(2 ** c[400:], 800)
    assert np.allclose(2 ** rpm.guide_curve(t, [[3.0, 900]]), 900)


def test_a_guided_clip_takes_the_curve_only_between_frames_in_which_the_engine_was_followed():
    r = se.render_steady("i4", 3000.0, 0.5, "exhaust", dur=6.0)
    y = r.audio.astype(float)
    rng = np.random.default_rng(3)
    y[2 * SR:3 * SR] += 8.0 * rng.standard_normal(SR) * np.sqrt(np.mean(y ** 2))      # a second the follower cannot hold
    y[5 * SR:] = 0.3 * rng.standard_normal(SR) * np.sqrt(np.mean(y[:SR] ** 2))        # and a last second with no engine
    hints = dict(HINTS, kind="hold", anchors=[[1.0, 3000.0]], guide=True)
    res = rpm.track(y, SR, hints)
    t = res["times"]
    buried, gone = (t > 2.2) & (t < 2.8), t > 5.2
    assert res["filled"][buried].mean() > 0.5 and np.allclose(res["rpm"][res["filled"]], 3000.0)
    assert np.all(res["confidence"][res["filled"]] == rpm.GUIDE_FILL_CONF) and rpm.GUIDE_FILL_CONF < 0.5
    assert not np.isfinite(res["rpm"][gone]).any() and not res["filled"][gone].any()
    noise = rpm.track(0.1 * rng.standard_normal(4 * SR), SR, hints)
    assert not np.isfinite(noise["rpm"]).any() and not noise["filled"].any()


def test_a_guided_clip_takes_nothing_from_the_curve_where_the_engine_is_off_between_followed_stretches():
    r = se.render_steady("i4", 3000.0, 0.5, "exhaust", dur=6.0)
    y = r.audio.astype(float)
    y[4 * SR:5 * SR] = 1e-4 * np.sqrt(np.mean(y ** 2)) * np.random.default_rng(3).standard_normal(SR)
    anchors = [[float(t), 3000.0] for t in np.arange(0.1, 6.0, 0.2)]
    res = rpm.track(y, SR, dict(HINTS, kind="rev", anchors=anchors, guide=True))
    t = res["times"]
    assert not np.isfinite(res["rpm"][(t > 4.2) & (t < 4.8)]).any() and np.isfinite(res["rpm"][(t > 5.2) & (t < 5.8)]).mean() > 0.8


def test_a_reading_out_of_reach_of_the_guide_is_dropped_and_not_replaced_by_the_curve():
    r = se.render_case("v10", "rev", "exhaust", seed=1)
    eng = se.ENGINES["v10"]
    hints = {"cylinders": 10, "layout": "v10", "idle_rpm": float(eng.idle_rpm), "redline_rpm": float(eng.redline_rpm), "kind": "rev"}
    y = r.audio.astype(float)
    true = rpm.track(y, SR, dict(hints, anchors=truth_points(r, 0.2), guide=True))
    double = rpm.track(y, SR, dict(hints, anchors=truth_points(r, 0.2, scale=2.0), guide=True))   # a V10 has no order at 2.5 per cycle
    assert np.isfinite(true["rpm"]).mean() > 0.9 and np.isfinite(double["rpm"]).mean() < 0.05


def test_a_guided_hold_that_steps_between_levels_is_not_forced_onto_the_line_between_its_anchors():
    r = se.render_case("i4", "hold", "exhaust", seed=1)
    y = r.audio.astype(float)
    res = rpm.track(y, SR, dict(HINTS, kind="hold", anchors=truth_points(r, 1.0), guide=True))
    assert wrong_pct(res, r) < 5.0 and np.isfinite(res["rpm"]).mean() > 0.9


def test_an_anchor_outside_a_guided_hold_still_counts_as_used_and_no_steady_clip_warning_is_given(steady):
    res = rpm.track(steady.audio.astype(float), SR, dict(HINTS, kind="hold", anchors=[[30.0, 3000.0]], guide=True))
    assert abs(np.nanmedian(res["rpm"]) / 3000.0 - 1.0) < 0.02
    assert res["info"]["anchors_used"] == [[30.0, 3000.0]] and not res["info"]["anchors_unused"]
    assert not res["info"]["warnings"]


def test_a_guided_cold_start_is_not_tracked_before_the_engine_fires():
    r = se.render_case("i4", "cold_start", "exhaust", seed=1)
    res = rpm.track(r.audio.astype(float), SR, dict(HINTS, kind="cold_start", anchors=truth_points(r, 0.2), guide=True))
    idx = np.clip((res["times"] * SR).astype(int), 0, len(r.rpm) - 1)
    run = r.state[idx] == 2
    assert np.isfinite(res["rpm"][run]).mean() > 0.9 and not np.isfinite(res["rpm"][~run]).any()
    assert wrong_pct(res, r) < 2.0


@pytest.fixture(scope="module")
def lost():
    """A rev of a boxer heard in the cabin, which the tracker reads at a wrong engine order most of the time."""
    e = se.ENGINES["boxer4"]
    hints = {"cylinders": 4, "layout": "boxer4", "idle_rpm": e.idle_rpm, "redline_rpm": e.redline_rpm, "kind": "rev"}
    return se.render_case("boxer4", "rev", "interior", seed=2, peaks=(0.5, 0.9)), hints


def test_a_draft_follows_a_rev_the_tracker_loses(lost):
    r, hints = lost
    y = r.audio.astype(float)
    assert wrong_pct(rpm.track(y, SR, hints), r) > 50.0
    times, draft = rpm.draft_guide(y, SR, hints)
    assert wrong_pct({"times": times, "rpm": draft}, r) < 10.0
    points = np.array(rpm.guide_points(times, draft))
    line = np.exp(np.interp(times, points[:, 0], np.log(points[:, 1])))
    assert (np.abs(np.log(line / draft)) < 0.03).mean() > 0.95 and len(points) < 8 * times[-1]
    assert np.diff(points[:, 0]).min() > 0.0 and np.diff(points[:, 0]).max() < 0.51


def test_anchors_and_a_stated_range_pin_the_draft(lost):
    r, hints = lost
    y = r.audio.astype(float)
    anchors = [[t, 0.5 * float(r.rpm[int(t * SR)])] for t in (2.0, 2.5)]
    times, draft = rpm.draft_guide(y, SR, dict(hints, anchors=anchors))
    for t, v in anchors:
        assert abs(draft[np.argmin(np.abs(times - t))] / v - 1.0) < 0.05
    times, draft = rpm.draft_guide(y, SR, dict(hints, rpm_min=1000.0, rpm_max=2000.0))
    assert draft.min() >= 949.0 and draft.max() <= 2101.0


def test_a_draft_of_silence_or_of_next_to_nothing_is_empty_or_harmless():
    for y in (np.zeros(0), np.zeros(SR), np.full(SR, np.nan)):
        times, draft = rpm.draft_guide(y, SR, dict(HINTS, kind="rev"))
        assert len(times) == len(draft) and not np.isfinite(draft).any() and rpm.guide_points(times, draft) == []
    times, draft = rpm.draft_guide(np.random.default_rng(0).standard_normal(SR // 20), SR, dict(HINTS, kind="rev"))
    assert np.isfinite(draft).all() and len(rpm.guide_points(times, draft)) == 2
