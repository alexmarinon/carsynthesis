import numpy as np
import pytest
from scipy import signal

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


def jittered(clip, kind, sigma=0.005, seed=1):
    """The clip as a tracker would hand it over: every 10 ms frame off by a random half per cent."""
    noise = np.random.default_rng(seed).standard_normal(len(clip["rpm"]))
    return dict(clip, rpm=clip["rpm"] * np.exp(sigma * noise), kind=kind)


def cycle_harmonics_db(res, count=80):
    audio, n = np.asarray(res["audio"], float), res["n_cycles"]
    return 20 * np.log10(np.abs(np.fft.rfft(audio))[n::n][:count] / len(audio) + 1e-9)


@pytest.fixture(scope="module")
def hold():
    return clip_of(se.render_steady("i4", 3000.0, 0.5, "exhaust", dur=5.0), "hold", "hold")


@pytest.fixture(scope="module")
def blips():
    return clip_of(se.render_case("i4", "rev", "exhaust", seed=4, peaks=(0.5, 0.9)), "rev", "blips")


@pytest.fixture(scope="module")
def levels():
    return se.render_case("i4", "hold", "exhaust", seed=2)


def check(res, target):
    audio, n = np.asarray(res["audio"], float), res["n_cycles"]
    assert abs(len(audio) - n * 120.0 / target * SR) <= 1.0
    assert CFG["min_s"] - 0.05 <= len(audio) / SR <= CFG["max_s"] + 0.05
    m = quality.measure(audio, SR, target, n)
    assert abs(m["rpm_err_pct"]) < 0.25 and m["seam"] < 1.8
    meta = res["meta"]
    assert abs(meta["source_seconds"] - meta["distinct_cycles"] * 120.0 / target) <= 60.0 / target
    assert isinstance(meta["distinct_cycles"], int) and 0.0 <= meta["other_direction"] <= 1.0
    return m


def test_steady_material_is_looped_as_it_is(hold):
    res = loops.build_loop([hold], 3000.0, "on", dict(HINTS), dict(CFG))
    check(res, 3000.0)
    meta = res["meta"]
    assert meta["planner"] == "runs" and meta["sources"] == ["hold"]
    assert meta["source_seconds"] > 1.0 and meta["max_shift"] < 0.03
    assert meta["distinct_cycles"] == res["n_cycles"] and meta["other_direction"] == 0.0


@pytest.mark.parametrize("kind", ["idle", "hold"])
def test_frame_jitter_does_not_shred_a_steady_clip(hold, kind):
    assert loops.STEADY_KINDS == ("idle", "hold", "pull", "coast")
    clip = jittered(hold, kind)
    for load in ("on", "any"):
        res = loops.build_loop([clip], 3000.0, load, dict(HINTS), dict(CFG))
        check(res, 3000.0)
        assert res["meta"]["planner"] == "runs" and res["meta"]["source_seconds"] > 1.0
        assert res["meta"]["other_direction"] == 0.0
    assert loops.build_loop([clip], 3000.0, "off", dict(HINTS), dict(CFG)) is None
    for sigma, seed in ((0.005, 1), (0.01, 2)):
        on, off = (loops._Track(jittered(hold, kind, sigma, seed), 3000.0, load).matches for load in ("on", "off"))
        assert len(loops._runs(on)) == 1 and not off.any()


@pytest.mark.parametrize("kind", ["hold", "idle", "driving", "rev", None])
def test_a_steady_clip_has_no_closed_throttle_material(hold, kind):
    assert loops.build_loop([dict(hold, kind=kind)], 3000.0, "off", dict(HINTS), dict(CFG)) is None


def test_a_wobbling_track_counts_as_held_only_under_a_steady_label():
    t = np.arange(0.0, 3.0, loops.GRID_S)
    dev = np.interp(t, t[::10], 0.01 * np.random.default_rng(1).standard_normal(300))
    for kind in ("idle", "hold"):
        assert loops._direction_mask(dev, "on", kind).all() and not loops._direction_mask(dev, "off", kind).any()
    for kind in ("rev", "sweep", "limiter", "cold_start", "driving", None):
        on, off = (loops._direction_mask(dev, load, kind) for load in ("on", "off"))
        assert on.mean() < 0.5 and off.mean() < 0.2 and not (on & off).any()


def test_the_falls_of_a_hold_between_levels_are_closed_throttle_material(levels):
    clip = clip_of(levels, "hold", "levels")
    on, off = (loops._Track(clip, 2700.0, load) for load in ("on", "off"))
    at, ln = (on.grid * SR).astype(int), np.log(levels.rpm.astype(float))
    rate = (ln[np.minimum(at + SR // 50, len(ln) - 1)] - ln[np.maximum(at - SR // 50, 0)]) / 0.04
    falling, level = rate < -2 * loops.STEADY_RATE, np.abs(rate) < 0.5 * loops.STEADY_RATE
    assert on.matches[falling].mean() < 0.05 and off.matches[falling].mean() > 0.9
    assert on.matches[level].all() and not off.matches[level].any()
    for source in (clip, jittered(clip, "hold")):
        for target in (2700.0, 3900.0):
            res = loops.build_loop([source], target, "off", dict(HINTS), dict(CFG))
            check(res, target)
            assert res["meta"]["other_direction"] < 0.5


@pytest.mark.parametrize("kind", ["idle", "hold"])
def test_a_swing_too_quick_for_the_longest_span_is_not_filed_as_a_fall(kind):
    t = np.arange(0.0, 8.0, loops.GRID_S)
    core = (t > 1.0) & (t < 7.0)
    for hz, depth in ((1.8, 0.12), (2.0, 0.08), (2.0, 0.12), (2.5, 0.12), (3.0, 0.08), (4.0, 0.12)):
        dev = depth * np.sin(2 * np.pi * hz * t)
        rising = core & (np.gradient(dev, loops.GRID_S) > 2 * loops.STEADY_RATE)
        assert rising.any() and not loops._direction_mask(dev, "off", kind)[rising].any()
    dev = 0.08 * np.sin(2 * np.pi * 1.0 * t)
    rate = np.gradient(dev, loops.GRID_S)
    off = loops._direction_mask(dev, "off", kind)
    assert off[core & (rate < -2 * loops.STEADY_RATE)].mean() > 0.25 and not off[core & (rate > 0)].any()


@pytest.mark.parametrize("kind", ["rev", "sweep", "driving", None])
def test_the_turn_of_a_rev_is_placed_within_the_slope_span(kind):
    t = np.arange(0.0, 3.0, loops.GRID_S)
    dev = np.where(t < 2.5, 0.1 * t, 0.25 - 2.0 * (t - 2.5))
    on, off = (loops._direction_mask(dev, load, kind) for load in ("on", "off"))
    assert on[t < 2.45].all() and not on[t > 2.5].any()
    assert not off[t < 2.5].any() and off[(t > 2.56) & (t < 2.95)].all()


@pytest.mark.parametrize("kind", ["rev", "sweep", "driving", None])
def test_the_fall_between_two_quick_blips_is_closed_throttle(kind):
    t = np.arange(0.0, 2.0, loops.GRID_S)
    dev = np.interp(t, [0.0, 0.5, 0.7, 0.9, 1.1, 1.3, 2.0], [0.0, 0.0, 0.4, 0.1, 0.5, 0.0, 0.0])
    on, off = (loops._direction_mask(dev, load, kind) for load in ("on", "off"))
    fall, rise = (t > 0.76) & (t < 0.84), (t > 0.96) & (t < 1.04)
    assert off[fall].all() and not on[fall].any()
    assert on[rise].all() and not off[rise].any()
    assert on[t < 0.44].all() and on[t > 1.36].all()


def test_the_idle_before_a_blip_is_steady_material(blips):
    res = loops.build_loop([blips], 850.0, "on", dict(HINTS), dict(CFG))
    check(res, 850.0)
    assert res["meta"]["planner"] == "runs" and res["meta"]["source_seconds"] > 1.0
    assert res["meta"]["other_direction"] == 0.0
    for clip in (jittered(blips, "rev"), jittered(blips, "rev", 0.01, 2)):
        check(loops.build_loop([clip], 850.0, "on", dict(HINTS), dict(CFG)), 850.0)


@pytest.mark.parametrize("kind", ["limiter", "rev", None])
def test_the_bounce_of_a_limiter_is_not_a_hold(kind):
    tooth = (11.0 * np.arange(0.0, 2.0, loops.GRID_S)) % 1.0
    dev = -0.035 * np.minimum(tooth / 0.25, (1.0 - tooth) / 0.75)
    held = loops._runs(loops._direction_mask(dev, "on", kind))
    assert np.max(held[:, 1] - held[:, 0]) * loops.GRID_S < 0.1 * loops.STEADY_RUN_S


def test_the_track_alone_tells_nearly_all_of_what_the_builder_takes(blips):
    frames = np.rint(blips["times"] / loops.GRID_S).astype(int)
    for load in ("on", "off"):
        told = loops.load_matches(blips["times"], blips["rpm"], load, "rev", len(blips["y"]) / SR)
        taken = loops._Track(blips, 2500.0, load).matches[frames]
        assert told.sum() > 50 and np.mean(told != taken) < 0.05
    assert loops.load_matches(blips["times"], blips["rpm"], "any", "rev").sum() == np.isfinite(blips["rpm"]).sum()


def test_blips_give_on_and_off_loops(blips):
    for load in ("on", "off"):
        res = loops.build_loop([blips], 2500.0, load, dict(HINTS), dict(CFG))
        check(res, 2500.0)
        meta = res["meta"]
        assert meta["planner"] == "grains" and meta["distinct_cycles"] >= loops.MIN_ROTATION
        assert meta["other_direction"] < 0.5


def test_material_of_the_other_direction_is_reported(blips):
    on = loops.build_loop([blips], 2000.0, "on", dict(HINTS), dict(CFG))
    check(on, 2000.0)
    assert on["meta"]["other_direction"] > 0.5
    for target, load in ((2000.0, "off"), (3500.0, "on"), (850.0, "any")):
        assert loops.build_loop([blips], target, load, dict(HINTS), dict(CFG))["meta"]["other_direction"] == 0.0


def test_a_hold_off_the_target_is_not_cut_to_a_few_cycles():
    clip = clip_of(se.render_steady("i4", 3120.0, 0.5, "exhaust", dur=5.0), "hold", "hold")
    res = loops.build_loop([clip], 3000.0, "on", dict(HINTS), dict(CFG))
    check(res, 3000.0)
    audio, n = np.asarray(res["audio"], float), res["n_cycles"]
    assert res["meta"]["planner"] == "grains" and res["meta"]["distinct_cycles"] >= 5 * loops.MIN_ROTATION
    repeat = np.roll(audio, int(round(loops.MIN_ROTATION * len(audio) / n)))
    assert np.sum(audio * repeat) / np.sum(audio * audio) < 0.999


def test_material_to_one_side_of_the_target_is_not_extrapolated(hold):
    clip = clip_of(se.render_steady("i4", 3150.0, 0.5, "exhaust", dur=5.0, wander=0.0), "hold", "hold")
    res = loops.build_loop([clip], 3000.0, "on", dict(HINTS), dict(CFG))
    check(res, 3000.0)
    want = cycle_harmonics_db(loops.build_loop([hold], 3000.0, "on", dict(HINTS), dict(CFG)))
    weight = 10 ** (want / 20)
    assert np.sum(weight * np.abs(cycle_harmonics_db(res) - want)) / np.sum(weight) < 2.0


def test_a_long_run_read_in_blocks_gives_the_same_loop(hold, blips, monkeypatch):
    jobs = [(hold, 3000.0, "on"), (blips, 2500.0, "on"), (blips, 2500.0, "off")]
    whole = [loops.build_loop([dict(c)], t, ld, dict(HINTS), dict(CFG))["audio"] for c, t, ld in jobs]
    monkeypatch.setattr(loops, "FOLLOW_BLOCK", 1 << 12)
    for want, (c, t, ld) in zip(whole, jobs):
        got = loops.build_loop([dict(c)], t, ld, dict(HINTS), dict(CFG))["audio"]
        assert len(got) == len(want) and np.max(np.abs(got.astype(float) - want)) < 1e-6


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


def test_source_played_twice_is_counted_once():
    clips = [clip_of(se.render_steady("i4", rpm, 0.5, "exhaust", dur=0.8, seed=seed), "hold", name)
             for rpm, seed, name in ((3000.0, 50, "a"), (3012.0, 51, "b"))]
    res = loops.build_loop(clips, 3000.0, "on", HINTS, {"min_s": 2.0, "max_s": 4.0})
    assert res["n_cycles"] > 40 and res["meta"]["distinct_cycles"] <= 40 and res["meta"]["source_seconds"] <= 1.6
    assert loops._distinct([(0, 0.0, 2.0), (0, 1.5, 3.0), (1, 0.0, 1.0), (0, 0.0, 2.0)]) == 4.0


@pytest.mark.parametrize("engine,seed,target", [("i6", 1, 1800.0), ("i6", 3, 2100.0), ("i4", 3, 2100.0), ("v8_cross", 2, 1700.0)])
def test_a_loop_split_in_half_reports_exactly_half(engine, seed, target):
    eng = se.ENGINES[engine]
    hints = {"cylinders": eng.cylinders, "idle_rpm": eng.idle_rpm, "redline_rpm": eng.redline_rpm}
    clip = clip_of(se.render_case(engine, "hold", "exhaust", seed=seed), "hold", "hold")
    meta = loops.build_loop([clip], target, "off", hints, dict(CFG))["meta"]
    assert meta["other_direction"] == 0.5 and quality.OTHER_DIRECTION_WARN == 0.5


def test_the_steadiest_stretch_of_a_long_idle_is_not_played_twice():
    clip = clip_of(se.render_case("i4", "idle", "engine_bay", seed=2), "idle", "idle")
    res = loops.build_loop([clip], 840.0, "any", dict(HINTS), {"min_s": 2.0, "max_s": 4.0})
    assert res["meta"]["planner"] == "runs" and res["meta"]["segments"] == 1
    assert res["meta"]["distinct_cycles"] == res["n_cycles"]



def comes_round(y, n):
    """Likeness of what differs from the mean cycle with itself some cycles later, at the worst distance."""
    x = np.interp(np.arange(n * 512) / 512 * len(y) / n, np.arange(len(y) + 1), np.append(y, y[0])).reshape(n, 512)
    r = x - x.mean(0)
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    return max(np.mean([r[i] @ r[(i + k) % n] for i in range(n)]) for k in range(2, n // 2))


def test_variety_does_not_let_a_short_pattern_come_round(blips):
    cfg = {"min_s": 2.0, "max_s": 3.0}
    plain = loops.build_loop([blips], 3000.0, "off", {}, cfg)
    mixed = loops.build_loop([blips], 3000.0, "off", {}, {**cfg, "variety_s": 1.5})
    assert mixed["meta"]["planner"] == "texture" and mixed["meta"]["distinct_cycles"] >= plain["meta"]["distinct_cycles"]
    assert comes_round(plain["audio"], plain["n_cycles"]) > 0.95 and comes_round(mixed["audio"], mixed["n_cycles"]) < 0.8
    assert abs(quality.measured_rpm(mixed["audio"], SR, 3000.0) / 3000.0 - 1) < 0.0025
    assert quality.seam_metrics(mixed["audio"], SR)["seam_flux_ratio"] < quality.SEAM_WARN
    again = loops.build_loop([blips], 3000.0, "off", {}, {**cfg, "variety_s": 1.5})
    assert np.array_equal(mixed["audio"], again["audio"])


def test_a_pop_in_one_recorded_cycle_does_not_come_round(blips, monkeypatch):
    cfg = {"min_s": 2.0, "max_s": 3.0, "variety_s": 1.5}
    rpm, y = blips["rpm"], blips["y"].copy()
    falling = np.flatnonzero((np.abs(rpm - 3000) < 60) & (np.gradient(rpm) < 0))
    at = int(blips["times"][falling[len(falling) // 2]] * SR)
    y[at:at + 240] += 6 * np.std(y) * np.hanning(240) * np.sin(np.arange(240) * 2 * np.pi * 1200 / SR)

    def stands_out(y):
        """The highest peak above 300 Hz of any cycle against that of the usual one."""
        x = loops.build_loop([dict(blips, y=y)], 3000.0, "off", {}, cfg)["audio"]
        high = np.abs(np.fft.irfft(np.fft.rfft(x) * (np.fft.rfftfreq(len(x), 1 / SR) > 300), len(x)))
        peaks = high[:len(high) // 1920 * 1920].reshape(-1, 1920).max(1)
        return peaks.max() / np.median(peaks)

    assert stands_out(blips["y"]) < 1.7 and stands_out(y) < 1.7
    monkeypatch.setattr(loops, "POP_DB", 99.0)
    monkeypatch.setattr(loops, "TICK_DB", 99.0)
    assert stands_out(y) > 3.0


def test_a_loop_of_few_cycles_is_not_played_in_one_fixed_order(blips):
    part = (blips["times"] >= 2.2) & (blips["times"] < 3.0)
    one = dict(blips, y=blips["y"][int(2.2 * SR):int(3.0 * SR)], times=blips["times"][part] - 2.2, rpm=blips["rpm"][part])
    loop = loops.build_loop([one], 3000.0, "off", {}, {"min_s": 2.0, "max_s": 3.0, "variety_s": 1.5})
    assert loop["meta"]["planner"] == "texture" and loop["meta"]["distinct_cycles"] <= 10
    assert comes_round(loop["audio"], loop["n_cycles"]) < 0.3


def test_a_steady_loop_is_cut_where_its_ends_meet_in_level(hold):
    y, t = hold["y"], np.arange(len(hold["y"])) / SR
    swell = 10 ** (6 * np.sin(2 * np.pi * t / 5.0) / 20)
    high = signal.sosfiltfilt(signal.butter(2, 300, "high", fs=SR, output="sos"), y)
    res = loops.build_loop([dict(hold, y=y - high + high * swell)], 3000.0, "on", {}, dict(CFG))
    assert abs(quality.wrap_step_db(res["audio"], SR, res["n_cycles"])[0]) < 1.5


def test_a_treble_tick_is_found_by_its_own_cycle(blips, monkeypatch):
    cfg = {"min_s": 2.0, "max_s": 3.0, "variety_s": 1.5}
    rpm, y = blips["rpm"], blips["y"].copy()
    treble = signal.sosfiltfilt(signal.butter(4, 2000, "high", fs=SR, output="sos"), y)
    falling = np.flatnonzero((np.abs(rpm - 3000) < 60) & (np.gradient(rpm) < 0))
    at = int(blips["times"][falling[len(falling) // 2]] * SR)
    y[at:at + 96] += 12 * np.std(treble[at - 960:at + 960]) * np.hanning(96) * np.sin(np.arange(96) * 2 * np.pi * 4000 / SR)

    def tick(y):
        x = loops.build_loop([dict(blips, y=y)], 3000.0, "off", {}, cfg)["audio"]
        high = np.fft.irfft(np.fft.rfft(x) * (np.fft.rfftfreq(len(x), 1 / SR) > 2000), len(x)) ** 2
        level = 10 * np.log10(np.convolve(high, np.ones(96) / 96, "same") + 1e-18)
        peaks = level[:len(level) // 1920 * 1920].reshape(-1, 1920).max(1)
        return peaks.max() - np.median(peaks)

    clean = tick(blips["y"])
    assert tick(y) < clean + 2.0
    monkeypatch.setattr(loops, "TICK_DB", 99.0)
    assert tick(y) > clean + 4.0


def test_a_level_step_is_found_where_the_ends_meet_even_after_a_turn():
    n, per = 24, int(120 / 850 * SR)
    ramp = 10 ** (np.linspace(-3, 3, n * per) / 20) * np.random.default_rng(1).standard_normal(n * per)
    for turned in (0.0, 0.3, 0.6, 0.9):
        assert quality.wrap_step_db(np.roll(ramp, int(turned * per)), SR, n)[0] < -4.0
    assert abs(quality.wrap_step_db(np.random.default_rng(1).standard_normal(n * per), SR, n)[0]) < 1.0


def test_a_long_held_clip_gives_the_stretch_that_swells_least_to_the_ear():
    r = se.render_steady("i4", 3000.0, 0.5, "exhaust", dur=16.0)
    t = np.arange(len(r.audio)) / SR
    high = signal.sosfiltfilt(signal.butter(4, 125.0, "high", fs=SR, output="sos"), r.audio.astype(float))
    swell = np.where(t < 11.0, 10 ** (3.0 * np.sin(2 * np.pi * t / 3.0) / 20), 1.0)
    clip = dict(clip_of(r, "hold", "h"), y=r.audio + high * (swell - 1))
    res = loops.build_loop([clip], 3000.0, "on", HINTS, CFG)
    y = signal.sosfilt(signal.butter(4, 125.0, "high", fs=SR, output="sos"), np.tile(res["audio"], 2))[len(res["audio"]):]
    level = 10 * np.log10(np.convolve(y ** 2, np.hanning(SR // 2), "valid"))
    assert np.ptp(level) < 1.5


def test_a_loop_that_is_mostly_hum_keeps_the_level_of_its_source(hold):
    t = np.arange(len(hold["y"])) / SR
    hum = np.sin(2 * np.pi * 50.0 * t) * (1 + 0.3 * np.sin(2 * np.pi * 0.4 * t))
    y = 0.1 * hold["y"] / np.std(hold["y"]) + 0.5 * hum
    res = loops.build_loop([dict(hold, y=y)], 3000.0, "on", HINTS, CFG)
    assert abs(20 * np.log10(np.std(res["audio"]) / np.std(y))) < 1.0


def test_a_clip_followed_once_gives_the_loops_it_gives_afresh(blips):
    kept = dict(blips)
    for target, load in ((3000.0, "on"), (3000.0, "off"), (2500.0, "off")):
        a, b = (loops.build_loop([c], target, load, HINTS, CFG) for c in (kept, dict(blips)))
        assert np.array_equal(a["audio"], b["audio"])
    other = {k: v for k, v in blips.items() if k != "followed"}
    a, b = (loops.build_loop([dict(c, y=blips["y"][::-1].copy())], 2500.0, "off", HINTS, CFG) for c in (kept, other))
    assert np.array_equal(a["audio"], b["audio"])                                         # a copy with other audio is followed anew


def test_a_spliced_loop_is_evened_out_band_by_band_and_stays_seamless(hold):
    n, per_cycle = 3 * SR, SR // 25
    t = np.arange(n) / SR
    low, high = np.sin(2 * np.pi * 50 * t), 0.3 * np.sin(2 * np.pi * 1000 * t)
    swell = 10 ** (4 * np.sin(2 * np.pi * t / 1.5) / 20)
    burble = 1 + 0.5 * np.sin(2 * np.pi * 25 * t)
    y = (low / swell + high * swell) * burble
    out = loops._even_out(y, SR, per_cycle)
    level = lambda x, a, b: 10 * np.log10([np.mean(np.abs(np.fft.irfft(np.fft.rfft(x) * ((f := np.fft.rfftfreq(n, 1 / SR)) > a) * (f < b), n))[i:i + SR // 5] ** 2) for i in range(0, n, SR // 5)])
    for a, b in ((0, 300), (300, 5000)):
        assert np.ptp(level(y, a, b)) > 6.0 and np.ptp(level(out, a, b)) < 3.0
    assert abs(out[0] - out[-1]) < 2 * np.abs(np.diff(out)).max()
    beat = lambda x: np.abs(np.fft.rfft(np.abs(x)))[25 * 3] / np.abs(np.fft.rfft(np.abs(x)))[0]
    assert abs(beat(out) / beat(y) - 1) < 0.05                       # what comes round with the engine cycle is left alone


def test_two_idles_joined_into_one_loop_do_not_take_turns(hold):
    treble = lambda x: signal.sosfilt(signal.butter(4, 1000, "high", fs=SR, output="sos"), x)
    y, frames = hold["y"], int(1.4 / (hold["times"][1] - hold["times"][0]))
    dull = y - 0.6 * signal.sosfiltfilt(signal.butter(2, 400, "high", fs=SR, output="sos"), y)
    part = lambda x, a, name: dict(hold, id=name, y=x[a:a + int(1.4 * SR)], times=hold["times"][:frames], rpm=hold["rpm"][:frames])
    res = loops.build_loop([part(y, 0, "a"), part(dull, 2 * SR, "b")], 3000.0, "any", {}, {"min_s": 2.0, "max_s": 2.6})
    assert res["meta"]["planner"] == "runs" and len(res["meta"]["sources"]) == 2
    high, n = treble(np.tile(res["audio"], 2)), len(res["audio"])
    level = [20 * np.log10(np.std(high[i:i + SR // 5])) for i in range(n, 2 * n - SR // 5, SR // 10)]
    apart = 20 * np.log10(np.std(treble(y)) / np.std(treble(dull)))
    assert apart > 6.0 and np.ptp(level) < 0.5 * apart
