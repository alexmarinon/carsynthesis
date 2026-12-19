import numpy as np

from carsynth import loops, manifest, pipeline

HOP = 0.01
CAR = """
car: {{name: Test Car}}
engine: {{layout: i4, idle_rpm: 850, redline_rpm: 7000}}
clips:
{clips}
{rest}
"""


def car(tmp_path, clips, rest=""):
    (tmp_path / "raw").mkdir(exist_ok=True)
    lines = []
    for name, position, kind in clips:
        (tmp_path / "raw" / f"{name}.mp3").write_bytes(b"x")
        lines.append(f"  - {{file: raw/{name}.mp3, position: {position}, kind: {kind}}}")
    (tmp_path / "car.yaml").write_text(CAR.format(clips="\n".join(lines), rest=rest))
    return manifest.load(tmp_path)


def tracked(man, name, rpm):
    clip = next(c for c in man.clips if c.id == name)
    rpm = np.asarray(rpm, float)
    times = np.arange(len(rpm)) * HOP
    conf = np.where(np.isfinite(rpm), 1.0, 0.0)
    return pipeline.Tracked(clip, np.zeros(len(rpm) * int(HOP * pipeline.SR)), times, rpm, conf, {})


def flat(rpm, seconds):
    return np.full(int(seconds / HOP), float(rpm))


def test_jump_across_a_dropout_is_caught():
    gap = np.full(5, np.nan)
    assert pipeline._jumps(np.arange(405) * HOP, np.concatenate([flat(2000, 2), gap, flat(4000, 2)]), HOP)
    assert pipeline._jumps(np.arange(405) * HOP, np.concatenate([flat(4000, 2), gap, flat(2000, 2)]), HOP)
    assert pipeline._jumps(np.arange(400) * HOP, np.concatenate([flat(2000, 2), flat(3000, 2)]), HOP)


def test_a_fast_rev_across_a_dropout_is_not_a_jump():
    t = np.arange(300) * HOP
    rpm = 900.0 * np.exp(np.clip(5.0 * (t - 1.0), 0.0, 1.8))
    rpm[110:125] = np.nan
    assert not pipeline._jumps(t, rpm, HOP)


def test_wrong_idle_and_over_redline_put_the_track_in_doubt(tmp_path):
    man = car(tmp_path, [("idle", "exhaust", "idle"), ("revs", "exhaust", "rev")])
    w, doubt = pipeline.clip_warnings(man, tracked(man, "idle", flat(1700, 5)))
    assert any("Tracked idle is 1700" in d for d in doubt) and set(doubt) <= set(w)
    w, doubt = pipeline.clip_warnings(man, tracked(man, "revs", np.concatenate([flat(900, 2), np.linspace(900, 8200, 300), flat(8200, 1)])))
    assert any("above the stated redline" in d for d in doubt)
    assert pipeline.clip_warnings(man, tracked(man, "idle", flat(860, 5)))[1] == []


def test_track_outside_its_rpm_hint_is_in_doubt(tmp_path):
    man = car(tmp_path, [("hold", "exhaust", "hold")])
    man.clips[0].rpm_min, man.clips[0].rpm_max = 1500.0, 6500.0
    rpm = np.concatenate([flat(1127, 3), flat(4000, 10), flat(7800, 3)])
    doubt = pipeline.clip_warnings(man, tracked(man, "hold", rpm))[1]
    assert any("leaves the stated rpm_hint (1500-6500 rpm)" in d for d in doubt)
    inside = np.concatenate([flat(1450, 3), np.linspace(1450, 4000, 100), flat(4000, 10)])
    assert pipeline.clip_warnings(man, tracked(man, "hold", inside))[1] == []


def test_anchors_reach_the_tracker_in_trimmed_time(tmp_path):
    man = car(tmp_path, [("revs", "exhaust", "rev")])
    clip = man.clips[0]
    clip.trim, clip.anchors = (2.0, 9.0), [(2.5, 3000.0)]
    assert pipeline.clip_hints(man, clip)["anchors"] == [[0.5, 3000.0]]


def test_thin_rpms_are_listed_as_ranges_of_neighbours():
    assert pipeline._ranges([1500.0, 1750.0, 2000.0, 2500.0, 3000.0], [True, False, True, True, False]) == "1,500, 2,000-2,500"
    assert pipeline._ranges([1500.0], [False]) == ""


def test_hold_rpms_become_loop_targets(tmp_path):
    man = car(tmp_path, [("idle", "exhaust", "idle"), ("hold", "exhaust", "hold"), ("revs", "exhaust", "rev")])
    rng = np.random.default_rng(0)
    hold = np.concatenate([flat(2760, 3), np.linspace(2760, 4130, 80), flat(4130, 2), flat(5000, 0.5)])
    hold = hold * (1 + 0.004 * rng.standard_normal(len(hold)))
    ts = [tracked(man, "idle", flat(850, 5)), tracked(man, "hold", hold),
          tracked(man, "revs", np.concatenate([flat(850, 1), np.linspace(850, 6000, 200), np.linspace(6000, 850, 300)]))]
    assert pipeline.hold_rpms(ts) == [2760.0, 4130.0]
    idle, targets, notes = pipeline.plan_targets(man, ts)
    assert idle == 850.0 and notes == []
    assert 2760.0 in targets and 4130.0 in targets and 4000.0 not in targets
    assert {2500.0, 3000.0, 3500.0, 4500.0, 6000.0} <= set(targets) and targets == sorted(targets)


def test_requested_rpms_at_idle_are_reported(tmp_path):
    man = car(tmp_path, [("idle", "exhaust", "idle")], "output: {rpms: [800, 900, 2000, 3000]}")
    idle, targets, notes = pipeline.plan_targets(man, [tracked(man, "idle", flat(850, 5))])
    assert targets == [2000.0, 3000.0] and len(notes) == 1 and "800, 900 rpm" in notes[0]


def test_idle_is_taken_from_a_recording_and_kept_per_position_when_they_differ(tmp_path):
    man = car(tmp_path, [("a", "exhaust", "idle"), ("b", "engine_bay", "idle"), ("c", "interior", "idle"), ("d", "intake", "idle")])
    ts = [tracked(man, "a", flat(782, 5)), tracked(man, "b", flat(921, 5)), tracked(man, "c", flat(790, 5)),
          tracked(man, "d", flat(1700, 5))]
    idle = pipeline.idle_target(man, ts)
    assert idle == 790.0
    assert pipeline.position_idle(man, [ts[0]], idle) == 790.0
    assert pipeline.position_idle(man, [ts[1]], idle) == 920.0
    assert pipeline.position_idle(man, [ts[3]], idle) == 790.0
    assert pipeline.idle_target(man, [ts[3]]) == 850.0


def test_derive_without_a_way_to_match_is_reported_not_fatal(tmp_path):
    man = car(tmp_path, [("a", "exhaust", "idle")], "derive:\n  - {position: engine_bay, from: exhaust, method: match_eq}")
    loop = pipeline.Loop("exhaust", "on", 3000.0, np.zeros(4800), 10, 1.0, 0.0, ["a"])
    made, notes = pipeline.derive_positions(man, [loop])
    assert made == [] and len(notes) == 1 and "nothing derived" in notes[0]


def test_derived_position_keeps_its_own_idle_loop(tmp_path):
    man = car(tmp_path, [("a", "exhaust", "idle"), ("b", "interior", "idle")],
              "derive:\n  - {position: interior, from: exhaust, method: match_eq}")
    rng = np.random.default_rng(1)
    mk = lambda pos, load, rpm: pipeline.Loop(pos, load, rpm, rng.standard_normal(48000) * 0.1, 10, 1.0, 0.0, ["a"])
    loops = [mk("exhaust", "any", 850.0), mk("exhaust", "on", 3000.0), mk("interior", "any", 920.0)]
    made, notes = pipeline.derive_positions(man, loops)
    assert notes == [] and [(lp.load, lp.rpm) for lp in made] == [("on", 3000.0)] and made[0].derived


def test_advice_names_recordings_no_loop_draws_on(tmp_path):
    man = car(tmp_path, [("idle", "exhaust", "idle"), ("hold", "exhaust", "hold")], "output: {rpms: [3000]}")
    ts = [tracked(man, "idle", flat(850, 5)), tracked(man, "hold", flat(4400, 4))]
    loop = pipeline.Loop("exhaust", "any", 850.0, np.zeros(4800), 10, 1.0, 0.0, ["idle"])
    tips = pipeline.advice(man, ts, ["exhaust"], 850.0, [3000.0], [loop], ["a note"])
    assert tips[0] == "a note"
    assert any("hold.mp3" in t and "4,400" in t for t in tips) and not any("idle.mp3" in t for t in tips)


def test_invalid_samples_are_silenced_before_tracking_and_building(tmp_path):
    import soundfile as sf

    from carsynth.testing import synth_engine as se

    man = car(tmp_path, [("hold", "exhaust", "hold")])
    y = se.render_steady("i4", 3000.0, 0.5, "exhaust", dur=2.0).audio.astype(np.float32)
    y[se.SR] = np.nan
    wav = tmp_path / "raw" / "hold.wav"
    sf.write(wav, y, se.SR, subtype="FLOAT")
    man.clips[0].file = "raw/hold.wav"
    tr = pipeline.track_clip(man, man.clips[0], use_cache=False)
    assert np.isfinite(tr.y).all() and any("invalid samples" in w for w in tr.warnings)
    assert np.isfinite(tr.rpm).mean() > 0.9


def test_on_and_off_material_is_split_by_the_builders_rule(tmp_path):
    man = car(tmp_path, [("drive", "exhaust", "driving"), ("hold", "exhaust", "hold")])
    t = np.arange(400) * HOP
    coast = tracked(man, "drive", 3000.0 * np.exp(-0.06 * t))     # 6 % a second: the builder counts it as held
    fall = tracked(man, "drive", 3000.0 * np.exp(-0.5 * t))
    held = tracked(man, "hold", 3000.0 * np.exp(0.004 * np.random.default_rng(1).standard_normal(400)))
    levels = tracked(man, "hold", np.concatenate([flat(4000, 1.5), 4000.0 * np.exp(-0.5 * t[:100]), flat(4000 * np.exp(-0.5), 1.5)]))
    quiet = tracked(man, "drive", flat(3000, 4))
    quiet.conf[:100] = 0.1
    assert pipeline.load_mask(coast, "on").all() and not pipeline.load_mask(coast, "off").any()
    assert pipeline.load_mask(fall, "off")[10:-10].all() and not pipeline.load_mask(fall, "on")[10:-10].any()
    assert pipeline.load_mask(held, "on").all() and not pipeline.load_mask(held, "off").any()
    assert pipeline.load_mask(levels, "off")[170:230].all() and not pipeline.load_mask(levels, "on")[170:230].any()
    assert pipeline.load_mask(levels, "on")[:120].all() and pipeline.load_mask(levels, "on")[280:].all()
    assert pipeline.load_mask(fall, "any").all()
    assert not pipeline.load_mask(quiet, "on")[:100].any() and pipeline.load_mask(quiet, "on")[101:].all()
    assert pipeline.coverage_seconds([coast], 2800.0, "off") == 0.0 and pipeline.coverage_seconds([coast], 2800.0, "on") > 1.0
    for tr in (coast, fall, held, levels, quiet):
        for load in ("on", "off", "any"):
            clip = {"y": tr.y, "sr": pipeline.SR, "times": tr.times, "rpm": pipeline.builder_rpm(tr), "kind": tr.clip.kind}
            frames = np.rint(tr.times / loops.GRID_S).astype(int)
            assert np.array_equal(pipeline.load_mask(tr, load), loops._Track(clip, 2800.0, load).matches[frames])
