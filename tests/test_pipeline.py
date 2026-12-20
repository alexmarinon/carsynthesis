import json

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
    assert pipeline.position_idles(man, [ts[0]], idle) == [790.0]
    assert pipeline.position_idles(man, [ts[1]], idle) == [920.0]
    assert pipeline.position_idles(man, [ts[3]], idle) == [790.0]
    assert pipeline.position_idles(man, [], idle) == [790.0]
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
    cold = [mk("exhaust", "any", 850.0), mk("exhaust", "on", 3000.0), mk("interior", "any", 1300.0)]
    made, notes = pipeline.derive_positions(man, cold)
    assert len(notes) == 1 and "generic preset was used" in notes[0] and [lp.rpm for lp in made] == [3000.0]
    made, notes = pipeline.derive_positions(man, cold + [mk("interior", "any", 860.0)])
    assert notes == [] and [lp.rpm for lp in made] == [3000.0]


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


def test_a_trim_that_keeps_too_little_is_refused_by_check_and_by_the_tracker(tmp_path):
    import pytest
    import soundfile as sf

    from carsynth import audio_io, cli
    from carsynth.testing import synth_engine as se

    (tmp_path / "raw").mkdir()
    sf.write(tmp_path / "raw" / "hold.wav", se.render_steady("i4", 3000.0, 0.5, "exhaust", dur=2.0).audio.astype(np.float32), se.SR)
    clip = "  - {file: raw/hold.wav, position: exhaust, kind: hold, trim: [1.0, 1.3]}"
    (tmp_path / "car.yaml").write_text(CAR.format(clips=clip, rest=""))
    man = manifest.load(tmp_path)
    with pytest.raises(audio_io.AudioError, match="keeps 0.30 s"):
        pipeline.track_clip(man, man.clips[0], use_cache=False)
    assert cli.main(["check", str(tmp_path)]) == 2
    (tmp_path / "car.yaml").write_text(CAR.format(clips=clip.replace("1.3]", "9.0]"), rest=""))
    assert cli.main(["check", str(tmp_path)]) == 0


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


def test_a_clip_that_is_mostly_untracked_still_gets_its_doubts(tmp_path):
    man = car(tmp_path, [("idle", "exhaust", "idle"), ("hold", "exhaust", "hold")])
    man.clips[1].rpm_min, man.clips[1].rpm_max = 3100.0, 4100.0
    silent = np.full(5000, np.nan)
    w, doubt = pipeline.clip_warnings(man, tracked(man, "hold", np.concatenate([silent, flat(7200, 9)])))
    assert any("under 20 %" in x for x in w) and any("leaves the stated rpm_hint" in d for d in doubt)
    assert any("Tracked idle is 1700" in d for d in pipeline.clip_warnings(man, tracked(man, "idle", np.concatenate([silent, flat(1700, 9)])))[1])
    w, doubt = pipeline.clip_warnings(man, tracked(man, "hold", np.concatenate([silent, flat(7200, 0.1)])))
    assert any("under 20 %" in x for x in w) and doubt == []
    assert pipeline.clip_warnings(man, tracked(man, "hold", silent))[1] == []


def test_a_cold_idle_stated_by_rpm_hint_gets_an_idle_loop_of_its_own(tmp_path):
    man = car(tmp_path, [("warm", "exhaust", "idle"), ("cold", "engine_bay", "idle")])
    warm, cold = tracked(man, "warm", flat(852, 5)), tracked(man, "cold", flat(1293, 5))
    doubt = pipeline.clip_warnings(man, cold)[1]
    assert len(doubt) == 1 and "rpm_hint" in doubt[0] and pipeline.position_idles(man, [cold], 850.0) == [850.0]
    man.clips[1].rpm_min, man.clips[1].rpm_max = 1150.0, 1450.0
    assert pipeline.clip_warnings(man, cold)[1] == []
    assert pipeline.idle_target(man, [warm, cold]) == 850.0 and pipeline.idle_target(man, [cold]) == 850.0
    assert pipeline.position_idles(man, [cold], 850.0) == [850.0, 1290.0]
    assert pipeline.position_idles(man, [warm], 850.0) == [850.0]
    cold.clip.position = "exhaust"
    assert pipeline.position_idles(man, [warm, cold], 850.0) == [850.0, 1290.0]
    cold.clip.position = "engine_bay"
    man.clips[1].rpm_min, man.clips[1].rpm_max = 600.0, 700.0
    assert pipeline.clip_warnings(man, cold)[1] and pipeline.position_idles(man, [cold], 850.0) == [850.0]


def test_an_idle_described_as_cold_without_its_rpm_is_in_doubt(tmp_path):
    man = car(tmp_path, [("bay_cold_idle", "engine_bay", "idle"), ("idle", "exhaust", "idle")])
    cold, warm = tracked(man, "bay_cold_idle", flat(760, 5)), tracked(man, "idle", flat(850, 5))
    said = pipeline.clip_warnings(man, cold)[1]
    assert len(said) == 1 and "says 'cold'" in said[0] and pipeline.clip_warnings(man, warm)[1] == []
    cold.doubts = said
    assert pipeline.idle_target(man, [cold, warm]) == 850.0
    warm.clip.notes = "fast idle, choke out"
    assert "says 'fast'" in pipeline.clip_warnings(man, warm)[1][0]
    cold.clip.rpm_min, cold.clip.rpm_max = 700.0, 900.0
    assert pipeline.clip_warnings(man, cold)[1] == []


def test_a_wide_rpm_hint_does_not_vouch_for_an_idle_away_from_the_stated_one(tmp_path):
    man = car(tmp_path, [("a", "exhaust", "idle")])
    a = tracked(man, "a", flat(1700, 5))
    man.clips[0].rpm_min, man.clips[0].rpm_max = 760.0, 2000.0
    assert any("Tracked idle is 1700" in d for d in pipeline.clip_warnings(man, a)[1])
    assert pipeline.position_idles(man, [a], 850.0) == [850.0]
    for one_ended in ((1450.0, None), (None, 1950.0)):
        man.clips[0].rpm_min, man.clips[0].rpm_max = one_ended
        assert any("Tracked idle is 1700" in d for d in pipeline.clip_warnings(man, a)[1])
        assert pipeline.position_idles(man, [a], 850.0) == [850.0]
    man.clips[0].rpm_min, man.clips[0].rpm_max = 1450.0, 1950.0
    assert pipeline.clip_warnings(man, a)[1] == [] and pipeline.position_idles(man, [a], 850.0) == [850.0, 1700.0]


def test_an_idle_recording_in_doubt_does_not_set_the_cars_idle(tmp_path):
    man = car(tmp_path, [("a", "exhaust", "idle"), ("b", "interior", "idle")])
    a, b = tracked(man, "a", flat(851, 5)), tracked(man, "b", flat(680, 5))
    assert pipeline.idle_target(man, [a, b]) == 680.0
    b.doubts = ["The RPM scale of this clip rests on the label 'idle'"]
    assert pipeline.idle_target(man, [a, b]) == 850.0 and pipeline.idle_target(man, [b]) == 850.0
    assert pipeline.position_idles(man, [b], 850.0) == [680.0]
    man.clips[1].checked = True
    assert pipeline.idle_target(man, [a, b]) == 680.0


def test_one_held_level_found_twice_is_one_target(tmp_path):
    man = car(tmp_path, [("hold", "exhaust", "hold"), ("bay", "engine_bay", "hold"), ("cabin", "interior", "hold")])
    settling = np.concatenate([flat(850, 2), np.linspace(3700, 3930, 120), flat(3940, 2.4), flat(850, 2)])
    idle, held = pipeline.hold_rpms([tracked(man, "hold", settling)])
    assert idle == 850.0 and abs(held / 3940.0 - 1.0) < 0.015
    two = [tracked(man, "hold", flat(2950, 3)), tracked(man, "bay", flat(3110, 3))]
    assert pipeline.hold_rpms(two) == [3030.0]
    apart = [tracked(man, "hold", flat(2950, 3)), tracked(man, "bay", flat(3200, 3))]
    assert pipeline.hold_rpms(apart) == [2950.0, 3200.0]
    chain = [tracked(man, "hold", flat(3800, 1.5)), tracked(man, "bay", flat(3900, 3)), tracked(man, "cabin", flat(4040, 3))]
    assert pipeline.hold_rpms(chain) == pipeline.hold_rpms(chain[::-1]) == [3940.0]


def test_low_confidence_is_reported_in_file_time_and_in_joined_spans(tmp_path):
    man = car(tmp_path, [("idle", "exhaust", "idle")])
    man.clips[0].trim = (5.0, 14.0)
    tr = tracked(man, "idle", flat(850, 9))
    tr.conf[300:345] = tr.conf[355:400] = 0.1
    tr.conf[600] = 0.1
    w = [x for x in pipeline.clip_warnings(man, tr)[0] if "Low tracking confidence" in x]
    assert len(w) == 1 and "for 0.9 s" in w[0] and "8.0-9.0 s, 11.0-11.1 s of the file" in w[0]


def test_the_source_export_takes_the_idle_loop_even_above_the_lowest_loop(tmp_path):
    from carsynth import audio_io, export

    man = car(tmp_path, [("idle", "engine_bay", "idle")])
    mk = lambda load, rpm: pipeline.Loop("engine_bay", load, rpm, 0.1 * np.sin(np.arange(4800) * 0.1), 10, 1.0, 0.0, ["idle"])
    made = export.export_source(man, [mk("on", 1000.0), mk("any", 1290.0), mk("on", 3000.0), mk("on", 5500.0)], tmp_path, audio_io.SR)
    import json
    notes = json.loads((tmp_path / "test_car_engine_bay_source.json").read_text())
    assert notes["samples"]["idle"]["rpm"] == 1290.0 and len(made) == 3


def test_build_reports_what_the_tracker_and_the_request_leave_open(tmp_path, capsys):
    import soundfile as sf

    from carsynth.testing import synth_engine as se

    man = car(tmp_path, [("idle", "exhaust", "idle"), ("hold", "exhaust", "hold")],
              "output: {positions: [exhaust, intake, interior], rpms: [3000, 4000]}\n"
              "derive:\n  - {position: interior, from: exhaust, method: preset}")
    idle = se.render_case("i4", "idle", "exhaust", seed=4, dur=8.0).audio.astype(np.float32)
    t = np.arange(len(idle)) / se.SR
    sf.write(tmp_path / "raw" / "idle.wav", idle * np.interp(t, [0, 3.0, 3.3, 8.0], [0.35, 0.35, 1.0, 1.0]), se.SR, subtype="FLOAT")
    sf.write(tmp_path / "raw" / "hold.wav", se.render_steady("i4", 3000.0, 0.5, "exhaust", dur=3.0).audio.astype(np.float32), se.SR, subtype="FLOAT")
    man.clips[0].file, man.clips[1].file = "raw/idle.wav", "raw/hold.wav"
    man.clips[1].anchors = [(1.0, 3000.0), (2.0, 6000.0)]
    res = pipeline.build(man, tmp_path / "out", use_cache=False)
    idle_tr, hold_tr = res["tracked"]
    assert any("taken as engine not running" in w for w in idle_tr.warnings) and idle_tr.doubts == []
    assert sum("The track passes" in d and "at the anchor" in d for d in hold_tr.doubts) == 2
    assert [n.split(":")[0] for n in res["notes"] if "asked for in output.positions" in n] == ["intake"]
    assert {lp.position for lp in res["loops"]} == {"exhaust", "interior"}
    grades = {lp.load: (lp.grade, lp.reasons) for lp in res["loops"]}
    assert not any("flagged" in r for r in grades["any"][1])
    assert grades["on"][0] == "B" and any("flagged" in r for r in grades["on"][1])
    out = capsys.readouterr().out
    assert "A (good)" in out and "B (listen first)" in out and "WARNING intake: asked for" in out
    again = pipeline.track_clip(man, man.clips[0])
    assert again.warnings == idle_tr.warnings and again.doubts == []


def test_a_cold_idle_gets_a_loop_next_to_the_warm_idle_the_revs_come_down_to(tmp_path):
    import soundfile as sf

    from carsynth.testing import synth_engine as se

    man = car(tmp_path, [("cold", "exhaust", "idle"), ("revs", "exhaust", "rev")], "output: {rpms: [1500, 2000], export: [beamng]}")
    cold = se.render_steady("i4", 1500.0, 0.06, "exhaust", dur=8.0, seed=3, wander=0.012).audio
    sf.write(tmp_path / "raw" / "cold.wav", cold.astype(np.float32), se.SR, subtype="FLOAT")
    sf.write(tmp_path / "raw" / "revs.wav", se.render_case("i4", "rev", "exhaust", seed=1).audio.astype(np.float32), se.SR, subtype="FLOAT")
    man.clips[0].file, man.clips[1].file = "raw/cold.wav", "raw/revs.wav"
    man.clips[0].rpm_min, man.clips[0].rpm_max = 1275.0, 1725.0
    res = pipeline.build(man, tmp_path / "out", use_cache=False)
    assert res["idle"] == 850.0 and all(t.doubts == [] for t in res["tracked"])
    low = [(lp.load, lp.sources) for lp in res["loops"] if lp.rpm < 1800]
    assert low == [("any", ["revs"]), ("any", ["cold"])]
    assert res["loops"][0].rpm == 850.0 and abs(res["loops"][1].rpm / 1500.0 - 1.0) < 0.02
    assert {(lp.load, lp.rpm) for lp in res["loops"] if lp.rpm >= 1800} == {("on", 2000.0), ("off", 2000.0)}
    assert sum("exhaust: 1,500 rpm not built; within 6 % of its idle loop" in n for n in res["notes"]) == 1
    tips = pipeline.advice(man, res["tracked"], ["exhaust"], res["idle"], res["targets"], res["loops"])
    assert not any("1,500" in tip for tip in tips if "thin or missing" in tip)
    blend = json.loads((tmp_path / "out/export/beamng/art/sound/blends/test_car_exh.sfxBlend2D.json").read_text())
    for bank in blend["samples"]:
        assert len(bank) == len({rel for rel, _ in bank}) == 3


def test_two_parts_of_one_recording_are_tracked_as_clips_of_their_own(tmp_path, capsys):
    import soundfile as sf

    from carsynth import cli
    from carsynth.testing import synth_engine as se

    (tmp_path / "raw").mkdir()
    parts = [se.render_steady("i4", rpm, load, "exhaust", dur=4.0).audio.astype(np.float32) for rpm, load in ((850.0, 0.1), (3000.0, 0.5))]
    sf.write(tmp_path / "raw" / "cold_morning_video.wav", np.concatenate(parts), se.SR)
    clips = ("  - {file: raw/cold_morning_video.wav, position: exhaust, kind: idle, trim: [0.5, 3.5]}\n"
             "  - {file: raw/cold_morning_video.wav, position: exhaust, kind: hold, trim: [4.5, 7.5], rpm_hint: {min: 2600, max: 3400},"
             " anchors: [[5.0, 3000]]}")
    (tmp_path / "car.yaml").write_text(CAR.format(clips=clips, rest=""))
    man = manifest.load(tmp_path)
    idle, hold = (pipeline.track_clip(man, c, use_cache=False) for c in man.clips)
    assert abs(np.nanmedian(idle.rpm) / 850 - 1) < 0.03 and abs(np.nanmedian(hold.rpm) / 3000 - 1) < 0.03
    assert idle.clip.id != hold.clip.id and pipeline._short(hold.clip) == "cold_morning_video.wav [4.5-7.5 s]"
    assert not any("says 'cold'" in d for d in pipeline.clip_warnings(man, idle)[1])    # the name is the whole recording's
    idle.clip.notes = "cold idle"
    assert any("says 'cold'" in d for d in pipeline.clip_warnings(man, idle)[1])
    assert cli.main(["check", str(tmp_path)]) == 0
    assert "cold_morning_video.wav [0.5-3.5 s]" in capsys.readouterr().out


def test_a_guided_clip_is_held_in_doubt_and_its_guide_reaches_the_tracker(tmp_path):
    man = car(tmp_path, [("revs", "exhaust", "rev")])
    clip = man.clips[0]
    clip.anchors, clip.guide = [(1.0, 2000.0)], True
    assert pipeline.clip_hints(man, clip)["guide"] is True
    tr = tracked(man, "revs", flat(2000, 5))
    assert any("guide: true" in d for d in pipeline.clip_warnings(man, tr)[1])
    clip.guide = False
    assert "guide" not in pipeline.clip_hints(man, clip) and pipeline.clip_warnings(man, tr)[1] == []


def test_extend_builds_loops_above_the_highest_recorded_one_and_grades_them_b(tmp_path):
    import soundfile as sf

    from carsynth.testing import synth_engine as se

    (tmp_path / "raw").mkdir()
    for name, rpm, load in (("idle", 850.0, 0.1), ("hold", 2000.0, 0.5)):
        sf.write(tmp_path / "raw" / f"{name}.wav", se.render_steady("i4", rpm, load, "exhaust", dur=5.0).audio.astype(np.float32), se.SR)
    clips = ("  - {file: raw/idle.wav, position: exhaust, kind: idle}\n"
             "  - {file: raw/hold.wav, position: exhaust, kind: hold, rpm_hint: {min: 1700, max: 2300}}")
    rest = "output: {rpms: [2000, 3000, 5000, 6500], loads: [on], extend: true}"
    (tmp_path / "car.yaml").write_text(CAR.format(clips=clips, rest=rest))
    res = pipeline.build(manifest.load(tmp_path), use_cache=False)
    made = {lp.rpm: lp for lp in res["loops"] if lp.load == "on"}
    assert sorted(made) == [2000.0, 3000.0, 5000.0]
    assert made[2000.0].extended_from is None and made[3000.0].extended_from == made[5000.0].extended_from == 2000.0
    assert made[5000.0].grade == "B" and any("extended from the 2,000 rpm loop" in r for r in made[5000.0].reasons)
    assert len(made[5000.0].audio) == round(made[5000.0].n_cycles * 120.0 / 5000.0 * pipeline.SR)
    assert any("6,500 rpm not built; over 3 times" in n for n in res["notes"])
    index = json.loads((tmp_path / "out" / "loops.json").read_text())
    assert [lp["extended_from"] for lp in index["loops"] if lp["load"] == "on"] == [None, 2000.0, 2000.0]
    (tmp_path / "car.yaml").write_text(CAR.format(clips=clips, rest=rest.replace(", extend: true", "")))
    assert sorted(lp.rpm for lp in pipeline.build(manifest.load(tmp_path), use_cache=False)["loops"] if lp.load == "on") == [2000.0]
